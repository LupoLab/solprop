# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Where a beam sits on its grid, and what a move wraps (SEP 62 sections 4.2, 4.8)."""

import math

import numpy as np
import pytest

from solprop import _process
from solprop.constants import C
from solprop.coupling.position import (
    WRAPPED_SHARE,
    centroid,
    crossing_shares,
    edge_nodes,
    flux_content,
    judge_crossing,
    rms_widths,
    translation_factor,
)
from solprop.fourier import energy_weights
from solprop.grid import EnvelopeGrid, FreeGrid, LineGrid, RadialGrid
from solprop.spatial import SpatialFlux, SpatialMedium, spatial_energy

LINE = LineGrid(10e-6, 48)
PLANE = FreeGrid(8e-6, 32, 6e-6, 20)
SPACES = pytest.mark.parametrize("space", [LINE, PLANE], ids=["line", "plane"])
OMEGA = 2 * np.pi * C / np.array([1530e-9, 810e-9, 410e-9])
WEIGHTS = np.array([1.0, 0.0, 2.5])


def nodes(space: FreeGrid) -> tuple[np.ndarray, np.ndarray]:
    """Return the x and y of every node, m, x fastest."""
    return np.tile(space.x, space.n_y), np.repeat(space.y, space.n_x)


def stored_vectors(space: FreeGrid) -> tuple[np.ndarray, np.ndarray]:
    """Return the stored wave vector of every column, rad/m, x fastest."""
    return np.tile(space.k_x, space.n_y), np.repeat(space.k_y, space.n_x)


def random_field(space: FreeGrid, n_pol: int, n_omega: int = 3) -> np.ndarray:
    """Return a reproducible complex Gaussian spectrum."""
    rng = np.random.default_rng(62)
    shape = (space.n_columns, n_pol, n_omega)
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def axial(space: FreeGrid, index: complex) -> np.ndarray:
    """Return the axial wave number of each column and bin in the optics convention."""
    square = (index * OMEGA / C) ** 2 - space.kperp_sq[:, None] + 0j
    return np.sqrt(square)


def forward_admittance(space: FreeGrid, index: complex) -> np.ndarray:
    """Return ``c k_z / omega``, zero where a lossless medium's wave is evanescent."""
    k_z = axial(space, index)
    return np.where(np.real(k_z) > 0, C * k_z / OMEGA, 0)


def to_nodes(space: FreeGrid, columns: np.ndarray) -> np.ndarray:
    """Return the physical samples, V/m, of one component's stored spectrum."""
    square = np.fft.ifft2(columns.reshape(space.n_y, space.n_x, -1), axes=(0, 1))
    return np.conj(square).reshape(columns.shape)


def gaussian(space: FreeGrid, at: tuple[float, float], waist: float) -> np.ndarray:
    """Return a Gaussian beam's samples at the nodes, centred on `at`."""
    x, y = nodes(space)
    return np.exp(-(((x - at[0]) ** 2 + (y - at[1]) ** 2) / waist**2)).astype(complex)


# ------------------------------------------------------------------ the energy flux


@pytest.mark.parametrize("index", [1.0, 1.5 + 0.5j])
@pytest.mark.parametrize("n_pol", [1, 2])
@SPACES
def test_the_nodes_flux_sums_to_the_energy(space, n_pol, index):
    spectrum = random_field(space, n_pol)
    k_z, k = axial(space, index), stored_vectors(space)
    along = sum(k[i][:, None] * spectrum[:, i] for i in range(n_pol))
    squares = np.sum(np.abs(spectrum) ** 2, axis=1) + np.abs(along / k_z) ** 2
    admittance = forward_admittance(space, index)
    columns = np.real(admittance) * squares
    expected = np.sum(space.spectral_weights[:, None] * WEIGHTS * columns)
    content = flux_content(spectrum, admittance, OMEGA, WEIGHTS, space)
    assert content.shape == (space.n_columns,)
    # Parseval's theorem over at most 640 nodes and three bins, in double precision.
    np.testing.assert_allclose(np.sum(content), expected, rtol=1e-12)


@pytest.mark.parametrize("index", [1.0, 1.5 + 0.5j])
@SPACES
def test_each_nodes_flux_is_the_poynting_vectors(space, index):
    # H = k x E / (omega mu0) of each physical wave exp(i q r), q = -k of its column.
    admittance = forward_admittance(space, index)
    live = admittance != 0
    assert np.all(live) == (index != 1.0)  # both grids reach past cutoff in vacuum
    spectrum = random_field(space, 2) * live[:, None]
    k_z = np.where(live, axial(space, index), 1.0)
    q_x, q_y = (-k[:, None] for k in stored_vectors(space))
    e_x, e_y = np.conj(spectrum[:, 0]), np.conj(spectrum[:, 1])
    e_z = -(q_x * e_x + q_y * e_y) / k_z
    h_x, h_y = q_y * e_z - k_z * e_y, k_z * e_x - q_x * e_z
    e_x, e_y, h_x, h_y = (to_nodes(space, np.conj(a)) for a in (e_x, e_y, h_x, h_y))
    flux = np.real(e_x * np.conj(h_y) - e_y * np.conj(h_x)) * C / OMEGA
    expected = space.spatial_weights * np.sum(WEIGHTS * flux, axis=1)
    content = flux_content(spectrum, admittance, OMEGA, WEIGHTS, space)
    # The transforms' rounding, in units of the largest node: random waves near grazing
    # leave some nodes with a small difference of large products.
    scale = np.max(np.abs(expected))
    np.testing.assert_allclose(content, expected, rtol=0, atol=1e-12 * scale)


def test_light_in_a_column_without_admittance_does_not_count():
    admittance = forward_admittance(LINE, 1.0)
    spectrum = random_field(LINE, 2)
    live = np.where((admittance != 0)[:, None], spectrum, 0)
    assert np.any(live != spectrum)
    content = flux_content(spectrum, admittance, OMEGA, WEIGHTS, LINE)
    # The same arithmetic on the same numbers.
    np.testing.assert_array_equal(
        content, flux_content(live, admittance, OMEGA, WEIGHTS, LINE)
    )


def test_an_empty_field_has_no_flux_and_no_position():
    empty = np.zeros((PLANE.n_columns, 2, 3), complex)
    content = flux_content(empty, forward_admittance(PLANE, 1.0), OMEGA, WEIGHTS, PLANE)
    assert np.array_equal(content, np.zeros(PLANE.n_columns))
    assert centroid(content, PLANE) == (0.0, 0.0)
    assert crossing_shares(content[None], PLANE, np.ones((1, 2))) == (0.0, 0.0, 0.0)


def test_a_flux_formed_in_blocks_is_the_same(monkeypatch):
    spectrum, admittance = random_field(PLANE, 2), forward_admittance(PLANE, 1.0)
    whole = flux_content(spectrum, admittance, OMEGA, WEIGHTS, PLANE)
    monkeypatch.setattr(_process, "PARALLEL_BYTES", 1)
    monkeypatch.setattr(_process, "BLOCK_BYTES", 1)
    blocks = flux_content(spectrum, admittance, OMEGA, WEIGHTS, PLANE)
    # The order of a sum over three bins, against the largest node.
    scale = np.max(np.abs(whole))
    np.testing.assert_allclose(blocks, whole, rtol=0, atol=1e-14 * scale)


@SPACES
def test_the_flux_is_in_joules_with_the_measures_scale(space):
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (700e-9, 900e-9), 200e-15)
    measure = SpatialFlux.resolve(grid, space, SpatialMedium())
    # A y-polarised beam without y structure is an s wave in every column, for which
    # the plane's per-component energy is exact.
    x, _ = nodes(space)
    beam = np.exp(-((x / 3e-6) ** 2)).reshape(space.n_y, space.n_x)
    spectrum = np.zeros((space.n_columns, 2, grid.n_omega), complex)
    bins = np.flatnonzero(grid.active_mask)
    spectrum[:, 1, bins] = np.fft.fft2(beam).ravel()[:, None]
    # Rounding leaves a trace in the columns with k_y, which are not s waves.
    spectrum[np.repeat(space.k_y, space.n_x) != 0] = 0
    weights = measure.energy_scale * energy_weights(
        grid.n_omega, grid.dt, kind=grid.kind
    )
    content = flux_content(spectrum, measure.admittance(), grid.omega, weights, space)
    # Two sums over the same columns, one of them through a transform.
    energy = spatial_energy(spectrum, measure)
    np.testing.assert_allclose(np.sum(content), energy, rtol=1e-12)


# --------------------------------------------------------------------- the centroid


def test_the_centroid_weighs_the_flux():
    # Two packets at 30 degrees and +-80 um with equal transverse fields, one p and one
    # s: their fluxes are as 1 / cos^2 = 4/3, so the centroid is a / 7 towards p.
    space, a = LineGrid(200e-6, 1024), 80e-6
    wave = float(space.k_x[256])  # half the wave number, at 781 nm
    omega = np.array([2 * C * wave])
    packets = [
        np.fft.fft(gaussian(space, (at, 0.0), 20e-6) * np.exp(1j * wave * space.x))
        for at in (a, -a)
    ]
    spectrum = np.stack(packets, axis=1)[:, :, None]
    admittance = np.sqrt(1 - (space.k_x[:, None] * C / omega) ** 2 + 0j)
    admittance = np.where(np.real(admittance) > 0, admittance, 0)
    content = flux_content(spectrum, admittance, omega, np.ones(1), space)
    x, y = centroid(content, space)
    # The packets' angular spread, 1 / (k w) = 6.2e-3 rad, changes the fluxes' ratio at
    # second order: 1 / cos and cos expanded about 30 degrees give 3.0e-4 of a / 7.
    assert x == pytest.approx(a / 7, rel=1e-3)
    assert y == 0.0


def test_the_centroid_reads_a_tilted_beam_on_unequal_axes():
    space = FreeGrid(60e-6, 96, 40e-6, 80)
    at, omega = (9.3e-6, -4.1e-6), np.array([2 * np.pi * C / 800e-9])
    x, y = nodes(space)
    # A physical tilt towards +x and -y, stored as its conjugate.
    tilt = np.exp(1j * (0.05 * x - 0.03 * y) * omega / C)
    field = np.conj(gaussian(space, at, 8e-6) * tilt)
    columns = np.fft.fft2(field.reshape(space.n_y, space.n_x)).ravel()
    spectrum = np.stack([columns, 0.5j * columns], axis=1)[:, :, None]
    admittance = np.sqrt(1 - space.kperp_sq[:, None] * (C / omega) ** 2 + 0j)
    content = flux_content(spectrum, admittance, omega, np.ones(1), space)
    # The flux is as symmetric about the centre as the beam, so this is the rounding of
    # positions of up to 60 um, 1e-20 m each, over 7680 nodes; the light beyond the
    # window's nearer edge is exp(-2 (36/8)^2) = 3e-18 of the beam's, 1e-22 m.
    assert centroid(content, space) == pytest.approx(at, rel=0, abs=1e-16)


# --------------------------------------------------------------- moving the content


@SPACES
def test_a_translation_moves_the_field_towards_plus_x_and_y(space):
    cells = (5, 0 if space.n_y == 1 else -3)
    step_y = 0.0 if space.n_y == 1 else float(space.y[1] - space.y[0])
    shift = (cells[0] * float(space.x[1] - space.x[0]), cells[1] * step_y)
    field = random_field(space, 1)[:, 0, 0].reshape(space.n_y, space.n_x)
    moved = np.fft.fft2(field).ravel() * translation_factor(space, shift)
    # The transforms' rounding on samples of order one.
    np.testing.assert_allclose(
        np.fft.ifft2(moved.reshape(field.shape)),
        np.roll(field, cells[::-1], axis=(0, 1)),
        rtol=0,
        atol=1e-13,
    )


def test_a_translation_by_a_part_of_a_cell_is_the_displaced_beam():
    space = FreeGrid(60e-6, 96, 40e-6, 80)
    shift = (3.217e-6, -1.94e-6)
    shape = (space.n_y, space.n_x)
    field = gaussian(space, (0.0, 0.0), 6e-6).reshape(shape)
    moved = np.fft.fft2(field).ravel() * translation_factor(space, shift)
    # The Gaussian at the grid's band edge, exp(-(6 um * pi / 1.25 um)^2 / 4), and at
    # the window's end is below the rounding of the transforms.
    np.testing.assert_allclose(
        np.fft.ifft2(moved.reshape(shape)).ravel(),
        gaussian(space, shift, 6e-6),
        rtol=0,
        atol=1e-13,
    )


# ------------------------------------------------------------ what crosses the edge


def content_at(space: FreeGrid, *lights: tuple[float, float, float]) -> np.ndarray:
    """Return node content with each ``(x, y, energy)`` on the node nearest it."""
    x, y = nodes(space)
    content = np.zeros(space.n_columns)
    for at_x, at_y, energy in lights:
        content[np.argmin(np.hypot(x - at_x, y - at_y))] += energy
    return content


def test_light_in_the_corner_is_counted_once():
    # One unit moved past both boundaries, two past x alone, and five that stay.
    space = FreeGrid(1e-3, 32, 1.5e-3, 40)
    content = content_at(space, (0.8e-3, 1.2e-3, 1), (0.8e-3, 0, 2), (0, 0, 5))
    move = np.array([[0.6e-3, 0.8e-3]])
    # Sums of a few units, divided by eight.
    assert crossing_shares(content[None], space, move) == pytest.approx(
        (3 / 8, 0.0, 3 / 8), rel=1e-15
    )
    # Two parts with their own moves: only the one moved out counts.
    parts, moves = np.stack([content, content]), np.vstack([move, np.zeros((1, 2))])
    assert crossing_shares(parts, space, moves)[0] == pytest.approx(3 / 16, rel=1e-15)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("sign", [-1, 1])
def test_a_move_of_one_window_is_seen(axis, sign):
    # The periodic translation by one window is the identity: only the unwrapped
    # positions show it.
    space = FreeGrid(1e-3, 32, 1.5e-3, 40)
    period = (2e-3, 3e-3)[axis]
    move = np.zeros((1, 2))
    move[0, axis] = sign * period
    # Whole turns, reduced from phases of at most 20 of them.
    np.testing.assert_allclose(
        translation_factor(space, (move[0, 0], move[0, 1])), 1.0, rtol=0, atol=1e-13
    )
    content = content_at(space, (0, 0, 3), (0.3e-3, -0.2e-3, 1))
    assert crossing_shares(content[None], space, move) == (1.0, 0.0, 1.0)


@pytest.mark.parametrize("right", [0.01, 5e-5, 0.0])
def test_light_leaving_the_edge_band_does_not_hide_light_that_wraps(right):
    # Of a period of 2.4 mm, a move of +0.48 mm takes 2 % out of the left band and
    # `right` from +0.94 mm past the edge at +1.2 mm.
    space = LineGrid(1.2e-3, 240)
    content = content_at(
        space, (-1.14e-3, 0, 0.02), (0, 0, 0.98 - right), (0.94e-3, 0, right)
    )
    # A line has no y to leave: that move is ignored.
    shares = crossing_shares(content[None], space, np.array([[0.48e-3, 7.0]]))
    # A sum of three numbers, divided by their total.
    assert shares == pytest.approx((right, 0.02, right), rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("collar", [0.0, 0.25])
@SPACES
def test_the_inner_window_is_the_one_the_transport_keeps(space, collar):
    if isinstance(space, LineGrid):
        space = LineGrid(space.radius_x, space.n_x, collar)
    else:
        space = FreeGrid(space.radius_x, space.n_x, space.radius_y, space.n_y, collar)
    edge = edge_nodes(space)
    assert 0 < np.sum(edge) < edge.size
    for node in range(space.n_columns):
        content = np.zeros((1, space.n_columns))
        content[0, node] = 1.0
        # One node of unit content, not moved: structural, in the band or not.
        shares = crossing_shares(content, space, np.zeros((1, 2)))
        assert shares == (float(edge[node]), float(edge[node]), 0.0)


@pytest.mark.parametrize("collar", [0.0, 0.25])
def test_the_outer_band_is_the_collar_or_the_last_tenth(collar):
    plane = FreeGrid(8e-6, 32, 6e-6, 20, collar)
    disc = RadialGrid(8e-6, 32, collar)
    x, y = nodes(plane)
    if collar:
        # Outside the requested half-widths, which the grids put inside their collars.
        expected = (np.abs(x) > 8e-6) | (np.abs(y) > 6e-6)
        ring = disc.r > 8e-6
    else:
        # The last nodes lie at -8 and -6 um.
        expected = (np.abs(x) > 7.2e-6) | (np.abs(y) > 5.4e-6)
        ring = disc.r > 7.2e-6
    np.testing.assert_array_equal(edge_nodes(plane), expected)
    np.testing.assert_array_equal(edge_nodes(disc), ring)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("sign", [-1, 1])
def test_a_boundary_lies_half_a_cell_past_the_last_node(axis, sign):
    # 0.4 of a cell leaves a node's centre inside the boundary and 0.6 puts it outside:
    # the inner window's from its last node, the window's own from the end node.
    space = FreeGrid(8e-6, 32, 6e-6, 20)
    positions = (space.x, space.y)[axis]
    step = float(positions[1] - positions[0])
    inner = np.flatnonzero(np.abs(positions) <= 0.9 * np.max(np.abs(positions)))
    end = -1 if sign > 0 else 0
    for node, at in ((inner[end], 0), (np.arange(positions.size)[end], 2)):
        place = [0.0, 0.0]
        place[axis] = float(positions[node])
        content = content_at(space, (place[0], place[1], 1.0))
        for cells, share in ((0.4, 0.0), (0.6, 1.0)):
            move = np.zeros((1, 2))
            move[0, axis] = sign * cells * step
            # One node of unit content: structural, out or not.
            assert crossing_shares(content[None], space, move)[at] == share


def test_a_move_by_whole_cells_to_the_last_inner_node_stays_inside():
    # Here most such moves round to just past the last inner node.
    space = LineGrid(1e-3, 96)
    inner = np.flatnonzero(~edge_nodes(space))
    step = float(space.x[1] - space.x[0])
    for start in inner:
        content = np.zeros((1, space.n_x))
        content[0, start] = 1.0
        for end, past in ((inner[-1], 0.0), (inner[-1] + 1, 1.0), (inner[0], 0.0)):
            move = np.array([[(end - start) * step, 0.0]])
            assert crossing_shares(content, space, move) == (past, 0.0, 0.0)


def test_a_window_that_is_all_collar_has_no_inside():
    # Three samples of a wide collar: every node lies outside the requested width.
    space = LineGrid(1e-6, 3, 5.0)
    assert np.all(edge_nodes(space))
    shares = crossing_shares(np.ones((1, 3)), space, np.zeros((1, 2)))
    assert shares == (1.0, 1.0, 0.0)


def test_an_undefined_move_counts_as_leaving():
    content = content_at(LINE, (0, 0, 1))
    shares = crossing_shares(content[None], LINE, np.array([[math.nan, 0.0]]))
    assert shares == (1.0, 0.0, 1.0)


@SPACES
def test_the_rms_widths_are_the_moments_about_a_point(space: FreeGrid):
    rng = np.random.default_rng(3)
    content = rng.uniform(size=space.n_columns)
    x, y = nodes(space)
    about = (1.3e-6, -0.7e-6)
    expected = [
        math.sqrt(np.average((at - one) ** 2, weights=content))
        for at, one in zip((x, y), about, strict=True)
    ]
    if isinstance(space, LineGrid):
        expected[1] = 0.0
    # Rounding of sums of some hundred positive terms.
    assert rms_widths(content, space, about) == pytest.approx(expected, rel=1e-13)
    assert rms_widths(np.zeros(space.n_columns), space, about) == (0.0, 0.0)


LEVEL = 1e-3
BELOW, ABOVE = np.nextafter(LEVEL, 0.0), np.nextafter(LEVEL, 1.0)


@pytest.mark.parametrize(
    ("shares", "admitted", "allowed"),
    [
        ((0.0, 0.0, 0.0), True, LEVEL),
        # Beyond the inner window, with nothing there before.
        ((BELOW, 0.0, 0.0), True, LEVEL),
        ((LEVEL, 0.0, 0.0), True, LEVEL),
        ((ABOVE, 0.0, 0.0), False, LEVEL),
        # More than the level lay there before: that much may lie there after.
        ((0.2, np.nextafter(0.2, 1.0), 0.0), True, np.nextafter(0.2, 1.0)),
        ((0.2, 0.2, 0.0), True, 0.2),
        ((np.nextafter(0.2, 1.0), 0.2, 0.0), False, 0.2),
        # Past the edge, where what lay beyond the inner window before is no excuse.
        ((0.0, 0.0, BELOW), True, LEVEL),
        ((0.0, 0.0, LEVEL), True, LEVEL),
        ((0.0, 0.0, ABOVE), False, LEVEL),
        ((0.2, 0.2, ABOVE), False, 0.2),
        # Not a number is not admitted, and before the move it allows nothing more.
        ((LEVEL, math.nan, 0.0), True, LEVEL),
        ((math.nan, 0.0, 0.0), False, LEVEL),
        ((math.nan, 0.2, 0.0), False, 0.2),
        ((0.0, 0.0, math.nan), False, LEVEL),
        ((ABOVE, math.nan, 0.0), False, LEVEL),
        ((math.nan, math.nan, math.nan), False, LEVEL),
    ],
)
def test_a_crossing_is_judged_by_both_rules(shares, admitted, allowed):
    assert judge_crossing(shares, LEVEL) == (admitted, allowed)


def test_a_crossing_is_judged_at_the_shared_level_by_default():
    above = np.nextafter(WRAPPED_SHARE, 1.0)
    assert judge_crossing((WRAPPED_SHARE, 0.0, WRAPPED_SHARE)) == (True, WRAPPED_SHARE)
    assert judge_crossing((above, 0.0, 0.0)) == (False, WRAPPED_SHARE)
    assert judge_crossing((0.0, 0.0, above)) == (False, WRAPPED_SHARE)
