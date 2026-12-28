# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The light a birefringent plate moves out of a periodic window (SEP 62 section 4.7).

The moves are closed forms written on the columns by hand. Where the answer is neither
none nor all of the light, it is read from the same field carried through the same
closed-form phases in a window four times as wide, which uses nothing of the module.
"""

import math
from collections.abc import Callable

import numpy as np
import pytest
from scipy.special import erfc

from solprop.coupling.plate_wrap import (
    ModeMoves,
    fixed_axes,
    late_share,
    shifted_shares,
)
from solprop.fourier import forward
from solprop.grid import FieldGrid, FreeGrid, LineGrid

K0 = 2 * math.pi / 800e-9
CALCITE = (1.6488, 1.4820)
HALF = math.sqrt(0.5)
NONE = 1e-9
"""Room about 0 and 1: the emptiest records, below 1e-9 of the energy, are skipped."""

Samples = Callable[[np.ndarray, np.ndarray], np.ndarray]


# ------------------------------------------------------------------------- in time


def pulse(window: float, arrival: float, n_bin: int = 121) -> np.ndarray:
    """Return the amplitudes of a 20 fs Gaussian `arrival` after the window's middle."""
    offset = 2 * math.pi / window * (np.arange(n_bin) - n_bin // 2)
    late = np.exp(1j * offset * (window / 2 + arrival))
    return np.exp(-((offset * 12e-15) ** 2) / 2) * late


def in_time(
    field: np.ndarray, direction: float | np.ndarray, delays: tuple[object, object]
) -> ModeMoves:
    """Return one column's record, its modes delayed by `delays` (s, or per bin)."""
    n_bin = field.shape[1]
    delay = np.stack([np.broadcast_to(np.asarray(d, float), n_bin) for d in delays])
    return ModeMoves(
        field=field[None].astype(np.complex64),
        direction=np.broadcast_to(direction, (1, n_bin)).astype(np.float32),
        delay=delay[None].astype(np.float32),
        shift=np.zeros((1, 2, 2, n_bin), np.float32),
    )


def test_a_mode_that_two_plates_delay_leaves_the_window():
    # The light along x is 153 fs late already and gains 153 fs more, past the end of a
    # window of 510 fs; the light along y stays at the middle.
    field = HALF * np.stack([pulse(510e-15, 153e-15), pulse(510e-15, 0.0)])
    moves = in_time(field, 0.0, (153e-15, 0.0))
    # Half the light, less the part of the late pulse still inside: 306 against 255 fs.
    inside = 0.25 * erfc((306 - 255) / 12)
    # The energies of two pulses held in single precision, 6e-8 a value.
    assert late_share(moves, 0.0, 510e-15) == pytest.approx(0.5 - inside, abs=1e-8)


def test_a_late_pulse_brought_back_is_not_counted():
    # 130 fs late in a window of 400 fs and 230 fs earlier after the plate: a move of
    # more than half the window that ends inside it.
    field = HALF * np.stack([pulse(400e-15, 130e-15), pulse(400e-15, 0.0)])
    moves = in_time(field, 0.0, (5e-12 - 230e-15, 5e-12))
    assert late_share(moves, 5e-12, 400e-15) == pytest.approx(0.0, abs=NONE)


@pytest.mark.parametrize(("parting", "share"), [(0.2, 0.0), (1.0, 0.5)])
def test_modes_that_change_order_in_mid_band_are_followed(parting, share):
    # The light along y arrives `parting` after the light along x at every frequency.
    # Its phase is the slower one above mid-band only, where the modes change places.
    window, n_bin = 500e-15, 121
    field = HALF * np.stack([pulse(window, 0.0), pulse(window, 0.0)])
    upper = np.arange(n_bin) > n_bin // 2
    slow = np.where(upper, parting * window, 0.0)
    fast = np.where(upper, 0.0, parting * window)
    direction = np.where(upper, math.pi / 2, 0.0)
    got = late_share(in_time(field, direction, (slow, fast)), 0.0, window)
    assert got == pytest.approx(share, abs=NONE)


def test_a_field_grids_pulse_is_counted_in_its_own_window():
    grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 1.4e-6), 200e-15)
    window = grid.n_t * grid.dt
    t = np.asarray(grid.t)
    wave = np.exp(-((t / 15e-15) ** 2)) * np.cos(grid.omega0 * t)
    stored = forward(wave, kind="field")
    # Conjugate of the raw transform: the phase counts from the first sample.
    bins = np.flatnonzero(grid.active_mask)
    record = np.conj(stored[bins])
    field = np.stack([record, 2 * record])
    moves = in_time(field, 0.0, (0.75 * window, 0.2 * window))
    # The first mode, a fifth of the energy, lands a quarter of a window past the end.
    assert late_share(moves, 0.0, window) == pytest.approx(0.2, abs=NONE)
    assert late_share(moves, 0.5 * window, window) == pytest.approx(0.0, abs=NONE)


# ------------------------------------------------------------------------ in space


def nodes(space: FreeGrid) -> tuple[np.ndarray, np.ndarray]:
    """Return the x and y of every node, m, x fastest."""
    return np.tile(space.x, space.n_y), np.repeat(space.y, space.n_x)


def physical(space: FreeGrid) -> tuple[np.ndarray, np.ndarray]:
    """Return the physical transverse wave vector of every column, minus the stored."""
    return -np.tile(space.k_x, space.n_y), -np.repeat(space.k_y, space.n_x)


def columns(space: FreeGrid, samples: np.ndarray) -> np.ndarray:
    """Return optics-convention column amplitudes: the stored transform's conjugate."""
    square = np.conj(samples).reshape(space.n_y, space.n_x)
    return np.conj(np.fft.fft2(square, norm="ortho")).ravel()


def beam(waist: float, at=(0.0, 0.0), tilt: float = 0.0) -> Samples:
    """Return a Gaussian beam's samples, at an angle `tilt` (rad) towards +x."""
    slope = K0 * math.sin(tilt)
    return lambda x, y: np.exp(
        -((x - at[0]) ** 2 + (y - at[1]) ** 2) / waist**2 + 1j * slope * x
    )


def in_space(
    space: FreeGrid,
    field: np.ndarray,
    direction: float | np.ndarray,
    shift: np.ndarray,
) -> ModeMoves:
    """Return one bin's columns with modes that move by `shift`, m, (2, 2, n_modes)."""
    n = space.n_columns
    return ModeMoves(
        field=field.T[:, :, None].astype(np.complex64),
        direction=np.broadcast_to(direction, n)[:, None].astype(np.float32),
        delay=np.zeros((n, 2, 1), np.float32),
        shift=np.moveaxis(shift, -1, 0)[..., None].astype(np.float32),
    )


def crystal(space: FreeGrid, thickness: float, angle: float):
    """Return calcite's phases, shifts and slow direction for each column.

    The optic axis lies in the x-z plane at `angle` from the normal. The ordinary wave
    obeys k^2 = (n_o k0)^2 and the extraordinary one k.eps.k = (n_o n_e k0)^2; each is
    moved along the gradient of its surface. Calcite's slow wave is the ordinary one,
    polarised across the axis and the wave vector.
    """
    q_x, q_y = physical(space)
    o, e = (n**2 for n in CALCITE)
    c, s = math.cos(angle), math.sin(angle)
    eps = o * np.eye(3) + (e - o) * np.outer((s, 0, c), (s, 0, c))
    k_o = np.sqrt(o * K0**2 - q_x**2 - q_y**2)
    half = eps[0, 2] * q_x / eps[2, 2]
    rest = eps[0, 0] * q_x**2 + eps[1, 1] * q_y**2 - o * e * K0**2
    k_e = -half + np.sqrt(half**2 - rest / eps[2, 2])
    wave = np.stack([q_x, q_y, k_e])
    ray = eps @ wave
    shift = thickness * np.array([[q_x / k_o, q_y / k_o], ray[:2] / ray[2]])
    slow = np.arctan2(s * k_o - c * q_x, c * q_y)
    return thickness * np.stack([k_o, k_e]), shift, slow


def wider(space: FreeGrid) -> FreeGrid:
    """Return the same nodes in a window four times as wide on each axis."""
    return FreeGrid(
        4 * space.radius_x, 4 * space.n_x, 4 * space.radius_y, 4 * space.n_y
    )


def true_shares(
    space: FreeGrid, samples: Samples, jones: tuple[float, float], plate
) -> tuple[float, float]:
    """Return the shares outside `space` after `plate` acts in a wider window."""
    wide = wider(space)
    phase, _, slow = plate(wide)
    field = columns(wide, samples(*nodes(wide)))
    axes = (
        np.stack([np.cos(slow), np.sin(slow)]),
        np.stack([-np.sin(slow), np.cos(slow)]),
    )
    out = np.zeros((2, wide.n_columns), complex)
    for axis, one in zip(axes, phase, strict=True):
        amplitude = (jones[0] * axis[0] + jones[1] * axis[1]) * field
        out += axis * amplitude * np.exp(1j * one)
    square = np.conj(out).reshape(2, wide.n_y, wide.n_x)
    power = np.sum(np.abs(np.fft.ifft2(square, norm="ortho")) ** 2, axis=0)
    shares = []
    for profile, axis, radius in (
        (np.sum(power, axis=0), wide.x, space.radius_x),
        (np.sum(power, axis=1), wide.y, space.radius_y),
    ):
        # The node on the edge stands for half a cell on either side.
        edge = np.isclose(np.abs(axis), radius, rtol=1e-9)
        beyond = np.where(edge, 0.5, np.abs(axis) > radius)
        shares.append(float(profile @ beyond / np.sum(profile)))
    return shares[0], shares[1]


def counted(
    space: FreeGrid, samples: Samples, jones: tuple[float, float], plate
) -> tuple[float, float]:
    """Return the shares the module counts for the same field and plate."""
    _, shift, slow = plate(space)
    field = np.multiply.outer(jones, columns(space, samples(*nodes(space))))
    return shifted_shares(in_space(space, field, slow, shift), (0.0, 0.0), space)


@pytest.mark.parametrize(("step", "share"), [(270e-6, 1.0), (100e-6, 0.0)])
def test_beams_that_cross_are_counted_apart(step, share):
    # A first plate left two beams at +-step; the second moves each outwards again.
    space, tilt = LineGrid(400e-6, 1024), 0.1526
    x, y = nodes(space)
    left, right = (beam(40e-6, (a * step, 0), a * tilt)(x, y) for a in (-1, 1))
    samples = left + right
    q_x, _ = physical(space)
    along = step * q_x / (K0 * math.sin(tilt))
    shift = np.stack([np.stack([along, 0 * along])] * 2)
    moves = in_space(space, np.outer((1, 0), columns(space, samples)), 0.0, shift)
    got = shifted_shares(moves, (0.0, 0.0), space)
    assert got == pytest.approx((share, 0.0), abs=NONE)


@pytest.mark.parametrize("waist", [25e-6, 10e-6])
def test_a_plate_cut_across_its_axis_gives_no_false_count(waist):
    # The modes are radial and azimuthal, and turn through every direction about the
    # normal: followed one by one they would jump there. The mean of their moves is not
    # quite smooth there either, which reads 6e-10 here and 2e-8 in half the window.
    space = FreeGrid(150e-6, 128, 150e-6, 128)
    got = counted(space, beam(waist), (1.0, 0.0), lambda g: crystal(g, 1e-3, 0.0))
    assert got == pytest.approx((0.0, 0.0), abs=NONE)


def test_a_steep_beam_through_the_same_plate_is_counted():
    space = FreeGrid(70e-6, 100, 60e-6, 90)

    def plate(grid: FreeGrid):
        return crystal(grid, 1e-3, 0.0)

    truth = true_shares(space, beam(5e-6), (1.0, 0.0), plate)
    assert min(truth) > 1e-4 and max(truth) < 1e-1
    # Light between the radial and the azimuthal mode takes the mean of their moves, and
    # the extraordinary part of it goes farther: the count is low, here by 10 and 40 %.
    assert counted(space, beam(5e-6), (1.0, 0.0), plate) == pytest.approx(
        truth, rel=0.5
    )


@pytest.mark.parametrize("thickness", [0.5e-3, 0.7e-3, 0.9e-3])
def test_a_beam_that_walks_off_is_counted(thickness):
    space = FreeGrid(100e-6, 128, 100e-6, 64)

    def plate(grid: FreeGrid):
        return crystal(grid, thickness, math.pi / 4)

    truth = true_shares(space, beam(20e-6), (HALF, HALF), plate)
    got = counted(space, beam(20e-6), (HALF, HALF), plate)
    assert truth[0] > 1e-7 > truth[1]
    # The spacing of the nodes on either side of the edge sets the error of both sums.
    assert got == pytest.approx(truth, rel=0.1, abs=NONE)


def test_a_weak_wing_in_the_corner_is_counted_on_each_axis_it_leaves():
    space = FreeGrid(100e-6, 64, 80e-6, 48)
    x, y = nodes(space)
    main = beam(9e-6)(x, y)
    wing = 1e-3 * beam(8e-6, (70e-6, 50e-6))(x, y)
    share = float(np.sum(abs(wing) ** 2) / np.sum(abs(main + wing) ** 2))
    field = np.outer((0.6, 0.8), columns(space, main + wing))

    def shares(move: tuple[float, float], removed=(0.0, 0.0)) -> tuple[float, float]:
        shift = np.broadcast_to(np.reshape(move, (1, 2, 1)), (2, 2, space.n_columns))
        return shifted_shares(in_space(space, field, 0.3, shift), removed, space)

    assert share == pytest.approx(7.9e-7, rel=1e-2)
    # The wing lands 20 um or more past an edge, but for 3e-7 of its light.
    assert shares((60e-6, 0.0)) == pytest.approx((share, 0.0), abs=NONE)
    assert shares((60e-6, 50e-6)) == pytest.approx((share, share), abs=NONE)
    assert shares((60e-6, 50e-6), (60e-6, 50e-6)) == pytest.approx((0, 0), abs=NONE)


@pytest.mark.parametrize("axis", [0, 1])
def test_a_positive_shift_moves_to_plus_x_and_plus_y(axis):
    # Light past the middle of the positive side leaves by a positive move only.
    space = FreeGrid(100e-6, 64, 80e-6, 48)
    at = np.zeros(2)
    at[axis] = 45e-6
    field = np.outer((1, 0), columns(space, beam(8e-6, tuple(at))(*nodes(space))))
    shift = np.zeros((2, 2, space.n_columns))
    shift[:, axis] = 90e-6
    expected = [0.0, 0.0]
    expected[axis] = 1.0
    out = shifted_shares(in_space(space, field, 0.0, shift), (0.0, 0.0), space)
    back = shifted_shares(in_space(space, field, 0.0, -shift), (0.0, 0.0), space)
    assert out == pytest.approx(tuple(expected), abs=1e-6)
    assert back == pytest.approx((0.0, 0.0), abs=1e-6)


@pytest.mark.parametrize("move", [0.4, 24.4])
def test_a_beam_cut_sharply_rings_past_the_window_at_any_move(move):
    # A stated limit. A field that ends between two nodes is a band-limited wave that
    # rings between them out to the window's ends and beyond, and a move by a part of a
    # cell brings the ringing onto the nodes. It falls as the square of the spacing.
    reads = []
    for n_x in (256, 512):
        space = LineGrid(300e-6, n_x)
        cut = np.where(np.abs(space.x) <= 75e-6, 1.0, 0.0)
        shift = np.zeros((2, 2, n_x))
        shift[:, 0] = move * 600e-6 / n_x
        field = np.outer((1, 0), columns(space, cut))
        moves = in_space(space, field, 0.0, shift)
        reads.append(shifted_shares(moves, (0.0, 0.0), space)[0])
    assert 1e-6 < reads[0] < 1e-4
    # The edges' distances to the window's end differ a little between the grids.
    assert reads[1] == pytest.approx(reads[0] / 4, rel=0.2)


def test_a_dark_plane_moves_nothing():
    space = LineGrid(100e-6, 16)
    dark = in_space(space, np.zeros((2, 16)), 0.0, np.ones((2, 2, 16)))
    assert shifted_shares(dark, (0.0, 0.0), space) == (0.0, 0.0)
    assert late_share(dark, 0.0, 1e-12) == 0.0


# ------------------------------------------------------------------- the two parts


def random_modes(n_record: int = 5, n_bin: int = 40):
    """Return a record's field, slow direction and mode moves, in single precision."""
    rng = np.random.default_rng(62)
    field = rng.normal(size=(n_record, 2, n_bin, 2)) @ (1, 1j)
    direction = rng.uniform(0, math.pi, (n_record, n_bin))
    moves = rng.normal(size=(n_record, 2, n_bin))
    return (
        field.astype(np.complex64),
        direction.astype(np.float32),
        moves.astype(np.float32),
    )


def test_the_split_keeps_the_energy():
    field, direction, moves = random_modes()
    parts, moved = fixed_axes(field, direction, moves)
    # Single precision.
    np.testing.assert_allclose(
        np.sum(np.abs(parts) ** 2, axis=1),
        np.sum(np.abs(field) ** 2, axis=1),
        rtol=1e-6,
    )
    # The two parts share out the modes' moves: their sum is kept as well.
    np.testing.assert_allclose(
        np.sum(moved, axis=1), np.sum(moves, axis=1), rtol=0, atol=1e-6
    )


def test_the_mode_sign_and_order_do_not_matter():
    field, direction, moves = random_modes()
    parts, moved = fixed_axes(field, direction, moves)
    turned = direction + np.float32(math.pi)
    exchanged = direction + np.float32(math.pi / 2)
    # Single precision, on angles of a few radians and values of a few units.
    same = {"rtol": 0, "atol": 1e-5}
    other, other_moved = fixed_axes(field, turned, moves)
    np.testing.assert_allclose(np.abs(other), np.abs(parts), **same)
    np.testing.assert_allclose(other_moved, moved, **same)
    other, other_moved = fixed_axes(field, exchanged, moves[:, ::-1])
    np.testing.assert_allclose(np.abs(other), np.abs(parts)[:, ::-1], **same)
    np.testing.assert_allclose(other_moved, moved[:, ::-1], **same)


def test_the_parts_are_the_modes_where_the_record_is_strongest():
    field, direction, moves = random_modes()
    parts, moved = fixed_axes(field, direction, moves)
    for record, at in enumerate(np.argmax(np.sum(np.abs(field) ** 2, axis=1), axis=1)):
        angle = direction[record, at]
        slow = np.array([np.cos(angle), np.sin(angle)]) @ field[record, :, at]
        # Single precision.
        assert abs(parts[record, 0, at] - slow) < 1e-6
        np.testing.assert_allclose(
            moved[record, :, at], moves[record, :, at], rtol=0, atol=1e-6
        )


def test_a_records_parts_are_its_modes_where_they_do_not_turn():
    field, _, moves = random_modes()
    direction = np.full((5, 40), 0.4, np.float32)
    parts, moved = fixed_axes(field, direction, moves)
    slow = math.cos(0.4) * field[:, 0] + math.sin(0.4) * field[:, 1]
    # Single precision.
    np.testing.assert_allclose(parts[:, 0], slow, rtol=0, atol=1e-6)
    np.testing.assert_allclose(moved, moves, rtol=0, atol=1e-6)


def test_the_count_does_not_depend_on_the_slices(monkeypatch):
    space = FreeGrid(70e-6, 40, 60e-6, 30)
    _, shift, slow = crystal(space, 1e-3, 0.0)
    field = np.outer((0.6, 0.8), columns(space, beam(8e-6)(*nodes(space))))
    moves = in_space(space, field, slow, shift + 50e-6)
    whole = shifted_shares(moves, (0.0, 0.0), space)
    assert min(whole) > 1e-3
    monkeypatch.setattr("solprop.coupling.plate_wrap._SLICE", 1)
    # The order of the sums over records.
    assert shifted_shares(moves, (0.0, 0.0), space) == pytest.approx(whole, rel=1e-12)
