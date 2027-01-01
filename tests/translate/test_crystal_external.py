# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""An outside beam on a crystal run's columns (SEP 62 sections 4.2, 4.5 and 6.4).

The beam at normal incidence against :class:`~solprop.pulses.SpatialPulse`, the tilted
beam against its exact angular spectrum (V21), the rules that refuse a beam that would
wrap, the face maps on a grid's columns, and the beam realised through the entrance
face with its energy account (V20). References are scaled by a positive number only, so
a wrong sign, conjugate or direction fails them.
"""

import dataclasses
import functools
import logging
import math
import re
import tracemalloc
import warnings
from types import SimpleNamespace
from typing import Literal, cast

import numpy as np
import pytest
from optmat.solid.models.registry import default_model
from scipy.spatial.transform import Rotation
from scipy.special import erfcinv, j0

from builders import biaxial_medium, uniaxial_medium
from crystal_route_cases import THRESHOLDS
from envelope_grids import state_map, twin_envelope_grid
from runtime_types import unchecked
from solprop import fourier
from solprop.constants import EPS0, C
from solprop.coupling import FieldPlane, FreeSpace, PlaneGeometry, transport
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
)
from solprop.crystal.face import (
    Face,
    FaceModel,
    branch_vectors,
    outside_vectors,
)
from solprop.crystal.launch import ExternalBeam, LaunchLabel, LaunchMember
from solprop.exceptions import MaterialRangeWarning, TranslationError
from solprop.grid import (
    EnvelopeGrid,
    FieldGrid,
    FreeGrid,
    LineGrid,
    PlaneWaveGrid,
    TimeGrid,
)
from solprop.physdata import (
    GlassIndex,
    OptmatGlass,
    SellmeierGlass,
    fused_silica,
)
from solprop.profiles import Linear
from solprop.pulses import (
    DataPulse,
    GaussianPulse,
    PulseSum,
    SpatialPulse,
    TimeDataPulse,
)
from solprop.spatial import CUTOFF_COSINE, SpatialMedium
from solprop.translate import crystal_external, crystal_face, crystal_launch
from solprop.translate.crystal import (
    TILE_SAMPLES,
    branch_tiles,
    crystal_columns,
    product_box,
)
from solprop.translate.crystal_external import (
    _beam_energy,
    _beam_profile,
    _beam_transform,
    _BeamEnergy,
    _column_error,
    _front_delays,
    _node_fluence,
    beam_axes,
    central_polarisation,
    measured_shares_in_band,
    outside_amplitudes,
    outside_group_delay,
    pulse_spectrum,
    refuse_wrap,
    share_in_band,
)
from solprop.translate.crystal_face import (
    column_tiles,
    complex_outside_index,
    crystal_face_maps,
    equal_flux_energy,
    outside_index,
    sp_to_transverse,
)
from solprop.translate.crystal_launch import (
    _directions,  # pyright: ignore[reportPrivateUsage]
    crystal_launch_state,
)
from solprop.transverse_profile import PowerLawProfile

AIR = SpatialMedium(material=1.0 + 0j)
"""A dispersionless outside medium of index 1."""

LIMITS = (500e-9, 1.6e-6)
GRID = FieldGrid.from_limits(1e-3, 800e-9, LIMITS, 300e-15)
INDEX = outside_index(AIR, GRID)
SLOWNESS = 1 / C
"""The group delay per length of light in `AIR`, s/m."""

PULSE = GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-6)


def _spectrum(kappa_w, m: int, *, line: bool) -> np.ndarray:
    """A beam's own angular spectrum over its peak, at arguments of any shape."""
    s = np.abs(kappa_w)
    return _beam_profile(m, float(np.max(s)), line=line)(s)


def _own_energy(member, grid, space, index) -> _BeamEnergy | None:
    """The energies of a beam of one pulse, per active bin."""
    pulse = crystal_launch._temporal(member)
    return _beam_energy(member, grid, space, index, pulse_spectrum(pulse, grid))


def _unreached(member, grid, space, index) -> tuple[float, float]:
    """The shares of a beam beyond the grid's columns and past grazing."""
    energy = _own_energy(member, grid, space, index)
    return (0.0, 0.0) if energy is None else energy.unreached


def _carrier(grid: TimeGrid = GRID) -> int:
    """The bin nearest 800 nm."""
    return int(np.argmin(np.abs(np.asarray(grid.omega) - 2 * math.pi * C / 800e-9)))


CARRIER = _carrier()
WAVENUMBER = float(GRID.omega[CARRIER] / C)
"""The carrier bin's wavenumber in air, rad/m."""


def _member(
    waist,
    angle: float | tuple[float, float] = (0.0, 0.0),
    polarisation: Literal["s", "p"] = "s",
    **beam,
) -> LaunchMember:
    """A beam from outside; a single tilt lies in the x-z plane."""
    tilts = angle if isinstance(angle, tuple) else (angle, 0.0)
    return CrystalLaunch.external(
        SpatialPulse(PULSE, waist, **beam), angle=tilts, polarisation=polarisation
    ).members[0]


def _carrier_field(member, space) -> np.ndarray:
    """The stored (E_x, E_y) at the carrier bin, over the pulse's own spectrum there."""
    formed = outside_amplitudes(member, GRID, space, INDEX, SLOWNESS)
    field = sp_to_transverse(formed, INDEX, GRID, space)[:, :, CARRIER]
    return field / PULSE.build(GRID)[0, 0, CARRIER]


def _error(trial: np.ndarray, exact: np.ndarray) -> float:
    """The relative rms difference of two fields, each scaled to unit norm."""
    difference = trial / np.linalg.norm(trial) - exact / np.linalg.norm(exact)
    return float(np.linalg.norm(difference))


# ---------------------------------------------------------------- the outside medium


def test_an_outside_index_is_read_on_the_active_band_only():
    # The grid's axis runs to 167 nm, beyond the air model's shortest qualified
    # wavelength of 195 nm; its active band stops at 227 nm.
    grid = FieldGrid.from_limits(1e-3, 800e-9, (250e-9, 2e-6), 300e-15)
    air = SpatialMedium("Air", pressure=1.0)
    active = np.asarray(grid.active_mask)
    with pytest.warns(MaterialRangeWarning):
        air.index(grid.omega[1:])
    index = outside_index(air, grid)
    assert np.array_equal(index[active], np.real(air.index(grid.omega[active])))
    assert np.all(index[active] > 1.0002)
    assert np.all(index[~active] == 1.0)


class _NegativeIndex(GlassIndex):
    """A material whose index is -1.5 at every frequency."""

    def _index_and_derivative(self, omega):
        return np.full(omega.shape, -1.5 + 0j), np.zeros(omega.shape, dtype=complex)


@dataclasses.dataclass(frozen=True)
class _SteppedIndex(GlassIndex):
    """A material of one index up to a wavelength, 1.2 um, and of another beyond."""

    below: complex = 1.0
    beyond: complex = 1.0
    step: float = 1.2e-6

    def _index_and_derivative(self, omega):
        long = omega <= 2 * math.pi * C / self.step
        return np.where(long, self.beyond, self.below), np.zeros(omega.shape) + 0j


def _stepped(below: complex, beyond: complex, step: float = 1.2e-6) -> SpatialMedium:
    material = _SteppedIndex(
        name="test",
        step=step,
        source="two constants",
        wavelength_range=(0.0, math.inf),
        citation="a step in the index",
        below=below,
        beyond=beyond,
    )
    return SpatialMedium(material=material)


@pytest.mark.parametrize(
    ("medium", "match"),
    [
        (
            SpatialMedium(
                material=_NegativeIndex(
                    name="test",
                    source="constant",
                    wavelength_range=(0.0, math.inf),
                    citation="a negative index",
                )
            ),
            "positive",
        ),
        (SpatialMedium("Air", pressure=Linear(0.5, 1.0, 1.0)), "along z"),
        (
            SpatialMedium(material=1.5 + 0j, profile=PowerLawProfile(1e-4, 1e-2)),
            "across the beam",
        ),
    ],
)
def test_an_unsuitable_outside_medium_is_refused(medium, match):
    with pytest.raises(TranslationError, match=match):
        outside_index(medium, GRID)


def test_the_index_of_an_outside_medium_with_loss_is_its_real_part():
    # What its loss may be is judged on the light launched, not on the band.
    medium = SpatialMedium(material=1.5 + 1e-3j)
    active = np.asarray(GRID.active_mask)
    assert np.all(outside_index(medium, GRID)[active] == 1.5)
    assert np.all(complex_outside_index(medium, GRID)[active] == 1.5 + 1e-3j)


def test_an_index_that_is_none_where_no_light_lies_is_interpolated():
    # Beyond 1.2 um this model has no positive real index. A run whose light keeps
    # clear of it reads the index there from the bins that have one.
    active = np.asarray(GRID.active_mask)
    good = active & (np.asarray(GRID.omega) > 2 * math.pi * C / 1.2e-6)
    assert np.any(active & ~good)
    medium = _stepped(1.5 + 0j, -1.5 + 1j)
    index = complex_outside_index(medium, GRID, lit=good)
    assert np.all(index[active] == 1.5)
    for lit in (None, active):
        with pytest.raises(TranslationError, match="positive real index"):
            complex_outside_index(medium, GRID, lit=lit)
    # A medium with no real index at all, and no light to judge it by.
    nowhere = _stepped(-1.5 + 0j, -1.5 + 0j)
    dark = complex_outside_index(nowhere, GRID, lit=np.zeros_like(good))
    assert np.all(dark == 1.0)


# ------------------------------------------------------------------ the face on a grid

GLASS_AXIS_Y = CrystalOrientation(np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]]))
"""The optic axis along the laboratory y, outside the cone of `WIDE`."""

WIDE = dataclasses.replace(THRESHOLDS, cutoff_fraction=0.85)
"""Test values: a cone of 58 deg inside, beyond total reflection into air at 39 deg."""


@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
def test_the_face_maps_follow_the_columns(model):
    # A tile of columns beside the same samples solved one at a time at the physical
    # q = -k^(s): the four transverse components of E and H are continuous.
    space = FreeGrid(3e-6, 16, 2.4e-6, 8)
    tables = branch_tiles(
        uniaxial_medium(1.6, 1.5),
        GLASS_AXIS_Y,
        GRID,
        space,
        frame=CrystalFrame.branch("slow", wavelength=800e-9),
        thresholds=WIDE,
    )
    columns = slice(5, 90)
    maps = crystal_face_maps(
        Face(AIR, model), tables, GRID, space, index=INDEX, columns=columns
    )
    n_columns = columns.stop - columns.start
    active = np.flatnonzero(GRID.active_mask)
    assert maps.entrance.shape == (n_columns, active.size, 2, 2)
    omega = np.asarray(GRID.omega)[active]
    stored_x = np.tile(np.asarray(space.k_x), space.n_y)[columns, None]
    stored_y = np.repeat(np.asarray(space.k_y), space.n_x)[columns, None]
    admitted = tables.admitted[columns][:, active]
    # Without the columns at cutoff, on a cosine of 1e-6 or less.
    edge = (1 - CUTOFF_COSINE**2) * (omega / C) ** 2
    live = admitted & (stored_x**2 + stored_y**2 < edge)
    assert np.array_equal(maps.propagating, live)
    # The grid holds columns the crystal carries and total reflection keeps inside.
    assert np.any(admitted & ~live)
    for part in (maps.entrance, maps.exit, maps.overlap):
        assert not np.any(part[~live])
    samples = np.argwhere(live)
    assert len(samples) > 100
    for column, position in samples[:: len(samples) // 40]:
        q = (-stored_x[column, 0], -stored_y[column, 0])
        at = tuple(np.asarray(value) for value in (omega[position], *q))
        forward, _, _ = outside_vectors(np.asarray(1.0), *at)
        backward, _, _ = outside_vectors(np.asarray(1.0), *at, direction=-1)
        inside = branch_vectors(
            tables.field_map[columns][column, :, :, active[position]],
            tables.k_z[columns][column, :, active[position]],
            *at,
        )
        # The magnetic rows in units of the electric ones, for the conditioning.
        units = np.array([1.0, 1.0, 1 / (EPS0 * C), 1 / (EPS0 * C)])[:, None]
        solved = np.linalg.solve(
            units * np.hstack([inside, -backward]), units * forward
        )[:2]
        if model == "reflectionless":
            left, _, right = np.linalg.svd(solved)
            solved = left @ right
        # A well-conditioned 4 x 4 solve: some tens of rounding units.
        np.testing.assert_allclose(
            maps.entrance[column, position], solved, rtol=0, atol=1e-13
        )


def _random_amplitudes(space, seed: int) -> np.ndarray:
    """Complex normal (b_s, b_p) on the active bins, zero elsewhere."""
    rng = np.random.default_rng(seed)
    shape = (space.n_columns, 2, GRID.n_omega)
    values = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return np.where(np.asarray(GRID.active_mask), values, 0.0)


def test_the_transverse_field_of_s_and_p():
    # s_hat = z x q_hat and the transverse part cos(theta) q_hat of p_hat at each
    # column's physical q, over sqrt(eta); in glass, so that eta is not cos(theta).
    space = FreeGrid(1.5e-6, 16, 1.2e-6, 8)
    index = outside_index(SpatialMedium(material=1.5 + 0j), GRID)
    amplitudes = _random_amplitudes(space, 3)
    field = sp_to_transverse(amplitudes, index, GRID, space)
    n_live = 0
    for column in range(space.n_columns):
        q = -np.array(
            [space.k_x[column % space.n_x], space.k_y[column // space.n_x], 0.0]
        )
        k = 1.5 * GRID.omega[CARRIER] / C
        b_s, b_p = amplitudes[column, :, CARRIER]
        size = np.linalg.norm(q)
        if size >= k:
            assert not np.any(field[column, :, CARRIER])
            continue
        n_live += 1
        cosine = math.sqrt(1 - (size / k) ** 2)
        along = q / size if size else np.array([1.0, 0.0, 0.0])
        s_hat = np.cross([0.0, 0.0, 1.0], along)
        expected = (b_s * s_hat + b_p * cosine * along) / math.sqrt(1.5 * cosine)
        # Rounding of a few products.
        np.testing.assert_allclose(
            field[column, :, CARRIER], expected[:2], rtol=1e-13, atol=1e-15
        )
    assert 0 < n_live < space.n_columns


def test_equal_flux_energy_is_the_time_integrated_flux():
    # (eps0 c / 2) int |x_a|^2 = eps0 c int x^2 of each component's real waveform,
    # summed over the nodes.
    space = LineGrid(30e-6, 32)
    amplitudes = _random_amplitudes(space, 4)
    energy = equal_flux_energy(amplitudes, GRID, space)
    assert energy.shape == (2, GRID.n_omega)
    nodes = np.fft.ifft(amplitudes, axis=0)
    waveform = np.fft.irfft(nodes, n=GRID.n_t, axis=-1)
    step = float(space.x[1] - space.x[0])
    expected = EPS0 * C * np.sum(waveform**2, axis=(0, 2)) * GRID.dt * step
    np.testing.assert_allclose(np.sum(energy, axis=1), expected, rtol=1e-12)
    # One component's light is counted in that component and at its own bin alone.
    single = np.zeros_like(amplitudes)
    single[7, 1, CARRIER] = 2.0
    alone = equal_flux_energy(single, GRID, space)
    assert np.argwhere(alone).tolist() == [[1, CARRIER]]


# --------------------------------------------------------------- the beam's direction


@pytest.mark.parametrize("angle", [(0.3, 0.0), (0.0, -0.4), (0.2, -0.35)])
def test_beam_axes_are_the_least_rotation(angle):
    axes = beam_axes(angle)
    x, y = np.sin(angle)
    axis = np.array([x, y, math.sqrt(1 - x**2 - y**2)])
    turn = np.cross([0.0, 0.0, 1.0], axis)
    vector = turn / np.linalg.norm(turn) * math.acos(axis[2])
    # Rounding of a few products.
    expected = Rotation.from_rotvec(vector).as_matrix().T
    np.testing.assert_allclose(axes, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(axes[2], axis, rtol=0, atol=1e-14)


def test_beam_axes_at_normal_incidence_are_the_laboratory_s():
    assert np.array_equal(beam_axes((0.0, 0.0)), np.eye(3))


@pytest.mark.parametrize("phi", [None, math.pi / 2, math.pi, -0.7])
def test_an_azimuth_turns_s_and_p_at_normal_incidence(phi):
    # s = z x (cos phi, sin phi, 0): along -x for a plane of incidence along y, and
    # reversed, with p, by half a turn.
    at = 0.0 if phi is None else phi
    s = np.array([-math.sin(at), math.cos(at), 0.0])
    p = np.array([math.cos(at), math.sin(at), 0.0])
    if phi == math.pi / 2:
        np.testing.assert_allclose(s, [-1.0, 0.0, 0.0], rtol=0, atol=1e-15)
    expected_of: dict[Literal["s", "p"], np.ndarray] = {"s": s, "p": p}
    for polarisation, expected in expected_of.items():
        jones = central_polarisation(ExternalBeam((0.0, 0.0), polarisation, phi))
        # Rounding of the sine and cosine.
        np.testing.assert_allclose(jones, expected[:2], rtol=0, atol=1e-15)


def test_a_jones_vector_is_normalised_whatever_its_size():
    for size in (1e-200, 1.0, 1e200):
        jones = central_polarisation(
            ExternalBeam((0.1, 0.0), (3.0 * size, 4.0j * size))
        )
        # Rounding of a quotient.
        np.testing.assert_allclose(jones, [0.6, 0.8j], rtol=1e-15, atol=0)


# ---------------------------------------------------------- the beam's own spectrum


@pytest.mark.parametrize("line", [True, False])
def test_the_beam_transform_of_a_gaussian(line):
    s = np.linspace(0.0, 60.0, 601)
    values = _beam_transform(s, 1, line=line)
    # The integrals of exp(-r^2) over the line and the plane.
    assert values[0] == pytest.approx(
        math.sqrt(math.pi) if line else math.pi, rel=1e-13
    )
    # The quadrature's rounding, up to 1.3e-13 of the peak.
    np.testing.assert_allclose(
        values / values[0], np.exp(-(s**2) / 4), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("line", [True, False])
@pytest.mark.parametrize("m", [1, 2, 20])
def test_a_beam_spectrum_is_the_transform_of_its_profile(m, line):
    s = np.array([[0.0, 0.013, 1.0, 3.337], [7.99, 25.01, 79.5, 131.313]])
    step = 1e-4
    r = np.arange(0.0, 6.5 if m == 1 else 2.6, step)
    profile = np.exp(-(r ** (2 * m)))
    weight = np.full(r.size, step)
    weight[0] /= 2
    expected = np.empty(s.shape)
    for at, value in np.ndenumerate(s):
        if line:
            expected[at] = np.sum(weight * profile * np.cos(value * r))
        else:
            # The trapezoidal rule's end correction at r = 0, where the integrand is r.
            total = np.sum(weight * profile * r * j0(value * r))
            expected[at] = total + step**2 / 12
    # The table's spacing of 0.02 leaves 1e-9 of the peak.
    np.testing.assert_allclose(
        _spectrum(s, m, line=line), expected / expected[0, 0], rtol=0, atol=2e-9
    )


@pytest.mark.parametrize("line", [True, False])
def test_a_beam_s_table_ends_where_its_spectrum_does(line, monkeypatch):
    # The table stops where the transform has died, not at the largest argument.
    ends = []

    def _recorded(s, m, *, line):
        ends.append(float(s[-1]))
        return _beam_transform(s, m, line=line)

    monkeypatch.setattr(crystal_external, "_beam_transform", _recorded)
    values = _spectrum(np.array([3.0, 0.0, 1e6]), 2, line=line)
    assert values[0] != 0.0
    assert values[1] == pytest.approx(1.0, rel=1e-15)
    assert values[2] == 0.0
    assert 20.0 < ends[-1] < 100.0
    # A larger order dies later, and its table stops at the largest argument.
    ends.clear()
    _spectrum(np.array([0.0, 41.0]), 20, line=line)
    assert 41.0 <= ends[-1] < 49.0


# -------------------------------------------------------------- the beam on the columns


@pytest.mark.parametrize("kind", ["field", "envelope"])
@pytest.mark.parametrize("shape", ["line", "cartesian"])
def test_a_beam_at_normal_incidence_is_spatial_pulse_s(kind, shape):
    # The stored transverse field of an untilted beam is what SpatialPulse stores for
    # it, phase origin, displacement, propz, phase and polarisation included.
    if kind == "field":
        grid = FieldGrid.from_limits(1e-3, 800e-9, (600e-9, 1.2e-6), 300e-15)
    else:
        grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (600e-9, 1.2e-6), 300e-15)
    line = shape == "line"
    space = LineGrid(150e-6, 256) if line else FreeGrid(90e-6, 48, 100e-6, 54)
    glass = SpatialMedium(material=1.5 + 0j)
    index = outside_index(glass, grid)
    beam = SpatialPulse(
        dataclasses.replace(PULSE, t0=20e-15),
        15e-6,
        propz=0.3e-3,
        displacement=(5e-6, 0.0 if line else -8e-6),
        jones=(2j,),
    )
    member = CrystalLaunch.external(
        beam, angle=(0.0, 0.0), polarisation=(0.6, 0.8j)
    ).members[0]
    delay = outside_group_delay(glass, grid)
    formed = outside_amplitudes(member, grid, space, index, delay)
    trial = sp_to_transverse(formed, index, grid, space)
    exact = dataclasses.replace(beam, jones=(0.6j, -0.8)).build(
        grid, space, medium=glass
    )
    # The sampled profile's aliasing.
    assert _error(trial, exact) < 1e-9


@pytest.mark.parametrize("theta", [0.03, -0.03])
def test_positive_tilt_lies_at_negative_stored_k(theta):
    # Conventions section 2 and SEP 62 section 4.5: a positive tilt puts the content
    # at physical q_x > 0, stored k^(s)_x < 0; its centroid at (omega / c) sin(theta).
    space = LineGrid(200e-6, 256)
    b = outside_amplitudes(_member(30e-6, theta), GRID, space, INDEX, SLOWNESS)
    weight = np.sum(np.abs(b[:, :, CARRIER]) ** 2, axis=1)
    stored = float(np.sum(weight * np.asarray(space.k_x)) / np.sum(weight))
    # The centroid of a beam of finite spread, (1 / k w)^2 of itself away.
    assert stored == pytest.approx(-WAVENUMBER * math.sin(theta), rel=1e-3)


def _exact_line_field(x, waist, theta, polarisation, wavenumber) -> np.ndarray:
    """The optics-convention (E_x, E_y) on z = 0 of a 2-D Gaussian beam at theta.

    The beam's own angular spectrum exp(-kappa^2 w^2 / 4) integrated over its plane
    waves in its own frame, exp(i (kappa x' + k'_z z')), at the face points (x, 0),
    whose beam coordinates are x' = x cos(theta), z' = x sin(theta). An s wave is
    along z x u, +y or -y by the sign of theta; a p wave is along s x u, with the
    longitudinal field of each plane wave. Trapezoidal rule over +-12 / w in kappa,
    where the integrand is below exp(-36).
    """
    kappa = np.linspace(-12.0 / waist, 12.0 / waist, 1501)
    k_z = np.sqrt(wavenumber**2 - kappa**2)
    spectrum = np.exp(-(kappa**2) * waist**2 / 4.0) * math.copysign(1.0, theta)
    if polarisation == "p":
        spectrum = spectrum * (math.cos(theta) - math.sin(theta) * kappa / k_z)
    phase = np.exp(
        1j * (np.outer(x * math.cos(theta), kappa) + np.outer(x * math.sin(theta), k_z))
    )
    field = np.zeros((x.size, 2), dtype=complex)
    field[:, 1 if polarisation == "s" else 0] = np.trapezoid(
        spectrum * phase, kappa, axis=1
    )
    return field


@pytest.mark.parametrize("theta", [math.radians(3.0), -0.1, math.atan(1.66)])
@pytest.mark.parametrize("polarisation", ["s", "p"])
def test_a_gaussian_matches_the_exact_tilted_beam(theta, polarisation):
    # V21, at a few degrees, a negative tilt and Brewster's angle: the field on the
    # face line, sampled at the nodes, conjugated and transformed as the kernel stores
    # it, at the carrier and 20 THz either side with one scale for the three: the phase
    # between bins is the arrival time along the face. What is left is the reference's
    # quadrature and window.
    space = LineGrid(120e-6 / math.cos(theta), 4096)
    bins = [CARRIER - 9, CARRIER, CARRIER + 9]
    formed = outside_amplitudes(
        _member(10e-6, theta, polarisation), GRID, space, INDEX, SLOWNESS
    )
    trial = sp_to_transverse(formed, INDEX, GRID, space)[..., bins]
    trial = trial / PULSE.build(GRID)[0, 0, bins]
    exact = np.empty_like(trial)
    for position, at in enumerate(bins):
        field = _exact_line_field(
            np.asarray(space.x), 10e-6, theta, polarisation, GRID.omega[at] / C
        )
        exact[..., position] = np.fft.fft(np.conj(field), axis=0)
    assert _error(trial, exact) < 1e-11


def _exact_columns(space, m, waist, angle, polarisation) -> np.ndarray:
    """The stored (E_x, E_y) of a tilted super-Gaussian by direct quadrature.

    Its own-frame field transformed by the trapezoidal rule at each column's kappa',
    in axes turned by SciPy's rotation, with the Jacobian k'_z / k_z.
    """
    q_x, q_y = crystal_columns(space)
    k_z_squared = WAVENUMBER**2 - q_x**2 - q_y**2
    k_z = np.sqrt(np.maximum(k_z_squared, 1.0))
    sines = np.sin(angle)
    axis = np.array([*sines, math.sqrt(1 - np.sum(sines**2))])
    turn = np.cross([0.0, 0.0, 1.0], axis)
    s_hat = turn / np.linalg.norm(turn)
    to_lab = Rotation.from_rotvec(s_hat * math.acos(axis[2]))
    kappa_1, kappa_2, along = to_lab.inv().apply(np.stack([q_x, q_y, k_z], axis=1)).T
    if isinstance(space, LineGrid):
        x = np.linspace(-3 * waist, 3 * waist, 601)
        profile = np.exp(-((np.abs(x) / waist) ** (2 * m)))
        shape = np.cos(np.outer(kappa_1, x)) @ profile * (x[1] - x[0])
    else:
        r = np.linspace(0, 3 * waist, 2401)
        step = r[1] - r[0]
        profile = np.exp(-((r / waist) ** (2 * m))) * r
        # The trapezoidal rule's end correction at r = 0, where the integrand is r.
        shape = j0(np.outer(np.hypot(kappa_1, kappa_2), r)) @ profile * step
        shape = shape + step**2 / 12
    jones = to_lab.inv().apply(s_hat if polarisation == "s" else np.cross(s_hat, axis))
    own = np.stack(
        [
            np.full(q_x.shape, jones[0]),
            np.full(q_x.shape, jones[1]),
            -(kappa_1 * jones[0] + kappa_2 * jones[1]) / along,
        ],
        axis=1,
    )
    origin = np.exp(-1j * (q_x * float(space.x[0]) + q_y * float(space.y[0])))
    field = to_lab.apply(own)[:, :2] * (shape * along / k_z * origin)[:, None]
    return np.where((k_z_squared > 0)[:, None], field, 0.0)


@pytest.mark.parametrize("m", [2, 4])
@pytest.mark.parametrize("polarisation", ["s", "p"])
@pytest.mark.parametrize(
    ("kind", "angle"),
    [("line", (0.1, 0.0)), ("cartesian", (0.1, 0.0)), ("cartesian", (0.06, -0.08))],
)
def test_a_super_gaussian_matches_a_direct_transform(m, polarisation, kind, angle):
    # V21 for the interpolated transform. The spline's spacing of 0.02 leaves 1e-9 of
    # the peak, over the few hundred columns that hold light.
    if kind == "line":
        space = LineGrid(150e-6, 1024)
    else:
        space = FreeGrid(75e-6, 160, 75e-6, 160)
    trial = _carrier_field(_member(30e-6, angle, polarisation, m=m), space)
    exact = _exact_columns(space, m, 30e-6, angle, polarisation)
    assert _error(trial, exact) < 1e-7


def test_two_tilts_on_a_cartesian_grid_keep_their_polarisation():
    # An "s" beam at (0.02, 0.015) rad is polarised along its central ray's s in the
    # laboratory, to second order in the tilt and the angular spread (2.5e-8 of its
    # energy across), and its centroid lies at the tilts' q. The column-wise split is
    # not the beam's: 6.5 % of it lies in the column-wise p (SEP 62 section 4.2).
    space = FreeGrid(80e-6, 64, 80e-6, 64)
    angle = (0.02, 0.015)
    member = _member(20e-6, angle)
    b = outside_amplitudes(member, GRID, space, INDEX, SLOWNESS)[:, :, CARRIER]
    field = _carrier_field(member, space)
    across = np.array([0.02, 0.015]) / math.hypot(0.02, 0.015)
    power = np.sum(np.abs(field) ** 2)
    assert np.sum(np.abs(field @ across) ** 2) < 1e-7 * power
    share = np.sum(np.abs(b[:, 1]) ** 2) / np.sum(np.abs(b) ** 2)
    # The mean of sin^2 of the azimuth of q about the tilt's, over an energy density of
    # exp(-|q - q_0|^2 w^2 / 2); paraxial, so to the square of the tilt.
    ratio = WAVENUMBER * math.hypot(*np.sin(angle)) * 20e-6
    expected = (1 - math.exp(-(ratio**2) / 2)) / ratio**2
    assert share == pytest.approx(expected, rel=2e-3)
    weight = np.sum(np.abs(b) ** 2, axis=1)
    for q, tilt in zip(crystal_columns(space), angle, strict=True):
        centroid = float(np.sum(weight * q) / np.sum(weight))
        # The angular spread moves the centroid by (1 / k w)^2 of itself.
        assert centroid == pytest.approx(WAVENUMBER * math.sin(tilt), rel=1e-3)


@pytest.mark.parametrize("angle", [0.0, 0.12])
@pytest.mark.parametrize("propz", [-1.5e-3, 1.5e-3])
def test_a_beam_past_its_waist_is_the_waist_beam_carried_along_its_axis(angle, propz):
    # Going propz along the axis u is propz cos(theta) along z and propz sin(theta)
    # along x: the beam at its waist, carried by exp(-i k_z propz cos(theta)) and moved
    # back by -propz sin(theta), less the delay propz / c of the axis.
    space = LineGrid(200e-6, 512)
    waist, carried = (
        outside_amplitudes(_member(20e-6, angle, propz=z), GRID, space, INDEX, SLOWNESS)
        for z in (0.0, propz)
    )
    omega = np.asarray(GRID.omega)
    stored = np.asarray(space.k_x)[:, None]
    k_z = np.sqrt(np.maximum((omega / C) ** 2 - stored**2, 0.0))
    phase = (
        k_z * propz * math.cos(angle)
        - stored * propz * math.sin(angle)
        - omega * propz / C
    )
    expected = waist * np.exp(-1j * phase)[:, None, :]
    size = np.max(np.abs(waist))
    # Rounding, on a phase of 1e4 rad.
    assert np.max(np.abs(carried - expected)) < 1e-10 * size
    assert np.max(np.abs(carried - waist)) > 0.1 * size


def test_a_pulse_past_its_waist_keeps_its_time_in_a_dispersive_medium():
    # The delay taken off is the group's: 5 mm of silica, whose phase and group delays
    # differ by 0.23 ps there, leave the pulse at t = 0 on the axis.
    grid = FieldGrid.from_limits(1e-3, 800e-9, (650e-9, 1.05e-6), 300e-15)
    silica = cast("OptmatGlass", fused_silica(model="recommended")).as_transparent()
    glass = SpatialMedium(material=silica)
    index, delay = outside_index(glass, grid), outside_group_delay(glass, grid)
    space = LineGrid(300e-6, 128)
    waist, formed = (
        outside_amplitudes(_member(60e-6, propz=z), grid, space, index, delay)
        for z in (0.0, 5e-3)
    )
    # The whole phase: the glass's own dispersion stays, about its analytic group
    # velocity at the reference. Rounding, on a phase of 6e4 rad.
    omega = np.asarray(grid.omega)
    reference = np.array([grid.omega0])
    slope = silica.index(reference) + reference * silica.dindex_domega(reference)
    k_z_squared = (index * omega / C) ** 2 - np.asarray(space.k_x)[:, None] ** 2
    k_z = np.sqrt(np.maximum(k_z_squared, 0.0))
    carried = (k_z - float(np.real(slope)[0]) / C * omega) * 5e-3
    expected = waist * np.exp(-1j * carried)[:, None, :]
    assert np.max(np.abs(formed - expected)) < 1e-9 * np.max(np.abs(waist))
    nodes = np.fft.ifft(sp_to_transverse(formed, index, grid, space)[:, 1], axis=0)
    axis = nodes[int(np.argmin(np.abs(space.x)))]
    waveform = fourier.analytic_signal(fourier.inverse(axis, kind="field"))
    intensity = np.abs(waveform) ** 2
    centre = float(np.sum(grid.t * intensity) / np.sum(intensity))
    # Diffraction and the slope across the pulse's band shift it by under 1 fs.
    assert abs(centre) < 1e-15


def test_a_plane_wave_member_is_its_pulse():
    # On the column q = 0 the equal-flux amplitudes are sqrt(n) (E_y, E_x).
    index = outside_index(SpatialMedium(material=1.5 + 0j), GRID)
    member = CrystalLaunch.external(
        PULSE, angle=(0.0, 0.0), polarisation=(0.6, 0.8j)
    ).members[0]
    formed = outside_amplitudes(member, GRID, PlaneWaveGrid(), index, SLOWNESS)
    pulse = np.where(GRID.active_mask, PULSE.build(GRID)[0, 0], 0.0) * math.sqrt(1.5)
    # The Jones vector is an optics-convention one: conjugated in the kernel's.
    expected = np.stack([-0.8j * pulse, 0.6 * pulse])[None]
    np.testing.assert_allclose(
        formed, expected, rtol=0, atol=1e-14 * np.max(np.abs(pulse))
    )
    refuse_wrap(member, formed, GRID, PlaneWaveGrid(), index, SLOWNESS)


# ----------------------------------------------------------------------- the refusals


@dataclasses.dataclass(frozen=True)
class _TwoColumns:
    """A pulse whose spectrum has two modal columns."""

    def build(self, grid):
        return np.ones((2, 1, grid.n_omega), dtype=complex)


def test_a_beam_the_grid_cannot_carry_is_refused():
    line = LineGrid(100e-6, 64)
    with pytest.raises(TranslationError, match="uniform in y"):
        outside_amplitudes(_member(20e-6, (0.0, 0.1)), GRID, line, INDEX, SLOWNESS)
    tilted = CrystalLaunch.external(PULSE, angle=(0.1, 0.0), polarisation="s")
    with pytest.raises(TranslationError, match="normal incidence"):
        outside_amplitudes(tilted.members[0], GRID, PlaneWaveGrid(), INDEX, SLOWNESS)
    odd = CrystalLaunch.external(_TwoColumns(), angle=(0.0, 0.0), polarisation="s")
    with pytest.raises(TranslationError, match="scalar"):
        outside_amplitudes(odd.members[0], GRID, PlaneWaveGrid(), INDEX, SLOWNESS)


def test_a_y_displacement_on_a_line_is_refused():
    member = _member(20e-6, displacement=(0.0, 1e-6))
    with pytest.raises(TranslationError, match="uniform in y"):
        outside_amplitudes(member, GRID, LineGrid(100e-6, 64), INDEX, SLOWNESS)


def _span(grid: TimeGrid) -> float:
    """The time window, s."""
    return float(grid.t[-1] - grid.t[0])


def _wrap(member, space, grid: TimeGrid = GRID) -> None:
    """Form a beam from air and hold it to the rules of the windows."""
    index = outside_index(AIR, grid)
    refuse_wrap(
        member,
        outside_amplitudes(member, grid, space, index, SLOWNESS),
        grid,
        space,
        index,
        SLOWNESS,
    )


def test_a_beam_that_would_wrap_is_refused():
    # In time: the front of a beam at theta arrives x sin(theta) / c late across its
    # footprint; at 0.2 rad and 200 um off the axis, 133 fs. In space: a displaced beam
    # at the edge, one a whole period away, which returns to the centre, and a wide one
    # on the axis. Each is written in closed form on periodic axes, so nothing cut from
    # the field would show it.
    fine = LineGrid(1e-3, 2700)
    for angle in (0.2, -0.2):
        with pytest.raises(TranslationError, match="delays the pulse front"):
            _wrap(_member(300e-6, angle), fine)
    coarse = LineGrid(1e-3, 256)
    for edge in (0.9e-3, -0.9e-3):
        with pytest.raises(TranslationError, match="reaches the window's edge"):
            _wrap(_member(100e-6, displacement=(edge, 0.0)), coarse)
    with pytest.raises(TranslationError, match="lies outside the window"):
        _wrap(_member(100e-6, displacement=(2e-3, 0.0)), coarse)
    with pytest.raises(TranslationError, match="reaches the window's edge"):
        _wrap(_member(600e-6), coarse)
    # The same beams inside the window pass.
    _wrap(_member(100e-6, displacement=(0.6e-3, 0.0)), coarse)
    _wrap(_member(50e-6, 0.2), fine)


def test_a_cartesian_beam_that_would_wrap_is_refused():
    space = FreeGrid(200e-6, 64, 100e-6, 32)
    with pytest.raises(TranslationError, match="lies outside the window"):
        _wrap(_member(20e-6, displacement=(0.0, 150e-6)), space)
    with pytest.raises(TranslationError, match="reaches the window's edge"):
        _wrap(_member(20e-6, displacement=(0.0, 80e-6)), space)
    _wrap(_member(20e-6, displacement=(140e-6, 0.0)), space)


@pytest.mark.parametrize("angle", [(0.1, 0.0), (0.0, 0.1), (-0.06, 0.08)])
@pytest.mark.parametrize("displacement", [(0.0, 0.0), (40e-6, -30e-6)])
def test_the_front_s_delay_is_measured_along_the_plane_of_incidence(
    angle, displacement
):
    # A Gaussian of waist w falls to 1e-6 of its peak at w sqrt(ln(1e6) / 2) from its
    # own centre, over cos(theta) in the plane of incidence: twice that, times
    # sin(theta) / c, is refused above half the time window. The footprint is read to
    # one node spacing beyond the last node inside it, so within two of the formula.
    # Two grids bracket the limit.
    waist = 40e-6
    space = FreeGrid(200e-6, 144, 200e-6, 144)
    sines = np.sin(angle)
    sine = float(np.hypot(*sines))
    reach = waist * math.sqrt(math.log(1e6) / 2) / math.sqrt(1 - sine**2)
    spacing = float(np.abs(sines).sum() / sine) * float(space.x[1] - space.x[0])
    member = _member(waist, angle, displacement=displacement)
    short, long = (
        FieldGrid.from_limits(1e-3, 800e-9, LIMITS, trange, fft_size="smooth")
        for trange in (106e-15, 124e-15)
    )
    assert _span(short) / 2 < 2 * reach * sine / C
    assert _span(long) / 2 > 2 * (reach + 2 * spacing) * sine / C
    with pytest.raises(TranslationError, match=r"angle .* delays the pulse front") as (
        refused
    ):
        _wrap(member, space, short)
    assert f"more than half of the {_span(short):.3g} s time window" in str(
        refused.value
    )
    _wrap(member, space, long)


SHORT_PULSE = GaussianPulse(wavelength=800e-9, fwhm=20e-15, energy=1e-6)
"""A pulse shorter than the delays of a diverged beam's front."""


def _diverged(waist, propz, angle=0.0, **beam) -> LaunchMember:
    """A 20 fs beam from outside, `propz` past its waist."""
    return CrystalLaunch.external(
        SpatialPulse(SHORT_PULSE, waist, propz=propz, **beam),
        angle=(angle, 0.0),
        polarisation="s",
    ).members[0]


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    ("waist", "propz", "angle"),
    [(5e-6, 5e-3, 0.0), (5e-6, 5e-3, 0.02), (5e-6, 10e-3, 0.0)],
)
def test_a_diverged_beam_that_would_wrap_is_refused(waist, propz, angle, sign):
    # In a window of 213 fs the edge of the footprint arrives 153, 199 and 307 fs after
    # the axis, or as long before it on the way to the waist.
    grid = FieldGrid.from_limits(1e-3, 800e-9, LIMITS, 150e-15)
    space = LineGrid(0.4 * propz, 4096)
    with pytest.raises(TranslationError, match=r"propz=.* curves the pulse front"):
        _wrap(_diverged(waist, sign * propz, angle), space, grid)


@pytest.mark.parametrize(
    ("m", "waist", "propz", "radius"),
    [
        (8, 10e-6, 0.393e-3, 0.7e-3),
        (20, 20e-6, 0.157e-3, 0.22e-3),
        (20, 30e-6, 1.06e-3, 0.66e-3),
    ],
)
def test_light_diffracted_off_a_steep_edge_is_held_to_the_window(
    m, waist, propz, radius
):
    # Within a Rayleigh range of the waist, where a Gaussian's front is nearly flat, the
    # light off the edge of these profiles arrives 207, 154 and 318 fs late; 5e-5, 7e-6
    # and 1e-4 of the energy lies outside this window of 213 fs.
    grid = FieldGrid.from_limits(1e-3, 800e-9, LIMITS, 150e-15)
    with pytest.raises(TranslationError, match="curves the pulse front"):
        _wrap(_diverged(waist, propz, m=m), LineGrid(radius, 8192), grid)


def test_a_beam_whose_front_fits_the_window_is_admitted():
    # 37 fs late at the edge of the footprint, in a window of 213 fs; the narrow beam at
    # its waist, whose front is flat; and a wide flat-topped one 1 mm past its waist,
    # deep in its near field, late by a fraction of a femtosecond.
    grid = FieldGrid.from_limits(1e-3, 800e-9, LIMITS, 150e-15)
    _wrap(_diverged(10e-6, 5e-3), LineGrid(1e-3, 2048), grid)
    _wrap(_diverged(5e-6, 0.0), LineGrid(100e-6, 256), grid)
    _wrap(_diverged(1e-3, 1e-3, m=20), LineGrid(1.5e-3, 4096), grid)


def test_a_round_beam_s_divergence_is_read_in_every_direction():
    # At normal incidence there is no plane of incidence, and the edge of the footprint
    # of a displaced round beam, 67 um from its centre, arrives 15 fs late.
    space = FreeGrid(120e-6, 128, 120e-6, 128)
    member = _diverged(5e-6, 0.5e-3, displacement=(20e-6, -30e-6))
    # exp(-(kappa' w)^2 / 2) of a round Gaussian's energy lies beyond kappa'.
    sine = math.sqrt(2 * math.log(1e6)) / 5e-6 / WAVENUMBER
    late = 0.5e-3 * (1 / math.sqrt(1 - sine**2) - 1) / C
    short, long = (
        FieldGrid.from_limits(1e-3, 800e-9, LIMITS, trange)
        for trange in (40e-15, 58e-15)
    )
    assert _span(short) / 4 < late < _span(long) / 4
    with pytest.raises(TranslationError, match="curves the pulse front"):
        _wrap(member, space, short)
    _wrap(member, space, long)


def test_the_two_delays_add_against_the_window():
    # Of a quarter of this window, 53 fs, the divergence takes 32 fs and the tilt 34 fs:
    # each alone would fit.
    grid = FieldGrid.from_limits(1e-3, 800e-9, LIMITS, 150e-15)
    index = outside_index(AIR, grid)
    space = LineGrid(1e-3, 4096)
    member = _diverged(10e-6, 5e-3, 0.03)
    formed = outside_amplitudes(member, grid, space, index, SLOWNESS)
    fluence = _node_fluence(sp_to_transverse(formed, index, grid, space), grid, space)
    delays = _front_delays(member, formed, fluence, space, index, grid)
    tilt, divergence = delays.tilt, delays.divergence
    assert max(tilt, divergence) < _span(grid) / 4 < tilt + divergence
    with pytest.raises(TranslationError, match="the pulse front"):
        _wrap(member, space, grid)


def test_the_delays_are_the_same_for_a_tilt_in_x_and_in_y():
    space = FreeGrid(120e-6, 64, 120e-6, 64)
    index = outside_index(AIR, GRID)
    delays = []
    for angle in ((0.1, 0.0), (0.0, 0.1)):
        beam = SpatialPulse(SHORT_PULSE, 20e-6, propz=0.5e-3)
        member = CrystalLaunch.external(beam, angle=angle, polarisation="s").members[0]
        formed = outside_amplitudes(member, GRID, space, index, SLOWNESS)
        fluence = _node_fluence(
            sp_to_transverse(formed, index, GRID, space), GRID, space
        )
        front = _front_delays(member, formed, fluence, space, index, GRID)
        delays.append((front.tilt, front.divergence))
    # One beam turned by a right angle on a square grid: rounding alone.
    np.testing.assert_allclose(delays[1], delays[0], rtol=1e-9)


@pytest.mark.parametrize("propz", [5e-3, -5e-3])
@pytest.mark.parametrize(("waist", "angle"), [(5e-6, 0.0), (5e-6, 0.02), (10e-6, 0.1)])
def test_the_predicted_delay_is_the_front_s_own(waist, propz, angle):
    # The mean arrival at the two ends of the footprint, formed in a window of 2.3 ps:
    # the tilt makes +x late and -x early; the divergence makes both late past the
    # waist and early before it.
    grid = FieldGrid.from_limits(1e-3, 800e-9, LIMITS, 1.6e-12)
    index = outside_index(AIR, grid)
    space = LineGrid(1e-3, 4096)
    member = _diverged(waist, propz, angle)
    formed = outside_amplitudes(member, grid, space, index, SLOWNESS)
    front = _front_delays(
        member,
        formed,
        _node_fluence(sp_to_transverse(formed, index, grid, space), grid, space),
        space,
        index,
        grid,
    )
    tilt, divergence = front.tilt, front.divergence
    # On a line, erfc(kappa' w / sqrt(2)) of a Gaussian's energy lies beyond kappa'.
    sine = math.sqrt(2) * float(erfcinv(1e-6)) / waist / WAVENUMBER
    expected = 5e-3 * (1 / math.sqrt(1 - sine**2) - 1) / C
    # The angle is read at a column, 1 % apart there.
    assert divergence == pytest.approx(expected, rel=0.03)
    nodes = np.fft.ifft(sp_to_transverse(formed, index, grid, space)[:, 1], axis=0)
    fluence = np.sum(np.fft.irfft(nodes, n=grid.n_t, axis=1) ** 2, axis=1)
    inside = np.flatnonzero(fluence > 1e-6 * np.max(fluence))
    waveforms = np.fft.irfft(nodes[inside[[0, -1]]], n=grid.n_t, axis=1) ** 2
    early, late = np.sum(waveforms * grid.t, axis=1) / np.sum(waveforms, axis=1)
    sign = math.copysign(1.0, propz)
    # The footprint ends where the fluence is 1e-6 of the peak, at kappa' w = 5.26; all
    # but 1e-6 of the energy lies within 4.89. The delay goes as the square, 16 % more,
    # and the 20 fs pulse's longer wavelengths, which diverge more, add 1 to 2 %.
    # The tilt is read at the farther end of the footprint; the nearer is up to 0.7 %
    # closer (theta_a times the divergence angle), and one node spacing is added.
    bound = 0.19 * divergence + 0.01 * tilt
    assert late == pytest.approx(sign * divergence + tilt, abs=bound)
    assert early == pytest.approx(sign * divergence - tilt, abs=bound)


def test_a_spread_super_gaussian_is_refused_by_its_own_width():
    # 5 mm past a 30 um waist an m = 4 beam is several times wider at 1e-6 of its peak
    # than a Gaussian's spreading law says, which would admit it in this time window.
    waist, propz, theta = 30e-6, 5e-3, 0.1
    member = _member(waist, theta, m=4, propz=propz)
    space = LineGrid(2.5e-3, 6000)
    spread = waist * math.hypot(1.0, 2 * propz / (WAVENUMBER * waist**2))
    width = 2 * spread * (math.log(1e6) / 2) ** (1 / 8) / math.cos(theta)
    law = width * math.sin(theta) / C
    assert law < _span(GRID) / 4
    with pytest.raises(TranslationError, match="delays the pulse front"):
        _wrap(member, space)
    wide = FieldGrid.from_limits(1e-3, 800e-9, LIMITS, 3e-12)
    _wrap(member, space, wide)


# ------------------------------------------------------------ the arrival in the window

SELLMEIER_SILICA = SellmeierGlass(
    name="fused silica",
    source="Malitson 1965",
    wavelength_range=(0.21e-6, 6.7e-6),
    citation="doi:10.1364/JOSA.55.001205",
    poles=((0.6961663, 0.0684043), (0.4079426, 0.1162414), (0.8974794, 9.896161)),
)
"""Fused silica with no loss: dispersion outside the crystal, and nothing else."""

ARRIVAL = FieldGrid.from_limits(1e-3, 800e-9, (450e-9, 1.7e-6), 600e-15)
"""A window of +-384 fs."""


def _held(pulse, angle=0.0, *, outside=AIR, grid: TimeGrid = ARRIVAL, **beam) -> None:
    """Hold a beam, of waist 68 um, to the windows, `outside` it, each pulse alone."""
    index, delay = outside_index(outside, grid), outside_group_delay(outside, grid)
    space = LineGrid(600e-6, 1024)
    waist = beam.pop("waist", 68e-6)
    member = CrystalLaunch.external(
        SpatialPulse(pulse, waist, **beam), angle=(angle, 0.0), polarisation="s"
    ).members[0]
    for one in crystal_launch._single_pulses(member):
        formed = outside_amplitudes(one, grid, space, index, delay)
        refuse_wrap(one, formed, grid, space, index, delay)


def _pulse(fwhm=30e-15, wavelength=800e-9, **keywords) -> GaussianPulse:
    return GaussianPulse(wavelength=wavelength, fwhm=fwhm, energy=1e-6, **keywords)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("delay", [250e-15, 300e-15])
def test_a_delayed_pulse_on_a_tilted_front_is_refused(delay, sign):
    # The front takes 185 fs of the half window's 384 fs and the 30 fs pulse 62 fs, so
    # that 250 and 300 fs of delay put its light at the other end of the window.
    with pytest.raises(TranslationError, match=r"delay and phases.*t0 nearer zero"):
        _held(_pulse(t0=sign * delay), 0.3)
    _held(_pulse(t0=sign * 100e-15), 0.3)
    _held(_pulse(t0=sign * delay), 0.0)


@pytest.mark.parametrize("kind", ["field", "envelope"])
def test_a_delay_of_a_whole_window_is_refused(kind):
    # The spectral phase of one whole window's delay brings the pulse back to t = 0, so
    # the field formed on the grid shows nothing.
    grid: TimeGrid = ARRIVAL
    if kind == "envelope":
        grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (450e-9, 1.7e-6), 600e-15)
    window = grid.n_t * grid.dt
    furthest = f"move its light by {window:.3g} s"
    late = _pulse(phases=(0.0, window))
    spectrum = late.build(grid)[0, 0]
    if grid.kind == "field":
        envelope = fourier.analytic_signal(fourier.inverse(spectrum, kind="field"))
    else:
        envelope = fourier.inverse(spectrum, kind="envelope")
    assert abs(grid.t[int(np.argmax(np.abs(envelope)))]) < 2 * grid.dt
    with pytest.raises(TranslationError, match=re.escape(furthest)):
        _held(late, grid=grid)
    # A measured pulse's phases count as well.
    with pytest.raises(TranslationError, match="the delay in the measured data"):
        _held(_measured_spectrum(phases=(0.0, window)), grid=grid)


def test_the_arrival_of_a_plane_wave_is_held_to_the_window():
    def held(delay):
        member = CrystalLaunch.external(
            _pulse(t0=delay), angle=(0.0, 0.0), polarisation="s"
        ).members[0]
        space, index = PlaneWaveGrid(), outside_index(AIR, ARRIVAL)
        formed = outside_amplitudes(member, ARRIVAL, space, index, SLOWNESS)
        refuse_wrap(member, formed, ARRIVAL, space, index, SLOWNESS)

    held(300e-15)
    # 62 fs of the pulse's own reach on 350 fs passes the 384 fs of the half window.
    with pytest.raises(TranslationError, match="t0 nearer zero"):
        held(350e-15)


OMEGA_0 = 2 * math.pi * C / 800e-9


def _record(
    centre=0.0,
    fwhm=30e-15,
    *,
    chirp=0.0,
    echo=(0.0, 0.0),
    floor=0.0,
    half=600e-15,
    **keywords,
):
    """A record from `-half` to `half` of a pulse at `centre`.

    `echo` is a second pulse's share of the peak power and its delay; `floor` the mean
    power of white noise within 1e15 rad/s of band about the carrier, over the peak's.
    """
    t = np.linspace(-half, half, 8001)

    def pulse(at):
        late = t - at
        envelope = np.exp(-2 * math.log(2) * (late / fwhm) ** 2)
        return envelope * np.cos(OMEGA_0 * late + chirp * late**2)

    field = pulse(centre) + math.sqrt(echo[0]) * pulse(centre + echo[1])
    if floor:
        noise = np.fft.rfft(np.random.default_rng(1).normal(size=t.size))
        omega = 2 * math.pi * np.fft.rfftfreq(t.size, t[1] - t[0])
        noise = np.fft.irfft(np.where(abs(omega - OMEGA_0) < 5e14, noise, 0), t.size)
        # The mean square of a field is half its power's, whose peak is 1 here.
        field += noise * math.sqrt(floor / 2 / np.mean(noise**2))
    return TimeDataPulse(t=t, field=field, energy=1e-6, **keywords)


def _measured_spectrum(
    delay=0.0, gdd=0.0, *, noise=False, floor=0.0, omega=None, **keywords
) -> DataPulse:
    """A 30 fs pulse's measured spectrum, its own phase a delay and a dispersion.

    Over a `floor` of the peak its density is noise, and its phase random near it.
    """
    if omega is None:
        omega = np.linspace(1.6e15, 3.1e15, 4000)
    offset = omega - OMEGA_0
    density = np.exp(-((offset * 30e-15) ** 2) / (4 * math.log(2)))
    phase = offset * delay + gdd / 2 * offset**2
    if noise:
        dark = density < 1e-12
        phase[dark] += np.random.default_rng(1).uniform(-3, 3, np.sum(dark))
    if floor:
        rng = np.random.default_rng(1)
        dark = density < 10 * floor
        phase[dark] = rng.uniform(-math.pi, math.pi, np.sum(dark))
        density += floor * rng.exponential(size=omega.size)
    return DataPulse.from_spectral_density(
        omega, density, phase, energy=1e-6, wavelength=800e-9, **keywords
    )


@pytest.mark.parametrize(
    ("pulse", "angle"),
    [
        (_record(250e-15), 0.3),
        (_record(300e-15), 0.3),
        (_record(-300e-15), 0.3),
        (_record(360e-15), 0.3),
        (_record(270e-15, t0=100e-15), 0.0),
        (PulseSum((_pulse(), _record(300e-15))), 0.3),
        (_measured_spectrum(300e-15), 0.3),
        (_measured_spectrum(300e-15, noise=True), 0.3),
        (dataclasses.replace(_measured_spectrum(300e-15), spectral_phase=None), 0.3),
    ],
    ids=[
        "record-250",
        "record-300",
        "record-early",
        "record-360",
        "record-and-t0",
        "record-in-a-sum",
        "spectrum",
        "spectrum-dark-noise",
        "spectrum-unwrapped",
    ],
)
def test_a_delay_held_by_measured_data_is_refused(pulse, angle):
    # 185 fs of front at 0.3 rad and 62 fs of the pulse leave 137 fs of the 384 fs that
    # half the window holds: 1.6e-4 to 0.26 of the light would lie at its other end.
    with pytest.raises(TranslationError, match="the delay in the measured") as refused:
        _held(pulse, angle)
    # The delay that the message names is the remedy.
    late = pulse.pulses[1] if isinstance(pulse, PulseSum) else pulse
    named = re.search(r"use t0=(\S+) s, which centres it", str(refused.value))
    assert named is not None
    _held(dataclasses.replace(cast("DataPulse", late), t0=float(named[1])), angle)


@pytest.mark.parametrize("kind", ["field", "envelope"])
def test_measured_data_centred_by_its_delay_is_admitted(kind):
    # The pulse arrives at the window's centre: its data's own delay or chirp and the
    # one stated, or the outside medium's, undo each other.
    grid: TimeGrid = ARRIVAL
    if kind == "envelope":
        grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (450e-9, 1.7e-6), 600e-15)
    for centre in (170e-15, 200e-15, 300e-15):
        _held(_record(centre, t0=-centre), grid=grid)
        _held(_record(centre, t0=-centre), 0.3, grid=grid)
        _held(_measured_spectrum(centre, t0=-centre), 0.3, grid=grid)
    _held(
        _measured_spectrum(gdd=1000e-30, phases=(0.0, 0.0, -1000e-30)), 0.3, grid=grid
    )
    with pytest.raises(TranslationError, match="the delay in the measured data"):
        _held(_record(300e-15), 0.3, grid=grid)


def test_a_plane_wave_of_a_recentred_record_is_admitted():
    t = np.linspace(0.0, 400e-15, 4001)
    late = t - 200e-15
    field = np.exp(-2 * math.log(2) * (late / 30e-15) ** 2) * np.cos(OMEGA_0 * late)
    record = TimeDataPulse(t=t, field=field, energy=1e-6, t0=-200e-15)
    member = CrystalLaunch.external(record, angle=(0.0, 0.0), polarisation="s").members[
        0
    ]
    space, index = PlaneWaveGrid(), outside_index(AIR, ARRIVAL)
    formed = outside_amplitudes(member, ARRIVAL, space, index, SLOWNESS)
    refuse_wrap(member, formed, ARRIVAL, space, index, SLOWNESS)


def test_a_chirp_held_by_measured_data_is_refused():
    # Centred, so that no delay helps; 4000 fs^2 stretch the 30 fs to 370 fs.
    chirped = _measured_spectrum(gdd=4000e-30)
    for pulse in (chirped, _record(fwhm=370e-15, chirp=1.2e26)):
        with pytest.raises(TranslationError, match="lasts on either side") as refused:
            _held(pulse, 0.2)
        assert "widen the window, or use phases that undo" in str(refused.value)
        assert "t0=" not in str(refused.value)
        assert "A spike of noise above a tenth of the peak" in str(refused.value)
    # Either remedy admits it.
    _held(dataclasses.replace(chirped, phases=(0.0, 0.0, -4000e-30)), 0.2)
    wide = FieldGrid.from_limits(1e-3, 800e-9, (450e-9, 1.7e-6), 1.2e-12)
    _held(chirped, 0.2, grid=wide)


def test_a_chirped_and_late_measured_pulse_is_told_both_remedies():
    late = _measured_spectrum(gdd=4000e-30, delay=100e-15)
    with pytest.raises(TranslationError, match="phases that undo") as refused:
        _held(late, 0.2)
    named = re.search(r"together with t0=(\S+) s", str(refused.value))
    assert named is not None
    delay = float(named[1])
    _held(dataclasses.replace(late, t0=delay, phases=(0.0, 0.0, -4000e-30)), 0.2)


FROG_AXIS = OMEGA_0 + 2 * math.pi * np.arange(-128, 128) / (256 * 2e-15)
"""The frequencies of a 256-point retrieval at 2 fs; those a pulse can have, below."""

SPECTROMETER_AXIS = 2 * math.pi * C / np.arange(1100e-9, 550e-9, -0.5e-9)


def _noisy(kind, floor, delay=0.0) -> DataPulse | TimeDataPulse:
    """A pulse over a noise floor, as one of three instruments gives it."""
    if kind == "record":
        return _record(delay, floor=floor)
    axis = SPECTROMETER_AXIS
    if kind == "frog":
        axis = FROG_AXIS[(FROG_AXIS > 1e15) & (FROG_AXIS < 4.4e15)]
    return _measured_spectrum(delay, floor=floor, omega=axis)


@pytest.mark.parametrize("floor", [1e-4, 1e-3, 1e-2])
@pytest.mark.parametrize("kind", ["record", "frog", "spectrometer"])
def test_a_noise_floor_is_not_the_pulse(kind, floor):
    # The noise reaches past the window's ends, 1e-3 to 0.1 of the energy there, as it
    # does in a run in a fibre. The pulse above it alone is held to the window.
    pulse = _noisy(kind, floor)
    for angle in (0.0, 0.2):
        _held(pulse, angle)
    with pytest.raises(TranslationError, match="use t0="):
        _held(_noisy(kind, floor, 300e-15), 0.2)


def test_a_noise_floor_is_not_the_pulse_on_the_other_grids(caplog):
    envelope = EnvelopeGrid.from_limits(1e-3, 800e-9, (450e-9, 1.7e-6), 600e-15)
    _held(_record(floor=1e-3), 0.2, grid=envelope)
    beam = SpatialPulse(_record(floor=1e-3), 12e-6)
    launch = CrystalLaunch.external(beam, angle=(0.03, -0.04), polarisation="s")
    with caplog.at_level(logging.WARNING, logger=LAUNCH_LOGGER):
        _realise(launch, SQUARE, grid=NARROW)
    assert len([one for one in caplog.records if one.name == LAUNCH_LOGGER]) == 1


LAUNCH_LOGGER = "solprop.translate.crystal_launch"


def _warned(caplog, *pulses, angle=0.0) -> list[str]:
    """What the launch of these pulses, one member each, says beyond the window."""
    launches = [
        CrystalLaunch.external(
            SpatialPulse(pulse, 40e-6), angle=(angle, 0.0), polarisation="s"
        )
        for pulse in pulses
    ]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=LAUNCH_LOGGER):
        _realise(sum(launches[1:], launches[0]), LineGrid(200e-6, 1024), grid=ARRIVAL)
    return [one.getMessage() for one in caplog.records if one.name == LAUNCH_LOGGER]


def test_measured_light_beyond_the_window_is_warned_about_once(caplog):
    # A second pulse of 9 % of the peak 600 fs away holds 0.09 / 1.09 of the energy.
    double = _record(half=900e-15, echo=(0.09, 600e-15))
    (message,) = _warned(caplog, double)
    assert message.startswith("0.083 of the energy")
    assert "noise floor, cut the record" in message
    assert "subtract the noise floor and taper the dark part of a spectrum" in message
    assert "second pulse outside the window, widen the window" in message
    # One warning for a launch of several members, with the largest share.
    (message,) = _warned(caplog, _record(floor=1e-3), double, _record())
    assert message.startswith("0.083 of the energy")
    # Either remedy is silent: the record cut to the pulse, and here its noise too.
    assert _warned(caplog, _record(half=300e-15)) == []
    assert len(_warned(caplog, _record(floor=1e-2))) == 1
    assert _warned(caplog, _record(floor=1e-2, half=300e-15)) == []


def test_measured_light_that_only_the_tilt_carries_out_is_warned_about(caplog):
    # A second pulse of 9 % 340 fs late lies inside the window's 384 fs on the axis; at
    # 0.2 rad the front puts it 44 fs later, and out, 65 um across, and at 0 rad not.
    double = _record(half=900e-15, echo=(0.09, 340e-15))
    assert _warned(caplog, double) == []
    (message,) = _warned(caplog, double, angle=0.2)
    share = float(message.split()[0])
    # 65 um at the footprint's 40.8 um waist on the face leave 7e-4 of a Gaussian's
    # fluence on one side, times 0.083; the pulse's own 30 fs raise that tenfold.
    assert 1e-4 < share < 5e-3


def test_faint_light_near_the_window_s_end_is_left_to_the_warning(caplog):
    # What exceeds a tenth of the peak ends 377 fs from the centre, inside the 384 fs;
    # and an echo of 1e-3 is not the pulse. Both put more than 1e-4 beyond the end.
    late = _record(250e-15, t0=100e-15)
    echo = _record(half=900e-15, echo=(1e-3, 360e-15))
    assert len(_warned(caplog, late)) == 1
    assert len(_warned(caplog, echo, angle=0.3)) == 1


def test_a_clean_measured_pulse_is_launched_in_silence(caplog):
    assert _warned(caplog, _record()) == []
    assert _warned(caplog, _record(), _measured_spectrum(), angle=0.2) == []
    # A stated pulse is not measured, whatever its length.
    assert _warned(caplog, _pulse(fwhm=300e-15)) == []


def test_a_long_measured_pulse_at_the_centre_is_admitted():
    # A tenth of the peak lies 146 fs from the centre, and 185 fs of front fit beside it
    # in the 384 fs. The stated pulse is not held to its own length at all.
    _held(_record(fwhm=160e-15), 0.3)
    _held(_pulse(fwhm=160e-15), 0.3)
    _held(_measured_spectrum(noise=True), 0.3)


def test_data_centred_beyond_the_window_are_told_to_lose_their_delay():
    # No t0 may exceed the half window, so that the remedy lies in the data. Five
    # windows of delay bring the pulse back to t = 0 on the grid.
    window = ARRIVAL.n_t * ARRIVAL.dt
    with pytest.raises(TranslationError, match="data whose own delay is taken out"):
        _held(_measured_spectrum(5 * window))


def test_dispersion_and_a_record_s_delay_are_added_with_their_signs():
    # Over 20 mm of silica 1300 nm arrives 367 fs early; a record 367 fs late undoes it.
    glass = SpatialMedium(material=SELLMEIER_SILICA)
    reach = {"outside": glass, "waist": 150e-6, "propz": 20e-3}
    t = np.linspace(-600e-15, 600e-15, 8001)

    def record(centre):
        late = t - centre
        envelope = np.exp(-2 * math.log(2) * (late / 30e-15) ** 2)
        field = envelope * np.cos(2 * math.pi * C / 1300e-9 * late)
        return TimeDataPulse(t=t, field=field, energy=1e-6)

    _held(record(367e-15), **reach)
    with pytest.raises(TranslationError, match="propz together centre the pulse"):
        _held(record(0.0), **reach)


@pytest.mark.parametrize("propz", [20e-3, -20e-3])
def test_dispersion_before_the_face_is_held_to_the_window(propz):
    # Over 20 mm of silica 1300 nm arrives 367 fs from the 800 nm reference, and an 8 fs
    # pulse at 800 nm is stretched to 105 fs, its spectrum's ends far later than that.
    glass = SpatialMedium(material=SELLMEIER_SILICA)
    grid = FieldGrid.from_limits(1e-3, 800e-9, (600e-9, 1.7e-6), 600e-15)
    for pulse in (_pulse(wavelength=1300e-9), _pulse(8e-15)):
        with pytest.raises(TranslationError, match=r"propz=.*a propz nearer zero"):
            _held(pulse, outside=glass, grid=grid, waist=150e-6, propz=propz)
    _held(_pulse(), outside=glass, grid=grid, waist=150e-6, propz=propz)


def test_a_chirp_that_the_outside_medium_undoes_is_admitted():
    # The two phases are added before their reach is read: a pulse stretched beyond the
    # window's half on its way, and short again at the face, does not wrap there.
    glass = SpatialMedium(material=SELLMEIER_SILICA)
    beta_2 = 36.1e-27  # s^2/m, fused silica at 800 nm (Malitson's formula)
    propz = 60e-3
    reach = {"outside": glass, "waist": 150e-6, "propz": propz}
    with pytest.raises(TranslationError, match="a propz nearer zero"):
        _held(_pulse(15e-15), **reach)
    _held(_pulse(15e-15, phases=(0.0, 0.0, -beta_2 * propz)), **reach)


@pytest.mark.parametrize("propz", [50e-3, -50e-3])
@pytest.mark.parametrize("material", ["Air", 1.0 + 0j])
def test_an_ordinary_beam_from_air_or_vacuum_keeps_to_the_window(material, propz):
    outside = SpatialMedium(material=material, pressure=1.0)
    _held(_pulse(), 0.1, outside=outside, propz=propz, waist=100e-6)


def test_a_beam_with_no_light_on_the_grid_does_not_wrap():
    # The launch refuses it for having no light; the rules here have nothing to judge.
    space = LineGrid(100e-6, 64)
    dark = np.zeros((64, 2, GRID.n_omega), dtype=complex)
    refuse_wrap(_member(20e-6, 0.1), dark, GRID, space, INDEX, SLOWNESS)


# -------------------------------------------------------------------------- the tiles


def test_column_tiles_cover_the_columns_once():
    tiles = list(column_tiles(GRID, 1000))
    n_active = int(np.count_nonzero(GRID.active_mask))
    covered = np.concatenate([np.arange(1000)[tile] for tile in tiles])
    assert np.array_equal(covered, np.arange(1000))
    sizes = [tile.stop - tile.start for tile in tiles]
    assert max(sizes) * n_active <= TILE_SAMPLES < (max(sizes) + 1) * n_active


def test_a_tile_holds_at_least_one_column(monkeypatch):
    monkeypatch.setattr(crystal_face, "TILE_SAMPLES", 1)
    assert list(column_tiles(GRID, 2)) == [slice(0, 1), slice(1, 2)]


def test_the_tiles_do_not_change_the_beam(monkeypatch):
    space = LineGrid(150e-6, 256)
    member = _member(30e-6, 0.1, "p", m=2, propz=1e-3)
    whole = outside_amplitudes(member, GRID, space, INDEX, SLOWNESS)
    field = sp_to_transverse(whole, INDEX, GRID, space)
    fluence = _node_fluence(whole, GRID, space)
    energy = equal_flux_energy(whole, GRID, space)
    monkeypatch.setattr(crystal_face, "TILE_SAMPLES", 1)
    monkeypatch.setattr(crystal_external, "TILE_SAMPLES", 1)
    tiled = outside_amplitudes(member, GRID, space, INDEX, SLOWNESS)
    # Vectorised loops may round a sample by its place in the array.
    for trial, expected in (
        (tiled, whole),
        (sp_to_transverse(whole, INDEX, GRID, space), field),
        (_node_fluence(whole, GRID, space), fluence),
        (equal_flux_energy(whole, GRID, space), energy),
    ):
        # The sums run over 256 columns or 242 bins, in another order.
        atol = 1e-13 * np.max(np.abs(expected))
        np.testing.assert_allclose(trial, expected, rtol=0, atol=atol)


def _peak(work) -> int:
    """tracemalloc's peak over one call, bytes."""
    tracemalloc.start()
    try:
        work()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("step", ["form", "transverse", "wrap"])
def test_a_beam_is_formed_in_the_memory_of_its_result(step):
    # Whole arrays of (b_s, b_p) or (E_x, E_y) take 32 B per column and bin. Beside
    # them there is one tile's work, at most 500 B per sample of the tile, and arrays
    # of one value per column. Formed whole, each step peaks near 300 B per sample.
    n_active = int(np.count_nonzero(GRID.active_mask))
    space = LineGrid(2e-3, 2 * (32 * TILE_SAMPLES // n_active))
    member = _member(200e-6, 0.05, m=2, propz=1e-3)
    formed = outside_amplitudes(member, GRID, space, INDEX, SLOWNESS)
    work = {
        "form": functools.partial(
            outside_amplitudes, member, GRID, space, INDEX, SLOWNESS
        ),
        "transverse": functools.partial(sp_to_transverse, formed, INDEX, GRID, space),
        "wrap": functools.partial(
            refuse_wrap, member, formed, GRID, space, INDEX, SLOWNESS
        ),
    }[step]
    bound = formed.nbytes + 500 * TILE_SAMPLES + 200 * space.n_columns
    assert _peak(work) <= bound


# ------------------------------------------------------------ through the entrance face

ENERGY = 1e-6
"""The energy `PULSE` requests: J/m on a line, J on a Cartesian grid."""

BBO = CrystalMedium.uniaxial(
    ordinary=OptmatGlass.from_model(default_model("BBO", axis="o")),
    extraordinary=OptmatGlass.from_model(default_model("BBO", axis="e")),
    chi2=np.zeros((3, 6)),
    form="d",
    source="no tensor",
    symmetry_tolerance=1e-12,
)

OPTIC_AXIS = Rotation.from_euler("yz", [40, 30], degrees=True).apply([0.0, 0.0, 1.0])
"""40 deg from z and 30 deg out of the x-z plane: s and p each meet both branches."""

TILTED_AXIS = CrystalOrientation(
    Rotation.from_euler("yz", [40, 30], degrees=True).as_matrix()
)
"""BBO turned so that principal axis 3, the optic axis, lies along `OPTIC_AXIS`."""

BIAXIAL = (
    biaxial_medium(1.74, 1.78, 1.86),
    CrystalOrientation(
        Rotation.from_euler("zxz", [25, 78, 20], degrees=True).as_matrix()
    ),
)
"""A crystal of three indices, no principal axis along z and both optic axes well off
it: they lie across principal axis 2."""

CONE = dataclasses.replace(THRESHOLDS, cutoff_fraction=1.5)
"""Test values: a cone that clears BBO's optic axis, 40 deg from z, on a fine grid."""

LINE = LineGrid(200e-6, 512)

NARROW = FieldGrid.from_limits(1e-3, 800e-9, (700e-9, 920e-9), 100e-15)
"""A few active bins, so that a Cartesian grid stays small."""

SQUARE = FreeGrid(48e-6, 64, 48e-6, 64)


def _realise(
    launch: CrystalLaunch,
    space: PlaneWaveGrid | FreeGrid = LINE,
    *,
    grid: TimeGrid = GRID,
    model: FaceModel = "fresnel",
    outside: SpatialMedium = AIR,
    medium: CrystalMedium = BBO,
    orientation: CrystalOrientation = TILTED_AXIS,
    **changes,
):
    """Realise a launch in a crystal behind a face; the state and the branch tables."""
    return crystal_launch_state(
        launch,
        grid,
        space,
        medium,
        orientation,
        thresholds=CONE,
        **{
            "entrance": Face(outside, model),
            "frame": CrystalFrame.branch("ordinary", wavelength=800e-9),
            **changes,
        },
    )


def _external(
    waist: float,
    angle: tuple[float, float] = (0.1, 0.0),
    polarisation: Literal["s", "p"] | tuple[complex, complex] = "s",
    **beam,
) -> CrystalLaunch:
    """A launch of one beam of `PULSE` from outside."""
    return CrystalLaunch.external(
        SpatialPulse(PULSE, waist, **beam), angle=angle, polarisation=polarisation
    )


@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
@pytest.mark.parametrize("polarisation", ["s", "p", (0.6, 0.8j)])
def test_external_launch_energy_applies_before_the_face(model, polarisation):
    # The request is the outside vector-flux energy before the face: what crosses is
    # the request, less the reflection of a Fresnel face, and the state carries it.
    realised, _ = _realise(_external(30e-6, polarisation=polarisation), model=model)
    (account,) = realised.members
    rounding = 1e-12 * ENERGY  # sums of about 1e5 positive terms
    assert account.crossed
    # The pulse's energy is its own spectrum's: the request to rounding.
    assert account.given == pytest.approx(ENERGY, rel=1e-12)
    assert account.launched.shape == (2, GRID.n_omega)
    inside = equal_flux_energy(realised.state, GRID, LINE)
    np.testing.assert_allclose(account.launched, inside, rtol=1e-12, atol=0)
    assert np.all(np.sum(account.launched, axis=1) > 0.1 * ENERGY)
    # Under Fresnel's face `reflected` comes from the reflected waves alone.
    balance = np.sum(account.launched) + account.reflected
    assert abs(balance - account.given) <= rounding
    if model == "reflectionless":
        assert abs(account.reflected) <= rounding
    else:
        # A bare BBO face at 0.1 rad: 4.6 to 6.2 % by branch (n_e to n_o).
        assert 0.04 * ENERGY < account.reflected < 0.07 * ENERGY
    # The per-component reading is low by sin^2(theta) of the p energy alone, to the
    # beam's angular spread (a waist of 30 um: about 1e-2 rad).
    p_share = {"s": 0.0, "p": 1.0}.get(cast("str", polarisation), 0.36)
    expected = ENERGY * (1 - p_share * math.sin(0.1) ** 2)
    assert account.component_energy == pytest.approx(expected, rel=2e-4)


def _incident_columns(space, grid, waist, angle, jones) -> np.ndarray:
    """The outside (E_x, E_y, E_z) of a Gaussian beam at each column and bin, kernel.

    Its closed-form spectrum about axes turned by SciPy's rotation, with the Jacobian
    k'_z / k_z, any one positive scale; zero where air does not propagate. Shape
    (n_columns, n_omega, 3).
    """
    q_x, q_y = (q[:, None] for q in crystal_columns(space))
    k_z_squared = (np.asarray(grid.omega) / C) ** 2 - q_x**2 - q_y**2
    k_z = np.sqrt(np.maximum(k_z_squared, 1.0))
    wave = np.stack([q_x + 0 * k_z, q_y + 0 * k_z, k_z], axis=-1)
    sines = np.sin(angle)
    axis = np.array([*sines, math.sqrt(1 - np.sum(sines**2))])
    turn = np.cross([0.0, 0.0, 1.0], axis)
    to_lab = Rotation.from_rotvec(
        turn / np.linalg.norm(turn) * math.acos(axis[2])
    ).as_matrix()
    kappa_1, kappa_2, along = np.moveaxis(wave @ to_lab, -1, 0)
    own = np.stack(
        [
            np.full(k_z.shape, complex(jones[0])),
            np.full(k_z.shape, complex(jones[1])),
            -(kappa_1 * jones[0] + kappa_2 * jones[1]) / along,
        ],
        axis=-1,
    )
    shape = np.exp(-(kappa_1**2 + kappa_2**2) * waist**2 / 4) * along / k_z
    origin = np.exp(-1j * (q_x * float(space.x[0]) + q_y * float(space.y[0])))
    scale = PULSE.build(grid)[0, 0] * shape * origin * (k_z_squared > 0)
    return np.conj(own @ to_lab.T) * scale[..., None]


def _tangential(wave, electric, omega) -> np.ndarray:
    """(E_x, E_y, H_x, H_y) of plane waves, H in units of E: k x E c / omega."""
    magnetic = np.cross(wave, electric) * (C / omega)[..., None]
    return np.concatenate([electric[..., :2], magnetic[..., :2]], axis=-1)


@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
@pytest.mark.parametrize(
    ("space", "grid", "waist", "angle", "crystal"),
    [
        (LINE, GRID, 30e-6, (0.1, 0.0), (BBO, TILTED_AXIS)),
        (SQUARE, NARROW, 12e-6, (0.03, -0.04), (BBO, TILTED_AXIS)),
        (LINE, GRID, 30e-6, (0.1, 0.0), BIAXIAL),
    ],
    ids=["line", "cartesian", "biaxial"],
)
def test_the_launched_amplitudes_are_the_continuous_fields(
    model, space, grid, waist, angle, crystal
):
    # The state itself, sign and phase, against the continuity of E_x, E_y, H_x and
    # H_y with two reflected waves at every sample: an elliptical beam, s and p
    # together, off the principal planes. One positive number scales the reference: the
    # request over its own incident flux.
    jones = (0.6, 0.8j)
    realised, tables = _realise(
        _external(waist, angle, jones),
        space,
        grid=grid,
        model=model,
        medium=crystal[0],
        orientation=crystal[1],
        frame=CrystalFrame.branch("slow", wavelength=800e-9),
    )
    incident = _incident_columns(space, grid, waist, angle, jones)
    box = product_box(space, CONE.product_margin)
    column, position = np.nonzero(
        tables.admitted & box[:, None] & np.any(incident != 0, axis=-1)
    )
    omega = np.asarray(grid.omega)[position]
    q_x, q_y = (q[column] for q in crystal_columns(space))
    k_z = np.sqrt((omega / C) ** 2 - q_x**2 - q_y**2)
    forward = np.stack([q_x, q_y, k_z], axis=-1)
    backward = np.stack([q_x, q_y, -k_z], axis=-1)
    # Any two unit fields across k serve as the outside pair: the maps turn with them.
    first = np.cross(forward, [0.3, 1.0, 0.2])
    first /= np.linalg.norm(first, axis=-1, keepdims=True)
    second = np.cross(forward, first) * (C / omega)[:, None]
    # The branches' own fields and roots, the magnetic part by curl.
    branches = [
        _tangential(
            np.stack([q_x, q_y, tables.k_z[column, j, position]], axis=-1),
            tables.field_map[column, :, j, position],
            omega,
        )
        for j in range(2)
    ]
    reflected = [
        _tangential(backward, np.cross(backward, unit) * (C / omega)[:, None], omega)
        for unit in (first, second)
    ]
    pair = np.stack([_tangential(forward, unit, omega) for unit in (first, second)], -1)
    matrix = np.stack([*branches, -reflected[0], -reflected[1]], axis=-1)
    # Per unit equal-flux amplitude: over sqrt(eta), eta = c k_z / omega.
    eta = C * k_z / omega
    crossing = np.linalg.solve(matrix, pair)[:, :2] / np.sqrt(eta)[:, None, None]
    if model == "reflectionless":
        left, _, right = np.linalg.svd(crossing)
        crossing = left @ right
    field = incident[column, position]
    b = np.sqrt(eta)[:, None] * np.stack(
        [np.sum(field * unit, axis=-1) for unit in (first, second)], axis=-1
    )
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind="field")
    measure = np.asarray(space.spectral_weights)[column] * weights[position]
    energy = 0.5 * EPS0 * C * np.sum(measure * np.sum(np.abs(b) ** 2, axis=-1))
    expected = np.zeros_like(realised.state)
    expected[column, :, position] = np.einsum("nij,nj->ni", crossing, b)
    expected *= math.sqrt(ENERGY / energy)
    # Both branches hold a good share, so that neither is compared with nothing.
    peaks = np.max(np.abs(expected), axis=(0, 2))
    assert np.min(peaks) > 0.05 * np.max(peaks)
    # Some tens of rounding units of a phase of up to 1e3 rad.
    np.testing.assert_allclose(
        realised.state, expected, rtol=0, atol=1e-11 * np.max(peaks)
    )
    # The reflected waves' energy closes the account, for two tilts too.
    (account,) = realised.members
    balance = np.sum(account.launched) + account.reflected
    assert balance == pytest.approx(ENERGY, rel=1e-12)


@pytest.mark.parametrize("branch", [0, 1])
def test_fresnel_normal_incidence_on_one_branch_is_the_textbook_transmittance(branch):
    # At q = 0 a Jones vector along a branch's own transverse field crosses onto that
    # branch alone, with 4 n / (1 + n)^2 at the carrier bin.
    space = PlaneWaveGrid()
    _, tables = _realise(CrystalLaunch.slow(PULSE), space)
    along = tables.field_map[0, :2, branch, CARRIER]
    launch = CrystalLaunch.external(
        PULSE, angle=(0.0, 0.0), polarisation=(complex(along[0]), complex(along[1]))
    )
    realised, _ = _realise(launch, space)
    state = realised.state[0, :, CARRIER]
    # Rounding of the branches' transverse orthogonality at q = 0.
    assert abs(state[1 - branch]) <= 1e-12 * abs(state[branch])
    n = float(tables.k_z[0, branch, CARRIER]) / WAVENUMBER
    # Off the active band the pulse is cut before the request is met.
    spectrum = np.where(GRID.active_mask, PULSE.build(GRID)[0, 0], 0.0)
    weights = fourier.energy_weights(GRID.n_omega, GRID.dt, kind="field")
    before = 0.5 * EPS0 * C * np.sum(weights * np.abs(spectrum) ** 2)
    incident = abs(spectrum[CARRIER]) ** 2 * ENERGY / before
    transmittance = abs(state[branch]) ** 2 / incident
    assert transmittance == pytest.approx(4 * n / (1 + n) ** 2, rel=1e-12)


def test_an_external_member_needs_an_entrance():
    inside = CrystalLaunch.ordinary(SpatialPulse(PULSE, 30e-6))
    with pytest.raises(TranslationError, match=r"entrance=Face\(\.\.\.\)"):
        _realise(inside + _external(30e-6), entrance=None)


@pytest.mark.parametrize(
    ("beam", "angle", "space", "match"),
    [
        (PULSE, (0.1, 0.0), PlaneWaveGrid(), "normal incidence"),
        (SpatialPulse(PULSE, 30e-6), (0.0, 0.1), LINE, "uniform in y"),
        (PULSE, (0.0, 0.0), LINE, "from outside is a temporal"),
        (SpatialPulse(PULSE, 30e-6), (0.0, 0.0), PlaneWaveGrid(), "is a SpatialPulse"),
        # The rules of the windows are applied, before anything is cut.
        (SpatialPulse(PULSE, 90e-6), (0.0, 0.0), LINE, "window's edge at the face"),
    ],
)
def test_an_external_member_the_grid_cannot_carry_is_refused(beam, angle, space, match):
    launch = CrystalLaunch.external(beam, angle=angle, polarisation="s")
    with pytest.raises(TranslationError, match=match):
        _realise(launch, space)


BAND_END = "beyond the grid's transverse band"
"""The refusal of light that no column of the grid stands for."""

GRAZING_COLUMN = r"falls on grazing.*Change the window by a fraction of a wavelength"
"""The refusal of a grid whose columns misread a steep beam."""


@pytest.mark.parametrize(
    ("angle", "match"),
    [
        (0.25, "outside the product box"),
        (-0.25, "outside the product box"),
        (0.4, "outside the product box"),
        (0.6, BAND_END),
        (-1.2, BAND_END),
    ],
)
def test_a_tilt_beyond_the_grid_s_band_is_refused(angle, match):
    # At 800 nm the grid's columns end at 0.52 rad and its box at 0.25. Between them the
    # columns hold what the box cuts; past them the beam's own light is counted.
    space = LineGrid(100e-6, 250)
    band = float(np.max(np.abs(space.k_x))) / WAVENUMBER
    assert math.sin(0.4) < band < math.sin(0.6)
    with pytest.raises(TranslationError, match=match):
        _realise(_external(20e-6, (angle, 0.0)), space)
    _realise(_external(20e-6, (math.copysign(0.05, angle), 0.0)), space)


TWO_COLOURS = PulseSum(
    (
        GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-6),
        GaussianPulse(wavelength=2400e-9, fwhm=80e-15, energy=1e-6),
    )
)
CONSTANT = uniaxial_medium(1.66, 1.55)
"""A dispersionless crystal: BBO's index model stops short of this band's far edge."""

TWO_COLOUR_GRID = FieldGrid.from_limits(1e-3, 800e-9, (600e-9, 3.2e-6), 600e-15)


@pytest.mark.parametrize("angle", [0.28, 0.29, 0.3, 0.31, 0.32, -0.3])
def test_a_colour_off_the_grid_is_refused(angle):
    # At a spacing of 1.5 um the columns end at 0.27 rad for 800 nm, and the box holds
    # 2400 nm beyond 0.32: the grid shows a whole beam, of one colour. The other counts
    # in full, half of the energy.
    launch = CrystalLaunch.external(
        SpatialPulse(TWO_COLOURS, 40e-6), angle=(angle, 0.0), polarisation="s"
    )
    coarse = LineGrid(300e-6, 400)
    with pytest.raises(TranslationError, match=f"{BAND_END}.*more finely"):
        _realise(launch, coarse, grid=TWO_COLOUR_GRID, medium=CONSTANT)
    index = outside_index(AIR, TWO_COLOUR_GRID)
    lost = [
        _unreached(one, TWO_COLOUR_GRID, coarse, index)
        for one in crystal_launch._single_pulses(launch.members[0])
    ]
    # At 0.28 rad 1 % of the blue beam is still on the last columns.
    assert 0.98 < lost[0][0] < 1.0 + 1e-4
    assert lost[0][1] == 0.0 and lost[1] == pytest.approx((0.0, 0.0), abs=1e-12)


def test_the_lost_share_is_of_the_flux_in_a_dispersive_medium():
    # The index rises from 1.2 to 1.5 across this pulse's band, whose shorter half the
    # coarse grid holds: the flux takes the index, as on the columns of a fine grid.
    omega = np.asarray(GRID.omega)
    index = np.where(GRID.active_mask, 1.2 + 0.3 * (omega < OMEGA_0), 1.0)
    member = CrystalLaunch.external(
        SpatialPulse(PULSE, 60e-6), angle=(0.3, 0.0), polarisation="s"
    ).members[0]
    formed = outside_amplitudes(member, GRID, LineGrid(300e-6, 1600), index, SLOWNESS)
    per_column = np.sum(np.abs(formed) ** 2, axis=1) @ fourier.energy_weights(
        GRID.n_omega, GRID.dt, kind="field"
    )
    # The ends lie midway between the two colours' columns, clear of both.
    coarse = LineGrid(300e-6, 592)
    fine_q = crystal_columns(LineGrid(300e-6, 1600))[0]
    ends = crystal_columns(coarse)[0]
    outside = (fine_q > ends.max()) | (fine_q < ends.min())
    expected = np.sum(per_column[outside]) / np.sum(per_column)
    lost = _unreached(member, GRID, coarse, index)
    # Weighed alike, the bins beyond would hold 0.375 of the light.
    assert expected == pytest.approx(0.429, abs=1e-3)
    assert lost[0] == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize(
    ("wavelength", "budget", "removed"),
    [(800e-9, 0.9, None), (1200e-9, 0.9, None), (2400e-9, 0.0, 0.0)],
)
def test_no_colour_of_a_sum_is_admitted_for_another_s_sake(wavelength, budget, removed):
    # 800 nm is on no column, 1200 nm on columns that the product box cuts, and 2400 nm
    # is launched: each is refused or not as it is alone, whatever stands beside it.
    one = GaussianPulse(wavelength=wavelength, fwhm=80e-15, energy=1e-6)
    red = TWO_COLOURS.pulses[1]
    for pulse in (one, PulseSum((red, one)), PulseSum((red, PulseSum((red, one))))):
        launch = CrystalLaunch.external(
            SpatialPulse(pulse, 40e-6), angle=(0.3, 0.0), polarisation="s"
        )
        work = functools.partial(
            _realise,
            launch,
            LineGrid(300e-6, 400),
            grid=TWO_COLOUR_GRID,
            medium=CONSTANT,
            launch_budget=budget,
        )
        if removed is None:
            with pytest.raises(TranslationError, match="above the launch budget"):
                work()
        else:
            assert work()[0].removed_share < 1e-9


def test_a_beam_without_light_in_the_band_loses_nothing():
    member = CrystalLaunch.external(
        SpatialPulse(_OneBin(0.0), 20e-6), angle=(0.6, 0.0), polarisation="s"
    ).members[0]
    assert _unreached(member, GRID, LineGrid(100e-6, 250), INDEX) == (0.0, 0.0)


def test_two_colours_are_launched_whole_on_a_fine_grid():
    launch = CrystalLaunch.external(
        SpatialPulse(TWO_COLOURS, 40e-6), angle=(0.3, 0.0), polarisation="s"
    )
    realised, _ = _realise(
        launch,
        LineGrid(300e-6, 1200),
        grid=TWO_COLOUR_GRID,
        model="reflectionless",
        medium=CONSTANT,
    )
    per_bin = np.sum(realised.members[0].launched, axis=0)
    blue = np.asarray(TWO_COLOUR_GRID.omega) > 2 * math.pi * C / 1200e-9
    # Each has its own request, whatever its divergence takes from its flux; the two
    # spectra overlap at 1200 nm by some 1e-9.
    assert np.sum(per_bin[blue]) == pytest.approx(1e-6, rel=1e-7)
    assert np.sum(per_bin[~blue]) == pytest.approx(1e-6, rel=1e-7)
    account = realised.members[0]
    assert account.given == pytest.approx(np.sum(per_bin), rel=1e-12)


def test_a_broadband_pulse_clipped_by_the_band_is_refused():
    # The columns end at 596 nm at this angle, inside the pulse's spectrum. What they
    # miss is what four times as many columns of the same period hold beyond them.
    member = CrystalLaunch.external(
        SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=4e-15, energy=1e-6), 60e-6),
        angle=(0.2, 0.0),
        polarisation="p",
    ).members[0]
    coarse, fine = LineGrid(300e-6, 400), LineGrid(300e-6, 1600)
    with pytest.raises(TranslationError, match=f"{BAND_END}.*more finely"):
        _realise(CrystalLaunch((member,)), coarse)
    q_x, _ = crystal_columns(fine)
    ends = crystal_columns(coarse)[0]
    power = np.sum(
        np.abs(outside_amplitudes(member, GRID, fine, INDEX, SLOWNESS)) ** 2, axis=1
    )
    energy = power @ fourier.energy_weights(GRID.n_omega, GRID.dt, kind="field")
    # A column stands for half a spacing on either side, so half of the last one is
    # beyond its own wavenumber, where the count begins.
    beyond = 0.5 * ((q_x > ends.max()) * 1.0 + (q_x >= ends.max()))
    beyond += 0.5 * ((q_x < ends.min()) * 1.0 + (q_x <= ends.min()))
    expected = beyond @ energy / energy.sum()
    assert 1e-3 < expected < 0.1
    lost = _unreached(member, GRID, coarse, INDEX)
    # The trapezoid rule at the band's end.
    assert lost == pytest.approx((expected, 0.0), rel=0.02)


@dataclasses.dataclass(frozen=True)
class _OneBin:
    """Light at the carrier bin alone."""

    amplitude: float = 1.0

    def build(self, grid):
        spectrum = np.zeros((1, 1, grid.n_omega), dtype=complex)
        spectrum[..., _carrier(grid)] = self.amplitude
        return spectrum


def _exact_lost(space, m, waist, angle, jones) -> tuple[float, float]:
    """The same shares at the carrier, integrated over laboratory directions.

    Directions (sin a, cos a sin b, cos a cos b), of solid angle cos a da db, on a
    uniform grid of midpoints about the axis; b = 0 on a line. A plane wave at theta'
    from the axis has the flux cos^2(theta') |E'|^2 S^2 per unit solid angle (one
    factor from the flux, one from d^2 kappa'), and per unit angle on a line.
    """
    line = isinstance(space, LineGrid)
    sines = np.sin(angle)
    axis = np.array([*sines, math.sqrt(1 - np.sum(sines**2))])
    turn = np.cross([0.0, 0.0, 1.0], axis)
    to_lab = Rotation.from_rotvec(
        turn / np.linalg.norm(turn) * math.acos(axis[2])
    ).as_matrix()
    reach = min(math.pi / 2, (9.0 if m == 1 else 40.0) / (WAVENUMBER * waist))
    # The grid's axes tighten towards x, so the reach in b is the wider.
    centre_a = math.asin(axis[0])
    centre_b = math.atan2(axis[1], axis[2])
    n = 200_000 if line else 1600
    span = (np.arange(n) + 0.5) / n * 2 - 1
    a = centre_a + reach * span[:, None]
    b = np.zeros(1) if line else centre_b + reach / math.cos(centre_a) * span
    wave = np.stack(
        np.broadcast_arrays(np.sin(a), np.cos(a) * np.sin(b), np.cos(a) * np.cos(b)),
        axis=-1,
    )
    across_1, across_2, along = np.moveaxis(wave @ to_lab, -1, 0)
    safe = np.where(along > 1e-3, along, 1.0)
    longitudinal = np.abs(across_1 * jones[0] + across_2 * jones[1]) ** 2 / safe**2
    shape = _spectrum(WAVENUMBER * waist * np.hypot(across_1, across_2), m, line=line)
    flux = np.where(along > 1e-3, along**2 * (1 + longitudinal) * shape**2, 0.0)
    if not line:
        flux = flux * np.cos(a)
    q_x, q_y = crystal_columns(space)
    beyond = np.zeros(flux.shape, dtype=bool)
    for q, component in ((q_x, 0), (q_y, 1))[: 1 if line else 2]:
        beyond |= WAVENUMBER * wave[..., component] > q.max()
        beyond |= WAVENUMBER * wave[..., component] < q.min()
    behind = wave[..., 2] <= 0
    total = np.sum(flux)
    return float(np.sum(flux[beyond & ~behind]) / total), float(
        np.sum(flux[behind]) / total
    )


@pytest.mark.parametrize(
    ("space", "m", "waist", "angle"),
    [
        (LineGrid(200e-6, 400), 1, 10e-6, (0.36, 0.0)),
        (LineGrid(200e-6, 400), 1, 10e-6, (-0.36, 0.0)),
        (LineGrid(200e-6, 400), 4, 20e-6, (0.36, 0.0)),
        (LineGrid(200e-6, 1200), 1, 3e-6, (1.4, 0.0)),
        (LineGrid(200e-6, 1200), 4, 4e-6, (-1.35, 0.0)),
        (LineGrid(200e-6, 400), 1, 1e-6, (1.4, 0.0)),  # both, of which some twice
        (FreeGrid(60e-6, 100, 60e-6, 80), 1, 8e-6, (0.3, -0.18)),
        (FreeGrid(60e-6, 100, 60e-6, 80), 1, 8e-6, (-0.1, 0.24)),
        (FreeGrid(60e-6, 100, 60e-6, 80), 3, 10e-6, (0.27, 0.15)),
        (FreeGrid(30e-6, 200, 30e-6, 200), 1, 3e-6, (0.9, -0.62)),
    ],
)
@pytest.mark.parametrize("jones", [(1.0, 0.0), (0.6, 0.8j)])
def test_the_light_no_column_holds_is_counted(space, m, waist, angle, jones):
    # Past the last columns and past grazing, against an integral over laboratory
    # directions, whose midpoints blur each limit by some steps in 1600: 3 %.
    member = CrystalLaunch.external(
        SpatialPulse(_OneBin(), waist, m=m), angle=angle, polarisation=jones
    ).members[0]
    lost = _unreached(member, GRID, space, INDEX)
    exact = _exact_lost(space, m, waist, angle, jones)
    assert max(exact) > 1e-8
    assert lost == pytest.approx(exact, rel=0.03, abs=1e-14)


def test_light_past_grazing_is_refused_by_name():
    # 3e-5 of a 3 um waist at 1.4 rad travels away from the face: no sampling helps.
    space = LineGrid(100e-6, 900)
    launch = _external(3e-6, (1.4, 0.0))
    with pytest.raises(TranslationError, match=r"past grazing.*smaller angle"):
        _realise(launch, space, grid=NARROW)


STEEP_GRID = EnvelopeGrid.from_limits(1e-3, 800e-9, (700e-9, 920e-9), 600e-15)
"""A grid with a bin at 800 nm, where 200 um is 250 wavelengths."""

ON_GRAZING = LineGrid(100e-6, 1110)
"""A window with a column at grazing for 800 nm, to rounding."""

NEXT_TO_GRAZING = LineGrid(100e-6 * (1 + 1e-12), 1110)
"""The same with that column just short of it, its cosine to the axis 1.4e-6."""

OFF_GRAZING = LineGrid(100.1e-6, 1110)
"""The same with no column there."""

STEEP_SQUARE_GRID = EnvelopeGrid.from_limits(1e-3, 800e-9, (770e-9, 832e-9), 400e-15)
STEEP_PULSE = GaussianPulse(wavelength=800e-9, fwhm=150e-15, energy=1e-6)
CLOSE_COLOURS = PulseSum(
    tuple(
        GaussianPulse(wavelength=wavelength, fwhm=80e-15, energy=1e-6)
        for wavelength in (800e-9, 760e-9)
    )
)


def _steep(
    pulse,
    waist: float,
    angle: tuple[float, float],
    polarisation: Literal["s", "p"] | tuple[complex, complex] = "p",
) -> LaunchMember:
    """A tightly focused beam from outside at a large angle."""
    return CrystalLaunch.external(
        SpatialPulse(pulse, waist), angle=angle, polarisation=polarisation
    ).members[0]


def _launch_steep(member, space, *, grid=STEEP_GRID, budget=0.0):
    """Launch a member into a dispersionless crystal that carries all of its light."""
    realised, _ = crystal_launch_state(
        CrystalLaunch((member,)),
        grid,
        space,
        uniaxial_medium(1.6, 1.5),
        GLASS_AXIS_Y,
        frame=CrystalFrame.branch("slow", wavelength=800e-9),
        thresholds=WIDE,
        entrance=Face(AIR, "reflectionless"),
        launch_budget=budget,
    )
    return realised


def _launched_and_own(realised, member, space, grid=STEEP_GRID):
    """The launched and the beam's own share of the energy in each active bin.

    The pulses of a sum are of equal energy, each scaled to it before they are added.
    """
    index = outside_index(AIR, grid)

    def held(spectrum) -> np.ndarray:
        energy = _beam_energy(member, grid, space, index, spectrum)
        assert energy is not None
        return energy.whole - energy.band - energy.grazing

    spectra = [
        pulse_spectrum(pulse, grid)
        for pulse in crystal_launch._flattened(member.beam.temporal)
    ]
    own = held(sum(one / math.sqrt(np.sum(held(one))) for one in spectra))
    launched = np.sum(realised.members[0].launched, axis=0)[grid.active_mask]
    return launched / np.sum(launched), own / np.sum(own)


@pytest.mark.parametrize(
    ("pulse", "waist", "angle", "budget"),
    [
        # Unrefused, the bins' energies are off by 9e-6 and more, under shares of
        # 2e-10, 4e-7 and 4e-7.
        (PULSE, 3e-6, 1.3, 0.0),
        (PULSE, 2e-6, 1.25, 1e-6),
        (CLOSE_COLOURS, 2e-6, 1.25, 1e-6),
    ],
)
def test_a_column_on_grazing_is_refused(pulse, waist, angle, budget):
    member = _steep(pulse, waist, (angle, 0.0))
    with pytest.raises(TranslationError, match=GRAZING_COLUMN):
        _launch_steep(member, NEXT_TO_GRAZING, budget=budget)


@pytest.mark.parametrize(
    ("grid", "space", "pulse", "waist", "angle"),
    [
        (STEEP_GRID, ON_GRAZING, PULSE, 3e-6, 1.3),
        (STEEP_SQUARE_GRID, FreeGrid(12e-6, 140, 8e-6, 48), STEEP_PULSE, 1.5e-6, 1.0),
    ],
)
def test_a_column_at_cutoff_takes_no_energy(grid, space, pulse, waist, angle):
    # On k_z = 0 to rounding, |b|^2 would be some 1e7 of its neighbours' and take the
    # energy of the other bins: left dark, it costs the sum less than 1e-7.
    member = _steep(pulse, waist, (angle, 0.0))
    realised = _launch_steep(member, space, grid=grid)
    launched, own = _launched_and_own(realised, member, space, grid)
    assert np.sum(np.abs(launched - own)) < 1e-6
    at = int(np.argmin(np.abs(np.asarray(grid.omega) - OMEGA_0)))
    q = np.hypot(*crystal_columns(space))
    cutoff = np.abs(q - grid.omega[at] / C) < 1e-12 * q.max()
    assert np.any(cutoff) and not np.any(realised.state[cutoff][..., at])


@pytest.mark.parametrize(
    ("pulse", "waist", "angle", "budget"),
    [
        (PULSE, 3e-6, 1.3, 0.0),
        # At a budget of 1e-6 the columns next to grazing are still off by 2e-6.
        (CLOSE_COLOURS, 2e-6, 1.25, 1e-5),
    ],
)
def test_a_window_changed_by_a_thousandth_is_admitted(pulse, waist, angle, budget):
    member = _steep(pulse, waist, (angle, 0.0))
    realised = _launch_steep(member, OFF_GRAZING, budget=budget)
    launched, own = _launched_and_own(realised, member, OFF_GRAZING)
    allowed = max(budget, 1e-6)
    assert np.sum(np.abs(launched - own)) < allowed
    (account,) = realised.members
    assert np.sum(account.launched) == pytest.approx(account.given, rel=1e-12)


def test_two_steep_colours_keep_their_energies():
    member = _steep(CLOSE_COLOURS, 2e-6, (1.25, 0.0))
    realised = _launch_steep(member, OFF_GRAZING, budget=1e-5)
    per_bin = np.sum(realised.members[0].launched, axis=0)
    blue = np.asarray(STEEP_GRID.omega) > 2 * math.pi * C / 780e-9
    # Each has its request, but for the overlap of their spectra at 780 nm.
    assert np.sum(per_bin[blue]) == pytest.approx(1e-6, rel=5e-4)
    assert np.sum(per_bin[~blue]) == pytest.approx(1e-6, rel=5e-4)


def test_a_grazing_column_along_y_names_that_window():
    member = _steep(STEEP_PULSE, 1.5e-6, (0.0, 1.0))
    space = FreeGrid(8e-6, 48, 12e-6 * (1 + 1e-12), 140)
    match = r"Change the window along y by a fraction of a wavelength"
    with pytest.raises(TranslationError, match=match) as refused:
        _launch_steep(member, space, grid=STEEP_SQUARE_GRID)
    assert "sampling" not in str(refused.value)


def test_a_column_on_grazing_is_refused_on_cartesian_axes():
    # 24 um is 30 wavelengths, and here just more; 24.2 um is not a whole number.
    member = _steep(STEEP_PULSE, 1.5e-6, (1.0, 0.0))
    hit, missed = (FreeGrid(r, 140, 8e-6, 48) for r in (12e-6 * (1 + 1e-12), 12.1e-6))
    with pytest.raises(TranslationError, match=r"Change the window along x by"):
        _launch_steep(member, hit, grid=STEEP_SQUARE_GRID)
    realised = _launch_steep(member, missed, grid=STEEP_SQUARE_GRID)
    launched, own = _launched_and_own(realised, member, missed, STEEP_SQUARE_GRID)
    assert np.sum(np.abs(launched - own)) < 1e-6


def test_an_ordinary_steep_beam_is_admitted_beside_a_grazing_column():
    # Its cone reaches grazing, with no light there to speak of.
    member = _steep(PULSE, 3e-6, (1.1, 0.0))
    energy = _own_energy(member, STEEP_GRID, ON_GRAZING, outside_index(AIR, STEEP_GRID))
    assert energy is not None and np.any(energy.steep)
    realised = _launch_steep(member, ON_GRAZING)
    launched, own = _launched_and_own(realised, member, ON_GRAZING)
    assert launched == pytest.approx(own, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    ("grid", "space", "waist", "angle"),
    [
        (STEEP_GRID, LineGrid(100e-6, 1110), 3e-6, (1.1, 0.0)),
        (STEEP_GRID, LineGrid(37e-6, 500), 2e-6, (1.0, 0.0)),
        (STEEP_SQUARE_GRID, FreeGrid(16e-6, 180, 16e-6, 180), 2.5e-6, (0.75, -0.55)),
        (STEEP_SQUARE_GRID, FreeGrid(18e-6, 200, 13e-6, 160), 2e-6, (0.95, 0.0)),
    ],
)
def test_the_beam_s_energy_is_that_of_its_amplitudes(grid, space, waist, angle):
    # Absolutely, bin by bin: the sum over columns, written out here, against the
    # integral, on windows wide enough for the sum to be one.
    member = _steep(STEEP_PULSE, waist, angle, (0.6, 0.8j))
    index = outside_index(AIR, grid)
    formed = outside_amplitudes(member, grid, space, index, SLOWNESS)
    step = 2 * space.radius_x / space.n_x**2
    if not isinstance(space, LineGrid):
        step *= 2 * space.radius_y / space.n_y**2
    bins = fourier.energy_weights(grid.n_omega, grid.dt, kind="envelope")
    power = np.sum(np.abs(formed) ** 2, axis=(0, 1))
    found = (0.5 * EPS0 * C * step * bins * power)[grid.active_mask]
    energy = _own_energy(member, grid, space, index)
    assert energy is not None
    own = energy.whole - energy.band - energy.grazing
    # The table's rule over steps of 0.02 is good to 3e-9 here, the window to 1e-7.
    peak = float(np.max(found))
    assert own == pytest.approx(found, rel=1e-6, abs=1e-6 * peak)
    assert np.sum(own) == pytest.approx(np.sum(found), rel=1e-7)


def test_the_column_error_is_of_the_steep_bins_over_the_whole_beam():
    count = int(np.count_nonzero(STEEP_GRID.active_mask))
    steep = np.arange(count) < 10
    whole = np.full(count, 2.0)
    band, grazing = np.where(steep, 0.5, 0.0), np.where(steep, 0.25, 0.0)
    # Dark columns miss the ten steep bins' energy and the others', which is not judged.
    space = LineGrid(100e-6, 250)
    dark = np.zeros((space.n_columns, 2, STEEP_GRID.n_omega), dtype=complex)
    energy = _BeamEnergy(whole, band, grazing, steep)
    error = _column_error(energy, dark, STEEP_GRID, space)
    assert error == pytest.approx(12.5 / (12.5 + 2.0 * (count - 10)), rel=1e-12)


def test_the_columns_of_a_beam_short_of_grazing_are_not_judged():
    # Clipped by the band alone, and dark.
    index = outside_index(AIR, STEEP_GRID)
    coarse = LineGrid(100e-6, 250)
    for pulse, angle, steep in ((PULSE, 0.5, False), (_OneBin(0.0), 1.2, True)):
        member = _steep(pulse, 3e-6, (angle, 0.0))
        energy = _own_energy(member, STEEP_GRID, coarse, index)
        assert energy is not None and np.any(energy.steep) == steep
        ones = np.ones((coarse.n_columns, 2, STEEP_GRID.n_omega), dtype=complex)
        assert _column_error(energy, ones, STEEP_GRID, coarse) == 0.0


@pytest.mark.parametrize(
    ("space", "grid", "launch"),
    [
        (LINE, GRID, _external(30e-6, (0.1, 0.0), "p", propz=1e-4)),
        (LINE, GRID, _external(60e-6, (0.05, 0.0), m=2)),
        (SQUARE, NARROW, _external(12e-6, (0.03, -0.04), (0.6, 0.8j))),
        (
            PlaneWaveGrid(),
            GRID,
            CrystalLaunch.external(PULSE, angle=(0.0, 0.0), polarisation="s"),
        ),
    ],
)
def test_a_beam_inside_the_band_loses_nothing(space, grid, launch):
    # Exactly nothing, so that the count changes no ordinary launch.
    index = outside_index(AIR, grid)
    lost = _unreached(launch.members[0], grid, space, index)
    assert lost == (0.0, 0.0)


def test_an_external_member_is_cut_before_its_energy_is_set():
    # A beam with 1e-3 of its flux beyond the box: refused by default, and with a
    # budget that admits it cut there, the rest rescaled to the whole request.
    space = LineGrid(200e-6, 200)
    launch = _external(8e-6, (0.05, 0.0), "p")
    with pytest.raises(TranslationError, match="from outside puts"):
        _realise(launch, space)
    realised, _ = _realise(launch, space, launch_budget=0.1)
    (account,) = realised.members
    index = outside_index(AIR, GRID)
    formed = outside_amplitudes(launch.members[0], GRID, space, index, SLOWNESS)
    outside = ~product_box(space, CONE.product_margin)
    beyond = np.where(outside[:, None, None], formed, 0.0)
    share = np.sum(equal_flux_energy(beyond, GRID, space)) / np.sum(
        equal_flux_energy(formed, GRID, space)
    )
    assert 1e-4 < share < 0.1
    # Rounding of the sums.
    assert account.removed_share == pytest.approx(share, rel=1e-10)
    assert realised.removed_share == account.removed_share
    assert not np.any(realised.state[outside])
    balance = np.sum(account.launched) + account.reflected
    assert balance == pytest.approx(ENERGY, rel=1e-12)


def test_mixed_members_keep_their_own_kind():
    inside = CrystalLaunch.ordinary(SpatialPulse(PULSE, 30e-6))
    outside = _external(30e-6, polarisation="p")
    both, _ = _realise(inside + outside)
    alone = [_realise(launch)[0] for launch in (inside, outside)]
    expected = alone[0].state + alone[1].state
    # One sum of two terms.
    atol = 1e-15 * np.max(np.abs(expected))
    np.testing.assert_allclose(both.state, expected, rtol=0, atol=atol)
    assert [account.crossed for account in both.members] == [False, True]
    for account, one in zip(both.members, alone, strict=True):
        assert np.array_equal(account.launched, one.members[0].launched)
        assert account.reflected == one.members[0].reflected


def test_directions_obey_snell():
    # n_a sin(theta) = n_j(d) d along x and along y, with n_j the wave-normal index of
    # the direction reported: n_o, and 1 / n^2 = cos^2 / n_o^2 + sin^2 / n_e^2 about
    # the optic axis. Two carriers, from a medium that is not air.
    beam = PulseSum((PULSE, GaussianPulse(wavelength=850e-9, fwhm=50e-15, energy=1e-6)))
    angle = (0.03, -0.04)
    launch = CrystalLaunch.external(
        SpatialPulse(beam, 12e-6), angle=angle, polarisation="s"
    )
    realised, _ = _realise(
        launch, SQUARE, grid=NARROW, outside=SpatialMedium(material=1.3 + 0j)
    )
    directions = realised.members[0].directions
    assert directions is not None
    assert directions.shape == (2, 2, 3)
    for wavelength, pair in zip((800e-9, 850e-9), directions, strict=True):
        omega = np.array([2 * math.pi * C / wavelength])
        n_o, _, n_e = np.sqrt(np.ravel(BBO.principal_permittivity(omega)))
        cosine = float(pair[1] @ OPTIC_AXIS)
        extraordinary = 1 / math.sqrt(cosine**2 / n_o**2 + (1 - cosine**2) / n_e**2)
        # BBO is negative uniaxial: the slow branch is the ordinary one.
        for direction, index in zip(pair, (n_o, extraordinary), strict=True):
            assert np.linalg.norm(direction) == pytest.approx(1.0, rel=1e-14)
            assert direction[2] > 0
            # The branch solver's rounding.
            np.testing.assert_allclose(
                index * direction[:2], 1.3 * np.sin(angle), rtol=1e-10
            )


@pytest.mark.parametrize("wavelength", [8e-6, 2e-6])
def test_a_carrier_off_the_band_has_no_direction(wavelength):
    # Beyond BBO's transmission or merely beyond the band: neither medium is asked for
    # an index there.
    far = GaussianPulse(wavelength=wavelength, fwhm=50e-15, energy=1e-6)
    member, alone = (
        CrystalLaunch.external(
            SpatialPulse(pulse, 30e-6), angle=(0.05, 0.0), polarisation="s"
        ).members[0]
        for pulse in (PulseSum((PULSE, far)), PULSE)
    )
    run = SimpleNamespace(
        grid=NARROW, medium=BBO, orientation=TILTED_AXIS, thresholds=CONE
    )
    directions = unchecked(_directions)(member, run, AIR)
    assert np.array_equal(directions[0], unchecked(_directions)(alone, run, AIR)[0])
    assert np.all(np.isfinite(directions[0]))
    assert np.all(np.isnan(directions[1]))


def test_a_carrier_the_crystal_does_not_carry_has_no_direction():
    # From a medium of index 1.9, 1.2 sin(...) short of BBO's cutoff at 1.9 * 0.5 but
    # not at 1.9 * 0.9: the second is off the mask, and the first is not.
    outside = SpatialMedium(material=1.9 + 0j)
    run = SimpleNamespace(
        grid=NARROW, medium=BBO, orientation=TILTED_AXIS, thresholds=WIDE
    )
    for angle, carried in ((0.5, True), (1.2, False)):
        member = _external(30e-6, (angle, 0.0)).members[0]
        directions = unchecked(_directions)(member, run, outside)
        assert directions.shape == (1, 2, 3)
        assert np.all(np.isfinite(directions)) == carried
        assert np.all(np.isnan(directions)) == (not carried)


@dataclasses.dataclass(frozen=True)
class _Measured:
    """A pulse that states no carrier, as a measured one does."""

    def build(self, grid):
        return PULSE.build(grid)


def test_a_pulse_without_a_carrier_has_no_directions():
    launch = CrystalLaunch.external(_Measured(), angle=(0.0, 0.0), polarisation="s")
    (account,) = _realise(launch, PlaneWaveGrid())[0].members
    assert account.directions is not None
    assert account.directions.shape == (0, 2, 3)


def test_an_external_launch_on_an_envelope_grid_matches_the_field_grid():
    # The grids' lattices and active bins differ. The pulse has at most 5e-23 of its
    # energy off either band, so rounding is left: 7e-16 per branch when written.
    envelope = EnvelopeGrid.from_limits(1e-3, 800e-9, LIMITS, 300e-15)
    launch = _external(30e-6, polarisation=(0.6, 0.8j), propz=1e-4)
    (field,), (other,) = (
        _realise(launch, grid=grid)[0].members for grid in (GRID, envelope)
    )
    totals = [np.sum(account.launched, axis=1) for account in (field, other)]
    np.testing.assert_allclose(totals[1], totals[0], rtol=1e-12)
    assert other.reflected == pytest.approx(field.reflected, rel=1e-12)
    assert other.component_energy == pytest.approx(field.component_energy, rel=1e-12)


# The transparent model says what it drops at the end of the band.
@pytest.mark.filterwarnings("ignore::solprop.exceptions.MaterialRangeWarning")
def test_a_beam_from_fused_silica_is_launched_with_its_real_index():
    # Its model has an imaginary part of 6e-4 at 2.7 um and none at 800 nm, where the
    # light is: the launch is that from the same glass without it.
    silica = cast("OptmatGlass", fused_silica(model="recommended"))
    loss = np.imag(complex_outside_index(SpatialMedium(material=silica), GRID))
    assert np.max(np.abs(loss)) > 1e-4
    launch = _external(30e-6)
    states = [
        _realise(launch, outside=SpatialMedium(material=glass))[0].state
        for glass in (silica, silica.as_transparent())
    ]
    assert np.array_equal(states[0], states[1])
    assert np.all(np.isfinite(states[0]))


def test_what_an_outside_medium_does_on_dark_bins_changes_nothing():
    launch = CrystalLaunch.external(
        SpatialPulse(PULSE, 30e-6), angle=(0.1, 0.0), polarisation="p"
    )
    plain, _ = _realise(launch, outside=SpatialMedium(material=1.5 + 0j))
    for beyond in (-1.5 + 0j, 1.5 + 1e-2j):
        realised, _ = _realise(launch, outside=_stepped(1.5 + 0j, beyond))
        assert np.array_equal(realised.state, plain.state)


def test_an_absorbing_outside_medium_is_refused():
    # |Im n| / Re n = 2e-4 is twice what the faces allow; 9e-5 is allowed head on and
    # not at 0.45 rad, where 1 / cos^2 makes it 1.11e-4.
    normal, steep = _external(20e-6, (0.0, 0.0)), _external(20e-6, (0.45, 0.0))
    space = LineGrid(100e-6, 1024)
    with pytest.raises(TranslationError, match=r"absorbs.*real index") as refused:
        _realise(normal, space, outside=SpatialMedium(material=1 + 2e-4j))
    # The cone's own 1 / cos^2, 1e-4 above 1, and the message's four figures.
    share = float(str(refused.value).split("is ")[1].split(",")[0])
    assert share == pytest.approx(2e-4, rel=1e-3)
    slightly = SpatialMedium(material=1 - 9e-5j)
    _realise(normal, space, outside=slightly)
    with pytest.raises(TranslationError, match="absorbs"):
        _realise(steep, space, outside=slightly)


def test_the_loss_is_averaged_over_every_beam_from_outside():
    # Only the light beyond 1.2 um is absorbed: 1 % of it, in a beam that holds a
    # thousandth of the launch's energy, and then a tenth.
    outside = _stepped(1.5 + 0j, 1.5 * (1 + 1e-2j))

    def launch(energy):
        infrared = GaussianPulse(wavelength=1.4e-6, fwhm=50e-15, energy=energy)
        return _external(30e-6) + CrystalLaunch.external(
            SpatialPulse(infrared, 60e-6), angle=(0.0, 0.0), polarisation="s"
        )

    _realise(launch(1e-3 * ENERGY), outside=outside)
    with pytest.raises(TranslationError, match=r"most of it.* at 1[34]\d\d nm"):
        _realise(launch(1e-1 * ENERGY), outside=outside)


def test_a_tight_focus_that_the_mask_cuts_is_refused_with_what_helps():
    # The cone of a 1.5 um waist passes the cutoff fraction's by more than the smallest
    # budget. There is no tilt to reduce: a wider waist, a lower fraction or a budget.
    launch = _external(1.5e-6, (0.0, 0.0))
    space = LineGrid(30e-6, 512)
    with pytest.raises(TranslationError, match="the mask removes") as refused:
        _realise(launch, space)
    message = str(refused.value)
    assert "one sample mask serves both branches" in message
    assert "reduce the angle, widen the waist" in message
    assert "or state a larger launch_budget" in message
    assert "tilt" not in message
    _realise(launch, space, launch_budget=0.5)


def test_an_external_launch_on_a_twin_envelope_grid_has_the_mapped_state():
    # On one lattice the envelope's amplitudes are the field's, mapped bin by bin.
    launch = _external(30e-6, polarisation=(0.6, 0.8j), propz=1e-4)
    twin = twin_envelope_grid(GRID)
    field, envelope = (_realise(launch, grid=grid)[0].state for grid in (GRID, twin))
    expected = state_map(field, GRID, twin)
    # Rounding, on a phase of 1e3 rad.
    np.testing.assert_allclose(
        envelope, expected, rtol=0, atol=1e-10 * np.max(np.abs(expected))
    )


def test_the_outside_medium_is_read_once(monkeypatch):
    # A medium qualified over less than the band warns once, not once per tile.
    monkeypatch.setattr(crystal_face, "TILE_SAMPLES", 1)
    grid = FieldGrid.from_limits(1e-3, 800e-9, (190e-9, 1.6e-6), 100e-15)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        crystal_launch_state(
            CrystalLaunch.external(
                SpatialPulse(PULSE, 60e-6), angle=(0.0, 0.0), polarisation="s"
            ),
            grid,
            LineGrid(300e-6, 32),
            uniaxial_medium(1.6, 1.5),
            GLASS_AXIS_Y,
            frame=CrystalFrame.branch("slow", wavelength=800e-9),
            thresholds=WIDE,
            launch_budget=1e-3,
            entrance=Face(SpatialMedium("Air", pressure=1.0), "fresnel"),
        )
    ranges = [one for one in caught if issubclass(one.category, MaterialRangeWarning)]
    assert len(ranges) == 1


@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
def test_an_external_launch_stays_within_the_launch_s_memory(model, monkeypatch):
    # Beside the branch tables: at most 190 B per column and bin, what an inside launch
    # takes (122 to 135 when written, the tile's included), and one tile's face maps,
    # at most 700 B per sample of the tile (540 to 650).
    n_active = int(np.count_nonzero(GRID.active_mask))
    space = LineGrid(2e-3, 2 * (32 * TILE_SAMPLES // n_active + 1))
    assert space.n_columns * n_active >= 64 * TILE_SAMPLES
    launch = _external(200e-6, (0.05, 0.0), (0.6, 0.8j))
    tables = _realise(launch, space, model=model)[1]
    monkeypatch.setattr(crystal_launch, "branch_tiles", lambda *_, **__: tables)
    bound = 190 * space.n_columns * GRID.n_omega + 700 * TILE_SAMPLES
    assert _peak(lambda: _realise(launch, space, model=model)) <= bound


@pytest.mark.parametrize(
    "space",
    [FreeGrid(3e-6, 6, 2e-6, 4), LineGrid(3e-6, 10), PlaneWaveGrid()],
    ids=["cartesian", "line", "plane_wave"],
)
@pytest.mark.parametrize("step", [1, 3, 7])
def test_a_tile_s_wavevectors_are_the_grid_s_own(space, step):
    # Exactly, the sign of zero included; at a step of 3 the line's last tile holds one
    # column of its 10, and the Cartesian grid's tiles of 7 end inside a row.
    k_x, k_y = np.asarray(space.k_x), np.asarray(space.k_y)
    every = 0.0 - np.tile(k_x, k_y.size), 0.0 - np.repeat(k_y, k_x.size)
    n = every[0].size
    tiles = [slice(start, min(start + step, n)) for start in range(0, n, step)]
    for tile in [*tiles, slice(n - 1, n), slice(None)]:
        for found, whole in zip(crystal_columns(space, tile), every, strict=True):
            assert np.array_equal(found, whole[tile])
            assert np.array_equal(np.signbit(found), np.signbit(whole[tile]))
    for found, whole in zip(crystal_columns(space), every, strict=True):
        assert np.array_equal(found, whole)


def test_the_face_maps_form_only_their_tile_s_wavevectors(monkeypatch):
    # Of every column, once per tile, they would cost the square of the grid.
    asked = []

    def watched(space, columns=slice(None)):
        asked.append(columns)
        return crystal_columns(space, columns)

    monkeypatch.setattr(crystal_face, "crystal_columns", watched)
    space = FreeGrid(3e-6, 16, 2.4e-6, 8)
    tables = branch_tiles(
        uniaxial_medium(1.6, 1.5),
        GLASS_AXIS_Y,
        GRID,
        space,
        frame=CrystalFrame.branch("slow", wavelength=800e-9),
        thresholds=WIDE,
    )
    face = Face(AIR, "fresnel")
    index = outside_index(AIR, GRID)
    tile = slice(5, 9)
    crystal_face_maps(face, tables, GRID, space, index=index, columns=tile)
    assert asked == [tile, tile]


# ------------------------------------------------- the reference of the group delay


def _malitson(omega: np.ndarray) -> np.ndarray:
    """Fused silica's index, written out."""
    squared = (2e6 * math.pi * C / omega) ** 2
    terms = SELLMEIER_SILICA.poles
    return np.sqrt(1 + sum(b * squared / (squared - c**2) for b, c in terms))


SILICA = SpatialMedium(material=SELLMEIER_SILICA)


@pytest.mark.parametrize("limits", [(900e-9, 2e-6), (500e-9, 1.6e-6), (400e-9, 700e-9)])
@pytest.mark.parametrize("window", [150e-15, 600e-15])
def test_the_frame_is_the_medium_s_own_at_the_reference(limits, window):
    # Whether or not the band holds the grid's 800 nm, and however fine its bins.
    grid = FieldGrid.from_limits(1e-3, 800e-9, limits, window)
    step = 1e-4 * grid.omega0
    at = grid.omega0 + step * np.array([-2.0, -1.0, 1.0, 2.0])
    k = _malitson(at) * at / C
    slope = float(k[0] - 8 * k[1] + 8 * k[2] - k[3]) / (12 * step)
    # The five-point rule's rounding, 1e-16 / 1e-4.
    assert outside_group_delay(SILICA, grid) == pytest.approx(slope, rel=1e-11)


def test_a_beam_past_its_waist_in_glass_is_the_built_one_off_the_band_too():
    # A reference outside the band, 1 cm of silica: the time of arrival of the beam that
    # SpatialPulse builds in the same medium, bin by bin and in phase.
    grid = FieldGrid.from_limits(1e-3, 800e-9, (900e-9, 2e-6), 1e-12)
    space, index = LineGrid(300e-6, 128), outside_index(SILICA, grid)
    pulse = GaussianPulse(wavelength=1.3e-6, fwhm=60e-15, energy=1e-6)
    beam = SpatialPulse(pulse, 60e-6, propz=1e-2)
    member = CrystalLaunch.external(
        beam, angle=(0.0, 0.0), polarisation=(1.0, 0.0)
    ).members[0]
    formed = outside_amplitudes(
        member, grid, space, index, outside_group_delay(SILICA, grid)
    )
    trial = sp_to_transverse(formed, index, grid, space)[:, 0]
    exact = beam.build(grid, space, medium=SILICA)[:, 0]
    # Rounding, on a phase of 7e4 rad.
    assert _error(trial, exact) < 1e-9


@pytest.mark.parametrize(
    ("reference", "limits"),
    [(1030e-9, (700e-9, 1.7e-6)), (800e-9, (900e-9, 2e-6))],
)
def test_a_beam_and_its_plane_carried_through_glass_meet_in_phase(reference, limits):
    # The same light twice: from its waist by propz, and as a plane that crosses the
    # same glass by FreeSpace. One state, phase included.
    grid = FieldGrid.from_limits(1e-3, reference, limits, 285e-15)
    space, propz = LineGrid(400e-6, 96), 5e-3
    pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1e-6)
    beam = SpatialPulse(pulse, 60e-6, jones=(1.0, 0.0))
    plane = FieldPlane.from_pulse(
        beam, grid, PlaneGeometry(0.0), space=space, medium=SILICA
    )
    plane, _ = transport(plane, [FreeSpace(propz, SILICA)])
    launches = (
        CrystalLaunch.external(
            SpatialPulse(pulse, 60e-6, propz=propz),
            angle=(0.0, 0.0),
            polarisation=(1.0, 0.0),
        ),
        CrystalLaunch.plane(plane),
    )
    formed, handed = (
        _realise(
            launch,
            space,
            grid=grid,
            outside=SILICA,
            medium=CONSTANT,
            launch_budget=1e-5,
            frame=CrystalFrame.branch("ordinary", wavelength=1030e-9),
        )[0].state
        for launch in launches
    )
    # The plane is not cut at the box nor scaled: some 1e-7. The phase alone is held
    # tighter: 0.05 rad here would leave 2e-3 of one beam when two are in antiphase.
    assert abs(np.angle(np.vdot(handed, formed))) < 1e-7
    assert _error(formed, handed) < 1e-5


@pytest.mark.parametrize("beyond", [-1.5 + 0j, math.nan])
def test_a_reference_without_an_index_is_refused_only_where_it_counts(beyond):
    # The light is at 800 nm, where this medium has an index, and the grid's reference
    # at 3 um, where it has none.
    grid = FieldGrid.from_limits(1e-3, 3e-6, (600e-9, 900e-9), 300e-15)
    outside = _stepped(1.5 + 0j, beyond, 2.5e-6)
    with pytest.raises(TranslationError, match=r"at 3000 nm: .* with propz=0"):
        _realise(_external(30e-6, propz=1e-4), grid=grid, outside=outside)
    _realise(_external(30e-6), grid=grid, outside=outside)


# --------------------------------------------------------------- the pulses of a sum


def _aimed(pulse, how: str, **beam) -> CrystalLaunch:
    """A launch of one beam of `pulse`, from outside or on the crystal's own fields."""
    if how == "fields":
        return CrystalLaunch.fields(SpatialPulse(pulse, 40e-6, jones=(0.6, 0.8j)))
    shape = SpatialPulse(pulse, 40e-6, **beam)
    if how == "outside":
        return CrystalLaunch.external(shape, angle=(0.1, 0.0), polarisation="s")
    return CrystalLaunch.branch(cast("LaunchLabel", how), shape)


def _into(launch, *, grid=TWO_COLOUR_GRID, space=None, **changes):
    """Realise a launch from silica into a dispersionless crystal."""
    space = LineGrid(300e-6, 1200) if space is None else space
    changes = {"outside": SILICA, "medium": CONSTANT, "launch_budget": 1e-6, **changes}
    return _realise(launch, space, grid=grid, **changes)[0]


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("how", ["outside", "slow", "fields"])
def test_a_sum_is_its_pulses_launched_side_by_side(how, nested):
    # 1 uJ/m and 2 nJ/m from silica, whose index differs by 1.7 % between them: each at
    # its own energy, and the state of the two launched as two members.
    strong, weak = (
        TWO_COLOURS.pulses[0],
        dataclasses.replace(cast("GaussianPulse", TWO_COLOURS.pulses[1]), energy=2e-9),
    )
    pulses = PulseSum((strong, weak))
    if nested:
        pulses = PulseSum((PulseSum((strong,)), PulseSum((weak,))))
    summed = _into(_aimed(pulses, how), model="reflectionless")
    beside = _into(_aimed(strong, how) + _aimed(weak, how), model="reflectionless")
    size = np.max(np.abs(beside.state))
    np.testing.assert_allclose(summed.state, beside.state, rtol=0, atol=1e-14 * size)
    per_bin = np.sum(summed.members[0].launched, axis=0)
    blue = np.asarray(TWO_COLOUR_GRID.omega) > 2 * math.pi * C / 1200e-9
    # The strong pulse's spectrum has 1e-9 of its energy past 1200 nm.
    assert np.sum(per_bin[blue]) == pytest.approx(1e-6, rel=1e-7)
    assert np.sum(per_bin[~blue]) == pytest.approx(2e-9, rel=1e-5)
    assert summed.members[0].given == pytest.approx(np.sum(per_bin), rel=1e-12)
    assert summed.removed_share == beside.removed_share


def test_a_sum_of_one_pulse_is_that_pulse():
    one, alone = (
        _into(_aimed(pulse, "outside"))
        for pulse in (PulseSum((TWO_COLOURS.pulses[0],)), TWO_COLOURS.pulses[0])
    )
    np.testing.assert_array_equal(one.state, alone.state)
    assert one.members[0].given == alone.members[0].given


@pytest.mark.parametrize("energy", [1e-6, 1e-16])
def test_a_faint_pulse_of_a_sum_is_held_to_the_window_by_its_own_energy(energy):
    # A delay that takes the pulse past the half window's 384 fs, alone and beside one
    # of up to 1e10 times its energy.
    late = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=energy, t0=350e-15)
    with pytest.raises(TranslationError, match="delay and phases") as alone:
        _into(_aimed(late, "outside"), grid=ARRIVAL)
    assert not hasattr(alone.value, "__notes__")
    for place, pulses in enumerate(((late, _pulse()), (_pulse(), late)), start=1):
        with pytest.raises(TranslationError, match="delay and phases") as refused:
            _into(_aimed(PulseSum(pulses), "outside"), grid=ARRIVAL)
        (note,) = refused.value.__notes__
        assert f"pulse {place} of the 2" in note and "GaussianPulse at 800 nm" in note


def test_the_divergence_of_a_long_wavelength_in_a_sum_is_held_to_the_window():
    # 2400 nm from a 10 um waist diverges three times as fast as 800 nm, and is beside
    # a stronger 800 nm that fits.
    blue, red = TWO_COLOURS.pulses
    red = dataclasses.replace(cast("GaussianPulse", red), energy=1e-9)
    run = functools.partial(
        _into, space=LineGrid(3e-3, 4096), outside=AIR, launch_budget=1e-2
    )

    def launch(pulse):
        return CrystalLaunch.external(
            SpatialPulse(pulse, 10e-6, propz=5e-3), angle=(0.0, 0.0), polarisation="s"
        )

    run(launch(blue))
    for pulse in (red, PulseSum((blue, red))):
        with pytest.raises(TranslationError, match="curves the pulse front"):
            run(launch(pulse))


@pytest.mark.parametrize("how", ["outside", "slow", "fields"])
@pytest.mark.parametrize("given_as", ["stated", "spectrum", "record"])
def test_a_colour_off_the_band_is_not_launched_as_another(how, given_as):
    # 500 nm beside 800 nm on a band from 600 nm: scaled up to its request, the tail of
    # it that the band holds would arrive there.
    green = GaussianPulse(wavelength=500e-9, fwhm=30e-15, energy=1e-6)
    if given_as == "record":
        t = np.linspace(-100e-15, 100e-15, 2001)
        wave = np.exp(-2j * math.pi * C / 500e-9 * t - (t / 20e-15) ** 2)
        green = TimeDataPulse(t=t, field=wave, energy=1e-6)
    elif given_as == "spectrum":
        omega = np.linspace(3.4e15, 4.2e15, 801)
        spectrum = np.exp(-(((omega - 2 * math.pi * C / 500e-9) / 6e13) ** 2))
        green = DataPulse(omega=omega, spectrum=spectrum + 0j, energy=1e-6)
    pulses = PulseSum((TWO_COLOURS.pulses[0], green))
    with pytest.raises(TranslationError, match="active band") as refused:
        _into(_aimed(pulses, how))
    assert "pulse 2 of the 2" in refused.value.__notes__[0]
    assert "a member of its own" in str(refused.value)


def _lines(
    *parts: tuple[float, float, float], floor: float = 0.0, top: float = 4.2e15
) -> DataPulse:
    """Gaussian lines (peak density, wavelength, 1/e width in rad/s) over a floor.

    The record ends at `top`, rad/s.
    """
    omega = np.arange(1.2e15, top, 5e11)
    density = np.full(omega.size, floor)
    for peak, wavelength, width in parts:
        centre = 2 * math.pi * C / wavelength
        density += peak * np.exp(-(((omega - centre) / width) ** 2))
    return DataPulse(omega=omega, spectrum=np.sqrt(density) + 0j, energy=1e-6)


def test_the_share_in_the_band_of_measured_light():
    # The band starts at 600 nm.
    def share(pulse: DataPulse) -> float:
        return share_in_band(pulse, pulse.build(TWO_COLOUR_GRID), TWO_COLOUR_GRID)

    # A line at 520 nm hides nothing of a spectrum of a twentieth of its density and
    # sixty times its width, which has three quarters of the energy.
    line, broad = (1.0, 520e-9, 5e12), (0.05, 850e-9, 3e14)
    assert share(_lines(line, broad)) == pytest.approx(0.75, abs=0.01)
    # A floor does not count against a pulse in the band, nor for one outside it.
    inside, outside = (1.0, 800e-9, 6e13), (1.0, 500e-9, 6e13)
    for floor in (0.0, 1e-3, 1e-2):
        assert share(_lines(inside, floor=floor)) == pytest.approx(1.0, abs=1e-6)
        assert share(_lines(outside, floor=floor)) < 0.5


@pytest.mark.parametrize("how", ["outside", "slow", "fields"])
def test_a_measured_colour_in_a_sum_is_judged_by_its_whole_light(how):
    line, broad = (1.0, 520e-9, 5e12), (0.05, 850e-9, 3e14)
    both = PulseSum((TWO_COLOURS.pulses[0], _lines(line, broad)))
    assert np.any(_into(_aimed(both, how)).state)
    noisy = PulseSum((TWO_COLOURS.pulses[0], _lines((1.0, 500e-9, 6e13), floor=1e-2)))
    with pytest.raises(TranslationError, match="active band"):
        _into(_aimed(noisy, how))


THIN_PEAK = (1.0, 800e-9, 1e13)
WIDE_PEAK = (1.0, 800e-9, 6e13)
STRADDLING = {
    # Pulse, its two shares, whether its faint light was taken as noise.
    "faint colour outside": (
        _lines(THIN_PEAK, (0.09, 500e-9, 3e14)),
        (1.0, 0.32),
        True,
    ),
    "faint colour inside": (
        _lines((1.0, 520e-9, 5e12), (0.05, 850e-9, 3e14)),
        (0.0, 0.75),
        False,
    ),
    # A floor up to 157 nm, most of which lies outside the band.
    "wide floor": (_lines(WIDE_PEAK, floor=2e-2, top=1.2e16), (1.0, 0.47), True),
}


def _faint(caplog, pulse, how: str) -> list[str]:
    """The warnings of a pulse's faint light, launched beside 800 nm in a sum."""
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=LAUNCH_LOGGER):
        _into(_aimed(pulse, how))
    messages = [one.getMessage() for one in caplog.records]
    return [one for one in messages if "a tenth of its peak spectral" in one]


@pytest.mark.parametrize("how", ["outside", "slow", "fields"])
@pytest.mark.parametrize("name", STRADDLING)
def test_faint_light_that_decides_is_warned_about_once(caplog, name, how):
    pulse, shares, as_noise = STRADDLING[name]
    found = measured_shares_in_band(pulse, TWO_COLOUR_GRID)
    assert found is not None
    # The band's edge falls between two bins.
    assert found == pytest.approx(shares, abs=0.01)
    blue = TWO_COLOURS.pulses[0]
    # Twice in one sum, and one warning.
    (message,) = _faint(caplog, PulseSum((blue, pulse, pulse)), how)
    for share in found:
        assert f"{share:.2g} " in message
    assert ("taken as noise" in message) == as_noise
    assert ("taken as part of the pulse" in message) != as_noise
    assert "whose band holds it" in message and "subtract it" in message
    # Alone it is scaled as it is, and not judged.
    assert _faint(caplog, pulse, how) == []


@pytest.mark.parametrize("how", ["outside", "slow", "fields"])
def test_a_pulse_over_a_floor_is_launched_in_silence(caplog, how):
    blue = TWO_COLOURS.pulses[0]
    for pulse in (
        _lines(WIDE_PEAK),
        _lines(WIDE_PEAK, floor=1e-2),
        _lines(WIDE_PEAK, floor=1e-2, top=1.2e16),
    ):
        shares = measured_shares_in_band(pulse, TWO_COLOUR_GRID)
        assert shares is not None and min(shares) > 0.5
        assert _faint(caplog, PulseSum((blue, pulse)), how) == []


def test_a_second_colour_above_a_tenth_of_the_peak_is_refused():
    pulse = _lines(THIN_PEAK, (0.11, 500e-9, 3e14))
    shares = measured_shares_in_band(pulse, TWO_COLOUR_GRID)
    assert shares == pytest.approx((0.47, 0.29), abs=0.01)
    with pytest.raises(TranslationError, match="active band"):
        _into(_aimed(PulseSum((TWO_COLOURS.pulses[0], pulse)), "outside"))
    # On a band that holds the colour nothing is left to judge.
    wide = FieldGrid.from_limits(1e-3, 800e-9, (440e-9, 3.2e-6), 600e-15)
    assert measured_shares_in_band(pulse, wide) == pytest.approx((1.0, 1.0), abs=1e-6)


def test_a_colour_that_the_band_clips_is_cut_as_it_is_alone():
    # A pulse with 60 % of its light in the band keeps the rule of a single pulse.
    edge = GaussianPulse(wavelength=608e-9, fwhm=40e-15, energy=1e-6)
    pulses = PulseSum((TWO_COLOURS.pulses[1], edge))
    realised = _into(_aimed(pulses, "outside"))
    per_bin = np.sum(realised.members[0].launched, axis=0)
    blue = np.asarray(TWO_COLOUR_GRID.omega) > 2 * math.pi * C / 1200e-9
    reflected = 1 - np.sum(per_bin) / realised.members[0].given
    assert 0.0 < reflected < 0.01
    assert np.sum(per_bin[blue]) == pytest.approx(1e-6, rel=0.01)


@dataclasses.dataclass(frozen=True)
class _Negative:
    """The first of `TWO_COLOURS`, of the other sign."""

    def build(self, grid):
        return -TWO_COLOURS.pulses[0].build(grid)


@pytest.mark.parametrize("how", ["outside", "slow"])
def test_a_sum_that_cancels_has_no_light(how):
    pulses = PulseSum((TWO_COLOURS.pulses[0], _Negative()))
    with pytest.raises(TranslationError, match="cancel"):
        _into(_aimed(pulses, how))


# --------------------------------------------------------------- the pulse's spectrum


@dataclasses.dataclass(frozen=True)
class _OneBad:
    """A pulse with one sample that is not a number."""

    value: complex

    def build(self, grid):
        spectrum = np.array(PULSE.build(grid))
        spectrum[0, 0, CARRIER] = self.value
        return spectrum


@pytest.mark.parametrize("value", [math.nan, complex(0.0, math.inf)])
@pytest.mark.parametrize("plane_wave", [False, True])
def test_a_spectrum_that_is_not_finite_is_refused_by_name(value, plane_wave):
    pulse = _OneBad(value)
    beam = pulse if plane_wave else SpatialPulse(pulse, 30e-6)
    launch = CrystalLaunch.external(beam, angle=(0.0, 0.0), polarisation="s")
    with pytest.raises(TranslationError, match=r"_OneBad .* is not finite"):
        _realise(launch, PlaneWaveGrid() if plane_wave else LINE)


def test_a_pulse_is_built_once_for_its_launch(monkeypatch):
    # A record that outlasts the window says so at every build.
    built = []
    build = GaussianPulse.build
    monkeypatch.setattr(
        GaussianPulse,
        "build",
        lambda pulse, grid: (built.append(pulse), build(pulse, grid))[1],
    )
    _realise(_external(30e-6, propz=1e-4))
    assert built == [PULSE]


# ----------------------------------------------------------------- the signs of s and p


def test_s_and_p_flip_through_normal_incidence_and_a_jones_vector_does_not():
    def axis(tilt, polarisation):
        return np.real(central_polarisation(ExternalBeam((tilt, 0.0), polarisation)))

    for tilt in (-1e-9, 1e-9):
        sign = math.copysign(1.0, tilt)
        for polarisation, expected in (
            ("s", (0.0, sign)),
            ("p", (sign, 0.0)),
            ((1.0, 0.0), (1.0, 0.0)),
        ):
            found = axis(tilt, polarisation)
            np.testing.assert_allclose(found, expected, rtol=0, atol=1e-15)
