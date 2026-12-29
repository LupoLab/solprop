# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""An untilted plate on a radial plane, one matrix a ring (SEP 62 section 4.7, V22).

The references are the plate's own exact transfer per plane wave, on Cartesian columns
or on each ring's azimuths, and closed forms. Everything is in the optics convention.
Calcite and quartz have no index model in optmat: the Sellmeier fits below are
illustrative (the form of G. Ghosh, Opt. Commun. 163, 95 (1999), not checked against the
paper) and serve only as plausible dispersion, as does BK7's. MgF2 is optmat's.
"""

import dataclasses
import math
import tracemalloc

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from builders import uniaxial_medium, uniaxial_walk_off
from solprop.constants import C
from solprop.coupling import FieldPlane, FreeSpace, PlaneGeometry, transport
from solprop.coupling.plate_radial import (
    RadialPlate,
    converge,
    radial_plate,
    ring_transfer,
    rms_radius,
)
from solprop.coupling.plate_wrap import late_share
from solprop.crystal import CrystalMedium, CrystalOrientation
from solprop.crystal.plate import PlateSolver, reference_branch, tilt_rotation
from solprop.exceptions import CouplingError, CrystalError, RadialPlateWarning
from solprop.grid import EnvelopeGrid, FreeGrid, RadialGrid
from solprop.physdata import SellmeierGlass, magnesium_fluoride
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

LAMBDA = 800e-9
OMEGA = 2 * math.pi * C / LAMBDA
K0 = OMEGA / C
AIR = SpatialMedium(material=1.0 + 0j)
DENSE = SpatialMedium(material=1.8 + 0j)
LEVEL = 1e-3
"""The error above which the plate warns in these tests."""

RADIUS = 1e-4
"""The beam's rms radius, m, where a test does not look at the walk-off."""

ROUNDING = 1e-12
"""Tolerance for sums of a few thousand terms of order one, or a phase of 1e4 rad."""


def _sellmeier(name: str, *poles: tuple[float, float], longest=5e-6) -> SellmeierGlass:
    """A test-only index, ``(B, lambda^2)`` in um^2; a zero wavelength is a constant."""
    return SellmeierGlass(
        name=name,
        source=f"illustrative/{name}",
        wavelength_range=(2e-7, longest),
        citation="illustrative dispersion for a test",
        poles=tuple((strength, math.sqrt(square)) for strength, square in poles),
    )


CALCITE_O = _sellmeier(
    "calcite o", (0.73358749, 0.0), (0.96464345, 1.94325203e-2), (1.82831454, 120.0)
)
CALCITE_E = _sellmeier(
    "calcite e", (0.35859695, 0.0), (0.82427830, 1.06689543e-2), (0.14429128, 120.0)
)
QUARTZ_O = _sellmeier(
    "quartz o", (0.28604141, 0.0), (1.07044083, 1.00585997e-2), (1.10202242, 100.0)
)
QUARTZ_E = _sellmeier(
    "quartz e", (0.28851804, 0.0), (1.09509924, 1.02101864e-2), (1.15662475, 100.0)
)
BK7_POLES = (
    (1.03961212, 0.00600069867),
    (0.231792344, 0.0200179144),
    (1.01046945, 103.560653),
)
BK7 = _sellmeier("BK7", *BK7_POLES)
MEDIA = {
    "calcite": uniaxial_medium(CALCITE_O, CALCITE_E),
    "quartz": uniaxial_medium(QUARTZ_O, QUARTZ_E),
    "MgF2": uniaxial_medium(magnesium_fluoride(axis="o"), magnesium_fluoride(axis="e")),
    "strong": uniaxial_medium(1.5, 1.7),
}
OBLIQUE = (1.0, 0.0, 1.0)


def _along(axis) -> CrystalOrientation:
    """The orientation with the optic axis (principal 3) along `axis`."""
    third = np.asarray(axis, float) / np.linalg.norm(axis)
    helper = np.array([0.0, 0.0, 1.0]) if abs(third[2]) < 0.9 else np.eye(3)[0]
    first = np.cross(helper, third)
    first /= np.linalg.norm(first)
    return CrystalOrientation(np.stack([first, np.cross(third, first), third], -1))


def _in_face(psi: float) -> tuple[float, float, float]:
    """An optic axis in the plate's face at `psi` from x."""
    return (math.cos(psi), math.sin(psi), 0.0)


def _plate(medium, thickness=1e-3, axis=None, **options) -> PlateSolver:
    """An untilted plate in air, the optic axis of a crystal along `axis`."""
    fields = {
        "outside": AIR,
        "face": "reflectionless",
        "orientation": None if axis is None else _along(axis),
        "rotation": np.eye(3),
    }
    medium = MEDIA[medium] if isinstance(medium, str) else medium
    return PlateSolver(medium=medium, thickness=thickness, **(fields | options))


def _glass(index: complex, thickness=1e-3, **options) -> PlateSolver:
    return _plate(SpatialMedium(material=complex(index)), thickness, **options)


def _axial_square(k_r, omega, index=1.0) -> np.ndarray:
    """``k_z^2`` outside of each ring and bin, zero where it is evanescent."""
    return np.maximum((index * omega / C) ** 2 - np.square(k_r)[:, None], 0.0)


def _energy(k_r, omega, optics, weights: np.ndarray | float = 1.0, index=1.0):
    """Each sample's axial flux, the ring's mean ``|E_z|^2`` included, by hand."""
    square = _axial_square(k_r, omega, index)
    inverse = np.divide(1.0, square, out=np.zeros_like(square), where=square > 0)
    density = np.sum(np.abs(optics) ** 2, axis=1)
    mean = 1 + 0.5 * np.square(k_r)[:, None] * inverse
    return np.asarray(weights) * np.sqrt(square) * C / omega * mean * density


def _pulse(omega, waist, k_r, jones=(1.0, 0.0), fwhm=60e-15) -> np.ndarray:
    """A Gaussian beam and pulse at its waist, ``(n_r, 2, n_bin)``."""
    late = np.exp(-(((omega - OMEGA) * fwhm) ** 2) / (8 * math.log(2)))
    ring = np.exp(-((k_r * waist / 2) ** 2))
    return np.asarray(jones, complex)[None, :, None] * ring[:, None, None] * late


def _band(half=0.02, n_bin=9) -> np.ndarray:
    return OMEGA * np.linspace(1 - half, 1 + half, n_bin)


def _one_ring(solver, sine, jones=(1.0, 0.0), *, index=1.0, level=LEVEL) -> RadialPlate:
    """One ring at the carrier, at ``k_r = sine omega / c``, with energy 1."""
    optics = np.asarray(jones, complex)[None, :, None]
    omega = np.array([OMEGA])
    k_r = np.array([sine * K0])
    return radial_plate(
        solver,
        k_r,
        omega,
        optics,
        np.ones((1, 1)),
        radius=RADIUS,
        warning_level=level,
    )


def _kept(optics, energy, result: RadialPlate) -> float:
    """The energy that leaves, at the input's flux per ``|E|^2``."""
    before = np.sum(np.abs(optics) ** 2, axis=1)
    after = np.sum(np.abs(result.field) ** 2, axis=1)
    ratio = np.divide(after, before, out=np.zeros_like(before), where=before > 0)
    return float(np.sum(energy * ratio))


def _azimuths(solver, k_r, omega, count, turn=0.0):
    """The exact transfer round each ring, axes (ring, azimuth, bin)."""
    phi = turn + 2 * np.pi * np.arange(count) / count
    k_r = np.asarray(k_r)[:, None, None]
    return solver.solve(
        omega,
        np.arange(omega.size),
        k_r * np.cos(phi)[:, None],
        k_r * np.sin(phi)[:, None],
    )


# ------------------------------------------------------------------ the quadrature


def _scalar_ring(amplitude: float):
    """The error's estimate for a ring of phase ``amplitude cos(2 phi)``."""

    def estimate(count: int) -> float:
        phi = 2 * np.pi * np.arange(count) / count
        phase = np.exp(1j * amplitude * np.cos(2 * phi))
        jones = phase[None, :, None, None, None] * np.eye(2)
        forward = np.broadcast_to(np.eye(2), jones.shape)
        matrix = ring_transfer(jones, forward, jones)
        return float(np.sqrt(np.mean(np.abs(matrix[:, None] - jones)[..., 0, 0] ** 2)))

    return estimate


def test_eight_azimuths_are_not_enough():
    # At eight azimuths the phase is a multiple of 2 pi and the error reads zero.
    estimate = _scalar_ring(2 * math.pi)
    seen = [estimate(count) for count in (8, 16, 32, 64)]
    assert seen[0] == pytest.approx(0.0, abs=ROUNDING)
    # The closed form is sqrt(2 - 2 |J0(2 pi)|); the figures are given to four digits.
    assert seen[1:] == pytest.approx([1.125, 1.2488, 1.2488], rel=1e-3)
    assert converge(estimate, LEVEL) == (32, seen[2], True)


def test_the_quadrature_can_stop_too_early():
    # The stated limit: 16 azimuths look settled at 0.158 where the error is 1.34.
    count, error, settled = converge(_scalar_ring(44.2), LEVEL)
    assert (count, settled) == (16, True)
    assert error == pytest.approx(0.158, rel=1e-2)  # given to three digits
    assert _scalar_ring(44.2)(1024) == pytest.approx(1.34, rel=1e-2)


@pytest.mark.parametrize("last", [128.0, math.nan])
def test_a_sequence_that_never_settles_is_not_converged(last):
    asked = []

    def estimate(count: int) -> float:
        asked.append(count)
        return float(count) if count < 128 else last

    count, error, settled = converge(estimate, LEVEL)
    assert asked == [8, 16, 32, 64, 128]
    assert (count, settled) == (128, False)
    np.testing.assert_equal(error, last)


def test_a_small_error_settles_against_the_level():
    values = {8: 0.0, 16: 0.9e-4, 32: 5e-4}
    assert converge(values.__getitem__, LEVEL) == (16, 0.9e-4, True)
    values[16] = 1.1e-4
    values[64] = 5e-4
    assert converge(values.__getitem__, LEVEL) == (64, 5e-4, True)


# ------------------------------------------------------------ one matrix for a ring


def _ring(retardance, *, turn=0.0, count=16):
    """A c-cut plate of indices 1.5 and 1.7 of that retardance at sin(theta) = 0.3."""
    k_r, omega = np.array([0.3 * K0]), np.array([OMEGA])
    thin = _plate("strong", 1e-6, (0.0, 0.0, 1.0))
    phase = _azimuths(thin, k_r, omega, 1).phase[0, 0, 0]
    thickness = 1e-6 * retardance / float(phase[0] - phase[1])
    solver = dataclasses.replace(thin, thickness=thickness)
    return solver, _azimuths(solver, k_r, omega, count, turn)


@pytest.mark.parametrize("retardance", [0.05, 0.3, 1.0, 3.0, math.pi])
def test_a_ring_keeps_its_energy(retardance):
    # The optic axis along the beam: the eigenpolarisations are radial and azimuthal, so
    # no fixed axes fit the ring, wherever its azimuths start.
    for turn in (0.0, 0.05):
        solver, ring = _ring(retardance, turn=turn)
        matrix = ring_transfer(ring.jones, ring.forward, ring.middle)[0, 0]
        flux = matrix.conj().T @ matrix
        np.testing.assert_allclose(flux, np.eye(2), atol=ROUNDING)
        if retardance < math.pi:  # where the ring's mean vanishes and has no phase
            unit = matrix[0, 0] * np.eye(2)
            np.testing.assert_allclose(matrix, unit, atol=ROUNDING)
        # The same start, seen from the plate: the polarisation turned back by it.
        jones = (math.cos(turn), -math.sin(turn))
        with pytest.warns(RadialPlateWarning, match="rms relative field error"):
            result = _one_ring(solver, 0.3, jones)
        assert result.converged
        assert result.losses.total == pytest.approx(0.0, abs=ROUNDING)
        assert np.sum(np.abs(result.field) ** 2) == pytest.approx(1.0, abs=ROUNDING)
        # Two circular harmonics, e^{+-i d/2}: each 2 sin(d/4) from their mean.
        assert result.error == pytest.approx(2 * math.sin(retardance / 4), abs=ROUNDING)


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
def test_the_azimuths_start_anywhere(face):
    # The plate and the light turned together by 0.05 rad: the same physics, sampled at
    # other azimuths.
    results = []
    for turn in (0.0, 0.05):
        axis = (math.cos(0.4 + turn), math.sin(0.4 + turn), 0.5)
        plate = _plate("strong", 5e-6, axis, face=face)
        with pytest.warns(RadialPlateWarning):
            result = _one_ring(plate, 0.1, (math.cos(turn), math.sin(turn)))
        back = np.array(
            [[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]]
        )
        results.append((back @ result.field[0, :, 0], result))
    (one, first), (two, second) = results
    assert first.azimuths == second.azimuths == 16
    # Sixteen azimuths hold these harmonics to 1e-9: the phase is 0.4 rad round a ring.
    np.testing.assert_allclose(two, one, atol=1e-9)
    assert second.error == pytest.approx(first.error, rel=1e-9)
    assert second.losses.total == pytest.approx(first.losses.total, abs=ROUNDING)


def test_a_fresnel_ring_transmits_the_mean():
    solver = _plate("strong", 5e-6, OBLIQUE, face="fresnel")
    ring = _azimuths(solver, [0.3 * K0], np.array([OMEGA]), 32)
    matrix = ring_transfer(ring.jones, ring.forward, ring.middle)[0, 0]
    rng = np.random.default_rng(3)
    for _ in range(5):
        field = rng.normal(size=2) + 1j * rng.normal(size=2)
        came = ring.forward[0, :, 0] @ field
        sent = (ring.middle[0, :, 0] @ came[..., None])[..., 0]
        exact = np.sum(np.abs(sent) ** 2) / np.sum(np.abs(came) ** 2)
        kept = np.sum(np.abs(matrix @ field) ** 2) / np.sum(np.abs(field) ** 2)
        assert exact < 0.95
        assert kept == pytest.approx(exact, rel=ROUNDING)


def test_the_plate_is_its_rings():
    # Reused azimuths, blocks and dark bins against one direct sum over the last ones.
    solver = _plate("strong", 8e-6, (0.3, 0.2, 1.0), face="fresnel")
    omega = _band()
    k_r = K0 * np.array([0.02, 0.2, 0.5])
    optics = _pulse(omega, 1e-6, k_r, (0.8, 0.6j))
    optics[:, :, 4] = 0.0
    energy = _energy(k_r, omega, optics)
    with pytest.warns(RadialPlateWarning):
        result = radial_plate(
            solver, k_r, omega, optics, energy, radius=RADIUS, warning_level=LEVEL
        )
    ring = _azimuths(solver, k_r, omega, result.azimuths)
    matrix = ring_transfer(ring.jones, ring.forward, ring.middle)
    field = np.einsum("rwij,rjw->riw", matrix, optics)
    np.testing.assert_allclose(result.field, field, atol=ROUNDING)
    exact = np.einsum("rmwij,rjw->rmiw", ring.jones, optics)
    apart = np.mean(np.sum(np.abs(field[:, None] - exact) ** 2, axis=2), axis=1)
    lit = np.arange(omega.size) != 4
    weight = energy[:, lit] / np.sum(np.abs(optics) ** 2, axis=1)[:, lit]
    error = math.sqrt(np.sum(weight * apart[:, lit]) / np.sum(energy))
    assert result.error == pytest.approx(error, rel=1e-10)  # phases of 1e2 rad
    lost = float(np.sum(energy)) - _kept(optics, energy, result)
    assert result.losses.total == pytest.approx(lost, rel=1e-10)


# -------------------------------------------------- against the Cartesian plate (V22)


@pytest.mark.parametrize(
    ("name", "thickness", "axis"),
    [
        ("calcite", 3e-3, _in_face(0.0)),
        ("calcite", 3e-3, _in_face(math.pi / 4)),
        ("MgF2", 3e-3, _in_face(math.pi / 4)),
        ("quartz", 3e-3, _in_face(math.pi / 8)),
        ("quartz", 0.2e-3, OBLIQUE),
        ("calcite", 0.2e-3, OBLIQUE),
    ],
)
def test_the_error_is_the_cartesian_one(name, thickness, axis, recwarn):
    waist, omega = 1e-3, _band()
    solver = _plate(name, thickness, axis)
    rings = RadialGrid(5 * waist, 96)
    k_r = np.asarray(rings.k_r)
    optics = _pulse(omega, waist, k_r)
    energy = _energy(k_r, omega, optics, rings.spectral_weights[:, None])
    result = radial_plate(
        solver, k_r, omega, optics, energy, radius=RADIUS, warning_level=LEVEL
    )
    warned = [w for w in recwarn if w.category is RadialPlateWarning]
    recwarn.clear()
    assert bool(warned) == (axis == OBLIQUE)
    assert (result.azimuths, result.converged) == (16, True)

    # The matrix of each ring, by interpolation, on the columns of a Cartesian plane.
    space = FreeGrid(5 * waist, 64, 5 * waist, 64)
    kappa_x, kappa_y = np.tile(space.k_x, space.n_y), np.repeat(space.k_y, space.n_x)
    kappa = np.hypot(kappa_x, kappa_y)
    lit = np.exp(-((k_r * waist / 2) ** 2)) > 1e-9
    ratio = result.field[lit] / optics[lit, :1]
    beam = _pulse(omega, waist, kappa)
    inside = kappa <= k_r[lit][-1]
    predicted = CubicSpline(k_r[lit], ratio)(kappa[inside]) * beam[inside, :1]
    jones = solver.solve(
        omega,
        np.arange(omega.size),
        kappa_x[inside, None],
        kappa_y[inside, None],
    ).jones
    exact = np.einsum("cwij,cjw->ciw", jones, beam[inside])
    apart = np.sum(np.abs(exact - predicted) ** 2) / np.sum(np.abs(beam) ** 2)
    # V22's bound: 10 %, and the interpolation between the rings, 2e-7.
    assert result.error == pytest.approx(math.sqrt(apart), rel=0.1, abs=2e-7)


def _narrow_beam(half_width: float) -> RadialPlate:
    """A 20 um beam through 3 mm of calcite, which part its modes by 23 rms radii."""
    waist, omega = 20e-6, _band(n_bin=3)
    rings = RadialGrid(half_width * waist, round(9.6 * half_width))
    k_r = np.asarray(rings.k_r)
    optics = _pulse(omega, waist, k_r)
    energy = _energy(k_r, omega, optics, rings.spectral_weights[:, None])
    solver = _plate("calcite", 3e-3, OBLIQUE)
    radius = rms_radius(rings, optics, np.ones(3))
    with pytest.warns(RadialPlateWarning, match="use a Cartesian plane"):
        return radial_plate(
            solver, k_r, omega, optics, energy, radius=radius, warning_level=LEVEL
        )


def test_a_beam_smaller_than_its_walk_off_is_warned_of(monkeypatch):
    # The estimate settles too early here, 13 % low, and warns all the same.
    result = _narrow_beam(10.0)
    assert (result.azimuths, result.converged) == (16, True)
    assert result.error == pytest.approx(1.151, rel=1e-3)  # given to four digits
    # All 128 azimuths, whatever the estimate does on the way.
    monkeypatch.setattr("solprop.coupling.plate_radial._SETTLED", 0.0)
    result = _narrow_beam(10.0)
    assert (result.azimuths, result.converged) == (128, False)
    assert result.error == pytest.approx(1.319, rel=1e-3)


def test_a_window_smaller_than_the_walk_off_is_warned_of():
    # A window of 0.1 mm, where the walk-off is 0.33 mm: the rings lie further apart
    # than the walk-off's phase allows, and the error is that of these rings alone.
    result = _narrow_beam(5.0)
    assert (result.azimuths, result.converged) == (64, True)
    assert result.error == pytest.approx(1.334, rel=1e-3)


def test_an_unsettled_estimate_says_so(monkeypatch):
    # Fewer azimuths allowed than the ring needs.
    monkeypatch.setattr("solprop.coupling.plate_radial._MOST", 16)
    solver = _plate("strong", 50e-6, _in_face(0.0))
    with pytest.warns(RadialPlateWarning, match="not converged at 16 azimuths"):
        result = _one_ring(solver, 0.6, (0.6, 0.8))
    assert (result.azimuths, result.converged) == (16, False)


def _spread_beam(rings: RadialGrid, waist: float, lengths: float) -> np.ndarray:
    """A Gaussian beam along x that many Rayleigh lengths behind its waist, one bin."""
    k_r = np.asarray(rings.k_r)
    turn = 0.25j * (k_r * waist) ** 2 * lengths  # kappa^2 z / 2 k0
    return _pulse(np.array([OMEGA]), waist, k_r) * np.exp(-turn)[:, None, None]


@pytest.mark.parametrize(("lengths", "expected"), [(0.0, 42.43e-6), (3.0, 134.16e-6)])
def test_the_rms_radius_is_the_beams(lengths, expected):
    # w / sqrt(2), with w = 60 um sqrt(1 + (z / z_R)^2).
    rings = RadialGrid(1.2e-3, 128)
    beam = _spread_beam(rings, 60e-6, lengths)
    radius = rms_radius(rings, beam, np.ones(1))
    assert radius == pytest.approx(expected, rel=1e-4)  # given to four digits
    closed = 60e-6 * math.sqrt((1 + lengths**2) / 2)
    assert radius == pytest.approx(closed, rel=1e-9)  # the grid's quadrature


def test_the_rms_radius_weighs_bins_and_components():
    rings = RadialGrid(1.2e-3, 128)
    k_r = np.asarray(rings.k_r)
    waists = np.array([60e-6, 90e-6])
    # Fields exp(-r^2 / w^2) of unit peak: the energy goes as w^2.
    fields = 0.5 * waists**2 * np.exp(-((k_r[:, None] * waists / 2) ** 2)) + 0j
    weights = np.array([2.0, 0.5])
    shares = weights * waists**2
    expected = math.sqrt(np.sum(shares * waists**2 / 2) / np.sum(shares))
    in_bins = fields[:, None, :]
    assert rms_radius(rings, in_bins, weights) == pytest.approx(expected, rel=1e-9)
    # The same two beams as the components of one bin, and in no unit.
    components = 1e-9 * (fields * np.sqrt(weights))[:, :, None]
    one = rms_radius(rings, components, np.ones(1))
    assert one == pytest.approx(expected, rel=1e-9)
    assert rms_radius(rings, 0.0 * in_bins, weights) == 0.0


@pytest.mark.parametrize("lengths", [0.0, 3.0])
def test_the_walk_off_is_over_the_beams_rms_radius(lengths):
    waist, thickness, omega = 60e-6, 0.2e-3, np.array([OMEGA])
    rings = RadialGrid(1.2e-3, 128)
    k_r = np.asarray(rings.k_r)
    optics = _spread_beam(rings, waist, lengths)
    energy = _energy(k_r, omega, optics, rings.spectral_weights[:, None])
    solver = _plate("quartz", thickness, OBLIQUE)
    radius = rms_radius(rings, optics, np.ones(1))
    with pytest.warns(RadialPlateWarning, match=r"walk-off \S+ rms radii of the beam"):
        result = radial_plate(
            solver, k_r, omega, optics, energy, radius=radius, warning_level=LEVEL
        )
    n_o, n_e = (float(np.real(m.index(OMEGA))) for m in (QUARTZ_O, QUARTZ_E))
    # The extraordinary wave, the slow one here, moves by d tan(rho).
    slope = abs(math.tan(uniaxial_walk_off(math.pi / 4, n_o, n_e)[1]))
    spread = waist * math.sqrt((1 + lengths**2) / 2)
    assert result.walk_off[0] == pytest.approx(thickness * slope / spread, rel=1e-8)
    assert result.walk_off[1] == 0.0
    # The error is the walk-off over the waist's 1/e^2 radius, wherever the waist is:
    # to the astigmatism, a hundredth of it.
    assert result.error == pytest.approx(thickness * slope / waist, rel=1e-2)


@pytest.mark.parametrize(
    ("jones", "expected"),
    [((1.0, 0.0), 1.0), ((0.0, 1.0), 0.0), ((1e-5, 1.0), 0.0), ((1e-3, 1.0), 1.0)],
)
def test_only_a_mode_with_light_walks_off(jones, expected):
    # Calcite's extraordinary wave, the fast one, takes the light along x. A mode with
    # 1e-10 of the energy moves nothing that shows.
    solver = _plate("calcite", 0.2e-3, OBLIQUE)
    result = _one_ring(solver, 1e-4, jones, level=10.0)
    shift = float(np.hypot(*solver.centre(OMEGA).shift[1]))
    assert shift > 1e-5
    walk_off = [0.0, expected * shift / RADIUS]
    np.testing.assert_allclose(result.walk_off, walk_off, atol=1e-9)
    # On the axis nearly: the shares are the light's own.
    share = jones[0] ** 2 / (jones[0] ** 2 + jones[1] ** 2)
    np.testing.assert_allclose(result.shares, [1 - share, share], atol=1e-6)


def test_the_warning_says_how_much_light_walks_off():
    # A mode with 2e-8 of the light walks off by far, and does not make the error.
    solver = _plate("calcite", 3e-3, OBLIQUE)
    said = r"walk-off 3\.\d+ rms radii of the beam, on 2e-08 of the energy"
    with pytest.warns(RadialPlateWarning, match=said):
        _one_ring(solver, 0.05, (math.sqrt(2e-8), 1.0))


# ------------------------------------------------------------ closed forms (V8, V23)


def test_an_untilted_glass_plate_is_free_space_and_its_excess():
    """V8, radial: ``exp(i (K_z - k_z) d)`` per ring, then ``FreeSpace(d)``."""
    space, thickness = RadialGrid(600e-6, 48), 2e-3
    grid = EnvelopeGrid.from_limits(0.1, LAMBDA, (700e-9, 920e-9), 400e-15)
    pulse = GaussianPulse(wavelength=LAMBDA, fwhm=30e-15, energy=1e-6)
    beam = SpatialPulse(pulse, 100e-6)
    plane = FieldPlane.from_pulse(
        beam, grid, PlaneGeometry(0.0), space=space, medium=AIR
    )
    band = np.flatnonzero(np.any(plane.samples != 0.0, axis=(0, 1)))
    band = band[np.argsort(grid.omega[band])]
    omega = np.asarray(grid.omega)[band]
    k_r = np.asarray(space.k_r)
    one = plane.samples[:, :, band]
    optics = np.concatenate([one, np.zeros_like(one)], axis=1)
    energy = _energy(k_r, omega, optics, space.spectral_weights[:, None])
    solver = _plate(SpatialMedium(material=BK7), thickness)
    result = radial_plate(
        solver, k_r, omega, optics, energy, radius=RADIUS, warning_level=LEVEL
    )
    assert result.error < 1e-10  # the phase's rounding, 2.4e4 rad
    assert result.losses.total == pytest.approx(0.0, abs=ROUNDING * np.sum(energy))

    index = np.real(BK7.index(omega))
    inside = np.sqrt((index * omega / C) ** 2 - k_r[:, None] ** 2)
    outside = np.sqrt(_axial_square(k_r, omega))
    samples = np.array(plane.samples)
    samples[:, :, band] *= np.exp(1j * (inside - outside) * thickness)[:, None]
    after, report = transport(
        dataclasses.replace(plane, samples=samples), [FreeSpace(thickness, AIR)]
    )
    numbers = report.elements[0].diagnostics
    removed = numbers["phase_removed"] + omega * numbers["delay_removed"]
    expected = after.samples[:, 0, band] * np.exp(1j * removed)
    scale = np.max(np.abs(expected))
    # Two phases of 2.4e4 rad, each rounded to some 1e-12 rad a few times over.
    np.testing.assert_allclose(result.field[:, 0] / scale, expected / scale, atol=1e-10)
    np.testing.assert_allclose(result.field[:, 1] / scale, 0.0, atol=1e-14)


def test_the_centre_is_exact():
    n_o, n_e = (float(np.real(m.index(OMEGA))) for m in (QUARTZ_O, QUARTZ_E))
    thickness = LAMBDA / 2 / (n_e - n_o)
    omega = _band(n_bin=3)
    psi = math.pi / 8
    turned = _plate("quartz", thickness, _in_face(psi))
    optics = np.zeros((1, 2, 3), complex)
    optics[0, 0] = 1.0
    energy = np.ones((1, 3))
    result = radial_plate(
        turned, np.zeros(1), omega, optics, energy, radius=RADIUS, warning_level=LEVEL
    )
    phases = [
        omega / C * thickness * np.real(m.index(omega)) for m in (QUARTZ_E, QUARTZ_O)
    ]
    slow, fast = (np.exp(1j * phase) for phase in phases)
    cosine, sine = math.cos(psi), math.sin(psi)
    expected = np.stack(
        [cosine**2 * slow + sine**2 * fast, cosine * sine * (slow - fast)]
    )
    np.testing.assert_allclose(result.field[0], expected, atol=ROUNDING)
    assert result.error == pytest.approx(0.0, abs=ROUNDING)
    # x light leaves it at 45 degrees, 85 % in one mode: it names neither.
    with pytest.raises(CrystalError, match=r"85\.4 %"):
        reference_branch(turned.centre(OMEGA), "x")
    straight = _plate("quartz", thickness, _in_face(0.0))
    assert reference_branch(straight.centre(OMEGA), "x")[0] == 0


def test_a_tilted_plate_is_refused():
    solver = _glass(1.5, rotation=tilt_rotation((0.0, 1.0), 0.1))
    with pytest.raises(CouplingError, match=r"tilted plate .* Cartesian"):
        _one_ring(solver, 0.0)


def test_bins_out_of_order_are_refused():
    omega = _band(n_bin=3)[::-1]
    optics = np.ones((1, 2, 3), complex)
    with pytest.raises(CouplingError, match="ascending"):
        radial_plate(
            _glass(1.5),
            np.zeros(1),
            omega,
            optics,
            np.ones((1, 3)),
            radius=RADIUS,
            warning_level=1e-3,
        )


@pytest.mark.parametrize("radius", [0.0, -1e-6, math.nan, math.inf])
def test_a_beam_without_a_radius_is_refused(radius):
    optics, energy = np.ones((1, 2, 1), complex), np.ones((1, 1))
    with pytest.raises(CouplingError, match="rms radius"):
        radial_plate(
            _glass(1.5),
            np.zeros(1),
            np.array([OMEGA]),
            optics,
            energy,
            radius=radius,
            warning_level=LEVEL,
        )


@pytest.mark.parametrize("wrong", ["negative", "without a field"])
def test_an_energy_that_is_none_is_refused(wrong):
    optics, energy = np.ones((2, 2, 3), complex), np.ones((2, 3))
    if wrong == "negative":
        energy[1, 2] = -1e-3
    else:
        optics[1, :, 2] = 0.0
    with pytest.raises(CouplingError, match=r"not negative.* zero where"):
        radial_plate(
            _glass(1.5),
            np.zeros(2),
            _band(n_bin=3),
            optics,
            energy,
            radius=RADIUS,
            warning_level=LEVEL,
        )


# ------------------------------------------------------------- where the light goes


def test_the_faces_and_the_bulk_share_the_loss():
    n, thickness = 1.5 + 1e-6j, 1e-2
    result = _one_ring(_glass(n, thickness, face="fresnel"), 0.0)
    face = 4 * 1.5 / 2.5**2  # one face's transmittance
    bulk = math.exp(-2 * K0 * 1e-6 * thickness)
    # The exponent, 0.16, and four products.
    assert result.losses.absorbed == pytest.approx(face * (1 - bulk), rel=ROUNDING)
    faces = (1 - face) * (1 + face * bulk)
    assert result.losses.faces == pytest.approx(faces, rel=ROUNDING)
    assert result.losses.total == pytest.approx(1 - face**2 * bulk, rel=ROUNDING)
    # The records hold what leaves the bulk, in single precision.
    recorded = np.sum(np.abs(result.moves.field.astype(complex)) ** 2)
    assert recorded == pytest.approx(bulk, rel=1e-6)


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
def test_a_plate_that_lets_nothing_out_absorbs_it(face):
    # exp(-Im K_z d) would underflow to zero. The bulk takes what a face lets in, the
    # same share as in a thin plate, and the faces the rest.
    result = _one_ring(_glass(1.5 + 0.1j, 1e-2, face=face), 0.1)
    assert not np.any(result.field)
    assert result.error == 0.0 and result.converged
    losses = result.losses
    assert losses.total == pytest.approx(1.0, abs=ROUNDING)
    thin = _one_ring(_glass(1.5 + 0.1j, 1e-4, face=face), 0.1).losses  # exp(-78)
    assert losses.absorbed == pytest.approx(thin.absorbed, abs=ROUNDING)
    # At normal incidence (0.5 / 2.5)^2 = 0.04 is reflected, the ring's mean of s and p
    # the same to the fourth order in its angle.
    entered = 1.0 if face == "reflectionless" else 0.96
    assert losses.absorbed == pytest.approx(entered, abs=1e-5)


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
def test_every_lost_wave_is_in_the_losses(face):
    # Rings on and about the entrance's grazing and the cutoffs of a plate of indices
    # 1.5 and 1.7 in a medium of 1.8, where only a part of a ring crosses.
    sines = np.array([0.3, 1.45, 1.5, 1.6, 1.69, 1.7, 1.75, 1.8, 1.9])
    solver = _plate("strong", 2e-6, _in_face(0.0), outside=DENSE, face=face)
    omega, k_r = np.array([OMEGA]), sines * K0
    optics = np.ones((sines.size, 2, 1), complex) * np.array([0.6, 0.8j])[:, None]
    energy = _energy(k_r, omega, optics, index=1.8)
    energy[-1] = 0.3  # light a caller weighs on a ring that no wave carries
    with pytest.warns(RadialPlateWarning):
        result = radial_plate(
            solver, k_r, omega, optics, energy, radius=RADIUS, warning_level=LEVEL
        )
    losses, total = result.losses, float(np.sum(energy))
    assert math.isfinite(result.error)
    kept = _kept(optics, energy, result)
    assert kept + losses.total == pytest.approx(total, rel=ROUNDING)

    # Each kind from the exact waves, their flux |E|^2 + |E_z|^2 by hand.
    ring = _azimuths(solver, k_r, omega, result.azimuths)
    phi = 2 * np.pi * np.arange(result.azimuths) / result.azimuths
    along = np.abs(0.6 * np.cos(phi) + 0.8j * np.sin(phi)) ** 2
    square = _axial_square(k_r, omega, 1.8)
    flux = square + np.square(k_r)[:, None] * along
    share = energy * flux / (square + 0.5 * np.square(k_r)[:, None]) / phi.size
    reflected = float(np.sum(share[ring.totally_reflected[..., 0]]))
    masked = float(np.sum(share[ring.masked[..., 0]]))
    assert reflected > 0.1
    assert masked > 0.1
    assert losses.totally_reflected == pytest.approx(reflected, rel=ROUNDING)
    assert losses.masked == pytest.approx(masked, rel=ROUNDING)
    # The ring on grazing goes with the evanescent one, or is a wave of no energy.
    assert losses.evanescent == pytest.approx(0.3, abs=1e-6)
    assert losses.absorbed == 0.0
    if face == "reflectionless":
        assert losses.faces == pytest.approx(0.0, abs=ROUNDING * total)
    else:
        assert losses.faces > 0.01 * total


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
def test_a_ring_on_the_inner_cutoff_is_totally_reflected(face):
    # Glass of 1.5 in 1.8 at k_r = 1.5 k0, where the wave inside runs along the face.
    result = _one_ring(_glass(1.5, 1e-4, outside=DENSE, face=face), 1.5)
    assert not np.any(result.field)
    assert result.losses.totally_reflected == pytest.approx(1.0, abs=ROUNDING)
    assert result.losses.total == pytest.approx(1.0, abs=ROUNDING)
    assert result.error == pytest.approx(0.0, abs=ROUNDING)
    assert late_share(result.moves, 0.0, 1e-12) == 0.0


@pytest.mark.parametrize(
    ("index", "outside", "sine", "share"),
    [
        (1.5, 1.0, math.sin(1.47), 0.0),  # cos 0.1006 outside
        (1.5, 1.0, math.sin(1.48), 1.0),  # cos 0.0907 outside
        (1.0, 1.5, 1.5 * math.sin(math.radians(41.7)), 1.0),  # inside only, cos 0.066
        (1.0, 1.5, 0.9, 0.0),
    ],
)
def test_grazing_light_is_counted(index, outside, sine, share):
    solver = _glass(index, 1e-6, outside=SpatialMedium(material=outside + 0j))
    assert _one_ring(solver, sine).grazing == pytest.approx(share, abs=ROUNDING)


def test_grazing_is_counted_mode_by_mode():
    # In a medium of 1.8, the optic axis along the beam: the o wave, s, of index 1.5
    # grazes inside, and the e wave, p, does not.
    solver = _plate("strong", 1e-6, (0.0, 0.0, 1.0), outside=DENSE)
    with pytest.warns(RadialPlateWarning):
        result = _one_ring(solver, 1.4945)
    # Of light along x, s and p waves share |E|^2 alike round the ring, and a p wave's
    # flux is 1 / cos^2 of that.
    square = 1 - (1.4945 / 1.8) ** 2
    assert result.grazing == pytest.approx(square / (1 + square), abs=ROUNDING)


@pytest.mark.parametrize("n_bin", [1, 5])
def test_an_empty_plane_stays_empty(n_bin):
    optics = np.zeros((3, 2, n_bin), complex)
    k_r = K0 * np.array([0.1, 0.2, 0.3])
    # A medium without an index anywhere in the band is not asked for one.
    solver = _plate(
        SpatialMedium(material=_sellmeier("short", *BK7_POLES, longest=3e-7))
    )
    result = radial_plate(
        solver,
        k_r,
        _band(n_bin=n_bin),
        optics,
        np.zeros((3, n_bin)),
        radius=RADIUS,
        warning_level=1e-3,
    )
    assert not np.any(result.field)
    assert (result.error, result.converged) == (0.0, True)
    assert result.losses.total == result.grazing == 0.0
    assert result.walk_off.tolist() == [0.0, 0.0]
    assert late_share(result.moves, 0.0, 1e-12) == 0.0


@pytest.mark.parametrize("dark", ["optics", "energy"])
def test_light_that_is_not_finite_is_refused(dark):
    light = {"optics": np.ones((1, 2, 3), complex), "energy": np.ones((1, 3))}
    light[dark][..., 1] = math.nan
    with pytest.raises(CouplingError, match="finite"):
        radial_plate(
            _glass(1.5),
            np.zeros(1),
            _band(n_bin=3),
            **light,
            radius=RADIUS,
            warning_level=LEVEL,
        )


# ------------------------------------------------------------------- the time window


def _in_time(solver, arrival=0.0, *, window=600e-15, keep=slice(None)):
    """A 30 fs pulse, 0.36 of it along x, `arrival` after the window's middle.

    Returns the plate's result and the energy that went in.
    """
    reach = round(40 * window / 600e-15)
    omega = OMEGA + 2 * math.pi / window * np.arange(-reach, reach + 1)
    k_r = K0 * np.array([1e-4, 1e-3])
    optics = _pulse(omega, 50e-6, k_r, (0.6, 0.8), fwhm=30e-15)
    optics = optics * np.exp(1j * (omega - omega[0]) * (window / 2 + arrival))
    kept = np.zeros_like(optics)
    kept[..., keep] = optics[..., keep]
    optics = kept
    energy = _energy(k_r, omega, optics)
    # A level that no estimate meets keeps this about time.
    result = radial_plate(
        solver, k_r, omega, optics, energy, radius=RADIUS, warning_level=10.0
    )
    return result, float(np.sum(energy))


def test_light_that_leaves_the_time_window_is_counted_on_each_azimuth():
    n_o, n_e = (
        float(np.real(m.index(OMEGA) + OMEGA * m.dindex_domega(OMEGA)))
        for m in (CALCITE_O, CALCITE_E)
    )
    window = 600e-15
    # One mode a whole window behind the other; the fast one is the reference.
    solver = _plate("calcite", window * C / (n_o - n_e), _in_face(0.0))
    fast = float(solver.centre(OMEGA).delay[1])
    result, energy = _in_time(solver)
    rows, _, n_bin = result.moves.field.shape
    assert (rows, n_bin) == (2 * result.azimuths, 81)
    # The light along y, to the wings of a 30 fs pulse 300 fs away and single precision.
    assert late_share(result.moves, fast, window) == pytest.approx(0.64, abs=1e-6)
    wide, _ = _in_time(solver, window=4 * window)
    assert late_share(wide.moves, fast, 4 * window) < 1e-6
    # The records hold the energy that leaves, each azimuth its part of the ring's.
    left = np.sum(np.abs(result.moves.field.astype(complex)) ** 2, axis=(1, 2))
    assert np.sum(left) == pytest.approx(energy, rel=1e-6)  # single precision
    by_ring = left.reshape(2, -1)
    mean = np.mean(by_ring, axis=1, keepdims=True)
    # s and p light differ by 1e-6 at an angle of 1e-3; single precision adds 1e-7.
    np.testing.assert_allclose(by_ring / mean, 1.0, atol=2e-6)


def test_dark_bins_put_no_light_outside_the_window():
    # Every other bin is a copy of the pulse half a window away: a quarter of a window
    # from its middle, both lie inside. The modes part by 0.06 ps of 2.4 ps.
    solver = _plate("calcite", 0.1e-3, _in_face(0.3))
    delay = float(np.mean(solver.centre(OMEGA).delay))
    window = 2.4e-12
    result, _ = _in_time(
        solver, 0.25 * window, window=window, keep=slice(None, None, 2)
    )
    # The pulse's last lit bins hold 1e-7 of its peak.
    assert late_share(result.moves, delay, window) < 1e-6


def test_a_ring_dark_in_a_part_of_the_band_can_be_counted():
    # Evanescent below mid-band, and a ring that is evanescent throughout.
    omega = _band(half=0.1, n_bin=21)
    k_r = K0 * np.array([1.001, 1.2])
    optics = np.ones((2, 2, 21), complex)
    energy = _energy(k_r, omega, optics)
    result = radial_plate(
        _glass(1.5, 1e-5),
        k_r,
        omega,
        optics,
        energy,
        radius=RADIUS,
        warning_level=LEVEL,
    )
    moves = result.moves
    lit = np.any(moves.field != 0.0, axis=1)
    np.testing.assert_array_equal(lit, np.repeat(energy > 0, result.azimuths, axis=0))
    # The spectrum's flat top is cut at both ends; the delay itself moves nothing.
    delay = float(np.mean(moves.delay[lit]))
    window = 2 * math.pi / float(omega[1] - omega[0])
    assert math.isfinite(late_share(moves, delay, window))
    assert result.losses.total == pytest.approx(0.0, abs=ROUNDING * np.sum(energy))


def test_an_index_is_asked_for_only_where_there_is_light():
    # The model ends at 820 nm, inside the band and beyond the light.
    medium = SpatialMedium(material=_sellmeier("short", *BK7_POLES, longest=820e-9))
    omega = _band(half=0.05, n_bin=11)
    optics = _pulse(omega, 50e-6, np.array([1e3]))
    beyond = 2 * math.pi * C / omega > 820e-9
    optics[:, :, beyond] = 0.0
    energy = _energy(np.array([1e3]), omega, optics)
    result = radial_plate(
        _plate(medium),
        np.array([1e3]),
        omega,
        optics,
        energy,
        radius=RADIUS,
        warning_level=LEVEL,
    )
    assert not np.any(result.field[:, :, beyond])
    assert np.all(result.field[:, 0, ~beyond] != 0.0)


# --------------------------------------------------------------------------- blocks


def test_the_media_are_evaluated_once(monkeypatch):
    # However many blocks and azimuths, and so never in a thread: a crystal's evaluation
    # sets warning filters, which belong to the whole process.
    seen = []

    def recorded(self, omega):
        seen.append(np.size(omega))
        return evaluate(self, omega)

    evaluate = CrystalMedium.principal_permittivity
    monkeypatch.setattr(CrystalMedium, "principal_permittivity", recorded)
    monkeypatch.setattr("solprop.coupling.plate_radial._BLOCK", 16)
    omega = OMEGA * np.linspace(0.98, 1.02, 5)
    k_r = K0 * np.array([0.01, 0.02])
    optics = np.ones((2, 2, 5), complex)
    solver = _plate("calcite", 1e-6, _in_face(0.0))
    options = {"radius": RADIUS, "warning_level": 10.0}
    radial_plate(solver, k_r, omega, optics, np.ones((2, 5)), **options)
    assert seen == [5]


def test_the_records_are_not_held_twice(monkeypatch):
    # 128 azimuths in sets of 8, 8, 16, 32 and 64, each freed as it is copied.
    monkeypatch.setattr("solprop.coupling.plate_radial._SETTLED", 0.0)
    omega = _band(n_bin=400)
    k_r = K0 * np.linspace(1e-3, 2e-2, 40)
    optics = _pulse(omega, 40e-6, k_r)
    optics[:, :, 1:] = 0.0  # one bin to solve, and records of 400
    energy = _energy(k_r, omega, optics)
    solver = _plate("MgF2", 1e-3, _in_face(0.4))
    tracemalloc.start()
    try:
        with pytest.warns(RadialPlateWarning, match="not converged"):
            result = radial_plate(
                solver, k_r, omega, optics, energy, radius=RADIUS, warning_level=LEVEL
            )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    moves = result.moves
    records = (moves.field, moves.direction, moves.retardance, moves.delay)
    # The field, half of the records, is there twice for a moment; two copies of all
    # make 2.0.
    assert peak < 1.7 * sum(one.nbytes for one in records)


def test_blocks_and_threads_change_nothing(monkeypatch):
    omega = _band(n_bin=40)
    rings = RadialGrid(200e-6, 16)
    k_r = np.asarray(rings.k_r)
    optics = _pulse(omega, 40e-6, k_r, (0.6, 0.8))
    energy = _energy(k_r, omega, optics, rings.spectral_weights[:, None])
    solver = _plate("MgF2", 1e-3, _in_face(0.4), face="fresnel")

    def through() -> RadialPlate:
        return radial_plate(
            solver, k_r, omega, optics, energy, radius=RADIUS, warning_level=0.1
        )

    whole = through()
    # Blocks smaller than a ring's azimuths and bins, so that both axes are cut.
    monkeypatch.setattr("solprop.coupling.plate_radial._BLOCK", 100)
    monkeypatch.setattr("solprop._process.PARALLEL_BYTES", 0)
    monkeypatch.setattr("solprop._process.BLOCK_BYTES", 2**16)
    results = []
    for threads in ("1", "4"):
        monkeypatch.setenv("SOLPROP_THREADS", threads)
        results.append(through())
    one, four = results
    np.testing.assert_array_equal(one.field, four.field)
    assert one.losses == four.losses
    assert one.error == four.error
    np.testing.assert_array_equal(one.moves.delay, four.moves.delay)
    np.testing.assert_allclose(one.field, whole.field, atol=ROUNDING)
    assert one.losses.total == pytest.approx(whole.losses.total, rel=ROUNDING)
