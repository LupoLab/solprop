# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A linear plate per plane wave against closed forms (SEP 62 section 4.7).

The checks of SEP 62 section 7 for one plane wave: V8 (untilted, absorbing), V9
(tilted: displacement, group delay, walk-off, round trip), V23 (waveplates) and V24 (a
translating-wedge interferometer), and which mode ``"x"`` and ``"y"`` name. Everything
is in the optics convention with the physical ``kappa``. Calcite and quartz have no
index model in optmat: the Sellmeier fits below are illustrative (the form of G. Ghosh,
Opt. Commun. 163, 95 (1999), not checked against the paper) and serve only as plausible
dispersion, as does BK7's. MgF2 is optmat's.
"""

import dataclasses
import math

import numpy as np
import pytest

from builders import biaxial_medium, constant_index, uniaxial_medium
from runtime_types import unchecked
from solprop.constants import C
from solprop.crystal import CrystalOrientation, optic_axes
from solprop.crystal.plate import (
    PlateCentre,
    PlateSolver,
    PlateTransfer,
    reference_branch,
    tilt_rotation,
)
from solprop.crystal.uniaxial import uniaxial_branches
from solprop.exceptions import CrystalError
from solprop.physdata import SellmeierGlass, magnesium_fluoride
from solprop.profiles import Linear
from solprop.spatial import SpatialMedium
from solprop.transverse_profile import PowerLawProfile

LAMBDA = 800e-9
OMEGA = 2 * math.pi * C / LAMBDA
K0 = OMEGA / C
AIR = SpatialMedium(material=1.0 + 0j)
X, Y, Z = np.eye(3)
NAMES = ("slow", "fast", "x", "y")
CONSTANT = "give a constant pressure or density"
FLAT = "give a medium without a profile"

ROUNDING = 1e-12
"""Relative tolerance for 2 x 2 algebra on entries of order one: about 4500 units."""


def _sellmeier(name: str, *poles: tuple[float, float]) -> SellmeierGlass:
    """A test-only index, ``(B, lambda^2)`` in um^2; a zero wavelength is a constant."""
    return SellmeierGlass(
        name=name,
        source=f"illustrative/{name}",
        wavelength_range=(2e-7, 5e-6),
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
BK7 = _sellmeier(
    "BK7",
    (1.03961212, 0.00600069867),
    (0.231792344, 0.0200179144),
    (1.01046945, 103.560653),
)
CALCITE = uniaxial_medium(CALCITE_O, CALCITE_E)
MGF2 = uniaxial_medium(magnesium_fluoride(axis="o"), magnesium_fluoride(axis="e"))
BIAXIAL = biaxial_medium(1.5, 1.6, 1.7)
GLASS = SpatialMedium(material=BK7)
GRADED = SpatialMedium(material=BK7, profile=PowerLawProfile(1e-2, 25e-6))
RAMPED = SpatialMedium("Air", pressure=Linear(0.5, 1.0, 1e-3))


def _along(axis) -> CrystalOrientation:
    """The orientation with the optic axis (principal 3) along `axis`, plate frame."""
    third = np.asarray(axis, float) / np.linalg.norm(axis)
    first = np.cross(Z if abs(third[2]) < 0.9 else X, third)
    first /= np.linalg.norm(first)
    return CrystalOrientation(np.stack([first, np.cross(third, first), third], -1))


def _in_face(psi: float) -> CrystalOrientation:
    """The optic axis in the plate's face at `psi` from its x."""
    return _along((math.cos(psi), math.sin(psi), 0.0))


def _plate(medium, thickness=1e-3, axis=None, tilt=None, **options) -> PlateSolver:
    """A plate in air with its optic axis along `axis`, `tilt` an axis and an angle."""
    orientation = axis if isinstance(axis, CrystalOrientation | None) else _along(axis)
    fields = {
        "outside": AIR,
        "face": "reflectionless",
        "orientation": orientation,
        "rotation": np.eye(3) if tilt is None else tilt_rotation(*tilt),
    }
    return PlateSolver(medium=medium, thickness=thickness, **(fields | options))


def _one(solver: PlateSolver, kappa=(0.0, 0.0), **options) -> PlateTransfer:
    """The transfer of one wave at the carrier, as 0-d samples; `kappa` over k0."""
    x, y = (np.array(K0 * float(value)) for value in kappa)
    return solver.solve(np.array([OMEGA]), np.array(0), x, y, **options)


def _many(solver: PlateSolver, kappa_x, kappa_y, **options) -> PlateTransfer:
    """The transfer of waves at the carrier; `kappa` in units of k0."""
    x, y = np.broadcast_arrays(np.asarray(kappa_x, float), np.asarray(kappa_y, float))
    which = np.zeros(x.shape, dtype=int)
    return solver.solve(np.array([OMEGA]), which, K0 * x, K0 * y, **options)


def _index(model, omega=OMEGA) -> float:
    return float(np.real(model.index(omega)))


def _group_index(model) -> float:
    return _index(model) + OMEGA * float(np.real(model.dindex_domega(OMEGA)))


def _apart(first, second) -> np.ndarray:
    """The angle between two axes, modulo pi."""
    return np.abs((np.asarray(first) - second + math.pi / 2) % math.pi - math.pi / 2)


# --------------------------------------------------------------------- the tilt


def test_a_positive_tilt_about_y_turns_the_normal_towards_x():
    rotation = tilt_rotation((0.0, 1.0), 0.3)
    np.testing.assert_allclose(
        rotation[:, 2], [math.sin(0.3), 0.0, math.cos(0.3)], atol=ROUNDING
    )
    oblique = tilt_rotation((0.3, -1.0), 0.7)
    np.testing.assert_allclose(oblique @ oblique.T, np.eye(3), atol=ROUNDING)
    axis = [0.3, -1.0, 0.0]
    np.testing.assert_allclose(oblique @ axis, axis, atol=ROUNDING)


@pytest.mark.parametrize(
    ("axis", "angle"),
    [
        ((0.0, 0.0), 0.1),
        ((math.nan, 1.0), 0.1),
        ((1.0, math.inf), 0.1),
        ((0.0, 1.0), math.nan),
        ((0.0, 1.0), math.pi / 2),
        ((0.0, 1.0), -2.0),
    ],
)
def test_a_tilt_that_is_none_is_refused(axis, angle):
    with pytest.raises(CrystalError, match="tilt"):
        tilt_rotation(axis, angle)


def test_one_plate_has_one_transfer():
    # One plate, however its tilt and thickness are written: equal to the last bit.
    def _solve(thickness, axis, angle):
        plate = _plate(CALCITE, thickness, (0.3, 0.5, 0.8), (axis, angle))
        return _many(plate, [0.0, 0.1, -0.05], [0.0, -0.02, 0.0], moves=True)

    for first, *others in (
        (
            ((0.0, 1.0), 0.3),
            ((0.0, 3.0), 0.3),
            ((0.0, -1.0), -0.3),
            ((-0.0, 1.0), 0.3),
            ((np.float64(0), np.float64(1)), np.float64(0.3)),
        ),
        (((1.0, 0.0), 0.3), ((-2.0, 0.0), -0.3), ((1.0, -0.0), 0.3)),
        (((1.0, 1.0), 0.3), ((3.0, 3.0), 0.3), ((-1.0, -1.0), -0.3)),
        (((0.0, 1.0), 0.0), ((1.0, 0.0), 0.0), ((0.0, -1.0), -0.0)),
    ):
        expected = _solve(1e-3, *first)
        for other in others:
            got = _solve(np.float64(1e-3), *other)
            for field in dataclasses.fields(PlateTransfer):
                np.testing.assert_array_equal(
                    getattr(got, field.name), getattr(expected, field.name)
                )


# --------------------------------------------------------------------- V8


@pytest.mark.parametrize("alpha", [0.0, 0.2, 0.5])
@pytest.mark.parametrize("n", [1.5, 2.2])
def test_the_isotropic_plate_is_its_closed_form(alpha, n):
    rng = np.random.default_rng(8)
    x, y = rng.uniform(-0.2, 0.2, (2, 40))
    plate = _plate(SpatialMedium(material=n + 0j), tilt=((0.3, 1.0), alpha))
    transfer = _many(plate, x, y)
    cosine = np.stack([x, y, np.sqrt(1 - x**2 - y**2)], -1) @ plate.rotation[:, 2]
    root = np.sqrt(n**2 - (1 - cosine**2))
    expected = np.exp(1j * K0 * 1e-3 * root)
    # Face to face, no outside medium subtracted. The phase is about 1e4 rad, so its
    # rounding is about 1e-12 absolute.
    np.testing.assert_allclose(
        transfer.jones, expected[:, None, None] * np.eye(2), rtol=0, atol=1e-11
    )
    np.testing.assert_allclose(transfer.phase, (K0 * 1e-3 * root)[:, None] * [1, 1])
    np.testing.assert_allclose(transfer.cos_inside[:, 0], root / n, rtol=ROUNDING)
    np.testing.assert_array_equal(transfer.attenuation, 1.0)
    np.testing.assert_array_equal(transfer.direction, 0.0)


@pytest.mark.parametrize("angle", [0.0, 0.5])
def test_glass_that_absorbs_loses_the_beer_lambert_share(angle):
    index = 1.5 + 1e-6j
    plate = _plate(SpatialMedium(material=index), tilt=((0.0, 1.0), angle))
    transfer = _one(plate)
    root = np.sqrt((index * K0) ** 2 - (K0 * math.sin(angle)) ** 2)
    kept = math.exp(-2 * 1e-3 * root.imag)
    assert kept < 0.99
    energy = np.sum(np.abs(transfer.jones @ [0.6, 0.8j]) ** 2)
    # Rounding: the exponent is small and the 2 x 2 maps are orthogonal.
    assert energy == pytest.approx(kept, rel=1e-12)
    np.testing.assert_allclose(transfer.attenuation**2, kept, rtol=1e-12)


@pytest.mark.parametrize("index", [1.5 - 1e-6j, 1.5 - 1e-15j])
def test_a_medium_with_gain_is_refused(index):
    with pytest.raises(CrystalError, match="gain"):
        _one(_plate(SpatialMedium(material=index)))


def test_a_medium_without_a_real_index_is_refused():
    # Just below a pole's wavelength n^2 is negative and the index imaginary.
    metal = SpatialMedium(material=_sellmeier("resonant", (1.0, 0.7)))
    with pytest.raises(CrystalError, match="positive real index"):
        _one(_plate(metal))
    with pytest.raises(CrystalError, match="outside medium"):
        _one(_plate(GLASS, outside=metal))


def test_the_index_is_evaluated_once_per_bin():
    seen = []

    @dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
    class Recording(SellmeierGlass):
        def _index_and_derivative(self, omega):
            seen.append(np.size(omega))
            return super()._index_and_derivative(omega)

    given = {f.name: getattr(BK7, f.name) for f in dataclasses.fields(BK7)}
    plate = _plate(SpatialMedium(material=Recording(**given)))
    omega = OMEGA * np.array([0.9, 1.0, 1.1])
    which = np.tile(np.arange(3), 50)
    transfer = plate.solve(omega, which, np.zeros(150), np.zeros(150))
    assert seen == [3]
    expected = np.real(BK7.index(omega)) * omega / C * 1e-3
    np.testing.assert_allclose(transfer.phase[:3, 0], expected, rtol=ROUNDING)


# --------------------------------------------------------------------- V9


@pytest.mark.parametrize("alpha", [0.3, 0.5236, 0.9])
def test_the_plate_moves_the_beam_towards_plus_x(alpha):
    d, n = 1e-3, _index(BK7)
    beta = math.asin(math.sin(alpha) / n)
    expected = d * math.sin(alpha - beta) / math.cos(beta)
    assert expected > 0.0
    root = math.sqrt(0.5)
    for axis, towards in (
        ((0.0, 1.0), (1.0, 0.0)),
        ((1.0, 0.0), (0.0, -1.0)),
        ((1.0, 1.0), (root, -root)),
    ):
        shift = _plate(GLASS, d, tilt=(axis, alpha)).centre(OMEGA).shift
        for branch in shift:
            # A few operations' rounding, with a margin: no difference is taken.
            assert branch @ towards == pytest.approx(expected, rel=1e-10)
            # Normal to the plane of incidence: rounding of d, 1e-3 m.
            assert abs(branch @ axis) < 1e-18


@pytest.mark.parametrize("alpha", [0.0, 0.3, 0.9])
def test_group_delays_and_walk_off(alpha):
    # The tolerances allow for the rounding of the index model's own derivative and of
    # the closed form; no difference is taken.
    d, n, n_g = 1e-3, _index(BK7), _group_index(BK7)
    centre = _plate(GLASS, d, tilt=((0.0, 1.0), alpha)).centre(OMEGA)
    cos_beta = math.sqrt(1 - (math.sin(alpha) / n) ** 2)
    expected = d * (n * n_g - math.sin(alpha) ** 2) / (C * n * cos_beta)
    np.testing.assert_allclose(centre.delay, expected, rtol=1e-8)
    np.testing.assert_allclose(centre.round_trip, 2 * expected, rtol=1e-8)

    # Calcite is negative: the slow branch is the ordinary one.
    face = _plate(CALCITE, d, X).centre(OMEGA)
    groups = np.array([_group_index(CALCITE_O), _group_index(CALCITE_E)])
    np.testing.assert_allclose(face.delay, d * groups / C, rtol=1e-8)
    theta = 0.25 * math.pi + 0.3 * alpha
    s, c = math.sin(theta), math.cos(theta)
    oblique = _plate(CALCITE, d, (s, 0.0, c)).centre(OMEGA)
    n_o, n_e = _index(CALCITE_O), _index(CALCITE_E)
    walk_off = (n_o**2 - n_e**2) * s * c / (n_e**2 * c**2 + n_o**2 * s**2)
    # Energy leaves the wave normal away from the axis of a negative crystal.
    np.testing.assert_allclose(
        oblique.shift[1], [-d * walk_off, 0.0], rtol=1e-8, atol=1e-18
    )
    np.testing.assert_allclose(oblique.shift[0], 0.0, atol=1e-18)


def test_the_round_trip_uses_both_roots():
    # Indices 1.5 and 1.7, |Q| = 0.5 omega / c: roots 1.449044 and -1.573558. A tilt of
    # either sign meets one going in and the other coming back.
    d, angle = 1e-4, math.asin(0.5)
    medium = uniaxial_medium(1.5, 1.7)
    for sign, forward in ((-1, 1.449044), (1, 1.573558)):
        tilt = ((0.0, 1.0), sign * angle)
        oblique = _plate(medium, d, (1.0, 0.0, 1.0), tilt).centre(OMEGA)
        # The digits quoted for the two roots.
        assert oblique.delay[0] * C / d == pytest.approx(forward, rel=1e-6)
        assert oblique.round_trip[0] * C / d == pytest.approx(3.022603, rel=1e-6)
        face = _plate(medium, d, X, tilt).centre(OMEGA)
        np.testing.assert_allclose(face.round_trip, 2 * face.delay, rtol=ROUNDING)


def test_a_wave_that_cannot_return_has_no_round_trip():
    # Near grazing with an oblique axis the forward root is above the mask's cutoff
    # at Q and below it at -Q.
    outside = SpatialMedium(material=1.7 + 0j)
    medium = uniaxial_medium(1.6, 1.5)
    for sine in np.linspace(-1.55, -1.54, 11):
        tilt = ((0.0, 1.0), math.asin(sine / 1.7))
        plate = _plate(medium, 1e-4, (1.0, 0.0, 1.0), tilt, outside=outside)
        back = dataclasses.replace(plate, orientation=_along((-1.0, 0.0, 1.0)))
        if _one(plate).live and not _one(back).live:
            break
    else:
        pytest.fail("no such wave")
    centre = plate.centre(OMEGA)
    assert np.all(np.isnan(centre.round_trip))
    assert np.all(np.isfinite(centre.delay))


ABSORBING = SpatialMedium(material=1.5 + 0.05j)


@pytest.mark.parametrize(
    ("medium", "axis", "outside"),
    [
        (GLASS, None, AIR),
        (ABSORBING, None, AIR),
        (CALCITE, (0.3, 0.5, 0.8), AIR),
        (CALCITE, (0.3, 0.5, 0.8), GLASS),
        (biaxial_medium(CALCITE_O, BK7, QUARTZ_E), (0.3, 0.5, 0.8), AIR),
    ],
    ids=["glass", "absorbing", "calcite", "calcite in glass", "biaxial"],
)
def test_each_wave_moves_as_its_phase_says(medium, axis, outside):
    # The group velocity from the fields against central differences of the phase.
    d = 1e-3
    plate = _plate(medium, d, axis, ((0.0, 1.0), 0.4), outside=outside)
    rng = np.random.default_rng(4)
    omega = OMEGA * rng.uniform(0.9, 1.2, 40)
    x, y = (omega / C) * rng.uniform(-0.3, 0.3, (2, 40))
    every = np.arange(40)

    def _phase(w, k_x, k_y):
        lateral = (k_x * plate.rotation[0, 2] + k_y * plate.rotation[1, 2]) * d
        return plate.solve(w, every, k_x, k_y).phase - lateral[:, None]

    own = plate.solve(omega, every, x, y, moves=True)
    assert np.all(own.live)
    assert own.delay is not None and own.shift is not None
    h, k = 1e-5, OMEGA / C
    delay = _phase(omega * (1 + h), x, y) - _phase(omega * (1 - h), x, y)
    # The roots' rounding over the step, 1e-16 / 1e-5, and the difference's truncation,
    # of the order of h^2 = 1e-10, with a margin of ten.
    np.testing.assert_allclose(own.delay, delay / (2 * h * omega[:, None]), rtol=1e-9)
    for axis_, (dx, dy) in enumerate(((h * k, 0.0), (0.0, h * k))):
        ends = _phase(omega, x + dx, y + dy) - _phase(omega, x - dx, y - dy)
        np.testing.assert_allclose(
            own.shift[..., axis_], -ends / (2 * h * k), rtol=0, atol=1e-9 * d
        )


# --------------------------------------------------------------------- V23


def _turn(psi: float) -> np.ndarray:
    return np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]])


@pytest.mark.parametrize("order", [0, 7])
@pytest.mark.parametrize("fraction", [0.5, 0.25])
def test_waveplates(order, fraction):
    n_o, n_e = (_index(MGF2.permittivity[i]) for i in (0, 2))
    d = (order + fraction) * LAMBDA / (n_e - n_o)
    omega = OMEGA * np.linspace(0.9, 1.1, 21)
    indices = np.stack(
        [np.real(MGF2.permittivity[i].index(omega)) for i in (2, 0)], axis=-1
    )
    phases = np.exp(1j * indices * (omega / C * d)[:, None])
    for psi in np.radians(np.arange(0, 91, 15)):
        jones = (
            _plate(MGF2, d, _in_face(psi))
            .solve(omega, np.arange(21), np.zeros(21), np.zeros(21))
            .jones
        )
        turn = _turn(psi)
        # The rounding of a phase of up to 1e3 rad and of the 2 x 2 products.
        np.testing.assert_allclose(
            jones, turn @ (phases[..., None] * turn.T), rtol=0, atol=1e-11
        )
        out = jones[10] @ [1.0, 0.0]
        crossed = math.sin(2 * psi) ** 2 * math.sin(math.pi * fraction) ** 2
        assert abs(out[1]) ** 2 == pytest.approx(crossed, abs=1e-11)
        if fraction == 0.5:  # a half-wave plate turns the polarisation by 2 psi
            along = abs(out @ [math.cos(2 * psi), math.sin(2 * psi)])
            assert along == pytest.approx(1.0, abs=1e-11)


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
@pytest.mark.parametrize("tilt_axis", [(0.0, 1.0), (1.0, 0.0)])
@pytest.mark.parametrize("medium", [MGF2, uniaxial_medium(1.66, 1.55)])
def test_tilted_waveplates(medium, tilt_axis, face):
    # The optic axis along x: a tilt about y keeps it in the plane of incidence, one
    # about x normal to it. The e wave is polarised along x in both.
    n_o, n_e = (_index(medium.permittivity[i]) for i in (0, 2))
    d = 7.5 * LAMBDA / abs(n_e - n_o)

    def _through(outside, inside):
        return 4 * outside * inside / (outside + inside) ** 2

    for alpha in np.radians([0.0, 10.0, 20.0, 30.0, 40.0]):
        plate = _plate(medium, d, X, (tilt_axis, alpha), face=face)
        jones = _one(plate).jones
        cosine = math.cos(alpha)
        o = math.sqrt(n_o**2 - math.sin(alpha) ** 2)
        if tilt_axis == (0.0, 1.0):
            e = n_e / n_o * o
            # p, with the permittivity along the tangential axis; s.
            moduli = _through(1 / cosine, n_e**2 / e), _through(cosine, o)
        else:
            e = math.sqrt(n_e**2 - math.sin(alpha) ** 2)
            moduli = _through(cosine, e), _through(1 / cosine, n_o**2 / o)
        assert abs(jones[0, 1]) < 1e-12 and abs(jones[1, 0]) < 1e-12  # rounding
        measured = np.angle(jones[0, 0] * np.conj(jones[1, 1]))
        retardance = K0 * d * (e - o)
        # The rounding of two phases of up to 1e4 rad.
        assert abs(np.angle(np.exp(1j * (measured - retardance)))) < 1e-10
        if face == "reflectionless":
            moduli = 1.0, 1.0
        np.testing.assert_allclose(np.abs(np.diag(jones)), moduli, rtol=1e-12)


def test_an_extraordinary_wave_does_not_take_the_isotropic_substitution():
    tilt = ((0.0, 1.0), math.radians(40))
    plate = _plate(uniaxial_medium(1.66, 1.55), 1e-4, X, tilt, face="fresnel")
    power = abs(_one(plate).jones[0, 0]) ** 2
    assert power == pytest.approx(0.96859, abs=5e-6)  # the quoted digits
    substituted = (
        abs(
            _one(
                _plate(
                    SpatialMedium(material=1.55 + 0j), 1e-4, tilt=tilt, face="fresnel"
                )
            ).jones[0, 0]
        )
        ** 2
    )
    assert substituted == pytest.approx(0.96532, abs=5e-6)


# --------------------------------------------------------------------- V24


def test_a_translating_wedge_interferometer():
    # Plate A (axis y), B (axis x, scanned) and C (axis along the beam, thinner as B
    # grows), light at 45 degrees; everything for the y replica relative to x.
    medium = uniaxial_medium(QUARTZ_O, QUARTZ_E)
    n_o, n_e = _index(QUARTZ_O), _index(QUARTZ_E)
    g_o, g_e = _group_index(QUARTZ_O), _group_index(QUARTZ_E)
    d_a, total = 2e-3, 4e-3
    scan = np.linspace(1.5e-3, 2.5e-3, 5)
    phase, delay = [], []
    for d_b in scan:
        x = y = 0.0
        for axis, d in ((Y, d_a), (X, d_b), (Z, total - d_b)):
            plate = _plate(medium, d, axis)
            centre = plate.centre(OMEGA)
            at_x, at_y = (reference_branch(centre, name)[0] for name in ("x", "y"))
            x = x + np.array([centre.phase[at_x], centre.delay[at_x]])
            y = y + np.array([centre.phase[at_y], centre.delay[at_y]])
        phase.append(y[0] - x[0])
        delay.append([y[1] - x[1], y[1]])
    relative, arrival = np.transpose(delay)
    # Delays of picoseconds to rounding, over differences of 0.01 ps.
    np.testing.assert_allclose(
        relative, (d_a - scan) * (g_e - g_o) / C, rtol=1e-6, atol=1e-26
    )
    slope = np.polyfit(scan, np.array(phase) - OMEGA * relative, 1)[0]
    expected = -OMEGA * ((g_o - n_o) - (g_e - n_e)) / C
    assert slope == pytest.approx(expected, rel=1e-6)
    assert np.ptp(arrival) < 1e-9 * arrival[0]


# ------------------------------------------------------------ what carries no light


@pytest.mark.parametrize(
    ("medium", "axis"),
    [
        (SpatialMedium(material=1.3 + 0j), None),
        (uniaxial_medium(1.3, 1.5), X),
        (biaxial_medium(1.3, 1.5, 1.3), CrystalOrientation(np.eye(3))),
        (biaxial_medium(1.3, 1.4, 1.5), CrystalOrientation(np.eye(3))),
    ],
    ids=["glass", "uniaxial", "uniaxial by value", "biaxial"],
)
def test_dark_waves_are_told_apart(medium, axis):
    # From glass of 1.7: k_x = 0.5 enters, 1.6 meets no wave inside, 1.75 is
    # evanescent outside.
    dense = SpatialMedium(material=1.7 + 0j)
    plate = _plate(medium, 1e-4, axis, outside=dense)
    transfer = _many(plate, [0.5, 1.6, 1.75], 0.0, moves=True)
    np.testing.assert_array_equal(transfer.live, [True, False, False])
    np.testing.assert_array_equal(transfer.totally_reflected, [False, True, False])
    np.testing.assert_array_equal(transfer.masked, False)
    np.testing.assert_array_equal(transfer.facing, True)
    np.testing.assert_array_equal(transfer.attenuation, 1.0)
    zeroed = ("jones", "phase", "forward", "middle", "transverse", "direction")
    for name in (*zeroed, "cos_inside", "delay", "shift"):
        values = getattr(transfer, name)
        assert not np.any(values[1:]), name
        assert np.all(np.isfinite(values)), name


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
@pytest.mark.parametrize("index", [1.3, 1.45, 1.5])
def test_a_wave_along_the_far_side_is_totally_reflected(index, face):
    # Q = n omega / c: K_z is zero and the delay infinite. Rounding puts K_z^2 on
    # either side of zero, by a few parts in 1e16 of k^2, from azimuth to azimuth.
    dense = SpatialMedium(material=1.8 + 0j)
    medium = SpatialMedium(material=index + 0j)
    plate = _plate(medium, 1e-4, outside=dense, face=face)
    phi = 2 * np.pi * np.arange(256) / 256
    transfer = _many(plate, index * np.cos(phi), index * np.sin(phi), moves=True)
    assert np.all(transfer.totally_reflected)
    assert not np.any(transfer.live)
    np.testing.assert_array_equal(transfer.attenuation, 1.0)
    np.testing.assert_array_equal(transfer.delay, 0.0)
    # A part in 1e12 inside the cutoff the wave is there.
    assert np.all(_many(plate, [index * (1 - 1e-12)], 0.0).live)


@pytest.mark.parametrize(
    ("medium", "axis", "both"),
    [
        (uniaxial_medium(1.3, 1.5), Y, False),
        (biaxial_medium(1.3, 1.4, 1.5), CrystalOrientation(np.eye(3)), True),
    ],
    ids=["uniaxial", "biaxial"],
)
def test_a_wave_the_mask_cuts_is_not_totally_reflected(medium, axis, both):
    # One wave propagates and the other does not (k_x = 1.45, and 1.35 where the lower
    # index is 1.3), or both do and one is below the cutoff, K_z < 0.05 omega / c.
    dense = SpatialMedium(material=1.7 + 0j)
    plate = _plate(medium, 1e-4, axis, outside=dense)
    lower = 1.4 if both else 1.3
    x = [1.45, 1.35, math.sqrt(lower**2 - 0.03**2)]
    transfer = _many(plate, x, 0.0)
    np.testing.assert_array_equal(transfer.live, [False, both, False])
    np.testing.assert_array_equal(transfer.masked, ~transfer.live)
    np.testing.assert_array_equal(transfer.totally_reflected, False)


def test_a_wave_that_meets_the_other_face_is_told_from_evanescent_light():
    # A plate of index 1 turned by 60 degrees: a wave at 40 degrees to the beam, away
    # from the normal, makes 100 degrees with it.
    plate = _plate(SpatialMedium(material=1.0 + 0j), tilt=((0.0, 1.0), math.pi / 3))
    x = math.sin(math.radians(40))
    transfer = _many(plate, [-x, x, 1.2], 0.0)
    np.testing.assert_array_equal(transfer.facing, [False, True, True])
    np.testing.assert_array_equal(transfer.live, [False, True, False])
    assert not np.any(transfer.totally_reflected | transfer.masked)


def test_every_wave_near_grazing_the_entrance_has_one_reason():
    # Within 6e-9 rad of the face the sign of K_z and that of (n omega / c)^2 - Q^2
    # round differently; whichever way a wave falls, exactly one category holds it.
    angle = 0.9
    off = np.concatenate([[0.0], 10.0 ** np.arange(-17.0, -5.0, 0.125)])
    x = np.sin(angle - math.pi / 2 + np.concatenate([-off, off]))
    for medium, axis in ((GLASS, None), (CALCITE, X), (BIAXIAL, _off_axis(0.3))):
        transfer = _many(_plate(medium, axis=axis, tilt=((0.0, 1.0), angle)), x, 0.0)
        reasons = (transfer.live, transfer.totally_reflected, transfer.masked)
        count = np.sum([*reasons, ~transfer.facing], axis=0)
        np.testing.assert_array_equal(count, 1)
        assert not transfer.facing[0]
        assert transfer.facing[-1]


@pytest.mark.parametrize(
    ("medium", "outside", "kappa", "why"),
    [
        (SpatialMedium(material=1.0 + 0j), 1.5, 0.0, "totally reflected"),
        (uniaxial_medium(1.0, 1.4), 1.5, 0.0, "grazes"),
        (GLASS, 1.0, -0.9, "does not travel towards the entrance face"),
        (GLASS, 1.0, 1.2, "evanescent outside"),
    ],
)
def test_a_plate_dark_at_its_centre_is_refused(medium, outside, kappa, why):
    axis = None if isinstance(medium, SpatialMedium) else Y
    plate = _plate(
        medium,
        axis=axis,
        tilt=((0.0, 1.0), 0.9),
        outside=SpatialMedium(material=outside + 0j),
    )
    with pytest.raises(CrystalError, match=why):
        plate.centre(OMEGA, (kappa * K0, 0.0))


def test_the_samples_keep_their_shape():
    plate = _plate(CALCITE, axis=(0.1, 0.0, 1.0), tilt=((0.0, 1.0), 0.2))
    omega = OMEGA * np.array([1.0, 1.1])
    x = K0 * np.linspace(0.0, 0.1, 3)[:, None, None]
    y = K0 * np.linspace(-0.1, 0.1, 5)[None, :, None]
    grid = plate.solve(omega, np.arange(2), x, y, moves=True)
    assert grid.live.shape == (3, 5, 2)
    assert grid.jones.shape == (3, 5, 2, 2, 2)
    at = x[1].reshape(()), y[0, 3].reshape(())
    one = plate.solve(omega, np.array(1), *at, moves=True)
    assert one.live.shape == ()
    for field in dataclasses.fields(PlateTransfer):
        got, expected = getattr(one, field.name), getattr(grid, field.name)[1, 3, 1]
        assert isinstance(got, np.ndarray)
        # One sample through the same formulas; matrix products of another size may
        # round differently, on phases of 1e4 rad.
        np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-11)


# --------------------------------------------------------- the field and its modes


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
def test_the_transverse_map_is_the_flux_and_does_not_turn_with_the_azimuth(face):
    plate = _plate(CALCITE, 1e-4, (0.2, 0.3, 1.0), ((0.0, 1.0), 0.2), face=face)
    # A ring about Q = 0, which the tilt puts at kappa_x = -sin 0.2, and that point.
    angle = np.linspace(0.0, 2 * math.pi, 9)
    centre = -math.sin(0.2)
    near = _many(plate, centre + 1e-6 * np.cos(angle), 1e-6 * np.sin(angle))
    at = _one(plate, (centre, 0.0))
    # Differences of the first order in the ring's radius, 1e-6.
    np.testing.assert_allclose(
        near.transverse, np.broadcast_to(at.transverse, (9, 2, 2)), atol=5e-6
    )
    rng = np.random.default_rng(2)
    some = _many(plate, *rng.uniform(-0.4, 0.4, (2, 30)))
    field = rng.standard_normal(2) + 1j * rng.standard_normal(2)
    np.testing.assert_allclose(
        np.sum(np.abs(some.transverse @ field) ** 2, axis=-1),
        np.sum(np.abs(some.forward @ field) ** 2, axis=-1),
        rtol=ROUNDING,
    )


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
def test_the_direction_is_the_slow_modes(face):
    # Light along the slow direction crosses a reflectionless plate on one phase.
    thickness = 1e-4
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-0.4, 0.4, (2, 30))
    tilt = ((0.3, 1.0), 0.2)
    plate = _plate(BIAXIAL, thickness, (0.2, 0.9, 0.3), tilt)
    exact = _many(plate, x, y)
    modes = np.stack([np.cos(exact.direction), np.sin(exact.direction)], axis=-1)
    sent = np.linalg.solve(exact.transverse, modes[..., None])
    got = exact.transverse @ exact.jones @ sent
    slow = np.exp(1j * exact.phase[:, 0])[:, None, None] * modes[..., None]
    np.testing.assert_allclose(got, slow, rtol=0, atol=1e-11)  # as V8
    # The modes are those of the reflectionless map under either model.
    other = _many(dataclasses.replace(plate, face=face), x, y)
    np.testing.assert_array_equal(other.direction, exact.direction)


def test_the_slow_direction_is_continuous():
    # c-cut and near-c-cut calcite, along lines through the axis and beside it: the
    # angle of the ordinary wave's own field, which passes through the axis unbroken.
    x = np.linspace(-0.05, 0.05, 200)  # no sample on the axis itself
    for off, beside in ((0.0, 0.0), (0.0, 0.01), (0.02, 0.0), (0.02, 0.01)):
        axis = np.array([math.sin(off), 0.0, math.cos(off)])
        transfer = _many(_plate(CALCITE, axis=axis), x, beside)
        table = uniaxial_branches(
            _index(CALCITE_O) ** 2,
            _index(CALCITE_E) ** 2,
            axis,
            np.full(200, OMEGA),
            K0 * x,
            np.full(200, K0 * beside),
            separation_margin=1e-3,
            cutoff_fraction=0.05,
        )
        field = np.arctan2(table.electric[:, 1, 0], table.electric[:, 0, 0])
        # The face turns a field by the square of the angle to the normal, at most
        # 0.05^2 of a radian, and the general solver's fields near the axis are good
        # to 1e-9.
        assert np.max(_apart(transfer.direction, field)) < 0.05**2
        # On a line `beside` the axis the direction turns by at most dx / beside.
        steps = _apart(transfer.direction[1:], transfer.direction[:-1])
        bound = (x[1] - x[0]) / beside if beside else 0.05**2
        assert np.max(steps) < 1.05 * bound


# --------------------------------------------------------- which mode "x" names


def _named(solver: PlateSolver, name) -> tuple[int, float]:
    return reference_branch(solver.centre(OMEGA), name)


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
@pytest.mark.parametrize(("medium", "along"), [(CALCITE, 1), (MGF2, 0)])
def test_x_names_the_mode_that_carries_x(medium, along, face):
    # `along` is the branch polarised along the optic axis: the fast one of calcite,
    # the slow one of MgF2.
    for degrees in (0, 5, 18, 72, 90):
        psi = math.radians(degrees)
        plate = _plate(medium, 1e-3, _in_face(psi), face=face)
        near = degrees < 45
        share = max(math.cos(psi) ** 2, math.sin(psi) ** 2)
        branch, got = _named(plate, "x")
        assert branch == (along if near else 1 - along)
        assert got == pytest.approx(share, abs=1e-12)  # rounding
        other, got = _named(plate, "y")
        assert other == 1 - branch
        assert got == pytest.approx(share, abs=1e-12)
        axes = plate.centre(OMEGA).axes
        np.testing.assert_allclose(
            _apart(np.arctan2(axes[1], axes[0])[along], psi), 0.0, atol=1e-12
        )
    for degrees in (19, 30, 45):
        plate = _plate(medium, 1e-3, _in_face(math.radians(degrees)), face=face)
        for name in ("x", "y"):
            with pytest.raises(CrystalError, match="'slow' or 'fast'") as refusal:
                _named(plate, name)
            for square in (math.cos, math.sin):
                share = 100 * square(math.radians(degrees)) ** 2
                assert f"{share:.1f} %" in str(refusal.value)
        assert _named(plate, "slow")[0] == 0
        assert _named(plate, "fast")[0] == 1
        assert math.isnan(_named(plate, "fast")[1])


def test_x_of_a_tilted_plate():
    # cos^2 psi alone sees neither the sign of psi nor a transposed map. The shares
    # are given to four digits.
    medium = uniaxial_medium(1.6488, 1.4820)
    for tilt_axis, angle, share in (
        ((0.0, 1.0), 0.3, 0.9018),
        ((0.0, 1.0), 0.6, 0.8938),
        ((1.0, 0.0), 0.3, 0.9072),
        ((1.0, 0.0), 0.6, 0.9141),
    ):
        plate = _plate(medium, 1e-3, _in_face(math.radians(18)), (tilt_axis, angle))
        centre = plate.centre(OMEGA)
        assert centre.shares[1, 0] == pytest.approx(share, abs=1e-4)
        np.testing.assert_allclose(np.sum(centre.shares, axis=0), 1.0, rtol=ROUNDING)
        # At kappa = 0 the map is a rotation: the shares are the axes' squares.
        np.testing.assert_allclose(centre.shares, centre.axes.T**2, atol=ROUNDING)
        if share >= 0.9:
            assert reference_branch(centre, "x")[0] == 1
        else:
            with pytest.raises(CrystalError, match=r"89\.4 %"):
                reference_branch(centre, "x")


def test_the_shares_and_axes_of_an_oblique_wave():
    # Off the beam's axis the map onto the plate is no rotation, so a share is told
    # from its transpose, and the modes' incident polarisations are not orthogonal.
    plate = _plate(CALCITE, 1e-3, (0.6, 0.5, 0.4), ((0.0, 1.0), 0.4))
    kappa = (0.35, -0.4)
    centre = plate.centre(OMEGA, (kappa[0] * K0, kappa[1] * K0))
    wave = _one(plate, kappa)
    angle = float(wave.direction)
    slow = np.array([math.cos(angle), math.sin(angle)])
    sent = wave.transverse  # columns: the plate's field of light along x and along y
    share = (slow @ sent) ** 2 / np.sum(sent**2, axis=0)
    np.testing.assert_allclose(centre.shares, [share, 1 - share], rtol=ROUNDING)
    assert abs(centre.shares[0, 1] - centre.shares[1, 0]) > 1e-3
    inside = sent @ centre.axes
    np.testing.assert_allclose(slow @ inside[:, 1], 0.0, atol=ROUNDING)
    np.testing.assert_allclose(
        abs(slow @ inside[:, 0]), np.linalg.norm(inside[:, 0]), rtol=ROUNDING
    )


def test_x_is_tested_before_agreement():
    # Quartz with its axis 4.9 degrees from the normal: the modes agree within 1e-3 in
    # group index and ray angle, yet x and y name different ones.
    off = math.radians(4.9)
    plate = _plate(
        uniaxial_medium(1.5383, 1.5472), 1e-3, (math.sin(off), 0.0, math.cos(off))
    )
    centre = plate.centre(OMEGA)
    assert abs(np.diff(centre.delay)[0]) * C / 1e-3 < 1e-3
    assert np.max(np.abs(np.diff(centre.shift, axis=0))) / 1e-3 < 1e-3
    assert _named(plate, "x")[0] == 0
    assert _named(plate, "y")[0] == 1


@pytest.mark.parametrize("angle", [0.0, 1e-3])
def test_x_near_an_optic_axis(angle):
    # The modes of c-cut calcite share x light equally when tilted about 45 degrees,
    # but part by 0.15 um per mm at 1 mrad and by 7.3 um at 50 mrad.
    diagonal = (1.0, 1.0)
    plate = _plate(CALCITE, 1e-3, Z, (diagonal, angle))
    for name in ("x", "y"):
        assert _named(plate, name)[0] in (0, 1)
    if angle:
        assert _named(plate, "x")[0] == _named(plate, "y")[0] == 0
        centre = plate.centre(OMEGA)
        apart = np.linalg.norm(centre.shift[0] - centre.shift[1])
        assert apart == pytest.approx(0.15e-6, rel=0.05)  # the quoted digits
        steep = _plate(CALCITE, 1e-3, Z, (diagonal, 0.05))
        for name in ("x", "y"):
            with pytest.raises(CrystalError, match=r"50\.0 %"):
                _named(steep, name)


def _off_axis(off: float) -> CrystalOrientation:
    """An optic axis of the biaxial medium `off` rad from the plate's normal."""
    axis = optic_axes(BIAXIAL.principal_permittivity(np.array(OMEGA)))[0]
    first = np.cross(X, axis)
    first /= np.linalg.norm(first)
    turned = math.cos(off) * axis + math.sin(off) * np.cross(axis, first)
    # The rows are the plate's axes in the principal frame.
    return CrystalOrientation(np.stack([first, np.cross(turned, first), turned]))


@pytest.mark.parametrize("off", [0.0, 1e-4])
@pytest.mark.parametrize("name", NAMES)
def test_no_name_holds_on_a_biaxial_optic_axis(name, off):
    centre = _plate(BIAXIAL, 1e-3, _off_axis(off)).centre(OMEGA)
    with pytest.raises(CrystalError, match="displacement='window'"):
        reference_branch(centre, name)
    if off == 0.0:
        # The cone's angle: measured 0.125 rad.
        assert centre.kink_shift == pytest.approx(0.125, abs=1e-3)


def test_a_plate_off_a_biaxial_optic_axis_has_two_modes():
    # The slopes at 1 mrad differ by the step over the distance (measured 4.0e-4).
    centre = _plate(BIAXIAL, 1e-3, _off_axis(1e-3)).centre(OMEGA)
    assert centre.kink_shift == pytest.approx(4.0e-4, rel=0.05)
    assert centre.kink_delay < 1e-3
    assert reference_branch(centre, "fast")[0] == 1


@pytest.mark.parametrize("cos_inside", [0.3, 0.2, 0.1])
@pytest.mark.parametrize(
    ("medium", "axis", "index"),
    [
        (SpatialMedium(material=1.0 + 0j), None, 1.0),
        (uniaxial_medium(1.0, 1.01), X, 1.0),
        (uniaxial_medium(1.01, 1.0), (1.0, 1.0, 1.0), 1.0),
        (biaxial_medium(1.0, 1.01, 1.02), CrystalOrientation(np.eye(3)), 1.0),
    ],
    ids=["glass", "positive", "negative", "biaxial"],
)
def test_a_wave_near_the_critical_angle_is_on_no_optic_axis(
    medium, axis, index, cos_inside
):
    # In glass of 1.5 the phase of a wave near the critical angle curves as
    # 1 / cos_inside^3: over one step its slopes part by more than 1e-3 below 0.2.
    dense = SpatialMedium(material=1.5 + 0j)
    angle = math.asin(index * math.sqrt(1 - cos_inside**2) / 1.5)
    plate = _plate(medium, axis=axis, tilt=((0.0, 1.0), angle), outside=dense)
    centre = plate.centre(OMEGA)
    assert centre.kink_shift < 1e-4
    assert centre.kink_delay < 1e-4
    assert reference_branch(centre, "slow")[0] == 0


def test_an_optic_axis_near_the_critical_angle_is_found():
    # The biaxial medium's optic axis along the wave inside, 0.2 from grazing the face.
    dense = SpatialMedium(material=2.5 + 0j)
    beta = math.acos(0.2)
    angle = math.asin(1.6 * math.sin(beta) / 2.5)
    # In the plate's frame the wave leans towards -x for a positive tilt about y.
    inside = np.array([-math.sin(beta), 0.0, math.cos(beta)])
    principal = optic_axes(BIAXIAL.principal_permittivity(np.array(OMEGA)))[0]
    first = np.cross(X, principal)
    first /= np.linalg.norm(first)
    inner = np.stack([first, np.cross(principal, first), principal], axis=-1)
    outer = np.stack([Y, np.cross(inside, Y), inside], axis=-1)
    orientation = CrystalOrientation(outer @ inner.T)
    plate = _plate(BIAXIAL, axis=orientation, tilt=((0.0, 1.0), angle), outside=dense)
    centre = plate.centre(OMEGA)
    assert centre.kink_shift > 0.1
    with pytest.raises(CrystalError, match="optic axis"):
        reference_branch(centre, "slow")


@pytest.mark.parametrize("tilt_axis", [(0.0, 1.0), (1.0, 1.0)])
def test_every_name_is_one_reference_for_glass(tilt_axis):
    centre = _plate(GLASS, tilt=(tilt_axis, 0.5)).centre(OMEGA)
    for values in (centre.phase, centre.delay, centre.shift, centre.round_trip):
        np.testing.assert_array_equal(values[0], values[1])
    for name in NAMES:
        assert reference_branch(centre, name)[0] in (0, 1)
    np.testing.assert_allclose(_plate(GLASS).centre(OMEGA).axes, np.eye(2), atol=1e-15)


def test_a_cubic_crystal_is_a_glass():
    # The three axes share one model: the two waves agree at every angle.
    same = constant_index(1.5)
    kappa = (np.linspace(-0.3, 0.3, 7), 0.1)
    tilt = ((0.0, 1.0), 0.2)
    medium = biaxial_medium(same, same, same)
    assert medium.optic_class == "isotropic"
    crystal = _plate(medium, axis=Z, tilt=tilt)
    glass = _plate(SpatialMedium(material=1.5 + 0j), tilt=tilt)
    np.testing.assert_allclose(
        _many(crystal, *kappa).jones, _many(glass, *kappa).jones, rtol=0, atol=3e-11
    )  # rounding of 1e4 rad through the general solver
    for name in NAMES:
        reference_branch(crystal.centre(OMEGA), name)


def test_a_delay_names_no_mode():
    centre = _plate(GLASS).centre(OMEGA)
    assert isinstance(centre, PlateCentre)
    with pytest.raises(CrystalError, match="reference must be 'slow'"):
        unchecked(reference_branch)(centre, 1e-12)


# --------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"medium": BK7}, "medium"),
        ({"outside": 1.0}, "outside"),
        ({"thickness": 0.0}, "thickness"),
        ({"thickness": math.nan}, "thickness"),
        ({"face": "bare"}, "face"),
        ({"orientation": CrystalOrientation(np.eye(3))}, "no orientation"),
        ({"medium": CALCITE}, "needs its orientation"),
        ({"rotation": np.diag([1.0, 1.0, -1.0])}, "rotation"),
        ({"medium": GRADED}, f"the plate's medium .* across the beam, .*: {FLAT}$"),
        ({"outside": GRADED}, f"the outside medium .* across the beam, .*: {FLAT}$"),
        (
            {"medium": RAMPED},
            f"the plate's medium .* density varies along z: {CONSTANT}$",
        ),
        (
            {"outside": RAMPED},
            f"the outside medium .* density varies along z: {CONSTANT}$",
        ),
    ],
)
def test_a_plate_that_is_none_is_refused(options, message):
    given = {
        "medium": GLASS,
        "thickness": 1e-3,
        "outside": AIR,
        "face": "reflectionless",
        "orientation": None,
        "rotation": np.eye(3),
    }
    # Past the test session's runtime type checks, as a user calls it.
    plate = object.__new__(PlateSolver)
    for name, value in (given | options).items():
        object.__setattr__(plate, name, value)
    with pytest.raises(CrystalError, match=message):
        plate.__post_init__()


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
def test_a_wave_that_the_bulk_takes_whole_has_met_the_entrance(face):
    # 1 cm takes exp(-785) of the field, no floating-point number: what is absorbed is
    # still what the entrance lets in, and not nothing or all.
    omega, zero = np.array([OMEGA]), np.zeros(1)
    plate = PlateSolver(
        medium=SpatialMedium(material=1.5 + 0.1j),
        thickness=1e-2,
        outside=SpatialMedium(material=1.0 + 0j),
        face=face,
        orientation=None,
        rotation=np.eye(3),
    )
    waves = plate.solve(omega, np.array([0]), zero, zero)
    entered = 1.0 if face == "reflectionless" else 0.96  # 1 - (0.5 / 2.5)^2
    taken = waves.absorbed(np.array([[0.6, 0.8j]]))
    # Rounding.
    assert taken[0] == pytest.approx(entered, rel=1e-12)
    # And nothing comes out: zero, not a very small number.
    for passed in (waves.jones, waves.middle, waves.attenuation):
        assert not np.any(passed)
