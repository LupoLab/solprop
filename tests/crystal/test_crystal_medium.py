# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A crystal medium and its orientation: validation, frames and the refusals.

SEP 8 sections 4.1, 5.2, 5.3 and the input refusals of 5.5: the medium holds the
principal permittivities and the tensor in the principal frame, the orientation is a
proper rotation whose columns are the principal axes in the laboratory frame.
"""

import dataclasses
import warnings
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from bounds import assert_within, gamma
from builders import (
    biaxial_medium,
    constant_index,
    one_pole_index,
    random_rotation,
    uniaxial_medium,
)
from crystal_route_cases import THRESHOLDS, hand_tables
from runtime_types import unchecked
from solprop.constants import C
from solprop.crystal import CrystalMedium, CrystalOrientation
from solprop.crystal.tensor import (
    contract,
    expand_contracted,
    kleinman_defect,
    symmetric_part,
)
from solprop.exceptions import CrystalError, MaterialRangeWarning, TranslationError
from solprop.nonlinear.quadratic import kerr_polarisation, quadratic_polarisation
from solprop.physdata.glasses import GlassIndex, OptmatGlass, fused_silica

_OMEGA = 2.0 * np.pi * C / 800e-9
"""800 nm, inside every test model's range."""

# A row of from_wave_normal is a product of two libm values (each within about 2u)
# rounded once, then turned by psi (two more products and a sum): within about 9u per
# entry. A dot product of two rows adds three products and two sums, so an entry of
# R R^T - 1, and det R - 1, lie within about 25u = 12.5 EPS; gamma(32) leaves a factor
# of about 2.5.
_TRIGONOMETRIC_ROUNDING = gamma(32)

# As in test_crystal_tensor.py: a rotated tensor entry is a sum of 27 products of four
# factors, within gamma_30(u) 3^(3/2) max|d| of exact; two such computations differ by
# at most twice that, 312 units of u, gamma(160) in the EPS ladder.
_ROTATION_ROUNDING = gamma(160)


def _transparent_silica() -> OptmatGlass:
    silica = fused_silica(model="recommended")
    assert isinstance(silica, OptmatGlass)
    return silica.as_transparent()


def _non_kleinman() -> np.ndarray:
    # d_31 = d_zxx and d_15 = d_xxz differ: symmetric in the two field indices, not in
    # all three (SEP 8 section 7, V-A4; BBO's measured pair, Shoji et al.).
    d = np.zeros((3, 6))
    d[2, 0] = 1.0e-12  # d_31
    d[0, 4] = 0.6e-12  # d_15
    d[2, 2] = 2.0e-12  # d_33
    return d


# Any: the keyword table mixes the constructor's field types, and the refusal cases
# pass values outside them on purpose.
def _medium_kwargs(**overrides: Any) -> dict[str, Any]:
    index = constant_index(1.5)
    kwargs: dict[str, Any] = {
        "permittivity": (index, index, index),
        "chi2": np.zeros((3, 6)),
        "form": "d",
        "source": "a test tensor",
        "symmetry_tolerance": 1e-12,
    }
    return kwargs | overrides


def _build_unchecked(**overrides: Any) -> CrystalMedium:
    # Past the test session's annotation checks, as production constructs it.
    medium = object.__new__(CrystalMedium)
    unchecked(CrystalMedium.__init__)(medium, **_medium_kwargs(**overrides))
    return medium


@dataclass(frozen=True, kw_only=True, eq=False)
class _LossyIndex(GlassIndex):
    """An absorbing index, n = 1.5 + 0.01 i at every frequency."""

    def _index_and_derivative(self, omega):
        index = np.full(np.shape(omega), 1.5 + 0.01j)
        return index, np.zeros_like(index)


@dataclass(frozen=True, kw_only=True, eq=False)
class _SilentIndex(GlassIndex):
    """n = 1.6 with a range that never warns, as OptmatGlass leaves it to optmat."""

    def _check_range(self, omega):
        pass

    def _index_and_derivative(self, omega):
        index = np.full(np.shape(omega), 1.6 + 0.0j)
        return index, np.zeros_like(index)


# --- CrystalOrientation -------------------------------------------------------------


@pytest.mark.parametrize(
    ("rotation", "message"),
    [
        (np.eye(2), r"rotation must have shape \(3, 3\)"),
        (np.full((3, 3), np.nan), "rotation must be finite"),
        (np.diag([1.0, 1.0, 1.001]), "rotation must be orthogonal"),
        # 1e-11 is beyond the rounding of any composed rotation (about 1e-15).
        (np.eye(3) * (1.0 + 1e-11), "rotation must be orthogonal"),
        (np.diag([1.0, 1.0, -1.0]), "rotation must be proper"),
        (-np.eye(3), "rotation must be proper"),
    ],
    ids=["shape", "nan", "scaled", "barely-scaled", "mirror", "inversion"],
)
def test_orientation_refuses_a_matrix_that_is_not_a_proper_rotation(rotation, message):
    # SEP 8 section 5.5, Inputs: a rotation that is not proper.
    orientation = object.__new__(CrystalOrientation)
    with pytest.raises(CrystalError, match=message):
        unchecked(CrystalOrientation.__init__)(orientation, rotation)


def test_orientation_accepts_a_rotation_off_by_rounding_and_freezes_a_copy():
    rotation = random_rotation(np.random.default_rng(11)) @ random_rotation(
        np.random.default_rng(12)
    )
    orientation = CrystalOrientation(rotation)
    # Structural: the stored matrix is a copy of the given one, not a view of it.
    assert np.array_equal(orientation.rotation, rotation)
    rotation[0, 0] = 7.0
    assert orientation.rotation[0, 0] != 7.0
    with pytest.raises(ValueError, match="read-only"):
        orientation.rotation[0, 0] = 0.0


@given(
    theta=st.floats(-10.0, 10.0),
    phi=st.floats(-10.0, 10.0),
    psi=st.floats(-10.0, 10.0),
)
def test_from_wave_normal_puts_the_wave_normal_at_theta_phi(theta, phi, psi):
    rotation = CrystalOrientation.from_wave_normal(theta, phi, psi).rotation
    wave_normal = np.array(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )
    lab_z = np.array([0.0, 0.0, 1.0])
    # The rows of R are the laboratory axes in the principal frame; R^T z_l picks the
    # third, two libm values times one rounding each side: gamma(4).
    assert_within(rotation.T @ lab_z, wave_normal, gamma(4))
    # psi turns the transverse axes about the wave normal and leaves it in place.
    unturned = CrystalOrientation.from_wave_normal(theta, phi).rotation
    assert_within(rotation.T @ lab_z, unturned.T @ lab_z, gamma(4))
    # Proper: orthogonal and det +1, to the rounding of the trigonometric rows.
    assert_within(rotation @ rotation.T, np.eye(3), _TRIGONOMETRIC_ROUNDING, scale=1.0)
    assert np.linalg.det(rotation) == pytest.approx(
        1.0, rel=0.0, abs=_TRIGONOMETRIC_ROUNDING
    )


def test_from_wave_normal_axes_follow_the_stated_convention():
    theta, phi = 0.7, 1.9
    rotation = CrystalOrientation.from_wave_normal(theta, phi).rotation
    x_lab = [np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)]
    y_lab = [-np.sin(phi), np.cos(phi), 0.0]
    # One product of two libm values per entry, the same on both sides: gamma(4).
    assert_within(rotation[0], x_lab, gamma(4))
    assert_within(rotation[1], y_lab, gamma(4))
    # Right-handed triad: x_l x y_l = z_l, to the rounding of the rows.
    assert_within(
        np.cross(rotation[0], rotation[1]), rotation[2], _TRIGONOMETRIC_ROUNDING
    )
    # psi = pi/2 turns x_l onto y_l and y_l onto -x_l (right-hand rule about z_l).
    turned = CrystalOrientation.from_wave_normal(theta, phi, np.pi / 2).rotation
    assert_within(turned[0], rotation[1], _TRIGONOMETRIC_ROUNDING, scale=1.0)
    assert_within(turned[1], -rotation[0], _TRIGONOMETRIC_ROUNDING, scale=1.0)


@pytest.mark.parametrize(
    ("angles", "name"),
    [
        ((np.nan, 0.0, 0.0), "theta"),
        ((0.0, np.inf, 0.0), "phi"),
        ((0.0, 0.0, np.nan), "psi"),
    ],
)
def test_from_wave_normal_refuses_a_non_finite_angle(angles, name):
    with pytest.raises(CrystalError, match=f"{name} must be finite"):
        CrystalOrientation.from_wave_normal(*angles)


# --- CrystalMedium: the tensor --------------------------------------------------------


def test_non_kleinman_tensor_is_refused_by_name():
    # SEP 8 section 7, V-A4: refused by name without symmetrise. Its defect is
    # (1.0 - 2.2 / 3) / 2.0 = 0.13 (below), far beyond the 1e-3 tolerance passed here.
    with pytest.raises(CrystalError, match="Kleinman defect"):
        CrystalMedium(**_medium_kwargs(chi2=_non_kleinman(), symmetry_tolerance=1e-3))


def test_symmetrise_records_the_discarded_part():
    # SEP 8 section 7, V-A4: with symmetrise=True, the symmetric part and the size of
    # the discarded part.
    given_d = _non_kleinman()
    medium = CrystalMedium(
        **_medium_kwargs(chi2=given_d, symmetry_tolerance=1e-3, symmetrise=True)
    )
    full = expand_contracted(given_d)
    # The same functions on the same input: identical operations, so exact.
    assert np.array_equal(medium.d, contract(symmetric_part(full)))
    assert medium.discarded == kleinman_defect(full)
    # And the values themselves. The class {zxx, xzx, xxz} holds d_31 once and d_15
    # twice, so d_31 and d_15 both become (d_31 + 2 d_15) / 3; the largest departure
    # is d_31's, relative to d_33. symmetric_part sums six terms and divides, the
    # expected value two terms and a division: gamma(8). The defect's subtraction
    # loses no more than a factor of 1/(1 - 0.73) = 4 of that: gamma(32).
    mean = (1.0e-12 + 2 * 0.6e-12) / 3.0
    assert medium.d[2, 0] == pytest.approx(mean, rel=gamma(8))
    assert medium.d[0, 4] == pytest.approx(mean, rel=gamma(8))
    assert medium.discarded == pytest.approx((1.0e-12 - mean) / 2.0e-12, rel=gamma(32))
    # The given tensor is kept as given.
    assert np.array_equal(medium.chi2, given_d)


def test_a_symmetric_tensor_is_kept_and_nothing_discarded():
    d = contract(symmetric_part(expand_contracted(_non_kleinman())))
    medium = CrystalMedium(**_medium_kwargs(chi2=d))
    # Structural: an accepted tensor is stored as given, and nothing was discarded.
    assert np.array_equal(medium.d, d)
    assert medium.discarded == 0.0
    with pytest.raises(ValueError, match="read-only"):
        medium.d[0, 0] = 1.0


def test_form_chi2_is_twice_form_d():
    # SEP 8 section 4.1: chi2 = 2 d. The same numbers given as
    # chi2 give half the d and half the polarisation.
    numbers = contract(symmetric_part(expand_contracted(_non_kleinman())))
    as_d = CrystalMedium(**_medium_kwargs(chi2=numbers, form="d"))
    as_chi2 = CrystalMedium(**_medium_kwargs(chi2=numbers, form="chi2"))
    field = np.random.default_rng(3).uniform(-1.0, 1.0, size=(4, 3)) * 1e9
    # Structural: halving is exact in binary64 and commutes with every rounding of the
    # polarisation (no value here is near underflow).
    assert np.array_equal(as_chi2.d, as_d.d / 2.0)
    assert np.array_equal(
        quadratic_polarisation(as_chi2.d, field),
        quadratic_polarisation(as_d.d, field) / 2.0,
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"chi2": np.zeros((3, 5))}, r"chi2 must have shape \(3, 6\)"),
        ({"chi2": np.full((3, 6), np.nan)}, "chi2 must be finite"),
        ({"chi2": np.full((3, 6), np.inf)}, "chi2 must be finite"),
        ({"form": "pm/V"}, "form must be 'd' or 'chi2'"),
        ({"source": ""}, "source must name"),
        ({"source": "   "}, "source must name"),
        ({"source": 3}, "source must name"),
        ({"symmetrise": "no"}, "symmetrise must be True or False"),
        ({"symmetrise": 1}, "symmetrise must be True or False"),
        ({"symmetry_tolerance": -1e-3}, "symmetry_tolerance must be finite"),
        ({"symmetry_tolerance": np.nan}, "symmetry_tolerance must be finite"),
        ({"symmetry_tolerance": "0"}, "symmetry_tolerance must be finite"),
        ({"chi2": np.zeros((3, 6), dtype=complex)}, "chi2 must be real"),
        ({"handedness": "left"}, "left-handed principal frames are not supported yet"),
        ({"chi3": 1e-22}, "chi3_source must name"),
        ({"chi3": 1e-22, "chi3_source": ""}, "chi3_source must name"),
        ({"chi3": 1e-22, "chi3_source": "  "}, "chi3_source must name"),
        ({"chi3": 1e-22, "chi3_source": 5}, "chi3_source must name"),
        ({"chi3": np.inf, "chi3_source": "a source"}, "chi3 must be finite"),
        ({"chi3": np.nan, "chi3_source": "a source"}, "chi3 must be finite"),
        ({"permittivity": (constant_index(1.5),) * 2}, "permittivity must be three"),
        ({"permittivity": (1.5, 1.5, 1.5)}, "permittivity must be three"),
    ],
    ids=[
        "chi2-shape",
        "chi2-nan",
        "chi2-inf",
        "form",
        "source-empty",
        "source-blank",
        "source-not-a-string",
        "symmetrise-string",
        "symmetrise-integer",
        "tolerance-negative",
        "tolerance-nan",
        "tolerance-string",
        "chi2-complex",
        "left-handed",
        "chi3-unsourced",
        "chi3-source-empty",
        "chi3-source-blank",
        "chi3-source-not-a-string",
        "chi3-inf",
        "chi3-nan",
        "two-models",
        "not-models",
    ],
)
def test_medium_refuses_a_malformed_input_by_name(overrides, message):
    # SEP 8 sections 4.1 and 5.2: every malformed input is refused, naming it.
    with pytest.raises(CrystalError, match=message):
        _build_unchecked(**overrides)


def test_medium_keeps_a_sourced_chi3():
    medium = biaxial_medium(1.5, 1.6, 1.7, chi3=2e-22)
    assert medium.chi3 == 2e-22
    assert medium.chi3_source == "a test chi3"


@pytest.mark.parametrize(
    "chi3",
    [
        True,
        False,
        np.bool_(True),
        1e-22 + 0j,
        np.complex128(1e-22),
        np.array(1e-22 + 0j),
        np.nan,
        -np.inf,
        np.array([1e-22]),
        np.array([[1e-22]]),
        "1e-22",
        b"1e-22",
        object(),
        10**400,
        Decimal("1e-22"),
    ],
    ids=[
        "true",
        "false",
        "numpy-bool",
        "python-complex",
        "numpy-complex",
        "complex-0d-array",
        "nan",
        "minus-inf",
        "1d-array",
        "2d-array",
        "string",
        "bytes",
        "object",
        "int-beyond-float",
        "decimal",
    ],
)
def test_medium_refuses_a_chi3_that_is_not_a_finite_real_number(chi3):
    # A chi3 of the wrong kind is refused by CrystalError naming chi3 and the value:
    # never truncated (a complex number's imaginary part, a bool's 1), never a bare
    # TypeError or a NumPy warning (warnings are errors here).
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(CrystalError) as refused:
            _build_unchecked(chi3=chi3, chi3_source="a source")
    message = str(refused.value)
    assert "chi3 must be finite and real" in message
    assert repr(chi3) in message


@pytest.mark.parametrize(
    ("chi3", "held"),
    [
        (-2e-22, -2e-22),
        (0.0, 0.0),
        (3, 3.0),
        (np.float64(2e-22), 2e-22),
        (np.float32(0.5), 0.5),
        (np.int64(-1), -1.0),
        (np.array(2e-22), 2e-22),
        (Fraction(1, 10**22), 1e-22),
        (np.float16(0.5), 0.5),
        (np.longdouble(-0.25), -0.25),
    ],
    ids=[
        "negative",
        "zero",
        "int",
        "float64",
        "float32",
        "numpy-int",
        "0d-array",
        "fraction",
        "float16",
        "longdouble",
    ],
)
def test_medium_holds_a_real_chi3_as_its_float(chi3, held):
    # A finite real number of any sign (a negative chi3 is self-defocusing), any
    # numbers.Real (a Fraction too, as the tables take it), or a 0-d real array is
    # accepted and held as the Python float of its value. A Decimal is not a
    # numbers.Real and is refused, by the tables as by the medium.
    medium = _build_unchecked(chi3=chi3, chi3_source="a source")
    assert type(medium.chi3) is float
    assert medium.chi3 == held


@pytest.mark.parametrize("chi3", [-0.0, np.float64(-0.0), np.array(-0.0)])
def test_medium_holds_a_negative_zero_chi3_as_zero(chi3):
    # -0.0 is the stated value 0.0, no Kerr term: held as +0.0, so that it is keyed
    # as 0.0 is and the record stores one value.
    medium = _build_unchecked(chi3=chi3, chi3_source="a source")
    assert medium.chi3 is not None and medium.chi3 == 0.0
    assert np.copysign(1.0, medium.chi3) == 1.0


def test_medium_and_tables_take_the_same_kinds_of_chi3():
    # The medium's coefficient crosses into the run's tables: both take any
    # numbers.Real but a bool (a Fraction too) as its float, and both refuse a
    # Decimal, which is not a numbers.Real. Production runs past the session's
    # annotation checks, which would refuse a Fraction for its float annotation;
    # the tables' check runs as their validation does.
    margin = dataclasses.replace(THRESHOLDS, product_margin=0.45)  # a test value
    fraction = Fraction(1, 10**22)
    decimal = Decimal("1e-22")
    assert _build_unchecked(chi3=fraction, chi3_source="a source").chi3 == 1e-22
    with pytest.raises(CrystalError, match=r"chi3 must be finite and real"):
        _build_unchecked(chi3=decimal, chi3_source="a source")
    tables = hand_tables("line", thresholds=margin)
    object.__setattr__(tables, "chi3", fraction)
    tables.validate()
    assert type(tables.chi3) is float
    assert tables.chi3 == 1e-22
    object.__setattr__(tables, "chi3", decimal)
    with pytest.raises(TranslationError, match=r"CrystalTables\.chi3 must be a finite"):
        tables.validate()


def test_medium_and_kerr_polarisation_refuse_chi3_alike():
    # One check serves both: the checked polarisation refuses what the medium refuses,
    # with the same message, and takes what it takes.
    field = np.array([0.0, 0.0, 1e9])
    for chi3 in (True, 1e-22 + 0j, np.complex128(1e-22), np.array([1e-22]), "x"):
        with pytest.raises(CrystalError) as medium_refusal:
            _build_unchecked(chi3=chi3, chi3_source="a source")
        with pytest.raises(CrystalError) as kerr_refusal:
            unchecked(kerr_polarisation)(chi3, field)
        assert str(kerr_refusal.value) == str(medium_refusal.value)
    assert (
        unchecked(kerr_polarisation)(np.array(2e-22), field)[2]
        == (kerr_polarisation(2e-22, field)[2])
    )


# --- CrystalMedium: the stated optic class ------------------------------------------


def test_uniaxial_constructor_builds_the_same_medium_as_passing_the_ordinary_model_twice():  # noqa: E501 - the name says what is compared
    # SEP 8 section 5.2: CrystalMedium.uniaxial states the uniaxial case and builds
    # the medium the ordinary constructor builds from (n_o, n_o, n_e). A tensor that
    # needs symmetrising, so that d and discarded are not trivially zero.
    ordinary, extraordinary = constant_index(1.5), constant_index(1.6)
    arguments: dict[str, Any] = {
        "chi2": _non_kleinman(),
        "form": "chi2",
        "source": "a test tensor",
        "symmetry_tolerance": 1e-3,
        "symmetrise": True,
        "chi3": 2e-22,
        "chi3_source": "a test chi3",
    }
    stated = CrystalMedium.uniaxial(
        ordinary=ordinary, extraordinary=extraordinary, **arguments
    )
    twice = CrystalMedium(permittivity=(ordinary, ordinary, extraordinary), **arguments)
    # The same models by identity, and the same derived fields: the same operations
    # on the same input, so exact.
    assert stated.permittivity[0] is ordinary
    assert stated.permittivity[1] is ordinary
    assert stated.permittivity[2] is extraordinary
    assert np.array_equal(stated.d, twice.d)
    assert np.array_equal(stated.chi2, twice.chi2)
    assert stated.discarded == twice.discarded
    assert stated.discarded > 0.0  # the premise: a part was discarded
    assert (stated.form, stated.source) == ("chi2", "a test tensor")
    assert stated.symmetrise is True
    assert (stated.chi3, stated.chi3_source) == (2e-22, "a test chi3")
    assert stated.optic_class == twice.optic_class == "uniaxial"


_FIRST, _EQUAL, _OTHER = constant_index(1.5), constant_index(1.5), constant_index(1.6)
"""Three models: `_EQUAL` has `_FIRST`'s values but is a distinct object."""


@pytest.mark.parametrize(
    ("models", "expected"),
    [
        ((_FIRST, _OTHER, constant_index(1.7)), "biaxial"),
        ((_FIRST, _FIRST, _OTHER), "uniaxial"),
        ((_FIRST, _FIRST, _FIRST), "isotropic"),
        ((_FIRST, _EQUAL, _OTHER), "biaxial"),
        ((_OTHER, _FIRST, _FIRST), "biaxial"),
        ((_FIRST, _OTHER, _FIRST), "biaxial"),
        ((_FIRST, _EQUAL, _FIRST), "biaxial"),
    ],
    ids=[
        "three-models",
        "one-object-on-axes-1-2",
        "one-object-on-all-axes",
        "equal-values-distinct-objects",
        "one-object-on-axes-2-3",
        "one-object-on-axes-1-3",
        "equal-values-on-all-axes",
    ],
)
def test_optic_class_follows_the_identity_of_the_models(models, expected):
    # SEP 8 sections 5.2 and 6.3 part 1: the uniaxial case is stated by passing one
    # model object for principal axes 1 and 2, never inferred from equal values.
    medium = CrystalMedium(**_medium_kwargs(permittivity=models))
    assert medium.optic_class == expected


def test_uniaxial_constructor_refuses_one_model_for_both_indices():
    # SEP 8 section 5.2: one object for the ordinary and the extraordinary index is
    # an isotropic medium, not a uniaxial one; refused by name.
    index = constant_index(1.5)
    with pytest.raises(CrystalError, match="extraordinary must be a model distinct"):
        CrystalMedium.uniaxial(
            ordinary=index,
            extraordinary=index,
            chi2=np.zeros((3, 6)),
            form="d",
            source="a test tensor",
            symmetry_tolerance=1e-12,
        )


# --- CrystalMedium: permittivities --------------------------------------------------


def test_principal_permittivity_is_the_square_of_each_axis_index():
    strength, pole = 1.2, 0.1  # pole at 100 nm
    medium = uniaxial_medium(1.5, one_pole_index(strength, pole))
    wavelength = np.array([[500e-9, 800e-9], [1.2e-6, 2.0e-6]])
    eps = medium.principal_permittivity(2.0 * np.pi * C / wavelength)
    assert eps.shape == (2, 2, 3)
    # n^2 = 1 + B lambda^2 / (lambda^2 - lambda_0^2), with lambda in microns,
    # independently of the model's u = 1/lambda^2 form. The two paths take a handful
    # of operations each, and the conversion through omega adds two: gamma(16).
    squared = (wavelength * 1e6) ** 2
    extraordinary = 1.0 + strength * squared / (squared - pole**2)
    assert_within(eps[..., 2], extraordinary, gamma(16))
    # The constant index: n^2 = 1 + (n^2 - 1) after a square root and a square.
    assert_within(eps[..., 0], np.full((2, 2), 2.25), gamma(8))
    # Axes 1 and 2 share one model: the same operations, so exactly equal.
    assert np.array_equal(eps[..., 0], eps[..., 1])


@pytest.mark.parametrize("omega", [0.0, -_OMEGA, np.nan, np.inf])
def test_zero_frequency_is_refused(omega):
    # SEP 8 section 5.5, Inputs: zero, negative or non-finite frequencies are
    # refused by name before any model divides by omega.
    medium = uniaxial_medium(1.5, 1.6)
    with pytest.raises(CrystalError, match="omega must be finite and positive"):
        medium.principal_permittivity(np.array([_OMEGA, omega]))


def test_frequency_outside_the_model_range_is_refused_by_name():
    # SEP 8 section 5.5, Inputs. Only axis 3's model ends at 1 um, so
    # the refusal names axis 3, and 1.2 um lies beyond it.
    narrow = constant_index(1.6, wavelength_range=(200e-9, 1e-6))
    medium = uniaxial_medium(1.5, narrow)
    with pytest.raises(CrystalError, match="principal permittivity 3 is evaluated"):
        medium.principal_permittivity(np.array([_OMEGA, 2.0 * np.pi * C / 1.2e-6]))


def test_the_range_refusal_holds_on_every_call_without_a_warning():
    # The range is tested against the model's wavelength_range directly: a model
    # that never warns (as an optmat adapter, whose warning is raised once per
    # adapter or context) is refused on a repeated call too.
    silent = _SilentIndex(
        name="silent",
        source="silent",
        wavelength_range=(200e-9, 1e-6),
        citation="a test index that does not warn",
    )
    medium = uniaxial_medium(1.5, silent)
    beyond = np.array(2.0 * np.pi * C / 1.2e-6)
    for _ in range(2):
        with pytest.raises(CrystalError, match="outside its model's range"):
            medium.principal_permittivity(beyond)


def test_an_absorption_a_transparent_optmat_model_drops_is_refused_only_once_warned():
    # Documents a limitation; the Phase 1 issue on refusing a transparent optmat
    # model's dropped absorption directly tracks it. Beyond its bound, a
    # transparent adapter raises a MaterialRangeWarning once per adapter (outside a
    # run), and the refusal rests on that warning.
    absorbing = np.array(2.0 * np.pi * C / 170e-9)  # fit/SiO2: about 510 /m at 170 nm
    fresh = _transparent_silica()
    with pytest.raises(CrystalError, match=r"its model warns: .*absorption"):
        biaxial_medium(1.5, 1.6, fresh).principal_permittivity(absorbing)
    warned = _transparent_silica()
    with pytest.warns(MaterialRangeWarning, match="absorption"):
        warned.permittivity(absorbing)
    # The adapter has warned, so the same band is now accepted silently. When the
    # refusal no longer depends on the warning this fails: make it a refusal then.
    eps = biaxial_medium(1.5, 1.6, warned).principal_permittivity(absorbing)
    assert eps.shape == (3,)


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (
            _LossyIndex(
                name="lossy",
                source="lossy",
                wavelength_range=(100e-9, 10e-6),
                citation="an absorbing test index",
            ),
            "principal permittivity 2 must be real",
        ),
        # Below its 1 um pole the one-pole model's n^2 is negative: opaque.
        (one_pole_index(1.0, 1.0), "principal permittivity 2 must be positive"),
    ],
    ids=["absorbing", "opaque"],
)
def test_a_crystal_that_is_not_transparent_is_refused(model, message):
    # The crystal is transparent; loss is deferred (issue #957).
    medium = biaxial_medium(1.5, model, 1.7)
    with pytest.raises(CrystalError, match=message):
        medium.principal_permittivity(np.array(_OMEGA))


def test_permittivity_lab_has_the_principal_values_as_eigenvalues():
    # SEP 8 section 4.1: eps_l = R diag(eps) R^T.
    medium = biaxial_medium(1.5, 1.6, one_pole_index(1.4, 0.15))
    omega = np.array([_OMEGA, 2.0 * _OMEGA])
    principal = medium.principal_permittivity(omega)
    rng = np.random.default_rng(7)
    for _ in range(8):
        orientation = CrystalOrientation(random_rotation(rng))
        lab = medium.permittivity_lab(omega, orientation)
        assert lab.shape == (2, 3, 3)
        # Structural: the tensor is symmetrised exactly.
        assert np.array_equal(lab, np.swapaxes(lab, -1, -2))
        # Forming R diag R^T rounds each entry within gamma(5) max(eps); R from QR is
        # orthogonal within a few EPS, which moves eigenvalues by as much relative;
        # the symmetric eigensolver is backward stable, within a modest multiple of
        # EPS ||A|| for n = 3. gamma(64) of the largest value covers the three.
        bound = gamma(64) * np.max(principal)
        eigenvalues = np.linalg.eigvalsh(lab)
        assert_within(eigenvalues, np.sort(principal, axis=-1), bound, scale=1.0)
        # And each principal axis, column a of R in the laboratory frame, is the
        # eigenvector of eps_a: R^T diag R would share the eigenvalues, not these.
        # One more product with R adds gamma(5) to the same scale.
        for axis in range(3):
            column = orientation.rotation[:, axis]
            assert_within(
                lab @ column,
                principal[:, axis, None] * column,
                bound + gamma(5) * np.max(principal),
                scale=1.0,
            )


def test_d_lab_rotates_the_polarisation():
    # SEP 8 section 4.1: the tensor rotates on all three indices, so the laboratory
    # tensor driven by the laboratory field R E gives the rotated polarisation R P.
    rng = np.random.default_rng(9)
    d = contract(
        symmetric_part(expand_contracted(rng.uniform(-1.0, 1.0, (3, 6)) * 1e-12))
    )
    medium = biaxial_medium(1.5, 1.6, 1.7, d)
    field = rng.uniform(-1.0, 1.0, size=(5, 3)) * 1e9
    for theta, phi, psi in [(0.3, 0.4, 0.5), (1.2, -2.0, 3.0), (np.pi / 2, 0.0, 0.0)]:
        orientation = CrystalOrientation.from_wave_normal(theta, phi, psi)
        rotation = orientation.rotation
        actual = quadratic_polarisation(medium.d_lab(orientation), field @ rotation.T)
        expected = quadratic_polarisation(medium.d, field) @ rotation.T
        # As test_crystal_tensor.py's rotation identity: each rotation adds a
        # gamma_30-type relative rounding, within four times the tensor's bound,
        # relative to the polarisation's natural scale 2 eps0 max|d| |E|^2.
        scale = np.linalg.norm(quadratic_polarisation(np.abs(medium.d), np.abs(field)))
        assert_within(actual, expected, 4 * _ROTATION_ROUNDING, scale=scale)
