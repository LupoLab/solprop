# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Optic axes and the degeneracy check (SEP 8 sections 4.5 and 6.3 part 1, V-G3).

``optic_axes`` is tested against the forward-branch solver, which does not use it: the
two forward roots coincide on each returned axis, and off it their separation in
``u = 1 / n^2`` is the Fresnel result ``|1/eps_max - 1/eps_min| sin(theta_1)
sin(theta_2)``, with ``theta_j`` the angles to the two axes. ``check_no_degeneracy`` is
tested on media built so that the degeneracy lies where a sampling or an edge test
would miss it: an axis that crosses the cone between sampled frequencies, a pair of
birefringence zeros and a tangential one inside the band.

Tolerances of class R (``docs/dev/testing.md`` section 3). ``_EIGEN_ROUNDING`` is the
backward error of LAPACK's QR iteration on a 4 x 4 matrix with the tens of roundings
the solver adds, as in ``test_crystal_branches.py``; on the forward roots it multiplies
``||K||`` alone. The solver's roots are the Ritz values of a symmetric 2 x 2 matrix in
the computed forward subspace, whose error does not grow as the forward roots close,
so no bound here carries the condition number of an eigenvector matrix, which is
unbounded at the double root of an optic axis.
A refused frequency is compared with the constructed zero within the root finder's
stopping tolerance plus the shift that the rounding of ``n_a - n_b`` causes.
"""

import dataclasses
import math
import re
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from bounds import EPS, assert_within, gamma
from builders import (
    TEST_INDEX_RANGE,
    biaxial_medium,
    constant_index,
    polynomial_index,
    uniaxial_medium,
)
from runtime_types import unchecked
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalMedium,
    CrystalOrientation,
    berreman_matrices,
    check_no_degeneracy,
    forward_branches,
    gauge,
    optic_axes,
)
from solprop.exceptions import CrystalError
from solprop.physdata.glasses import GlassIndex

_OMEGA = 2.0 * np.pi * C / 800e-9
"""800 nm, rad/s."""
_K0 = _OMEGA / C
_OMEGA_MIN = 2.0 * np.pi * C / 1000e-9
_OMEGA_MAX = 2.0 * np.pi * C / 600e-9
"""The band of the check tests, 600 nm to 1 um, inside every test model's range."""

# Test values: SEP 8 Appendix E sets none of these thresholds.
_CONE = 10e-3
_MARGIN = 2e-3
_BIREFRINGENCE_TOLERANCE = 1e-6
_SAMPLES = 64
_SEPARATION_MARGIN = 1e-3
"""Every sample of the root tests is separated by more than 1.4 omega / c."""

_EIGEN_ROUNDING = gamma(64)
_INDEX_ROUNDING = gamma(8)
"""Relative rounding of ``n_a - n_b`` from a polynomial index: its evaluation, the
square the medium returns and the square root the check takes, a few operations each."""
_BRENTQ = 4.0 * EPS
"""scipy's brentq stops within ``xtol + rtol |omega|``; the check sets ``rtol`` to
scipy's least, ``4 eps``, and ``xtol`` to 1 rad/s, below it on any optical band."""
_BRENT_BOUNDED = 2.0 * math.sqrt(EPS)
"""scipy's bounded Brent minimiser stops with its point within
``2 (sqrt(eps) |omega| + xatol / 3)`` of the minimum, ``xatol`` 1e-5 rad/s."""

_ORDINARY = 1.6
_OMEGA_ZERO = 2.2e15
"""A constructed zero of the birefringence, rad/s, between the samples of the band."""
_ACROSS = _OMEGA_MAX - _OMEGA_MIN


def _check(medium, orientation, **overrides) -> None:
    arguments = {
        "omega_min": _OMEGA_MIN,
        "omega_max": _OMEGA_MAX,
        "cone_half_angle": _CONE,
        "angular_margin": _MARGIN,
        "birefringence_tolerance": _BIREFRINGENCE_TOLERANCE,
        "n_band_samples": _SAMPLES,
    } | overrides
    # Past the annotation hook, as production calls it, so that the malformed
    # arguments reach the function's own refusals.
    unchecked(check_no_degeneracy)(medium, orientation, **arguments)


def _refusal(medium, orientation, **overrides) -> tuple[str, float, np.ndarray]:
    """Return the refusal's message, its frequency and its direction."""
    with pytest.raises(CrystalError) as refused:
        _check(medium, orientation, **overrides)
    message = str(refused.value)
    omega = re.search(r"omega = ([-+0-9.e]+) rad/s", message)
    direction = re.search(r"direction \(([^)]*)\)", message)
    assert omega is not None, message
    assert direction is not None, message
    vector = np.array([float(part) for part in direction.group(1).split(",")])
    return message, float(omega.group(1)), vector


def _named_angle(message: str) -> float:
    angle = re.search(r"lies ([-+0-9.e]+) rad from", message)
    assert angle is not None, message
    return float(angle.group(1))


def _toward(direction: np.ndarray) -> CrystalOrientation:
    """Return the orientation whose laboratory z axis is `direction` (principal)."""
    theta = math.atan2(math.hypot(direction[0], direction[1]), direction[2])
    return CrystalOrientation.from_wave_normal(
        theta, math.atan2(direction[1], direction[0])
    )


def _line_angle(first: np.ndarray, second: np.ndarray) -> float:
    """Return the angle between two lines, accurate when it is small."""
    return math.atan2(
        float(np.linalg.norm(np.cross(first, second))), abs(float(first @ second))
    )


def _roots(medium, orientation) -> tuple[np.ndarray, float]:
    """Return the forward roots at q = 0 over omega / c, and their rounding bound.

    The bound is ``_EIGEN_ROUNDING ||K|| / (omega / c)`` of the impedance-scaled
    Berreman matrix: the roots are the Ritz values of a symmetric 2 x 2 matrix
    (Weyl's inequality) projected on the computed forward subspace, whose error is
    of order ``eps ||K||`` times ``||K||^2`` over the smaller nonzero singular value
    of ``(K - b_0)(K - b_1)``; the forward and backward roots here are more than
    2.8 omega / c apart, so that ratio is of order one, whatever the forward gap.
    """
    permittivity = medium.permittivity_lab(np.asarray(_OMEGA), orientation)
    zero = np.asarray(0.0)
    branches = forward_branches(
        permittivity,
        np.asarray(_OMEGA),
        zero,
        zero,
        separation_margin=_SEPARATION_MARGIN,
    )
    k_matrix, _ = berreman_matrices(permittivity, np.asarray(_OMEGA), zero, zero)
    impedance = 1.0 / (EPS0 * C)
    scale = np.array([1.0, 1.0, impedance, impedance])
    scaled = k_matrix * scale[:, None] / scale[None, :]
    bound = _EIGEN_ROUNDING * np.linalg.norm(scaled, 2) / _K0
    return branches.k_z / _K0, float(bound)


_INDEX = st.floats(1.4, 2.4)


@given(_INDEX, _INDEX, _INDEX, st.floats(0.0, 2.0 * np.pi))
def test_wave_normal_along_an_optic_axis_has_coincident_roots(
    n_1: float, n_2: float, n_3: float, turn: float
) -> None:
    # SEP 8 section 6.3 part 1: the axes are those of the closed form; the forward
    # solver, which does not use it, is the independent construction.
    indices = np.array([n_1, n_2, n_3])
    assume(np.min(np.abs(indices - np.roll(indices, 1))) > 0.02)
    medium = biaxial_medium(n_1, n_2, n_3)
    principal = medium.principal_permittivity(np.asarray(_OMEGA))
    axes = optic_axes(principal)
    assert axes.shape == (2, 3)
    inverse = 1.0 / principal
    spread = float(np.max(inverse) - np.min(inverse))
    for axis in axes:
        assert_within(np.linalg.norm(axis), 1.0, gamma(8), what="unit axis")
        roots, root_bound = _roots(medium, _toward(axis))
        # The roots carry the Ritz step's rounding (see _roots); the axis itself, a
        # few roundings off, adds a gap of a few eps (the Fresnel spread times its
        # angle), far inside it.
        assert abs(roots[0] - roots[1]) <= root_bound

        # 1e-3 rad away, about a direction the hypothesis draws.
        other = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.eye(3)[1]
        first = np.cross(axis, other)
        first /= np.linalg.norm(first)
        second = np.cross(axis, first)
        away = 1e-3
        normal = math.cos(away) * axis + math.sin(away) * (
            math.cos(turn) * first + math.sin(turn) * second
        )
        roots, root_bound = _roots(medium, _toward(normal))
        # The two roots are now well apart...
        assert roots[0] - roots[1] > 1e6 * root_bound
        # ... by exactly the Fresnel separation in u = 1 / n^2; u = n^-2 moves by
        # 2 n^-3 per unit of n, and the formula carries a few roundings of spread.
        fresnel = (
            spread
            * math.sin(_line_angle(normal, axes[0]))
            * math.sin(_line_angle(normal, axes[1]))
        )
        separation = roots[1] ** -2 - roots[0] ** -2
        bound = 4.0 * root_bound / float(np.min(roots)) ** 3 + gamma(16) * spread
        assert_within(separation, fresnel, bound, scale=1.0, what="Fresnel gap")


_WIDE_CONE = 0.05
"""A test value, rad: a cone wide enough that the corrections of the q != 0 tests stand
far above the rounding of the gap."""
_INDEX_NARROW = st.floats(1.5, 1.9)
"""Indices whose relative spread, below 0.27, keeps the neglected terms small."""


def _index_pair(principal: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Return the two indices of a principal-frame wave normal, the larger first.

    The wave-normal eigenproblem, independent of the Berreman solver: the nonzero
    eigenvalues of ``P eta P``, with ``P`` the projector normal to `normal`, are
    ``u = 1 / n^2``; eigvalsh sorts them ascending after the zero of ``normal``.
    """
    projector = np.eye(3) - np.outer(normal, normal)
    values = np.linalg.eigvalsh(projector @ np.diag(1.0 / principal) @ projector)
    return values[1:] ** -0.5


def _oblique_gap(medium, orientation, theta: float, azimuth: float):
    """Return the forward gap at the q of a wave normal `theta` from lab z, and more.

    ``q = n_min (omega / c) sin(theta) (cos(azimuth), sin(azimuth))``, so that each
    branch's wave normal lies within `theta` of the laboratory ``z`` axis. Returns the
    gap ``(k_z,0 - k_z,1) / (omega / c)``, the Fresnel ``n_1 - n_2`` at the mean of the
    two branches' wave normals, the larger of their angles from ``z``, and the gap's
    rounding bound (see ``_roots``).
    """
    principal = medium.principal_permittivity(np.asarray(_OMEGA))
    permittivity = medium.permittivity_lab(np.asarray(_OMEGA), orientation)
    radius = float(np.sqrt(np.min(principal))) * _K0 * math.sin(theta)
    k_x, k_y = radius * math.cos(azimuth), radius * math.sin(azimuth)
    branches = forward_branches(
        permittivity,
        np.asarray(_OMEGA),
        np.asarray(k_x),
        np.asarray(k_y),
        separation_margin=_SEPARATION_MARGIN,
    )
    wavevectors = np.stack([np.full(2, k_x), np.full(2, k_y), branches.k_z])
    # Unit wave normals as columns, in the principal frame (v_c = R^T v_l).
    normals = wavevectors / np.linalg.norm(wavevectors, axis=0)
    mean = (orientation.rotation.T @ normals).sum(axis=1)
    indices = _index_pair(principal, mean / np.linalg.norm(mean))
    widest = float(np.max(np.arctan2(radius, branches.k_z)))
    k_matrix, _ = berreman_matrices(
        permittivity, np.asarray(_OMEGA), np.asarray(k_x), np.asarray(k_y)
    )
    impedance = 1.0 / (EPS0 * C)
    scale = np.array([1.0, 1.0, impedance, impedance])
    scaled = k_matrix * scale[:, None] / scale[None, :]
    rounding = _EIGEN_ROUNDING * np.linalg.norm(scaled, 2) / _K0
    gap = float(branches.k_z[0] - branches.k_z[1]) / _K0
    return gap, float(indices[0] - indices[1]), widest, float(rounding)


@given(
    st.tuples(_INDEX_NARROW, _INDEX_NARROW, _INDEX_NARROW),
    st.booleans(),
    st.floats(_WIDE_CONE + _MARGIN, np.pi / 2),
    st.floats(0.0, 2.0 * np.pi),
    st.floats(0.0, 2.0 * np.pi),
    st.floats(0.0, _WIDE_CONE),
    st.floats(0.0, 2.0 * np.pi),
)
def test_gap_away_from_q_zero_is_the_fresnel_gap_to_first_order_in_the_cone(
    indices: tuple[float, float, float],
    uniaxial: bool,
    from_axis: float,
    turn: float,
    roll: float,
    theta: float,
    azimuth: float,
) -> None:
    # The Notes of check_no_degeneracy (SEP 8 sections 4.5 and 6.3 part 1): at
    # q != 0 the forward gap k_z,0 - k_z,1 is, over omega / c, the Fresnel n_1 - n_2
    # at the branches' mean wave normal, with relative corrections
    # - of the obliquity: the gap is (n_1^2 - n_2^2) / (n_1 cos t_1 + n_2 cos t_2),
    #   so a factor of at most 1 / cos(t), t the larger branch angle from z;
    # - of the two branches' different wave normals at one q: they differ by about
    #   sin(t) gap / n_min, and n_1(s_1) - n_2(s_2) moves from the gap at the mean by
    #   that times the gradient of the mean index (n_1 + n_2) / 2 on the sphere, of
    #   at most (n_max^3 / 2) |grad (u_1 + u_2) / 2| <= n_max^3 |eta_a - eta_c| / 4,
    #   as u_1 + u_2 = tr(eta) - s . eta s.
    # The second is first order in the cone angle; both are leading-order terms.
    n_1, n_2, n_3 = indices
    if uniaxial:
        assume(abs(n_1 - n_2) >= 0.02)
        medium = uniaxial_medium(n_1, n_2)
    else:
        assume(min(abs(n_1 - n_2), abs(n_2 - n_3), abs(n_1 - n_3)) >= 0.02)
        medium = biaxial_medium(n_1, n_2, n_3)
    principal = medium.principal_permittivity(np.asarray(_OMEGA))
    axes = optic_axes(principal)
    # The laboratory z axis `from_axis` from the first optic axis, about it by `turn`;
    # every optic axis lies outside the cone and its margin, as the check admits.
    other = np.array([1.0, 0.0, 0.0]) if abs(axes[0][0]) < 0.9 else np.eye(3)[1]
    first = np.cross(axes[0], other)
    first /= np.linalg.norm(first)
    second = np.cross(axes[0], first)
    lab_z = math.cos(from_axis) * axes[0] + math.sin(from_axis) * (
        math.cos(turn) * first + math.sin(turn) * second
    )
    assume(min(_line_angle(lab_z, axis) for axis in axes) > _WIDE_CONE + _MARGIN)
    orientation = CrystalOrientation.from_wave_normal(
        math.atan2(math.hypot(lab_z[0], lab_z[1]), lab_z[2]),
        math.atan2(lab_z[1], lab_z[0]),
        roll,
    )
    gap, fresnel, widest, rounding = _oblique_gap(medium, orientation, theta, azimuth)
    inverse = 1.0 / principal
    n_min, n_max = float(np.sqrt(np.min(principal))), float(np.sqrt(np.max(principal)))
    directions = n_max**3 * float(np.ptp(inverse)) / 4.0 * math.sin(widest) / n_min
    leading = (1.0 + directions) / math.cos(widest) - 1.0
    # Neglected: terms smaller than the leading ones by a relative t + (n_max -
    # n_min) / n_min, below 0.32 here (t <= 0.05, indices in [1.5, 1.9]), so 1.5 times
    # the leading ones bounds them. Rounding: the roots' (see _roots), and eigvalsh's
    # eps max(eta) on u, which moves n by n^3 / 2 per unit.
    rounding += gamma(16) * float(np.max(inverse)) * n_max**3
    assert abs(gap / fresnel - 1.0) <= 1.5 * leading + rounding / fresnel
    # The Notes' floor: the gap falls below the q = 0 form by at most a factor
    # 1 - (n_max - n_min) t / (2 n_min), the obliquity only raising it (measured: the
    # correction reaches up to about 0.95 of that term, depending on the draws);
    # 1.5 as above.
    birefringence = (n_max - n_min) * math.sin(widest) / (2.0 * n_min)
    assert gap / fresnel >= 1.0 - 1.5 * birefringence - rounding / fresnel


def test_gap_correction_away_from_q_zero_is_first_order_in_the_cone() -> None:
    # The Notes of check_no_degeneracy: the correction from the branches' different
    # wave normals is first order in the cone angle, not second. A biaxial crystal
    # with (n_max - n_min) / n far above the angle: halving the angle halves the
    # relative correction (a ratio of 2), where a correction of order t^2 alone
    # would quarter it. The obliquity's t^2 / 2 is 5e-5 at t = 0.01, about 7 % of
    # the first-order part here, so the ratio is 2 within 0.25. The geometry is
    # chosen for a large first-order coefficient: |correction| / t is 0.070 at
    # t = 0.01 and 0.072 at 0.005 (about 0.9 of its largest over the azimuth); an
    # orientation or azimuth where it is small would leave the ratio to the t^2
    # terms and make this test ill-conditioned.
    medium = biaxial_medium(1.5, 1.7, 1.9)
    orientation = CrystalOrientation.from_wave_normal(0.5, 0.3)
    corrections = []
    for theta in (0.01, 0.005):
        gap, fresnel, _, _ = _oblique_gap(medium, orientation, theta, 0.0)
        corrections.append(gap / fresnel - 1.0)
    assert abs(corrections[0] / corrections[1] - 2.0) <= 0.25


@pytest.mark.parametrize("distinct", [0, 1, 2])
@pytest.mark.parametrize("extraordinary", [2.0, 2.56])
def test_uniaxial_tensor_has_one_axis_along_the_distinct_principal_axis(
    distinct: int, extraordinary: float
) -> None:
    principal = np.full(3, 2.25)
    principal[distinct] = extraordinary
    axes = optic_axes(principal)
    # Exact: the axis is the unit vector of the distinct principal axis itself.
    np.testing.assert_array_equal(np.abs(axes), np.eye(3)[[distinct]])


def test_values_equal_to_rounding_are_uniaxial() -> None:
    # One ulp-scale difference (1e-15 relative) between the ordinary values is
    # rounding, not biaxiality.
    axes = optic_axes(np.array([2.25, 2.25 * (1.0 + 1e-15), 2.56]))
    np.testing.assert_array_equal(np.abs(axes), np.eye(3)[[2]])


@pytest.mark.parametrize(
    "principal", [np.full(3, 2.25), np.array([2.25, 2.25, 2.25 * (1.0 + 1e-15)])]
)
def test_isotropic_tensor_is_refused(principal: np.ndarray) -> None:
    with pytest.raises(CrystalError, match="every direction is an optic axis"):
        optic_axes(principal)


@pytest.mark.parametrize(
    ("principal", "match"),
    [
        (np.array([2.25, 2.56]), r"principal_permittivity must have shape \(3,\)"),
        (np.array([2.25, np.nan, 2.56]), "principal_permittivity must be finite"),
        (np.array([2.25, 0.0, 2.56]), "principal_permittivity must be finite and pos"),
        (np.array([-2.25, 2.0, 2.56]), "principal_permittivity must be finite and pos"),
    ],
)
def test_optic_axes_refuses_a_malformed_tensor(
    principal: np.ndarray, match: str
) -> None:
    with pytest.raises(CrystalError, match=match):
        unchecked(optic_axes)(principal)


# SEP 8 section 7, V-G3: the four cases of its note 2, the first three here (the
# fourth, BBO's zero-birefringence wavelength, is a synthetic crossing below).


def test_isotropic_medium_is_refused() -> None:
    orientation = CrystalOrientation.from_wave_normal(0.3, 0.2)
    message, omega, direction = _refusal(biaxial_medium(1.5, 1.5, 1.5), orientation)
    assert "every direction is an optic axis" in message
    # The direction named is the laboratory z axis, which is degenerate like all.
    assert_within(direction, orientation.rotation[2], gamma(8), what="direction")
    assert omega == _OMEGA_MIN  # exact: the first sample is the band's edge


def test_uniaxial_crystal_along_its_axis_is_refused() -> None:
    orientation = CrystalOrientation.from_wave_normal(0.0, 0.0)
    message, omega, direction = _refusal(uniaxial_medium(1.66, 1.55), orientation)
    assert "optic axis" in message
    np.testing.assert_array_equal(np.abs(direction), [0.0, 0.0, 1.0])  # exact axis
    assert _named_angle(message) == 0.0  # exact: R's third row is (0, 0, 1)
    assert _OMEGA_MIN <= omega <= _OMEGA_MAX


def test_optic_axis_inside_the_cone_between_samples_is_refused() -> None:
    # The axis lies 3 mrad from z, between the directions an FFT grid would sample;
    # the check is in closed form and samples no direction.
    orientation = CrystalOrientation.from_wave_normal(3e-3, 0.7)
    message, omega, direction = _refusal(uniaxial_medium(1.66, 1.55), orientation)
    np.testing.assert_array_equal(np.abs(direction), [0.0, 0.0, 1.0])  # exact axis
    # The angle from the trigonometric rotation, a few roundings of 3 mrad.
    assert _named_angle(message) == pytest.approx(3e-3, rel=gamma(16), abs=0.0)
    assert _OMEGA_MIN <= omega <= _OMEGA_MAX


def _biaxial_toward(angle: float):
    """Return a biaxial medium and an orientation `angle` from its first axis."""
    medium = biaxial_medium(1.5, 1.6, 1.7)
    axes = optic_axes(medium.principal_permittivity(np.asarray(_OMEGA)))
    # Turn away from the second axis, in the plane of the two: the second axis's
    # line, taken at an acute angle to the first, minus its part along the first.
    second = axes[1] * np.sign(axes[0] @ axes[1])
    outward = axes[0] * (axes[0] @ second) - second
    outward /= np.linalg.norm(outward)
    normal = math.cos(angle) * axes[0] + math.sin(angle) * outward
    return medium, _toward(normal)


def _uniaxial_toward(angle: float):
    return uniaxial_medium(1.66, 1.55), CrystalOrientation.from_wave_normal(angle, 0.7)


@pytest.mark.parametrize("build", [_uniaxial_toward, _biaxial_toward])
def test_axis_outside_the_cone_plus_margin_is_admitted(build) -> None:
    # 13 mrad from z against a cone of 10 and a margin of 2.
    _check(*build(13e-3))


@pytest.mark.parametrize("build", [_uniaxial_toward, _biaxial_toward])
def test_axis_inside_the_margin_is_refused(build) -> None:
    # 11 mrad from z: outside the cone of 10 mrad, inside its margin of 2.
    message, _, _ = _refusal(*build(11e-3))
    assert "optic axis" in message
    # The angle through a rotation, a unit vector and an arctangent: a few
    # roundings of 11 mrad, relative to the order-one vectors it came from.
    assert _named_angle(message) == pytest.approx(11e-3, abs=gamma(64), rel=0.0)


def _birefringent(*extraordinary: float):
    """Return a uniaxial medium, n_e polynomial about _OMEGA_ZERO, axis at 45 deg."""
    ordinary = polynomial_index((_ORDINARY,), _OMEGA_ZERO)
    medium = uniaxial_medium(ordinary, polynomial_index(extraordinary, _OMEGA_ZERO))
    # The optic axis lies far outside the cone, so only the birefringence can refuse.
    return medium, CrystalOrientation.from_wave_normal(np.pi / 4, 0.0)


def _assert_named_zero(message: str, omega: float, zero: float, slope: float) -> None:
    assert "birefringence" in message
    # brentq's stopping tolerance, plus the zero's shift under the rounding of
    # n_e - n_o, divided by its slope there.
    bound = 1.0 + _BRENTQ * zero + _INDEX_ROUNDING * _ORDINARY / abs(slope)
    assert abs(omega - zero) <= bound


def test_birefringence_crossing_in_the_band_is_refused() -> None:
    slope = 1e-17  # s/rad: n_e - n_o runs from -3e-3 to +9e-3 across the band
    message, omega, direction = _refusal(*_birefringent(_ORDINARY, slope))
    _assert_named_zero(message, omega, _OMEGA_ZERO, slope)
    # Ordinary and extraordinary meet: every wave normal is degenerate, and the
    # one named, along the remaining principal axis, is one of them.
    assert np.count_nonzero(direction) == 1
    # A pair that differs at the samples is a crossing, not an unstated uniaxial
    # crystal: no hint to state one (SEP 8 section 6.3 part 1).
    assert "CrystalMedium.uniaxial" not in message


def test_pair_of_crossings_in_the_band_is_refused() -> None:
    # n_e - n_o = c ((omega - omega_0)^2 - h^2): positive at both band edges, so a
    # test on the edge signs passes it.
    curvature, half = 1e-31, 2e14
    extraordinary = (_ORDINARY - curvature * half**2, 0.0, curvature)
    medium, orientation = _birefringent(*extraordinary)
    message, omega, _ = _refusal(medium, orientation)
    # The lower of the two zeros is named first.
    _assert_named_zero(message, omega, _OMEGA_ZERO - half, 2.0 * curvature * half)


def test_tangential_birefringence_zero_is_refused() -> None:
    # n_e - n_o = c (omega - omega_0)^2 touches zero without changing sign.
    curvature = 1e-31
    message, omega, _ = _refusal(*_birefringent(_ORDINARY, 0.0, curvature))
    assert "birefringence" in message
    # The minimiser's stopping tolerance, plus the width over which c (omega -
    # omega_0)^2 is below the rounding of n_e - n_o, inside which it cannot tell.
    flat = math.sqrt(2.0 * _INDEX_ROUNDING * _ORDINARY / curvature)
    assert abs(omega - _OMEGA_ZERO) <= _BRENT_BOUNDED * _OMEGA_ZERO + 1e-5 + flat


_SPARSE = 16
"""A coarse sampling of the band for the tests of events inside one interval."""
_SPACING = _ACROSS / (_SPARSE - 1)


def _about(centre: float, *extraordinary: float):
    """Return a uniaxial medium with n_e polynomial about `centre`, axis at 45 deg."""
    ordinary = polynomial_index((_ORDINARY,), centre)
    medium = uniaxial_medium(ordinary, polynomial_index(extraordinary, centre))
    return medium, CrystalOrientation.from_wave_normal(np.pi / 4, 0.0)


@pytest.mark.parametrize("curvature", [1e-31, -1e-31], ids=["minimum", "maximum"])
def test_two_birefringence_zeros_inside_one_interval_are_refused(
    curvature: float,
) -> None:
    # n_e - n_o = c ((omega - omega_0)^2 - h^2) with both zeros, 0.3 of a spacing
    # either side of omega_0, inside one interval: every sample has one sign. The
    # samples bracket the extremum, and its refined value, of the other sign, is
    # beyond the tolerance (6e-5 against 1e-6).
    centre = _OMEGA_MIN + 5.5 * _SPACING
    half = 0.3 * _SPACING
    medium, orientation = _about(
        centre, _ORDINARY - curvature * half**2, 0.0, curvature
    )
    message, omega, _ = _refusal(medium, orientation, n_band_samples=_SPARSE)
    _assert_named_zero(message, omega, centre - half, 2.0 * curvature * half)


@pytest.mark.parametrize("edge", ["lower", "upper"])
def test_tangential_birefringence_zero_beside_a_band_edge_is_refused(
    edge: str,
) -> None:
    # A tangency 0.3 of a spacing inside an edge: the slope test needs a sample on
    # either side of the extremum, which the edge interval does not have.
    inside = 0.3 * _SPACING
    centre = _OMEGA_MIN + inside if edge == "lower" else _OMEGA_MAX - inside
    curvature = 1e-31
    medium, orientation = _about(centre, _ORDINARY, 0.0, curvature)
    message, omega, _ = _refusal(medium, orientation, n_band_samples=_SPARSE)
    assert "birefringence" in message
    # As the tangential test: the minimiser's stop, and the flat width.
    flat = math.sqrt(2.0 * _INDEX_ROUNDING * _ORDINARY / curvature)
    assert abs(omega - centre) <= _BRENT_BOUNDED * centre + 1e-5 + flat


def test_pair_equal_only_at_the_samples_is_not_taken_as_uniaxial() -> None:
    # n_2 - n_1 = c ((omega - omega_m)^2 - w^2) vanishes at both band edges, the
    # only two samples, and is -0.04 between them: the crystal is biaxial there and
    # its axes pass through principal axis 3 at the edges.
    middle, half = 0.5 * (_OMEGA_MIN + _OMEGA_MAX), 0.5 * _ACROSS
    curvature = 1e-31
    second = polynomial_index((1.5 - curvature * half**2, 0.0, curvature), middle)
    medium = biaxial_medium(1.5, second, 1.7)
    orientation = CrystalOrientation.from_wave_normal(np.pi / 4, 0.0)
    message, _, direction = _refusal(medium, orientation, n_band_samples=2)
    assert "n_1 - n_2" in message
    np.testing.assert_array_equal(direction, [0.0, 0.0, 1.0])  # exact: axis 3


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class _BumpIndex(GlassIndex):
    """``n = base + curvature (omega - reference)^2`` plus sin^2 bumps, real.

    Each bump is ``(amplitude, start, width)`` in (1, rad/s, rad/s): it adds
    ``amplitude sin^2(pi (omega - start) / width)`` on ``[start, start + width]``.
    It lives here, not in ``builders.py``, as only these tests use it.
    """

    base: float
    curvature: float = 0.0
    reference: float = 0.0
    bumps: tuple[tuple[float, float, float], ...] = ()

    def _index_and_derivative(self, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        offset = np.asarray(omega, dtype=np.float64) - self.reference
        index = self.base + self.curvature * offset**2
        slope = 2.0 * self.curvature * offset
        for amplitude, start, width in self.bumps:
            phase = np.pi * (np.asarray(omega, dtype=np.float64) - start) / width
            inside = (phase > 0.0) & (phase < np.pi)
            index = index + np.where(inside, amplitude * np.sin(phase) ** 2, 0.0)
            slope = slope + np.where(
                inside, amplitude * np.pi / width * np.sin(2.0 * phase), 0.0
            )
        return index.astype(complex), slope.astype(complex)


def _bumped(base: float, curvature: float, reference: float, *bumps):
    """Return a uniaxial medium with n_e - n_o = base - 1.6 + ..., axis at 45 deg."""
    extraordinary = _BumpIndex(
        name="bump",
        source="bump",
        wavelength_range=TEST_INDEX_RANGE,
        citation="a test index with bumps",
        base=base,
        curvature=curvature,
        reference=reference,
        bumps=bumps,
    )
    medium = uniaxial_medium(polynomial_index((_ORDINARY,), 0.0), extraordinary)
    return medium, CrystalOrientation.from_wave_normal(np.pi / 4, 0.0)


def _sample(index: float) -> float:
    return _OMEGA_MIN + index * _SPACING


# SEP 8 section 6.3 part 1 and section 5.2: the uniaxial case is stated by passing one
# model object for principal axes 1 and 2 (CrystalMedium.uniaxial), not recognised
# from equal values.

_AT_45_DEGREES = CrystalOrientation.from_wave_normal(np.pi / 4, 0.0)
"""45 degrees from principal axes 1 and 3, 90 from axis 2: every axis a degenerate
pair of principal indices could make an optic axis lies far outside the cone."""


def _stated_uniaxial(ordinary: GlassIndex, extraordinary: GlassIndex):
    return CrystalMedium.uniaxial(
        ordinary=ordinary,
        extraordinary=extraordinary,
        chi2=np.zeros((3, 6)),
        form="d",
        source="no tensor",
        symmetry_tolerance=0.0,
    )


def test_degeneracy_check_refuses_equal_models_that_are_distinct_objects() -> None:
    # Two equal-valued but distinct models on axes 1 and 2 are a biaxial medium
    # whose n_1 - n_2 vanishes everywhere: refused, with the hint to state the
    # uniaxial case. The same values stated as uniaxial are admitted.
    medium = biaxial_medium(1.66, 1.66, 1.55)
    assert medium.optic_class == "biaxial"
    message, omega, direction = _refusal(medium, _AT_45_DEGREES)
    assert "n_1 - n_2" in message
    assert "CrystalMedium.uniaxial" in message
    assert "principal axis 3" in message
    assert "relabel" not in message  # the unique axis is already axis 3
    np.testing.assert_array_equal(direction, [0.0, 0.0, 1.0])  # exact: axis 3
    # Exact: the difference is zero at every sample, so the lowest crossing is the
    # first sample, which brentq returns as it is a zero of its bracket.
    assert omega == _OMEGA_MIN
    _check(_stated_uniaxial(constant_index(1.66), constant_index(1.55)), _AT_45_DEGREES)


@pytest.mark.parametrize(
    ("unique", "pair"), [(0, "n_2 - n_3"), (1, "n_1 - n_3")], ids=["axis1", "axis2"]
)
def test_degeneracy_check_refuses_a_unique_axis_other_than_axis_three(
    unique: int, pair: str
) -> None:
    # One object on axes 2 and 3 (or 1 and 3) is not the stated uniaxial case, whose
    # optic axis is principal axis 3: the pair is searched and refused like any
    # vanishing birefringence. The hint says to state the uniaxial case and, first,
    # to relabel the principal axes (index models, chi2 and orientation together) so
    # that the unique axis is principal axis 3.
    shared = constant_index(1.66)
    indices: list[float | GlassIndex] = [shared, shared, shared]
    indices[unique] = 1.55
    medium = biaxial_medium(indices[0], indices[1], indices[2])
    assert medium.optic_class == "biaxial"
    message, omega, direction = _refusal(medium, _AT_45_DEGREES)
    assert pair in message
    assert "CrystalMedium.uniaxial" in message
    relabel = (
        "relabel the principal axes (index models, chi2 and orientation together) "
        f"so that the unique axis, here principal axis {unique + 1}, is principal "
        "axis 3"
    )
    assert relabel in message
    # Exact: the unique axis, the optic axis of the equal pair.
    np.testing.assert_array_equal(direction, np.eye(3)[unique])
    assert omega == _OMEGA_MIN  # exact, as above


def test_degeneracy_check_sees_a_difference_between_the_samples_of_a_biaxial_pair() -> (
    None
):
    # n_2 = 1.5 plus a sin^2 bump on every half interval: equal to n_1 = 1.5 at
    # every sample and every interval midpoint, and 1e-3 apart between them. The
    # recognition of a uniaxial pair by equality at those points took it for one and
    # did not search it; now the pair is searched, and refused where it vanishes.
    samples = 4
    spacing = _ACROSS / (samples - 1)
    half = 0.5 * spacing
    amplitude = 1e-3
    second = _BumpIndex(
        name="bump",
        source="bump",
        wavelength_range=TEST_INDEX_RANGE,
        citation="a test index with bumps",
        base=1.5,
        bumps=tuple(
            (amplitude, _OMEGA_MIN + k * half, half) for k in range(2 * (samples - 1))
        ),
    )
    medium = biaxial_medium(1.5, second, 1.7)
    band = np.linspace(_OMEGA_MIN, _OMEGA_MAX, samples)
    judged = np.concatenate([band, 0.5 * (band[:-1] + band[1:])])
    principal = medium.principal_permittivity(judged)
    # The premise, at the old recognition's 1e-14: equal at the samples and the
    # midpoints, and apart by the bump's full height at the quarter points.
    assert np.all(np.abs(principal[:, 0] - principal[:, 1]) <= 1e-14 * principal[:, 2])
    quarter = medium.principal_permittivity(np.asarray(_OMEGA_MIN + 0.5 * half))
    # sin^2(pi / 2) = 1, and a few roundings of the order-one indices, the squares
    # and the square roots, absolute.
    assert math.sqrt(quarter[1]) - math.sqrt(quarter[0]) == pytest.approx(
        amplitude, abs=_INDEX_ROUNDING * 1.5, rel=0.0
    )
    message, omega, direction = _refusal(medium, _AT_45_DEGREES, n_band_samples=samples)
    assert "n_1 - n_2" in message
    np.testing.assert_array_equal(direction, [0.0, 0.0, 1.0])  # exact: axis 3
    assert omega == _OMEGA_MIN  # exact: the first sample, a zero of the difference


@pytest.mark.parametrize("interval", [5, 6])
@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["bump", "dip"])
def test_excursion_of_the_other_kind_beside_a_sampled_extremum_is_refused(
    interval: int, sign: float
) -> None:
    # n_e - n_o = -s (2e-3 - 1e-33 (omega - omega_6)^2): one sign at every sample,
    # its sampled extremum of that sign at sample 6, and an excursion of the other
    # sign, 4e-3 high and 0.4 of a spacing wide, beside it. A search beside a
    # sampled minimum for a minimum only does not look for it.
    start = _sample(interval + 0.3)
    medium, orientation = _bumped(
        _ORDINARY - sign * 2e-3,
        sign * 1e-33,
        _sample(6),
        (sign * 4e-3, start, 0.4 * _SPACING),
    )
    message, omega, _ = _refusal(medium, orientation, n_band_samples=_SPARSE)
    assert "birefringence" in message
    assert start < omega < start + 0.4 * _SPACING


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_constant_difference_with_a_dip_pair_in_an_interior_interval_is_refused(
    sign: float,
) -> None:
    # A constant +-2e-3, so every finite-difference slope is exactly zero, with an
    # excursion through zero in interval 7.
    start = _sample(7.3)
    medium, orientation = _bumped(
        _ORDINARY + sign * 2e-3, 0.0, 0.0, (-sign * 4e-3, start, 0.4 * _SPACING)
    )
    message, omega, _ = _refusal(medium, orientation, n_band_samples=_SPARSE)
    assert "birefringence" in message
    assert start < omega < start + 0.4 * _SPACING


def test_each_interval_beside_a_sampled_minimum_is_searched_on_its_own() -> None:
    # n_e - n_o = 2e-3 + 1e-33 (omega - omega_6)^2, its sampled minimum at sample 6,
    # with a dip through zero in interval 5 and a wide shallow one, that stays
    # positive, in interval 6. One search over both intervals returns one local
    # minimum and settles in the wide one.
    through = (-4e-3, _sample(5.2), 0.4 * _SPACING)
    shallow = (-1.5e-3, _sample(6.1), 0.8 * _SPACING)
    medium, orientation = _bumped(_ORDINARY + 2e-3, 1e-33, _sample(6), through, shallow)
    message, omega, _ = _refusal(medium, orientation, n_band_samples=_SPARSE)
    assert "birefringence" in message
    assert through[1] < omega < through[1] + through[2]


def test_tangential_zero_is_named_at_its_extremum_not_on_its_flank() -> None:
    # n_2 - n_1 = 1e-33 (omega - omega_t)^2, 0.37 of a spacing past sample 7, where
    # it is still within the tolerance (about 1e-6), as it is at the tangency.
    tangency = _sample(7.37)
    curvature = 1e-33
    second = polynomial_index((1.5, 0.0, curvature), tangency)
    medium = biaxial_medium(1.5, second, 1.7)
    orientation = CrystalOrientation.from_wave_normal(np.pi / 4, 0.0)
    message, omega, _ = _refusal(medium, orientation, n_band_samples=_SPARSE)
    assert "n_1 - n_2" in message
    # As the tangential test: the minimiser's stop, and the flat width.
    flat = math.sqrt(2.0 * _INDEX_ROUNDING * 1.5 / curvature)
    assert abs(omega - tangency) <= _BRENT_BOUNDED * tangency + 1e-5 + flat


@pytest.mark.parametrize(("nearest", "refused"), [(1.01e-6, False), (0.99e-6, True)])
def test_monotone_difference_is_judged_at_its_nearer_edge_only(
    nearest: float, refused: bool
) -> None:
    # n_e - n_o rises linearly from `nearest` at omega_min: searching every interval
    # must not refuse a well-separated crystal, and the edge decides at 1e-6.
    medium, orientation = _about(_OMEGA_MIN, _ORDINARY + nearest, 1e-17)
    if refused:
        message, omega, _ = _refusal(medium, orientation, n_band_samples=_SPARSE)
        assert "birefringence" in message
        assert omega == _OMEGA_MIN  # exact: the edge sample itself
    else:
        _check(medium, orientation, n_band_samples=_SPARSE)


def test_cubic_inflection_at_a_sample_is_admitted() -> None:
    # n_e - n_o = 1e-2 + 1e-47 (omega - omega_7)^3: a zero slope at sample 7, no
    # extremum and no zero; at least 8e-3 across the band.
    medium, orientation = _about(_sample(7), _ORDINARY + 1e-2, 0.0, 0.0, 1e-47)
    _check(medium, orientation, n_band_samples=_SPARSE)


def test_axis_dipping_into_the_cone_away_from_a_sampled_minimum_is_refused() -> None:
    # n_1 = 1.5 + A p(x), x = (omega - omega_min) / (omega_max - omega_min), with
    # p = -x + B x (x - 1/3)(x - 2/3)(x - 1): at the four samples p = 0, -1/3,
    # -2/3, -1, so the axis angle V grows from sample to sample and the sampled
    # angle from z, set on the axis where n_1 is least (near x = 0.17), falls
    # monotonically to its sampled minimum at omega_max; the minimum of n_1 lies in
    # the first interval, far from it.
    strength, bump = 0.02, 120.0
    p = (0.0, -1.0 - 2.0 * bump / 9.0, 11.0 * bump / 9.0, -2.0 * bump, bump)
    coefficients = [strength * c / _ACROSS**k for k, c in enumerate(p)]
    coefficients[0] += 1.5
    first = polynomial_index(tuple(coefficients), _OMEGA_MIN)
    medium = biaxial_medium(first, 1.55, 1.65)
    fine = np.linspace(_OMEGA_MIN, _OMEGA_MIN + _ACROSS / 3.0, 2001)
    least = fine[np.argmin(medium.principal_permittivity(fine)[:, 0])]
    axis = optic_axes(medium.principal_permittivity(np.asarray(least)))[0]
    orientation = _toward(axis)
    limit = _CONE + _MARGIN
    # The premise: every sample is clear, and the sampled angles fall to omega_max.
    samples = np.linspace(_OMEGA_MIN, _OMEGA_MAX, 4)
    angles = [
        min(
            _line_angle(row, orientation.rotation[2])
            for row in optic_axes(medium.principal_permittivity(np.asarray(omega)))
        )
        for omega in samples
    ]
    assert min(angles) > limit
    assert np.all(np.diff(angles) < 0.0)
    message, omega, _ = _refusal(medium, orientation, n_band_samples=4)
    assert "optic axis" in message
    assert samples[0] < omega < samples[1]


def test_a_search_that_does_not_converge_is_refused(monkeypatch) -> None:
    def _stalled(function, bounds, method):
        # scipy's result, reduced to the fields the search reads.
        return SimpleNamespace(x=bounds[0], success=False, message="stalled")

    monkeypatch.setattr(gauge, "minimize_scalar", _stalled)
    with pytest.raises(CrystalError, match=r"did not converge.*stalled"):
        _check(*_uniaxial_toward(0.5))


def test_birefringence_minimum_above_the_tolerance_is_admitted() -> None:
    # The same tangency lifted to 1e-5, ten times the test tolerance.
    _check(*_birefringent(_ORDINARY + 1e-5, 0.0, 1e-31))


def test_birefringence_zero_just_beyond_the_band_edge_is_refused() -> None:
    # A crossing 1e-9 of omega_max beyond the edge leaves |n_e - n_o| about 3e-11 at
    # it, inside the tolerance: the edges are candidates.
    slope = 1e-17
    beyond = _OMEGA_MAX * (1.0 + 1e-9)
    message, omega, _ = _refusal(
        *_birefringent(_ORDINARY + slope * (_OMEGA_ZERO - beyond), slope)
    )
    assert "birefringence" in message
    assert omega == _OMEGA_MAX  # exact: the edge sample itself is named


def test_dispersive_biaxial_axis_sweeping_through_the_cone_inside_the_band_is_refused() -> (  # noqa: E501 - the name is V-G3's case in SEP 8's report
    None
):
    # n_1 has a minimum at omega_0, so the axes' angle V from axis 3 peaks there;
    # the laboratory z axis is put on the axis at omega_0, between the second and
    # third of four samples.
    centre = _OMEGA_MIN + 1.5 * _ACROSS / 3.0
    curvature = 1e-31
    first = polynomial_index((1.5, 0.0, curvature), centre)
    medium = biaxial_medium(first, 1.55, 1.65)
    axis = optic_axes(medium.principal_permittivity(np.asarray(centre)))[0]
    orientation = _toward(axis)
    limit = _CONE + _MARGIN
    # The premise: every sample, both band edges among them, is clear of the cone.
    samples = np.linspace(_OMEGA_MIN, _OMEGA_MAX, 4)
    for omega in samples:
        sampled = optic_axes(medium.principal_permittivity(np.asarray(omega)))
        nearest = min(_line_angle(row, orientation.rotation[2]) for row in sampled)
        assert nearest > limit
    message, omega, _ = _refusal(medium, orientation, n_band_samples=4)
    assert "optic axis" in message
    assert _named_angle(message) <= limit
    assert samples[1] < omega < samples[2]


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"omega_min": 0.0}, "omega_min must be finite and positive"),
        ({"omega_min": math.nan}, "omega_min must be finite and positive"),
        ({"omega_max": math.inf}, "omega_max must be finite and positive"),
        ({"omega_max": _OMEGA_MIN}, "omega_max must exceed omega_min"),
        ({"cone_half_angle": -1e-3}, "cone_half_angle must be finite and in"),
        ({"cone_half_angle": np.pi / 2}, "cone_half_angle must be finite and in"),
        ({"cone_half_angle": math.nan}, "cone_half_angle must be finite and in"),
        ({"angular_margin": -1e-3}, "angular_margin must be finite and non-neg"),
        ({"angular_margin": math.inf}, "angular_margin must be finite and non-neg"),
        # A string is refused by name, not parsed or left to raise ValueError.
        ({"cone_half_angle": "0.1"}, "cone_half_angle must be finite and in"),
        ({"angular_margin": "0.01"}, "angular_margin must be finite and non-neg"),
        ({"birefringence_tolerance": -1e-9}, "birefringence_tolerance must be fin"),
        ({"n_band_samples": 1}, "n_band_samples must be an integer of at least 2"),
        ({"n_band_samples": 2.5}, "n_band_samples must be an integer of at least 2"),
        ({"n_band_samples": True}, "n_band_samples must be an integer of at least 2"),
    ],
)
def test_check_refuses_a_malformed_argument_by_name(overrides, match) -> None:
    medium, orientation = _uniaxial_toward(0.5)
    with pytest.raises(CrystalError, match=match):
        _check(medium, orientation, **overrides)


def test_band_outside_a_model_range_is_refused() -> None:
    medium, orientation = _uniaxial_toward(0.5)
    with pytest.raises(CrystalError, match="outside its model's range"):
        _check(medium, orientation, omega_min=1e13)
