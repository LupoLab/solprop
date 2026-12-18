# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The phase-matching helper (SEP 8 sections 4.7 and 5.4, V-G6).

``crystal_phase_matching`` scans an interval of polar angle for the zeros of the
collinear mismatch ``Delta k = k_z(3) - k_z(1) - k_z(2)``, from the forward-branch
solver. The tests compare it with constructions that do not pass through the solver:

- the closed-form uniaxial type I angle (o + o -> e), from the index ellipsoid
  ``1 / n(theta)^2 = cos^2 theta / n_o^2 + sin^2 theta / n_e^2`` with
  ``n(theta) = n_o(omega)``;
- the synthetic cases of section 5.4 and note 3 of section 7: an interior tangency, a
  zero at an interval end, and a nearby extremum that misses zero, whose minimum is
  ``(2 omega / c) (n_e(2 omega) - n_o(omega))`` at ``theta = pi / 2``;
- the uniaxial walk-off and group index in closed form, and the walk-off of a
  biaxial crystal against the gradient ``-grad_q k_z`` (section 4.7);
- BBO's type I angle for 800 nm from optmat's own closed-form pin;
- for branches named by polarisation (section 5.4, "Labels"), the integer triple of a
  uniaxial crystal, and in a principal plane of a biaxial one the closed-form in-plane
  and out-of-plane indices, with the optic axes from ``optic_axes``.

The media are dispersionless at each frequency where only the index values matter:
an index linear in ``omega`` through the two values at ``omega`` and ``2 omega``.

Tolerances. A returned crossing is brentq's root, within ``1e-12 rad + 4 eps theta``
(the helper's stated stopping tolerance), shifted by the rounding of ``Delta k``
divided by its slope. A critical point is the bounded Brent minimiser's, within
``2 (sqrt(eps_scipy) theta + 1e-12 / 3)`` rad (its stated stopping rule,
``eps_scipy = 2.2e-16``), widened by the flat bottom: where ``Delta k`` is quadratic,
``|Delta k - Delta k_min| <= sigma`` holds over ``sqrt(2 sigma / A)``, with ``A`` the
curvature. ``sigma``, the rounding of ``Delta k``, is LAPACK's backward error on each
4 x 4 Berreman matrix, ``gamma(64) cond(V) ||K||`` as in ``test_crystal_branches.py``,
summed over the three waves.
"""

import dataclasses
import math
import re
from typing import Literal

import numpy as np
import pytest
from optmat.solid.models.registry import default_model
from scipy.optimize import brentq

import solprop.crystal.phase_matching as phase_matching_module
from bounds import EPS, gamma
from builders import (
    biaxial_medium,
    one_pole_index,
    polynomial_index,
    scaled_berreman,
    uniaxial_medium,
)
from runtime_types import unchecked
from solprop.constants import C
from solprop.crystal import (
    CrystalOrientation,
    PhaseMatch,
    crystal_phase_matching,
    forward_branches,
    label_rule,
    optic_axes,
    root_of_label,
)
from solprop.exceptions import CrystalError
from solprop.physdata import OptmatGlass

_OMEGA = 2.0 * np.pi * C / 1e-6
"""The fundamental, 1 um, rad/s; its second harmonic is at 500 nm."""

# A test value: SEP 8 Appendix E sets no tangential fraction, so the tests choose the
# tolerance and derive the length from it (`_length`). 1 rad/m is about 1e-7
# of the wavenumbers here, far above the rounding of Delta k (about 1e-7 rad/m) and
# far below the near-miss cases' residual of about 1.3e3 rad/m.
_TANGENTIAL = 1.0


def _length(tolerance: float) -> float:
    """Return the crystal length, m, whose tolerance at fraction 1 is `tolerance`.

    The helper's tangential tolerance is ``tangential_fraction * pi / length``; at a
    fraction of 1 (a test value) it is `tolerance` to a rounding or two, which no
    test here resolves.
    """
    return math.pi / tolerance


_N_SCAN = 16
"""A test value: the scan's density, which SEP 8 leaves to the caller.

Enough for the cases that take it: their zeros and extrema lie at least a scan step
apart, or the helper's extremum search finds them between samples. A test whose claim
needs a denser scan passes its own `n_scan`.
"""
_DENSE = pytest.param(64, marks=pytest.mark.medium)
"""A dense scan in a density sweep: about 1.5 s, so in the medium tier."""

_EIGEN_ROUNDING = gamma(64)
"""LAPACK's backward error on a 4 x 4 matrix and the solver's roundings, per wave."""
_ROOT_XTOL = 1e-12
_ROOT_RTOL = 4.0 * EPS
"""The helper's brentq stopping tolerance on an angle, rad (its docstring)."""
_SCIPY_SQRT_EPS = math.sqrt(2.2e-16)
_MINIMISER_XATOL = 1e-12
"""scipy's bounded Brent stops within ``2 (sqrt_eps |x| + xatol / 3)`` of a minimum."""
_SEPARATION_MARGIN = 1e-3
"""A test value for the tests' own solver calls; every sample is separated by > 2."""


def _two_point(at_fundamental: float, at_harmonic: float):
    """Return an index linear in omega, with the given values at omega and 2 omega."""
    slope = (at_harmonic - at_fundamental) / _OMEGA
    return polynomial_index((at_fundamental, slope), _OMEGA)


def _type_one(n_o1: float, n_o2: float, n_e1: float, n_e2: float):
    """Return a uniaxial medium with ``n_o``, ``n_e`` at omega (1) and 2 omega (2)."""
    return uniaxial_medium(_two_point(n_o1, n_o2), _two_point(n_e1, n_e2))


def _closed_form_angle(n_o1: float, n_o2: float, n_e2: float) -> float:
    """Return the type I (o + o -> e) angle from the index ellipsoid, rad."""
    sin_squared = (n_o1**-2 - n_o2**-2) / (n_e2**-2 - n_o2**-2)
    return math.asin(math.sqrt(sin_squared))


def _search(medium, **overrides) -> tuple[PhaseMatch, ...]:
    arguments = {
        "omega_pair": (_OMEGA, _OMEGA),
        "branches": (0, 0, 1),
        "interval": (0.2, 1.4),
        "length": _length(_TANGENTIAL),
        "tangential_fraction": 1.0,
        "n_scan": _N_SCAN,
    }
    arguments.update(overrides)
    return crystal_phase_matching(medium, **arguments)


def _scaled_berreman(medium, omega: float, theta: float, phi: float = 0.0):
    orientation = CrystalOrientation.from_wave_normal(theta, phi)
    permittivity = medium.permittivity_lab(np.asarray(omega), orientation)
    return scaled_berreman(permittivity, omega, 0.0, 0.0)[0]


def _root_rounding(medium, omega: float, theta: float, phi: float = 0.0) -> float:
    """Return ``gamma(64) cond(V) ||K||``, a bound on one root's rounding, rad/m."""
    scaled = _scaled_berreman(medium, omega, theta, phi)
    _, vectors = np.linalg.eig(scaled)
    return _EIGEN_ROUNDING * float(np.linalg.cond(vectors) * np.linalg.norm(scaled, 2))


def _field_rounding(medium, omega: float, theta: float, phi: float = 0.0) -> float:
    """Return the relative rounding of one branch's own field.

    ``gamma(64) cond(V) max(1, ||K|| / gap)``, with the gap the distance between the
    two forward roots: for an individual eigenvector ``||K|| / gap`` is its condition
    number (Davis-Kahan).
    """
    scaled = _scaled_berreman(medium, omega, theta, phi)
    roots, vectors = np.linalg.eig(scaled)
    forward = np.sort(np.real(roots))[2:]
    gap = forward[1] - forward[0]
    norm = np.linalg.norm(scaled, 2)
    return _EIGEN_ROUNDING * float(np.linalg.cond(vectors)) * max(1.0, norm / gap)


def _mismatch_rounding(medium, theta: float, omegas=(_OMEGA, _OMEGA)) -> float:
    """Return the rounding bound of Delta k at `theta`, rad/m: the three waves' sum."""
    frequencies = (omegas[0], omegas[1], omegas[0] + omegas[1])
    return sum(_root_rounding(medium, omega, theta) for omega in frequencies)


def _minimiser_tolerance(theta: float) -> float:
    return 2.0 * (_SCIPY_SQRT_EPS * abs(theta) + _MINIMISER_XATOL / 3.0)


def _crossing_tolerance(medium, match: PhaseMatch, omegas=(_OMEGA, _OMEGA)) -> float:
    """Return brentq's tolerance plus the shift the rounding of Delta k causes."""
    rounding = _mismatch_rounding(medium, match.theta, omegas)
    shift = rounding / abs(match.mismatch_slope)
    return _ROOT_XTOL + _ROOT_RTOL * abs(match.theta) + shift


# The values of the type I tests: a negative uniaxial crystal, o slow at both
# frequencies, phase matched near 28.6 degrees.
_N_O1, _N_O2, _N_E1, _N_E2 = 1.66, 1.69, 1.55, 1.57


def test_uniaxial_type_one_angle_matches_the_closed_form() -> None:
    # SEP 8 section 7, V-G6: the closed-form type I angle, unrounded; the tolerance is
    # the root finder's (SEP 8 section 7, note 4).
    medium = _type_one(_N_O1, _N_O2, _N_E1, _N_E2)
    (match,) = _search(medium)
    expected = _closed_form_angle(_N_O1, _N_O2, _N_E2)
    assert match.kind == "crossing"
    assert match.branches == (0, 0, 1)
    assert abs(match.theta - expected) <= _crossing_tolerance(medium, match)
    # The residual is brentq's step times the slope, plus Delta k's own rounding.
    residual_bound = (_ROOT_XTOL + _ROOT_RTOL * match.theta) * abs(
        match.mismatch_slope
    ) + _mismatch_rounding(medium, match.theta)
    assert abs(match.mismatch) <= residual_bound
    # The slope is d/dtheta of (2 omega / c) n(theta), with
    # dn/dtheta = -(n^3 / 2) sin(2 theta) (n_e^-2 - n_o^-2); a centred difference of
    # step 1e-5 rad is accurate to (1e-5)^2 / 6 of the third derivative, of the order
    # of the slope, plus sigma / 1e-5 of rounding: 1e-6 relative bounds both.
    n = _N_O1
    slope = (
        -2.0
        * _OMEGA
        / C
        * n**3
        / 2.0
        * math.sin(2 * expected)
        * (_N_E2**-2 - _N_O2**-2)
    )
    assert match.mismatch_slope == pytest.approx(slope, rel=1e-6, abs=0.0)


def test_sum_frequency_angle_matches_the_closed_form() -> None:
    # SEP 8 section 7, V-G6 with omega_1 != omega_2: type I sum-frequency mixing,
    # o + o -> e, matched where omega_3 n(theta, omega_3) = omega_1 n_o(omega_1) +
    # omega_2 n_o(omega_2); the index ellipsoid then gives sin^2 theta as for SHG,
    # with n_o(omega) replaced by that frequency-weighted mean.
    ordinary, extraordinary = one_pole_index(1.7, 0.1), one_pole_index(1.4, 0.1)
    medium = uniaxial_medium(ordinary, extraordinary)
    omegas = (_OMEGA, 1.5 * _OMEGA)
    (match,) = _search(medium, omega_pair=omegas)
    sum_frequency = np.array(omegas[0] + omegas[1])
    n_1, n_2 = (float(np.real(ordinary.index(np.array(w)))) for w in omegas)
    n_o3 = float(np.real(ordinary.index(sum_frequency)))
    n_e3 = float(np.real(extraordinary.index(sum_frequency)))
    weighted = (omegas[0] * n_1 + omegas[1] * n_2) / float(sum_frequency)
    expected = _closed_form_angle(weighted, n_o3, n_e3)
    assert match.kind == "crossing"
    assert abs(match.theta - expected) <= _crossing_tolerance(medium, match, omegas)


@pytest.mark.parametrize("n_scan", [16, 17])
def test_interior_tangency_is_reported_as_tangential(n_scan: int) -> None:
    # SEP 8 section 7, V-G6 note 3, the synthetic case of section 5.4:
    # n_e(2 omega) = n_o(omega) = 1.5, n_o(2 omega) = 1.7, an exact zero at pi / 2 with
    # positive mismatch on both sides. An odd scan samples pi / 2 itself, where
    # Delta k is rounding of either sign; it must not turn into a pair of crossings.
    medium = _type_one(1.5, 1.7, 1.45, 1.5)
    (match,) = _search(medium, interval=(np.pi / 4, 3 * np.pi / 4), n_scan=n_scan)
    assert match.kind == "tangential"
    sigma = _mismatch_rounding(medium, np.pi / 2)
    assert abs(match.mismatch) <= sigma
    # The curvature of (2 omega / c) n(theta) at pi / 2: n_e^3 (n_e^-2 - n_o^-2).
    curvature = 2.0 * _OMEGA / C * 1.5**3 * (1.5**-2 - 1.7**-2)
    flat = math.sqrt(2.0 * sigma / curvature)
    assert abs(match.theta - np.pi / 2) <= _minimiser_tolerance(np.pi / 2) + flat


@pytest.mark.parametrize("n_scan", [16, 17])
def test_an_interval_across_the_optic_axis_is_not_refused(n_scan: int) -> None:
    # SEP 8 section 5.4 with section 4.5: at theta = 0 the two forward roots
    # coincide, so Delta k, built from the ordered roots, is still defined; the
    # helper finds the zeros either side (+-theta*, as Delta k is even in theta),
    # and an odd scan samples the axis itself.
    medium = _type_one(_N_O1, _N_O2, _N_E1, _N_E2)
    first, second = _search(medium, interval=(-0.7, 0.7), n_scan=n_scan)
    expected = _closed_form_angle(_N_O1, _N_O2, _N_E2)
    assert (first.kind, second.kind) == ("crossing", "crossing")
    assert abs(first.theta + expected) <= _crossing_tolerance(medium, first)
    assert abs(second.theta - expected) <= _crossing_tolerance(medium, second)


@pytest.mark.parametrize("end", [0, 1])
def test_zero_at_an_interval_endpoint_is_reported_as_endpoint(end: int) -> None:
    # SEP 8 section 7, V-G6 note 3: an interval that ends exactly at the zero.
    medium = _type_one(_N_O1, _N_O2, _N_E1, _N_E2)
    expected = _closed_form_angle(_N_O1, _N_O2, _N_E2)
    interval = (expected, 1.4) if end == 0 else (0.2, expected)
    (match,) = _search(medium, interval=interval)
    assert match.kind == "endpoint"
    # Structural: an endpoint is reported at the interval's end as given.
    assert match.theta == interval[end]
    assert abs(match.mismatch) <= _TANGENTIAL


# (n_o1, n_o2, n_e1, n_e2, branches, extremum): the extremum of Delta k at pi / 2 is
# (2 omega / c) (n_e2 - n_o1), 1e-4 of (2 omega / c) from zero.
_NEAR_MISSES = {
    "minimum above zero": (1.5, 1.7, 1.45, 1.5001, (0, 0, 1)),
    # Positive uniaxial: e is slow at 2 omega and o fast at omega, so the extremum is
    # a maximum below zero.
    "maximum below zero": (1.7, 1.5, 1.75, 1.6999, (1, 1, 0)),
}


@pytest.mark.parametrize("case", list(_NEAR_MISSES))
def test_nearby_extremum_with_nonzero_mismatch_is_a_near_miss(case: str) -> None:
    # SEP 8 section 7, V-G6 note 3: reported as a near miss, with its residual.
    n_o1, n_o2, n_e1, n_e2, branches = _NEAR_MISSES[case]
    medium = _type_one(n_o1, n_o2, n_e1, n_e2)
    (match,) = _search(
        medium, branches=branches, interval=(np.pi / 4, 3 * np.pi / 4 + 0.1)
    )
    assert match.kind == "near_miss"
    expected = 2.0 * _OMEGA / C * (n_e2 - n_o1)
    sigma = _mismatch_rounding(medium, np.pi / 2)
    curvature = 2.0 * _OMEGA / C * n_e2**3 * abs(n_e2**-2 - n_o2**-2)
    location = _minimiser_tolerance(np.pi / 2) + math.sqrt(2.0 * sigma / curvature)
    assert abs(match.theta - np.pi / 2) <= location
    # The value at a point `location` from the extremum, plus the rounding of the
    # indices' evaluation (a few roundings of n, times 2 omega / c) and of Delta k.
    index_rounding = gamma(8) * 2.0 * _OMEGA / C * max(n_o1, n_e2)
    bound = 0.5 * curvature * location**2 + sigma + index_rounding
    assert abs(match.mismatch - expected) <= bound
    assert abs(match.mismatch) > _TANGENTIAL


@pytest.mark.parametrize(
    ("n_e2", "interval", "n_scan"),
    [
        # The extremum is far from zero (n_e2 - n_o1 = 0.1), and a coarse,
        # asymmetric scan does not sample it: the near miss is the refined extremum.
        (1.6, (np.pi / 4, 3 * np.pi / 4 + 0.1), 4),
        (1.6, (np.pi / 4, 3 * np.pi / 4 + 0.1), _N_SCAN),
        # A monotonic stretch with no zero and no extremum.
        (1.5001, (0.3, 1.2), _N_SCAN),
    ],
)
def test_no_zero_returns_only_near_misses_or_nothing(n_e2, interval, n_scan) -> None:
    # SEP 8 section 5.4: never the minimum of a coarse scan presented as a zero.
    medium = _type_one(1.5, 1.7, 1.45, n_e2)
    matches = _search(medium, interval=interval, n_scan=n_scan)
    assert all(match.kind == "near_miss" for match in matches)
    assert all(abs(match.mismatch) > _TANGENTIAL for match in matches)
    if interval[0] < np.pi / 2 < interval[1]:
        (match,) = matches
        sigma = _mismatch_rounding(medium, np.pi / 2)
        curvature = 2.0 * _OMEGA / C * n_e2**3 * (n_e2**-2 - 1.7**-2)
        location = _minimiser_tolerance(np.pi / 2) + math.sqrt(2.0 * sigma / curvature)
        assert abs(match.theta - np.pi / 2) <= location
    else:
        assert matches == ()


# A coarse scan of four samples and a fine one of 64, whose step (0.026 rad) puts a
# sample between the two zeros 0.05 rad apart.
@pytest.mark.parametrize("n_scan", [4, _DENSE])
def test_a_pair_of_crossings_is_found_with_or_without_a_scan_sample_between(
    n_scan: int,
) -> None:
    # SEP 8 section 5.4: n_e(2 omega) = 1.4999 dips Delta k below zero about pi / 2,
    # with two zeros 0.05 rad apart. A scan of four samples has none between them
    # (no sign change), and the extremum below zero leads to them; a fine scan
    # brackets each. Either way: two crossings and no near miss for the extremum.
    medium = _type_one(1.5, 1.7, 1.45, 1.4999)
    first, second = _search(
        medium, interval=(np.pi / 4, 3 * np.pi / 4 + 0.1), n_scan=n_scan
    )
    expected = _closed_form_angle(1.5, 1.7, 1.4999)
    assert (first.kind, second.kind) == ("crossing", "crossing")
    assert abs(first.theta - expected) <= _crossing_tolerance(medium, first)
    assert abs(second.theta - (np.pi - expected)) <= _crossing_tolerance(medium, second)


def test_a_pair_of_crossings_beside_samples_within_the_tolerance_is_found() -> None:
    # SEP 8 section 5.4: the same dip, 1.26e3 rad/m deep, with a tolerance of
    # 1.2e3 rad/m (a test value) and the samples nearest pi / 2 at +265 and
    # +1017 rad/m, within it: no sample beyond the tolerance has the dip's sign, so
    # only the refined extremum, taken as a sample, brackets the two zeros.
    medium = _type_one(1.5, 1.7, 1.45, 1.4999)
    first, second = _search(
        medium,
        interval=(np.pi / 2 - 0.267, np.pi / 2 + 0.273),
        n_scan=10,
        length=_length(1.2e3),
    )
    expected = _closed_form_angle(1.5, 1.7, 1.4999)
    assert (first.kind, second.kind) == ("crossing", "crossing")
    assert abs(first.theta - expected) <= _crossing_tolerance(medium, first)
    assert abs(second.theta - (np.pi - expected)) <= _crossing_tolerance(medium, second)


def _uniaxial_walk_off(n_o: float, n_e: float, theta: float) -> float:
    """Return the closed-form walk-off angle of the extraordinary wave, rad.

    From the index ellipsoid ``1 / n^2 = cos^2 / n_o^2 + sin^2 / n_e^2``,
    ``-2 n' / n^3 = sin(2 theta) (n_e^-2 - n_o^-2)``, and the walk-off slope is
    ``tan rho = -n' / n = (n^2 / 2) sin(2 theta) (n_e^-2 - n_o^-2)`` (``-grad_q k_z``
    of section 4.7 with ``q`` along increasing theta, ``k_z = (omega / c) n``); for
    the same result see Boyd, Nonlinear Optics, 3rd ed., section 2.3,
    https://doi.org/10.1016/B978-0-12-369470-6.X0001-0 (not re-read here).
    """
    n = (math.cos(theta) ** 2 / n_o**2 + math.sin(theta) ** 2 / n_e**2) ** -0.5
    return abs(math.atan(0.5 * n**2 * math.sin(2 * theta) * (n_e**-2 - n_o**-2)))


def test_walk_off_of_the_extraordinary_wave_matches_the_uniaxial_closed_form() -> None:
    # SEP 8 section 4.7, "Walk-off is the direction of the Poynting vector"; V-G6.
    medium = _type_one(_N_O1, _N_O2, _N_E1, _N_E2)
    (match,) = _search(medium)
    expected = _uniaxial_walk_off(_N_O2, _N_E2, match.theta)
    assert expected > 0.05  # a walk-off of several degrees, not a vacuous zero
    # The walk-off is formed from one branch's fields: their rounding carries the
    # gap factor (Davis-Kahan), and the angle of a ratio of two field products moves by
    # at most a few times the fields' relative error.
    for wave, omega in enumerate((_OMEGA, _OMEGA, 2 * _OMEGA)):
        bound = 4.0 * _field_rounding(medium, omega, match.theta)
        reference = expected if wave == 2 else 0.0
        assert abs(match.walk_off[wave] - reference) <= bound, wave


def _biaxial():
    """Return a biaxial crystal with a type I match near phi = 0.4, theta 0.5 to 1.2."""
    return biaxial_medium(
        _two_point(1.60, 1.63), _two_point(1.62, 1.65), _two_point(1.56, 1.585)
    )


def test_walk_off_is_the_gradient_of_the_axial_wavenumber_in_a_biaxial_crystal() -> (
    None
):
    # SEP 8 section 4.7: -grad_q k_z = S_perp / S_z, so tan rho = |grad_q k_z| at
    # q = 0, here from a centred difference of the solver's roots in q, independent
    # of the fields the helper uses.
    phi = 0.4
    medium = _biaxial()
    matches = _search(medium, phi=phi, interval=(0.3, 1.4))
    assert matches
    step = 1e-5
    for match in matches:
        assert match.kind == "crossing"
        orientation = CrystalOrientation.from_wave_normal(match.theta, phi)
        for wave, omega in enumerate((_OMEGA, _OMEGA, 2 * _OMEGA)):
            k_0 = omega / C
            offsets = np.array([[step, 0], [-step, 0], [0, step], [0, -step]]) * k_0
            roots = forward_branches(
                medium.permittivity_lab(np.full(4, omega), orientation),
                np.full(4, omega),
                offsets[:, 0],
                offsets[:, 1],
                separation_margin=_SEPARATION_MARGIN,
            ).k_z[:, match.branches[wave]]
            gradient = np.array([roots[0] - roots[1], roots[2] - roots[3]]) / (
                2.0 * step * k_0
            )
            expected = math.atan(float(np.linalg.norm(gradient)))
            # Truncation (step)^2 times a curvature of order one; rounding of the
            # roots, sigma / (step k_0), and the fields' rounding with the gap factor.
            sigma = _root_rounding(medium, omega, match.theta, phi) / k_0
            bound = (
                step**2
                + 2.0 * sigma / step
                + 4.0 * _field_rounding(medium, omega, match.theta, phi)
            )
            assert abs(match.walk_off[wave] - expected) <= bound, wave


def test_group_delay_matches_the_group_index_of_each_wave() -> None:
    # SEP 8 section 4.7, "Diffraction and dispersion": the group delay d k_z / d omega
    # at q = 0, against (n + omega dn/domega) / c from the models' own derivatives.
    # Ordinary waves: n_o; the extraordinary wave: n(theta, omega) of the index
    # ellipsoid, dn/domega = n^3 (cos^2 n_o' / n_o^3 + sin^2 n_e' / n_e^3).
    ordinary, extraordinary = one_pole_index(1.7, 0.1), one_pole_index(1.4, 0.1)
    medium = uniaxial_medium(ordinary, extraordinary)
    (match,) = _search(medium, interval=(0.2, 1.4))
    omegas = np.array([_OMEGA, _OMEGA, 2 * _OMEGA])
    n_o, n_e = np.real(ordinary.index(omegas)), np.real(extraordinary.index(omegas))
    dn_o = np.real(ordinary.dindex_domega(omegas))
    dn_e = np.real(extraordinary.dindex_domega(omegas))
    cos2, sin2 = math.cos(match.theta) ** 2, math.sin(match.theta) ** 2
    n_theta = (cos2 / n_o**2 + sin2 / n_e**2) ** -0.5
    dn_theta = n_theta**3 * (cos2 * dn_o / n_o**3 + sin2 * dn_e / n_e**3)
    n, dn = (
        np.array([n_o[0], n_o[1], n_theta[2]]),
        np.array([dn_o[0], dn_o[1], dn_theta[2]]),
    )
    expected = (n + omegas * dn) / C
    # A centred difference of relative step h = 1e-5: truncation h^2 omega^2 k''' / 6
    # relative to k', below h^2 for a pole at a tenth of the wavelengths (each
    # derivative of 1 / (1 - (omega / omega_0)^2) carries (omega / omega_0)^2 <= 0.04);
    # rounding sigma / (2 h omega k'), with sigma / (omega k') below 2 cond ||K|| eps.
    step = 1e-5
    for wave in range(3):
        sigma = _root_rounding(medium, omegas[wave], match.theta)
        relative = step**2 + sigma / (step * omegas[wave] * expected[wave])
        assert match.group_delay[wave] == pytest.approx(
            expected[wave], rel=relative, abs=0.0
        ), wave


def _bbo(axis: str) -> OptmatGlass:
    return OptmatGlass.from_model(default_model("BBO", axis=axis))


def test_bbo_type_one_shg_at_800_nm_matches_optmats_pinned_angle() -> None:
    # SEP 8 section 7, V-G6 regression. The reference is optmat's: the closed-form
    # type I angle from its BBO ordinary and extraordinary models. The literal
    # 29.226 degrees and its 0.002 degrees are transcribed from optmat 0.10.0's own
    # test (tests/solid/test_crystals.py in optmat). Here the same models go through
    # the Berreman solver, an independent route. The tensor is the builders' zero:
    # no BBO coefficient is transcribed (section 5.3).
    ordinary, extraordinary = _bbo("o"), _bbo("e")
    medium = uniaxial_medium(ordinary, extraordinary)
    omega = 2.0 * np.pi * C / 800e-9
    (match,) = crystal_phase_matching(
        medium,
        omega_pair=(omega, omega),
        branches=(0, 0, 1),
        interval=(0.3, 0.7),
        length=_length(_TANGENTIAL),
        tangential_fraction=1.0,
        n_scan=_N_SCAN,
    )
    assert match.kind == "crossing"
    # Independent of solprop's closed form and of the index evaluation path: a pin
    # of optmat's, to its rounding.
    assert math.degrees(match.theta) == pytest.approx(29.226, abs=0.002)
    # Independent of optmat's pin and its rounding: the unrounded closed form of the
    # same models through solprop's adapter, at the root finder's tolerance (SEP 8
    # section 7, note 4).
    n_o1 = float(np.real(ordinary.index(np.array(omega))))
    n_o2 = float(np.real(ordinary.index(np.array(2 * omega))))
    n_e2 = float(np.real(extraordinary.index(np.array(2 * omega))))
    expected = _closed_form_angle(n_o1, n_o2, n_e2)
    assert abs(match.theta - expected) <= _crossing_tolerance(
        medium, match, (omega, omega)
    )


def test_matches_are_sorted_and_frozen() -> None:
    # SEP 8 section 5.4 and section 7, V-G6: the return value, sorted by theta.
    medium = _type_one(1.5, 1.7, 1.45, 1.4999)
    matches = _search(medium, interval=(np.pi / 4, 3 * np.pi / 4))
    assert [match.theta for match in matches] == sorted(m.theta for m in matches)
    with pytest.raises(AttributeError):
        matches[0].theta = 0.0  # pyright: ignore[reportAttributeAccessIssue]


def test_mismatch_flat_over_the_whole_interval_is_refused() -> None:
    # SEP 8 section 5.4: a mismatch within its rounding bound everywhere has no
    # isolated zero to report (here an isotropic dispersionless medium, Delta k = 0).
    # Four samples: the claim does not depend on the density, and a flat mismatch
    # makes the extremum search about every sample run to its full count.
    medium = uniaxial_medium(1.6, 1.6)
    with pytest.raises(CrystalError, match="within the rounding bound"):
        _search(medium, n_scan=4)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"omega_pair": (_OMEGA, -1.0)}, "omega_pair"),
        ({"omega_pair": (_OMEGA, math.nan)}, "omega_pair"),
        ({"omega_pair": (_OMEGA,)}, "omega_pair"),
        ({"branches": (0, 0, 2)}, "branches"),
        ({"branches": (0, 1)}, "branches"),
        ({"branches": (0, 0, True)}, "branches"),
        ({"interval": (1.0, 0.5)}, "interval"),
        ({"interval": (0.5, math.inf)}, "interval"),
        ({"interval": (0.5,)}, "interval"),
        ({"phi": math.nan}, "phi"),
        ({"n_scan": 2}, "n_scan"),
        ({"n_scan": 10.0}, "n_scan"),
        ({"n_scan": True}, "n_scan"),
    ],
)
def test_a_malformed_argument_is_refused_by_name(overrides, match: str) -> None:
    # SEP 8 section 5.5 and section 7, V-G6: each refusal names its argument.
    medium = _type_one(_N_O1, _N_O2, _N_E1, _N_E2)
    with pytest.raises(CrystalError, match=re.escape(match)):
        unchecked(crystal_phase_matching)(
            medium,
            **{
                "omega_pair": (_OMEGA, _OMEGA),
                "branches": (0, 0, 1),
                "interval": (0.2, 1.4),
                "length": _length(_TANGENTIAL),
                "tangential_fraction": 1.0,
                "n_scan": _N_SCAN,
                **overrides,
            },
        )


def test_a_frequency_outside_a_model_range_is_refused() -> None:
    # SEP 8 section 5.5: the medium refuses it directly, by name.
    medium = _type_one(_N_O1, _N_O2, _N_E1, _N_E2)
    with pytest.raises(CrystalError, match="outside its model's range"):
        _search(medium, omega_pair=(1e13, 1e13))


# Extrema at and near the ends of the interval, a Delta k independent of theta, a
# crossing just inside an end, and the internal margin.

_TANGENCY = (1.5, 1.7, 1.45, 1.5)
"""The tangency of section 5.4: Delta k >= 0 with a double zero at pi / 2."""
_NEAR_MISS = (1.5, 1.7, 1.45, 1.5001)
"""Its near miss: a minimum of (2 omega / c) 1e-4 at pi / 2."""


@pytest.mark.parametrize("indices", [_TANGENCY, _NEAR_MISS], ids=["tangency", "miss"])
@pytest.mark.parametrize("side", ["upper", "lower"])
@pytest.mark.parametrize("inside", [0.0, 0.1, 0.45])
def test_an_extremum_in_the_outer_half_of_an_end_interval_is_found(
    indices, side: str, inside: float
) -> None:
    # SEP 8 section 5.4 and section 7, V-G6 note 3: the extremum at pi / 2 lies
    # `inside` scan steps from an end, at it included: a search that flags only a
    # sign change of the sampled slope never brackets it there.
    medium = _type_one(*indices)
    n_scan, step = 21, 0.02
    if side == "upper":
        interval = (np.pi / 2 + inside * step - 20 * step, np.pi / 2 + inside * step)
    else:
        interval = (np.pi / 2 - inside * step, np.pi / 2 - inside * step + 20 * step)
    (match,) = _search(medium, interval=interval, n_scan=n_scan)
    expected = 2.0 * _OMEGA / C * (indices[3] - indices[0])
    assert match.kind == ("tangential" if expected == 0.0 else "near_miss")
    sigma = _mismatch_rounding(medium, np.pi / 2)
    curvature = 2.0 * _OMEGA / C * indices[3] ** 3 * (indices[3] ** -2 - 1.7**-2)
    location = _minimiser_tolerance(np.pi / 2) + math.sqrt(2.0 * sigma / curvature)
    assert abs(match.theta - np.pi / 2) <= location
    index_rounding = gamma(8) * 2.0 * _OMEGA / C * 1.5
    bound = 0.5 * curvature * location**2 + sigma + index_rounding
    assert abs(match.mismatch - expected) <= bound


@pytest.mark.parametrize("indices", [_TANGENCY, _NEAR_MISS], ids=["tangency", "miss"])
@pytest.mark.parametrize("interval", [(0.0, np.pi / 2), (np.pi / 2, np.pi)])
def test_the_natural_uniaxial_interval_reports_its_end_at_pi_over_2(
    indices, interval
) -> None:
    # SEP 8 section 5.4, V-G6: in (0, pi / 2) theta = pi / 2 is a critical point by
    # symmetry; a crystal at or just off non-critical matching reports it there.
    medium = _type_one(*indices)
    (match,) = _search(medium, interval=interval)
    assert match.kind == ("tangential" if indices[3] == 1.5 else "near_miss")
    # The minimiser's location, inside the interval or at its end.
    sigma = _mismatch_rounding(medium, np.pi / 2)
    curvature = 2.0 * _OMEGA / C * indices[3] ** 3 * (indices[3] ** -2 - 1.7**-2)
    location = _minimiser_tolerance(np.pi / 2) + math.sqrt(2.0 * sigma / curvature)
    assert interval[0] <= match.theta <= interval[1]
    assert abs(match.theta - np.pi / 2) <= location


def test_a_pair_of_crossings_in_the_last_scan_interval_is_found() -> None:
    # SEP 8 section 5.4, V-G6: the zeros at pi / 2 +- 0.0245 both lie in the last of
    # seven scan intervals, (1.49, 1.61), with no sample between them.
    medium = _type_one(1.5, 1.7, 1.45, 1.4999)
    first, second = _search(medium, interval=(0.8, 1.61), n_scan=8)
    expected = _closed_form_angle(1.5, 1.7, 1.4999)
    assert (first.kind, second.kind) == ("crossing", "crossing")
    assert abs(first.theta - expected) <= _crossing_tolerance(medium, first)
    assert abs(second.theta - (np.pi - expected)) <= _crossing_tolerance(medium, second)


def _dispersive_uniaxial():
    return uniaxial_medium(one_pole_index(1.7, 0.1), one_pole_index(1.4, 0.1))


def _dispersive_isotropic():
    return uniaxial_medium(one_pole_index(1.7, 0.1), one_pole_index(1.7, 0.1))


def _biaxial_plane():
    """Return a biaxial crystal with n_1 < n_2 < n_3 at both frequencies."""
    return biaxial_medium(
        _two_point(1.60, 1.63), _two_point(1.62, 1.655), _two_point(1.66, 1.70)
    )


@pytest.mark.parametrize(
    ("build", "branches"),
    [
        # o + o -> o: the ordinary index does not depend on theta.
        (_dispersive_uniaxial, (0, 0, 0)),
        (_dispersive_isotropic, (0, 0, 1)),
        # The 1-3 principal plane (phi = 0): the fast wave is polarised along
        # principal axis 2, index n_2, for every theta.
        (_biaxial_plane, (1, 1, 1)),
    ],
    ids=["uniaxial o+o->o", "isotropic", "biaxial principal plane"],
)
def test_a_mismatch_independent_of_theta_has_no_zero_and_no_near_miss(
    build, branches
) -> None:
    # SEP 8 section 5.4, V-G6: no phase matching in range returns (); the rounding
    # of a constant Delta k (about 1e-9 rad/m) is no extremum.
    assert _search(build(), branches=branches, interval=(0.05, 1.5)) == ()


def test_a_crossing_just_inside_an_end_within_the_tolerance_is_a_crossing() -> None:
    # SEP 8 section 5.4, V-G6: with a tolerance of 3e3 rad/m (a test value, pi / L
    # for L = 1 mm) the end 2 mrad past the zero has |Delta k| = 2.7e3 rad/m, within
    # it; the zero is reported where it is, as a crossing, not as the end.
    medium = _type_one(_N_O1, _N_O2, _N_E1, _N_E2)
    expected = _closed_form_angle(_N_O1, _N_O2, _N_E2)
    (match,) = _search(medium, interval=(0.2, expected + 2e-3), length=_length(3e3))
    assert match.kind == "crossing"
    assert abs(match.theta - expected) <= _crossing_tolerance(medium, match)


def test_an_interval_inside_the_tolerance_band_of_a_tangency_reports_it() -> None:
    # SEP 8 section 5.4, V-G6: |Delta k| <= 1 rad/m for |theta - pi / 2| <= 6.9e-4
    # rad; an interval wholly inside that band holds the tangential zero, which is
    # reported rather than refused.
    medium = _type_one(*_TANGENCY)
    (match,) = _search(medium, interval=(np.pi / 2 - 3e-4, np.pi / 2 + 2e-4))
    assert match.kind == "tangential"
    sigma = _mismatch_rounding(medium, np.pi / 2)
    curvature = 2.0 * _OMEGA / C * 1.5**3 * (1.5**-2 - 1.7**-2)
    flat = math.sqrt(2.0 * sigma / curvature)
    assert abs(match.theta - np.pi / 2) <= _minimiser_tolerance(np.pi / 2) + flat


def test_a_monotonic_mismatch_at_an_end_is_no_near_miss() -> None:
    # SEP 8 section 5.4, V-G6: Delta k falls monotonically through (0.6, 1.4), past
    # the type I zero at 0.5 rad; the search's run into an end is no extremum.
    assert _search(_type_one(_N_O1, _N_O2, _N_E1, _N_E2), interval=(0.6, 1.4)) == ()


def test_an_index_below_the_internal_margin_is_refused_in_the_helpers_terms() -> None:
    # SEP 8 section 5.5, V-G6: the solver's separation margin is internal; a
    # principal index of 3e-4 (separation 6e-4 omega / c) is refused by name.
    with pytest.raises(CrystalError, match="internal separation margin"):
        _search(uniaxial_medium(3e-4, 3e-4))


def test_an_extremum_just_beyond_an_end_is_not_reported() -> None:
    # SEP 8 section 5.4, V-G6: the near miss at pi / 2 lies 5 mrad beyond the upper
    # end, inside the ghost step the search looks into; the interval holds only a
    # monotonic stretch of Delta k, so nothing is reported.
    medium = _type_one(*_NEAR_MISS)
    assert _search(medium, interval=(0.8, np.pi / 2 - 5e-3), n_scan=21) == ()


def test_an_interval_ending_at_the_bottom_of_a_dip_reports_the_one_zero() -> None:
    # SEP 8 section 5.4, V-G6: the dip below zero has its extremum at the end pi / 2;
    # the end's own sample carries its sign, and the one zero inside is a crossing.
    medium = _type_one(1.5, 1.7, 1.45, 1.4999)
    (match,) = _search(medium, interval=(0.8, np.pi / 2), n_scan=21)
    assert match.kind == "crossing"
    expected = _closed_form_angle(1.5, 1.7, 1.4999)
    assert abs(match.theta - expected) <= _crossing_tolerance(medium, match)


# An end within the tolerance beside a dip beyond zero, and a dip whose every scan
# sample lies within the tolerance.

_DIP = (1.5, 1.7, 1.45, 1.4999)
"""Delta k dips 1.26e3 rad/m below zero at pi / 2, with zeros at pi / 2 -+ 0.0245."""


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_an_end_within_the_tolerance_beside_a_dip_keeps_both_crossings(
    side: str,
) -> None:
    # SEP 8 section 5.4, V-G6: with a tolerance of 1.2e3 rad/m (a test value) the
    # end at pi / 2 -+ 0.03 lies within it (+622 rad/m), its neighbour (-1048) too,
    # and the dip's refined extremum is the nearest sample beyond the tolerance:
    # the zero between the end and the extremum is a crossing, as is the other.
    medium = _type_one(*_DIP)
    if side == "lower":
        interval = (np.pi / 2 - 0.03, np.pi / 2 - 0.03 + 0.36)
    else:
        interval = (np.pi / 2 + 0.03 - 0.36, np.pi / 2 + 0.03)
    first, second = _search(medium, interval=interval, n_scan=10, length=_length(1.2e3))
    expected = _closed_form_angle(*_DIP[:2], _DIP[3])
    assert (first.kind, second.kind) == ("crossing", "crossing")
    assert abs(first.theta - expected) <= _crossing_tolerance(medium, first)
    assert abs(second.theta - (np.pi - expected)) <= _crossing_tolerance(medium, second)


@pytest.mark.parametrize("tolerance", [1.2e3, 2e3])
@pytest.mark.parametrize("n_scan", [4, 5, 6, 8, 12, _DENSE])
def test_a_dip_beyond_the_tolerance_with_every_sample_within_it_is_found(
    n_scan: int, tolerance: float
) -> None:
    # SEP 8 section 5.4, V-G6: over pi / 2 -+ 0.03 the dip reaches
    # -1257 rad/m and every scan sample lies within 2e3 rad/m. Signs are taken at
    # the rounding bound, so the dip's two zeros are crossings at every density,
    # whether the tolerance (a test value) is below the depth (1.2e3) or above it
    # (2e3): the tolerance never merges a resolved pair into a tangential zero.
    medium = _type_one(*_DIP)
    first, second = _search(
        medium,
        interval=(np.pi / 2 - 0.03, np.pi / 2 + 0.03),
        n_scan=n_scan,
        length=_length(tolerance),
    )
    expected = _closed_form_angle(*_DIP[:2], _DIP[3])
    assert (first.kind, second.kind) == ("crossing", "crossing")
    assert abs(first.theta - expected) <= _crossing_tolerance(medium, first)
    assert abs(second.theta - (np.pi - expected)) <= _crossing_tolerance(medium, second)


_BUMP = (1.5, 1.3, 1.7, 1.5001)
"""With branches (1, 1, 0), Delta k peaks 1.26e3 rad/m above zero at pi / 2."""


@pytest.mark.parametrize("tolerance", [1.2e3, 2e3])
@pytest.mark.parametrize("n_scan", [4, 5, 6, 8, 12, _DENSE])
def test_a_bump_above_zero_between_samples_within_the_tolerance_is_found(
    n_scan: int, tolerance: float
) -> None:
    # SEP 8 section 5.4, V-G6: the mirror of the dip. Over pi / 2 -+
    # 0.03 the ends lie at -1554 rad/m, the inner samples within 1.2e3 rad/m, and
    # Delta k peaks at +1257 rad/m: both zeros are crossings, at either tolerance
    # (test values), and a maximum is searched for as well as a minimum.
    medium = _type_one(*_BUMP)
    first, second = _search(
        medium,
        branches=(1, 1, 0),
        interval=(np.pi / 2 - 0.03, np.pi / 2 + 0.03),
        n_scan=n_scan,
        length=_length(tolerance),
    )
    expected = _closed_form_angle(*_BUMP[:2], _BUMP[3])
    assert (first.kind, second.kind) == ("crossing", "crossing")
    assert abs(first.theta - expected) <= _crossing_tolerance(medium, first)
    assert abs(second.theta - (np.pi - expected)) <= _crossing_tolerance(medium, second)


# Signs at the rounding bound; the tolerance classifies critical points and ends only.


@pytest.mark.parametrize(
    ("indices", "branches", "offsets", "n_scan", "tolerance", "side"),
    [
        # The interval holds one of the two zeros beside an extremum beyond zero
        # that lies within the tolerance (a test value), at several densities and
        # on either side. Offsets are from pi / 2, rad.
        (_DIP, (0, 0, 1), (-0.0492, 0.0124), 6, 3356.0, "lower"),
        (_BUMP, (1, 1, 0), (-0.0445, 0.0064), 12, 1269.0, "lower"),
        (_BUMP, (1, 1, 0), (-0.0329, 0.0099), 5, 1590.0, "lower"),
        (_BUMP, (1, 1, 0), (-0.0133, 0.1154), 33, 1508.0, "upper"),
        # An end 20 mrad from the zero, not wholly in the band.
        (_BUMP, (1, 1, 0), (-0.0059, 0.3765), 33, 1359.0, "upper"),
    ],
)
def test_one_zero_beside_an_extremum_within_the_tolerance_is_a_crossing(
    indices: tuple[float, float, float, float],
    branches: tuple[int, int, int],
    offsets: tuple[float, float],
    n_scan: int,
    tolerance: float,
    side: str,
) -> None:
    # SEP 8 section 5.4, V-G6: an extremum beyond zero whose
    # zeros are resolved is not reported, even when only one of them lies in the
    # interval; that one is a crossing, never a tangential zero at the extremum.
    medium = _type_one(*indices)
    (match,) = _search(
        medium,
        branches=branches,
        interval=(np.pi / 2 + offsets[0], np.pi / 2 + offsets[1]),
        n_scan=n_scan,
        length=_length(tolerance),
    )
    zero = _closed_form_angle(*indices[:2], indices[3])
    expected = zero if side == "lower" else np.pi - zero
    assert match.kind == "crossing"
    assert abs(match.theta - expected) <= _crossing_tolerance(medium, match)


_TYPE_ONE = (1.66, 1.69, 1.55, 1.57)
"""Delta k = +3.77e5 rad/m at theta = 0, a zero at 0.49994, -1.13e6 at pi / 2."""


@pytest.mark.parametrize("interval", [(0.0, np.pi / 2), (-0.2, 1.4), (0.2, 1.0)])
@pytest.mark.parametrize("tolerance", [5e5, 2e6])
def test_a_tolerance_comparable_to_the_range_of_mismatch_keeps_the_crossing(
    interval: tuple[float, float], tolerance: float
) -> None:
    # SEP 8 section 5.4, V-G6: with a tolerance (a
    # test value) of the order of Delta k itself, the one sign change is still a
    # crossing; neither the critical point at theta = 0 nor an end stands in for
    # it, and a monotonic crossing wholly inside the band is not refused.
    medium = _type_one(*_TYPE_ONE)
    (match,) = _search(medium, interval=interval, length=_length(tolerance))
    expected = _closed_form_angle(*_TYPE_ONE[:2], _TYPE_ONE[3])
    assert match.kind == "crossing"
    assert abs(match.theta - expected) <= _crossing_tolerance(medium, match)


def test_a_monotonic_mismatch_inside_the_band_has_an_endpoint_at_each_end() -> None:
    # SEP 8 section 5.4, V-G6: over (0.6, 1.0) Delta k is monotonic, within the
    # tolerance of 2e6 rad/m (a test value) and has no zero. No sample leaves the
    # band, so each end's stretch is the whole interval, which holds no zero: both
    # ends are endpoints, as for a constant Delta k inside the band. The helper does
    # not judge from the slope which end the zero lies beyond.
    medium = _type_one(*_TYPE_ONE)
    first, second = _search(medium, interval=(0.6, 1.0), length=_length(2e6))
    assert (first.kind, first.theta) == ("endpoint", 0.6)
    assert (second.kind, second.theta) == ("endpoint", 1.0)


def test_a_mismatch_falling_to_zeros_beyond_both_ends_has_two_endpoints() -> None:
    # SEP 8 section 5.4, V-G6: over (-0.3, 0.3) Delta k peaks
    # at theta = 0 and falls towards the zeros at -+0.49994, all within 5e5 rad/m
    # (a test value): each end stands for its own zero.
    medium = _type_one(*_TYPE_ONE)
    first, second = _search(medium, interval=(-0.3, 0.3), length=_length(5e5))
    assert (first.kind, first.theta) == ("endpoint", -0.3)
    assert (second.kind, second.theta) == ("endpoint", 0.3)


def test_a_near_miss_beside_an_end_does_not_stand_for_its_zero() -> None:
    # SEP 8 section 5.4, V-G6: at the level of the private function, a near miss
    # that the search finds beside an end whose lower values it missed. The lower
    # end lies within the tolerance (1, a test value) and the near miss at 0.3 in
    # its stretch: the end is still an endpoint.
    angles = np.array([0.0, 0.5, 1.0])
    samples = np.array([0.5, 5.5, 25.5])
    zeros: list[tuple[float, Literal["near_miss"], float]] = [(0.3, "near_miss", 1.5)]
    found = phase_matching_module._ends(angles, samples, 1.0, zeros)
    assert found == [(0.0, "endpoint", 0.5)]


@pytest.mark.parametrize("n_scan", [5, 7, 12, _DENSE])
@pytest.mark.parametrize(
    ("offset", "kinds"),
    [
        # Delta k(pi / 2) = 2 omega / c * offset = 1.257e7 rad/m times the offset of
        # n_e(2 omega) from 1.5; sigma is 9.2e-7 rad/m and the tolerance 1 rad/m.
        (-3e-8, ("crossing", "crossing")),  # 0.38 rad/m beyond zero, within tolerance
        (-1e-9, ("crossing", "crossing")),  # 1.3e-2 rad/m beyond zero
        (-3e-13, ("crossing", "crossing")),  # 3.8e-6 rad/m = 4.1 sigma beyond zero
        (-3e-14, ("tangential",)),  # 3.8e-7 rad/m = 0.4 sigma beyond zero
        (3e-8, ("tangential",)),  # 0.38 rad/m short of zero, within tolerance
        (1e-7, ("near_miss",)),  # 1.26 rad/m short of zero
    ],
)
def test_a_merger_runs_from_two_crossings_through_tangential_to_a_near_miss(
    offset: float, kinds: tuple[str, ...], n_scan: int
) -> None:
    # SEP 8 section 5.4, V-G6: two crossings while the depth
    # beyond zero exceeds the rounding bound, one tangential zero within it and on
    # the near side within the tolerance (1 rad/m, a test value), then a near miss.
    medium = _type_one(1.5, 1.7, 1.45, 1.5 + offset)
    matches = _search(medium, interval=(np.pi / 4, 3 * np.pi / 4), n_scan=n_scan)
    assert tuple(match.kind for match in matches) == kinds
    if len(kinds) == 2:
        expected = _closed_form_angle(1.5, 1.7, 1.5 + offset)
        first, second = matches
        assert abs(first.theta - expected) <= _crossing_tolerance(medium, first)
        assert abs(second.theta - (np.pi - expected)) <= _crossing_tolerance(
            medium, second
        )


# The ends of the interval: one rule, whether or not a sample leaves the band.


@pytest.mark.parametrize("tolerance", [300.0, 1000.0, 1568.0])
def test_an_end_short_of_its_zero_is_an_endpoint_unless_its_stretch_holds_a_zero(
    tolerance: float,
) -> None:
    # SEP 8 section 5.4, V-G6: the bump over (pi / 2 - 0.0230, pi / 2 + 0.0189),
    # eight samples. The lower end lies beyond its zero (a crossing at
    # pi / 2 - 0.0201); the upper end is 1.2 mrad short of its zero, with
    # Delta k = +141 rad/m. At tolerances of 300 and 1000 rad/m (test values) the
    # samples near the peak (+1257 rad/m) leave the band, so the upper end's stretch
    # runs only to them, holds no zero, and the end is an endpoint. At 1568 rad/m
    # every sample lies within the band, the upper end's stretch is the whole
    # interval, and the crossing at the far end lies in it: the end is no endpoint.
    medium = _type_one(*_BUMP)
    interval = (np.pi / 2 - 0.0230, np.pi / 2 + 0.0189)
    matches = _search(
        medium,
        branches=(1, 1, 0),
        interval=interval,
        n_scan=8,
        length=_length(tolerance),
    )
    crossing = matches[0]
    assert crossing.kind == "crossing"
    zero = _closed_form_angle(*_BUMP[:2], _BUMP[3])
    assert abs(crossing.theta - zero) <= _crossing_tolerance(medium, crossing)
    if tolerance < 1568.0:
        (endpoint,) = matches[1:]
        assert (endpoint.kind, endpoint.theta) == ("endpoint", interval[1])
        # Short of zero on the bump's side, inside the band.
        assert 0.0 < endpoint.mismatch <= 300.0
    else:
        assert matches[1:] == ()


@pytest.mark.parametrize(
    "n_scan", [8, 16, 33, _DENSE, pytest.param(100, marks=pytest.mark.medium)]
)
def test_a_constant_mismatch_inside_the_band_has_two_endpoints_at_every_density(
    n_scan: int,
) -> None:
    # SEP 8 section 5.4, V-G6: o + o -> o, Delta k = 2.04e5 rad/m for every theta,
    # within a tolerance of 5e5 rad/m (a test value). No sample leaves the band and
    # the interval holds no zero, so both ends are endpoints, whatever the scan.
    matches = _search(
        _dispersive_uniaxial(),
        branches=(0, 0, 0),
        n_scan=n_scan,
        length=_length(5e5),
    )
    assert [(match.kind, match.theta) for match in matches] == [
        ("endpoint", 0.2),
        ("endpoint", 1.4),
    ]


def test_an_end_beside_a_dip_counts_the_dips_extremum_as_a_sample() -> None:
    # SEP 8 section 5.4, V-G6: over (pi / 2 - 0.024, pi / 2 + 0.224) with three
    # samples, the lower end lies 0.5 mrad inside the dip's lower zero, at
    # Delta k = -54 rad/m within the tolerance of 100 rad/m (a test value). The
    # nearest point beyond the tolerance on its side is the dip's refined extremum
    # at pi / 2, not the middle sample at pi / 2 + 0.1, so the crossing at
    # pi / 2 + 0.0245 lies outside the end's stretch and the end is an endpoint.
    medium = _type_one(*_DIP)
    interval = (np.pi / 2 - 0.024, np.pi / 2 + 0.224)
    endpoint, crossing = _search(
        medium, interval=interval, n_scan=3, length=_length(100.0)
    )
    assert (endpoint.kind, endpoint.theta) == ("endpoint", interval[0])
    assert -100.0 <= endpoint.mismatch < 0.0
    assert crossing.kind == "crossing"
    zero = np.pi - _closed_form_angle(*_DIP[:2], _DIP[3])
    assert abs(crossing.theta - zero) <= _crossing_tolerance(medium, crossing)


# The tolerance from the crystal length, and the curvature of Delta k (SEP 8 section
# 5.4, items 3 and "What the helper returns"; Appendix E, "Tangential tolerance").

_CURVATURE_STEP = 1e-3
"""The helper's curvature step, rad (its module docstring)."""


def _curvature_error(sigma: float, fourth: float) -> float:
    """Return the error bound of the helper's curvature, rad/m per rad^2.

    The rounding of a centred second difference of three values, each within `sigma`,
    is ``4 sigma / h^2``; its truncation ``h^2 |Delta k''''| / 12``.
    """
    step = _CURVATURE_STEP
    return 4.0 * sigma / step**2 + step**2 * abs(fourth) / 12.0


@pytest.mark.parametrize("length", [0.1, 2.5e-3])
def test_tangential_tolerance_is_the_fraction_of_pi_over_the_length(
    length: float,
) -> None:
    # SEP 8 section 5.4 item 3 and Appendix E: the tolerance is
    # tangential_fraction * pi / length. The noncritical example offset by 1e-7 in
    # n_e(2 omega) has a near miss at pi / 2 with the residual
    # r = (2 omega / c) 1e-7 = 1.26 rad/m. Two (length, fraction) pairs give the
    # same tolerance; each pair is a test value.
    offset = 1e-7
    medium = _type_one(1.5, 1.7, 1.45, 1.5 + offset)
    residual = 2.0 * _OMEGA / C * offset
    # How far the reported residual may lie from r: the extremum's location times
    # the curvature, Delta k's rounding and the indices' evaluation (as in the near
    # miss test), about 2e-6 rad/m. Twice it on either side of r cannot be mistaken.
    sigma = _mismatch_rounding(medium, np.pi / 2)
    curvature = 2.0 * _OMEGA / C * 1.5**3 * (1.5**-2 - 1.7**-2)
    location = _minimiser_tolerance(np.pi / 2) + math.sqrt(2.0 * sigma / curvature)
    index_rounding = gamma(8) * 2.0 * _OMEGA / C * 1.5
    margin = 2.0 * (0.5 * curvature * location**2 + sigma + index_rounding)
    kinds = []
    for tolerance in (residual + margin, residual - margin):
        fraction = tolerance * length / math.pi
        (match,) = _search(
            medium,
            interval=(np.pi / 4, 3 * np.pi / 4),
            length=length,
            tangential_fraction=fraction,
        )
        assert abs(match.mismatch - residual) <= margin / 2.0
        kinds.append(match.kind)
    assert kinds == ["tangential", "near_miss"]


@pytest.mark.parametrize(
    ("overrides", "names"),
    [
        ({"length": 0.0}, ("length",)),
        ({"length": -1e-3}, ("length",)),
        ({"length": math.nan}, ("length",)),
        ({"length": math.inf}, ("length",)),
        ({"length": True}, ("length",)),
        ({"tangential_fraction": 0.0}, ("tangential_fraction",)),
        ({"tangential_fraction": -0.1}, ("tangential_fraction",)),
        ({"tangential_fraction": math.nan}, ("tangential_fraction",)),
        ({"tangential_fraction": math.inf}, ("tangential_fraction",)),
        # pi / 1e7 m = 3.1e-7 rad/m, below the rounding bound (1.0e-6 rad/m here).
        (
            {"length": 1e7},
            ("length=10000000.0", "tangential_fraction=1.0", "rounding bound"),
        ),
        # A tolerance that overflows: 1e10 pi / 1e-300 m is infinite.
        (
            {"length": 1e-300, "tangential_fraction": 1e10},
            ("length=1e-300", "tangential_fraction=10000000000.0", "inf"),
        ),
    ],
)
def test_length_and_fraction_are_refused_out_of_range(
    overrides, names: tuple[str, ...]
) -> None:
    # SEP 8 section 5.4 item 3 (a tolerance at or below sigma is refused) and
    # section 5.5: each refusal names the offending argument and its value.
    medium = _type_one(_N_O1, _N_O2, _N_E1, _N_E2)
    with pytest.raises(CrystalError) as error:
        unchecked(_search)(medium, **overrides)
    for name in names:
        assert name in str(error.value)


def test_curvature_at_the_noncritical_zero_matches_the_closed_form() -> None:
    # SEP 8 section 5.4, "What the helper returns": the curvature at the tangential
    # zero of the noncritical example. Delta k = (2 omega / c) (n(theta) - n_o(omega))
    # with 1 / n^2 = cos^2 / n_o^2 + sin^2 / n_e^2 at 2 omega; at pi / 2 the first
    # derivative of 1 / n^2 vanishes and its second is -2 (n_e^-2 - n_o^-2), so
    # n'' = -(n^3 / 2) (1 / n^2)'' = n_e^3 (n_e^-2 - n_o^-2), positive.
    medium = _type_one(*_TANGENCY)
    (match,) = _search(medium, interval=(np.pi / 4, 3 * np.pi / 4))
    assert match.kind == "tangential"
    expected = 2.0 * _OMEGA / C * 1.5**3 * (1.5**-2 - 1.7**-2)
    # The helper's error: 4 sigma / h^2 + h^2 |Delta k''''| / 12, with sigma about
    # 9e-7 rad/m and Delta k'''' = -8.4e6 rad/m here (closed form), is 4.4 rad/m,
    # 1.1e-6 of the curvature; the zero's offset from pi / 2 (below 1e-6 rad) adds
    # nothing at first order, as Delta k''' vanishes there. 1e-5 relative bounds it.
    assert _curvature_error(_mismatch_rounding(medium, np.pi / 2), 8.4e6) <= (
        1e-5 * expected
    )
    assert match.mismatch_curvature == pytest.approx(expected, rel=1e-5, abs=0.0)


def _closed_form_mismatch(theta: float) -> float:
    """Return the type I Delta k of `_TYPE_ONE` from the index ellipsoid, rad/m."""
    n_o1, n_o2, _, n_e2 = _TYPE_ONE
    n = (math.cos(theta) ** 2 / n_o2**2 + math.sin(theta) ** 2 / n_e2**2) ** -0.5
    return 2.0 * _OMEGA / C * (n - n_o1)


def test_curvature_at_a_crossing_matches_the_closed_form_mismatch() -> None:
    # SEP 8 section 5.4, "What the helper returns", at the type I angle of V-G6.
    # The reference is a five-point second difference of the closed-form Delta k at
    # a step of 1e-2 rad, ten times the helper's: its truncation h^4 |Delta k^(6)| / 90
    # (Delta k^(6) = 4.2e7 rad/m) is 5e-3 rad/m and its rounding, 64 / 12 roundings
    # of 2e7 rad/m over h^2, about 1e-2 rad/m.
    medium = _type_one(*_TYPE_ONE)
    (match,) = _search(medium)
    angle = _closed_form_angle(*_TYPE_ONE[:2], _TYPE_ONE[3])
    assert match.kind == "crossing"
    step = 1e-2
    values = [_closed_form_mismatch(angle + k * step) for k in (-2, -1, 0, 1, 2)]
    weights = (-1.0, 16.0, -30.0, 16.0, -1.0)
    expected = sum(w * v for w, v in zip(weights, values, strict=True)) / (
        12.0 * step**2
    )
    assert expected < 0.0  # Delta k is concave here: a sign a mutant could flip
    # The helper's error, 4 sigma / h^2 + h^2 |Delta k''''| / 12 with
    # Delta k'''' = 3.4e6 rad/m (closed form), is 4.3 rad/m, 2.9e-6 of the
    # curvature (1.47e6 rad/m); the reference's and the angle's (1e-12 rad times
    # Delta k''' = 6e6 rad/m) are far smaller. 1e-5 relative bounds the sum.
    sigma = _mismatch_rounding(medium, angle)
    assert _curvature_error(sigma, 3.4e6) <= 1e-5 * abs(expected)
    assert match.mismatch_curvature == pytest.approx(expected, rel=1e-5, abs=0.0)


def test_curvature_is_even_under_reflection_of_the_interval_about_pi_over_two() -> None:
    # SEP 8 section 5.4: in a uniaxial crystal Delta k(pi - theta) = Delta k(theta),
    # so the zero of the reflected interval lies at pi - theta with the same
    # curvature and the opposite slope. Each curvature is within 4 sigma / h^2 of
    # the exact one after the truncation, which is the same on both sides (an even
    # function's second difference is even): 8 sigma / h^2, 13.4 rad/m here, bounds
    # their difference. The angles differ by brentq's tolerance, 1e-12 rad, which
    # moves the curvature by 1e-12 |Delta k'''| = 6e-6 rad/m.
    medium = _type_one(*_TYPE_ONE)
    (match,) = _search(medium, interval=(0.2, 1.4))
    (mirror,) = _search(medium, interval=(np.pi - 1.4, np.pi - 0.2))
    assert abs(mirror.theta - (np.pi - match.theta)) <= 2.0 * _crossing_tolerance(
        medium, match
    )
    sigma = max(
        _mismatch_rounding(medium, match.theta),
        _mismatch_rounding(medium, mirror.theta),
    )
    bound = 8.0 * sigma / _CURVATURE_STEP**2
    assert abs(mirror.mismatch_curvature - match.mismatch_curvature) <= bound
    # The slope is odd. Each is within sigma / h_slope (about 0.1 rad/m, step 1e-5
    # rad) of the exact one after a truncation that is odd too: 1e-6 relative
    # (1.3 rad/m) bounds the difference, as in the type I test.
    assert mirror.mismatch_slope == pytest.approx(
        -match.mismatch_slope, rel=1e-6, abs=0.0
    )


# Branches named by polarisation (SEP 8 section 5.4, "Labels").

_POSITIVE = (1.60, 1.55, 1.62, 1.65)
"""A positive uniaxial crystal with a type I (o + o -> e) zero near 0.81 rad.

``(n_o(omega), n_o(2 omega), n_e(omega), n_e(2 omega))``: ``n_e > n_o`` at both
frequencies, so the extraordinary wave is slow (index 0) and the ordinary wave fast;
the ordinary index falls with frequency, a synthetic choice that puts the zero in
range.
"""


@pytest.mark.parametrize(
    ("indices", "integers"),
    [(_TYPE_ONE, (0, 0, 1)), (_POSITIVE, (1, 1, 0))],
    ids=["negative", "positive"],
)
def test_labels_name_the_same_process_as_root_order_in_a_uniaxial_crystal(
    indices, integers
) -> None:
    # SEP 8 section 5.4, "Labels": in a uniaxial crystal off the optic axis the
    # ordinary wave is slow in a negative crystal and fast in a positive one at every
    # angle, so the labels select the same roots as the integer triple at every angle
    # and frequency the helper evaluates. Both runs make the same solver calls and
    # select the same roots, so they agree exactly, field by field; the interval
    # keeps clear of the optic axis (theta = 0), where the two roots coincide.
    medium = _type_one(*indices)
    labels = ("ordinary", "ordinary", "extraordinary")
    by_index = _search(medium, branches=integers)
    by_label = _search(medium, branches=labels)
    assert len(by_index) == 1
    assert by_index[0].kind == "crossing"
    assert by_index[0].labels is None
    assert by_label[0].labels == labels
    assert by_label[0].branches == integers
    assert by_label == (dataclasses.replace(by_index[0], labels=labels),)


_AT_OMEGA = (1.50, 1.602, 1.70)
"""Principal indices along the plane's first axis, its normal and axis 3 at omega."""
_AT_HARMONIC = (1.55, 1.60, 1.65)
"""The same at 2 omega. The middle index is the normal's at both frequencies, so
both optic axes lie in the plane, at 0.842 rad (omega) and 0.809 rad (2 omega) from
axis 3; each index is linear in omega between the two values."""
_PLANE_LABELS = ("in_plane", "out_of_plane", "in_plane")
"""A synthetic process whose Delta k rises and falls across the plane: two zeros,
near 0.381 and 1.240 rad, on either side of both optic axes."""


def _plane_medium(plane: str):
    """Return the biaxial crystal of `_AT_OMEGA`, `_AT_HARMONIC` and its ``phi``.

    In the 1-3 plane (``phi = 0``) the plane's first axis is principal axis 1 and the
    normal axis 2; in the 2-3 plane (``phi = pi / 2``) the two are exchanged, which
    gives the same waves in the plane, through the other branch of the helper's
    principal-plane test.
    """
    first, normal, third = (
        _two_point(a, b) for a, b in zip(_AT_OMEGA, _AT_HARMONIC, strict=True)
    )
    if plane == "1-3":
        return biaxial_medium(first, normal, third), 0.0
    return biaxial_medium(normal, first, third), np.pi / 2


def _optic_axis_angle(medium, omega: float) -> float:
    """Return the polar angle of the optic axes at `omega`, rad, from optic_axes."""
    axes = optic_axes(medium.principal_permittivity(np.array(omega)))
    (angle,) = {
        float(np.arctan2(np.hypot(axis[0], axis[1]), abs(axis[2]))) for axis in axes
    }
    return angle


def _in_plane_index(indices, theta: float) -> float:
    """Return the in-plane index, ``1 / n^2 = cos^2 / n_first^2 + sin^2 / n_3^2``."""
    first, _, third = indices
    return (math.cos(theta) ** 2 / first**2 + math.sin(theta) ** 2 / third**2) ** -0.5


def _plane_mismatch(theta: float) -> float:
    """Return the closed-form Delta k of `_PLANE_LABELS`, rad/m.

    ``(2 omega / c) n_in(2 omega) - (omega / c) (n_in(omega) + n_normal(omega))``.
    """
    harmonic = _in_plane_index(_AT_HARMONIC, theta)
    fundamental = _in_plane_index(_AT_OMEGA, theta) + _AT_OMEGA[1]
    return _OMEGA / C * (2.0 * harmonic - fundamental)


def _plane_slope(theta: float) -> float:
    """Return ``d Delta k / d theta`` of `_plane_mismatch`, rad/m per rad.

    From ``1 / n^2 = cos^2 / n_1^2 + sin^2 / n_3^2``,
    ``dn / dtheta = (n^3 / 2) sin(2 theta) (n_1^-2 - n_3^-2)``.
    """

    def derivative(indices) -> float:
        n = _in_plane_index(indices, theta)
        return 0.5 * n**3 * math.sin(2 * theta) * (indices[0] ** -2 - indices[2] ** -2)

    return _OMEGA / C * (2.0 * derivative(_AT_HARMONIC) - derivative(_AT_OMEGA))


_WIDE = 1e5
"""A test tolerance, rad/m, above ``|Delta k|`` (at most 1.7e4 rad/m) near the axes.

An interval near an axis then has no zero in it and is within the tolerance
throughout, so each of its ends is an endpoint: the helper reports its slope and
group delays exactly at the end.
"""


def _at_end(medium, phi: float, branches, interval, end: int) -> PhaseMatch:
    """Return the match the helper reports at one end of `interval`."""
    matches = _search(
        medium, branches=branches, interval=interval, phi=phi, length=_length(_WIDE)
    )
    (match,) = (m for m in matches if m.theta == interval[end])
    assert match.kind == "endpoint"
    return match


@pytest.mark.parametrize("plane", ["1-3", "2-3"])
def test_labels_follow_one_process_across_an_optic_axis(plane: str) -> None:
    # SEP 8 section 5.4, "Labels": across the optic axis of the harmonic the root
    # order of its two waves swaps, so the integer triple names one process before
    # the axis and another beyond it (a kink in Delta k), while the labels name one
    # process throughout.
    medium, phi = _plane_medium(plane)
    axis = _optic_axis_angle(medium, 2.0 * _OMEGA)
    assert abs(axis - 0.809) < 1e-3  # the axis the comments describe
    # Each end 1e-4 rad from the axis, ten slope steps: the slope's centred
    # difference stays on one side of it. Sixteen samples over 1e-3 rad keep the
    # ghost steps (6.7e-5 rad) on that side too.
    offset, width = 1e-4, 1e-3
    before = (axis - offset - width, axis - offset)
    beyond = (axis + offset, axis + offset + width)
    labelled = (
        _at_end(medium, phi, _PLANE_LABELS, before, 1),
        _at_end(medium, phi, _PLANE_LABELS, beyond, 0),
    )
    # The labelled slope on each side is the closed form's at that angle. Delta k
    # is near its maximum (about 0.785 rad) here, so the slope is small, 3.7e3 rad/m
    # per rad, and the bound is absolute: the centred difference (step h = 1e-5 rad)
    # rounds by sigma / h, about 0.15 rad/m, and truncates by h^2 |Delta k'''| / 6,
    # with |Delta k'''| = 1.7e5 rad/m from a difference of the closed form (2e5
    # taken), about 3e-6 rad/m.
    step = 1e-5
    for match in labelled:
        assert match.labels == _PLANE_LABELS
        expected = _plane_slope(match.theta)
        sigma = _mismatch_rounding(medium, match.theta)
        bound = sigma / step + step**2 * 2e5 / 6.0
        assert abs(match.mismatch_slope - expected) <= bound
    # The integer triple of the labels before the axis follows the other wave of the
    # harmonic beyond it: its two slopes differ by the kink, far beyond both the
    # labelled slopes' difference (2 offset |Delta k''|) and their error.
    assert labelled[0].branches == (1, 0, 1)
    assert labelled[1].branches == (1, 0, 0)
    integer = (
        _at_end(medium, phi, (1, 0, 1), before, 1),
        _at_end(medium, phi, (1, 0, 1), beyond, 0),
    )
    assert integer[0].mismatch_slope == labelled[0].mismatch_slope
    smooth = abs(labelled[1].mismatch_slope - labelled[0].mismatch_slope)
    kink = abs(integer[1].mismatch_slope - integer[0].mismatch_slope)
    assert kink > 100.0 * smooth
    # The two zeros of the labelled process lie on either side of both optic axes:
    # the same labels, the other root of every wave.
    first, second = _search(
        medium, branches=_PLANE_LABELS, interval=(0.2, 1.4), phi=phi
    )
    for match, bracket in zip((first, second), ((0.2, axis), (axis, 1.4)), strict=True):
        assert match.kind == "crossing"
        assert match.labels == _PLANE_LABELS
        expected = brentq(_plane_mismatch, *bracket, xtol=1e-15)
        assert abs(match.theta - expected) <= _crossing_tolerance(medium, match)
    assert first.theta < axis < _optic_axis_angle(medium, _OMEGA) < second.theta
    assert (first.branches, second.branches) == ((1, 0, 1), (0, 1, 0))


@pytest.mark.parametrize("plane", ["1-3", "2-3"])
def test_group_delay_follows_the_label_where_the_index_changes_with_frequency(
    plane: str,
) -> None:
    # SEP 8 section 5.4, "Labels": at the optic axis of the fundamental the axis
    # moves with frequency, so the waves of omega swap root order between
    # omega (1 - h) and omega (1 + h); the group delay still follows each label.
    # Out of plane, (n_normal + omega dn_normal/domega) / c; in plane,
    # (n + omega dn/domega) / c with dn/domega = n^3 (cos^2 n_1' / n_1^3 + sin^2 n_3' /
    # n_3^3), from 1 / n^2 = cos^2 / n_1^2 + sin^2 / n_3^2.
    medium, phi = _plane_medium(plane)
    theta = _optic_axis_angle(medium, _OMEGA)
    # The premise, from the solver and the labels directly: the out-of-plane root
    # index differs between the two shifted frequencies. Each is decided from the
    # fields there, whose relative rounding (gamma(64) cond(V) ||K|| / gap, with
    # ||K|| / gap the condition number of one branch's field, SEP 8 section 6.1,
    # rule 4, and the gap opened by the shift) is checked to be far below 1, so the
    # polarisation, along or normal to the plane's normal, is not in doubt.
    step = 1e-5
    shifted = _OMEGA * np.array([1.0 - step, 1.0 + step])
    orientation = CrystalOrientation.from_wave_normal(theta, phi)
    table = forward_branches(
        medium.permittivity_lab(shifted, orientation),
        shifted,
        np.zeros(2),
        np.zeros(2),
        separation_margin=_SEPARATION_MARGIN,
    )
    normal_axis = 2 if plane == "1-3" else 1
    rule = label_rule(medium, orientation, plane_normal_axis=normal_axis)
    indices = root_of_label(rule, table.electric, "out_of_plane")
    assert indices[0] != indices[1]
    for omega in shifted:
        assert _field_rounding(medium, float(omega), theta, phi) < 1e-3
    match = _at_end(medium, phi, _PLANE_LABELS, (theta, theta + 1e-3), 0)
    # The slopes of the indices in omega, from the two-point models.
    slopes = [(b - a) / _OMEGA for a, b in zip(_AT_OMEGA, _AT_HARMONIC, strict=True)]
    cos2, sin2 = math.cos(theta) ** 2, math.sin(theta) ** 2

    def in_plane_group_index(omega: float) -> float:
        first, _, third = (
            a + s * (omega - _OMEGA) for a, s in zip(_AT_OMEGA, slopes, strict=True)
        )
        n = (cos2 / first**2 + sin2 / third**2) ** -0.5
        dn = n**3 * (cos2 * slopes[0] / first**3 + sin2 * slopes[2] / third**3)
        return n + omega * dn

    expected = (
        in_plane_group_index(_OMEGA) / C,
        (_AT_OMEGA[1] + _OMEGA * slopes[1]) / C,
        in_plane_group_index(2.0 * _OMEGA) / C,
    )
    # As in test_group_delay_matches_the_group_index_of_each_wave: truncation below
    # h^2 relative (the out-of-plane k is quadratic in omega and has none), rounding
    # sigma / (2 h omega k').
    for wave, omega in enumerate((_OMEGA, _OMEGA, 2.0 * _OMEGA)):
        sigma = _root_rounding(medium, omega, theta, phi)
        relative = step**2 + sigma / (step * omega * expected[wave])
        assert match.group_delay[wave] == pytest.approx(
            expected[wave], rel=relative, abs=0.0
        ), wave


def _isotropic_by_identity():
    """Return a medium whose three axes share one model: optic_class "isotropic"."""
    index = one_pole_index(1.7, 0.1)
    return biaxial_medium(index, index, index)


@pytest.mark.parametrize(
    ("build", "branches", "phi", "match"),
    [
        (_dispersive_uniaxial, ("ordinary", 0, 1), 0.0, "not a mix"),
        (_dispersive_uniaxial, (0, 0, "extraordinary"), 0.0, "not a mix"),
        (
            _biaxial_plane,
            _PLANE_LABELS,
            0.3,
            "at most 1e-12; got phi=0.3, off a principal",
        ),
        (
            _biaxial_plane,
            ("ordinary", "ordinary", "extraordinary"),
            0.0,
            "branches labels must be 'in_plane' or 'out_of_plane' for a biaxial "
            "medium, got 'ordinary'",
        ),
        (
            _dispersive_uniaxial,
            ("in_plane", "in_plane", "ordinary"),
            0.0,
            "branches labels must be 'ordinary' or 'extraordinary' for a uniaxial "
            "medium, got 'in_plane'",
        ),
        (_dispersive_uniaxial, ("ordinary", "sideways", "ordinary"), 0.0, "sideways"),
        (_isotropic_by_identity, ("ordinary",) * 3, 0.0, "birefringent"),
        (
            _dispersive_uniaxial,
            ("ordinary", "ordinary"),
            0.0,
            "branches must be three root indices or three labels, got "
            "('ordinary', 'ordinary')",
        ),
    ],
    ids=[
        "mixed",
        "mixed, label last",
        "biaxial off a principal plane",
        "uniaxial label in a biaxial crystal",
        "principal-plane label in a uniaxial crystal",
        "unknown label",
        "isotropic",
        "two labels",
    ],
)
def test_labelled_branches_refusals(build, branches, phi: float, match: str) -> None:
    # SEP 8 section 5.4, "Labels" ("off a principal plane of a biaxial crystal they
    # are refused") and section 5.5: each refusal names the offending value.
    with pytest.raises(CrystalError, match=re.escape(match)):
        unchecked(crystal_phase_matching)(
            build(),
            omega_pair=(_OMEGA, _OMEGA),
            branches=branches,
            interval=(0.2, 1.4),
            phi=phi,
            length=_length(_TANGENTIAL),
            tangential_fraction=1.0,
            n_scan=_N_SCAN,
        )
