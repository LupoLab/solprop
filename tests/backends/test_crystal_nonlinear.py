# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plane-wave crystal runs against the limits of second-order mixing (SEP 8 section 7).

The nonlinear rows V-N1 (undepleted SHG and SFG), V-N4 (depletion), V-N5 (parametric
amplification), V-N6 (cascading) and V-N7 (mixed processes) on the reference backend,
against the closed forms and coupled-wave equations of SEP 8 section 4.11
(``solprop.crystal.limits``). At the end, three end-to-end rows that run the same
route: V-E5 (energy with the source off the mask, on Cartesian grids), V-M3 (the
scalar limit) and V-M6 (the energy identity through the workspace's dispatch).

Every run is a plane wave on the nonlinear grid, with the frame on the ordinary branch
at 1030 nm, and every reference is read at the peak of Gaussian pulses (``t = 0``),
where a pulse is closest to a continuous wave. What remains of the pulse there is of
order ``a / omega^2``, ``a = 4 ln2 / fwhm^2`` the curvature of the product of two
fields: 3.7e-5 at 1030 nm for 150 fs. Each test states the further terms it corrects
for or bounds.

Two tensors, each with one process at ``q = 0`` (the optic axis in the xz plane, so
the ordinary field is ``y``):

- ``d22`` alone: ``o + o -> o``. With constant indices it is phase-matched with no
  group-velocity mismatch, so the coupled-wave equations hold per time slice.
- ``d12 = d26`` alone (Kleinman-symmetric): ``o + o -> e`` with its back-conversion
  ``e - o -> o``, mismatched by the birefringence,
  ``dk = 2 omega_1 (n(theta) - n_o) / c``.

The references are used in equal-flux form (SEP 8 sections 4.4 and 4.11): every index
1 and ``d_eff = C``, the contraction of ``d`` with the three equal-flux branch fields,
since a branch amplitude ``a`` carries the flux ``eps0 c |a|^2 / 2``. ``C`` is derived
from the medium's own numbers, never read from the tables alone: the tables' value is
asserted against it, and only its sign, the gauge's choice of each branch vector's
sign (SEP 8 section 6.3), is taken from them.
"""

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping
from typing import Literal

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from backends.crystal_cases import (
    CUTOFF_ORIENTATION,
    CUTOFF_THRESHOLDS,
    KERR_TEST_THRESHOLDS,
    TEST_THRESHOLDS,
)
from backends.crystal_runs import (
    MIXED_FIELD,
    MIXED_FWHM,
    MIXED_ORDINARY,
    CrystalCase,
    band,
    branch_signal,
    crystal_case,
    d22_medium,
    delayed_generation,
    energy,
    extraordinary_index,
    mixed_branches,
    mixed_group_delay,
    mixed_k_z,
    mixed_length,
    mixed_matching_angle,
    mixed_medium,
    mixed_mismatch_o,
    nonlinear_grid,
    peak_amplitude,
    peak_ratio,
    quasi_cw_launch,
    run_final,
    sum_launches,
)
from bounds import assert_within, fft_bound, gamma
from builders import biaxial_medium, one_pole_index, uniaxial_medium
from solprop._ownership import hold
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import (
    CrystalPass,
    crystal_energy,
    off_mask_energy,
)
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalFrame,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
)
from solprop.crystal.limits import (
    branch_coupling,
    cascading_phase_rate,
    coupled_wave_derivative,
    opa_gain_coefficient,
    shg_derivative,
    shg_undepleted_intensity,
)
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, FreeGrid, PlaneWaveGrid
from solprop.physdata.glasses import GlassIndex
from solprop.translate.crystal import degeneracy_cone

WAVELENGTH = 1030e-9
"""The fundamental's wavelength and the frame's, m."""

FRAME = CrystalFrame.branch("ordinary", wavelength=WAVELENGTH)
"""The ordinary branch's group delay at 1030 nm."""

D_ELEMENT = 2e-12
"""Every nonzero tensor element, m/V (a test value)."""

FWHM = 150e-15
"""The pulses' intensity FWHM unless a test states another, s."""


def _omega(wavelength: float) -> float:
    """The angular frequency of a vacuum wavelength, rad/s."""
    return 2.0 * math.pi * C / wavelength


OMEGA_1 = _omega(WAVELENGTH)
"""The fundamental's angular frequency, rad/s."""


def _curvature(fwhm: float) -> float:
    """``a`` of the product ``exp(-a t^2)`` of two fields of intensity FWHM `fwhm`."""
    return 4.0 * math.log(2.0) / fwhm**2


def _product_width(*fwhms: float) -> float:
    """The spectral intensity FWHM of a product of Gaussian fields, rad/s.

    A field ``exp(-2 ln2 t^2 / fwhm^2)`` per factor; the product's envelope
    ``exp(-b t^2)`` has spectral intensity ``exp(-Omega^2 / (2 b))``, FWHM
    ``2 sqrt(2 b ln2)``.
    """
    b = sum(2.0 * math.log(2.0) / fwhm**2 for fwhm in fwhms)
    return 2.0 * math.sqrt(2.0 * b * math.log(2.0))


def _type_one_medium(n_o: float, n_e: float) -> CrystalMedium:
    """``d12 = d26`` alone: ``o + o -> e`` and ``e - o -> o`` at ``q = 0``.

    ``d12`` drives ``P_1`` from ``E_2^2``, the ordinary field squared, and ``d26``
    (``d_yxy``, its Kleinman partner) drives ``P_2`` from ``E_1 E_2``, the
    back-conversion. No element couples an ordinary pair to itself.
    """
    d = np.zeros((3, 6))
    d[0, 1] = d[1, 5] = D_ELEMENT
    return uniaxial_medium(n_o, n_e, d)


def _ordinary_branch(n_o: float, n_e: float, theta: float) -> int:
    """The ordinary branch's index: the branches are ordered slow first."""
    return 0 if n_o >= extraordinary_index(n_o, n_e, theta) else 1


def _bin(case: CrystalCase, omega: float) -> int:
    """The bin nearest an angular frequency."""
    return int(np.argmin(np.abs(np.asarray(case.grid.omega) - omega)))


def _vector(case: CrystalCase, branch: int, omega: float) -> np.ndarray:
    """The equal-flux field of a branch at ``q = 0`` in the bin nearest `omega`."""
    return case.tables.field_map[0, :, branch, _bin(case, omega)]


def _vector_bound(n_o: float, n_e: float, theta: float) -> float:
    """The relative rounding bound of a branch vector and of a coupling built on it.

    Each vector is an eigenvector of the 4 x 4 Berreman matrix, flux-normalised:
    backward-stable to a few tens of roundings, counted as 32, and the coupling's
    contraction of three such vectors with ``d`` (27 terms of three factors) adds 32
    more: ``gamma(64)``. A single branch's vector is conditioned by
    ``||K|| / gap``, ``n_hi / |n_o - n(theta)|`` at ``q = 0`` in index units (92 at
    theta = 0.4 and 157 at 0.3 for indices 1.66 and 1.55). Measured: 2e-16 to 4e-16.
    """
    gap = abs(n_o - extraordinary_index(n_o, n_e, theta))
    return gamma(64) * max(1.0, max(n_o, n_e) / gap)


def _signed(magnitude: float, tabulated: float, *, bound: float) -> float:
    """The derived magnitude with the tables' sign, after checking the magnitude.

    The sign is the gauge's choice of the branch vectors' signs (SEP 8 section 6.3),
    which the medium does not fix. With constant indices the magnitudes agree to the
    rounding of the tables' eigenvector solve, `bound` (:func:`_vector_bound`).
    """
    assert abs(tabulated) == pytest.approx(magnitude, rel=bound, abs=0.0)
    return math.copysign(magnitude, tabulated)


def _assert_disjoint(
    compared: Mapping[str, tuple[float, float]],
    products: Mapping[str, tuple[float, float, str | None]],
) -> None:
    """Assert that each first-order product reaches only the band it is read in.

    `compared` maps a band's name to its ``(low, high)`` in rad/s; `products` maps a
    product's name to ``(centre, spectral FWHM, band or None)``. A product's support,
    its centre plus or minus five FWHM (where its spectral intensity is below 1e-30 of
    its peak), lies inside its own band and outside every other compared band.
    """
    for name, (centre, width, target) in products.items():
        low, high = centre - 5.0 * width, centre + 5.0 * width
        for band_name, (band_low, band_high) in compared.items():
            if band_name == target:
                assert band_low < low and high < band_high, (name, band_name)
            else:
                assert high < band_low or band_high < low, (name, band_name)


def _ode(
    derivative: Callable[..., np.ndarray],
    initial: list[complex],
    length: float,
    scale: float,
    **parameters: float | tuple[float, float, float],
) -> np.ndarray:
    """Integrate a coupled-wave system from 0 to `length` at ``rtol = 1e-12``.

    ``atol`` is 1e-12 times `scale`, the size of the smallest amplitude of interest.
    """
    solution = solve_ivp(
        lambda z, y: derivative(z, y, **parameters),
        (0.0, length),
        np.asarray(initial, dtype=complex),
        method="DOP853",
        rtol=1e-12,
        atol=1e-12 * scale,
    )
    assert solution.success
    return solution.y[:, -1]


# --- V-N1: undepleted o + o -> e SHG ----------------------------------------------

_SINC_FIELD = 1e7
"""The fundamental's equal-flux peak field in the sinc-law runs, V/m."""

_SINC_STEPS = 8
"""Steps of the sinc-law runs: at most 2.5 um, a phase of 0.55 rad of the mismatch."""

_SINC_CASES = [
    (theta, length) for theta in (0.30, 0.40) for length in (5e-6, 10e-6, 20e-6)
]
"""Optic-axis angles (rad) and lengths (m): ``|dk| L`` from 0.64 to 4.4."""

_LAUNCH_PHASE = 0.5
"""The fundamental's launch phase in the o + o -> e runs, rad. A conjugated source
spectrum is the polarisation reversed in time, which a pulse of zero phase, even in
time, would not show; with this phase it turns the harmonic's by -4 times it."""


@functools.cache
def _type_one_case(
    *, n_o: float, n_e: float, theta: float, length: float, steps: int, peak: float
) -> CrystalCase:
    """A 150 fs ordinary pulse at 1030 nm in the ``d12 = d26`` medium."""
    return crystal_case(
        PlaneWaveGrid(),
        _type_one_medium(n_o, n_e),
        CrystalOrientation.from_wave_normal(theta, 0.0),
        quasi_cw_launch(
            branch=_ordinary_branch(n_o, n_e, theta),
            wavelength=WAVELENGTH,
            fwhm=FWHM,
            peak_field=peak,
            phase=_LAUNCH_PHASE,
        ),
        frame=FRAME,
        length=length,
        steps=steps,
    )


@functools.cache
def _type_one_final(**options: float) -> np.ndarray:
    """The final state of a ``d12 = d26`` case, run once per configuration."""
    state = run_final(_type_one_case(**options))  # pyright: ignore[reportArgumentType]
    state.setflags(write=False)
    return state


_FUNDAMENTAL_BAND = (0.5 * OMEGA_1, 1.5 * OMEGA_1)
_HARMONIC_BAND = (1.5 * OMEGA_1, 2.5 * OMEGA_1)


def _shg_products(fwhm: float) -> dict[str, tuple[float, float, str | None]]:
    """The first-order products of a pulse at 1030 nm and of its harmonic."""
    two = _product_width(fwhm, fwhm)
    three = _product_width(fwhm, fwhm, fwhm)
    return {
        "second harmonic": (2.0 * OMEGA_1, two, "harmonic"),
        "back-conversion": (OMEGA_1, three, "fundamental"),
        "rectification": (0.0, two, None),
        "third harmonic": (3.0 * OMEGA_1, three, None),
    }


def _type_one_coupling(case: CrystalCase, *, n_o: float, n_e: float, theta: float):
    """``C`` of ``o + o -> e`` at ``q = 0``, derived, with the tables' sign.

    ``d12`` is ``d_{1,22}`` in the principal frame, so ``C = d12 (e_e . u_1)
    (e_o . u_2)^2`` with ``u_1``, ``u_2`` principal axes 1 and 2. The ordinary field
    is ``u_2 / sqrt(n_o)`` (``u_2 = y`` at ``phi = 0``). The extraordinary wave has
    ``D`` along ``x = u_1 cos(theta) - u_3 sin(theta)``; its field
    ``E = eps^-1 D / eps0`` has ``E . x = D / (eps0 n(theta)^2)``, and the axial
    flux ``eps0 c n(theta) (E . x)^2 / 2`` of a unit amplitude fixes
    ``E . x = 1 / sqrt(n(theta))``, so
    ``E . u_1 = D cos(theta) / (eps0 n_o^2) = n(theta)^1.5 cos(theta) / n_o^2``.
    Hence ``|C| = d12 cos(theta) n(theta)^1.5 / n_o^3``.
    """
    ordinary = _ordinary_branch(n_o, n_e, theta)
    tabulated = branch_coupling(
        case.tables.d_lab,
        e_3=_vector(case, 1 - ordinary, 2.0 * OMEGA_1),
        e_1=_vector(case, ordinary, OMEGA_1),
        e_2=_vector(case, ordinary, OMEGA_1),
    )
    n_theta = extraordinary_index(n_o, n_e, theta)
    magnitude = D_ELEMENT * math.cos(theta) * n_theta**1.5 / n_o**3
    return _signed(magnitude, tabulated, bound=_vector_bound(n_o, n_e, theta))


def _shg_reading(theta: float, length: float):
    """The undepleted sinc-law run's peak amplitudes and its derived constants."""
    n_o, n_e = 1.66, 1.55
    options = {
        "n_o": n_o,
        "n_e": n_e,
        "theta": theta,
        "length": length,
        "steps": _SINC_STEPS,
        "peak": _SINC_FIELD,
    }
    case = _type_one_case(**options)
    state = _type_one_final(**options)
    _assert_disjoint(
        {"fundamental": _FUNDAMENTAL_BAND, "harmonic": _HARMONIC_BAND},
        _shg_products(FWHM),
    )
    ordinary = _ordinary_branch(n_o, n_e, theta)
    fundamental = (ordinary, band(case.grid, *_FUNDAMENTAL_BAND))
    harmonic = (1 - ordinary, band(case.grid, *_HARMONIC_BAND))
    coupling = _type_one_coupling(case, n_o=n_o, n_e=n_e, theta=theta)
    n_theta = extraordinary_index(n_o, n_e, theta)
    mismatch = 2.0 * OMEGA_1 * (n_theta - n_o) / C
    walk_off = (n_theta - n_o) / C
    return case, state, fundamental, harmonic, coupling, mismatch, walk_off


def _walk_off_factor(*, mismatch: float, walk_off: float, length: float) -> complex:
    """The pulse's factor on the undepleted harmonic at the peak, against the CW law.

    The harmonic bin ``2 omega_1 + Omega`` made at ``L - s`` gains
    ``exp(i (dk + nu Omega) s)`` before the exit, ``nu`` the group-delay mismatch per
    length (here ``(n(theta) - n_o) / c`` with constant indices), and its source
    carries its own frequency, ``(2 omega_1 + Omega) / (2 omega_1)`` times the law's.
    In time (``Omega -> i d/dt`` for ``exp(-i omega t)``) the first shifts the source
    ``exp(-a t^2)`` to ``t - nu s`` and the second adds ``i / (2 omega_1) d/dt``; at
    ``t = 0`` the harmonic is the continuous-wave one times
    ``F = int_0^L (1 + i a nu s / omega_1) exp(-a nu^2 s^2) exp(i dk s) ds
    / int_0^L exp(i dk s) ds``, exact at first order in the conversion.
    """
    curvature = _curvature(FWHM)

    def integrand(s: float) -> complex:
        return (
            (1.0 + 1j * curvature * walk_off * s / OMEGA_1)
            * math.exp(-curvature * walk_off**2 * s**2)
            * complex(math.cos(mismatch * s), math.sin(mismatch * s))
        )

    plain = _complex_integral(
        lambda s: complex(math.cos(mismatch * s), math.sin(mismatch * s)), length
    )
    return _complex_integral(integrand, length) / plain


@pytest.mark.parametrize(("theta", "length"), _SINC_CASES)
def test_undepleted_shg_follows_the_sinc_law(theta, length):
    # V-N1 (SEP 8 section 4.11): the harmonic intensity at the fundamental's peak is
    # the sinc^2 law in equal-flux form, with dk from the medium's indices. Six runs,
    # |dk| L from 0.64 to 4.4: the shape of sinc^2 tests |dk|; the scale tests the
    # factor 2 between d and chi2 and SHG's single ordering (each a factor 4 in I_2),
    # and d itself (a relative error e in d is 2e in I_2).
    case, state, fundamental, harmonic, coupling, mismatch, walk_off = _shg_reading(
        theta, length
    )
    first = peak_amplitude(state, case, branch=fundamental[0], band=fundamental[1])
    second = peak_amplitude(state, case, branch=harmonic[0], band=harmonic[1])
    intensity_1 = 0.5 * EPS0 * C * abs(first) ** 2
    intensity_2 = 0.5 * EPS0 * C * abs(second) ** 2
    law = shg_undepleted_intensity(
        omega_1=OMEGA_1,
        n_1=1.0,
        n_2=1.0,
        d_eff=coupling,
        intensity_1=intensity_1,
        length=length,
        mismatch=mismatch,
    )
    # The pulse's correction (_walk_off_factor): -1.8e-4 at theta = 0.4 and 20 um,
    # the group-delay walk-off (-8e-5) and its product with the source's own
    # frequency (-1e-4); -3.8e-6 at theta = 0.3 and 5 um.
    factor = _walk_off_factor(mismatch=mismatch, walk_off=walk_off, length=length)
    # Envelope: the depletion and back-conversion terms are of relative order
    # (Gamma L)^2 <= 1.2e-6, Gamma = omega_1 |C| peak / c = 52 to 54 1/m; 1e-5 is
    # eight times that (measured residual at most 9.4e-7, at theta = 0.4 and 20 um).
    assert intensity_2 == pytest.approx(law * abs(factor) ** 2, rel=1e-5, abs=0.0)


@pytest.mark.parametrize(("theta", "length"), _SINC_CASES)
def test_shg_phase_is_i_times_the_coupling(theta, length):
    # V-N1, the convention (SEP 8 sections 4.4 and 4.11): in the ordinary branch's
    # frame the harmonic leaves with its own linear phase dk L, so
    # arg(A_2 / A_1^2) = arg(i C) + dk L / 2 for optics-convention amplitudes. dk is
    # negative here (n(theta) < n_o), dk L / 2 from -0.32 to -2.2 rad: a wrong sign
    # of the operator on the harmonic's branch is wrong by |dk L|, a wrong sign of
    # the prefactor by pi, and a conjugated source spectrum (the polarisation
    # reversed in time) by -4 times the launch phase, 2 rad.
    case, state, fundamental, harmonic, coupling, mismatch, walk_off = _shg_reading(
        theta, length
    )
    ratio = peak_ratio(state, case, numerator=harmonic, denominator=fundamental)
    factor = _walk_off_factor(mismatch=mismatch, walk_off=walk_off, length=length)
    expected = (
        1j
        * coupling
        * complex(math.cos(mismatch * length / 2.0), math.sin(mismatch * length / 2.0))
    )
    # The pulse's factor turns the phase by up to 6.9e-5 rad (theta = 0.4, 20 um).
    error = np.angle(ratio / factor / expected)
    # Envelope: the depletion's phase is of order (Gamma L)^2 <= 1.2e-6 rad; the
    # measured residual is at most 7.2e-7 rad.
    assert abs(error) < 1e-5


# --- V-N1: cross-component products, d14 = d25 = d36 -----------------------------

_TYPE_TWO_LENGTH = 10e-6
_TYPE_TWO_THETA = 0.4
_EXTRAORDINARY = 1
"""The extraordinary branch's index for indices 1.66 and 1.55 (the fast one)."""


def _type_two_medium() -> CrystalMedium:
    """``d14 = d25 = d36`` alone (``d_xyz`` and its Kleinman partners), 1.66 / 1.55.

    Every product it makes multiplies two different components: ``P_1`` and ``P_3``
    take ``2 E_2 E_3`` and ``2 E_1 E_2`` (o + e -> e), ``P_2`` takes ``2 E_1 E_3``
    (e + e -> o). No ordinary pair couples to itself.
    """
    d = np.zeros((3, 6))
    d[0, 3] = d[1, 4] = d[2, 5] = D_ELEMENT
    return uniaxial_medium(1.66, 1.55, d)


def _type_two_coupling_magnitude() -> float:
    """``|C|`` of o + e -> e and of e + e -> o at ``q = 0``, both the same.

    With ``d_123`` in all six orders and the ordinary field ``u_2 / sqrt(n_o)``, the
    contraction is ``2 d (E_e . u_1)(E_e . u_3) / sqrt(n_o)`` for either process
    (the harmonic's extraordinary vector equals the fundamental's: constant indices).
    ``E_e . u_1 = n(theta)^1.5 cos(theta) / n_o^2`` (see :func:`_type_one_coupling`)
    and ``E_e . u_3 = -D sin(theta) / (eps0 n_e^2) = -n(theta)^1.5 sin(theta) /
    n_e^2``, so ``|C| = d n(theta)^3 sin(2 theta) / (n_o^2.5 n_e^2)``: 7.44e-13 m/V.
    The factor 2 is the doubled cross-component product.
    """
    n_theta = extraordinary_index(1.66, 1.55, _TYPE_TWO_THETA)
    return (
        D_ELEMENT * n_theta**3 * math.sin(2.0 * _TYPE_TWO_THETA) / (1.66**2.5 * 1.55**2)
    )


@functools.cache
def _type_two_run(
    *, frame_label: Literal["ordinary", "extraordinary"]
) -> tuple[CrystalCase, np.ndarray]:
    """150 fs pulses at 1030 nm, 1e7 V/m, over 10 um on 8 steps.

    In the ordinary frame both branches are launched (phases 0.5 and -0.3 rad); in
    the extraordinary frame only the extraordinary pulse (phase 0.5 rad).
    """
    launches = [
        quasi_cw_launch(
            branch=_EXTRAORDINARY,
            wavelength=WAVELENGTH,
            fwhm=FWHM,
            peak_field=_SINC_FIELD,
            phase=-0.3 if frame_label == "ordinary" else _LAUNCH_PHASE,
        )
    ]
    if frame_label == "ordinary":
        launches.append(
            quasi_cw_launch(
                branch=1 - _EXTRAORDINARY,
                wavelength=WAVELENGTH,
                fwhm=FWHM,
                peak_field=_SINC_FIELD,
                phase=_LAUNCH_PHASE,
            )
        )
    case = crystal_case(
        PlaneWaveGrid(),
        _type_two_medium(),
        CrystalOrientation.from_wave_normal(_TYPE_TWO_THETA, 0.0),
        sum_launches(*launches),
        frame=CrystalFrame.branch(frame_label, wavelength=WAVELENGTH),
        length=_TYPE_TWO_LENGTH,
        steps=_SINC_STEPS,
    )
    state = run_final(case)
    state.setflags(write=False)
    return case, state


def _complex_integral(function: Callable[[float], complex], length: float) -> complex:
    """``int_0^length function(s) ds`` by adaptive quadrature, parts separately."""
    real = quad(lambda s: function(s).real, 0.0, length, epsabs=0.0, epsrel=1e-13)
    imag = quad(lambda s: function(s).imag, 0.0, length, epsabs=0.0, epsrel=1e-13)
    return complex(real[0], imag[0])


def test_type_two_sum_frequency():
    # V-N1, sum frequency of two branches (SEP 8 section 4.11): o + e -> e at 2
    # omega_1 through d14 = d25 = d36, whose every product is a cross-component one
    # (Voigt columns 4 to 6). The ordinary and the extraordinary pulse are distinct
    # waves, so the three-wave equations hold with their full coefficient, and
    # dk = k_e(2 omega_1) - k_o - k_e = omega_1 (n(theta) - n_o) / c = -1.1e5 1/m
    # (dk L = -1.1). A cross product not doubled halves C (a factor 4 in |A_3|^2).
    case, state = _type_two_run(frame_label="ordinary")
    ordinary = 1 - _EXTRAORDINARY
    # The harmonic band holds o + e -> e on the extraordinary branch and e + e -> o
    # on the ordinary one: the branches keep them apart. Rectification and the
    # third harmonic stay outside both bands.
    _assert_disjoint(
        {"fundamental": _FUNDAMENTAL_BAND, "harmonic": _HARMONIC_BAND},
        _shg_products(FWHM),
    )
    n_o, n_e, theta = 1.66, 1.55, _TYPE_TWO_THETA
    tabulated = branch_coupling(
        case.tables.d_lab,
        e_3=_vector(case, _EXTRAORDINARY, 2.0 * OMEGA_1),
        e_1=_vector(case, ordinary, OMEGA_1),
        e_2=_vector(case, _EXTRAORDINARY, OMEGA_1),
    )
    coupling = _signed(
        _type_two_coupling_magnitude(),
        tabulated,
        bound=_vector_bound(n_o, n_e, theta),
    )
    n_theta = extraordinary_index(n_o, n_e, theta)
    mismatch = OMEGA_1 * (n_theta - n_o) / C
    walk_off = (n_theta - n_o) / C
    fundamental = band(case.grid, *_FUNDAMENTAL_BAND)
    first = peak_amplitude(state, case, branch=ordinary, band=fundamental)
    second = peak_amplitude(state, case, branch=_EXTRAORDINARY, band=fundamental)
    third = peak_amplitude(
        state, case, branch=_EXTRAORDINARY, band=band(case.grid, *_HARMONIC_BAND)
    )
    solution = _ode(
        coupled_wave_derivative,
        [_SINC_FIELD * np.exp(1j * _LAUNCH_PHASE), _SINC_FIELD * np.exp(-0.3j), 0.0],
        _TYPE_TWO_LENGTH,
        _SINC_FIELD,
        omegas=(OMEGA_1, OMEGA_1, 2.0 * OMEGA_1),
        indices=(1.0, 1.0, 1.0),
        d_eff=coupling,
        mismatch=mismatch,
    )
    # In the ordinary frame the harmonic and the extraordinary input carry linear
    # phases (k_e(2 omega_1) - 2 omega_1 n_o / c) L and (k_e - omega_1 n_o / c) L:
    # their ratio is exp(i dk L).
    continuous = (
        solution[2]
        / (solution[0] * solution[1])
        * np.exp(1j * mismatch * _TYPE_TWO_LENGTH)
    )
    # The pulse's factor at the peak, derived as for _walk_off_factor: the harmonic
    # and the extraordinary input both lag the frame by nu per length, so at t = 0
    # the extraordinary input enters as its own exit value, which the measured A_2
    # divides out, and the ordinary one as a_o(-nu s) with s from the exit; the bin
    # frequency adds i / (2 omega_1) d/dt of the product. With b = 2 ln2 / fwhm^2:
    # F = int_0^L (1 + i b nu (s + L) / omega_1) exp(-b nu^2 s^2) exp(i dk s) ds
    #     / int_0^L exp(i dk s) ds, -9.4e-6 in magnitude here.
    b = 2.0 * math.log(2.0) / FWHM**2
    length = _TYPE_TWO_LENGTH

    def phase_factor(s: float) -> complex:
        return complex(math.cos(mismatch * s), math.sin(mismatch * s))

    factor = _complex_integral(
        lambda s: (
            (1.0 + 1j * b * walk_off * (s + length) / OMEGA_1)
            * math.exp(-b * walk_off**2 * s**2)
            * phase_factor(s)
        ),
        length,
    ) / _complex_integral(phase_factor, length)
    measured = third / (first * second)
    # Envelope: depletion and back-conversion, (Gamma L)^2 = 8.2e-7 with
    # Gamma = 2 omega_1 |C| peak / c = 91 1/m; 1e-5 is twelve times that (measured
    # 4.6e-8 in magnitude and 3.7e-8 rad in phase, -9.4e-6 and -2.9e-5 rad without
    # the pulse's factor).
    assert abs(measured) == pytest.approx(abs(continuous * factor), rel=1e-5, abs=0.0)
    assert abs(np.angle(measured / (continuous * factor))) < 1e-5


def test_shg_with_positive_mismatch():
    # V-N1 with dk > 0 (SEP 8 section 4.11): e + e -> o through d25, a cross-component
    # product 2 E_1 E_3 of the extraordinary field, with the frame on the
    # extraordinary branch: dk = 2 omega_1 (n_o - n(theta)) / c = +2.2e5 1/m
    # (dk L = +2.2), the opposite sign to the o + o -> e cases. The sinc^2 law and
    # arg(A_2 / A_1^2) = arg(i C) + dk L / 2, with the harmonic now walking off by
    # (n_o - n(theta)) / c per length.
    case, state = _type_two_run(frame_label="extraordinary")
    ordinary = 1 - _EXTRAORDINARY
    _assert_disjoint(
        {"fundamental": _FUNDAMENTAL_BAND, "harmonic": _HARMONIC_BAND},
        _shg_products(FWHM),
    )
    n_o, n_e, theta = 1.66, 1.55, _TYPE_TWO_THETA
    tabulated = branch_coupling(
        case.tables.d_lab,
        e_3=_vector(case, ordinary, 2.0 * OMEGA_1),
        e_1=_vector(case, _EXTRAORDINARY, OMEGA_1),
        e_2=_vector(case, _EXTRAORDINARY, OMEGA_1),
    )
    coupling = _signed(
        _type_two_coupling_magnitude(),
        tabulated,
        bound=_vector_bound(n_o, n_e, theta),
    )
    n_theta = extraordinary_index(n_o, n_e, theta)
    mismatch = 2.0 * OMEGA_1 * (n_o - n_theta) / C
    assert mismatch > 0.0
    fundamental = (_EXTRAORDINARY, band(case.grid, *_FUNDAMENTAL_BAND))
    harmonic = (ordinary, band(case.grid, *_HARMONIC_BAND))
    first = peak_amplitude(state, case, branch=fundamental[0], band=fundamental[1])
    second = peak_amplitude(state, case, branch=harmonic[0], band=harmonic[1])
    law = shg_undepleted_intensity(
        omega_1=OMEGA_1,
        n_1=1.0,
        n_2=1.0,
        d_eff=coupling,
        intensity_1=0.5 * EPS0 * C * abs(first) ** 2,
        length=_TYPE_TWO_LENGTH,
        mismatch=mismatch,
    )
    factor = _walk_off_factor(
        mismatch=mismatch, walk_off=(n_o - n_theta) / C, length=_TYPE_TWO_LENGTH
    )
    # The pulse's factor: -4.5e-5 in |A_2|^2 and 1.1e-5 rad. Envelope as for the
    # o + o -> e sinc law, (Gamma L)^2 = 2.1e-7 with Gamma = omega_1 |C| peak / c =
    # 45 1/m (measured 1.2e-7 and 1.2e-7 rad).
    assert 0.5 * EPS0 * C * abs(second) ** 2 == pytest.approx(
        law * abs(factor) ** 2, rel=1e-5, abs=0.0
    )
    expected = (
        1j
        * coupling
        * complex(
            math.cos(mismatch * _TYPE_TWO_LENGTH / 2.0),
            math.sin(mismatch * _TYPE_TWO_LENGTH / 2.0),
        )
    )
    ratio = peak_ratio(state, case, numerator=harmonic, denominator=fundamental)
    assert abs(np.angle(ratio / factor / expected)) < 1e-5


# --- V-N1: undepleted o + o -> o SFG ----------------------------------------------

_SFG_FWHM = 300e-15
_SFG_LENGTH = 20e-6
_SFG_FIELD = 1e7
_SFG_PHASES = (0.3, -0.6)
"""Launch phases of the 1030 nm and 1550 nm pulses, rad: generic, so that a
conjugated source shows in the sum's phase."""
_SIGNAL_WAVELENGTH = 1550e-9


@functools.cache
def _sfg_run() -> tuple[CrystalCase, np.ndarray]:
    """1030 nm and 1550 nm pulses of 300 fs at 1e7 V/m over 20 um, 8 steps."""
    case = crystal_case(
        PlaneWaveGrid(),
        d22_medium(),
        CrystalOrientation.from_wave_normal(0.4, 0.0),
        sum_launches(
            quasi_cw_launch(
                branch=0,
                wavelength=WAVELENGTH,
                fwhm=_SFG_FWHM,
                peak_field=_SFG_FIELD,
                phase=_SFG_PHASES[0],
            ),
            quasi_cw_launch(
                branch=0,
                wavelength=_SIGNAL_WAVELENGTH,
                fwhm=_SFG_FWHM,
                peak_field=_SFG_FIELD,
                phase=_SFG_PHASES[1],
            ),
        ),
        frame=FRAME,
        length=_SFG_LENGTH,
        steps=8,
        grid=nonlinear_grid(_SFG_LENGTH, 2e-12),
    )
    state = run_final(case)
    state.setflags(write=False)
    return case, state


def test_undepleted_sfg():
    # V-N1, sum frequency (SEP 8 section 4.11): o + o -> o in the dispersionless d22
    # medium, phase-matched with no group-velocity mismatch, so the three-wave
    # equations hold per time slice. The sum's amplitude at the peak, as
    # A_3 / (A_1 A_2), against them in equal-flux form. It shows that the sum's
    # coefficient is the full one of the three-wave equations, twice SHG's: the two
    # orderings of A_1 A_2 in the squared total field (an SHG-like half would halve
    # A_3), and a conjugated input turns its phase. All three fields are y, so it
    # does not test the doubling of a cross-component product (Voigt columns 4 to 6):
    # test_type_two_sum_frequency does.
    case, state = _sfg_run()
    omega_2 = _omega(_SIGNAL_WAVELENGTH)
    omega_3 = OMEGA_1 + omega_2
    bands = {
        "1030 nm": (_omega(1120e-9), _omega(950e-9)),
        "1550 nm": (_omega(1750e-9), _omega(1400e-9)),
        "sum": (_omega(650e-9), _omega(590e-9)),
    }
    one = _product_width(_SFG_FWHM)
    two = _product_width(_SFG_FWHM, _SFG_FWHM)
    # Both pulses are inputs too, the difference frequency (3070 nm) is in the active
    # band, and in a dispersionless medium every product is phase-matched.
    _assert_disjoint(
        bands,
        {
            "1030 nm pulse": (OMEGA_1, one, "1030 nm"),
            "1550 nm pulse": (omega_2, one, "1550 nm"),
            "sum": (omega_3, two, "sum"),
            "difference": (OMEGA_1 - omega_2, two, None),
            "harmonic of 1030 nm": (2.0 * OMEGA_1, two, None),
            "harmonic of 1550 nm": (2.0 * omega_2, two, None),
            "rectification": (0.0, two, None),
        },
    )
    # Three ordinary fields y / sqrt(n_o): C = d22 / n_o^1.5.
    tabulated = branch_coupling(
        case.tables.d_lab,
        e_3=_vector(case, 0, omega_3),
        e_1=_vector(case, 0, OMEGA_1),
        e_2=_vector(case, 0, omega_2),
    )
    coupling = _signed(
        D_ELEMENT / 1.66**1.5, tabulated, bound=_vector_bound(1.66, 1.55, 0.4)
    )
    amplitudes = [
        peak_amplitude(state, case, branch=0, band=band(case.grid, *bands[name]))
        for name in ("1030 nm", "1550 nm", "sum")
    ]
    measured = amplitudes[2] / (amplitudes[0] * amplitudes[1])
    solution = _ode(
        coupled_wave_derivative,
        [_SFG_FIELD * np.exp(1j * phase) for phase in _SFG_PHASES] + [0.0],
        _SFG_LENGTH,
        _SFG_FIELD,
        omegas=(OMEGA_1, omega_2, omega_3),
        indices=(1.0, 1.0, 1.0),
        d_eff=coupling,
        mismatch=0.0,
    )
    expected = solution[2] / (solution[0] * solution[1])
    # Envelope: the other products (the two harmonics and the difference) reach the
    # compared amplitudes at second order, (Gamma L)^2 = 3.6e-6 with
    # Gamma = omega_3 C peak / c = 94 1/m; the pulse adds nothing at first order at a
    # symmetric peak without walk-off. 1e-5 is three times that bound (measured
    # -4.5e-7 in magnitude and 1.1e-10 rad in phase).
    assert abs(measured) == pytest.approx(abs(expected), rel=1e-5, abs=0.0)
    assert abs(np.angle(measured / expected)) < 1e-5


# --- V-N4: depletion --------------------------------------------------------------

_DEPLETION_LENGTH = 1e-4
_DEPLETION_COUPLING = D_ELEMENT / 1.66**1.5
_DEPLETION_FIELD = C / (OMEGA_1 * _DEPLETION_COUPLING * _DEPLETION_LENGTH)
"""The peak field of Gamma L = 1, Gamma = omega_1 C E_0 / c: 1.75e9 V/m."""


@functools.cache
def _depletion_run() -> tuple[CrystalCase, np.ndarray]:
    """A 150 fs pulse at 1030 nm in the d22 medium, Gamma L = 1 over 100 um."""
    case = crystal_case(
        PlaneWaveGrid(),
        d22_medium(),
        CrystalOrientation.from_wave_normal(0.4, 0.0),
        quasi_cw_launch(
            branch=0,
            wavelength=WAVELENGTH,
            fwhm=FWHM,
            peak_field=_DEPLETION_FIELD,
        ),
        frame=FRAME,
        length=_DEPLETION_LENGTH,
        steps=64,
    )
    state = run_final(case)
    state.setflags(write=False)
    return case, state


def test_shg_depletion_against_the_ode():
    # V-N4 (SEP 8 section 4.11): phase-matched SHG at Gamma L = 1 (58 % converted at
    # the peak) against the two-wave equations integrated at rtol = 1e-12, in
    # equal-flux form. The fundamental's equation holds the back-conversion, with
    # both orderings of A_2 A_1^*: a wrong factor there changes the depleted
    # amplitudes at first order.
    case, state = _depletion_run()
    _assert_disjoint(
        {"fundamental": _FUNDAMENTAL_BAND, "harmonic": _HARMONIC_BAND},
        _shg_products(FWHM),
    )
    tabulated = branch_coupling(
        case.tables.d_lab,
        e_3=_vector(case, 0, 2.0 * OMEGA_1),
        e_1=_vector(case, 0, OMEGA_1),
        e_2=_vector(case, 0, OMEGA_1),
    )
    coupling = _signed(
        _DEPLETION_COUPLING, tabulated, bound=_vector_bound(1.66, 1.55, 0.4)
    )
    first = peak_amplitude(
        state, case, branch=0, band=band(case.grid, *_FUNDAMENTAL_BAND)
    )
    second = peak_amplitude(
        state, case, branch=0, band=band(case.grid, *_HARMONIC_BAND)
    )
    expected = _ode(
        shg_derivative,
        [_DEPLETION_FIELD, 0.0],
        _DEPLETION_LENGTH,
        _DEPLETION_FIELD,
        omega_1=OMEGA_1,
        n_1=1.0,
        n_2=1.0,
        d_eff=coupling,
        mismatch=0.0,
    )
    # Envelope: the pulse's term at the peak, a / omega_1^2 = 3.7e-5 (the source of
    # each bin carries its own frequency, which moves energy between time slices);
    # the fixed steps add below 1e-13 (64 against 128). Measured 1.4e-5 (A_1) and
    # 2.7e-5 (A_2); 1e-4 is about three times the estimate.
    assert abs(first / expected[0] - 1.0) < 1e-4
    assert abs(second / expected[1] - 1.0) < 1e-4
    # Manley-Rowe at the peak: |A_1|^2 + |A_2|^2 (equal flux, one branch) holds to
    # the same pulse term (measured -4.3e-5). It follows from the two assertions
    # above and is stated for reading; it is well posed per time slice only because
    # this case has no group-velocity mismatch. The tight invariant is the pulse
    # energy below.
    invariant = (abs(first) ** 2 + abs(second) ** 2) / _DEPLETION_FIELD**2
    assert invariant == pytest.approx(1.0, rel=1e-4, abs=0.0)
    # Over the whole pulse the energy is conserved: the third harmonic and the
    # rectification, outside the active band, are never populated, so nothing flows
    # to them. Measured 4.4e-13 over 64 steps; 1e-11 holds the stepper's truncation.
    launch = case.translation.problem.initial.field0
    assert energy(state, case) == pytest.approx(
        energy(launch, case), rel=1e-11, abs=0.0
    )


# --- V-N5: parametric amplification -----------------------------------------------

_OPA_FWHM = 400e-15
_OPA_LENGTH = 5e-6
"""Short enough that the one-pole medium's mismatch, 4.1e5 1/m, leaves gain."""

_OPA_GAIN_LENGTH = 1.5
"""Gamma L of the phase-matched run: the pump field follows from it."""

_PUMP_PHASE = 0.7
_SIGNAL_PHASE = -0.4
"""Launch phases, rad: generic, so that a conjugation shows in the idler's phase."""

_PUMP_WAVELENGTH = WAVELENGTH / 2.0
_OPA_SIGNAL_WAVELENGTH = 800e-9

_OPA_BANDS = {
    "pump": (_omega(560e-9), _omega(470e-9)),
    "signal": (_omega(900e-9), _omega(720e-9)),
    "idler": (_omega(1700e-9), _omega(1250e-9)),
}


def _one_pole() -> GlassIndex:
    """The dispersive ordinary index of the mismatched run."""
    return one_pole_index(1.7, 0.15)


def _one_pole_n(omega: float) -> float:
    """The one-pole index at an angular frequency, from the medium's own model."""
    return float(np.real(_one_pole().index(np.array([omega]))[0]))


def _opa_frequencies() -> tuple[float, float, float]:
    """``(omega_s, omega_i, omega_p)``, rad/s, ``omega_i = omega_p - omega_s``."""
    omega_p = _omega(_PUMP_WAVELENGTH)
    omega_s = _omega(_OPA_SIGNAL_WAVELENGTH)
    return omega_s, omega_p - omega_s, omega_p


def _opa_pump_field() -> float:
    """The pump's peak field of Gamma L = 1.5 in the constant-index medium, V/m.

    ``Gamma^2 = omega_s omega_i C^2 |a_p|^2 / c^2`` in equal-flux form, with
    ``C = d22 / n_o^1.5``: 5.5e10 V/m.
    """
    omega_s, omega_i, _ = _opa_frequencies()
    coupling = D_ELEMENT / 1.66**1.5
    return (
        _OPA_GAIN_LENGTH / _OPA_LENGTH * C / (math.sqrt(omega_s * omega_i) * coupling)
    )


@functools.cache
def _opa_run(*, dispersive: bool) -> tuple[CrystalCase, np.ndarray]:
    """A 515 nm pump and an 800 nm seed of 1e-4 of its field, 400 fs, 64 steps."""
    pump = _opa_pump_field()
    medium = d22_medium(_one_pole() if dispersive else 1.66)
    case = crystal_case(
        PlaneWaveGrid(),
        medium,
        CrystalOrientation.from_wave_normal(0.4, 0.0),
        sum_launches(
            quasi_cw_launch(
                branch=0,
                wavelength=_PUMP_WAVELENGTH,
                fwhm=_OPA_FWHM,
                peak_field=pump,
                phase=_PUMP_PHASE,
            ),
            quasi_cw_launch(
                branch=0,
                wavelength=_OPA_SIGNAL_WAVELENGTH,
                fwhm=_OPA_FWHM,
                peak_field=1e-4 * pump,
                phase=_SIGNAL_PHASE,
            ),
        ),
        frame=FRAME,
        length=_OPA_LENGTH,
        steps=64,
        grid=nonlinear_grid(_OPA_LENGTH, 2e-12),
    )
    state = run_final(case)
    state.setflags(write=False)
    return case, state


def _opa_reading(*, dispersive: bool):
    """The OPA run's peak amplitudes, its derived coupling and mismatch."""
    case, state = _opa_run(dispersive=dispersive)
    omega_s, omega_i, omega_p = _opa_frequencies()
    width = _product_width(_OPA_FWHM, _OPA_FWHM)
    # The pump's and the seed's own harmonics and their sum fall outside the active
    # band (409 nm and up); their difference is the idler.
    _assert_disjoint(
        _OPA_BANDS,
        {
            "pump": (omega_p, _product_width(_OPA_FWHM), "pump"),
            "signal": (omega_s, _product_width(_OPA_FWHM), "signal"),
            "idler": (omega_i, width, "idler"),
            "pump harmonic": (2.0 * omega_p, width, None),
            "signal harmonic": (2.0 * omega_s, width, None),
            "sum": (omega_p + omega_s, width, None),
            "rectification": (0.0, width, None),
        },
    )
    if dispersive:
        n_s, n_i, n_p = (_one_pole_n(omega) for omega in (omega_s, omega_i, omega_p))
        mismatch = (n_p * omega_p - n_s * omega_s - n_i * omega_i) / C
    else:
        n_s = n_i = n_p = 1.66
        mismatch = 0.0
    # Three ordinary fields y / sqrt(n): C = d22 / sqrt(n_p n_s n_i).
    magnitude = D_ELEMENT / math.sqrt(n_p * n_s * n_i)
    tabulated = branch_coupling(
        case.tables.d_lab,
        e_3=_vector(case, 0, omega_p),
        e_1=_vector(case, 0, omega_s),
        e_2=_vector(case, 0, omega_i),
    )
    # The tables are read at the bins nearest the centre frequencies, up to half a
    # bin (1.6e12 rad/s) off: with dispersion C moves by 7e-6 there.
    assert abs(tabulated) == pytest.approx(magnitude, rel=1e-4, abs=0.0)
    coupling = math.copysign(magnitude, tabulated)
    amplitudes = {
        name: peak_amplitude(state, case, branch=0, band=band(case.grid, *limits))
        for name, limits in _OPA_BANDS.items()
    }
    return amplitudes, coupling, mismatch


@pytest.mark.parametrize("dispersive", [False, True])
def test_opa_gain_with_and_without_mismatch(dispersive):
    # V-N5 (SEP 8 section 4.11): the seeded signal's intensity gain at the peak
    # against the analytic gain 1 + (Gamma^2 / g^2) sinh^2(g L), cosh^2(g L) at
    # dk = 0, in equal-flux form. The gain tests the difference-frequency drive of the
    # idler (A_p A_s^*) and the idler's of the signal (A_p A_i^*): a conjugation in
    # either gives no gain.
    omega_s, omega_i, _ = _opa_frequencies()
    pump = _opa_pump_field()
    amplitudes, coupling, mismatch = _opa_reading(dispersive=dispersive)
    g = opa_gain_coefficient(
        omega_s=omega_s,
        omega_i=omega_i,
        n_s=1.0,
        n_i=1.0,
        d_eff=coupling,
        pump_amplitude=pump,
        mismatch=mismatch,
    )
    gamma_squared = omega_s * omega_i * coupling**2 * pump**2 / C**2
    expected = 1.0 + gamma_squared * (np.sinh(g * _OPA_LENGTH) / g).real ** 2
    gain = abs(amplitudes["signal"]) ** 2 / (1e-4 * pump) ** 2
    if dispersive:
        # The one-pole index's dk = 4.05e5 1/m against Gamma = 3e5 1/m: g L = 1.09,
        # so the gain (4.26) is well below cosh^2(1.5) = 5.53.
        assert 4e5 < mismatch < 4.1e5
        # Envelope: the pulse term a / omega_i^2 = 1e-5 times the gain's
        # sensitivity, and the group-delay mismatch (0.7 fs over 5 um against
        # 400 fs). Measured -3.4e-5 (1.8 times more at 300 fs: the pulse term's
        # 1 / fwhm^2); 5e-4 is fifteen times that.
        assert gain == pytest.approx(expected, rel=5e-4, abs=0.0)
    else:
        assert expected == pytest.approx(math.cosh(1.5) ** 2, rel=1e-12, abs=0.0)
        # Envelope: the pulse term a / omega_i^2 = 1e-5 (measured -1.3e-5).
        assert gain == pytest.approx(expected, rel=1e-4, abs=0.0)


def test_opa_idler_phase():
    # V-N5, the idler's phase (SEP 8 section 4.11): A_i' = i (omega_i / c) C A_p A_s^*
    # with the signal's phase held, so arg A_i = arg A_p - arg A_s + arg(i C) in the
    # phase-matched run, whose linear phases are zero in the ordinary frame. With
    # launch phases 0.7 and -0.4 rad, a conjugated source gives -arg A_p + arg A_s
    # - arg(i C), wrong by 2.2 rad or more. (With mismatch the right side gains
    # -dk L and the gain's own phase, so that run is not used here.)
    amplitudes, coupling, _ = _opa_reading(dispersive=False)
    expected = (
        np.angle(amplitudes["pump"]) - np.angle(amplitudes["signal"])
    ) + np.angle(1j * coupling)
    error = np.angle(amplitudes["idler"] * np.exp(-1j * expected))
    # Envelope: the pulse term, of order a / omega_i^2 = 1e-5 rad (measured 4.3e-6).
    assert abs(error) < 1e-4


# --- V-N5: degenerate, phase-sensitive amplification ------------------------------

_DEGENERATE_LENGTH = 1e-4
_DEGENERATE_GAIN_LENGTH = 1.0
"""Gamma L of the degenerate runs, Gamma = omega_1 |C| |A_p| / c."""

_DEGENERATE_PUMP = (
    _DEGENERATE_GAIN_LENGTH * C / (OMEGA_1 * _DEPLETION_COUPLING * _DEGENERATE_LENGTH)
)
_DEGENERATE_PUMP_PHASE = 0.3


def _degenerate_seed_phase(quadrature: int) -> float:
    """The seed phase the two-wave equations amplify (+1) or de-amplify (-1).

    ``|A_1|' = (omega_1 / c) Re(i C A_2 A_1^{*2}) / |A_1|`` is largest when
    ``arg A_2 - 2 arg A_1 = -sign(C) pi / 2``. ``C > 0`` here (asserted).
    """
    return (_DEGENERATE_PUMP_PHASE + quadrature * math.pi / 2.0) / 2.0


@functools.cache
def _degenerate_run(quadrature: int) -> tuple[CrystalCase, np.ndarray]:
    """A 515 nm pump and a 1030 nm seed of 1e-4 of its field, 150 fs, 64 steps."""
    case = crystal_case(
        PlaneWaveGrid(),
        d22_medium(),
        CrystalOrientation.from_wave_normal(0.4, 0.0),
        sum_launches(
            quasi_cw_launch(
                branch=0,
                wavelength=_PUMP_WAVELENGTH,
                fwhm=FWHM,
                peak_field=_DEGENERATE_PUMP,
                phase=_DEGENERATE_PUMP_PHASE,
            ),
            quasi_cw_launch(
                branch=0,
                wavelength=WAVELENGTH,
                fwhm=FWHM,
                peak_field=1e-4 * _DEGENERATE_PUMP,
                phase=_degenerate_seed_phase(quadrature),
            ),
        ),
        frame=FRAME,
        length=_DEGENERATE_LENGTH,
        steps=64,
    )
    state = run_final(case)
    state.setflags(write=False)
    return case, state


@pytest.mark.parametrize("quadrature", [1, -1])
def test_degenerate_opa_is_phase_sensitive(quadrature):
    # V-N5, the degenerate case (SEP 8 section 4.11): a 515 nm pump amplifies the
    # 1030 nm seed in one quadrature and de-amplifies it in the other, as the
    # two-wave equations integrated from the seeded start say. A conjugation in the
    # pass swaps the quadratures, which the gains then show (a factor 55 apart).
    seed = 1e-4 * _DEGENERATE_PUMP
    case, state = _degenerate_run(quadrature)
    # The pump's harmonic (257 nm) and the pump and seed's sum (343 nm) are outside
    # the active band; the seed's harmonic adds 1e-8 to the pump.
    width = _product_width(FWHM, FWHM)
    _assert_disjoint(
        {"seed": _FUNDAMENTAL_BAND},
        {
            "pump minus seed": (OMEGA_1, width, "seed"),
            "seed harmonic": (2.0 * OMEGA_1, width, None),
            "pump harmonic": (4.0 * OMEGA_1, width, None),
            "sum": (3.0 * OMEGA_1, width, None),
            "rectification": (0.0, width, None),
        },
    )
    tabulated = branch_coupling(
        case.tables.d_lab,
        e_3=_vector(case, 0, 2.0 * OMEGA_1),
        e_1=_vector(case, 0, OMEGA_1),
        e_2=_vector(case, 0, OMEGA_1),
    )
    coupling = _signed(
        _DEPLETION_COUPLING, tabulated, bound=_vector_bound(1.66, 1.55, 0.4)
    )
    assert coupling > 0.0
    amplified = peak_amplitude(
        state, case, branch=0, band=band(case.grid, *_FUNDAMENTAL_BAND)
    )
    phase = _degenerate_seed_phase(quadrature)
    pump_phase = _DEGENERATE_PUMP_PHASE
    expected = _ode(
        shg_derivative,
        [
            seed * complex(math.cos(phase), math.sin(phase)),
            _DEGENERATE_PUMP * complex(math.cos(pump_phase), math.sin(pump_phase)),
        ],
        _DEGENERATE_LENGTH,
        seed,
        omega_1=OMEGA_1,
        n_1=1.0,
        n_2=1.0,
        d_eff=coupling,
        mismatch=0.0,
    )
    reference = abs(expected[0]) ** 2 / seed**2
    gain = abs(amplified) ** 2 / seed**2
    # Envelope: the pulse term a / omega_1^2 = 3.7e-5, which the de-amplified
    # quadrature magnifies by up to exp(2 Gamma L) = 7.4 through its leak from the
    # amplified one: 2.7e-4. Measured -5.0e-5 and -1.4e-4.
    assert gain == pytest.approx(reference, rel=1e-3, abs=0.0)
    # exp(+-2 Gamma L), 7.39 and 0.135: the amplified gain exceeds the de-amplified
    # one by more than ten when each is beyond sqrt(10) on its side of one.
    assert gain**quadrature > math.sqrt(10.0)


# --- V-N6: cascading --------------------------------------------------------------

_CASCADE_LENGTH = 300e-6
_CASCADE_FIELD = 3e8
_CASCADE_STEPS = 64
"""4.7 um steps: 1.0 rad of the largest mismatch per step; 128 steps move the phase by
2e-5 of itself."""

_CASCADE_CASES = {
    "dk < 0, theta 0.4": (1.66, 1.55, 0.40),
    "dk < 0, theta 0.3": (1.66, 1.55, 0.30),
    "dk > 0, theta 0.4": (1.55, 1.66, 0.40),
}


def _cascade_reading(n_o: float, n_e: float, theta: float):
    """The fundamental's nonlinear phase at the peak, its coupling and mismatch."""
    options = {
        "n_o": n_o,
        "n_e": n_e,
        "theta": theta,
        "length": _CASCADE_LENGTH,
        "steps": _CASCADE_STEPS,
        "peak": _CASCADE_FIELD,
    }
    case = _type_one_case(**options)
    state = _type_one_final(**options)
    _assert_disjoint(
        {"fundamental": _FUNDAMENTAL_BAND, "harmonic": _HARMONIC_BAND},
        _shg_products(FWHM),
    )
    ordinary = _ordinary_branch(n_o, n_e, theta)
    # The ordinary branch's field is y at q = 0 (the branch order is by speed).
    assert abs(_vector(case, ordinary, OMEGA_1)[1]) == pytest.approx(
        1.0 / math.sqrt(n_o), rel=_vector_bound(n_o, n_e, theta), abs=0.0
    )
    first = peak_amplitude(
        state, case, branch=ordinary, band=band(case.grid, *_FUNDAMENTAL_BAND)
    )
    # With constant indices and the frame on the ordinary branch, the ordinary
    # wave's linear phase at q = 0 is zero up to the frame's group delay, a centred
    # difference off by -2.1e-11 relative: 6.2e-8 rad over 300 um, 2e-5 of the
    # smallest phase measured. The launch stands for the linear run.
    phase = float(np.angle(first / _CASCADE_FIELD) - _LAUNCH_PHASE)
    coupling = _type_one_coupling(case, n_o=n_o, n_e=n_e, theta=theta)
    mismatch = 2.0 * OMEGA_1 * (extraordinary_index(n_o, n_e, theta) - n_o) / C
    return phase, coupling, mismatch


@pytest.mark.parametrize("name", list(_CASCADE_CASES))
def test_cascaded_phase_sign_and_scaling(name):
    # V-N6 (SEP 8 section 4.11): strongly mismatched o + o -> e (|dk| L from 39 to 67)
    # gives the fundamental a Kerr-like phase of the sign of -dk, which the model
    # builds from the propagated harmonic and its back-conversion. Both signs of dk
    # (n_o above and below n(theta)): a wrong sign of the operator on either branch
    # flips the phase. The phase is even in the prefactor's sign and in C.
    n_o, n_e, theta = _CASCADE_CASES[name]
    phase, coupling, mismatch = _cascade_reading(n_o, n_e, theta)
    # Low conversion first: |a_2 / a_1| <= 2 (omega_1 / c) |C| |a_1| / |dk|, from the
    # driven solution a_2 = (omega_1 / c) C a_1^2 (1 - e^{-i dk z}) / dk.
    bound = (2.0 * OMEGA_1 / C * abs(coupling) * _CASCADE_FIELD / abs(mismatch)) ** 2
    assert bound < 1e-3
    expected = _ode(
        shg_derivative,
        [_CASCADE_FIELD, 0.0],
        _CASCADE_LENGTH,
        _CASCADE_FIELD,
        omega_1=OMEGA_1,
        n_1=1.0,
        n_2=1.0,
        d_eff=coupling,
        mismatch=mismatch,
    )
    reference = float(np.angle(expected[0] / _CASCADE_FIELD))
    # Envelope: the free harmonic, 1 / (|dk| L) <= 2.6 % of the phase, walks off by
    # nu L = 11 to 18 fs, which changes that part by a nu^2 L^2 = 1.4 to 4 %: at most
    # 6e-4 of the phase, of either sign. The ODE holds the conversion term too, so
    # nothing else enters this comparison; the departure is deterministic physics,
    # not rounding. Measured -3.0e-4, 2.9e-4 and -2.8e-4 (0.47 to 0.50 of it).
    assert phase == pytest.approx(reference, rel=6e-4, abs=0.0)
    rate = cascading_phase_rate(
        omega_1=OMEGA_1,
        n_1=1.0,
        n_2=1.0,
        d_eff=coupling,
        mismatch=mismatch,
        amplitude_1=_CASCADE_FIELD,
    )
    assert np.sign(phase) == -np.sign(mismatch) == np.sign(rate)
    # The 1/dk law. Undepleted, a_1' = i (omega_1/c)^2 C^2 |a_1|^2 a_1
    # (e^{i dk z} - 1) / dk, whose phase is the asymptotic rate times
    # L (1 - sin(dk L) / (dk L)): the finite-length term is 0.9 to 2.1 % here.
    # Envelope: the walk-off term above (6e-4) and the conversion's second-order
    # correction to this first-order law, which the two-wave ODE holds: ODE / law - 1
    # = -8.8e-5, -1.16e-3 and -7.5e-4 here, 2 to 8 (omega_1 C a_1 / (c dk))^2;
    # together at most 1.76e-3 over the three cases. 2e-3 is that envelope rounded
    # up, not a margin over it: the departure is deterministic physics (no rounding
    # enters at this level), so it cannot move between platforms, only with the grid,
    # the step or the case. Measured -3.9e-4, -8.8e-4 and -1.0e-3 (0.22 to 0.58 of
    # 1.76e-3).
    finite = 1.0 - math.sin(mismatch * _CASCADE_LENGTH) / (mismatch * _CASCADE_LENGTH)
    law = rate * _CASCADE_LENGTH * finite
    assert phase == pytest.approx(law, rel=2e-3, abs=0.0)
    # Per case, the conversion term is the ODE's own, so the envelope is that term
    # plus the walk-off's 6e-4 of the phase: 6.9e-4, 1.76e-3 and 1.35e-3, against
    # measured departures of 0.56, 0.50 and 0.76 of them.
    held = reference / law
    assert abs(phase / law - 1.0) <= abs(held - 1.0) + 6e-4 * abs(held)


# Medium tier: on a fresh worker it makes two 64-step runs of its own, 1.06 s, and 32
# steps would move the phase by 4.7e-4 of itself. The fast tier keeps the 1/dk law
# per case (the asymptotic assertion of test_cascaded_phase_sign_and_scaling).
@pytest.mark.medium
def test_cascaded_phase_scales_as_one_over_the_mismatch():
    # V-N6, the scaling (SEP 8 section 4.11): at theta = 0.3 and 0.4 (dk = -1.3e5
    # and -2.2e5 1/m) phi dk / C^2, with the finite-length term divided out, is one
    # number. Without that term the two differ by 3.1 %: the term is +0.9 % at
    # theta = 0.4 and -2.1 % at theta = 0.3.
    scaled = []
    for name in ("dk < 0, theta 0.4", "dk < 0, theta 0.3"):
        phase, coupling, mismatch = _cascade_reading(*_CASCADE_CASES[name])
        finite = 1.0 - math.sin(mismatch * _CASCADE_LENGTH) / (
            mismatch * _CASCADE_LENGTH
        )
        scaled.append(phase * mismatch / coupling**2 / finite)
    # Envelope: each is within 1.76e-3 of the law (the walk-off and conversion terms
    # above; measured -3.9e-4 and -8.8e-4), and the conversion term has one sign at
    # both angles (the ODE's -8.8e-5 and -1.16e-3), so their difference stays below
    # the larger, 1.76e-3; 2e-3 is that envelope rounded up, and the departure is
    # deterministic, not rounding (measured 4.9e-4, 0.28 of the envelope).
    assert scaled[0] == pytest.approx(scaled[1], rel=2e-3, abs=0.0)


def test_peak_amplitude_refuses_transverse_grids():
    # The reader's contract: the first node of a line or Cartesian grid is a corner
    # of the window, not the beam's peak, so only the plane wave is read.
    case, state = _sfg_run()
    corner = dataclasses.replace(case, space=FreeGrid(1e-4, 4, 1e-4, 4))
    with pytest.raises(ValueError, match="plane wave's one node"):
        peak_amplitude(
            state, corner, branch=0, band=band(case.grid, *_FUNDAMENTAL_BAND)
        )


# --- V-N7: mixed processes --------------------------------------------------------

_MIXED_STEPS = 64
"""1.67 um steps: 0.74 rad of the mismatched process's dk per step, 4.3 steps per
pi / |dk| = 7.13 um."""


def _mixed_tensor() -> np.ndarray:
    """``d22`` and ``d12 = d26``, each :data:`D_ELEMENT`, Kleinman-symmetric.

    ``d22`` drives ``o + o -> o`` (:func:`d22_medium`), ``d12`` ``o + o -> e`` and
    ``d26`` its back-conversion (:func:`_type_one_medium`).
    """
    d = np.zeros((3, 6))
    d[1, 1] = d[0, 1] = d[1, 5] = D_ELEMENT
    return d


@functools.cache
def _mixed_run(steps: int) -> tuple[CrystalCase, np.ndarray]:
    """A 300 fs ordinary pulse at 1030 nm over :func:`mixed_length` at the matching
    angle."""
    case = crystal_case(
        PlaneWaveGrid(),
        mixed_medium(),
        CrystalOrientation.from_wave_normal(mixed_matching_angle(), 0.0),
        quasi_cw_launch(
            branch=MIXED_ORDINARY,
            wavelength=WAVELENGTH,
            fwhm=MIXED_FWHM,
            peak_field=MIXED_FIELD,
            phase=_LAUNCH_PHASE,
        ),
        frame=FRAME,
        length=mixed_length(),
        steps=steps,
        grid=nonlinear_grid(mixed_length(), 2e-12),
    )
    state = run_final(case)
    state.setflags(write=False)
    return case, state


def _mixed_ratios(steps: int) -> tuple[complex, complex]:
    """The measured ``A_2 / A_1^2`` of the run on the e and the o harmonic, m/V."""
    case, state = _mixed_run(steps)
    harmonic = band(case.grid, *_HARMONIC_BAND)
    first = peak_amplitude(
        state, case, branch=MIXED_ORDINARY, band=band(case.grid, *_FUNDAMENTAL_BAND)
    )
    extraordinary = peak_amplitude(
        state, case, branch=1 - MIXED_ORDINARY, band=harmonic
    )
    ordinary = peak_amplitude(state, case, branch=MIXED_ORDINARY, band=harmonic)
    return extraordinary / first**2, ordinary / first**2


@pytest.mark.medium
def test_mixed_processes_resolve_the_weak_band():
    # V-N7 (SEP 8 sections 4.11 and 6.8): one carrier-resolved run holds type I
    # o + o -> e (d12), phase-matched, and o + o -> o (d22), mismatched by dispersion,
    # in a crystal of one-pole indices. Each harmonic's A_2 / A_1^2 at the
    # fundamental's peak against the undepleted solution with the group delay,
    # a_2' = i (omega_1 / c) C a_1^2 e^{-i dk z}, read as
    # A_2 / A_1^2 = i (omega_1 / c) C int_0^L [A_1(-delta s) / A_1(0)]^2 e^{i dk s} ds.
    theta = mixed_matching_angle()
    orientation = CrystalOrientation.from_wave_normal(theta, 0.0)
    case, _ = _mixed_run(_MIXED_STEPS)
    # The orientation is admissible on the plane wave: its cone is zero (q = 0 only,
    # where the gauge's sign rule has nothing to turn), far inside the 0.82 rad of the
    # optic axis less the angular margin.
    active = np.asarray(case.grid.omega)[
        np.asarray(case.translation.problem.grids.active_mask)
    ]
    cone = degeneracy_cone(
        mixed_medium(),
        orientation,
        PlaneWaveGrid(),
        omega_low=float(active.min()),
        omega_high=float(active.max()),
        thresholds=TEST_THRESHOLDS,
    )
    assert cone + TEST_THRESHOLDS.angular_margin < theta
    _assert_disjoint(
        {"fundamental": _FUNDAMENTAL_BAND, "harmonic": _HARMONIC_BAND},
        _shg_products(MIXED_FWHM),
    )
    fundamental = mixed_branches(theta, OMEGA_1)
    harmonic = mixed_branches(theta, 2.0 * OMEGA_1)
    # The ordinary branch is the slow one at both frequencies: its field is y (0.78
    # and 0.77, about 1 / sqrt(n_o)), and the other's has no y component beyond the
    # eigenvector solve's rounding times ||K|| / gap, about 1.7 / 0.035 (measured 0).
    for branches in (fundamental, harmonic):
        assert abs(branches.electric[0, 1, 1 - MIXED_ORDINARY]) <= gamma(64) * 50.0
        assert abs(branches.electric[0, 1, MIXED_ORDINARY]) > 0.7
    # The mismatches from the branches' roots: zero (to the root's rounding) for
    # o + o -> e and 4.40e5 1/m for o + o -> o, so dk L = 15 pi (mixed_length).
    length = mixed_length()
    k_o = mixed_k_z(theta, OMEGA_1, MIXED_ORDINARY)
    assert abs(harmonic.k_z[0, 1 - MIXED_ORDINARY] - 2.0 * k_o) * length < 1e-6
    mismatch = mixed_mismatch_o()
    assert 4.3e5 < mismatch < 4.5e5
    # The harmonics' group delays against the fundamental's: delta L = 26.6 fs (e) and
    # 41.1 fs (o), against the 212 fs of the pulse's square.
    delay_fundamental = mixed_group_delay(theta, OMEGA_1, MIXED_ORDINARY)
    delay_e = (
        mixed_group_delay(theta, 2.0 * OMEGA_1, 1 - MIXED_ORDINARY) - delay_fundamental
    )
    delay_o = (
        mixed_group_delay(theta, 2.0 * OMEGA_1, MIXED_ORDINARY) - delay_fundamental
    )
    # C from the branch vectors and the medium's tensor in the laboratory: -6.15e-13
    # (e) and 9.30e-13 m/V (o) in the package's signs. The harmonic vector's sign is
    # the gauge's (SEP 8 section 6.3): taken from the tables' vector at the nearest
    # bin, which agrees with this one in all but sign (the fundamental's enters
    # squared).
    d_lab = mixed_medium().d_lab(orientation)
    e_1 = fundamental.electric[0, :, MIXED_ORDINARY]
    couplings = []
    for branch in (1 - MIXED_ORDINARY, MIXED_ORDINARY):
        e_3 = harmonic.electric[0, :, branch]
        sign = np.sign(e_3 @ _vector(case, branch, 2.0 * OMEGA_1))
        couplings.append(sign * branch_coupling(d_lab, e_3=e_3, e_1=e_1, e_2=e_1))
    coupling_e, coupling_o = couplings
    scale = 1j * OMEGA_1 / C
    reference_e = scale * coupling_e * delayed_generation(mismatch=0.0, delay=delay_e)
    reference_o = (
        scale * coupling_o * delayed_generation(mismatch=mismatch, delay=delay_o)
    )
    ratio_e, ratio_o = _mixed_ratios(_MIXED_STEPS)
    # What the reference leaves out: the group-delay dispersion of both waves and the
    # coupling's change across the band. They turn each harmonic's phase at first
    # order and its magnitude at second; at the sinc law's maximum the o harmonic's
    # magnitude is stationary in L, so they reach it unmagnified. Measured: e
    # magnitude 9.5e-6 and phase 2.5e-4 rad, o complex ratio 2.249e-4 (magnitude
    # -2.9e-6, phase 2.25e-4 rad), the o residual the same at 128 and 256 steps: it
    # is the reference's omitted dispersion, not step error. 1e-4 for magnitudes and
    # 1e-3 for phases and the complex ratio.
    assert abs(ratio_e) == pytest.approx(abs(reference_e), rel=1e-4, abs=0.0)
    assert abs(np.angle(ratio_e / reference_e)) < 1e-3
    assert abs(ratio_o / reference_o - 1.0) < 1e-3
    # Without the delay the closed forms miss both: i (omega_1 / c) C L by 7.2e-3 in
    # magnitude (e) and (omega_1 / c) C (e^{i dk L} - 1) / dk by 2.5e-2 (o).
    closed_e = scale * coupling_e * length
    closed_o = OMEGA_1 / C * coupling_o * (np.exp(1j * mismatch * length) - 1.0)
    closed_o /= mismatch
    assert abs(abs(ratio_e) / abs(closed_e) - 1.0) > 1e-4
    assert abs(ratio_o / closed_o - 1.0) > 1e-3
    # 64 steps are 4.3 per pi / |dk| = 7.13 um. Four steps (26.7 um, 11.8 rad of the
    # mismatch per step) leave the matched process right (measured 1.0e-5 in
    # magnitude) and the mismatched one wrong by a factor of eleven
    # (|ratio / reference - 1| = 10.3): a fixed step must resolve the weak band, which
    # the matched band's error does not show (SEP 8 section 6.8).
    coarse_e, coarse_o = _mixed_ratios(4)
    assert abs(coarse_e) == pytest.approx(abs(reference_e), rel=1e-4, abs=0.0)
    assert abs(coarse_o / reference_o - 1.0) > 2.0


# --- V-E5: energy with the source off the mask ------------------------------------


def _edge_level(state: np.ndarray, case: CrystalCase) -> float:
    """The largest field where the temporal window is below one, over its peak.

    Both branches, every node, every bin, on the fine time grid.
    """
    window = np.asarray(case.translation.problem.grids.t_window_fine)
    every = np.ones(case.grid.n_omega, dtype=bool)
    signal = np.maximum(
        *(
            np.abs(branch_signal(state, case, branch=branch, band=every))
            for branch in (0, 1)
        )
    )
    return float(np.max(signal[:, window < 1.0]) / np.max(signal))


def _energy_drift(case: CrystalCase) -> tuple[float, np.ndarray]:
    """The run's relative change of ``crystal_energy``, and its final state."""
    launch = case.translation.problem.initial.field0
    state = run_final(case)
    weights = energy_weights(case.grid.n_omega, case.grid.dt, kind="field")
    before = crystal_energy(launch, case.tables, weights)
    return crystal_energy(state, case.tables, weights) / before - 1.0, state


def _launch_shares(case: CrystalCase):
    """The mask diagnostic's four shares of the launch's quadratic polarisation."""
    problem = case.translation.problem
    crystal_pass = CrystalPass(problem, node_chunk=case.tables.admitted.shape[0])
    return crystal_pass.mask_shares(problem.initial.field0)


def _below_band_case(steps: int) -> CrystalCase:
    """A 150 fs pulse at 1030 nm, 1e9 V/m, 75 um waist, on the 8 x 4 Cartesian grid.

    d22 and d12 = d26 in the 1.66 / 1.55 crystal at theta = 0.4, 100 um, 1 ps
    window (n_to = 5120). The node spacing, 75 um by 150 um, is at or above the
    waist, and the product box clips the launch to the 15 columns inside it: the
    state fills the box rather than resolving a beam. That does not matter here:
    conservation holds for any state on the mask.
    """
    length = 1e-4
    return crystal_case(
        FreeGrid(300e-6, 8, 300e-6, 4),
        uniaxial_medium(1.66, 1.55, _mixed_tensor()),
        CrystalOrientation.from_wave_normal(0.4, 0.0),
        quasi_cw_launch(
            branch=0,
            wavelength=WAVELENGTH,
            fwhm=FWHM,
            peak_field=1e9,
            waist=75e-6,
            phase=_LAUNCH_PHASE,
        ),
        frame=FRAME,
        length=length,
        steps=steps,
        grid=nonlinear_grid(length, 1e-12),
    )


# Medium tier: 32 and 64 steps of six stages on 32 columns at n_to = 5120, 5 s.
@pytest.mark.medium
def test_energy_is_conserved_with_source_off_the_mask():
    # V-E5 (SEP 8 sections 4.4 and 4.5), no Kerr term, absorbers off: d22 and
    # d12 = d26 (phase-matched o + o -> o, mismatched o + o -> e and its partner),
    # a 150 fs pulse at 1030 nm of 1e9 V/m (Gamma L = 0.57 nominally on the
    # phase-matched process, Gamma = omega_1 d22 peak / (n_o^1.5 c)). Energy moves
    # between bands at first order: 5.0e-2 of it ends in the harmonic band, the same
    # at 32 and 64 steps. The share of the source below the band does not depend on the
    # transverse grid, so the smallest Cartesian grid that builds serves.
    coarse, case = _below_band_case(32), _below_band_case(64)
    # The launch's quadratic source: below 0.667 (the rectification and the
    # difference frequencies below the band, two thirds of sum |P|^2 for a narrowband
    # field), above 1.4e-29, off the mask 0 (every in-band sample of this grid is on
    # it), on the mask 0.333, of the total. The projection discards two thirds.
    shares = _launch_shares(case)
    assert shares.below + shares.above + shares.off_mask >= 0.1 * shares.total
    assert shares.off_mask == 0.0
    # The windowed polarisation is a gradient where the window is one; the launch is
    # below 1e-6 of its peak elsewhere (measured 1.6e-7), and the work the window
    # leaves is cubic in the field there, far below the stepper's error.
    assert _edge_level(case.translation.problem.initial.field0, case) < 1e-6
    drift_coarse, _ = _energy_drift(coarse)
    drift, state = _energy_drift(case)
    weights = energy_weights(case.grid.n_omega, case.grid.dt, kind="field")
    converted = crystal_energy(
        np.where(band(case.grid, *_HARMONIC_BAND), state, 0.0), case.tables, weights
    )
    launch = case.translation.problem.initial.field0
    assert converted > 1e-2 * crystal_energy(launch, case.tables, weights)
    # Class T. The drift is the stepper's error on the interaction picture's
    # oscillating coefficients (here the birefringent mismatch of o + o -> e,
    # 2.2e5 1/m, 0.34 rad per 64th of the length), not a property of the invariant:
    # measured 4.3e-7, 3.7e-9, 2.8e-11 and 1.9e-13 at 16, 32, 64 and 128 steps,
    # about 2^7 per halving in this pre-asymptotic range (an inference from a model of
    # the coupled-wave equations, which shows fifth order with a small constant at
    # dk = 0 and these ratios at dk h of 0.2 to 2). A conservation defect would leave
    # a floor that does not fall with the step: the two-level check below catches
    # one above |drift(32)| / 2^5 = 1.2e-10. The bound on drift(32) is empirical,
    # not an envelope: no truncation constant of the scheme is at hand, and it was
    # set at 27 times the value measured, 3.7e-9. It only guards against a gross
    # change; the claim, no floor, is carried by the two-level check.
    assert abs(drift_coarse) < 1e-7
    assert abs(drift) <= abs(drift_coarse) / 2**5


_OFF_MASK_LENGTH = 20e-6
_OFF_MASK_FIELD = 5e9
_OFF_MASK_COLOURS = ((650e-9, _LAUNCH_PHASE), (900e-9, -0.3))
"""The two 20 fs pulses' wavelengths (m) and phases (rad)."""


def _off_mask_case(steps: int) -> CrystalCase:
    """Two 20 fs pulses at 650 and 900 nm with a 0.5 um waist, tightly focused.

    The shared builder's off-mask configuration (``crystal_cases``): a transverse
    grid of half-widths 2.5 um (a 5 um window in x and in y; spacing 0.3125 um in x
    and 0.625 um in y), constant indices
    1.6 and 1.5, the optic axis along x, a cutoff fraction of 0.9, here with the d22
    and d12 = d26 tensor, over 20 um, on a 400 fs window with the builder's band
    (0.46 to 3.9 um). At wavelengths beyond 1.42 um only the q = 0 column is on the
    mask; the pulses fill the admitted columns at their own wavelengths, and their
    difference frequency (2.3 um) lands with |q| up to the sum of theirs, off it.
    The 0.5 um Gaussian is clipped by the product box: 45 of the 128 columns are
    inside it and 15.6 % of the Gaussian's spectral energy is dropped. The clipped
    state is the launch, a valid one (on M, inside the box).
    """
    pulses = [
        quasi_cw_launch(
            branch=0,
            wavelength=wavelength,
            fwhm=20e-15,
            peak_field=_OFF_MASK_FIELD,
            waist=0.5e-6,
            phase=phase,
        )
        for wavelength, phase in _OFF_MASK_COLOURS
    ]
    return crystal_case(
        FreeGrid(2.5e-6, 16, 2.5e-6, 8),
        uniaxial_medium(1.6, 1.5, _mixed_tensor()),
        CUTOFF_ORIENTATION,
        sum_launches(*pulses),
        frame=FRAME,
        length=_OFF_MASK_LENGTH,
        steps=steps,
        grid=FieldGrid.from_limits(_OFF_MASK_LENGTH, WAVELENGTH, (5e-7, 2e-6), 4e-13),
        thresholds=CUTOFF_THRESHOLDS,
    )


# Medium tier: 32 and 64 steps on 128 columns at n_to = 2048, 8 s.
@pytest.mark.medium
def test_energy_is_conserved_with_in_band_source_off_the_mask():
    # V-E5 (SEP 8 section 4.5): the mask discards in-band source, not only the source
    # below and above the band. A lossless run in which a third of the in-band
    # polarisation falls on samples off M; the energy on the branches is conserved to
    # the stepper's accuracy, since no field there takes work from it.
    coarse, fine = _off_mask_case(32), _off_mask_case(64)
    launch = fine.translation.problem.initial.field0
    active = np.asarray(fine.translation.problem.grids.active_mask)
    # 26 % of the in-band samples of the window are off M (11219 of 42624).
    n_columns = fine.tables.admitted.shape[0]
    assert np.sum(active & ~fine.tables.admitted) > 0.2 * n_columns * np.sum(active)
    # Shares of the total: below 0.443, above 0.318, off the mask 0.075, on it 0.164,
    # so 31 % of the in-band source is off M.
    shares = _launch_shares(fine)
    assert shares.off_mask >= 0.2 * (shares.off_mask + shares.on_mask)
    # Measured 2.0e-16 of the peak where the window is below one.
    assert _edge_level(launch, fine) < 1e-6
    drift_coarse, _ = _energy_drift(coarse)
    drift, state = _energy_drift(fine)
    weights = energy_weights(fine.grid.n_omega, fine.grid.dt, kind="field")
    # The state stays on M, exactly (class P). This records that the run stays on M;
    # it cannot catch a missing mask on the accepted state, since in a lossless run
    # nothing puts content off M (the propagator is diagonal per sample, the source
    # is projected through the field map, which is zero off M, and the launch is
    # masked at load), and the drift does not see one either. The finish's mask is
    # held by `test_finish_and_split_hold_the_mask`, and a projection leaking source
    # off M by the pass's own test that the source is exactly zero off M.
    assert off_mask_energy(state, fine.tables, weights) == 0.0
    # Energy moves: 1.6e-3 of it ends outside the two pulses' bands (+-15 % in
    # wavelength), where the launch holds 6.4e-7.
    omega = np.asarray(fine.grid.omega)
    pulses = np.zeros_like(omega, dtype=bool)
    for wavelength, _ in _OFF_MASK_COLOURS:
        pulses |= band(fine.grid, _omega(1.15 * wavelength), _omega(0.87 * wavelength))
    generated = crystal_energy(np.where(pulses, 0.0, state), fine.tables, weights)
    assert generated > 1e-4 * crystal_energy(launch, fine.tables, weights)
    # Class T. The drift is the stepper's error on the interaction picture's
    # oscillating coefficients (here the diffraction phases of the steep columns),
    # not a property of the invariant: measured 2.9e-8, 3.6e-10, 3.1e-12 and 2.4e-14
    # at 16, 32, 64 and 128 steps, about 2^7 per halving in this pre-asymptotic range
    # (an inference from a model of the coupled-wave equations). A conservation
    # defect would leave a floor that does not fall with the step: the two-level
    # check catches one above |drift(32)| / 2^5 = 1.1e-11. The bound on drift(32) is
    # empirical, not an envelope: no truncation constant of the scheme is at hand,
    # and it was set at 28 times the value measured, 3.6e-10. It only guards against
    # a gross change; the claim, no floor, is carried by the two-level check. The
    # final state reaches 1.2e-3 of its peak where the fine time window is below one
    # (ringing of light generated at the mask's edge); harmless, as the fall to
    # 2.4e-14 at 128 steps shows.
    assert abs(drift_coarse) < 1e-8
    assert abs(drift) <= abs(drift_coarse) / 2**5


# --- V-M3: the scalar limit, end to end -------------------------------------------


def test_scalar_limit_end_to_end():
    # V-M3, the end-to-end set-up (SEP 8 sections 4.3 and 4.4, note 3 of the branch
    # rows): a diagonal biaxial crystal (1.60, 1.70, 1.80) with d11 alone at normal
    # incidence, driven along principal axis 1, whose index 1.60 is the fast root.
    # Phase-matched, no walk-off (constant indices, one branch), so the harmonic at
    # the peak is the scalar law in physical form: I_2 from the medium's d11 and
    # n = 1.6 alone, with no branch coupling. It checks the prefactor
    # i omega / (2 eps0 c n) and |e|^2 = 1/n together: the equal-flux amplitude is
    # sqrt(n) times the field, so I = eps0 c |a|^2 / 2.
    d = np.zeros((3, 6))
    d[0, 0] = D_ELEMENT
    n, fast, length, peak = 1.6, 1, 20e-6, 1e6
    case = crystal_case(
        PlaneWaveGrid(),
        biaxial_medium(n, 1.7, 1.8, d),
        CrystalOrientation(np.eye(3)),
        quasi_cw_launch(
            branch=fast,
            wavelength=WAVELENGTH,
            fwhm=FWHM,
            peak_field=peak,
            phase=_LAUNCH_PHASE,
        ),
        frame=CrystalFrame.branch("fast", wavelength=WAVELENGTH),
        length=length,
        steps=8,
        # 2 ps: the pulse is 1e-27 of its peak at the period's ends. On 1 ps (1e-7
        # there) the launch's leakage into the harmonic band, linear in the field,
        # is 3.5e-11 of the harmonic's intensity, and grows as 1 / (peak L).
        grid=nonlinear_grid(length, 2e-12),
    )
    # The launch's branch is +-x / sqrt(1.6) at both frequencies, to the rounding of
    # the eigenvector solve times ||K|| / gap = 1.8 / 0.1 (measured 0 and 2.2e-16).
    for omega in (OMEGA_1, 2.0 * OMEGA_1):
        vector = _vector(case, fast, omega)
        bound = gamma(64) * 18.0
        assert abs(vector[0]) == pytest.approx(1.0 / math.sqrt(n), rel=bound, abs=0.0)
        assert np.max(np.abs(vector[1:])) <= bound
    state = run_final(case)
    first = peak_amplitude(
        state, case, branch=fast, band=band(case.grid, *_FUNDAMENTAL_BAND)
    )
    second = peak_amplitude(
        state, case, branch=fast, band=band(case.grid, *_HARMONIC_BAND)
    )
    law = shg_undepleted_intensity(
        omega_1=OMEGA_1,
        n_1=n,
        n_2=n,
        d_eff=D_ELEMENT,
        intensity_1=0.5 * EPS0 * C * abs(first) ** 2,
        length=length,
        mismatch=0.0,
    )
    # Depletion, with the depleted fundamental in the law: a_1 = a_0 sech(x),
    # a_2 = a_0 tanh(x), x = Gamma L = omega_1 C a_0 L / c = 1.2e-4 with
    # C = d11 / n^1.5, so the harmonic is the law times sinh^2(x) cosh^2(x) / x^2,
    # 1 + 1.9e-8. The pulse adds nothing at the peak: with no walk-off the bin
    # frequency's term is i / (2 omega_1) d/dt of the even exp(-a t^2), zero at t = 0.
    x = OMEGA_1 * D_ELEMENT / n**1.5 * peak * length / C
    depletion = (math.sinh(x) * math.cosh(x) / x) ** 2
    # What remains is the launch's own transform rounding in the harmonic band, about
    # 14 eps of |A_1| per bin (log2 n_to roundings), against the harmonic's x |A_1|:
    # up to 5e-11 in intensity; 1e-10. The next depletion term is x^4 = 2e-16 and the
    # stepper's error is not seen (the same at 8 and 16 steps). Measured 3.3e-13;
    # 1.9e-8 without the depletion factor.
    assert 0.5 * EPS0 * C * abs(second) ** 2 == pytest.approx(
        law * depletion, rel=1e-10, abs=0.0
    )
    # The phase: A_2 / A_1^2 = i C L (omega_1 / c), C = d11 e_x(2 omega_1) e_x^2 with
    # the gauge's sign of the harmonic's vector (measured 6.8e-14 rad; a prefactor of
    # the wrong sign is off by pi). Bound as the intensity's, in radians.
    sign = np.sign(_vector(case, fast, 2.0 * OMEGA_1)[0])
    assert abs(np.angle(second / first**2 / (1j * sign))) < 1e-10


# --- V-M6: the energy identity through the workspace ------------------------------


@functools.cache
def _identity_case(
    thresholds: CrystalThresholds = TEST_THRESHOLDS,
) -> CrystalCase:
    """The V-M6 case: three pulses at 1030 nm and 515 nm on a 8 x 4 Cartesian grid.

    An ordinary 1030 nm pulse, an extraordinary one of 1e-1 its field and an
    extraordinary harmonic seed of 1e-1 its field, in the mixed tensor's medium, on
    the nonlinear grid of a 2 ps window, launched in the box of `thresholds`.
    Shared: read-only.
    """
    length = 1e-4
    return crystal_case(
        FreeGrid(300e-6, 8, 300e-6, 4),
        uniaxial_medium(1.66, 1.55, _mixed_tensor()),
        CrystalOrientation.from_wave_normal(0.4, 0.0),
        sum_launches(
            quasi_cw_launch(
                branch=0,
                wavelength=WAVELENGTH,
                fwhm=FWHM,
                peak_field=1e9,
                waist=75e-6,
                phase=_LAUNCH_PHASE,
            ),
            quasi_cw_launch(
                branch=1,
                wavelength=WAVELENGTH,
                fwhm=FWHM,
                peak_field=1e8,
                waist=75e-6,
                phase=0.2,
            ),
            quasi_cw_launch(
                branch=1,
                wavelength=WAVELENGTH / 2.0,
                fwhm=FWHM,
                peak_field=1e8,
                waist=75e-6,
                phase=-0.3,
            ),
        ),
        frame=FRAME,
        length=length,
        steps=8,
        grid=nonlinear_grid(length, 2e-12),
        thresholds=thresholds,
    )


def test_energy_identity_through_the_workspace():
    # V-M6 (SEP 8 section 4.4), end to end: one stage derivative from the reference
    # backend's workspace, through its dispatch to the crystal pass and the compiled
    # prefactor, on a Cartesian grid. Per sample eps0 c sum_j Re(a_j^* S_j) =
    # (omega crop / 2) Im(E~^* . P~) in the kernel convention, and in total zero. The
    # launch holds an ordinary 1030 nm pulse, an extraordinary one of 1e-1 its field
    # and an extraordinary harmonic seed of 1e-1 its field, so the source does work
    # at first order in each band (a fundamental alone would leave the harmonic's
    # amplitude, and the work, at rounding level). The tensor is d22 and d12 = d26
    # and the field has both the ordinary (y) and the extraordinary (x, z)
    # components at both frequencies, so the total sees the tensor's symmetry: with
    # a field along one axis any d is Kleinman-symmetric on it. A non-Kleinman error
    # of 1e-9 of the largest element at the laboratory Voigt indices (of the tensor
    # the pass contracts, `d_lab`, not the medium's principal-frame d) [0, 1],
    # [1, 5], [0, 5], [1, 0], [1, 3], [2, 1], [1, 4], [0, 3] or [2, 5] gives a total
    # of 5.6e-10 down to 2.5e-12 of the magnitudes, above the bound (1.6e-12): by 1.6
    # times only at [0, 3] and [2, 5], where an error below about 6e-10 of the
    # largest element is not caught. Not detected: elements the populated fields
    # barely reach ([1, 2] and [2, 3] at 1.3e-13; [0, 2], [0, 4], [2, 0], [2, 4]
    # below 5e-16); and the diagonal elements [0, 0], [1, 1], [2, 2], each its own
    # Kleinman partner, so no vanishing-total test can detect an error in them. (A
    # probe's measurements, not asserted here.)
    case = _identity_case()
    problem, request = case.translation
    lab = np.asarray(problem.initial.field0)
    # The window stays on: the launch is below 1e-14 of its peak where it is below
    # one (measured 4.0e-16, the floor of the analytic signal's transforms), so the
    # windowed polarisation is a gradient to rounding and the total vanishes.
    assert _edge_level(lab, case) < 1e-14
    workspace = NumpyRefBackend(problem, request).workspace
    unit = np.ones(problem.shape, dtype=complex)
    derivative = workspace.nonlinear(lab, workspace.stage_scalars(0.0, 0.0), unit)
    # The polarisation the source was made from: the workspace's own pass, at its
    # own chunk (another chunk differs by transform rounding, normwise, not per
    # sample).
    crystal_pass = workspace.stage_source._crystal  # pyright: ignore[reportPrivateUsage]
    assert crystal_pass is not None
    polarisation = crystal_pass.polarisation(lab)
    tables = case.tables
    spectrum = np.einsum("ckjb,cjb->kcb", tables.field_map, lab)
    grids = problem.grids
    half = 0.5 * grids.omega * grids.crop_scale
    found = EPS0 * C * np.sum(np.real(np.conj(lab) * derivative), axis=1)
    expected = half * np.imag(np.sum(np.conj(spectrum) * polarisation, axis=0))
    # Class R: 16 eps of the six summands |a_j| |F_kj| |P~_k| per sample (the bound
    # of the pass's own identity). Measured 0.18 of the bound, worst sample.
    magnitude = np.einsum(
        "cjb,ckjb,kcb->cb", np.abs(lab), np.abs(tables.field_map), np.abs(polarisation)
    )
    assert_within(
        found, expected, gamma(16) * half * magnitude, elementwise=True, what="sample"
    )
    weights = tables.column_weight[:, None, None] * energy_weights(
        grids.omega.size, grids.dt, kind="field"
    )
    terms = EPS0 * C * weights * np.real(np.conj(lab) * derivative)
    # The work in each band, dU/dz: +-7.4e-4 J/m, opposite (half the sum of the
    # magnitudes each).
    harmonic = np.asarray(grids.omega) > 1.5 * OMEGA_1
    to_harmonic = float(np.sum(terms[..., harmonic]))
    from_fundamental = float(np.sum(terms[..., ~harmonic]))
    assert to_harmonic * from_fundamental < 0.0
    # Class R: the total cancels triplet by triplet to the rounding of one temporal
    # transform pair, fft_bound(n_to) of the sum of the magnitudes (1.6e-12).
    # Measured 9.1e-18.
    scale = float(np.sum(np.abs(terms)))
    assert abs(float(np.sum(terms))) <= fft_bound(grids.n_to) * scale
    assert abs(to_harmonic) > 0.1 * scale


IDENTITY_KERR = 4e-21
"""The V-M6 case's Kerr coefficient, m^2/V^2: a test value, eight times a crystal's
(of order 5e-22), so that at the launch's 1e9 V/m the cubic is of the size of the
quadratic polarisation."""


@pytest.mark.parametrize("quadratic", [True, False], ids=["with chi2", "alone"])
def test_energy_identity_through_the_workspace_with_kerr(quadratic):
    # V-M6 (SEP 8 section 4.4) with the Kerr term of section 4.10, through the
    # workspace's dispatch as above, with chi3 beside the tensor and alone. The Kerr
    # polarisation is the gradient of (1/4) eps0 chi3 (E.E)^2, so its source does no
    # net work. The discrete total sums E^3 dE/dt over the fine samples, a
    # trigonometric polynomial reaching 4 h (h the highest active bin), and that sum
    # is exact when 4 h < 2 N, N the fine Nyquist bin: the strict rule N > 2 h. The
    # window stays on: the launch vanishes where it is below one (as above), so the
    # windowed polarisation is the gradient's. The coefficient reaches the pass in
    # the tables alone (their last field).
    # The launch in the Kerr thresholds' box (a margin below one half).
    case = _identity_case(KERR_TEST_THRESHOLDS)
    problem, request = case.translation
    grids = problem.grids
    active = np.flatnonzero(grids.active_mask)
    assert grids.n_to // 2 > 2 * int(grids.crop_index[active[-1]])
    changes: dict[str, object] = {}
    if not quadratic:
        changes["d_lab"] = hold(np.zeros((3, 6)))
    tables = dataclasses.replace(case.tables, chi3=IDENTITY_KERR, **changes)
    route = dataclasses.replace(problem.route, tables=tables)
    problem = dataclasses.replace(problem, route=route)
    lab = np.asarray(problem.initial.field0)
    assert _edge_level(lab, case) < 1e-14
    workspace = NumpyRefBackend(problem, request).workspace
    unit = np.ones(problem.shape, dtype=complex)
    derivative = workspace.nonlinear(lab, workspace.stage_scalars(0.0, 0.0), unit)
    crystal_pass = workspace.stage_source._crystal  # pyright: ignore[reportPrivateUsage]
    assert crystal_pass is not None
    polarisation = crystal_pass.polarisation(lab)
    spectrum = np.einsum("ckjb,cjb->kcb", tables.field_map, lab)
    half = 0.5 * grids.omega * grids.crop_scale
    found = EPS0 * C * np.sum(np.real(np.conj(lab) * derivative), axis=1)
    expected = half * np.imag(np.sum(np.conj(spectrum) * polarisation, axis=0))
    # Class R, per sample: the identity is between a source and the polarisation it
    # was made from, whatever that polarisation is, so the bound is the projection's
    # (16 eps of the six summands |a_j| |F_kj| |P~_k|), as above. Measured 0.17 and
    # 0.14 of the bound, worst sample, with the tensor and alone.
    magnitude = np.einsum(
        "cjb,ckjb,kcb->cb", np.abs(lab), np.abs(tables.field_map), np.abs(polarisation)
    )
    assert_within(
        found, expected, gamma(16) * half * magnitude, elementwise=True, what="sample"
    )
    weights = tables.column_weight[:, None, None] * energy_weights(
        grids.omega.size, grids.dt, kind="field"
    )
    terms = EPS0 * C * weights * np.real(np.conj(lab) * derivative)
    scale = float(np.sum(np.abs(terms)))
    # Class R, in total: the computed polarisation is the gradient of the quartic at
    # the computed fine field to the roundings of its products (six per sample, all
    # of positive summands in E.E, a few eps of each term), so the field's rounding
    # enters once, through the inverse transform, and the polarisation's once,
    # through the forward transform: one transform pair and its pointwise
    # operations, fft_bound(n_to) of the sum of the magnitudes, as for the quadratic.
    # Measured 1.7e-5 (with the tensor) and 4.9e-3 (alone) of the bound (1.6e-12);
    # alone the total is a cancellation between two branches at one frequency.
    assert abs(float(np.sum(terms))) <= fft_bound(grids.n_to) * scale
    # Not vacuous: the source does work in each band and on each branch, which
    # cancels in total: with the tensor, from the fundamental to the harmonic (0.50
    # of the magnitudes each way); alone, from the ordinary to the extraordinary
    # branch at the fundamental (0.4999 each way), the coherent coupling of the
    # isotropic cubic between two components of one frequency.
    harmonic = np.asarray(grids.omega) > 1.5 * OMEGA_1
    work = [
        float(np.sum(terms[:, branch][..., band]))
        for branch in (0, 1)
        for band in (harmonic, ~harmonic)
    ]
    assert max(abs(value) for value in work) > 0.4 * scale
    # And the Kerr term is in the source: with the tensor it changes the stage
    # derivative by 0.052 of the tensor's alone (alone, by 0.999 of it), measured
    # with the launch in the Kerr thresholds' smaller box (0.22 in the 0.5 box);
    # either is far above any rounding.
    plain = NumpyRefBackend(case.translation.problem, request).workspace
    without = plain.nonlinear(lab, plain.stage_scalars(0.0, 0.0), unit)
    change = np.linalg.norm(derivative - without) / np.linalg.norm(without)
    assert change > 0.02, change
