# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plane-wave crystal runs against the limits of second-order mixing (SEP 8 section 7).

The nonlinear rows V-N1 (undepleted SHG and SFG), V-N4 (depletion), V-N5 (parametric
amplification) and V-N6 (cascading) on the reference backend, against the closed forms
and coupled-wave equations of SEP 8 section 4.11 (``solprop.crystal.limits``).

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

import functools
import math
from collections.abc import Callable, Mapping

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from backends.crystal_runs import (
    CrystalCase,
    LaunchSpec,
    band,
    crystal_case,
    energy,
    nonlinear_grid,
    peak_amplitude,
    peak_ratio,
    quasi_cw_launch,
    run_final,
)
from bounds import EPS
from builders import one_pole_index, uniaxial_medium
from solprop.constants import EPS0, C
from solprop.crystal import CrystalFrame, CrystalMedium, CrystalOrientation
from solprop.crystal.limits import (
    branch_coupling,
    cascading_phase_rate,
    coupled_wave_derivative,
    opa_gain_coefficient,
    shg_derivative,
    shg_undepleted_intensity,
)
from solprop.grid import FieldGrid, FreeGrid, PlaneWaveGrid
from solprop.physdata.glasses import GlassIndex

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


def _d22_medium(n_o: float | GlassIndex = 1.66, n_e: float = 1.55) -> CrystalMedium:
    """``d22`` alone: ``P_y`` from ``E_y^2``, ``o + o -> o`` at ``q = 0``."""
    d = np.zeros((3, 6))
    d[1, 1] = D_ELEMENT
    return uniaxial_medium(n_o, n_e, d)


def _type_one_medium(n_o: float, n_e: float) -> CrystalMedium:
    """``d12 = d26`` alone: ``o + o -> e`` and ``e - o -> o`` at ``q = 0``.

    ``d12`` drives ``P_1`` from ``E_2^2``, the ordinary field squared, and ``d26``
    (``d_yxy``, its Kleinman partner) drives ``P_2`` from ``E_1 E_2``, the
    back-conversion. No element couples an ordinary pair to itself.
    """
    d = np.zeros((3, 6))
    d[0, 1] = d[1, 5] = D_ELEMENT
    return uniaxial_medium(n_o, n_e, d)


def _n_theta(n_o: float, n_e: float, theta: float) -> float:
    """The extraordinary index of a wave normal at `theta` from the optic axis."""
    return 1.0 / math.sqrt(
        math.cos(theta) ** 2 / n_o**2 + math.sin(theta) ** 2 / n_e**2
    )


def _ordinary_branch(n_o: float, n_e: float, theta: float) -> int:
    """The ordinary branch's index: the branches are ordered slow first."""
    return 0 if n_o >= _n_theta(n_o, n_e, theta) else 1


def _sum(*specs: LaunchSpec) -> LaunchSpec:
    """The launch of several pulses together."""

    def spec(
        admitted: np.ndarray,
        box: np.ndarray,
        grid: FieldGrid,
        space: PlaneWaveGrid | FreeGrid,
    ) -> np.ndarray:
        return np.sum([each(admitted, box, grid, space) for each in specs], axis=0)

    return spec


def _bin(case: CrystalCase, omega: float) -> int:
    """The bin nearest an angular frequency."""
    return int(np.argmin(np.abs(np.asarray(case.grid.omega) - omega)))


def _vector(case: CrystalCase, branch: int, omega: float) -> np.ndarray:
    """The equal-flux field of a branch at ``q = 0`` in the bin nearest `omega`."""
    return case.tables.field_map[0, :, branch, _bin(case, omega)]


def _signed(magnitude: float, tabulated: float) -> float:
    """The derived magnitude with the tables' sign, after checking the magnitude.

    The sign is the gauge's choice of the branch vectors' signs (SEP 8 section 6.3),
    which the medium does not fix. With constant indices the magnitudes agree to the
    rounding of the tables' eigenvector solve, 16 eps.
    """
    assert abs(tabulated) == pytest.approx(magnitude, rel=16 * EPS, abs=0.0)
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
    n_theta = _n_theta(n_o, n_e, theta)
    magnitude = D_ELEMENT * math.cos(theta) * n_theta**1.5 / n_o**3
    return _signed(magnitude, tabulated)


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
    n_theta = _n_theta(n_o, n_e, theta)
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

    def integral(function: Callable[[float], complex]) -> complex:
        real = quad(lambda s: function(s).real, 0.0, length, epsabs=0.0, epsrel=1e-13)
        imag = quad(lambda s: function(s).imag, 0.0, length, epsabs=0.0, epsrel=1e-13)
        return complex(real[0], imag[0])

    plain = integral(lambda s: complex(math.cos(mismatch * s), math.sin(mismatch * s)))
    return integral(integrand) / plain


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
        _d22_medium(),
        CrystalOrientation.from_wave_normal(0.4, 0.0),
        _sum(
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
    # A_3 / (A_1 A_2), against them in equal-flux form. SFG has two orderings of
    # A_1 A_2 where SHG has one: a degeneracy factor carried over from SHG halves
    # A_3, and a conjugated input turns its phase.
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
    coupling = _signed(D_ELEMENT / 1.66**1.5, tabulated)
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
    # -4.5e-7 in magnitude and 1.5e-10 rad in phase).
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
        _d22_medium(),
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
    coupling = _signed(_DEPLETION_COUPLING, tabulated)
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
    # the same pulse term (measured -4.3e-5).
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
    medium = _d22_medium(_one_pole() if dispersive else 1.66)
    case = crystal_case(
        PlaneWaveGrid(),
        medium,
        CrystalOrientation.from_wave_normal(0.4, 0.0),
        _sum(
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
        _d22_medium(),
        CrystalOrientation.from_wave_normal(0.4, 0.0),
        _sum(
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
    coupling = _signed(_DEPLETION_COUPLING, tabulated)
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
        1.0 / math.sqrt(n_o), rel=16 * EPS, abs=0.0
    )
    first = peak_amplitude(
        state, case, branch=ordinary, band=band(case.grid, *_FUNDAMENTAL_BAND)
    )
    # With constant indices and the frame on the ordinary branch, the ordinary
    # wave's linear phase at q = 0 is exactly zero: the launch is the linear run.
    phase = float(np.angle(first / _CASCADE_FIELD) - _LAUNCH_PHASE)
    coupling = _type_one_coupling(case, n_o=n_o, n_e=n_e, theta=theta)
    mismatch = 2.0 * OMEGA_1 * (_n_theta(n_o, n_e, theta) - n_o) / C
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
    # 6e-4 of the phase. Measured -3.0e-4, 2.9e-4 and -2.8e-4.
    assert phase == pytest.approx(reference, rel=2e-3, abs=0.0)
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
    # Envelope: the walk-off term above (6e-4) and the conversion's correction to
    # this first-order law, at most the bound (6.3e-4). Measured -3.9e-4, -8.8e-4
    # and -1.0e-3.
    finite = 1.0 - math.sin(mismatch * _CASCADE_LENGTH) / (mismatch * _CASCADE_LENGTH)
    assert phase == pytest.approx(rate * _CASCADE_LENGTH * finite, rel=2e-3, abs=0.0)


@pytest.mark.medium  # two 64-step runs of its own: 1.1 s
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
    # Envelope: each is within 1.2e-3 of the law (the walk-off and conversion terms
    # above), but those terms are alike at the two angles; 2e-3 (measured 4.9e-4).
    assert scaled[0] == pytest.approx(scaled[1], rel=2e-3, abs=0.0)
