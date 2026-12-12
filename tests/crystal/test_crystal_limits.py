# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The plane-wave analytic limits of SEP 8 section 4.11.

Conventions. A wave of peak amplitude ``A`` (V/m) is ``E = (1/2) (A e^{i(kz - wt)} +
c.c.)`` (SEP 8 section 4.0) and carries the intensity ``I = (1/2) eps0 c n |A|^2``;
the photon flux ``N = I / (hbar w)`` enters only through ratios, so ``hbar`` is a
common factor and the tests use ``I / w``.

Independent references. The closed forms (sinc^2 law, the parametric gain, the
cascading phase) are checked against ``scipy.integrate.solve_ivp`` on the coupled-wave
equations; the coupled-wave coefficient itself is checked against the projected
equation of SEP 8 section 4.4, built from :func:`~solprop.crystal.forward_branches`,
:func:`~solprop.crystal.source_map` and
:func:`~solprop.nonlinear.quadratic.quadratic_polarisation` on time samples, which
never uses a scalar ``d_eff``. The depleted phase-matched SHG solution
``I_2(L) = I_1(0) tanh^2(Gamma L)``, ``Gamma = w_1 d_eff A_1(0) / (c sqrt(n_1 n_2))``,
is a further reference re-derived here: at ``dk = 0`` with real ``A_1(0)``, the
ansatz ``A_1 = A_0 sech(Gamma z)``, ``A_2 = i sqrt(n_1 / n_2) A_0 tanh(Gamma z)``
satisfies both SHG equations with that ``Gamma``.

Tolerances. An ODE comparison is of class T (``docs/dev/testing.md`` section 3): its
bound is the integrator's relative tolerance times the number of steps it took (local
errors accumulate at most additively), plus, where a closed form is itself an
approximation, the size of what it neglects, stated per test. Algebraic comparisons
are of class R, with bounds from :mod:`bounds`.
"""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from bounds import assert_within, fft_bound, gamma
from builders import (
    biaxial_medium,
    one_pole_index,
    random_kleinman_tensor,
    uniaxial_medium,
)
from runtime_types import unchecked
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalOrientation,
    branch_coupling,
    cascading_phase_rate,
    coupled_wave_derivative,
    expand_contracted,
    forward_branches,
    kerr_cross_phase_rate,
    kerr_index,
    kerr_index_transverse,
    kerr_phase_rate,
    opa_gain_coefficient,
    shg_derivative,
    shg_undepleted_intensity,
    source_map,
)
from solprop.exceptions import CrystalError
from solprop.nonlinear.quadratic import quadratic_polarisation

_RTOL = 1e-11
"""The integrator's relative tolerance.

Small enough that the ODE bound, ``rtol`` times the step count, lies far below the
depletion and conservation effects the tests resolve; above DOP853's rounding floor
in binary64.
"""

_D_EFF = 2e-12
"""A d_eff of 2 pm/V, m/V, typical of BBO."""

_OMEGA_1 = 2.0 * np.pi * C / 1064e-9
"""A 1064 nm fundamental, rad/s."""

_N_1, _N_2 = 1.65, 1.67
"""Indices of the SHG fundamental and harmonic."""

# A test value: SEP 8 Appendix E sets no separation margin. Every sample here is
# separated by far more (distinct principal indices, q = 0).
_SEPARATION_MARGIN = 1e-3


def _intensity(amplitude, n: float):
    """``I = (1/2) eps0 c n |A|^2`` in W/m^2: the convention of the module docstring."""
    return 0.5 * EPS0 * C * n * np.abs(amplitude) ** 2


def _integrate(derivative, initial: np.ndarray, length: float, **parameters):
    """Integrate ``derivative`` from 0 to `length` at ``rtol = 1e-11``; every step kept.

    The absolute tolerance is the relative one times 1e-6 of the largest initial
    amplitude: it never limits the steps of a wave of appreciable size.
    """
    scale = float(np.max(np.abs(initial)))
    solution = solve_ivp(
        lambda z, y: derivative(z, y, **parameters),
        (0.0, length),
        initial.astype(np.complex128),
        method="DOP853",
        rtol=_RTOL,
        atol=_RTOL * 1e-6 * scale,
    )
    assert solution.success, solution.message
    return solution


def _ode_bound(solution) -> float:
    """The class-T bound of the module docstring: ``rtol`` times the step count."""
    return _RTOL * (solution.t.size - 1)


# ---- Coupled-wave equations (SEP 8 section 4.11) ---------------------------------

_OMEGA_A = 2.0 * np.pi * C / 1550e-9
_OMEGA_B = 2.0 * np.pi * C / 1300e-9
_OMEGAS = (_OMEGA_A, _OMEGA_B, _OMEGA_A + _OMEGA_B)
"""The sum-frequency waves 1, 2 and 3, rad/s."""
_INDICES = (1.60, 1.61, 1.65)


def test_coupled_waves_obey_manley_rowe_and_conserve_intensity() -> None:
    # SEP 8 section 4.11, coupled-wave equations: I_1'/w_1 = I_2'/w_2 = -I_3'/w_3 and
    # sum I_r constant, as differences of the integrated intensities.
    length = 2e-3
    # All three waves seeded with unrelated phases and a mismatch of 1.5 / L, so
    # that the sign of each phase factor matters.
    initial = np.array([3e8, 1e8 * np.exp(0.7j), 4e8 * np.exp(-0.4j)])
    solution = _integrate(
        coupled_wave_derivative,
        initial,
        length,
        omegas=_OMEGAS,
        indices=_INDICES,
        d_eff=_D_EFF,
        mismatch=1.5 / length,
    )
    intensity = np.stack(
        [_intensity(solution.y[r], _INDICES[r]) for r in range(3)]
    )  # (3, n_z)
    change = intensity - intensity[:, :1]
    total = float(np.sum(intensity[:, 0]))
    # Strong depletion, or the test would be vacuous: the sum wave changes by more
    # than half of its initial intensity somewhere.
    assert np.max(np.abs(change[2])) > 0.5 * intensity[2, 0]
    bound = _ode_bound(solution)
    # Photon-flux changes (hbar dropped), compared on the scale of the total photon
    # flux at the lowest frequency, which bounds every I_r / w_r.
    flux_scale = total / _OMEGAS[0]
    assert_within(
        change[0] / _OMEGAS[0],
        change[1] / _OMEGAS[1],
        bound,
        scale=flux_scale,
        what="Manley-Rowe 1-2",
    )
    assert_within(
        change[0] / _OMEGAS[0],
        -change[2] / _OMEGAS[2],
        bound,
        scale=flux_scale,
        what="Manley-Rowe 1-3",
    )
    assert_within(
        np.sum(intensity, axis=0),
        np.full(intensity.shape[1], total),
        bound,
        what="total intensity",
    )


def test_coupled_wave_derivative_transcribes_the_phase_factors() -> None:
    # SEP 8 section 4.11: a transcription check only, of the signs of e^{+-i dk z} at
    # z != 0. The coefficients themselves are tied to section 4.4 independently by
    # test_coupled_wave_equations_equal_the_projected_equation_in_isotropic_limit.
    # Class R: a few roundings each.
    z, mismatch = 1.3e-4, 2.5e3
    a1, a2, a3 = 2e8 * np.exp(0.3j), 1e8 * np.exp(-1.1j), 3e8 * np.exp(0.5j)
    omega_1, omega_2, omega_3 = _OMEGAS
    n_1, n_2, n_3 = _INDICES
    derivative = coupled_wave_derivative(
        z,
        np.array([a1, a2, a3]),
        omegas=_OMEGAS,
        indices=_INDICES,
        d_eff=_D_EFF,
        mismatch=mismatch,
    )
    phase = np.exp(1j * mismatch * z)
    expected = np.array(
        [
            1j * omega_1 * _D_EFF / (n_1 * C) * a3 * np.conj(a2) * phase,
            1j * omega_2 * _D_EFF / (n_2 * C) * a3 * np.conj(a1) * phase,
            1j * omega_3 * _D_EFF / (n_3 * C) * a1 * a2 / phase,
        ]
    )
    # Ten roundings per entry, the exponential's included.
    assert_within(derivative, expected, gamma(10))


# ---- Second-harmonic generation -------------------------------------------------


def _shg_parameters(mismatch: float) -> dict[str, float]:
    return {
        "omega_1": _OMEGA_1,
        "n_1": _N_1,
        "n_2": _N_2,
        "d_eff": _D_EFF,
        "mismatch": mismatch,
    }


def _depletion_coefficient(phase_mismatch: float) -> float:
    """Return c in ``I_2 = I_2^(1) (1 + c eta)``, the leading pump-depletion term.

    ``I_2^(1)`` is the undepleted (sinc^2) harmonic and ``eta = I_2^(1) / I_1`` its
    conversion. For flux-normalised amplitudes the SHG pair is ``b' = i kappa a^2
    e^(i x s)``, ``a' = i kappa a^* b e^(-i x s)`` in units of the length (``x = dk L``;
    the sign of ``x`` does not change ``c``, which depends on ``kappa^2``). Iterating
    from ``a = a_0``: ``b_1 = i kappa a_0^2 F``, ``a_1 = -kappa^2 |a_0|^2 a_0 H``,
    ``b_3 = -2 i kappa^3 |a_0|^2 a_0^2 J``, with ``F' = e^(i x s)``,
    ``H' = F e^(-i x s)`` and ``J' = H e^(i x s)`` from zero; so
    ``|b|^2 = |b_1|^2 (1 + c eta)`` with ``c = -4 Re(F^* J) / |F|^4`` at ``s = 1``,
    -2/3 at ``x = 0`` (the tanh^2 expansion). The nested integrals are integrated
    numerically here (DOP853, rtol 1e-12), not from a closed form.
    """
    x = phase_mismatch

    def nested(s: float, y: np.ndarray) -> np.ndarray:
        phase = np.exp(1j * x * s)
        return np.array([phase, y[0] / phase, y[1] * phase])

    solution = solve_ivp(
        nested,
        (0.0, 1.0),
        np.zeros(3, dtype=complex),
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    f, _, j = solution.y[:, -1]
    return float(-4.0 * np.real(np.conj(f) * j) / abs(f) ** 4)


@pytest.mark.parametrize("phase_mismatch", [0.0, 2.0, 3.2, -3.2, 10.0, -10.0])
def test_shg_undepleted_intensity_matches_the_integrated_shg_equations(
    phase_mismatch: float,
) -> None:
    # SEP 8 section 4.11, the sinc^2 law, class T: the value of
    # shg_undepleted_intensity against solve_ivp on shg_derivative from zero
    # harmonic, at a phase-matched conversion of 1e-8 and dk L = phase_mismatch.
    # Amplitude and intensity are linked by I_r = (1/2) eps0 c n_r |A_r|^2 (the
    # convention of both docstrings, _intensity here), for the input I_1 and for the
    # integrated harmonic alike.
    length = 2e-3
    conversion = 1e-8
    # (Gamma L)^2 = conversion, Gamma = w_1 d_eff A_1 / (c sqrt(n_1 n_2)) of the
    # module docstring.
    amplitude = (
        math.sqrt(conversion)
        * C
        * math.sqrt(_N_1 * _N_2)
        / (_OMEGA_1 * _D_EFF * length)
    )
    mismatch = phase_mismatch / length
    # DOP853 at rtol = 1e-11, atol = 1e-17 |A_1(0)| (_integrate); the harmonic grows
    # to 1e-4 |A_1(0)|, so the absolute tolerance is 1e-13 of it and never binds.
    solution = _integrate(
        shg_derivative, np.array([amplitude, 0.0]), length, **_shg_parameters(mismatch)
    )
    harmonic = _intensity(solution.y[1, -1], _N_2)
    expected = shg_undepleted_intensity(
        **_shg_parameters(mismatch),
        intensity_1=float(_intensity(amplitude, _N_1)),
        length=length,
    )
    # The law neglects pump depletion, a relative correction c eta with eta the
    # undepleted conversion, conversion sinc^2(dk L / 2), and c from
    # _depletion_coefficient (-2/3 at dk = 0, -1.01 at dk L = 2, -2.10 at 3.2, -5.39
    # at 10): |c eta| is 0.67, 0.72, 0.82 and 0.20 of the conversion, below it at
    # every point, as asserted. The integrator adds rtol per step, doubled since the
    # intensity is quadratic in the amplitude. Measured relative departures (margins
    # of the bound): -6.7e-9 (0.66) at dk = 0, the -2/3 conversion of tanh^2;
    # -7.2e-9 (0.70) at dk L = 2; -8.2e-9 (0.80) at +-3.2; -2.0e-9 (0.19) at +-10,
    # each the predicted c eta; the integrator's share is below 1e-10.
    eta = conversion * np.sinc(phase_mismatch / (2.0 * math.pi)) ** 2
    assert abs(_depletion_coefficient(phase_mismatch) * eta) <= conversion
    assert_within(harmonic, expected, conversion + 2.0 * _ode_bound(solution))


def test_shg_conserves_intensity_and_photon_number_combination() -> None:
    # SEP 8 section 4.11, SHG: I_1 + I_2 and N_1 + 2 N_2 conserved, with strong
    # depletion; at dk = 0 also the depleted tanh^2 solution (module docstring).
    length = 5e-3
    amplitude = 3e8
    rate = _OMEGA_1 * _D_EFF * amplitude / (C * math.sqrt(_N_1 * _N_2))
    for mismatch in (0.0, 2.0 / length):
        solution = _integrate(
            shg_derivative,
            np.array([amplitude, 0.0]),
            length,
            **_shg_parameters(mismatch),
        )
        fundamental = _intensity(solution.y[0], _N_1)
        harmonic = _intensity(solution.y[1], _N_2)
        initial = float(fundamental[0])
        assert np.max(harmonic) > 0.3 * initial  # strongly depleted
        bound = _ode_bound(solution)
        assert_within(
            fundamental + harmonic,
            np.full(fundamental.shape, initial),
            bound,
            what="I_1 + I_2",
        )
        # Photon fluxes times hbar: N_1 + 2 N_2 with w_2 = 2 w_1.
        photons = fundamental / _OMEGA_1 + 2.0 * harmonic / (2.0 * _OMEGA_1)
        assert_within(
            photons,
            np.full(photons.shape, initial / _OMEGA_1),
            bound,
            what="N_1 + 2 N_2",
        )
        if mismatch == 0.0:
            assert_within(
                harmonic,
                initial * np.tanh(rate * solution.t) ** 2,
                bound,
                scale=initial,
                what="depleted tanh^2",
            )


# ---- Parametric amplification ----------------------------------------------------

_OMEGA_S = 2.0 * np.pi * C / 1500e-9
_OMEGA_I = 2.0 * np.pi * C / 3000e-9
_N_S, _N_I, _N_P = 1.60, 1.58, 1.65
_PUMP = 5e8 * np.exp(0.3j)


def _gain_rate_squared() -> float:
    """``Gamma^2 = w_s w_i d_eff^2 |A_p|^2 / (n_s n_i c^2)``, 1/m^2."""
    return _OMEGA_S * _OMEGA_I * _D_EFF**2 * abs(_PUMP) ** 2 / (_N_S * _N_I * C**2)


def _constant_pump_derivative(z, amplitudes, *, mismatch):
    """The coupled-wave equations with waves (s, i, p) and the pump held fixed."""
    derivative = coupled_wave_derivative(
        z,
        amplitudes,
        omegas=(_OMEGA_S, _OMEGA_I, _OMEGA_S + _OMEGA_I),
        indices=(_N_S, _N_I, _N_P),
        d_eff=_D_EFF,
        mismatch=mismatch,
    )
    derivative[2] = 0.0
    return derivative


def _signal_gain(length: float, mismatch: float):
    seed = 1e3 * np.exp(-0.8j)
    solution = _integrate(
        _constant_pump_derivative,
        np.array([seed, 0.0, _PUMP]),
        length,
        mismatch=mismatch,
    )
    return np.abs(solution.y[0] / seed) ** 2, solution


def _opa_gain(mismatch: float) -> complex:
    return opa_gain_coefficient(
        omega_s=_OMEGA_S,
        omega_i=_OMEGA_I,
        n_s=_N_S,
        n_i=_N_I,
        d_eff=_D_EFF,
        pump_amplitude=_PUMP,
        mismatch=mismatch,
    )


def test_opa_signal_gain_is_cosh_squared_at_zero_mismatch() -> None:
    # SEP 8 section 4.11, parametric amplification: cosh^2(gL), no initial idler.
    gain_coefficient = _opa_gain(0.0)
    # g real at dk = 0 and equal to Gamma (a few roundings).
    assert gain_coefficient.imag == 0.0
    assert gain_coefficient.real == pytest.approx(
        math.sqrt(_gain_rate_squared()), rel=gamma(12), abs=0.0
    )
    length = 4.0 / gain_coefficient.real  # gL = 4, a gain of about 750
    gain, solution = _signal_gain(length, 0.0)
    assert gain[-1] > 500.0
    # Relative error of the amplified signal: rtol per step, accumulated.
    assert_within(
        gain,
        np.cosh(gain_coefficient.real * solution.t) ** 2,
        _ode_bound(solution),
    )


def test_opa_gain_coefficient_is_imaginary_below_threshold() -> None:
    # SEP 8 section 4.11: g^2 = Gamma^2 - dk^2 / 4 < 0 below threshold. With the
    # factor e^{i dk z / 2} removed, B_s(z) = B_s(0) [cosh gz - i dk / (2g) sinh gz]
    # (B_s'' = g^2 B_s, B_s'(0) = -i dk/2 B_s(0) without idler), so the signal gain
    # is 1 + Gamma^2 sinh^2(gL) / g^2 for any g, real or imaginary: an oscillation
    # below threshold.
    rate_squared = _gain_rate_squared()
    mismatch = 6.0 * math.sqrt(rate_squared)  # dk^2 / 4 = 9 Gamma^2
    gain_coefficient = _opa_gain(mismatch)
    # Structural: the square root of a negative real (as a complex) has a zero real
    # part exactly.
    assert gain_coefficient.real == 0.0
    assert gain_coefficient.imag == pytest.approx(
        math.sqrt(mismatch**2 / 4.0 - rate_squared), rel=gamma(12), abs=0.0
    )
    # Two periods of the oscillation.
    length = 2.0 * 2.0 * np.pi / gain_coefficient.imag
    gain, solution = _signal_gain(length, mismatch)
    expected = (
        1.0
        + rate_squared
        * np.abs(np.sinh(gain_coefficient * solution.t) / gain_coefficient) ** 2
    )
    assert np.max(gain) > 1.05  # the coupling is visible
    assert_within(gain, expected, _ode_bound(solution), what="oscillating gain")
    # Above threshold at the same |dk|: g real and smaller than Gamma.
    above = _opa_gain(math.sqrt(rate_squared))
    assert above.imag == 0.0
    assert 0.0 < above.real < math.sqrt(rate_squared)


# ---- Cascading --------------------------------------------------------------------


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_cascading_phase_matches_the_ode_at_large_mismatch_for_both_signs(
    sign: float,
) -> None:
    # SEP 8 section 4.11, cascading: |dk| L = 200, the fundamental's phase from the
    # SHG ODE against cascading_phase_rate * L.
    length = 1e-3
    mismatch = sign * 200.0 / length
    # A cascading phase of 0.1 rad: kappa_1 kappa_2 |A|^2 L / |dk| = 0.1 with
    # kappa_1 = w_1 d / (n_1 c), kappa_2 = w_2 d / (2 n_2 c) = w_1 d / (n_2 c).
    kappa_1 = _OMEGA_1 * _D_EFF / (_N_1 * C)
    kappa_2 = _OMEGA_1 * _D_EFF / (_N_2 * C)
    amplitude = math.sqrt(0.1 * abs(mismatch) / (kappa_1 * kappa_2 * length))
    solution = _integrate(
        shg_derivative,
        np.array([amplitude, 0.0]),
        length,
        **_shg_parameters(mismatch),
    )
    phase = float(np.angle(solution.y[0, -1] / amplitude))
    rate = cascading_phase_rate(
        omega_1=_OMEGA_1,
        n_1=_N_1,
        n_2=_N_2,
        d_eff=_D_EFF,
        mismatch=mismatch,
        amplitude_1=amplitude,
    )
    assert np.sign(rate) == -sign  # a self-defocusing phase for dk > 0
    # What the closed form neglects. (1) The free harmonic: with A_2(0) = 0,
    # A_2 = -(kappa_2 / dk) A_1^2 (e^{-i dk z} - 1), whose second term adds
    # sin(dk L) / dk to the effective length: at most 1 / (|dk| L) relative.
    # (2) Depletion, of the order of the largest conversion
    # I_2 / I_1 <= (n_2 / n_1) |2 kappa_2 A / dk|^2.
    conversion = _N_2 / _N_1 * (2.0 * kappa_2 * amplitude / mismatch) ** 2
    bound = 1.0 / (abs(mismatch) * length) + conversion + _ode_bound(solution)
    assert_within(phase, rate * length, bound, what="cascading phase")


# ---- The general coupling and its isotropic limit ---------------------------------


def _branches(medium, orientation, omega: float):
    return forward_branches(
        medium.permittivity_lab(np.array(omega), orientation),
        np.array(omega),
        np.array(0.0),
        np.array(0.0),
        separation_margin=_SEPARATION_MARGIN,
    )


def _x_branch(medium, orientation, omega: float) -> tuple[float, np.ndarray]:
    """Return ``n`` and the x-polarised unit-flux field of an isotropic medium.

    The two branches are a flux-orthonormal basis of the (degenerate) transverse
    pair, ``|e_j|^2 = 1 / n``: the x-polarised unit-flux vector is
    ``sqrt(n) F_E F_E^T x``, which equals ``x / sqrt(n)``.
    """
    branches = _branches(medium, orientation, omega)
    n = float(branches.k_z[0] / (omega / C))
    e_x = math.sqrt(n) * branches.electric @ (branches.electric.T @ np.eye(3)[0])
    # The solver's eigen rounding (gamma(64), as in its own tests).
    assert_within(e_x, np.eye(3)[0] / math.sqrt(n), gamma(64))
    return n, e_x


def _isotropic_medium():
    """A dispersive isotropic crystal (distinct n_r) with a rotated generic tensor."""
    index = one_pole_index(1.2, 0.1)
    medium = biaxial_medium(
        index, index, index, random_kleinman_tensor(np.random.default_rng(8))
    )
    return medium, CrystalOrientation.from_wave_normal(0.7, 0.4, 0.2)


def test_branch_coupling_reduces_to_d_eff_in_the_isotropic_limit() -> None:
    # SEP 8 section 4.11, last display: in an isotropic medium, with all three waves
    # polarised along x, sum d_ijk e3_i e1_j e2_k = d_xxx / sqrt(n_1 n_2 n_3), and
    # with a_r = sqrt(n_r) A_r the general coupling is the first coupled-wave
    # equation.
    medium, orientation = _isotropic_medium()
    d_lab = medium.d_lab(orientation)
    omegas = _OMEGAS
    indices, fields = [], []
    for omega in omegas:
        n, e_x = _x_branch(medium, orientation, omega)
        indices.append(n)
        fields.append(e_x)
    coupling = branch_coupling(d_lab, e_3=fields[2], e_1=fields[0], e_2=fields[1])
    d_xxx = float(d_lab[0, 0])
    # The vectors' gamma(64) three times, and the 27-term contraction.
    assert_within(
        coupling, d_xxx / math.sqrt(np.prod(indices)), 3 * gamma(64) + gamma(27)
    )
    # The coupled-wave equation for A_3, with A_3 = 0 and z = 0, against the
    # general coupling i (w_3 / c) coupling a_1 a_2 divided by sqrt(n_3).
    a1, a2 = 2e8 * np.exp(0.4j), 1e8 * np.exp(-0.9j)
    derivative = coupled_wave_derivative(
        0.0,
        np.array([a1, a2, 0.0]),
        omegas=omegas,
        indices=(indices[0], indices[1], indices[2]),
        d_eff=d_xxx,
        mismatch=0.0,
    )
    general = (
        1j
        * omegas[2]
        / C
        * coupling
        * (math.sqrt(indices[0]) * a1)
        * (math.sqrt(indices[1]) * a2)
    ) / math.sqrt(indices[2])
    assert_within(derivative[2], general, 3 * gamma(64) + gamma(40))

    # The SHG case: waves 1 and 2 are one wave at w, the harmonic is at 2 w, and the
    # general coupling is halved: A_2' = (1/2) i (2 w / c) C n_1 A_1^2 / sqrt(n_2).
    omega = omegas[0]
    n_1, e_1 = _x_branch(medium, orientation, omega)
    n_2, e_2 = _x_branch(medium, orientation, 2.0 * omega)
    shg_coupling = branch_coupling(d_lab, e_3=e_2, e_1=e_1, e_2=e_1)
    harmonic = shg_derivative(
        0.0,
        np.array([a1, 0.0]),
        omega_1=omega,
        n_1=n_1,
        n_2=n_2,
        d_eff=d_xxx,
        mismatch=0.0,
    )[1]
    general = 0.5j * (2.0 * omega / C) * shg_coupling * n_1 * a1**2 / math.sqrt(n_2)
    assert_within(harmonic, general, 3 * gamma(64) + gamma(40), what="SHG")


def _projected_x_derivative(
    medium, orientation, tones: dict[int, complex], harmonic: int
) -> tuple[complex, float]:
    """Return the source part of ``dE_x/dz`` at a harmonic, and the index there.

    The field is ``Re sum_m A_m x e^{-i m w_b t}`` on one period of the base
    frequency ``w_b``; its polarisation comes from ``quadratic_polarisation`` on time
    samples, its phasor at ``harmonic w_b`` from the FFT, and the branch drive
    ``i S P`` from the source map; ``F_E`` turns that back into a field. Nothing
    from :mod:`solprop.crystal.limits` is used.
    """
    time = 2.0 * np.pi / _BASE_OMEGA * np.arange(_GRID_POINTS) / _GRID_POINTS
    analytic = sum(
        np.outer(np.exp(-1j * m * _BASE_OMEGA * time), amplitude * np.eye(3)[0])
        for m, amplitude in tones.items()
    )
    polarisation = quadratic_polarisation(
        medium.d_lab(orientation), np.real(np.asarray(analytic))
    )
    phasor = 2.0 * np.fft.ifft(polarisation, axis=0)[harmonic]
    omega = harmonic * _BASE_OMEGA
    branches = _branches(medium, orientation, omega)
    drive = 1j * (source_map(branches) @ phasor)
    return complex((branches.electric @ drive)[0]), float(branches.k_z[0] / (omega / C))


def test_coupled_wave_equations_equal_the_projected_equation_in_isotropic_limit() -> (
    None
):
    # SEP 8 section 4.11 (the coupled-wave equations "follow from the scalar
    # equation") against section 4.4: in an isotropic crystal with every wave along
    # x, the projected equation's source term at z = 0 is A_r' of
    # coupled_wave_derivative (all three equations: sum and both differences) and of
    # shg_derivative (harmonic and fundamental), with d_eff = d_xxx of the rotated
    # lab tensor. This fixes their absolute scale; shg_undepleted_intensity and
    # cascading_phase_rate are tested against the SHG ODE, so they are tied to
    # section 4.4 through it.
    medium, orientation = _isotropic_medium()
    d_xxx = float(medium.d_lab(orientation)[0, 0])
    a1, a2, a3 = 2e8 * np.exp(0.4j), 1e8 * np.exp(-0.9j), 3e8 * np.exp(0.5j)
    # Waves at 3, 5 and 8 w_b: bin 8 holds only 3 + 5, bin 3 only 8 - 5 and bin 5
    # only 8 - 3 (the other products land on 0, 2, 6, 10, 11, 13 and 16).
    tones = {3: a1, 5: a2, 8: a3}
    projected, indices = [], []
    for harmonic in (3, 5, 8):
        value, n = _projected_x_derivative(medium, orientation, tones, harmonic)
        projected.append(value)
        indices.append(n)
    limits = coupled_wave_derivative(
        0.0,
        np.array([a1, a2, a3]),
        omegas=(3 * _BASE_OMEGA, 5 * _BASE_OMEGA, 8 * _BASE_OMEGA),
        indices=(indices[0], indices[1], indices[2]),
        d_eff=d_xxx,
        mismatch=0.0,
    )
    # The 64-point transform's bound (time-domain products and projection), and the
    # branch vectors' eigen rounding.
    bound = fft_bound(_GRID_POINTS) + gamma(64)
    assert_within(limits, np.array(projected), bound, what="SFG and DFG")
    # SHG at 4 and 8 w_b: bin 8 holds only 4 + 4, bin 4 only 8 - 4.
    tones = {4: a1, 8: a2}
    fundamental, n_1 = _projected_x_derivative(medium, orientation, tones, 4)
    harmonic, n_2 = _projected_x_derivative(medium, orientation, tones, 8)
    limits = shg_derivative(
        0.0,
        np.array([a1, a2]),
        omega_1=4 * _BASE_OMEGA,
        n_1=n_1,
        n_2=n_2,
        d_eff=d_xxx,
        mismatch=0.0,
    )
    assert_within(limits, np.array([fundamental, harmonic]), bound, what="SHG")


_BASE_OMEGA = 2.0 * np.pi * C / 4.0e-6
"""The grid's base frequency, rad/s: waves at 3, 4, 5 and 8 times it (1.3 to 0.5 um)."""

_GRID_POINTS = 64
"""One period of the base frequency; the highest product, 10 times it, is below 32."""


@pytest.mark.parametrize(
    ("harmonics", "branch_indices", "kleinman"),
    [
        ((3, 5), (0, 0, 1), True),
        ((3, 5), (1, 0, 1), True),
        ((3, 5), (0, 1, 0), True),
        ((3, 5), (1, 1, 1), True),
        ((4, 4), (0, 0, 1), True),  # SHG: one input wave, the coefficient halved
        ((4, 4), (1, 1, 0), True),
        # An unsymmetrised lab tensor passed directly: pins that e_3 takes the
        # first (polarisation) index of d, which a symmetric tensor cannot.
        ((3, 5), (0, 1, 1), False),
        ((4, 4), (0, 0, 1), False),
    ],
)
def test_projected_equation_reproduces_the_sfg_coupled_wave_coefficient(
    harmonics: tuple[int, int], branch_indices: tuple[int, int, int], kleinman: bool
) -> None:
    # SEP 8 section 4.11 (the role of these limits) against section 4.4: the
    # polarisation of two plane waves on given branches, projected with the source
    # map, equals (w_3 / c) branch_coupling a_1 a_2 (half of it for SHG), in a
    # rotated uniaxial crystal at q = 0, without a scalar d_eff.
    medium = uniaxial_medium(
        one_pole_index(1.2, 0.1),
        one_pole_index(1.35, 0.11),
        random_kleinman_tensor(np.random.default_rng(11)),
    )
    orientation = CrystalOrientation.from_wave_normal(0.7, 0.4, 0.2)
    d_lab = (
        medium.d_lab(orientation)
        if kleinman
        else 1e-12 * np.random.default_rng(12).standard_normal((3, 6))
    )
    first, second = harmonics
    omega_1, omega_2 = first * _BASE_OMEGA, second * _BASE_OMEGA
    omega_3 = omega_1 + omega_2
    j1, j2, j3 = branch_indices
    e1 = _branches(medium, orientation, omega_1).electric[:, j1]
    e2 = _branches(medium, orientation, omega_2).electric[:, j2]
    branches_3 = _branches(medium, orientation, omega_3)
    e3 = branches_3.electric[:, j3]
    a1 = 2e8 * np.exp(0.4j)
    a2 = a1 if first == second else 1e8 * np.exp(-0.9j)
    # E(t) = Re(e1 a1 e^{-i w1 t} + e2 a2 e^{-i w2 t}) on one base period; for SHG
    # the one wave a1 e1.
    time = 2.0 * np.pi / _BASE_OMEGA * np.arange(_GRID_POINTS) / _GRID_POINTS
    analytic = np.outer(np.exp(-1j * omega_1 * time), e1 * a1)
    if first != second:
        analytic += np.outer(np.exp(-1j * omega_2 * time), e2 * a2)
    polarisation = quadratic_polarisation(d_lab, np.real(analytic))
    # The phasor at w_3: twice NumPy's ifft at its bin (the phasor convention of
    # tests/crystal/test_crystal_identities.py).
    phasor = 2.0 * np.fft.ifft(polarisation, axis=0)[first + second]
    drive = (source_map(branches_3) @ phasor)[j3]
    multiplicity = 0.5 if first == second else 1.0
    coupling = branch_coupling(d_lab, e_3=e3, e_1=e1, e_2=e2)
    expected = multiplicity * omega_3 / C * coupling * a1 * a2
    # Relative to the largest the drive could be: by Cauchy-Schwarz,
    # |sum d_ijk e3_i e1_j e2_k| <= ||d_ijk||_F |e3| |e1| |e2|. The 64-point
    # transform's bound covers the time-domain products and the projection; the
    # branch vectors are shared by both sides.
    largest = (
        omega_3
        / C
        * float(np.linalg.norm(expand_contracted(d_lab)))
        * float(np.linalg.norm(e1) * np.linalg.norm(e2) * np.linalg.norm(e3))
        * abs(a1 * a2)
    )
    assert abs(expected) > 1e-3 * largest  # a coupling allowed by symmetry
    assert_within(drive, expected, fft_bound(_GRID_POINTS), scale=largest)


# ---- Refusals ---------------------------------------------------------------------


def test_limits_refuse_invalid_arguments_by_name() -> None:
    # SEP 8 section 4.11's limits at the public boundary (AGENTS.md: validate once):
    # every refusal is a CrystalError naming the argument.
    good = {
        "omega_1": _OMEGA_1,
        "n_1": _N_1,
        "n_2": _N_2,
        "d_eff": _D_EFF,
        "mismatch": 1.0,
    }
    with pytest.raises(CrystalError, match="omegas"):
        coupled_wave_derivative(
            0.0,
            np.zeros(3, dtype=np.complex128),
            omegas=(1.0, 2.0, 4.0),
            indices=_INDICES,
            d_eff=_D_EFF,
            mismatch=0.0,
        )
    with pytest.raises(CrystalError, match="omegas must hold three values"):
        unchecked(coupled_wave_derivative)(
            0.0,
            np.zeros(3, dtype=np.complex128),
            omegas=(1.0, 2.0),
            indices=_INDICES,
            d_eff=_D_EFF,
            mismatch=0.0,
        )
    with pytest.raises(CrystalError, match="indices"):
        coupled_wave_derivative(
            0.0,
            np.zeros(3, dtype=np.complex128),
            omegas=_OMEGAS,
            indices=(1.6, -1.0, 1.6),
            d_eff=_D_EFF,
            mismatch=0.0,
        )
    with pytest.raises(CrystalError, match="amplitudes"):
        coupled_wave_derivative(
            0.0,
            np.array([np.nan, 0.0, 0.0], dtype=np.complex128),
            omegas=_OMEGAS,
            indices=_INDICES,
            d_eff=_D_EFF,
            mismatch=0.0,
        )
    with pytest.raises(CrystalError, match="amplitudes"):
        # Past the annotation checks, as production calls it.
        unchecked(shg_derivative)(0.0, np.zeros(3, dtype=np.complex128), **good)
    with pytest.raises(CrystalError, match="d_eff"):
        shg_derivative(
            0.0, np.zeros(2, dtype=np.complex128), **{**good, "d_eff": np.inf}
        )
    with pytest.raises(CrystalError, match="omega_1"):
        shg_derivative(
            0.0, np.zeros(2, dtype=np.complex128), **{**good, "omega_1": 0.0}
        )
    with pytest.raises(CrystalError, match="intensity_1"):
        shg_undepleted_intensity(**good, intensity_1=-1.0, length=1e-3)
    with pytest.raises(CrystalError, match="length"):
        shg_undepleted_intensity(**good, intensity_1=1.0, length=-1e-3)
    with pytest.raises(CrystalError, match="mismatch"):
        cascading_phase_rate(**{**good, "mismatch": 0.0}, amplitude_1=1e8)
    with pytest.raises(CrystalError, match="amplitude_1"):
        cascading_phase_rate(**good, amplitude_1=complex(np.inf, 0.0))
    with pytest.raises(CrystalError, match="pump_amplitude"):
        opa_gain_coefficient(
            omega_s=_OMEGA_S,
            omega_i=_OMEGA_I,
            n_s=_N_S,
            n_i=_N_I,
            d_eff=_D_EFF,
            pump_amplitude=complex(0.0, np.nan),
            mismatch=0.0,
        )
    vector = np.ones(3)
    with pytest.raises(CrystalError, match="e_1 must have shape"):
        unchecked(branch_coupling)(
            np.zeros((3, 6)), e_3=vector, e_1=np.zeros(2), e_2=vector
        )
    with pytest.raises(CrystalError, match="e_2 must be finite"):
        branch_coupling(
            np.zeros((3, 6)), e_3=vector, e_1=vector, e_2=np.array([0.0, np.inf, 0.0])
        )
    with pytest.raises(CrystalError, match="e_3 must be real"):
        unchecked(branch_coupling)(
            np.zeros((3, 6)), e_3=vector + 1e-3j, e_1=vector, e_2=vector
        )
    with pytest.raises(CrystalError, match="d_lab must have shape"):
        unchecked(branch_coupling)(np.zeros((3, 3)), e_3=vector, e_1=vector, e_2=vector)
    with pytest.raises(
        CrystalError, match=r"d_lab must be finite, got nan at index \(0, 0\)"
    ):
        branch_coupling(np.full((3, 6), np.nan), e_3=vector, e_1=vector, e_2=vector)


# --- The isotropic Kerr term (SEP 8 sections 4.10 and 4.11) -----------------------

_CHI3 = 1e-20
"""A Kerr coefficient, m^2/V^2: a test value."""

_KERR_OMEGA = 2.0 * np.pi * C / 1030e-9
"""A 1030 nm wave, rad/s."""

_N_O, _N_E = 1.7, 1.5
"""A uniaxial model crystal's ordinary and extraordinary indices, of a birefringence
that tilts the extraordinary field by about 0.12 rad at 45 degrees."""


def _uniaxial_branches(theta: float):
    """The model crystal's forward branches at q = 0 and the Kerr test frequency.

    Branch 0, the slow one, is ordinary (1.7 above every extraordinary index); branch 1
    is extraordinary.
    """
    frequencies = np.array([_KERR_OMEGA])
    zero = np.zeros(1)
    medium = uniaxial_medium(_N_O, _N_E)
    return forward_branches(
        medium.permittivity_lab(
            frequencies, CrystalOrientation.from_wave_normal(theta, 0.0)
        ),
        frequencies,
        zero,
        zero,
        separation_margin=_SEPARATION_MARGIN,
    )


def _walk_off(theta: float) -> tuple[float, float]:
    """The extraordinary index and walk-off angle at ``theta`` from the optic axis.

    In the principal frame ``k = (sin, 0, cos)``, ``D`` is along ``(cos, 0, -sin)`` and
    ``E = eps^-1 D = (cos / n_o^2, 0, -sin / n_e^2)``: ``E . D = 1 / n^2`` and
    ``|E x D| = sin cos |1 / n_o^2 - 1 / n_e^2|``, so ``tan rho = (n^2 / 2) sin 2 theta
    |1 / n_e^2 - 1 / n_o^2|``. ``D`` is transverse, so ``rho`` is also the field's tilt
    out of the plane normal to ``k``.
    """
    inverse = math.cos(theta) ** 2 / _N_O**2 + math.sin(theta) ** 2 / _N_E**2
    index = 1.0 / math.sqrt(inverse)
    rho = math.atan(
        0.5 * index**2 * math.sin(2.0 * theta) * abs(1.0 / _N_E**2 - 1.0 / _N_O**2)
    )
    return index, rho


def test_kerr_index_of_a_transverse_field_is_the_textbook_n2() -> None:
    # An isotropic wave of index n: its equal-flux field is a unit vector over sqrt(n)
    # (flux eps0 c n |E|^2 / 2 = eps0 c |a|^2 / 2), so |e|^4 = 1 / n^2 and both forms
    # are n2 = 3 chi3 / (4 eps0 c n^2), written out here. Class R: a handful of
    # roundings each side, 8 eps.
    for n in (1.0, 1.5, 2.3):
        written = 3.0 * _CHI3 / (4.0 * EPS0 * C * n**2)
        for direction in (np.array([1.0, 0.0, 0.0]), np.array([0.6, -0.8, 0.0])):
            found = kerr_index(_CHI3, field=direction / math.sqrt(n))
            assert found == pytest.approx(written, rel=gamma(8))
        assert kerr_index_transverse(_CHI3, index=n) == pytest.approx(
            written, rel=gamma(8)
        )
    # Either sign: a negative chi3 is self-defocusing, and zero is no term.
    assert kerr_index(-_CHI3, field=np.array([1.0, 0.0, 0.0])) < 0.0
    assert kerr_index(0.0, field=np.array([1.0, 0.0, 0.0])) == 0.0


@pytest.mark.parametrize("theta", [0.3, math.pi / 4, 1.2])
def test_kerr_index_of_an_extraordinary_branch_grows_as_the_walk_off(
    theta: float,
) -> None:
    # A tilted uniaxial crystal at q = 0: the extraordinary branch's equal-flux field
    # carries E_z, tilted by the walk-off rho out of the transverse plane. Its axial
    # flux is |S| cos rho with |S| = n |E|^2 cos rho / (2 Z0) (only E's component
    # normal to k makes H), so |e|^2 = 1 / (n cos^2 rho) and the Kerr index is the
    # transverse value with the branch's phase index over cos^4 rho. The ordinary
    # branch is transverse and the two forms agree. The branches come from the
    # crystal package's root solve, the reference from the closed forms above.
    # Class R on the closed forms; the root solve's eigenvectors carry a few hundred
    # eps (normalised products of 3 x 3 eigenproblem roundings): 1e-13 relative,
    # measured below 2e-15 on every comparison.
    index, rho = _walk_off(theta)
    branches = _uniaxial_branches(theta)
    fields = branches.electric[0]
    n_found = branches.k_z[0] * C / _KERR_OMEGA
    assert n_found[0] == pytest.approx(_N_O, rel=1e-13)
    assert n_found[1] == pytest.approx(index, rel=1e-13)
    # The ordinary field is transverse; the extraordinary one tilted by rho.
    assert abs(fields[2, 0]) <= 1e-15
    tilt = math.asin(abs(fields[2, 1]) / float(np.linalg.norm(fields[:, 1])))
    assert tilt == pytest.approx(rho, rel=1e-13)
    ordinary = kerr_index(_CHI3, field=fields[:, 0])
    assert ordinary == pytest.approx(
        kerr_index_transverse(_CHI3, index=_N_O), rel=1e-13
    )
    extraordinary = kerr_index(_CHI3, field=fields[:, 1])
    assert extraordinary == pytest.approx(
        kerr_index_transverse(_CHI3, index=index) / math.cos(rho) ** 4, rel=1e-13
    )
    # The transverse components alone make the transverse value, short by cos^4 rho:
    # what a Kerr term on E_x and E_y alone would apply. The 1e-13 of each index
    # over the difference, 1 / cos^4 rho - 1 >= 0.024 here: 1e-11 (measured 7e-15).
    transverse = fields[:, 1].copy()
    transverse[2] = 0.0
    assert extraordinary / kerr_index(_CHI3, field=transverse) - 1.0 == pytest.approx(
        1.0 / math.cos(rho) ** 4 - 1.0, rel=1e-11
    )


@pytest.mark.parametrize("theta", [0.3, math.pi / 4])
def test_kerr_phase_rate_is_the_projected_cubic_of_one_wave(theta: float) -> None:
    # The rate derived anew from the propagation equation of SEP 8 section 4.4,
    # a' = i k_z a + (i w / (2 eps0 c)) e . P~ (optics convention), with the cubic
    # formed on time samples of E = e Re[a exp(-i w t)] over one period and its
    # phasor at w taken by a sum: P~ = (2 / N) sum_m P(t_m) exp(+i w t_m), exact for
    # N > 6 (the cubic reaches 3 w). The phasor of (E.E) E at w is (3/4) |e|^2 |a|^2 a
    # e, so a' / a - i k_z = i (3 w chi3 |e|^4 / (8 c)) |a|^2: a phase rate, which with
    # I = eps0 c |a|^2 / 2 is (w / c) kerr_index I. Both branches of the crystal at
    # two angles (the extraordinary field has E_z at each); a complex amplitude with
    # a phase of 0.7 rad, so that a conjugated phasor would show. Class R: the sum
    # over N = 16 samples of products of a few roundings each, 64 eps relative
    # (measured below 1 eps).
    samples = 16
    t = np.arange(samples) * (2.0 * np.pi / _KERR_OMEGA) / samples
    amplitude = 3e8 * np.exp(0.7j)
    intensity = 0.5 * EPS0 * C * abs(amplitude) ** 2
    for column in range(2):
        e = _uniaxial_branches(theta).electric[0, :, column]
        field = e[:, None] * np.real(amplitude * np.exp(-1j * _KERR_OMEGA * t))
        cubic = EPS0 * _CHI3 * np.sum(field * field, axis=0) * field
        phasor = (2.0 / samples) * np.sum(cubic * np.exp(1j * _KERR_OMEGA * t), axis=1)
        derivative = 1j * _KERR_OMEGA / (2.0 * EPS0 * C) * (e @ phasor)
        ratio = derivative / amplitude
        rate = kerr_phase_rate(_CHI3, field=e, intensity=intensity, omega=_KERR_OMEGA)
        assert rate > 0.0  # self-focusing: the phase advances for chi3 > 0
        assert abs(ratio.real) <= gamma(64) * rate
        assert ratio.imag == pytest.approx(rate, rel=gamma(64))


def test_kerr_limits_refuse_invalid_arguments_by_name() -> None:
    field = np.array([1.0, 0.0, 0.0])
    good = {"field": field, "intensity": 1e14, "omega": _KERR_OMEGA}
    for chi3 in (np.nan, np.inf, True, 1e-20 + 0j):
        with pytest.raises(CrystalError, match="chi3 must be finite and real"):
            unchecked(kerr_index)(chi3, field=field)
        with pytest.raises(CrystalError, match="chi3 must be finite and real"):
            unchecked(kerr_index_transverse)(chi3, index=1.5)
        with pytest.raises(CrystalError, match="chi3 must be finite and real"):
            unchecked(kerr_phase_rate)(chi3, **good)
    with pytest.raises(CrystalError, match="field must have shape"):
        unchecked(kerr_index)(_CHI3, field=np.ones(2))
    with pytest.raises(CrystalError, match="field must be finite"):
        kerr_index(_CHI3, field=np.array([0.0, np.nan, 0.0]))
    with pytest.raises(CrystalError, match="field must be real"):
        unchecked(kerr_phase_rate)(_CHI3, **{**good, "field": field + 1e-3j})
    for index in (0.0, -1.5, np.nan):
        with pytest.raises(CrystalError, match="index"):
            kerr_index_transverse(_CHI3, index=index)
    for intensity in (-1.0, np.inf):
        with pytest.raises(CrystalError, match="intensity"):
            kerr_phase_rate(_CHI3, **{**good, "intensity": intensity})
    for omega in (0.0, -1.0, np.nan):
        with pytest.raises(CrystalError, match="omega"):
            kerr_phase_rate(_CHI3, **{**good, "omega": omega})


@pytest.mark.parametrize("theta", [0.3, math.pi / 4])
def test_kerr_cross_phase_rate_is_the_projected_cubic_of_two_waves(
    theta: float,
) -> None:
    # As the self-phase test above, with a pump at w and a probe at 2 w formed together
    # on time samples over the pump's period (N = 32 > 12: the cubic reaches 6 w).
    # The part of the cubic linear in the probe w(t) is its derivative along w,
    # (s.s) w + 2 (s.w) s with s(t) the pump, formed on the samples (no difference of
    # large cubics); its phasor at 2 w, projected, gives the probe's phase rate. At
    # 2 w no other product is linear in the probe (a conjugated probe with two pumps
    # lands at zero frequency). The pairs: pump and probe on the two branches
    # (orthogonal fields, E_z on the extraordinary one), on one branch (parallel:
    # three times the orthogonal bracket), and two arbitrary real fields (neither).
    # Class R: sums of 32 samples of products of a few roundings, 64 eps relative
    # (measured below 1 eps).
    samples = 32
    omega = _KERR_OMEGA
    t = np.arange(samples) * (2.0 * np.pi / omega) / samples
    pump, probe = 3e8 * np.exp(0.7j), 1e7 * np.exp(-1.1j)
    fields = _uniaxial_branches(theta).electric[0]
    pairs = [
        (fields[:, 0], fields[:, 1]),
        (fields[:, 1], fields[:, 0]),
        (fields[:, 1], fields[:, 1]),
        (np.array([0.3, -0.5, 0.2]), np.array([0.4, 0.1, -0.6])),
    ]
    for e_p, e in pairs:
        strong = e_p[:, None] * np.real(pump * np.exp(-1j * omega * t))
        weak = e[:, None] * np.real(probe * np.exp(-2j * omega * t))
        linear = (
            np.sum(strong * strong, axis=0) * weak
            + 2.0 * np.sum(strong * weak, axis=0) * strong
        )
        exchange = EPS0 * _CHI3 * linear
        phasor = (2.0 / samples) * np.sum(exchange * np.exp(2j * omega * t), axis=1)
        derivative = 1j * 2.0 * omega / (2.0 * EPS0 * C) * (e @ phasor)
        ratio = derivative / probe
        rate = kerr_cross_phase_rate(
            _CHI3,
            field=e,
            pump_field=e_p,
            pump_intensity=0.5 * EPS0 * C * abs(pump) ** 2,
            omega=2.0 * omega,
        )
        assert rate > 0.0
        assert abs(ratio.real) <= gamma(64) * rate
        assert ratio.imag == pytest.approx(rate, rel=gamma(64))
    # Cross-phase is twice self-phase for one field (the textbook factor of two).
    e = fields[:, 1]
    cross = kerr_cross_phase_rate(
        _CHI3, field=e, pump_field=e, pump_intensity=1e15, omega=omega
    )
    own = kerr_phase_rate(_CHI3, field=e, intensity=1e15, omega=omega)
    assert cross == pytest.approx(2.0 * own, rel=gamma(16))
    # Orthogonal fields (ordinary and extraordinary): a third of the value for a pump
    # of the same flux and field length along the probe's own field.
    ordinary, extraordinary = fields[:, 0], fields[:, 1]
    assert abs(ordinary @ extraordinary) <= 1e-15
    aligned = ordinary * math.sqrt(
        (extraordinary @ extraordinary) / (ordinary @ ordinary)
    )
    orthogonal, parallel = (
        kerr_cross_phase_rate(
            _CHI3,
            field=ordinary,
            pump_field=pump_field,
            pump_intensity=1e15,
            omega=omega,
        )
        for pump_field in (extraordinary, aligned)
    )
    assert orthogonal == pytest.approx(parallel / 3.0, rel=gamma(16))


def test_kerr_cross_phase_rate_refuses_invalid_arguments_by_name() -> None:
    field = np.array([1.0, 0.0, 0.0])
    good = {
        "field": field,
        "pump_field": field,
        "pump_intensity": 1e14,
        "omega": _KERR_OMEGA,
    }
    for chi3 in (np.nan, np.inf, True, 1e-20 + 0j):
        with pytest.raises(CrystalError, match="chi3 must be finite and real"):
            unchecked(kerr_cross_phase_rate)(chi3, **good)
    for name in ("field", "pump_field"):
        with pytest.raises(CrystalError, match=f"{name} must have shape"):
            unchecked(kerr_cross_phase_rate)(_CHI3, **{**good, name: np.ones(2)})
        with pytest.raises(CrystalError, match=f"{name} must be real"):
            unchecked(kerr_cross_phase_rate)(_CHI3, **{**good, name: field + 1e-3j})
        with pytest.raises(CrystalError, match=f"{name} must be finite"):
            kerr_cross_phase_rate(_CHI3, **{**good, name: np.array([0.0, np.nan, 0.0])})
    for intensity in (-1.0, np.inf):
        with pytest.raises(CrystalError, match="pump_intensity"):
            kerr_cross_phase_rate(_CHI3, **{**good, "pump_intensity": intensity})
    for omega in (0.0, -1.0, np.nan):
        with pytest.raises(CrystalError, match="omega"):
            kerr_cross_phase_rate(_CHI3, **{**good, "omega": omega})
