# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check the continued escaped-electron current against oracles (SEP 60 T1-T8).

Every case attaches a manufactured atom to an assembled capillary problem
(``tests/edge_source_cases.py``): a remainder ``S``, a driving field ``E_d`` and an
escaped norm ``n``, the same on every node, so no atomic provider runs. Tolerances
are absolute, in the units of the source after the current factor and the spectral
collar, and each is formed from the implementation's own per-bin rounding budget and
alias diagnostic of the same evaluation (SEP 60 section 7.1), with the oracle's own
error where it has one. T3, the weight's identity, is in
``tests/translate/test_tdse_window.py``.
"""

import dataclasses
import math
from typing import Any

import mpmath
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import constants
from tests.edge_source_cases import EPS, EdgeCase, make_case
from tests.edge_source_cases import evaluate as evaluate_case

from solprop.backends.numpy_ref.passes.plasma import held_plasma_spectrum, plasma_scan
from solprop.backends.numpy_ref.passes.transforms import project
from solprop.backends.tdse_source import (
    atomic_continuation_source,
    atomic_edge_source,
    atomic_sources,
    project_atomic_sources,
)
from solprop.exceptions import BackendError
from solprop.grid import planck_taper, planck_taper_derivative
from solprop.nonlinear.optmat_rates import OptmatRate
from solprop.nonlinear.responses import PlasmaResponse
from solprop.nonlinear.tdse import TDSEAtomicWindow
from solprop.translate.responses import plasma_coefficients
from solprop.translate.routes import TDSESource, tdse_of
from solprop.translate.tdse import (
    CONTINUATION_WEIGHT_ERROR,
    AtomicWindowRecord,
    TDSEDescriptor,
    TDSEResult,
    waveform_identity,
)

K = constants.e**2 / constants.m_e
"""``e^2 / m_e`` in C^2/kg, from CODATA and not from the package's own constant."""

E0 = 2.0e10
"""Field amplitude in V/m (about 5e13 W/cm^2); every source is linear in it."""

N0 = 7.0e-4
"""Escaped norm at the end of the pulse; the argon measurement's order (SEP 60 4.4)."""

OMEGA0 = 2 * math.pi * constants.c / 800e-9
"""Carrier angular frequency in rad/s."""


def evaluate(*arguments: Any, **keywords: Any) -> Any:
    """Assemble a case's source; the evaluation's optional parts are read untyped."""
    return evaluate_case(*arguments, **keywords)


def window_of(case: EdgeCase) -> AtomicWindowRecord:
    """Return the case's atomic window, which every case here has."""
    window = case.descriptor.atomic_window
    assert window is not None
    return window


def gate_of(case: EdgeCase) -> np.ndarray:
    """Return the case's source gate on the lattice."""
    gate = case.descriptor.source_gate()
    assert gate is not None
    return gate


def weight_of(case: EdgeCase) -> np.ndarray:
    """Return the weight ``c`` of the case's continued source."""
    weight = case.descriptor.continuation_weight()
    assert weight is not None
    return weight


def continued(duration: float, taper: float = 5e-15) -> TDSEAtomicWindow:
    """Return a window that continues the escaped electrons."""
    return TDSEAtomicWindow(duration, taper, "escaped_electrons")


def held(duration: float, taper: float = 5e-15) -> TDSEAtomicWindow:
    """Return the same window with the held source of SEP 26."""
    return TDSEAtomicWindow(duration, taper, "none")


def field(case: EdgeCase) -> np.ndarray:
    """Return a smooth field of compact support that outlasts every window.

    A carrier at 800 nm under a Planck bump, one for ``|t| <= 35 fs`` and zero
    beyond 50 fs: at full strength after each window's end and through the lattice
    collar's taper, which starts at 30 fs, and zero before the lattice ends.
    """
    times = case.times
    bump = planck_taper(times, -50e-15, -35e-15, 35e-15, 50e-15)
    return E0 * bump * np.cos(OMEGA0 * times)


def rising_norm(case: EdgeCase, start: float, stop: float) -> np.ndarray:
    """Return a norm rising smoothly from zero at ``start`` to ``N0`` at ``stop``."""
    times = case.times
    return N0 * planck_taper(times, start, stop, 1.0, 2.0)


def antiderivative(rate: np.ndarray, spacing: float) -> np.ndarray:
    """Integrate a smooth rate of compact support on the lattice, from its start.

    The exact antiderivative of the rate's trigonometric interpolant: its mean
    integrates to a ramp and every other bin is divided by ``i omega`` (the Nyquist
    bin, which has no antiderivative on the lattice, is at rounding for a resolved
    rate and is dropped).
    """
    samples = rate.size
    spectrum = np.fft.rfft(rate)
    omega = 2 * np.pi * np.fft.rfftfreq(samples, spacing)
    mean = spectrum[0].real / samples
    spectrum[0] = 0.0
    spectrum[1:-1] /= 1j * omega[1:-1]
    spectrum[-1] = 0.0
    total = np.fft.irfft(spectrum, n=samples) + mean * spacing * np.arange(samples)
    return total - total[0]


def windowed_atom(case: EdgeCase, norm: np.ndarray, drive: np.ndarray) -> np.ndarray:
    """Return the current of an atom whose only response is its escaped electrons.

    With an atomic window the provider is driven by the gated field, so the
    current's rate is ``(e^2/m_e) n g E_d`` (SEP 60 P2); without one it is driven by
    the field itself, and the rate is ``(e^2/m_e) n E_d``.
    """
    gate = case.descriptor.source_gate()
    rate = K * norm * drive if gate is None else K * norm * gate * drive
    return antiderivative(rate, case.grid.dt_fine)


def over_i_omega(case: EdgeCase, rate: np.ndarray) -> np.ndarray:
    """Return a rate's raw coarse spectrum over ``i omega``, zero off the band."""
    active = case.active
    spectrum = np.zeros(case.omega.size, dtype=complex)
    spectrum[active] = case.raw_dft(rate)[active] / (1j * case.omega[active])
    return spectrum


def collared(case: EdgeCase, values: np.ndarray) -> np.ndarray:
    """Apply the spectral collar, the frame of every budget and diagnostic."""
    return values * case.problem.grids.omega_window


def band_norm(case: EdgeCase, values: np.ndarray) -> float:
    """Return the 2-norm over the active bins."""
    return float(np.linalg.norm(values[..., case.active]))


def record(evaluation) -> dict:
    """Return the continuation's diagnostic record."""
    return evaluation.diagnostics["continuation"]


# --- T1: a zero norm is the held source, bit for bit ---------------------------------


def test_t1_a_zero_norm_gives_the_held_source_exactly():
    plain, term = make_case(window=held(40e-15)), make_case(window=continued(40e-15))
    drive = field(term)
    remainder = (
        1e-3 * np.sin(2.1e15 * term.times) * np.exp(-((term.times / 9e-15) ** 2))
    )
    reference = evaluate(plain, remainder, fields=drive)
    zero = evaluate(term, remainder, fields=drive, escaped=np.zeros_like(drive))
    assert plain.descriptor.identity != term.descriptor.identity
    assert "continuation" not in reference.diagnostics
    assert_array_equal(zero.source, reference.source)
    bands = record(zero)["bands"]
    assert bands["active"]["term_norm"] == 0.0
    assert bands["active"]["alias_difference"] == 0.0
    assert bands["active"]["alias_relative"] is None
    assert (
        bands["active"]["alias_relative_reason"] == "denominator below rounding floor"
    )
    assert record(zero)["nodes"]["norm_rise"] == [None] * 4
    # The edge term's own record is the held source's.
    assert zero.diagnostics["edge"] == reference.diagnostics["edge"]


# --- T2: the source does not depend on the window -------------------------------------


def test_t2_a_settled_norm_gives_the_windowless_source_for_every_window():
    """SEP 60 P2, with a norm that rises inside every plateau and then stays.

    The oracle is ``(e^2/m_e) DFT[g_L n E_d] / (i omega)``, the continuous source of
    the same atom on the whole lattice. Each evaluation is held to four of its own
    rounding budgets plus its alias diagnostic (the windowless one has no term and
    no alias entry): one budget for the evaluation, one for the oracle, a matched
    computation of the same spectrum (SEP 25, class R), and two for the transform
    pair that builds the manufactured current. The last two are an allowance, not
    a bound: the pair acts on the ungated current, whose norm the evaluation's
    budget does not bound. The measured error is four orders below the tolerance,
    so the allowance does not decide the test.
    """
    whole = make_case()
    drive = field(whole)
    norm = rising_norm(whole, -8e-15, 6e-15)
    collar = whole.problem.grids.t_window_fine
    oracle = whole.to_source(over_i_omega(whole, K * collar * norm * drive))
    scale = band_norm(whole, collared(whole, oracle))
    windowless = evaluate(whole, windowed_atom(whole, norm, drive), fields=drive)
    allowed = 4 * band_norm(whole, windowless.budget)
    assert band_norm(whole, collared(whole, windowless.source - oracle)) <= allowed
    sources = []
    for duration in (30e-15, 40e-15, 50e-15):
        case = make_case(window=continued(duration))
        window = window_of(case)
        inside = np.zeros(case.grid.n_to)
        inside[window.first : window.last + 1] = norm[window.first : window.last + 1]
        result = evaluate(
            case, windowed_atom(case, norm, drive), fields=drive, escaped=inside
        )
        entry = record(result)["bands"]["active"]
        allowed = 4 * band_norm(case, result.budget) + entry["alias_difference"]
        error = band_norm(case, collared(case, result.source - oracle))
        assert error <= allowed
        # The tolerance is far below the term, which is most of the source.
        assert allowed < 1e-6 * scale and entry["term_norm"] > 0.1 * scale
        assert record(result)["nodes"]["norm_rise"] == [0.0] * 4
        sources.append(result.source)
        # The held source of the same window is not the windowless one.
        plain = make_case(window=held(duration))
        without = evaluate(plain, windowed_atom(plain, norm, drive), fields=drive)
        assert band_norm(plain, collared(plain, without.source - oracle)) > 0.2 * scale
    for other in sources[1:]:
        assert band_norm(whole, collared(whole, other - sources[0])) < 1e-6 * scale


# --- T4: linear in the norm and the field; density and scale enter once ---------------


def test_t4_the_term_is_linear_and_carries_density_and_scale_once():
    case = make_case(window=continued(40e-15))
    drive = field(case)
    norm = rising_norm(case, -8e-15, 6e-15)
    weight = weight_of(case)
    silent = np.zeros(case.grid.n_to)
    base = evaluate(case, silent, fields=drive, escaped=norm)
    oracle = case.to_source(over_i_omega(case, K * weight * norm * drive))
    # Two rounding budgets: the evaluation's, and one for the oracle, a matched
    # computation of the same expression from the same operands (SEP 25, class R).
    budget = 2 * band_norm(case, base.budget)
    assert band_norm(case, collared(case, base.source - oracle)) <= budget
    assert budget < 1e-9 * band_norm(case, collared(case, oracle))
    # Powers of two scale every operand exactly.
    doubled_norm = evaluate(case, silent, fields=drive, escaped=2 * norm)
    assert_array_equal(doubled_norm.source, 2 * base.source)
    halved_field = evaluate(case, silent, fields=0.5 * drive, escaped=norm)
    assert_array_equal(halved_field.source, 0.5 * base.source)
    dense = evaluate(case, silent, fields=drive, escaped=norm, density=4.0)
    assert_array_equal(dense.source, 4 * base.source)
    # Additivity, within the budgets of the three evaluations.
    other_norm = N0 * planck_taper(case.times, -3e-15, 9e-15, 1.0, 2.0)
    other_field = E0 * np.sin(1.7e15 * case.times) * (np.abs(case.times) < 45e-15)
    for first, second in (
        ((drive, norm), (drive, other_norm)),
        ((drive, norm), (other_field, norm)),
    ):
        parts = [
            evaluate(case, silent, fields=f, escaped=n) for f, n in (first, second)
        ]
        both_fields = first[0] if first[0] is second[0] else first[0] + second[0]
        both_norms = first[1] if first[1] is second[1] else first[1] + second[1]
        total = evaluate(case, silent, fields=both_fields, escaped=both_norms)
        allowed = sum(band_norm(case, one.budget) for one in (*parts, total))
        difference = total.source - parts[0].source - parts[1].source
        assert band_norm(case, collared(case, difference)) <= allowed


def test_t4_the_remainder_scale_enters_once():
    case = make_case(window=continued(40e-15))
    scaled = dataclasses.replace(
        case,
        problem=_with_scale(case, 0.25),
    )
    drive, norm = field(case), rising_norm(case, -8e-15, 6e-15)
    silent = np.zeros(case.grid.n_to)
    base = evaluate(case, silent, fields=drive, escaped=norm)
    quarter = evaluate(scaled, silent, fields=drive, escaped=norm)
    assert_array_equal(quarter.source, 0.25 * base.source)


def _with_scale(case: EdgeCase, scale: float):
    """Return the case's problem with another remainder scale in its descriptor."""
    source = tdse_of(case.problem.route)
    assert source is not None
    response = dataclasses.replace(case.descriptor.response, remainder_scale=scale)
    descriptor = TDSEDescriptor.from_response(response, case.grid)
    return dataclasses.replace(
        case.problem,
        route=dataclasses.replace(
            case.problem.route,
            tdse=TDSESource(
                descriptor=descriptor, current_numerator=source.current_numerator
            ),
        ),
    )


# --- T5: the plasma susceptibility at the driving frequency ---------------------------


def test_t5_a_constant_norm_gives_the_plasma_susceptibility_at_the_carrier():
    """SEP 60 P4: sign and magnitude, through the current's own factor.

    With no response inside the window and a constant norm, the term at the carrier's
    bin is the source of the polarisation ``-eps0 (omega_p^2 / omega_0^2) c E`` taken
    through the polarisation's prefactor, an independent path: ``omega_p^2 = rho n
    e^2 / (eps0 m_e)``. The identity is exact on the lattice at that bin, so the
    tolerance is rounding alone: the term's budget there and as much again for the
    oracle, one transform of the same samples (SEP 25, class R).
    """
    case = make_case(window=continued(40e-15))
    grids = case.problem.grids
    index = int(np.argmin(np.abs(case.omega - OMEGA0)))
    omega = float(case.omega[index])
    assert case.active[index]
    drive = E0 * np.cos(omega * case.times)
    silent = np.zeros(case.grid.n_to)
    term = evaluate(case, silent, fields=drive, escaped=np.full(case.grid.n_to, N0))
    weight = weight_of(case)
    density = case.bundle.density
    plasma_frequency_squared = (
        density * N0 * constants.e**2 / (constants.epsilon_0 * constants.m_e)
    )
    susceptibility = -plasma_frequency_squared / omega**2
    polarisation = constants.epsilon_0 * susceptibility * weight * drive
    nodal = np.broadcast_to(
        polarisation, (case.problem.transform.n_nodes, 1, grids.n_to)
    )
    projected = project(
        nodal, case.problem.transform.projection, case.bundle.taper_scale, 1
    )
    expected = case.prefactor * np.fft.rfft(projected, axis=-1)[..., grids.crop_index]
    error = abs(term.source[0, 0, index] - expected[0, 0, index])
    collar = float(grids.omega_window[index])
    assert collar * error <= 2 * float(term.budget[0, 0, index])
    assert error < 1e-12 * abs(expected[0, 0, index])
    # A quarter cycle behind the field: the current's spectrum at the carrier is
    # -i times a positive number times the field's, for a positive norm.
    current = term.part.continuation[0, 0, index]
    drive_bin = case.raw_dft(weight * drive)[index]
    assert (current / drive_bin).imag < 0
    assert abs((current / drive_bin).real) < 1e-9 * abs(current / drive_bin)


# --- T6: the rate route's Drude current of a frozen fraction --------------------------


def test_t6_the_term_is_the_held_drude_current_of_a_frozen_fraction():
    """SEP 60 section 6, option C, as an oracle.

    ``plasma_scan`` integrates ``(e^2/m_e) f E`` for a frozen fraction ``f = n``
    with the trapezoid; driven by ``(1 - g^2) Theta E_d`` and held at the lattice
    collar as SEP 27 holds a current, it is the term. The trapezoid's error is at
    most ``T dt^2 max|f''| / 12`` at every sample, ``T`` the lattice period, and the
    held transform of an error ``d`` is at most ``d (N + sum|g_L'| / omega_lo)`` per
    bin.
    """
    case = make_case(window=continued(40e-15))
    grids, transform = case.problem.grids, case.problem.transform
    samples, spacing = case.grid.n_to, case.grid.dt_fine
    drive = field(case)
    collar = case.grid.t_collar
    breakpoints = (collar.zero_low, collar.one_low, collar.one_high, collar.zero_high)
    whole = planck_taper(case.times, *breakpoints)
    slope = planck_taper_derivative(case.times, *breakpoints)
    gate = gate_of(case)
    centre = 0.0
    driven = np.where(case.times >= centre, (1.0 - gate * gate) * drive, 0.0)
    compiled = plasma_coefficients(
        PlasmaResponse("Ar", OptmatRate("Ar", 800e-9)), (1e9, 1e11), z_max=1.0
    )
    nodes = transform.n_nodes
    _, current = plasma_scan(
        np.broadcast_to(driven, (nodes, 1, samples)).copy(),
        np.zeros((nodes, samples)),
        compiled,
        preionisation=N0,
        dt=spacing,
    )
    # A polarisation-equivalent spectrum per unit density: through the prefactor.
    taper = case.bundle.taper_scale
    held_current = held_plasma_spectrum(
        project(whole * current, transform.projection, taper, 1),
        project(slope * current, transform.projection, taper, 1),
        case.omega,
        grids.crop_index,
        case.active,
    )
    oracle = case.prefactor * case.bundle.density * held_current
    term = evaluate(
        case,
        np.zeros(samples),
        fields=drive,
        escaped=np.full(samples, N0),
    )
    omega = 2 * np.pi * np.fft.rfftfreq(samples, spacing)
    curvature = np.fft.irfft(-(omega**2) * np.fft.rfft(K * N0 * driven), n=samples)
    sample_error = (
        samples * spacing * spacing**2 * float(np.max(np.abs(curvature))) / 12
    )
    omega_lo = float(np.min(case.omega[case.active]))
    per_bin = sample_error * (samples + float(np.sum(np.abs(slope))) / omega_lo)
    quadrature = np.abs(case.to_source(np.full(case.omega.size, per_bin)))
    allowed = band_norm(case, collared(case, quadrature)) + band_norm(case, term.budget)
    error = band_norm(case, collared(case, term.source - oracle))
    scale = band_norm(case, collared(case, term.source))
    assert error <= allowed
    # Second order in the spacing at the carrier: (omega_0 dt)^2 / 12 = 3.6e-4.
    assert error < 1e-3 * scale


# --- T7: the rounding bound and the alias diagnostic ----------------------------------


def _mp_edge(time: float, outer: float, inner: float):
    """Evaluate one Planck edge in extended precision at a lattice time."""
    width = mpmath.mpf(inner) - mpmath.mpf(outer)
    x = mpmath.mpf(time)
    return 1 / (1 + mpmath.exp(width / (x - outer) + width / (x - inner)))


def test_t7_the_weight_bound_holds_against_extended_precision():
    case = make_case(window=continued(40e-15, 2e-15))
    descriptor = case.descriptor
    weight, bound = (
        weight_of(case),
        descriptor.continuation_weight_error(),
    )
    assert bound is not None
    _, _, one_high, zero_high = window_of(case).gate
    collar = case.grid.t_collar
    worst = 0.0
    with mpmath.workprec(200):
        for index in np.flatnonzero(case.times > one_high):
            time = float(case.times[index])
            gate = _mp_edge(time, zero_high, one_high) if time < zero_high else 0
            if time <= collar.one_high:
                whole = mpmath.mpf(1)
            else:
                whole = _mp_edge(time, collar.zero_high, collar.one_high)
            exact = whole * (1 - gate * gate)
            error = float(abs(mpmath.mpf(float(weight[index])) - exact))
            assert error <= bound[index] == CONTINUATION_WEIGHT_ERROR
            worst = max(worst, error)
    assert np.all(bound[case.times <= one_high] == 0.0)
    assert np.all(weight[case.times <= one_high] == 0.0)
    # Measured over every sample after the plateau: 1.3 units of machine epsilon
    # at worst, against the bound of eight.
    assert 0.0 < worst < CONTINUATION_WEIGHT_ERROR


@pytest.mark.parametrize("fft_size", ["pow2", "smooth"])
def test_t7_the_rounding_budget_bounds_the_term_at_every_checked_bin(fft_size):
    """The term from exact arithmetic on the same operands, at seven active bins.

    The weight, norm, field, projection and factors are the implementation's own
    doubles, combined and transformed in 200-bit arithmetic: what remains is the
    rounding of the products, the node reduction, the transform, the division by
    ``i omega`` and the factor, which the per-bin bound of SEP 60 section 4.6 covers.
    The weight's own evaluation error is held separately above.
    """
    case = make_case(window=continued(40e-15), fft_size=fft_size)
    grids, transform = case.problem.grids, case.problem.transform
    samples = case.grid.n_to
    drive = field(case)
    norm = rising_norm(case, -8e-15, 6e-15)
    term = evaluate(case, np.zeros(samples), fields=drive, escaped=norm)
    weight = weight_of(case)
    part = term.part
    bounds = part.continuation_bounds[0] + part.continuation_bounds[1]
    factor = term.source / np.where(part.continuation == 0, 1.0, part.continuation)
    indices = np.flatnonzero(case.active)[:: max(1, int(case.active.sum()) // 7)]
    with mpmath.workprec(200):
        scale = mpmath.mpf(case.bundle.density) * mpmath.mpf(K)
        column = sum(
            mpmath.mpf(float(value)) for value in transform.projection[0]
        ) / mpmath.mpf(case.bundle.taper_scale)
        values = [
            scale
            * column
            * mpmath.mpf(float(c))
            * mpmath.mpf(float(n))
            * mpmath.mpf(float(e))
            for c, n, e in zip(weight, norm, drive, strict=True)
        ]
        live = [index for index, value in enumerate(values) if value != 0]
        for index in indices:
            fine = int(grids.crop_index[index])
            step = -2 * mpmath.pi * fine / samples
            total = sum(values[n] * mpmath.expj(step * n) for n in live)
            exact = total / (1j * mpmath.mpf(float(case.omega[index])))
            exact *= mpmath.mpc(complex(factor[0, 0, index]))
            collar = float(grids.omega_window[index])
            error = collar * abs(complex(exact) - term.source[0, 0, index])
            allowed = float(bounds[0, 0, index])
            assert error <= allowed
            assert allowed < 1e-8 * collar * abs(term.source[0, 0, index])


def test_t7_the_alias_diagnostic_falls_faster_than_fourth_order():
    """A settled norm leaves the tapers' alias, which no power of the spacing bounds.

    A 1 fs taper is resolved by 9, 18 and 36 samples at refinements 2, 4 and 8. Each
    halving of the spacing must cut the diagnostic by more than 16, the factor of a
    fourth-order error, until it reaches the term's rounding floor.
    """
    relative, floors = [], []
    for refinement in (2, 4, 8):
        case = make_case(window=continued(40e-15, 1e-15), refinement=refinement)
        samples = case.grid.n_to
        term = evaluate(
            case, np.zeros(samples), fields=field(case), escaped=np.full(samples, N0)
        )
        entry = record(term)["bands"]["active"]
        relative.append(entry["alias_difference"] / entry["term_norm"])
        floors.append(entry["term_floor"] / entry["term_norm"])
    assert relative[0] > 1e-6
    for coarse, fine, floor in zip(relative, relative[1:], floors[1:], strict=False):
        assert fine < max(coarse / 16, floor)
    assert relative[-1] < 1e-9


# --- T8: a norm still rising through the trailing taper -------------------------------


def test_t8_a_rising_norm_leaves_exactly_the_missing_rate_and_reports_it():
    """SEP 60 A1: the departure is ``(e^2/m_e) DFT[c (n - nbar) E_d] / (i omega)``.

    The term and this oracle use the same samples, so their sum is the transform of
    ``c n E_d`` to rounding and the kink of ``nbar`` at the window's end cancels.
    The tolerance is four rounding budgets of each of the two evaluations, counted
    as in T2: the evaluation, a matched computation for the oracle, and an
    allowance of two for the transform pair behind its manufactured current.
    """
    whole, case = make_case(), make_case(window=continued(40e-15))
    drive = field(case)
    norm = rising_norm(case, 0.0, 40e-15)
    window = window_of(case)
    inside = np.zeros(case.grid.n_to)
    inside[window.first : window.last + 1] = norm[window.first : window.last + 1]
    held_norm = norm.copy()
    held_norm[window.last + 1 :] = norm[window.last]
    windowless = evaluate(whole, windowed_atom(whole, norm, drive), fields=drive)
    term = evaluate(
        case, windowed_atom(case, norm, drive), fields=drive, escaped=inside
    )
    weight = weight_of(case)
    missing = case.to_source(
        over_i_omega(case, K * weight * (norm - held_norm) * drive)
    )
    departure = windowless.source - term.source
    allowed = 4 * (band_norm(case, windowless.budget) + band_norm(case, term.budget))
    assert band_norm(case, collared(case, departure - missing)) <= allowed
    scale = band_norm(case, collared(case, windowless.source))
    assert band_norm(case, collared(case, missing)) > 1e-2 * scale
    assert allowed < 1e-9 * scale
    # D_1: the share of the held norm that arrived through the trailing taper.
    plateau_end = int(np.flatnonzero(case.times <= window.gate[2])[-1])
    rise = (norm[window.last] - norm[plateau_end]) / norm[window.last]
    nodes = record(term)["nodes"]
    assert_allclose(nodes["norm_rise"], [rise] * 4, rtol=4 * EPS)
    assert_allclose(nodes["norm_at_window_end"], [norm[window.last]] * 4, rtol=0)
    assert 0.1 < rise < 0.9
    # D_2 and D_3: the field is at full strength after the plateau.
    peak = np.max(np.abs(drive))
    late = np.max(np.abs(drive[plateau_end + 1 :])) / np.max(
        np.abs(drive[(case.times >= window.gate[1]) & (case.times <= window.gate[2])])
    )
    energy = np.sum(drive[window.last + 1 :] ** 2) / np.sum(drive**2)
    assert_allclose(nodes["late_field_peak"], [late] * 4, rtol=4 * EPS)
    # Two pairwise sums of up to 4096 terms, twelve levels each, and a division.
    assert_allclose(nodes["late_field_energy"], [energy] * 4, rtol=32 * EPS)
    assert late == pytest.approx(1.0, abs=1e-3) and peak == pytest.approx(E0, rel=1e-3)
    assert 0.2 < energy < 0.5


# --- the seam's refusals and the record's empty cases --------------------------------


def _seam(case: EdgeCase, *, escaped, drive=None):
    """Return the arrays of one evaluation at the seam, before projection."""
    rows, samples = case.problem.transform.n_nodes, case.grid.n_to
    fields = np.zeros((rows, samples)) if drive is None else drive
    result = TDSEResult(
        np.zeros((rows, samples)),
        np.zeros((rows, samples)),
        input_identity=waveform_identity(fields),
        configuration_identity=case.descriptor.identity,
        valid=np.ones((rows, samples), dtype=bool),
        shadow_orders=(1,),
        escaped_norm=escaped,
    )
    polarisation, current = atomic_sources(fields, result, case.problem, case.bundle)
    edge = atomic_edge_source(result, case.problem, case.bundle)
    return fields, result, polarisation, current, edge


def test_the_seam_refuses_a_missing_or_misplaced_continuation():
    case, plain = make_case(window=continued(40e-15)), make_case(window=held(40e-15))
    rows, samples = case.problem.transform.n_nodes, case.grid.n_to
    norm = np.full((rows, samples), N0)
    fields, result, polarisation, current, edge = _seam(case, escaped=norm)
    rate = atomic_continuation_source(fields, result, case.problem, case.bundle)
    assert rate is not None and rate.shape == (rows, 1, samples)

    def project_with(**changes):
        arguments = {"edge": edge, "fields": fields, "continuation": rate} | changes
        return project_atomic_sources(
            polarisation,
            current,
            result,
            case.problem,
            case.bundle,
            case.prefactor,
            **arguments,
        )

    project_with()
    with pytest.raises(BackendError, match="requires its continuation array"):
        project_with(continuation=None)
    with pytest.raises(BackendError, match="finite and match the transform"):
        project_with(continuation=rate[:, :, :-1])
    broken = rate.copy()
    broken[0, 0, 5] = np.nan
    with pytest.raises(BackendError, match="finite and match the transform"):
        project_with(continuation=broken)
    with pytest.raises(BackendError, match="requires the driving fields"):
        project_with(fields=None)
    # A held source takes no continuation array and forms none.
    held_fields, held_result, held_p, held_j, held_edge = _seam(plain, escaped=norm)
    assert (
        atomic_continuation_source(
            held_fields, held_result, plain.problem, plain.bundle
        )
        is None
    )
    with pytest.raises(BackendError, match="requires its continuation array"):
        project_atomic_sources(
            held_p,
            held_j,
            held_result,
            plain.problem,
            plain.bundle,
            plain.prefactor,
            edge=held_edge,
            continuation=rate,
        )


def test_the_continuation_assembly_refuses_what_it_cannot_use():
    case = make_case(window=continued(40e-15))
    rows, samples = case.problem.transform.n_nodes, case.grid.n_to
    norm = np.full((rows, samples), N0)
    fields, result, *_ = _seam(case, escaped=norm)
    huge = np.full((rows, samples), np.finfo(float).max)
    big_norm = dataclasses.replace(
        result,
        input_identity=waveform_identity(huge),
        escaped_norm=np.full((rows, samples), 1e30),
    )
    bare = dataclasses.replace(
        case.problem, route=dataclasses.replace(case.problem.route, tdse=None)
    )
    with pytest.raises(BackendError, match="requires a TDSE descriptor"):
        atomic_continuation_source(fields, result, bare, case.bundle)
    _, missing, *_ = _seam(case, escaped=None)
    with pytest.raises(BackendError, match="requires the provider's escaped norm"):
        atomic_continuation_source(fields, missing, case.problem, case.bundle)
    foreign = dataclasses.replace(result, configuration_identity="another")
    with pytest.raises(BackendError, match="does not identify this configuration"):
        atomic_continuation_source(fields, foreign, case.problem, case.bundle)
    with pytest.raises(BackendError, match="disagree with the escaped norm"):
        atomic_continuation_source(fields[:1], result, case.problem, case.bundle)
    # A result of another field: under a drive band the whole field is one.
    other = np.ones((rows, samples))
    with pytest.raises(BackendError, match="this configuration and field"):
        atomic_continuation_source(other, result, case.problem, case.bundle)
    # The product overflows: the guard refuses it (the overflow is expected here).
    with np.errstate(over="ignore"), pytest.raises(BackendError, match="non-finite"):
        atomic_continuation_source(huge, big_norm, case.problem, case.bundle)


def test_a_silent_field_and_a_zero_norm_record_no_ratio():
    case = make_case(window=continued(40e-15))
    samples = case.grid.n_to
    # No field: the two late-field ratios have no denominator; a constant norm has
    # no rise.
    silent = evaluate(case, np.zeros(samples), escaped=np.full(samples, N0))
    nodes = record(silent)["nodes"]
    assert nodes["late_field_peak"] == [None] * 4
    assert nodes["late_field_energy"] == [None] * 4
    assert nodes["norm_rise"] == [0.0] * 4
    # A zero norm at the window's end: the rise has no denominator either.
    empty = evaluate(
        case, np.zeros(samples), fields=field(case), escaped=np.zeros(samples)
    )
    assert record(empty)["nodes"]["norm_rise"] == [None] * 4
    assert record(empty)["nodes"]["norm_at_window_end"] == [0.0] * 4
    assert record(silent)["coefficient"] == "escaped_electrons"
    assert set(record(silent)["bands"]) == {"active", "inband"}
