# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The isotropic Kerr term on the crystal route in runs: V-K1, E_z, V-K2, V-K4, V-E5.

SEP 8. The sections after V-K2 (V-K4 with cascading, V-E5 with the Kerr term, and
self-focusing on a line grid) state their own cases in their comments. Up to V-K2,
each run is built with ``Simulation.from_crystal`` on the plane wave, with a medium
carrying ``chi3`` (``CrystalMedium(chi3=..., chi3_source=...)``, a test value), no
χ⁽²⁾, constant indices and the frame on the launched branch, and read back from
``/field`` in the optics convention (:func:`backends.crystal_runs.optics_signal`):

- V-K1, its second half (section 7, note 1; the first half, the pass against the
  field grid's Kerr response, is in ``test_crystal_pass.py``): a diagonal biaxial
  crystal driven along a principal axis; the phase at the pulse peak against the
  B-integral and the output spectrum against the self-phase-modulated input;
- the walk-off case: an extraordinary branch, whose field has ``E_z``, against
  :func:`~solprop.crystal.kerr_phase_rate` with the branch's own field, which a Kerr
  term on the transverse components alone would miss by ``1 / cos^4 rho - 1``;
- V-K2 in a run (section 4.10, Appendix C.2): pulses at ``w`` and ``3 w``; the
  pass's ``sum w Im(E~^* . P~)`` vanishes, and with the third-harmonic product of the
  ``w`` band removed by hand it is the Appendix's ``+3/4``; and the run conserves
  energy while the third harmonic exchanges it.

The reference of V-K1 (derived here, not in the SEP). Without dispersion and with
the third harmonic off the band, the branch equation on a field grid is, for the
optics-convention envelope ``a(t)`` of ``psi = a e^{-i w0 t}`` and
``gamma = (w0 / c) n_K (eps0 c / 2)`` (``n_K`` the Kerr index),

    a_z = i gamma |a|^2 a - (gamma / w0) d_t (|a|^2 a),

exact: the second term is the source's ``i w = i w0 + i (w - w0)`` (self-steepening).
In polar form ``a = A e^{i Phi}``: ``A_z = -3 u A^2 A_t`` and
``Phi_z = gamma A^2 (1 - Phi_t / w0)``, ``u = gamma / w0``. For an unchirped input
``A(0, t) = g(t)``, a series in ``u`` with ``phi(t) = gamma L g^2`` (the local
B-integral; primes are time derivatives) gives at ``z = L``

    A / g = 1 - 1.5 phi' / w0 + (3.375 phi'^2 + 2.25 phi phi'') / w0^2,
    Phi - Phi_0 = phi - 2 phi phi' / w0 + (14 phi phi'^2 + 6.5 phi^2 phi'') / (3 w0^2).

At the peak of a symmetric pulse the odd orders vanish, so its phase is
``B - (52 ln 2 / 3) B^3 / (w0 tau)^2`` (``tau`` the intensity FWHM) up to order
``u^4``. Each order is smaller by about ``B / (w0 tau)``: for 100 fs at 1030 nm and
B = 1 the first-order terms are 1.1e-2 of the field, the second 2.8e-4. The test
compares with the series through the second order and bounds the remainder by the
next term of a geometric series, ``T2^2 / T1``. Third-harmonic generation is
absent: 3 w0 (343 nm) lies 1.34e15 rad/s above the active band's top (455 nm), 33
times the 1/e half-width of the cube's spectral amplitude (``sqrt(24 ln 2) / tau``,
4.1e13 rad/s), where that amplitude is e^-1086 of its peak; so the projection drops
it and the reference has none.

Tolerances. Rounding bounds (class R) come from :mod:`bounds`; the stepper's error
(class T) is estimated by halving the step, and an envelope is that estimate times
two. Run times in the comments were measured serially on the development machine.
"""

import dataclasses
import functools
import itertools
import math

import numpy as np
import pytest

from backends.crystal_cases import (
    CUTOFF_ORIENTATION,
    CUTOFF_THRESHOLDS,
    KERR_TEST_THRESHOLDS,
)
from backends.crystal_runs import (
    CrystalCase,
    band,
    crystal_case,
    extraordinary_index,
    nonlinear_grid,
    optics_signal,
    optics_spectrum,
    peak_amplitude,
    quasi_cw_launch,
    run_final,
    sum_launches,
)
from backends.test_crystal_nonlinear import _edge_level
from bounds import fft_bound, gamma
from builders import biaxial_medium, uniaxial_medium, uniaxial_walk_off
from solprop.backends.numpy_ref.crystal_pass import (
    CrystalPass,
    crystal_energy,
    off_mask_energy,
)
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
    forward_branches,
    kerr_cross_phase_rate,
    kerr_index,
    kerr_index_transverse,
    kerr_phase_rate,
)
from solprop.driver import Simulation, SimulationSettings
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.output import MemoryOutput
from solprop.output.store import Output
from solprop.processing.crystal import branch_amplitudes, crystal_statistic
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule, PIController
from solprop.translate.routes import crystal_tables_of

LENGTH = 1e-4
"""The crystal's length, m."""

CHI3 = 1e-20
"""The Kerr coefficient, m^2/V^2: a test value, twenty times a crystal's, so that a
B-integral of one needs only 1e9 V/m over 100 um."""

FWHM = 100e-15
"""Every pulse's intensity FWHM, s."""

LAUNCH_PHASE = 0.7
"""The launch's carrier phase, rad: nonzero, so that a conjugated phase would show."""

WAVELENGTH = 1030e-9
"""The self-phase pulses' wavelength, m."""

OMEGA = 2.0 * math.pi * C / WAVELENGTH
"""Their carrier, rad/s."""


def _fluence(peak_field: float) -> float:
    """A Gaussian pulse's fluence at an equal-flux peak amplitude, J/m^2.

    ``(eps0 c / 2) peak^2`` times ``FWHM sqrt(pi / (4 ln 2))``.
    """
    return (
        0.5 * EPS0 * C * peak_field**2 * FWHM * math.sqrt(math.pi / (4 * math.log(2)))
    )


def _pulse(wavelength: float, peak_field: float, phase: float) -> GaussianPulse:
    return GaussianPulse(
        wavelength=wavelength,
        fwhm=FWHM,
        energy=_fluence(peak_field),
        phases=(phase,),
    )


def _run(
    grid: FieldGrid,
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    launch: CrystalLaunch,
    *,
    frame: str,
    steps: int,
) -> tuple[Simulation, Output]:
    """A fixed-step plane-wave run over LENGTH, saving its two ends.

    The controller's tolerance is stated (the crystal route has no default) and
    unused on a fixed schedule: test values. No temporal absorber: the runs are
    lossless, and their pulses vanish long before the window's edge.
    """
    settings = SimulationSettings(
        backend="numpy_ref",
        controller=PIController(rtol=1e-6, atol=0.0),
        n_save=2,
        schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / steps),
        dz_init=LENGTH / steps,
        dz_max=LENGTH / steps,
    )
    simulation = Simulation.from_crystal(
        grid,
        PlaneWaveGrid(),
        medium,
        orientation,
        launch,
        thresholds=KERR_TEST_THRESHOLDS,  # test values: Appendix E sets none
        settings=settings,
        mask_warning=None,  # never warn: nothing here reads the shares
        frame=CrystalFrame.branch(frame, wavelength=WAVELENGTH),  # pyright: ignore[reportArgumentType]
        absorber=False,
    )
    output = simulation.run(MemoryOutput())
    return simulation, output


def _branch_field(
    medium: CrystalMedium, orientation: CrystalOrientation, branch: int
) -> np.ndarray:
    """A branch's equal-flux field at q = 0 and OMEGA, from the crystal package."""
    frequencies = np.array([OMEGA])
    zero = np.zeros(1)
    branches = forward_branches(
        medium.permittivity_lab(frequencies, orientation),
        frequencies,
        zero,
        zero,
        separation_margin=KERR_TEST_THRESHOLDS.separation_margin,
    )
    return branches.electric[0, :, branch]


def _derivative(values: np.ndarray, grid: FieldGrid, order: int) -> np.ndarray:
    """A real periodic signal's time derivative on the fine grid, spectrally."""
    omega = 2.0 * math.pi * np.fft.fftfreq(grid.n_to, grid.dt * grid.n_t / grid.n_to)
    return np.real(np.fft.ifft((1j * omega) ** order * np.fft.fft(values)))


def _self_phase_series(
    signal: np.ndarray, rate: float, grid: FieldGrid
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The self-phase series of the module docstring through orders 0, 1 and 2.

    `signal` is the input's optics analytic signal, `rate` the self-phase rate per
    unit flux, rad/m per W/m^2 (``kerr_phase_rate`` at a flux of one). Returns the
    output's analytic signal to each order.
    """
    phi = rate * 0.5 * EPS0 * C * np.abs(signal) ** 2 * LENGTH
    first = _derivative(phi, grid, 1) / OMEGA
    second = _derivative(phi, grid, 2) / OMEGA**2
    orders = []
    for order in range(3):
        modulus = 1.0 - (1.5 * first if order >= 1 else 0.0)
        phase = phi - (2.0 * phi * first if order >= 1 else 0.0)
        if order == 2:
            modulus = modulus + 3.375 * first**2 + 2.25 * phi * second
            phase = phase + (14.0 * phi * first**2 + 6.5 * phi**2 * second) / 3.0
        orders.append(signal * modulus * np.exp(1j * phase))
    return orders[0], orders[1], orders[2]


def _peak_phase(b_integral: float) -> float:
    """The phase at the peak through the second order: B - (52 ln2/3) B^3/(w0 tau)^2."""
    return b_integral - 52.0 * math.log(2.0) / 3.0 * b_integral**3 / (OMEGA * FWHM) ** 2


# --- V-K1, second half ---------------------------------------------------------------

_BIAXIAL = (1.5, 1.6, 1.7)
"""The diagonal biaxial model crystal's principal indices: distinct, constant."""

_SLOW_INDEX = 1.6
"""At q = 0 along principal axis 3 the branches are x (1.5) and y (1.6): the slow one,
launched, is y."""


def _grid() -> FieldGrid:
    """1536 coarse samples over 600 fs, band 455 nm to 6 um; ffac 6 (N = 2.75 h)."""
    return FieldGrid.from_limits(LENGTH, WAVELENGTH, (500e-9, 3000e-9), 6 * FWHM)


_CASES = {
    "biaxial": (
        lambda chi3: biaxial_medium(*_BIAXIAL, chi3=chi3),
        CrystalOrientation(np.eye(3)),
        0,
        "slow",
    ),
    "walk_off": (
        lambda chi3: uniaxial_medium(1.7, 1.5, chi3=chi3),
        CrystalOrientation.from_wave_normal(math.pi / 4, 0.0),
        1,
        "extraordinary",
    ),
}
"""The self-phase cases: medium for a chi3, orientation, launched branch, frame."""


def _unit_rate(case: str) -> float:
    """The case's self-phase rate at CHI3 per unit flux, rad/m per W/m^2."""
    make, orientation, branch, _ = _CASES[case]
    e = _branch_field(make(CHI3), orientation, branch)
    return kerr_phase_rate(CHI3, field=e, intensity=1.0, omega=OMEGA)


@functools.cache
def _self_phase_run(
    case: str, chi3: float | None, steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """A case's launched and final analytic signals on its branch (shared, read-only).

    One launch for every chi3: its peak gives a B-integral of one at CHI3, so the
    B-integral is ``chi3 / CHI3``, and the linear run (``chi3=None``) serves all.
    """
    make, orientation, branch, frame = _CASES[case]
    peak = math.sqrt(1.0 / (_unit_rate(case) * 0.5 * EPS0 * C * LENGTH))
    grid = _grid()
    launch = CrystalLaunch.branch(frame, _pulse(WAVELENGTH, peak, LAUNCH_PHASE))  # pyright: ignore[reportArgumentType]
    _, output = _run(grid, make(chi3), orientation, launch, frame=frame, steps=steps)
    signals = [
        optics_signal(branch_amplitudes(output, z)[0, branch], grid)
        for z in (0.0, LENGTH)
    ]
    for signal in signals:
        signal.setflags(write=False)
    return signals[0], signals[1]


def _peak_phase_error(case: str, b_integral: float, steps: int) -> tuple[float, float]:
    """The run's peak phase less the series' through second order, and its tolerance.

    The phase is the final peak phasor's against the linear run's (``chi3=None``),
    which removes the linear phase the frame leaves (a centred difference: about
    3e-9 rad over 100 um, above the B = 0.1 case's other terms), at the launched
    peak's B-integral. The tolerance: the stepper's error twice its halving
    estimate; the series' next order at the peak (``u^4``: odd orders vanish),
    estimated by the geometric term (second-order term)^2 / B and taken ten times
    (its measured coefficient is 3.4 times the estimate); and the rounding of the
    steps' transforms. Both terms of the series are odd in B, so a negative chi3
    enters through their magnitudes.
    """
    grid = _grid()
    centre = grid.n_to // 2
    chi3 = b_integral * CHI3
    launched, end = _self_phase_run(case, chi3, steps)
    _, halved = _self_phase_run(case, chi3, 2 * steps)
    _, linear = _self_phase_run(case, None, steps)
    # The stored convention: the launch's peak phasor carries the requested phase.
    assert abs(np.angle(launched[centre]) - LAUNCH_PHASE) <= gamma(64)
    flux = 0.5 * EPS0 * C * abs(launched[centre]) ** 2
    measured_b = b_integral * _unit_rate(case) * flux * LENGTH
    # The launch is rescaled to its fluence: its peak is the request's to rounding.
    assert measured_b == pytest.approx(b_integral, rel=1e-9)
    phase = float(np.angle(end[centre] / linear[centre]))
    halved_phase = float(np.angle(halved[centre] / linear[centre]))
    second_order = measured_b - _peak_phase(measured_b)
    tolerance = (
        2.0 * abs(phase - halved_phase)
        + 10.0 * second_order**2 / abs(measured_b)
        + steps * fft_bound(grid.n_to)
    )
    # Not vacuous: the second-order term is resolved.
    assert abs(second_order) > 10.0 * tolerance
    return phase - _peak_phase(measured_b), tolerance


@pytest.mark.medium
@pytest.mark.parametrize(("b_integral", "steps"), [(0.1, 8), (-0.1, 8), (1.0, 16)])
def test_v_k1_self_phase_against_the_b_integral(b_integral, steps):
    # 1.2 s, 0.4 s and 1.3 s: three plane-wave runs of 1536 samples each (the linear
    # one shared).
    # V-K1 (SEP 8 section 7, note 1), second half: chi(2) off, a diagonal biaxial
    # crystal along principal axis 3, a 100 fs pulse at 1030 nm on the y branch
    # (E_z = 0), B = 0.1, -0.1 and 1 (chi3 = 1e-21, -1e-21 and 1e-20 at one launch):
    # the negative one, a self-defocusing medium, holds the sign of chi3 to the
    # field, which a Kerr term of |chi3|, or one skipped below zero, would lose. The
    # scalar model's n2 with that axis's index is the branch's Kerr index (its field is
    # y / sqrt(1.6)).
    make, orientation, branch, _ = _CASES["biaxial"]
    e = _branch_field(make(CHI3), orientation, branch)
    assert kerr_index(CHI3, field=e) == pytest.approx(
        kerr_index_transverse(CHI3, index=_SLOW_INDEX), rel=1e-13
    )
    # The premise that the series has no third-harmonic term: 3 omega0 lies more
    # than twenty of the cube's spectral widths (the FWHM of its power spectrum,
    # 4 sqrt(3) ln 2 / FWHM, as V-K4 takes it) above the top active bin.
    grid = _grid()
    omega_top = float(np.max(np.asarray(grid.omega)[grid.active_mask]))
    cube_width = 4.0 * math.sqrt(3.0) * math.log(2.0) / FWHM
    assert 3.0 * OMEGA - 20.0 * cube_width > omega_top
    # The phase at the peak, optics convention: advancing for chi3 > 0, retarding
    # for chi3 < 0. Measured 4.4e-12 rad against 2.4e-11 (B = 0.1; stepper estimate
    # 2.2e-14), -4.4e-12 against 2.4e-11 (B = -0.1, a phase of -0.09999964 rad) and
    # 4.4e-7 against 1.3e-6 (B = 1; stepper estimate 3.4e-9).
    error, tolerance = _peak_phase_error("biaxial", b_integral, steps)
    assert abs(error) <= tolerance, (error, tolerance)

    # The output spectrum against the self-phase-modulated input (the linear run's
    # output, the input carried over L), through the series' second order. Its
    # remainder is estimated by T2^2 / T1 (T1, T2 the first- and second-order terms'
    # norms), taken four times; the stepper's error twice its halving estimate;
    # rounding as above.
    grid = _grid()
    chi3 = b_integral * CHI3
    _, end = _self_phase_run("biaxial", chi3, steps)
    _, halved = _self_phase_run("biaxial", chi3, 2 * steps)
    _, linear = _self_phase_run("biaxial", None, steps)
    spm, first, second = _self_phase_series(
        linear, b_integral * _unit_rate("biaxial"), grid
    )
    reference = optics_spectrum(second, grid)
    found = optics_spectrum(end, grid)
    norm = float(np.linalg.norm(reference))
    t1 = float(np.linalg.norm(optics_spectrum(first - spm, grid))) / norm
    t2 = float(np.linalg.norm(optics_spectrum(second - first, grid))) / norm
    stepper = float(np.linalg.norm(optics_spectrum(halved, grid) - found)) / norm
    residual = float(np.linalg.norm(found - reference)) / norm
    tolerance = 4.0 * t2**2 / t1 + 2.0 * stepper + steps * fft_bound(grid.n_to)
    # Measured: 7.6e-9 against 2.2e-8 (B = +-0.1; T1 8.5e-4, T2 2.2e-6) and 9.5e-6
    # against 2.8e-5 (B = 1; T1 1.1e-2, T2 2.8e-4).
    assert residual <= tolerance, (residual, tolerance)
    # The first-order and the SPM-only references miss by their omitted terms, to
    # the triangle inequality: within the residual of T2, and within T2 and the
    # residual of T1 (measured 3e-10 and 6e-7 of them).
    first_missed = float(np.linalg.norm(found - optics_spectrum(first, grid))) / norm
    assert abs(first_missed - t2) <= residual
    spm_missed = float(np.linalg.norm(found - optics_spectrum(spm, grid))) / norm
    assert abs(spm_missed - t1) <= t2 + residual


# --- E_z: the walk-off case -----------------------------------------------------------


def _walk_off() -> tuple[float, float]:
    """The walk-off case's extraordinary phase index and walk-off angle, closed forms.

    ``n_o = 1.7``, ``n_e = 1.5``, ``theta = pi / 4``
    (:func:`builders.uniaxial_walk_off`): 1.591 and 0.124 rad.
    """
    return uniaxial_walk_off(math.pi / 4, 1.7, 1.5)


@pytest.mark.medium
def test_self_phase_of_an_extraordinary_branch_sees_its_longitudinal_field():
    # 0.95 s: three plane-wave runs.
    # A uniaxial model crystal (1.7, 1.5, constant) at 45 degrees, chi(2) off, a
    # 100 fs pulse on the extraordinary branch (the fast one), whose field is tilted
    # by the walk-off rho = 0.124 rad out of the transverse plane and so has E_z;
    # 2 rho^2 = 0.031. The phase at the peak against kerr_phase_rate with the
    # branch's own field (the crystal package's), B = 0.3; a Kerr term on E_x and
    # E_y alone gives the transverse value, short by 1 / cos^4 rho - 1 = 3.2 %.
    make, orientation, branch, _ = _CASES["walk_off"]
    e = _branch_field(make(CHI3), orientation, branch)
    index, rho = _walk_off()
    assert rho >= 0.05
    assert abs(e[2]) == pytest.approx(math.sin(rho) * np.linalg.norm(e), rel=1e-12)
    transverse = (OMEGA / C) * kerr_index_transverse(CHI3, index=index)
    assert _unit_rate("walk_off") / transverse - 1.0 == pytest.approx(
        1.0 / math.cos(rho) ** 4 - 1.0, rel=1e-11
    )
    b_integral = 0.3
    error, tolerance = _peak_phase_error("walk_off", b_integral, 8)
    # Relative to B the tolerance is far below the transverse form's departure.
    # Measured 1.0e-9 rad against 3.2e-9 (1.1e-8 of B; stepper estimate 4.7e-11).
    assert tolerance / b_integral < 1e-3 * 2.0 * rho**2
    assert abs(error) <= tolerance, (error, tolerance)


# --- V-K2 in a run --------------------------------------------------------------------

_PAIR_WAVELENGTH = 1500e-9
"""The pair's fundamental, m; its third harmonic is at 500 nm."""

_PAIR_OMEGA = 2.0 * math.pi * C / _PAIR_WAVELENGTH
"""The pair's fundamental, rad/s."""

_PAIR_FIELDS = (1e9, 5e8)
"""The equal-flux peaks of the w and 3 w pulses, V/m."""

_PAIR_PHASES = (LAUNCH_PHASE, 3.0 * LAUNCH_PHASE + 1.2)
"""The pulses' carrier phases, rad: sin(phi_3 - 3 phi_1) = sin 1.2, near its peak."""


def _pair_grid() -> FieldGrid:
    """2304 samples over 800 fs, band 364 nm to 6 um: both pulses in the band, N > 2 h.

    The window's flat part holds both pulses: they fall below 1.5e-10 of their peak
    where the fine temporal window is below one.
    """
    return FieldGrid.from_limits(LENGTH, _PAIR_WAVELENGTH, (400e-9, 3000e-9), 8 * FWHM)


@functools.cache
def _pair_run(steps: int) -> tuple[Simulation, Output]:
    """The w and 3 w pulses on the slow (y) branch of the biaxial crystal (shared)."""
    launch = CrystalLaunch.slow(
        _pulse(_PAIR_WAVELENGTH, _PAIR_FIELDS[0], _PAIR_PHASES[0])
    ) + CrystalLaunch.slow(
        _pulse(_PAIR_WAVELENGTH / 3.0, _PAIR_FIELDS[1], _PAIR_PHASES[1])
    )
    return _run(
        _pair_grid(),
        biaxial_medium(*_BIAXIAL, chi3=CHI3),
        CrystalOrientation(np.eye(3)),
        launch,
        frame="slow",
        steps=steps,
    )


def _fine_analytic(
    spectra: np.ndarray, grid: FieldGrid, *, derivative: bool
) -> np.ndarray:
    """Kernel-convention analytic signals of kernel spectra on the fine grid, V/m.

    ``(2 / n_t) sum_k X_k exp(+i w_k t)`` from the first sample; with `derivative`,
    of ``i w_k X_k``, the signal's time derivative.
    """
    omega = np.asarray(grid.omega)
    full = np.zeros((*spectra.shape[:-1], grid.n_to), dtype=complex)
    full[..., grid.crop_index] = spectra * (1j * omega if derivative else 1.0)
    return (2.0 / grid.n_t) * grid.n_to * np.fft.ifft(full, axis=-1)


@pytest.mark.parametrize("plane", ["launch", "end"])
def test_v_k2_pairing_through_the_pass(plane):
    # 0.4 s for the shared run, then milliseconds.
    # V-K2 (SEP 8 section 4.10, Appendix C.2) in a run: a 1500 nm pulse and a 500 nm
    # one on the y branch, read at the launch and after 100 um, where the phases
    # have moved and energy has gone to the harmonic. In the kernel convention, with
    # X the laboratory field's coarse spectrum (the synthesis F a) and Y the pass's
    # polarisation spectrum (raw fine transform, cropped), sum_k w_k Im(X_k^* . Y_k)
    # = -(n_t / 2) sum_m E_m . (dP/dt)_m over the fine samples m (Parseval).
    grid = _pair_grid()
    simulation, output = _pair_run(16)
    problem = simulation.translate()
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    grids = problem.grids
    active = np.flatnonzero(grids.active_mask)
    assert grids.n_to // 2 > 2 * int(grids.crop_index[active[-1]])
    omega = np.asarray(grids.omega)
    lab = branch_amplitudes(
        output, 0.0 if plane == "launch" else LENGTH, convention="kernel"
    )
    # The synthesis F a, formed here; on the plane wave it is the pass's own
    # (CrystalPass._synthesise gives the same array, no transverse transform).
    spectrum = np.einsum("ckjb,cjb->kcb", tables.field_map, lab)[:, 0]
    polarisation = CrystalPass(problem, node_chunk=1).polarisation(lab)[:, 0]
    fundamental = omega < 2.0 * _PAIR_OMEGA
    signal = _fine_analytic(spectrum, grid, derivative=False)
    window = np.asarray(grids.t_window_fine)
    # The pulses vanish where the window is below one (measured 1.5e-10 of the peak;
    # its cube 3e-30), so the windowed polarisation is the gradient's.
    assert np.max(np.abs(signal[:, window < 1.0])) <= 1e-9 * np.max(np.abs(signal))

    # (i) The full cubic: zero to the rounding of one transform pair and its
    # pointwise operations, of the sum of the magnitudes (exact in exact arithmetic,
    # N > 2 h). Measured 2.3e-17 (launch) and 2.5e-17 (end) of them.
    magnitude = float(np.sum(omega * np.abs(spectrum) * np.abs(polarisation)))
    total = float(np.sum(omega * np.imag(np.conj(spectrum) * polarisation)))
    assert abs(total) <= fft_bound(grid.n_to) * magnitude

    # (ii) One product removed: the third-harmonic product of the w band,
    # (1/4) eps0 chi3 Re[(Z1 . Z1) Z1], Z1 the analytic signal of the w band of the
    # pass's own fine field, windowed as the pass windows.
    z1 = _fine_analytic(np.where(fundamental, spectrum, 0.0), grid, derivative=False)
    product = 0.25 * EPS0 * CHI3 * np.real(np.einsum("km,km->m", z1, z1) * z1) * window
    removed = np.fft.rfft(product, axis=-1)[:, grid.crop_index]
    modified = float(
        np.sum(omega * np.imag(np.conj(spectrum) * (polarisation - removed)))
    )
    # The same quantity in time: (n_t / 2) sum_m E_m . d/dt of the removed product,
    # its derivative formed analytically, 2 (Z1 . Z1') Z1 + (Z1 . Z1) Z1'.
    slope = _fine_analytic(np.where(fundamental, spectrum, 0.0), grid, derivative=True)
    rate = (
        0.25
        * EPS0
        * CHI3
        * np.real(
            2.0 * np.einsum("km,km->m", z1, slope) * z1
            + np.einsum("km,km->m", z1, z1) * slope
        )
    )
    in_time = 0.5 * grid.n_t * float(np.sum(np.real(signal) * rate))
    # Class R: the zero of (i) plus one more transform pair on the product's
    # magnitudes. Measured 2.0e-17 (launch) and 1.6e-17 (end) of the magnitudes.
    removed_magnitude = float(np.sum(omega * np.abs(spectrum) * np.abs(removed)))
    assert abs(modified - in_time) <= fft_bound(grid.n_to) * (
        magnitude + removed_magnitude
    )
    # Normalised by the envelope overlap, Appendix C.2's +3/4. Signs and sizes from
    # the field phasors: optics-convention analytic signals psi = conj(Z), with
    # psi_r = A_r e^{-i r w t}. The sum of the Appendix, in scaled units and
    # integrated over time, is 2 int <E . dP/dt> dt / (eps0 chi3 w); here
    # -(4 dt / (n_t eps0 chi3 w)) times `modified` (dt the fine step), and the
    # overlap is O = int Im[(psi_3 . psi_1^*) (psi_1^* . psi_1^*)] dt. Exactly,
    # ratio = 3/4 - R / (4 w O) with R = int Re[A_3^* . d/dt((A_1 . A_1) A_1)] dt, the
    # envelope's own derivative: a bandwidth term, zero for unchirped pulses with a
    # common centre (the launch) by symmetry.
    step = grid.dt * grid.n_t / grid.n_to
    psi_1 = np.conj(z1)
    psi_3 = np.conj(signal - z1)
    overlap = step * float(
        np.sum(
            np.imag(
                np.einsum("km,km->m", psi_3, np.conj(psi_1))
                * np.einsum("km,km->m", np.conj(psi_1), np.conj(psi_1))
            )
        )
    )
    scale = -4.0 * step / (grid.n_t * EPS0 * CHI3 * _PAIR_OMEGA) / overlap
    ratio = scale * modified
    times = step * np.arange(grid.n_to)
    a_1 = psi_1 * np.exp(1j * _PAIR_OMEGA * times)
    a_3 = psi_3 * np.exp(3j * _PAIR_OMEGA * times)
    cube = np.einsum("km,km->m", a_1, a_1) * a_1
    frequencies = 2.0 * math.pi * np.fft.fftfreq(grid.n_to, step)
    cube_slope = np.fft.ifft(1j * frequencies * np.fft.fft(cube, axis=-1), axis=-1)
    bandwidth = step * float(
        np.sum(np.real(np.einsum("km,km->m", np.conj(a_3), cube_slope)))
    )
    correction = -bandwidth / (4.0 * _PAIR_OMEGA * overlap)
    # The narrowband statement: 3/4 to the bandwidth term, bounded by the triangle
    # inequality, int |A_3| |d/dt((A_1 . A_1) A_1)| dt / (4 w |O|) (4.3e-3 and 7.1e-3).
    # Measured |ratio - 3/4| 1.1e-16 at the launch (the symmetric cancellation the
    # bound does not see; so far below it) and 6.9e-5 after 100 um.
    bound = (
        step
        * float(
            np.sum(np.linalg.norm(a_3, axis=0) * np.linalg.norm(cube_slope, axis=0))
        )
        / (4.0 * _PAIR_OMEGA * abs(overlap))
    )
    # The exact form to rounding (class R): `modified` to the bound above, times the
    # normalisation, and the bandwidth term's own transform pair, within fft_bound
    # of its triangle bound. Measured 1.2e-16 and 8e-17 against 9.9e-12 and 1.7e-11:
    # fft_bound is a worst-case bound (512 eps log2 n per pair), 1e5 above these.
    rounding = fft_bound(grid.n_to) * (
        abs(scale) * (magnitude + removed_magnitude) + bound
    )
    assert abs(ratio - 0.75 - correction) <= rounding, rounding
    assert abs(ratio - 0.75) <= bound
    assert bound < 1e-2

    # The pass's own sum, split at 2 w: the w band's half and the 3 w band's, in the
    # same units. Appendix C.2 read off the polarisation: the doubly conjugated term
    # of p_1 gives +3/4 and the (1/4) A_1^3 term of p_3 cancels it, so the halves are
    # +3/4 and -3/4, each to its bandwidth terms (of the self- and cross-phase
    # products as well as the cube's), which vanish at the launch by symmetry. Their
    # tolerance is the cube's triangle bound above, taken as the size of a bandwidth
    # term: an estimate, not derived for the halves (their own extra term, the
    # cross-phase exchange, is not bounded here), so a guard. Measured |half -+ 3/4|
    # 0 at the launch and 4.0e-5 after 100 um, against 4.3e-3 and 7.1e-3. A pass
    # without the Kerr term, with its sign flipped, or with a coefficient wrong by 1 %
    # fails here; the zero of (i) alone does not see them. The coefficient itself is
    # held far more tightly by V-K1's phase.
    terms = scale * omega * np.imag(np.conj(spectrum) * polarisation)
    halves = (
        float(np.sum(terms[:, fundamental])),
        float(np.sum(terms[:, ~fundamental])),
    )
    assert abs(halves[0] - 0.75) <= bound and abs(halves[1] + 0.75) <= bound, halves


def _energy(lab: np.ndarray, grid: FieldGrid, keep: np.ndarray) -> float:
    """The equal-flux fluence of the plane wave's branches in some bins, J/m^2."""
    weights = energy_weights(grid.n_omega, grid.dt, kind="field")
    return (
        0.5 * EPS0 * C * float(np.sum(np.where(keep, weights * np.abs(lab) ** 2, 0.0)))
    )


def test_v_k2_pair_conserves_energy_while_the_harmonic_takes_it():
    # 0.5 s (0.7 s when the 16-step run is not yet shared).
    # The run of the pair above, lossless (no absorber): the Kerr term is the
    # gradient of (1/4) eps0 chi3 (E.E)^2 and does no net work, while the
    # phase-matched (dispersionless) third harmonic exchanges energy with the
    # fundamental. Class T: measured drifts +6.2e-5, +3.3e-7, -5.1e-9, -3.0e-10 and
    # -1.1e-11 at 8, 16, 32, 64 and 128 steps, ratios 185, 65, 17 and 28 with a sign
    # change between 16 and 32: not an asymptotic order. Asserted: the drift falls by
    # at least 8 from 16 to 32 steps, so a loss that does not fall with the step and
    # exceeds |drift(16)| / 8 = 4e-8 fails; and an absolute bound at 32 steps,
    # empirical (20 times the measured 5.1e-9), a guard against a gross change.
    grid = _pair_grid()
    harmonic = np.asarray(grid.omega) > 2.0 * _PAIR_OMEGA
    everything = np.ones(grid.n_omega, dtype=bool)
    drifts, shares = [], []
    for steps in (16, 32):
        _, output = _pair_run(steps)
        launched = branch_amplitudes(output, 0.0)
        end = branch_amplitudes(output, LENGTH)
        start = _energy(launched, grid, everything)
        drifts.append(_energy(end, grid, everything) / start - 1.0)
        shares.append(
            (
                _energy(launched, grid, harmonic) / start,
                _energy(end, grid, harmonic) / start,
            )
        )
    assert abs(drifts[1]) <= abs(drifts[0]) / 8.0
    assert abs(drifts[1]) <= 1e-7
    # The harmonic's share went from 0.20 to 0.51: 0.31 of the energy moved, six
    # orders above the drift.
    (before, after), _ = shares
    assert before == pytest.approx(0.2, rel=1e-6)
    assert after - before > 0.25
    assert after - before > 1e5 * abs(drifts[0])


# --- V-K4: Kerr with cascading ------------------------------------------------------
#
# SEP 8 section 7, row V-K4. The Phase 1 cascading case (V-N6 in
# test_crystal_nonlinear.py): d12 = d26 alone, o + o -> e at theta = 0.4 from the optic
# axis, 300 um, a 150 fs pulse at 1030 nm on the ordinary branch, plane wave, the frame
# on the ordinary branch. Here n_o = 1.55 and n_e = 1.66 (V-N6's "dk > 0" case): the
# ordinary wave is the fast branch, dk = 2 w1 (n(theta) - n_o) / c = +1.86e5 1/m,
# |dk| L = 56, and the cascade's phase is negative, of the opposite sign to a positive
# chi3's, as in a crystal such as beta-barium borate. Three runs per intensity: chi3
# alone (d = 0), chi(2) alone, and both; and one linear run, whose phase (-3.6e-8 rad,
# measured: the frame's centred difference) every reading subtracts.
#
# The residual R = phi_both - phi_K - phi_c, derived here (not in the SEP). In
# equal-flux amplitudes with the linear phases removed, undepleted, per time slice at
# the pulse peak (kappa = w1 C / c, C the branch coupling; s, x1 the self- and
# cross-phase rates on the fundamental per unit |a|^2, x2 = 2 x1 the cross-phase rate on
# the harmonic; the fields are orthogonal, so each cross bracket is |e1|^2 |e2|^2):
#
#     a1' = i kappa a2 a1^* e^{i dk z} + i (s |a1|^2 + x1 |a2|^2) a1,
#     a2' = i kappa a1^2 e^{-i dk z} + i x2 |a1|^2 a2.
#
# With a1 = A e^{i s A^2 z}, the harmonic is a2 = b e^{i x2 A^2 z},
# b = kappa A^2 (1 - e^{-i D z}) / D, with the mismatch shifted to D = dk + delta,
# delta = A^2 (x2 - 2 s): the Kerr term's shift of the mismatch. The cascade then turns
# the fundamental at kappa^2 A^2 (cos D z - 1) / D, whose integral is
# Phi(D) = -kappa^2 A^2 L f(D L) / D with f(x) = 1 - sin(x) / x (V-N6's finite-length
# law). Three terms of order chi3 C^2 I^2 do not cancel in R:
#
# - the shift: delta Phi'(dk), with Phi'(dk) = (kappa^2 A^2 L / dk^2)
#   (1 + cos x - 2 sin(x) / x), x = dk L: -phi_c (delta / dk) (1 + cos x) to order
#   1 / x, the cos x (0.82 here) from the free harmonic's interference;
# - the harmonic's cross-phase on the fundamental, x1 |b|^2;
# - the fundamental's self-phase lost to the harmonic: the exchange conserves
#   |a1|^2 + |a2|^2, so s |a1|^2 = s (A^2 - |b|^2).
#
# The last two give (x1 - s) int |b|^2 dz, with
# int |b|^2 dz = 2 kappa^2 A^4 (L - sin(x) / dk) / dk^2, and delta = 2 A^2 (x1 - s):
# -phi_c delta / dk to order 1 / x. In all, with phi_c = Phi(dk),
#
#     R2 = -phi_c (delta / dk) (2 + cos x - 3 sin(x) / x) / (1 - sin(x) / x),
#
# 2.82 times -phi_c delta / dk here (2 + cos x = 2.818; the 1 / x terms add
# 2e-3). The cascade's own next order (C^4 I^2) is the same
# with and without chi3 and cancels in R, and so does the Kerr term's self-steepening;
# what remains is of third order in I (conversion, delta^2 and their products):
# R / I^2 is c2 + c3 I + ... with c2 the term above. The pulse adds the
# harmonic's walk-off from the fundamental, nu L = 15 fs with nu = (n(theta) - n_o) / c:
# the free harmonic at the peak is weighed by exp(-a nu^2 z^2), a = 4 ln2 / fwhm^2, a
# relative change of at most a (nu L)^2 = 0.029 of R. A solver of the two equations
# above confirms the derivation (R = -2.655e-5 against the run's -2.661e-5 at 7e8 V/m).
# The third harmonic is kept off the band: the band's top is 409 nm, and 3 w1 (343 nm)
# lies 8.9e14 rad/s above it, 27 FWHM of the cube's power spectrum (4 sqrt(3) ln2 /
# fwhm = 3.2e13 rad/s), where that spectrum is e^-2100 of its peak.

_VK4_LENGTH = 300e-6
_VK4_STEPS = 64
"""4.7 um steps, 0.87 rad of dk each (V-N6's)."""

_VK4_INDICES = (1.55, 1.66, 0.4)
"""n_o, n_e (constant) and the wave normal's angle from the optic axis, rad."""

_VK4_D = 2e-12
"""d12 = d26, m/V (a test value)."""

_VK4_FWHM = 150e-15
_VK4_PHASE = 0.5
_VK4_FIELD = 3.5e8
"""The lowest equal-flux peak amplitude, V/m: the cancellation's."""

_VK4_SCALES = (1.0, 2.0, 4.0, 8.0)
"""The intensities over the lowest one."""

_VK4_ORDINARY = 1
"""The ordinary branch's index: the fast one, n_o < n(theta)."""


def _vk4_medium(d: float, chi3: float | None) -> CrystalMedium:
    tensor = np.zeros((3, 6))
    tensor[0, 1] = tensor[1, 5] = d
    n_o, n_e, _ = _VK4_INDICES
    return uniaxial_medium(n_o, n_e, tensor, chi3=chi3)


@functools.cache
def _vk4_phase(d: float, chi3: float | None, peak: float, steps: int) -> float:
    """The fundamental's phase at the pulse peak at the exit, less the launch's."""
    grid = nonlinear_grid(_VK4_LENGTH)
    case = crystal_case(
        PlaneWaveGrid(),
        _vk4_medium(d, chi3),
        CrystalOrientation.from_wave_normal(_VK4_INDICES[2], 0.0),
        quasi_cw_launch(
            branch=_VK4_ORDINARY,
            wavelength=WAVELENGTH,
            fwhm=_VK4_FWHM,
            peak_field=peak,
            phase=_VK4_PHASE,
        ),
        frame=CrystalFrame.branch("ordinary", wavelength=WAVELENGTH),
        length=_VK4_LENGTH,
        steps=steps,
        grid=grid,
        thresholds=KERR_TEST_THRESHOLDS,  # test values: Appendix E sets none
    )
    state = run_final(case)
    fundamental = band(grid, 0.5 * OMEGA, 1.5 * OMEGA)
    amplitude = peak_amplitude(state, case, branch=_VK4_ORDINARY, band=fundamental)
    return float(np.angle(amplitude / peak)) - _VK4_PHASE


def _vk4_fields() -> tuple[np.ndarray, np.ndarray]:
    """The ordinary field at w1 and the extraordinary one at 2 w1, crystal package."""
    orientation = CrystalOrientation.from_wave_normal(_VK4_INDICES[2], 0.0)
    fields = []
    for omega, branch in ((OMEGA, _VK4_ORDINARY), (2.0 * OMEGA, 1 - _VK4_ORDINARY)):
        frequencies = np.array([omega])
        zero = np.zeros(1)
        branches = forward_branches(
            _vk4_medium(_VK4_D, None).permittivity_lab(frequencies, orientation),
            frequencies,
            zero,
            zero,
            separation_margin=KERR_TEST_THRESHOLDS.separation_margin,
        )
        fields.append(branches.electric[0, :, branch])
    return fields[0], fields[1]


def _vk4_constants() -> tuple[float, float, float]:
    """kappa = w1 |C| / c (1/m per V/m), dk (1/m) and the walk-off nu (s/m).

    ``|C| = d12 cos(theta) n(theta)^1.5 / n_o^3`` (derived in V-N6's
    ``_type_one_coupling``; it enters squared).
    """
    n_o, n_e, theta = _VK4_INDICES
    n_theta = extraordinary_index(n_o, n_e, theta)
    coupling = _VK4_D * math.cos(theta) * n_theta**1.5 / n_o**3
    return OMEGA * coupling / C, 2.0 * OMEGA * (n_theta - n_o) / C, (n_theta - n_o) / C


def _vk4_derived(chi3: float, peak: float) -> float:
    """The derived leading residual R at an equal-flux peak amplitude, rad."""
    e1, e2 = _vk4_fields()
    kappa, mismatch, _ = _vk4_constants()
    flux = 0.5 * EPS0 * C * peak**2
    shift = kerr_cross_phase_rate(
        chi3, field=e2, pump_field=e1, pump_intensity=flux, omega=2.0 * OMEGA
    ) - 2.0 * kerr_phase_rate(chi3, field=e1, intensity=flux, omega=OMEGA)
    x = mismatch * _VK4_LENGTH
    slope = (
        kappa**2
        * peak**2
        * _VK4_LENGTH
        / mismatch**2
        * (1.0 + math.cos(x) - 2.0 * math.sin(x) / x)
    )
    # (x1 - s) per unit flux of the harmonic, times its flux integrated over z.
    exchange = kerr_cross_phase_rate(
        chi3, field=e1, pump_field=e2, pump_intensity=1.0, omega=OMEGA
    ) - kerr_phase_rate(chi3, field=e1, intensity=1.0, omega=OMEGA)
    harmonic = (
        0.5
        * EPS0
        * C
        * 2.0
        * kappa**2
        * peak**4
        * (_VK4_LENGTH - math.sin(x) / mismatch)
        / mismatch**2
    )
    return shift * slope + exchange * harmonic


def _vk4_cancelling_chi3() -> float:
    """The chi3 whose self-phase cancels the cascade's at the lowest intensity.

    From the chi(2)-alone run's phase and the closed-form self-phase per unit chi3
    (exact for these short, weak runs: V-K1).
    """
    linear = _vk4_phase(0.0, None, _VK4_FIELD, _VK4_STEPS)
    cascade = _vk4_phase(_VK4_D, None, _VK4_FIELD, _VK4_STEPS) - linear
    e1, _ = _vk4_fields()
    unit = kerr_phase_rate(
        1.0, field=e1, intensity=0.5 * EPS0 * C * _VK4_FIELD**2, omega=OMEGA
    )
    return -cascade / (unit * _VK4_LENGTH)


def _vk4_readings(chi3: float, peak: float, steps: int) -> tuple[float, float, float]:
    """phi_K, phi_c and phi_both at one intensity, each less the linear phase."""
    linear = _vk4_phase(0.0, None, _VK4_FIELD, _VK4_STEPS)
    return (
        _vk4_phase(0.0, chi3, peak, steps) - linear,
        _vk4_phase(_VK4_D, None, peak, steps) - linear,
        _vk4_phase(_VK4_D, chi3, peak, steps) - linear,
    )


@pytest.mark.medium
def test_v_k4_kerr_and_cascade_add_with_a_second_order_residual():
    # 9 s: 13 plane-wave runs of 64 steps and 3 of 128.
    # V-K4 (SEP 8 section 7): the nonlinear phases add at leading order, and what
    # remains, R(I), is the cross term derived above. One chi3, chosen so that the Kerr
    # phase cancels the cascade's at the lowest intensity (1.98e-22 m^2/V^2, a test
    # value); four intensities over a factor of eight.
    vk4_grid = nonlinear_grid(_VK4_LENGTH)
    omega_top = float(np.max(np.asarray(vk4_grid.omega)[vk4_grid.active_mask]))
    cube_width = 4.0 * math.sqrt(3.0) * math.log(2.0) / _VK4_FWHM
    assert 3.0 * OMEGA - 20.0 * cube_width > omega_top
    chi3 = _vk4_cancelling_chi3()
    assert chi3 > 0.0  # dk > 0: the cascade defocuses
    peaks = [_VK4_FIELD * math.sqrt(scale) for scale in _VK4_SCALES]
    readings = [_vk4_readings(chi3, peak, _VK4_STEPS) for peak in peaks]
    residuals = np.array([both - kerr - cascade for kerr, cascade, both in readings])
    derived = np.array([_vk4_derived(chi3, peak) for peak in peaks])
    # The stepper: halving the step at the top intensity, where the nonlinear phases
    # are largest. Measured 2.2e-4 of R there; halving at the lowest intensity too gave
    # 2.4e-4, the same share, so that run is not repeated here.
    kerr, cascade, both = _vk4_readings(chi3, peaks[-1], 2 * _VK4_STEPS)
    stepper = abs(both - kerr - cascade - residuals[-1]) / abs(residuals[-1])
    assert stepper < 1e-3

    # R is of second order: the slope of log|R| against log I is 2 within the
    # third-order terms' share at the top, of the order of delta L (0.038), phi_K
    # (0.056) and phi_c / (dk L) (1e-3) there. The bound, 0.05, allows a third-order
    # share of up to 0.05 ln 8 = 10 % at the top. Measured 2.0065.
    # R has the derived sign (negative: delta < 0 for chi3 > 0) at every intensity.
    assert np.all(np.sign(residuals) == np.sign(derived))
    slope = np.polyfit(np.log(_VK4_SCALES), np.log(np.abs(residuals)), 1)[0]
    assert abs(slope - 2.0) <= 0.05, slope

    # No term linear in I: R = c1 I + c2 I^2 + c3 I^3 + c4 I^4 through the four
    # points (I in units of the lowest); c1 is a combination of the R's, whose
    # stepper errors (the measured share above, times R) it can carry with the
    # weights of the interpolation's first row. Measured -5.3e-12 rad against 8.4e-9:
    # the bound is that envelope, 1600 times the measured value, which is not the
    # stepper's error but the interpolation's alias of the I^5 term (weight -64 on c1).
    scales = np.array(_VK4_SCALES)
    vandermonde = np.vstack([scales**power for power in (1, 2, 3, 4)]).T
    weights = np.linalg.inv(vandermonde)[0]
    c1 = float(weights @ residuals)
    assert abs(c1) <= 2.0 * stepper * float(np.abs(weights) @ np.abs(residuals))

    # The I^2 coefficient: R / I^2 = c2 + c3 I + c4 I^2 through the four points,
    # against the derived term at the lowest intensity (R2 is exactly quadratic in
    # the field's square). The tolerance: the walk-off's bound a (nu L)^2 (0.029), the
    # stepper's envelope (twice the measured share) and the fit's spread, the c2 of
    # the same fit through the lower three points with c4 dropped. Measured c2 within
    # 2.2e-3 of the derived term (tolerance 0.030); the two equations above solved
    # with the walk-off give +3.1e-3.
    c2, spread_fit = (
        np.polyfit(scales[:count], residuals[:count] / scales[:count] ** 2, count - 2)[
            -1
        ]
        for count in (4, 3)
    )
    _, _, nu = _vk4_constants()
    walk_off = 4.0 * math.log(2.0) / _VK4_FWHM**2 * (nu * _VK4_LENGTH) ** 2
    tolerance = walk_off + 2.0 * stepper + abs(spread_fit / c2 - 1.0)
    assert abs(c2 / derived[0] - 1.0) <= tolerance, (c2, derived[0], tolerance)
    # The cross term is resolved: without the cross-phase and self-phase-depletion
    # terms, delta Phi'(dk) alone is 0.64 of it; the 1/dk asymptote -phi_c delta / dk
    # alone is 0.35 of it.
    assert tolerance < 0.1

    # The cancellation case: at the lowest intensity the Kerr phase cancels the
    # cascade's (phi_K + phi_c is 7.7e-9 of phi_K and 3.2e-5 of R, measured), so the
    # combined run's phase is R itself: 2.4e-4 of the Kerr phase. Against the derived
    # term with the tolerance above, the third-order share at this intensity (c3 / c2
    # of the fit, 2.9e-3) and the imbalance: measured 5.0e-3 (2.2e-3 of it the pulse's,
    # as for c2).
    kerr, cascade, both = readings[0]
    assert abs(kerr + cascade) <= 1e-3 * abs(both)
    assert abs(both) <= 1e-3 * abs(kerr)
    fit = np.polyfit(scales, residuals / scales**2, 2)
    third = abs(fit[-2] / fit[-1])
    assert abs(both / derived[0] - 1.0) <= tolerance + third + abs(
        kerr + cascade
    ) / abs(both), (both, derived[0])


# --- V-E5 with the Kerr term -----------------------------------------------------
#
# SEP 8 section 7, row V-E5 (the mask of section 4.5): energy is conserved in a
# lossless run whose in-band source falls partly off the mask, here with the cubic in
# the source. The Kerr term
# is lossless in the same sense as the quadratic: P = eps0 chi3 (E.E) E is the gradient
# of eps0 chi3 (E.E)^2 / 4, so the work it does on the field over a period integrates
# to zero, and its projection on the branches conserves their energy as the
# quadratic's does. The case is V-E5's off-mask case in test_crystal_nonlinear.py: two
# 20 fs pulses at 650 and 900 nm with a 0.5 um waist on the 16 x 8 grid, the optic axis
# along x, cutoff 0.9, 20 um, d22 and d12 = d26 at 2e-12 m/V, 5e9 V/m, with the product
# box at the Kerr test margin 0.45. chi3 = 1e-21 m^2/V^2 (a test value): about 0.5 rad
# of self-phase at the peak. Run with chi3 alone and with both terms.

_VE5_LENGTH = 20e-6
_VE5_CHI3 = 1e-21


def _ve5_case(d: float, steps: int) -> CrystalCase:
    """V-E5's off-mask case with chi3, and d22 = d12 = d26 = `d` (m/V)."""
    tensor = np.zeros((3, 6))
    tensor[1, 1] = tensor[0, 1] = tensor[1, 5] = d
    pulses = [
        quasi_cw_launch(
            branch=0,
            wavelength=wavelength,
            fwhm=20e-15,
            peak_field=5e9,
            waist=0.5e-6,
            phase=phase,
        )
        for wavelength, phase in ((650e-9, 0.5), (900e-9, -0.3))
    ]
    return crystal_case(
        FreeGrid(2.5e-6, 16, 2.5e-6, 8),
        uniaxial_medium(1.6, 1.5, tensor, chi3=_VE5_CHI3),
        CUTOFF_ORIENTATION,
        sum_launches(*pulses),
        frame=CrystalFrame.branch("ordinary", wavelength=WAVELENGTH),
        length=_VE5_LENGTH,
        steps=steps,
        grid=FieldGrid.from_limits(_VE5_LENGTH, WAVELENGTH, (5e-7, 2e-6), 4e-13),
        thresholds=dataclasses.replace(
            CUTOFF_THRESHOLDS, product_margin=KERR_TEST_THRESHOLDS.product_margin
        ),
    )


def _ve5_drift(case: CrystalCase) -> tuple[float, np.ndarray]:
    """The run's relative change of ``crystal_energy``, and its final state."""
    launch = case.translation.problem.initial.field0
    state = run_final(case)
    weights = energy_weights(case.grid.n_omega, case.grid.dt, kind="field")
    before = crystal_energy(launch, case.tables, weights)
    return crystal_energy(state, case.tables, weights) / before - 1.0, state


_VE5_TERMS = [pytest.param(0.0, id="chi3"), pytest.param(2e-12, id="chi2-chi3")]

_VE5_SHARES = [
    pytest.param(0.0, 2e-3, id="chi3"),
    pytest.param(2e-12, 0.08, id="chi2-chi3"),
]
"""d (m/V) and the least off-M share of the in-band source the case must have."""


@pytest.mark.medium
@pytest.mark.parametrize(("d", "least_share"), _VE5_SHARES)
def test_v_e5_energy_is_conserved_with_the_kerr_term_off_the_mask(d, least_share):
    # 5.3 s per case: 16 and 32 steps on 128 columns at n_to = 2048.
    coarse, fine = _ve5_case(d, 16), _ve5_case(d, 32)
    problem = fine.translation.problem
    launch = problem.initial.field0
    # The support condition of the conservation, as in V-E5's test in
    # test_crystal_nonlinear.py: a windowed cubic is not a gradient, so the launch
    # must be absent where the fine temporal window is below one. Measured 1.9e-16 of
    # the peak there.
    assert _edge_level(launch, fine) < 1e-6
    # There is a source, and part of it in the band falls off M: off-M shares of the
    # in-band source of 3.4e-3 (chi3 alone) and 0.11 (both), measured. The cubic alone
    # puts little in-band source off M; the quadratic's products of the two colours
    # put much more. Each case is held to its own share (0.6 and 0.7 of the measured).
    shares = CrystalPass(problem, node_chunk=fine.tables.admitted.shape[0]).mask_shares(
        launch
    )
    assert shares.on_mask > 0.0 and shares.off_mask > 0.0, shares
    assert shares.off_mask >= least_share * (shares.off_mask + shares.on_mask), shares
    drift_coarse, _ = _ve5_drift(coarse)
    drift, state = _ve5_drift(fine)
    weights = energy_weights(fine.grid.n_omega, fine.grid.dt, kind="field")
    assert off_mask_energy(state, fine.tables, weights) == 0.0
    # Class T, as V-E5's: the drift is the stepper's error on the oscillating
    # coefficients, measured 4.5e-8 and 1.1e-9 at 16 and 32 steps (chi3 alone), 5.9e-8
    # and 1.2e-9 (both), ratios of 42 and 48, pre-asymptotic (the slow test below shows
    # them rising to 130 by 128 steps). A defect that does not fall with the step
    # shows in the two-level check above |drift(16)| / 2^4 = 4e-9. The bound on
    # drift(32) is empirical, about 25 times the measured 1.2e-9: a guard against a
    # gross change; the claim, no floor, is the two-level check's. The coarse drift
    # must be the stepper's error on a source that is there: a run with no nonlinear
    # term has a drift of rounding size (at most 2.2e-16 measured), which the
    # two-level check alone could pass.
    assert abs(drift_coarse) > 1e-9, drift_coarse
    assert abs(drift) < 3e-8
    assert abs(drift) <= abs(drift_coarse) / 2**4


@pytest.mark.slow
@pytest.mark.parametrize("d", _VE5_TERMS)
def test_v_e5_kerr_drift_falls_at_the_stepper_s_order(d):
    # 24 s per case: 16 to 128 steps. The medium test's two-level check extended to
    # four levels: each halving divides the drift by at least 2^5 from 32 steps on,
    # measured 101 and 130 (chi3 alone), 103 and 131 (both), so no floor down to
    # 1e-13 of the energy.
    drifts = [_ve5_drift(_ve5_case(d, steps))[0] for steps in (16, 32, 64, 128)]
    assert abs(drifts[0]) < 3e-7
    for coarse, fine in itertools.pairwise(drifts[1:]):
        assert abs(fine) <= abs(coarse) / 2**5, drifts


# --- Self-focusing on a line grid --------------------------------------------------
#
# The Kerr term's transverse effect: the beam's width. On a line grid the paraxial
# equation of one branch, a_z = (i / 2k) a_xx + i g |a|^2 a with g = (w / c) n_K
# eps0 c / 2 (the self-phase rate per unit |a|^2: V-K1), has the virial identity
# (the variance identity, derived here, not taken from the SEP): for the
# second moment V = int x^2 |a|^2 / N about the centroid, with N = int |a|^2,
#
#     V''(z) = (2 / k^2) int |a_x|^2 / N - (g / k) int |a|^4 / N,
#
# at a plane where the phase is flat (V' = 0) and with the centroid at rest. In one
# transverse dimension the Kerr term is the second one, and g / k = n_K eps0 c / (2 n)
# is the same at every frequency, so over the pulse (V and N summed over the time
# slices of the equal-flux analytic signal psi) the Kerr part of V''(0) is
#
#     K = -(n_K eps0 c / (2 n)) sum |psi|^4 / sum |psi|^2,
#
# negative (focusing) for chi3 > 0 and positive for chi3 < 0. The route is not
# paraxial: its propagator is sqrt(k^2 - q^2) and the equal-flux field of a column
# at angle theta_q has |e|^2 = 1 / (n cos theta_q). The first correction to K for a
# Gaussian exp(-x^2 / w^2) at one frequency, derived with these two (by series in
# q / k, symbolic algebra), is a factor 1 + 31 / (4 (k w)^2): 2.3e-4 here, 3 and 14
# times the test's two tolerances, so the test includes it. The next term is of
# order 1 / (k w)^4 = 9e-10 here, times a coefficient not derived here. The route
# also has a term of second order in chi3, even in chi3, which the paraxial identity
# does not have and the reference omits; the test reads it from the two signs
# (below).
#
# The case: an ordinary pulse (n_o = 1.66, the field along y for every column of a
# line in the x-z plane, so no longitudinal field) at 1030 nm, 100 fs, waist 18 um on
# 64 nodes over 200 um, 0.4 mm (a quarter of the Rayleigh length), chi3 = +-1e-20, at
# 0.2 of the critical intensity of the 1D Gaussian (B = 0.07). V''(0) is read from
# five saved planes by Richardson extrapolation of the centred differences, and the
# linear run's V'' (the diffraction term) is subtracted.

_FOCUS_LENGTH = 4e-4
_FOCUS_WAIST = 18e-6
_FOCUS_SPACE = LineGrid(100e-6, 64)
_FOCUS_INDEX = 1.66
_FOCUS_POWER_RATIO = 0.2
"""Peak intensity over 2 sqrt(2) / (n k0^2 n_K w^2), the 1D Gaussian's critical one."""


def _focus_grid() -> FieldGrid:
    """800 to 1400 nm, 600 fs (n_t 864): the band holds the pulse to 1e-30."""
    return FieldGrid.from_limits(_FOCUS_LENGTH, WAVELENGTH, (800e-9, 1400e-9), 6 * FWHM)


def _focus_kerr_index() -> float:
    field = np.array([0.0, 1.0 / math.sqrt(_FOCUS_INDEX), 0.0])
    return kerr_index(CHI3, field=field)


def _focus_run(chi3: float | None, steps: int) -> Output:
    """Five planes over the length, `steps` fixed steps, chi3 or none."""
    grid = _focus_grid()
    k0 = OMEGA / C
    intensity = (
        _FOCUS_POWER_RATIO
        * 2.0
        * math.sqrt(2.0)
        / (_FOCUS_INDEX * k0**2 * _focus_kerr_index() * _FOCUS_WAIST**2)
    )
    # Line energy, J/m: peak flux times the Gaussian's x and t integrals.
    energy = (
        intensity
        * _FOCUS_WAIST
        * math.sqrt(math.pi / 2.0)
        * FWHM
        * math.sqrt(math.pi / (4.0 * math.log(2.0)))
    )
    settings = SimulationSettings(
        backend="numpy_ref",
        controller=PIController(rtol=1e-6, atol=0.0),
        n_save=5,
        schedule=FixedSchedule.uniform(0.0, _FOCUS_LENGTH, _FOCUS_LENGTH / steps),
        dz_init=_FOCUS_LENGTH / steps,
        dz_max=_FOCUS_LENGTH / steps,
        stats=StatsSpec(names=("product_margin_share",)),
    )
    simulation = Simulation.from_crystal(
        grid,
        _FOCUS_SPACE,
        uniaxial_medium(_FOCUS_INDEX, 1.55, chi3=chi3),
        CrystalOrientation.from_wave_normal(0.4, 0.0),
        CrystalLaunch.ordinary(
            SpatialPulse(
                GaussianPulse(wavelength=WAVELENGTH, fwhm=FWHM, energy=energy),
                _FOCUS_WAIST,
            )
        ),
        thresholds=KERR_TEST_THRESHOLDS,  # test values: Appendix E sets none
        settings=settings,
        mask_warning=None,
        launch_budget=1e-6,  # measured removed share 1e-16
        frame=CrystalFrame.branch("ordinary", wavelength=WAVELENGTH),
        absorber=False,
        spatial_absorber=False,
    )
    return simulation.run(MemoryOutput())


def _focus_nodes(output: Output, z: float) -> np.ndarray:
    """The ordinary branch at the nodes, (node, bin), kernel convention."""
    lab = branch_amplitudes(output, z, convention="kernel")
    return np.fft.ifft(lab[:, 0, :], axis=0)


def _focus_second_moment(output: Output, z: float) -> float:
    """The energy-weighted second moment in x about the centroid, m^2."""
    grid = _focus_grid()
    weights = energy_weights(grid.n_omega, grid.dt, kind="field")
    density = np.sum(weights * np.abs(_focus_nodes(output, z)) ** 2, axis=-1)
    x = np.asarray(_FOCUS_SPACE.x)
    centroid = np.sum(density * x) / np.sum(density)
    return float(np.sum(density * (x - centroid) ** 2) / np.sum(density))


def _focus_curvature(output: Output) -> tuple[float, float]:
    """V''(0) by Richardson from planes 0, h, 2h and from 0, 2h, 4h (fine, coarse).

    ``V(h) - V(0) = V'' h^2 / 2 + V'''' h^4 / 24`` when V' and V''' vanish at 0,
    so ``(16 D(h) - D(2h)) / (6 h^2)`` is V''(0) to order h^4.
    """
    z = np.asarray(output["z"])
    moments = [_focus_second_moment(output, float(plane)) for plane in z]
    step = float(z[1] - z[0])

    def richardson(level: int) -> float:
        h = level * step
        near = moments[level] - moments[0]
        far = moments[2 * level] - moments[0]
        return (16.0 * near - far) / (6.0 * h**2)

    return richardson(1), richardson(2)


@pytest.mark.medium
def test_kerr_self_focusing_bends_the_beam_width_by_the_virial_identity():
    # 2.5 s: a linear run of 4 steps and two Kerr runs of 16 on 64 nodes.
    grid = _focus_grid()
    linear = _focus_run(None, 4)
    lin_fine, _ = _focus_curvature(linear)

    # The diffraction term first, exact for the route's propagator: free columns move
    # ballistically at dx/dz = q / k_z, so V'' = 2 <q^2 / k_z^2> over the launch, and
    # V is quadratic in z, which the extrapolation takes exactly. Measured -1.4e-12
    # of it, the same at both levels and at each of the four planes (against
    # V(0) + V'' z^2 / 2): systematic, not the sums' rounding, and its source is not
    # identified (the discrete x moment against the q-space sum is part of it). The
    # bound is the worst-case rounding of the differences: V(0) / (V'' h^2) = 135 times
    # the rounding of the nested sums (433 bins, then 64 nodes: depth 497), carried by
    # the stencil's weights (16 + 15 + 1) / 6: 7.9e-11, 56 times the residual.
    lab = branch_amplitudes(linear, 0.0, convention="kernel")
    weights = energy_weights(grid.n_omega, grid.dt, kind="field")
    density = weights * np.abs(lab[:, 0, :]) ** 2
    q = np.asarray(_FOCUS_SPACE.k_x)[:, None]
    k = _FOCUS_INDEX * np.asarray(grid.omega)[None, :] / C
    # Only where the launch is (on the mask: propagating, k_z > 0); the low bins
    # and the steep columns, where k^2 <= q^2, hold none of it.
    held = density > 0.0
    slope = np.divide(q**2, k**2 - q**2, out=np.zeros_like(density), where=held)
    exact = 2.0 * float(np.sum(density * slope) / np.sum(density))
    step = _FOCUS_LENGTH / 4
    v0 = _focus_second_moment(linear, 0.0)
    rounding = gamma(sum(density.shape)) * v0 / (exact * step**2) * 32.0 / 6.0
    assert abs(lin_fine / exact - 1.0) <= rounding, (lin_fine, exact, rounding)

    # The Kerr term: -(n_K eps0 c / 2n) sum |psi|^4 / sum |psi|^2 over the launch's
    # nodes and fine time samples, psi the equal-flux analytic signal in V/m.
    nodes = _focus_nodes(linear, 0.0)
    full = np.zeros((nodes.shape[0], grid.n_to), dtype=complex)
    full[:, np.asarray(grid.crop_index)] = nodes
    psi = (2.0 / grid.n_t) * grid.n_to * np.fft.ifft(full, axis=-1)
    paraxial = (
        -_focus_kerr_index()
        * EPS0
        * C
        / (2.0 * _FOCUS_INDEX)
        * float(np.sum(np.abs(psi) ** 4) / np.sum(np.abs(psi) ** 2))
    )
    kw = _FOCUS_INDEX * OMEGA / C * _FOCUS_WAIST
    nonparaxial = 31.0 / (4.0 * kw**2)
    relatives, estimates = [], []
    for sign in (1.0, -1.0):
        output = _focus_run(sign * CHI3, 16)
        fine, coarse = _focus_curvature(output)
        measured = fine - lin_fine
        relative = measured / (sign * paraxial) - 1.0
        # Class T. The fine level's truncation error is (coarse - fine) / 15 to
        # leading order: 5.6e-7 (+) and 2.3e-6 (-) of K. The residual after the
        # correction, -6.9e-6 (+) and +1.0e-5 (-), is mostly the term of second order
        # in chi3 that the reference omits: even in chi3, so of opposite signs in the
        # two relative readings, 7.6e-6 of K (their half-difference less the
        # truncation estimates). The tolerance, twice the difference of the two levels
        # (1.7e-5 and 7.0e-5), is 30 times the truncation estimate and covers that
        # term by a factor of 2.4 (+): calibrated, not derived. The stepper's share
        # (halving the step): 3e-12 and 2e-11 of K.
        tolerance = 2.0 * abs(coarse - fine) / abs(paraxial)
        assert abs(relative - nonparaxial) <= tolerance, (sign, relative, tolerance)
        # The correction is resolved.
        assert tolerance < 0.5 * nonparaxial
        relatives.append(relative)
        estimates.append(abs(coarse - fine) / abs(paraxial) / 15.0)
        # The beam stays well inside the product box: share at its margin, measured
        # 6.8e-10 (+) and 9.0e-10 (-) on the ordinary branch. A guard, 11 times the
        # larger.
        _, shares = crystal_statistic(output, "product_margin_share")
        assert np.asarray(shares)[-1][0] < 1e-8
    # The even term cancels in the mean of the two readings, which holds the
    # correction to the extrapolation's truncation: measured 1.6e-6 of K from it,
    # against a mean truncation estimate of 1.4e-6 (the residual also holds the next
    # nonparaxial term, of order 1 / (k w)^4). Tolerance four times that estimate.
    mean = 0.5 * (relatives[0] + relatives[1])
    truncation = 0.5 * (estimates[0] + estimates[1])
    assert abs(mean - nonparaxial) <= 4.0 * truncation, (mean, truncation)
