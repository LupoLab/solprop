# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The isotropic Kerr term on the crystal route in runs: V-K1, E_z and V-K2 (SEP 8).

Each run is built with ``Simulation.from_crystal`` on the plane wave, with a medium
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
absent: 3 w0 (343 nm) lies 1.3e15 rad/s, 23 spectral widths of the cube, above the
active band's top (455 nm), so the projection drops it and the reference has none.

Tolerances. Rounding bounds (class R) come from :mod:`bounds`; the stepper's error
(class T) is estimated by halving the step, and an envelope is that estimate times
two. Run times in the comments were measured serially on the development machine.
"""

import functools
import math

import numpy as np
import pytest

from backends.crystal_cases import KERR_TEST_THRESHOLDS
from backends.crystal_runs import optics_signal, optics_spectrum
from bounds import fft_bound, gamma
from builders import biaxial_medium, uniaxial_medium
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
    forward_branches,
    kerr_index,
    kerr_index_transverse,
    kerr_phase_rate,
)
from solprop.driver import Simulation, SimulationSettings
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, PlaneWaveGrid
from solprop.output import MemoryOutput
from solprop.output.store import Output
from solprop.processing.crystal import branch_amplitudes
from solprop.pulses import GaussianPulse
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
    steps' transforms.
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
        + 10.0 * second_order**2 / measured_b
        + steps * fft_bound(grid.n_to)
    )
    # Not vacuous: the second-order term is resolved.
    assert second_order > 10.0 * tolerance
    return phase - _peak_phase(measured_b), tolerance


@pytest.mark.medium
@pytest.mark.parametrize(("b_integral", "steps"), [(0.1, 8), (1.0, 16)])
def test_v_k1_self_phase_against_the_b_integral(b_integral, steps):
    # 1.2 s and 1.3 s: three plane-wave runs of 1536 samples each (the linear one
    # shared).
    # V-K1 (SEP 8 section 7, note 1), second half: chi(2) off, a diagonal biaxial
    # crystal along principal axis 3, a 100 fs pulse at 1030 nm on the y branch
    # (E_z = 0), B = 0.1 and 1 (chi3 = 1e-21 and 1e-20 at one launch). The scalar
    # model's n2 with that axis's index is the branch's Kerr index (its field is
    # y / sqrt(1.6)).
    make, orientation, branch, _ = _CASES["biaxial"]
    e = _branch_field(make(CHI3), orientation, branch)
    assert kerr_index(CHI3, field=e) == pytest.approx(
        kerr_index_transverse(CHI3, index=_SLOW_INDEX), rel=1e-13
    )
    # The phase at the peak, optics convention: advancing for chi3 > 0. Measured
    # 4.4e-12 rad against 2.4e-11 (B = 0.1; stepper estimate 2.2e-14) and 4.4e-7
    # against 1.3e-6 (B = 1; stepper estimate 3.4e-9).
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
    # Measured: 7.6e-9 against 2.2e-8 (B = 0.1; T1 8.5e-4, T2 2.2e-6) and 9.5e-6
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

    ``n_o = 1.7``, ``n_e = 1.5``, ``theta = pi / 4``; ``tan rho = (n^2 / 2)
    sin 2 theta |1 / n_e^2 - 1 / n_o^2|`` (derived in
    ``tests/crystal/test_crystal_limits.py``): 1.591 and 0.124 rad.
    """
    theta, n_o, n_e = math.pi / 4, 1.7, 1.5
    index = 1.0 / math.sqrt(
        math.cos(theta) ** 2 / n_o**2 + math.sin(theta) ** 2 / n_e**2
    )
    rho = math.atan(
        0.5 * index**2 * math.sin(2.0 * theta) * (1.0 / n_e**2 - 1.0 / n_o**2)
    )
    return index, rho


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
    # N > 2 h). Measured 2.3e-17 and 8e-18 of them.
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
    # magnitudes. Measured 2.5e-17 of the magnitudes.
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
    ratio = -4.0 * step / (grid.n_t * EPS0 * CHI3 * _PAIR_OMEGA) * modified / overlap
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
    # The exact form to rounding (measured 3e-16 and 7e-17).
    assert abs(ratio - 0.75 - correction) <= 1e-12
    # The narrowband statement: 3/4 to the bandwidth term, bounded by the triangle
    # inequality, int |A_3| |d/dt((A_1 . A_1) A_1)| dt / (4 w |O|) (4.3e-3 and 7.1e-3).
    # Measured |ratio - 3/4| 3e-16 at the launch (the symmetric cancellation the
    # bound does not see; so far below it) and 6.9e-5 after 100 um.
    bound = (
        step
        * float(
            np.sum(np.linalg.norm(a_3, axis=0) * np.linalg.norm(cube_slope, axis=0))
        )
        / (4.0 * _PAIR_OMEGA * abs(overlap))
    )
    assert abs(ratio - 0.75) <= bound
    assert bound < 1e-2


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
    # fundamental. Class T: the fluence's drift against the stepper's envelope,
    # twice its halving estimate; it must converge (by at least 8 on halving, a
    # third-order method's; measured 65).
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
    # Measured drift 3.3e-7 (16 steps) and -5.1e-9 (32).
    assert abs(drifts[0]) <= 2.0 * abs(drifts[0] - drifts[1])
    assert abs(drifts[1]) <= abs(drifts[0]) / 8.0
    # The harmonic's share went from 0.20 to 0.51: 0.31 of the energy moved, six
    # orders above the drift.
    (before, after), _ = shares
    assert before == pytest.approx(0.2, rel=1e-6)
    assert after - before > 0.25
    assert after - before > 1e5 * abs(drifts[0])
