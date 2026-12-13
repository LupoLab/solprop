# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Kerr term on envelope grids: V-K2's envelope half and V-K3 (SEP 8 section 7).

On an envelope grid the crystal pass forms the envelope of the Kerr polarisation
(kernel convention, ``c = exp(+i omega0 t)``, section 4.10)

    P_A = (1/4) eps0 chi3 [ (A.A) A c^2 + G + conj(G) conj(c)^2 ],
    G = (A.A) conj(A) + 2 (A.conj(A)) A,

the third-harmonic group, the self- and cross-phase group and the doubly conjugated
group. The last two carrier groups are the ones a field grid forms without being told
and an envelope grid forms only by these terms; their references here:

- **V-K2, envelope half.** The run of ``test_crystal_kerr.py``'s V-K2 (pulses at
  1500 nm and 500 nm on the slow branch), its states at the launch and after 100 um
  mapped onto the envelope twin of its grid (``envelope_grids.twin_envelope_grid``,
  carrier on the odd bin 205) and evaluated by the envelope pass. Appendix C.2's
  balance read off the envelope pass's own polarisation: the full sum is zero, the
  ``w`` band's half is ``+3/4`` (the doubly conjugated group alone feeds it) and the
  ``3 w`` band's ``-3/4`` (the third-harmonic group), and with the ``w`` band's
  third-harmonic product removed the total is ``+3/4``. The total alone holds for any
  conservative pass, an empty one included, and the self group alone is
  conservative: the halves are what see a group missing. Each half also equals the
  field pass's on the same state, to rounding. The sums are homogeneous of degree
  zero in the state, so they cannot see a wrong factor in the state's map; V-K3 and
  V-P1's launch premise do.
- **V-K3.** A fundamental at absolute bin 66 and its second harmonic at bin 132 on
  the 410 to 2300 nm band (absolute bins 18 to 211, so ``3 l <= h`` and both
  ``+/- 2 omega0`` groups land on the band), 10 fs pulses, the Kerr term alone. The
  envelope run, 8 fixed steps, equals the map of the field run, whose real cores form
  every group without a switch, on every active bin, to a derived rounding budget;
  the doubly conjugated group carries a stated share of the admitted polarisation,
  so that a pass without it, or with the groups skipped, departs by far more. V-K3
  is scalar (one branch, ``d = 0``): the vector structure of ``G`` is invisible to
  it and to V-K2, and V-P1's first form (``test_crystal_parity.py``) carries it
  through the cross-polarised harmonic.

Neither comparison involves a temporal absorber: the envelope absorber term is the
rotating-wave form of the field grid's (section 6.5), which differs from it by a
conjugate coupling of the field in the collar, a term that is not rounding. The V-K3
envelope grid is therefore assembled without one (``unqualified_envelope``). Both
V-K3 runs keep the temporal window: the light the run generates rings into the
collar (1.5e-3 of the field's largest value there after 100 um), the window changes
each run by 2.6e-9 of the state, and the twins' window parts of the source, which
alias differently on their different fine grids, are asserted to agree to a tenth
of the part, their difference entering the tolerance.
"""

import functools
import math

import numpy as np
import pytest

from backends.crystal_cases import (
    ENVELOPE_FRAME,
    KERR_TEST_THRESHOLDS,
    LENGTH,
    ORIENTATION,
    kerr_medium,
    make_envelope_crystal_problem,
)
from backends.test_crystal_kerr import (
    _BIAXIAL,
    _PAIR_OMEGA,
    _pair_grid,
    _pair_run,
)
from backends.test_crystal_parity import WINDOW_AGREEMENT, _window_part
from bounds import fft_bound, propagation_growth
from builders import biaxial_medium
from envelope_grids import active_bins, parity_tolerance, state_map, twin_envelope_grid
from sessions.executors import IDENTITY
from sessions.runs import final_field
from solprop.backends.numpy_ref import crystal_pass as crystal_pass_module
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.backends.session import ExecutionOptions
from solprop.constants import EPS0, C
from solprop.crystal import (
    CrystalFrame,
    CrystalOrientation,
    kerr_phase_rate,
)
from solprop.grid import EnvelopeGrid, FieldGrid, PlaneWaveGrid
from solprop.processing.crystal import branch_amplitudes
from solprop.stepper import FixedSchedule, PIController
from solprop.translate import crystal
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_envelope import carrier_lattice, kerr_harmonics_on_band
from solprop.translate.problem import PropagationProblem, Translation
from solprop.translate.routes import crystal_tables_of

CHI3 = 1e-20
"""The Kerr coefficient of ``test_crystal_kerr.py``'s runs, m^2/V^2 (a test value)."""


def _offsets(grid: EnvelopeGrid) -> np.ndarray:
    """Each coarse bin's signed offset from the carrier, from the frequencies."""
    return np.rint((grid.omega - grid.omega0) / grid.d_omega).astype(np.int64)


def _carrier(grid: EnvelopeGrid) -> np.ndarray:
    """``exp(+i m d_omega t)`` on the centred fine axis, from integers.

    ``t_n = (n - n_to / 2) T / n_to`` and ``omega0 = 2 pi m / T`` give
    ``(-1)^m exp(2 pi i m n / n_to)``; built here, not read from the tables.
    """
    m = carrier_lattice(grid).bin
    n = np.arange(grid.n_to)
    return (-1.0) ** m * np.exp(2j * math.pi * ((m * n) % grid.n_to) / grid.n_to)


def _fine_envelope(spectra: np.ndarray, grid: EnvelopeGrid) -> np.ndarray:
    """The envelope on the fine samples of coarse kernel spectra ``(..., n_omega)``.

    ``A_n = (1 / n_t) sum_j S_j exp(2 pi i j n / n_to)``, the pass's own synthesis
    (the coarse bins at their offsets, the inverse transform, the pad scale), placed
    from the frequencies rather than the crop index.
    """
    fine = np.zeros((*spectra.shape[:-1], grid.n_to), complex)
    fine[..., _offsets(grid) % grid.n_to] = spectra
    return (grid.n_to / grid.n_t) * np.fft.ifft(fine, axis=-1)


def _coarse(signal: np.ndarray, grid: EnvelopeGrid) -> np.ndarray:
    """The raw forward transform of fine samples, read at the coarse bins."""
    return np.fft.fft(signal, axis=-1)[..., _offsets(grid) % grid.n_to]


def _kerr_groups(envelope: np.ndarray, carrier: np.ndarray, chi3: float):
    """The three carrier groups of the Kerr envelope polarisation, ``(..., 3, n_to)``.

    Formed here from section 4.10's expression, independently of the pass's core.
    """
    s = np.sum(envelope * envelope, axis=-2, keepdims=True)
    n = np.sum(envelope * np.conj(envelope), axis=-2, keepdims=True)
    g = s * np.conj(envelope) + 2.0 * n * envelope
    factor = 0.25 * EPS0 * chi3
    return (
        factor * s * envelope * carrier**2,
        factor * g,
        factor * np.conj(g) * np.conj(carrier) ** 2,
    )


# --- V-K2, the envelope half ----------------------------------------------------------


@functools.cache
def _pair_twin() -> EnvelopeGrid:
    return twin_envelope_grid(_pair_grid())


@functools.cache
def _pair_envelope_problem() -> PropagationProblem:
    """The V-K2 crystal on the twin, with no light: only its pass is evaluated."""
    grid = _pair_twin()
    return assemble_crystal(
        grid,
        PlaneWaveGrid(),
        biaxial_medium(*_BIAXIAL, chi3=CHI3),
        CrystalOrientation(np.eye(3)),
        np.zeros((1, 2, grid.n_omega), complex),
        frame=CrystalFrame.branch("slow", wavelength=2.0 * math.pi * C / _PAIR_OMEGA),
        thresholds=KERR_TEST_THRESHOLDS,  # test values: Appendix E sets none
        controller=PIController(rtol=1e-6, atol=0.0),
        save_planes=[LENGTH],
        dz_max=LENGTH,
        dz_init=LENGTH,
        schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH),
        unqualified_envelope=True,  # no run, so no absorber is needed
    ).problem


def _balance(
    spectrum: np.ndarray,
    polarisation: np.ndarray,
    grid: EnvelopeGrid,
) -> dict[str, float]:
    """Appendix C.2's sums read off an envelope evaluation, in its normalisation.

    `spectrum` and `polarisation` are the laboratory field's coarse spectrum and the
    pass's polarisation spectrum, ``(3, n_omega)``. The sums ``sum w Im(X^* . Y)``
    of the envelope are those of the field grid times ``4 n_te n_to,e / (n_tf
    n_to,f)`` (each of ``X`` and ``Y`` maps with ``2 (-1)^m`` and the ratio of the
    sample counts that scale it, ``n_t`` for the state, ``n_to`` for the raw
    polarisation), so the field test's normalisation ``-4 dt_f / (n_tf eps0 chi3 w
    O)`` becomes ``-dt_e / (n_te eps0 chi3 w O)``, ``dt`` the fine step and ``O``
    the overlap ``int Im[(psi_3 . psi_1^*) (psi_1^* . psi_1^*)] dt``, a time
    integral formed on the envelope's own fine samples. That sum is exact there:
    the integrand's spectrum reaches absolute bin ``3 h - l``, below the twin's
    ``n_to``.
    """
    omega = np.asarray(grid.omega)
    fundamental = omega < 2.0 * _PAIR_OMEGA
    carrier = _carrier(grid)
    # Kernel analytic signals Z = A c of the two bands; psi = conj(Z).
    a_1 = _fine_envelope(np.where(fundamental, spectrum, 0.0), grid)
    a_all = _fine_envelope(spectrum, grid)
    z_1, z_all = a_1 * carrier, a_all * carrier
    psi_1, psi_3 = np.conj(z_1), np.conj(z_all - z_1)
    step = grid.n_t * grid.dt / grid.n_to
    overlap = step * float(
        np.sum(
            np.imag(
                np.einsum("km,km->m", psi_3, np.conj(psi_1))
                * np.einsum("km,km->m", np.conj(psi_1), np.conj(psi_1))
            )
        )
    )
    scale = -step / (grid.n_t * EPS0 * CHI3 * _PAIR_OMEGA) / overlap

    magnitude = float(np.sum(omega * np.abs(spectrum) * np.abs(polarisation)))
    total = float(np.sum(omega * np.imag(np.conj(spectrum) * polarisation)))
    terms = scale * omega * np.imag(np.conj(spectrum) * polarisation)
    # The w band's third-harmonic product (1/4) eps0 chi3 (A_1 . A_1) A_1 c^2, windowed
    # as the pass windows; it lands on the 3 w band.
    window = np.asarray(_pair_envelope_problem().grids.t_window_fine)
    product = 0.25 * EPS0 * CHI3 * np.einsum("km,km->m", a_1, a_1) * a_1 * carrier**2
    removed = _coarse(product * window, grid)
    modified = float(
        np.sum(omega * np.imag(np.conj(spectrum) * (polarisation - removed)))
    )
    removed_magnitude = float(np.sum(omega * np.abs(spectrum) * np.abs(removed)))

    # The bandwidth term of the field test: ratio = 3/4 - R / (4 w O), R = int
    # Re[A_3^* . d/dt((A_1 . A_1) A_1)] dt, the optics envelopes about w and 3 w;
    # and its triangle bound.
    times = step * np.arange(grid.n_to)
    slow_1 = psi_1 * np.exp(1j * _PAIR_OMEGA * times)
    slow_3 = psi_3 * np.exp(3j * _PAIR_OMEGA * times)
    cube = np.einsum("km,km->m", slow_1, slow_1) * slow_1
    frequencies = 2.0 * math.pi * np.fft.fftfreq(grid.n_to, step)
    cube_slope = np.fft.ifft(1j * frequencies * np.fft.fft(cube, axis=-1), axis=-1)
    bandwidth = step * float(
        np.sum(np.real(np.einsum("km,km->m", np.conj(slow_3), cube_slope)))
    )
    bound = (
        step
        * float(
            np.sum(np.linalg.norm(slow_3, axis=0) * np.linalg.norm(cube_slope, axis=0))
        )
        / (4.0 * _PAIR_OMEGA * abs(overlap))
    )
    return {
        "total": total,
        "magnitude": magnitude,
        "ratio": scale * modified,
        "correction": -bandwidth / (4.0 * _PAIR_OMEGA * overlap),
        "bound": bound,
        "rounding": fft_bound(grid.n_to)
        * (abs(scale) * (magnitude + removed_magnitude) + bound),
        "fundamental": float(np.sum(terms[:, fundamental])),
        "harmonic": float(np.sum(terms[:, ~fundamental])),
    }


@pytest.mark.medium
@pytest.mark.parametrize("plane", ["launch", "end"])
def test_v_k2_pairing_through_the_envelope_pass(plane):
    # 0.4 s for the shared field run (test_crystal_kerr.py), then 0.1 s.
    # V-K2 (SEP 8 section 4.10, Appendix C.2) on an envelope grid: the field run's
    # state at the launch and after 100 um, mapped onto the twin of its grid, through
    # the envelope pass. The bounds are the field test's, of the same quantities.
    field_grid = _pair_grid()
    grid = _pair_twin()
    lattice = carrier_lattice(grid)
    # Premises: the twin holds the field grid's band (asserted by the builder), its
    # carrier on an odd bin, both groups at +/- 2 omega0 formed and resolved without
    # alias (n_to > 3 h - l), and both tones on active bins.
    assert lattice.on_lattice and lattice.bin % 2 == 1
    assert grid.n_to > 3 * lattice.highest - lattice.lowest
    assert kerr_harmonics_on_band(lattice)
    problem = _pair_envelope_problem()
    tables = crystal_tables_of(problem.route)
    assert tables is not None and tables.kerr_harmonics and tables.chi3 == CHI3
    bins = active_bins(grid)
    for tone in (_PAIR_OMEGA, 3.0 * _PAIR_OMEGA):
        assert bins[0] < tone / grid.d_omega < bins[-1]

    simulation, output = _pair_run(16)
    lab_f = branch_amplitudes(
        output, 0.0 if plane == "launch" else LENGTH, convention="kernel"
    )
    lab = state_map(lab_f, field_grid, grid)
    spectrum = np.einsum("ckjb,cjb->kcb", tables.field_map, lab)[:, 0]
    polarisation = CrystalPass(problem, node_chunk=1).polarisation(lab)[:, 0]
    # The pulses vanish where the temporal window is below one (as on the field grid).
    window = np.asarray(problem.grids.t_window_fine)
    signal = _fine_envelope(spectrum, grid)
    assert np.max(np.abs(signal[:, window < 1.0])) <= 1e-9 * np.max(np.abs(signal))

    found = _balance(spectrum, polarisation, grid)
    # (i) The full cubic: zero to the rounding of one transform pair, as on the field
    # grid. Measured 2.8e-17 of the magnitudes at the launch; at the end the sum
    # rounds to 0. That zero is an accident of the rounding, not an identity: at
    # this magnitude the terms are multiples of 2^28 (the launch's sum is 3 x 2^28
    # against a magnitude of 2.9e25), so a sum below the last bit kept lands on 0;
    # the bound is what is asserted.
    assert abs(found["total"]) <= fft_bound(grid.n_to) * found["magnitude"], found
    # (ii) The w band's third-harmonic product removed: +3/4 with the bandwidth term
    # to rounding, and within the bandwidth term's triangle bound without it.
    # Measured |ratio - 3/4 - correction| 1.9e-16 and 5.0e-17 against 9.2e-12 and
    # 1.6e-11, and |ratio - 3/4| 1.1e-16 and 6.9e-5 against 4.3e-3 and 7.1e-3, the
    # field grid's values.
    assert abs(found["ratio"] - 0.75 - found["correction"]) <= found["rounding"], found
    assert abs(found["ratio"] - 0.75) <= found["bound"] < 1e-2, found
    # (iii) The halves, read off the envelope pass's polarisation: +3/4 on the w band
    # (the doubly conjugated group's), -3/4 on the 3 w band (the third harmonic's).
    # Each half pins one group: without the doubly conjugated group the w band's
    # half is 0 (half the group, +3/8; its sign flipped, -3/4), without the third
    # harmonic the 3 w band's half is 0. A pass that skips both groups is
    # conservative and passes (i) and (ii) (its total is zero, and the removed
    # product the test forms itself gives +3/4): the halves, 0 and 0, are what fail
    # it. Against 3/4 they are held to a physical estimate, not a derived bound:
    # they carry bandwidth terms of the cube's size, the cube's own (the ratio's
    # correction above) and the cross-phase exchange between the bands, which
    # vanishes only for stationary envelopes, so the cube's triangle bound is taken
    # as the size of such a term (4.3e-3 at the launch, 7.1e-3 at the end; measured
    # |half -+ 3/4| 0 and 4.0e-5), as on the field grid.
    assert abs(found["fundamental"] - 0.75) <= found["bound"], found
    assert abs(found["harmonic"] + 0.75) <= found["bound"], found
    # (iv) The halves against the field pass's on the same state, derived: the
    # spectrum maps with 2 (n_te / n_tf) (-1)^m and the raw polarisation with
    # 2 (n_to,e / n_to,f) (-1)^m, so each band's sum of w Im(X^* . Y) is the field
    # grid's times 4 n_te n_to,e / (n_tf n_to,f), to the rounding of each grid's
    # transform pair on its magnitudes. The field pass forms every group of the real
    # cube without a switch, so this holds each carrier group's factor to rounding:
    # measured 3e-17 to 1e-16 of the magnitudes, against 2.8e-12, with each half
    # 0.07 to 0.13 of them, so a relative error above about 4e-11 in either
    # group's factor fails here.
    field_problem = simulation.translate()
    field_tables = crystal_tables_of(field_problem.route)
    assert field_tables is not None
    spectrum_f = np.einsum("ckjb,cjb->kcb", field_tables.field_map, lab_f)[:, 0]
    polarisation_f = CrystalPass(field_problem, node_chunk=1).polarisation(lab_f)[:, 0]
    omega_f = np.asarray(field_grid.omega)
    factor = 4.0 * grid.n_t * grid.n_to / (field_grid.n_t * field_grid.n_to)
    terms_f = factor * omega_f * np.imag(np.conj(spectrum_f) * polarisation_f)
    terms_e = np.asarray(grid.omega) * np.imag(np.conj(spectrum) * polarisation)
    magnitude_f = factor * float(
        np.sum(omega_f * np.abs(spectrum_f) * np.abs(polarisation_f))
    )
    rounding = (fft_bound(grid.n_to) + fft_bound(field_grid.n_to)) * (
        found["magnitude"] + magnitude_f
    )
    for lower in (True, False):
        band_f = (omega_f < 2.0 * _PAIR_OMEGA) == lower
        band_e = (np.asarray(grid.omega) < 2.0 * _PAIR_OMEGA) == lower
        half_f = float(np.sum(terms_f[:, band_f]))
        half_e = float(np.sum(terms_e[:, band_e]))
        assert abs(half_e - half_f) <= rounding, (lower, half_e, half_f, rounding)


# --- V-K3 ----------------------------------------------------------------------------

VK3_GRID = FieldGrid.from_limits(LENGTH, 1200e-9, (410e-9, 2300e-9), 2e-13)
"""n_t 576, n_to 1152, active bins 18 to 211 (edges at 17.11 and 211.2 bins, off the
lattice): ``3 l <= h``, so the Kerr groups at ``+/- 2 omega0`` reach the band."""

VK3_BINS = (66, 132)
"""The fundamental's and its second harmonic's absolute lattice bins."""

VK3_PEAK = 5e8
"""The fundamental's equal-flux peak, V/m; the harmonic's is half of it."""

VK3_PHASE = 0.7
"""The second harmonic's carrier phase, rad."""

VK3_FWHM = 10e-15
"""Both pulses' intensity FWHM, s. At 30 fs the doubly conjugated group's share of
the admitted polarisation falls to 4e-6: the pulses must be short to populate it."""

VK3_STEPS = 8
VK3_STAGES = 7
"""The fixed steps and the stages of the default tableau."""


@functools.cache
def _vk3_launch() -> np.ndarray:
    """The two pulses on the slow (ordinary) branch of the field grid, read-only.

    The real field ``p g(t) cos(w_1 t) + (p / 2) g(t) cos(2 w_1 t - 0.7)``, ``g`` the
    10 fs Gaussian centred in the window, ``w_1 = 66 d_omega``; its fine transform
    cropped and divided by the pad scale; zero off the mask (premise 2 bounds what
    that removes).
    """
    grid = VK3_GRID
    t = np.asarray(grid.t_fine)
    envelope = np.exp(-2.0 * math.log(2.0) * t**2 / VK3_FWHM**2)
    first, second = (bin_ * grid.d_omega for bin_ in VK3_BINS)
    real = (
        VK3_PEAK * envelope * (np.cos(first * t) + 0.5 * np.cos(second * t - VK3_PHASE))
    )
    spectrum = np.fft.rfft(real)[grid.crop_index] / grid.pad_scale
    launch = np.zeros((1, 2, grid.n_omega), complex)
    launch[0, 0] = spectrum
    launch.setflags(write=False)
    return launch


@functools.cache
def _vk3_admitted() -> np.ndarray:
    tables = crystal.branch_tiles(
        kerr_medium(CHI3, quadratic=False),
        ORIENTATION,
        VK3_GRID,
        PlaneWaveGrid(),
        frame=ENVELOPE_FRAME,
        thresholds=KERR_TEST_THRESHOLDS,
    )
    return np.asarray(tables.admitted)


@functools.cache
def _vk3_twin(m: int) -> EnvelopeGrid:
    return twin_envelope_grid(VK3_GRID, m=m)


def _vk3_problem(grid: FieldGrid | EnvelopeGrid) -> Translation:
    return _vk3_translation(
        carrier_lattice(grid).bin if isinstance(grid, EnvelopeGrid) else None
    )


@functools.cache
def _vk3_translation(m: int | None) -> Translation:
    """The Kerr crystal (d = 0) on `grid`, the launch mapped onto it, no absorber.

    The temporal window is kept, as a user's run keeps it. The twins sample its
    product with the polarisation on different fine grids, which is not a rounding:
    the run's products are cut at the band's edges and ring into the collar (1.5e-3
    of the field's largest value there after 100 um), so the tolerance carries the
    difference of the twins' window parts (:func:`_vk3_window`). The envelope pass's
    window is also tested against a pointwise real-field oracle in
    ``test_crystal_envelope_pass.py``.
    """
    grid = VK3_GRID if m is None else _vk3_twin(m)
    launch = np.where(_vk3_admitted()[:, None, :], _vk3_launch(), 0.0)
    if isinstance(grid, EnvelopeGrid):
        launch = state_map(launch, VK3_GRID, grid)
    problem, request = make_envelope_crystal_problem(
        "plane_wave",
        grid,
        launch,
        chi3=CHI3,
        quadratic=False,
        steps=VK3_STEPS,
        unqualified_envelope=True,
    )
    return Translation(problem, request)


def _run(grid: FieldGrid | EnvelopeGrid) -> np.ndarray:
    problem, request = _vk3_problem(grid)
    backend = NumpyRefBackend(problem, request, options=ExecutionOptions(node_chunk=1))
    return final_field(backend, problem, request, export=IDENTITY)


@functools.cache
def _vk3_field_run() -> np.ndarray:
    end = _run(VK3_GRID)
    end.setflags(write=False)
    return end


@functools.cache
def _vk3_envelope_run(m: int) -> np.ndarray:
    """The envelope run's end, as the tolerance reads it (the code under test)."""
    end = _run(_vk3_twin(m))
    end.setflags(write=False)
    return end


def _vk3_window(m: int) -> tuple[float, float]:
    """The twins' window parts of the source: their difference and their agreement.

    Each grid's source is its source with the window set to one plus the window's
    part ``D`` (``test_crystal_parity._window_part``); the parts differ by
    ``D_f - D_e`` (the field's mapped), read at the launch and the end. Returned:
    the largest ``|D_f - D_e|`` relative to the state, per metre, and relative to
    ``|D_f|``. Reading two planes is a stated assumption: the collar's content is
    generated light that accumulates over the run, so the end holds the most.
    """
    grid = _vk3_twin(m)
    field_problem = _vk3_problem(VK3_GRID).problem
    envelope_problem = _vk3_problem(grid).problem
    states = (
        (field_problem.initial.field0, envelope_problem.initial.field0),
        (_vk3_field_run(), _vk3_envelope_run(m)),
    )
    apart, agreement = 0.0, 0.0
    for state_f, state_e in states:
        part_f = state_map(_window_part(field_problem, state_f), VK3_GRID, grid)
        part_e = _window_part(envelope_problem, state_e)
        difference = float(np.max(np.abs(part_f - part_e)))
        apart = max(apart, difference / float(np.max(np.abs(state_e))))
        # At the launch the window's part is exactly zero on both (the pulses'
        # products vanish in the collar to below the smallest double).
        part = float(np.max(np.abs(part_f)))
        if part > 0.0 or difference > 0.0:
            agreement = max(agreement, difference / part if part > 0.0 else math.inf)
    return apart, agreement


def _vk3_share(m: int) -> float:
    """Premise 1: the doubly conjugated group's share of the admitted polarisation.

    The norm over the admitted bins of ``(1/4) eps0 chi3 conj(G) conj(c)^2``, formed
    here from the mapped launch, over that of the whole cubic polarisation.
    """
    grid = _vk3_twin(m)
    problem, _ = _vk3_problem(grid)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    spectrum = np.einsum("ckjb,cjb->kcb", tables.field_map, problem.initial.field0)[
        :, 0
    ]
    groups = _kerr_groups(_fine_envelope(spectrum, grid), _carrier(grid), CHI3)
    admitted = np.asarray(tables.admitted)[0]
    whole = _coarse(groups[0] + groups[1] + groups[2], grid)[:, admitted]
    conjugated = _coarse(groups[2], grid)[:, admitted]
    return float(np.linalg.norm(conjugated) / np.linalg.norm(whole))


def _vk3_phase() -> float:
    """Premise 3: the fundamental's peak self-phase over the length, rad."""
    tables = crystal_tables_of(_vk3_problem(VK3_GRID)[0].route)
    assert tables is not None
    field = tables.field_map[0, :, 0, VK3_BINS[0]]
    # The tables hold the equal-flux field real (a float64 table by contract).
    assert field.dtype == np.float64
    intensity = 0.5 * EPS0 * C * VK3_PEAK**2
    rate = kerr_phase_rate(
        CHI3,
        field=field,
        intensity=intensity,
        omega=VK3_BINS[0] * VK3_GRID.d_omega,
    )
    return rate * LENGTH


def _vk3_tolerance(m: int) -> tuple[float, float, float]:
    """``parity_tolerance`` of the pair with the window's term, the share, the phase.

    The window's term is ``growth L max |D_f - D_e|`` (:func:`_vk3_window`), the
    twins' window parts being asserted to agree within ``WINDOW_AGREEMENT`` of the
    part, so that it cannot grow to a window that one grid lacks or misplaces.
    """
    share, phase = _vk3_share(m), _vk3_phase()
    # The growth's rate: three times the largest nonlinear phase per length; the
    # fundamental's phase with the harmonic's cross-phase (twice its intensity, a
    # quarter of the fundamental's) is 1.5 times its self-phase, an upper estimate.
    lipschitz = 3.0 * 1.5 * phase / LENGTH
    rounding = parity_tolerance(
        VK3_GRID,
        steps=VK3_STEPS,
        stages=VK3_STAGES,
        lipschitz=lipschitz,
        length=LENGTH,
        r_collar=0.0,  # no absorber; the window's term is added below
    )
    apart, agreement = _vk3_window(m)
    assert agreement <= WINDOW_AGREEMENT, (apart, agreement)
    window = propagation_growth(lipschitz, LENGTH) * LENGTH * apart
    return rounding + window, share, phase


def _vk3_departure(m: int) -> float:
    """The envelope run's largest departure from the mapped field run, active bins."""
    grid = _vk3_twin(m)
    expected = state_map(_vk3_field_run(), VK3_GRID, grid)
    found = _run(grid)
    active = grid.active_mask
    scale = float(np.max(np.abs(expected)))
    return float(np.max(np.abs(found[..., active] - expected[..., active]))) / scale


VK3_CARRIER = 66
"""The twin's carrier bin, the fundamental's. The Kerr groups hold the carrier only
squared, so its sign ``(-1)^m`` is invisible to them at any ``m``; the quadratic
cases of ``test_crystal_envelope_pass.py`` pin it at an odd bin."""


@pytest.mark.medium
def test_v_k3_doubly_conjugated_products_on_the_mask():
    # 0.75 s, most of it the two runs' first assembly. V-K3 (SEP 8 section 7, note
    # 2; section 4.10): the envelope run equals the field run's map on every active
    # bin, with the doubly conjugated group populated on the mask.
    m = VK3_CARRIER
    grid = _vk3_twin(m)
    lattice = carrier_lattice(grid)
    assert lattice.bin == m and lattice.on_lattice
    assert (lattice.lowest, lattice.highest) == (18, 211)
    assert grid.n_to > 3 * lattice.highest - lattice.lowest  # 876 > 615
    assert 2 * VK3_BINS[0] == VK3_BINS[1]
    tables = crystal_tables_of(_vk3_problem(grid)[0].route)
    assert tables is not None and tables.kerr_harmonics and tables.carrier is not None
    # Premise 2: what the mask removes from the launch is negligible (measured
    # 2.2e-23 of its energy), so the two runs start from one state.
    launch = _vk3_launch()[0, 0]
    admitted = _vk3_admitted()[0]
    off = float(np.sum(np.abs(launch[~admitted]) ** 2) / np.sum(np.abs(launch) ** 2))
    assert off <= 1e-20, off
    tolerance, share, phase = _vk3_tolerance(m)
    # Premise 1: the doubly conjugated group carries at least 1e-2 of the admitted
    # polarisation (measured 3.66e-2). Premise 3: the run is nonlinear but not
    # strongly so (measured 0.179 rad).
    assert share >= 1e-2, share
    assert 0.1 <= phase <= 0.3, phase
    # The tolerance is far below what a missing group would leave, about share x
    # phase: at the premises' floors 1e-5 x 1e-2 x 0.1 = 1e-8.
    margin = 1e-5 * share * phase / tolerance
    assert margin >= 1.0, (tolerance, share, phase, margin)
    # Measured 1.8e-13 against a tolerance of 6.3e-10 (2.8e-10 of rounding grown by
    # exp(3 x 1.5 x 0.179) = 2.24, and the window's term, 4e-16); the margin is 104.
    # The window's part of the source is 9.5e-9 of the state over the length at the
    # end (zero at the launch), and the twins' parts agree to 2e-8 of it: a window
    # missing, squared or moved on one grid fails the premise in _vk3_tolerance.
    departure = _vk3_departure(m)
    assert departure <= tolerance, (departure, tolerance, share, phase, margin)


def _without_conjugated_group(monkeypatch) -> None:
    core = crystal_pass_module.contract_cubic_envelope

    def mutated(chi3, envelope, carrier, *, harmonics=True, out=None):
        result = core(chi3, envelope, carrier, harmonics=harmonics, out=out)
        result -= _kerr_groups(envelope, carrier, chi3)[2]
        return result

    monkeypatch.setattr(crystal_pass_module, "contract_cubic_envelope", mutated)


def _harmonics_skipped(monkeypatch) -> None:
    core = crystal_pass_module.contract_cubic_envelope

    def skipped(chi3, envelope, carrier, *, harmonics=True, out=None):
        del harmonics
        return core(chi3, envelope, carrier, harmonics=False, out=out)

    monkeypatch.setattr(crystal_pass_module, "contract_cubic_envelope", skipped)


@pytest.mark.medium
def test_v_k3_fails_without_the_doubly_conjugated_group(monkeypatch):
    # 0.3 s. The pass's Kerr core with its doubly conjugated group subtracted: the
    # envelope run departs from the field run's map by far more than the tolerance
    # (expected about share x phase, 7e-3; measured 9.0e-3).
    tolerance, _, _ = _vk3_tolerance(VK3_CARRIER)
    _vk3_field_run()
    _without_conjugated_group(monkeypatch)
    departure = _vk3_departure(VK3_CARRIER)
    assert departure > 1e3 * tolerance, (departure, tolerance)


@pytest.mark.medium
def test_v_k3_fails_with_the_harmonics_skipped(monkeypatch):
    # 0.3 s. The pass told to skip the groups at +/- 2 omega0 on this band, where
    # they reach it (the problem's check refuses kerr_harmonics False here, so the
    # core is told directly): the departure is far above the tolerance. Skipping
    # leaves a conservative core, so no energy identity sees it: the field twin does.
    tolerance, _, _ = _vk3_tolerance(VK3_CARRIER)
    _vk3_field_run()
    _harmonics_skipped(monkeypatch)
    departure = _vk3_departure(VK3_CARRIER)
    assert departure > 1e3 * tolerance, (departure, tolerance)
