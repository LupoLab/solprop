# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Field-grid against envelope-grid crystal runs on one lattice (SEP 8 section 7, V-P1).

The first form of V-P1: a field grid and its envelope twin (``envelope_grids``) share
one window, one absolute frequency lattice and one active band, with the carrier on
lattice bin ``m``. A field state ``S_f`` is then the envelope state
``S_e[j] = 2 (n_te / n_tf) (-1)^m S_f[m + j]`` (kernel convention, no conjugation),
and the same map holds for the in-band source, since the envelope's products are the
positive-frequency part of the real field's (SEP 8 sections 4.9 and 4.10). Two runs of
one crystal on the two grids, on the same fixed steps, so end at mapped states to
within the rounding of the steps. Each case launches the same pulse on each grid
through the crystal launch, runs the quadratic and Kerr terms (``chi3`` 1e-21
m^2/V^2, a test value) in the constant-index crystal of ``crystal_cases`` about one
frame object, and compares the states at every step's plane on every active bin and
column, with the energy and the in-band off-mask share the statistics read.

What the runs carry, as facts of the two discretisations:

- **The spectral absorber, not the temporal one.** The spectral collar's rate is one
  array on both grids at the shared bins, so it acts alike. The temporal absorber is
  a rate in time applied on each grid's own fine samples, and on an envelope grid in
  the form ``-alpha A / 2`` of SEP 8 section 6.5, whereas the real field's term also
  holds ``-alpha conj(A) conj(c)^2 / 2`` through the rate's Fourier content at twice
  the optical frequencies: with the grid's default absorber the twins then depart by
  far more than a rounding once any light reaches the collar. The envelope grids are
  therefore assembled with ``unqualified_envelope`` (no temporal absorber), which the
  assembly allows for this.
- **The in-stage absorber scheme.** Under ``split_step`` the temporal factor is
  applied on each grid's coarse samples, whose folds of its harmonics differ between
  the twins at a size proportional to the step, so the two runs do not agree to a
  rounding; that scheme is not used here.
- **The temporal window on the polarisation.** It multiplies the polarisation on each
  grid's fine samples, whose product aliases differently on the two grids: the twins
  agree to a rounding only to within what the window removes. The pulses start clear
  of the collar, but the light the run generates is cut at the band's edges by the
  projection and rings into it (up to about 1e-4 of the peak amplitude by the end),
  so each case derives that term from the window's own part of the source on its
  states and adds it to the rounding budget.

The cases: the plane wave at ``m = 48`` and ``49`` (the carrier's sign ``(-1)^m`` is
invisible at even ``m``), the line, the second harmonic generated and returned to the
fundamental within the run (conversion and back-conversion, SEP 8 section 11), the
Kerr term's groups at ``+/- 2 omega0`` formed (a band with ``3 l <= h``, a launch
whose products reach the band through them) and skipped (``3 l > h``, where only the
field twin can show a skip applied wrongly, since the skipped core conserves energy on
its own), and the Cartesian grid in the slow tier.

The second form of V-P1, after them: the same crystal through
``Simulation.from_crystal`` on a field grid and on an envelope grid of different
windows and lattices, the envelope grid qualified as the driver requires (temporal
collars, the default temporal absorber in-stage) and its carrier moved onto its
lattice, compared through ``solprop.coupling.regrid`` within a tolerance summed from
the terms each case states: rounding, the light at each window's and each band's
edges, what the regrid reports, the absorbers (each run's own, and the coupling the
envelope's leaves out), the window, and the columns at a transverse Nyquist
wavenumber. A dispersive crystal (one-pole indices, test values) phase-matches type
I at 1030 nm, so the runs convert about a percent to the second harmonic.
"""

import dataclasses
import functools
import math
from dataclasses import dataclass

import numpy as np
import pytest

from backends.crystal_cases import (
    ENVELOPE_FRAME,
    KERR_TEST_THRESHOLDS,
    ORIENTATION,
    kerr_medium,
)
from backends.crystal_runs import mixed_matching_angle
from bounds import fft_bound, propagation_growth
from builders import one_pole_index, uniaxial_medium
from envelope_grids import parity_tolerance, state_map, twin_envelope_grid
from sessions.runs import run, saved
from solprop import fourier
from solprop.backends.events import ObservationReady
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.backends.session import ExecutionOptions
from solprop.boundaries import absorber, temporal_collar_rate
from solprop.constants import C
from solprop.coupling import (
    FieldPlane,
    PlaneBasis,
    PlaneGeometry,
    RegridReport,
    basis_identity,
    regrid,
)
from solprop.crystal import (
    CrystalFrame,
    CrystalMedium,
    CrystalOrientation,
    forward_branches,
)
from solprop.crystal.launch import CrystalLaunch
from solprop.driver import Simulation
from solprop.driver.settings import SimulationSettings
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule, PIController
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.crystal_envelope import carrier_lattice, moved_grid
from solprop.translate.crystal_launch import crystal_launch_state
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import crystal_tables_of

WIDE = FieldGrid.from_limits(1e-4, 800e-9, (400e-9, 1000e-9), 1e-13, ffac=4.5)
"""n_t 216, n_to 432, active bins 20 to 105 (3 l <= h: the Kerr groups at
``+/- 2 omega0`` reach the band); its twins have n_t 116 and n_to 348. Both band edges
are off the lattice, so the twins' active sets are equal."""

NARROW = FieldGrid.from_limits(1e-4, 800e-9, (700e-9, 900e-9), 1e-13)
"""n_t 162, n_to 324, active bins 22 to 59: 3 l > h, so the assembly skips the Kerr
groups on its twins. Bin 48 puts a band edge of the twin on a lattice bin; 47 does
not."""

CHI3 = 1e-21
"""The Kerr coefficient of every case, m^2/V^2 (a test value)."""

MEDIUM = kerr_medium(CHI3)
"""The constant-index uniaxial crystal (ordinary 1.66, extraordinary 1.55, a
Kleinman-symmetric d) with the Kerr term."""

NO_KERR = kerr_medium(None)
"""The same crystal without the Kerr term: the reference of the Kerr phase."""

OMEGA_800 = 2.0 * math.pi * C / 800e-9
"""The fundamental of the single-colour cases, rad/s."""

STATISTICS = StatsSpec(names=("energy", "mask_shares"))


def _transverse(kind: str) -> PlaneWaveGrid | FreeGrid:
    if kind == "plane_wave":
        return PlaneWaveGrid()
    if kind == "line":
        return LineGrid(300e-6, 16)
    return FreeGrid(300e-6, 8, 300e-6, 8)


@functools.cache
def _k_z(theta: float, omega: float) -> np.ndarray:
    """The two branches' axial wavenumbers at ``q = 0``, ordinary first, rad/m."""
    frequencies = np.array([omega])
    zero = np.zeros(1)
    return forward_branches(
        MEDIUM.permittivity_lab(
            frequencies, CrystalOrientation.from_wave_normal(theta, 0.0)
        ),
        frequencies,
        zero,
        zero,
        separation_margin=KERR_TEST_THRESHOLDS.separation_margin,
    ).k_z[0]


def _mismatch(theta: float) -> float:
    """``dk`` of ``o + o -> e`` at 800 nm: ``k_e(2 omega) - 2 k_o(omega)``, 1/m."""
    return float(_k_z(theta, 2.0 * OMEGA_800)[1] - 2.0 * _k_z(theta, OMEGA_800)[0])


RETURN_LENGTH = 40e-6
"""The back-conversion case's length, m: ``|dk| L = 2 pi`` at its angle."""


@functools.cache
def _return_angle() -> float:
    """The angle from the optic axis with ``|dk| RETURN_LENGTH = 2 pi``: 0.292 rad.

    By bisection on the branches' own roots. With constant indices
    ``dk = 2 omega (n_e(theta) - n_o) / c``, so ``n_o - n_e(theta) = 0.01``.
    """
    target = 2.0 * math.pi / RETURN_LENGTH
    low, high = 0.05, 0.6  # |dk| grows with the angle: 3.3e4 to 4.0e5 1/m
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if abs(_mismatch(middle)) < target else (low, middle)
    return 0.5 * (low + high)


@dataclass(frozen=True)
class Case:
    """One twin pair's configuration."""

    field: str
    kind: str
    m: int
    colours: tuple[tuple[float, float], ...]
    """``(wavelength, energy)`` of each pulse launched on the ordinary branch: m and
    J/m^2 (plane wave), J/m (line) or J (Cartesian)."""
    length: float
    steps: int
    theta: float = 0.4
    fwhm: float = 10e-15
    """Each pulse's intensity FWHM, s."""
    waist: float = 75e-6
    """The beam's 1/e field radius on a line or a Cartesian grid, m."""


CASES = {
    "plane_wave_48": Case("wide", "plane_wave", 48, ((800e-9, 20.0),), 20e-6, 8),
    "plane_wave_49": Case("wide", "plane_wave", 49, ((800e-9, 20.0),), 20e-6, 8),
    "line": Case("wide", "line", 49, ((800e-9, 1e-3),), 20e-6, 8),
    "back_conversion": Case(
        "wide", "plane_wave", 49, ((800e-9, 20.0),), RETURN_LENGTH, 16, theta=-1.0
    ),
    # A pulse at 1000 nm and one at 450 nm: the doubly conjugated group carries
    # 450 - 1000 - 1000 nm products, and the third-harmonic group 1000 nm ones, into
    # the band; a single pulse at 800 nm puts 3e-12 of the source there.
    "groups_formed": Case(
        "wide", "plane_wave", 49, ((1000e-9, 20.0), (450e-9, 5.0)), 20e-6, 8
    ),
    # 12 fs at 870 nm fits the narrow band: 10 fs at 800 nm is cut at its upper
    # edge and rings into the temporal collar (8e-5 of the peak at the launch).
    "groups_skipped": Case(
        "narrow", "plane_wave", 47, ((870e-9, 20.0),), 20e-6, 8, fwhm=12e-15
    ),
    # 75 um spacing: a 200 um waist keeps the launch inside the product box.
    "cartesian": Case(
        "wide", "cartesian", 49, ((800e-9, 1.3e-6),), 20e-6, 8, waist=200e-6
    ),
}
"""The back-conversion case's angle (``theta=-1.0``) is :func:`_return_angle`."""

FIELDS = {"wide": WIDE, "narrow": NARROW}


@dataclass(frozen=True)
class Pair:
    """A twin pair's problems, launches and runs."""

    case: Case
    field: FieldGrid
    twin: EnvelopeGrid
    problems: tuple[PropagationProblem, PropagationProblem]
    launches: tuple[np.ndarray, np.ndarray]
    runs: tuple[list[tuple[ObservationReady, np.ndarray]], ...]
    """The field run, the envelope run and the field run without the Kerr term:
    each its observations of the save planes, one per step, with their states."""
    stages: int


def _launch(case: Case, grid: FieldGrid | EnvelopeGrid) -> np.ndarray:
    """The case's pulses on `grid`, through the crystal launch, summed.

    A delay, a constant phase and a chirp: a conjugated carrier cannot hide behind a
    real, symmetric spectrum.
    """
    state = np.zeros(0)
    for wavelength, energy in case.colours:
        pulse = GaussianPulse(
            wavelength=wavelength,
            fwhm=case.fwhm,
            energy=energy,
            t0=3e-15,
            phases=(0.7, 0, 2e-29),
        )
        beam = pulse if case.kind == "plane_wave" else SpatialPulse(pulse, case.waist)
        launched = crystal_launch_state(
            CrystalLaunch.ordinary(beam),
            grid,
            _transverse(case.kind),
            MEDIUM,
            _orientation(case),
            frame=ENVELOPE_FRAME,
            thresholds=KERR_TEST_THRESHOLDS,
            launch_budget=1e-2,
        )[0].state
        state = launched if state.size == 0 else state + launched
    return state


def _orientation(case: Case) -> CrystalOrientation:
    if case.theta < 0.0:
        return CrystalOrientation.from_wave_normal(_return_angle(), 0.0)
    return (
        ORIENTATION
        if case.theta == 0.4
        else CrystalOrientation.from_wave_normal(case.theta, 0.0)
    )


def _problem(
    case: Case,
    grid: FieldGrid | EnvelopeGrid,
    launch: np.ndarray,
    medium: CrystalMedium,
):
    """The case's crystal on `grid`, a plane at every step, the spectral absorber."""
    step = case.length / case.steps
    return assemble_crystal(
        grid,
        _transverse(case.kind),
        medium,
        _orientation(case),
        launch,
        frame=ENVELOPE_FRAME,
        thresholds=KERR_TEST_THRESHOLDS,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[step * (i + 1) for i in range(case.steps)],
        dz_max=case.length,
        dz_init=step,
        schedule=FixedSchedule.uniform(0.0, case.length, step),
        absorber=absorber(grid, temporal=False),
        stats_spec=STATISTICS,
        unqualified_envelope=True,
    )


def _run(problem, request, grid):
    backend = NumpyRefBackend(
        problem, request, grid=grid, options=ExecutionOptions(node_chunk=4)
    )
    backend.workspace.bind_crystal_statistics(mask_warning=None)  # a test value
    return saved(run(backend, problem, request, owns=True))


@functools.cache
def _pair(name: str) -> Pair:
    case = CASES[name]
    field = FIELDS[case.field]
    twin = twin_envelope_grid(field, m=case.m)
    launches = (_launch(case, field), _launch(case, twin))
    translations = [
        _problem(case, field, launches[0], MEDIUM),
        _problem(case, twin, launches[1], MEDIUM),
        _problem(case, field, launches[0], NO_KERR),
    ]
    runs = tuple(
        _run(problem, request, grid)
        for (problem, request), grid in zip(
            translations, (field, twin, field), strict=True
        )
    )
    return Pair(
        case,
        field,
        twin,
        (translations[0].problem, translations[1].problem),
        launches,
        runs,
        translations[0].request.stepper.tableau.n_stages,
    )


def _shared(values: np.ndarray, pair: Pair) -> tuple[np.ndarray, np.ndarray]:
    """A field array's and an envelope array's values at the shared active bins."""
    offsets = np.rint((pair.twin.omega - pair.twin.omega0) / pair.twin.d_omega)
    active = np.flatnonzero(pair.twin.active_mask)
    return values[..., pair.case.m + offsets[active].astype(np.int64)], active


def _relative(a: np.ndarray, b: np.ndarray) -> float:
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    return float(np.max(np.abs(a - b))) / scale


def _time_image(state: np.ndarray, grid: FieldGrid | EnvelopeGrid) -> np.ndarray:
    """``|state|`` on the grid's fine time samples, up to one factor."""
    if isinstance(grid, FieldGrid):
        return np.abs(np.fft.irfft(state, n=grid.n_to, axis=-1))
    fine = np.zeros((*state.shape[:-1], grid.n_to), complex)
    fine[..., fourier.crop_index(grid.n_t, grid.n_to, kind="envelope")] = state
    return np.abs(np.fft.ifft(fine, axis=-1))


def _edge_amplitude(state, grid, problem: PropagationProblem) -> float:
    """The largest amplitude where the temporal window is below one, relative."""
    image = _time_image(state, grid)
    collar = np.asarray(problem.grids.t_window_fine) < 1.0
    return float(np.max(image[..., collar]) / np.max(image))


def _source(problem: PropagationProblem, state: np.ndarray) -> np.ndarray:
    """The pass's stage derivative at ``z = 0`` of the interaction picture."""
    prefactor = problem.responses.prefactor_constant
    assert prefactor is not None
    return CrystalPass(problem, node_chunk=4).evaluate(
        state, prefactor, problem.grids.omega_window, np.ones(state.shape, complex)
    )


def _window_part(problem: PropagationProblem, state: np.ndarray) -> np.ndarray:
    """What the temporal window changes in the source: windowed less window one."""
    grids = problem.grids
    flat = dataclasses.replace(
        problem,
        grids=dataclasses.replace(
            grids, t_window_fine=np.ones_like(grids.t_window_fine)
        ),
    )
    return _source(problem, state) - _source(flat, state)


def _with_harmonics(problem: PropagationProblem, flag: bool) -> PropagationProblem:
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    route = dataclasses.replace(
        problem.route, tables=dataclasses.replace(tables, kerr_harmonics=flag)
    )
    return dataclasses.replace(problem, route=route)


def _harmonic_share(state: np.ndarray, pair: Pair) -> float:
    """The energy share above 1.5 times the 800 nm fundamental, on the field grid."""
    weights = fourier.energy_weights(pair.field.n_omega, pair.field.dt, kind="field")
    tables = crystal_tables_of(pair.problems[0].route)
    assert tables is not None
    column = np.asarray(tables.column_weight)[:, None, None]
    energy = np.sum(column * weights * np.abs(state) ** 2, axis=(0, 1))
    return float(np.sum(energy[pair.field.omega > 1.5 * OMEGA_800]) / np.sum(energy))


def _kerr_phase(pair: Pair) -> float:
    """The Kerr term's phase at the run's end, at the largest bin of the run without."""
    with_kerr, without = pair.runs[0][-1][1], pair.runs[2][-1][1]
    peak = np.unravel_index(np.argmax(np.abs(without)), without.shape)
    return abs(float(np.angle(with_kerr[peak] / without[peak])))


def _assert_premises(pair: Pair) -> None:
    field_problem, envelope_problem = pair.problems
    tables_f = crystal_tables_of(field_problem.route)
    tables_e = crystal_tables_of(envelope_problem.route)
    assert tables_f is not None and tables_e is not None
    assert envelope_problem.grid_kind == "envelope"
    # The tables and the operator at the shared bins: the polarisation vectors, the
    # sample mask, the linear phase (built at the absolute frequency on both).
    map_f, active = _shared(np.asarray(tables_f.field_map), pair)
    assert _relative(map_f, np.asarray(tables_e.field_map)[..., active]) <= 1e-12
    admitted_f, _ = _shared(np.asarray(tables_f.admitted), pair)
    assert np.array_equal(admitted_f, np.asarray(tables_e.admitted)[..., active])
    for name in ("phi_constant", "phi_coefficients"):
        phi_f, _ = _shared(np.asarray(getattr(field_problem.linear, name)), pair)
        phi_e = np.asarray(getattr(envelope_problem.linear, name))[..., active]
        assert _relative(phi_f, phi_e) <= 1e-12, name
    # The launch: each grid's own realisation of the pulses, mapped, and its energy.
    launch_f, launch_e = pair.launches
    rounding = 64 * fft_bound(pair.field.n_t)
    assert _relative(state_map(launch_f, pair.field, pair.twin), launch_e) <= rounding
    # One fixed schedule: the same steps and planes on both grids.
    for (event_f, _), (event_e, _) in zip(pair.runs[0], pair.runs[1], strict=True):
        assert event_f.z == event_e.z
        assert np.array_equal(event_f.history.dz, event_e.history.dz)
        assert np.all(event_f.history.accepted)
    assert len(pair.runs[1]) == pair.case.steps
    # The pulses start clear of the temporal collar (measured 4.4e-11 of the peak
    # amplitude at 800 nm, 7.2e-9 for the two colours).
    assert _edge_amplitude(launch_f, pair.field, field_problem) <= 1e-8
    assert _edge_amplitude(launch_e, pair.twin, envelope_problem) <= 1e-8


def _tolerances(pair: Pair) -> tuple[list[float], dict[str, float]]:
    """Each plane's tolerance relative to ``max |state|``, and the terms behind it.

    The rounding (``envelope_grids.parity_tolerance`` without its calibrated collar
    term): per stage four transforms of the field grid's ``n_to`` samples and 200 EPS
    of products, maps and projection, ``2 (4 512 ceil(log2 n_to) + 200)`` = 37 264
    unit roundoffs for ``n_to`` = 432 or 324; times 7 stages and the steps to the
    plane; times the growth ``exp(L z)``, ``L = 3 (phi_Kerr + Gamma_SHG) / length``
    (a stated assumption, from the Kerr phase and the harmonic's amplitude share
    over the run). After 8 steps: 8 x 7 x 37 264 x 1.11e-16 = 2.3e-10 times the
    growth (16 steps: 4.6e-10).

    The window's term, derived: each grid's source is its source with the window set
    to one plus the window's part ``D``. With the window one the twins' sources agree
    to the rounding counted above, so the windowed ones differ by that and by
    ``D_f - D_e`` (the field's mapped), read from the pass on each plane's pair of
    states. Over a distance ``z`` it adds at most ``growth z max |D_f - D_e|``, the
    largest over the planes up to ``z``: a stated assumption that a step's stages
    hold no more collar content than the planes at its ends (it grows smoothly
    over the run, as the light cut at the band's edges accumulates).
    """
    phi = _kerr_phase(pair)
    # The harmonic's amplitude share: what the run moves above 1.5 omega(800 nm)
    # (the two-colour launch starts with its 450 nm pulse there).
    start = _harmonic_share(pair.launches[0], pair)
    gamma = math.sqrt(
        max(abs(_harmonic_share(state, pair) - start) for _, state in pair.runs[0])
    )
    lipschitz = 3.0 * (phi + gamma) / pair.case.length
    step = pair.case.length / pair.case.steps
    tolerances, window = [], 0.0
    for index, ((_, state_f), (_, state_e)) in enumerate(
        zip(pair.runs[0], pair.runs[1], strict=True)
    ):
        z = step * (index + 1)
        scale = float(np.max(np.abs(state_e)))
        part_f = state_map(
            _window_part(pair.problems[0], state_f), pair.field, pair.twin
        )
        part_e = _window_part(pair.problems[1], state_e)
        window = max(window, float(np.max(np.abs(part_f - part_e))) / scale)
        rounding = parity_tolerance(
            pair.field,
            steps=index + 1,
            stages=pair.stages,
            lipschitz=lipschitz,
            length=z,
            r_collar=0.0,
        )
        tolerances.append(rounding + propagation_growth(lipschitz, z) * z * window)
    terms = {"phi": phi, "gamma": gamma, "window": window * pair.case.length}
    return tolerances, terms


def _assert_parity(pair: Pair) -> list[float]:
    tolerances, _ = _tolerances(pair)
    assert tolerances[-1] <= 1e-9, tolerances[-1]
    departures = []
    for tolerance, (event_f, state_f), (event_e, state_e) in zip(
        tolerances, pair.runs[0], pair.runs[1], strict=True
    ):
        mapped = state_map(state_f, pair.field, pair.twin)
        scale = float(np.max(np.abs(mapped)))
        active = np.asarray(pair.twin.active_mask)
        departure = float(np.max(np.abs(state_e - mapped)[..., active])) / scale
        departures.append(departure)
        assert departure <= tolerance, (event_f.z, departure, tolerance)
        # Outside the band both are zero.
        assert not np.any(state_e[..., ~active])
        energy_f = float(event_f.stats["energy"])
        energy_e = float(event_e.stats["energy"])
        assert abs(energy_e / energy_f - 1.0) <= tolerance, (energy_e, energy_f)
        # The in-band off-mask share the warning reads. Every active sample of
        # these grids is on the mask, so it is 0 on both here; the diagnostic's
        # parity with content off the mask is tested on its own.
        shares_f = np.asarray(event_f.stats["mask_shares"])
        shares_e = np.asarray(event_e.stats["mask_shares"])
        assert abs(shares_e[2] - shares_f[2]) <= tolerance
    return departures


@pytest.mark.medium
@pytest.mark.parametrize("m", [48, 49])
def test_v_p1_shared_lattice_plane_wave(m):
    # V-P1 on the plane wave: 10 fs at 800 nm, 20 um, 8 fixed steps, the crystal cut
    # at 0.4 rad, where o + o -> e is mismatched (|dk| = 2.9e5 1/m, so the harmonic
    # rises to 9.4e-5 of the energy and falls once over the length; Kerr phase
    # 0.016 rad). Measured at the end: 3.3e-14 (m = 48) and 3.7e-14 (m = 49) of the
    # state, against 2.5e-10 (window term 4e-17). The tolerance is the operation
    # count's worst case, about 7000 times the departure: the measured floor is the
    # linear propagator's rounding, of the same size as these departures.
    pair = _pair(f"plane_wave_{m}")
    _assert_premises(pair)
    # Premises: both terms act, far above the tolerance.
    assert _kerr_phase(pair) >= 1e-3
    assert max(_harmonic_share(state, pair) for _, state in pair.runs[0]) >= 1e-6
    _assert_parity(pair)


@pytest.mark.medium
def test_v_p1_shared_lattice_line():
    # V-P1 on a 16-sample line, m = 49, 75 um waist: the columns' operator, the
    # transverse transforms and the column weights enter. Measured at the end:
    # 6.3e-14 of the state against 2.4e-10 (harmonic 3.3e-5 of the energy at most,
    # Kerr phase 4.7e-3 rad).
    pair = _pair("line")
    _assert_premises(pair)
    assert _kerr_phase(pair) >= 1e-3
    assert max(_harmonic_share(state, pair) for _, state in pair.runs[0]) >= 1e-6
    _assert_parity(pair)


@pytest.mark.medium
def test_v_p1_shared_lattice_back_conversion():
    # V-P1 with conversion and back-conversion (SEP 8 section 11): o + o -> e at the
    # angle where |dk| L = 2 pi over L = 40 um (from the branches' roots at 800 and
    # 400 nm). The second harmonic grows to the middle and returns to the
    # fundamental at the end, through the difference-frequency term, so an error of
    # phase in either direction shows. With constant indices the harmonic's group
    # delay against the fundamental is dk / (2 omega) per length, 1.3 fs over the
    # run: it returns all but the share its spectral width leaves (dk is
    # proportional to the harmonic's frequency). 16 fixed steps.
    pair = _pair("back_conversion")
    assert abs(_mismatch(_return_angle()) * RETURN_LENGTH) == pytest.approx(
        2.0 * math.pi, rel=1e-9
    )
    _assert_premises(pair)
    shares = [_harmonic_share(state, pair) for _, state in pair.runs[0]]
    middle, end = shares[pair.case.steps // 2 - 1], shares[-1]
    # Premises: converted at the middle, returned at the end.
    assert middle >= 1e-5, middle
    assert end < 0.1 * middle, (middle, end)
    assert _kerr_phase(pair) >= 1e-3
    departures = _assert_parity(pair)
    # Parity at every plane, the middle and the end among them. Measured: harmonic
    # 1.7e-4 of the energy at the middle and 7.1e-6 at the end; departures 1.1e-13
    # (middle) and 2.1e-13 (end) against 2.7e-10 and 5.3e-10.
    assert len(departures) == pair.case.steps


@pytest.mark.medium
@pytest.mark.parametrize("groups", ["formed", "skipped"])
def test_v_p1_shared_lattice_kerr_groups(groups):
    # V-P1 for the Kerr term's groups at +/- 2 omega0 (SEP 8 section 4.10). Formed:
    # on the wide band (3 l <= h) with a launch whose products reach the band through
    # them. Skipped: on the narrow band (3 l > h), where the assembly leaves them out
    # because they lie off the band; there the skipped core conserves energy on its
    # own, and only the field twin, which forms everything, shows that the skip is
    # right.
    pair = _pair(f"groups_{groups}")
    tables = crystal_tables_of(pair.problems[1].route)
    assert tables is not None
    bins = np.flatnonzero(pair.field.active_mask)
    assert tables.kerr_harmonics is (groups == "formed")
    assert bool(3 * bins[0] > bins[-1]) is (groups == "skipped")
    _assert_premises(pair)
    assert _kerr_phase(pair) >= 1e-3
    tolerances, _ = _tolerances(pair)
    if groups == "formed":
        # Premise: the groups move the in-band source by far more than the
        # tolerance over the run (measured 2.5e-3 of the state over the length, the
        # tolerance 3.0e-10). Measured departure at the end 6.2e-14.
        launch = pair.launches[1]
        formed = _source(pair.problems[1], launch)
        dropped = _source(_with_harmonics(pair.problems[1], False), launch)
        effect = (
            pair.case.length
            * float(np.max(np.abs(formed - dropped)))
            / float(np.max(np.abs(launch)))
        )
        assert effect > 1e4 * tolerances[-1], (effect, tolerances[-1])
    # Skipped: the quadratic products of the narrow band (near zero and near twice
    # the band) all lie off it, so the Kerr term carries the case; its phase is the
    # premise above (0.013 rad). Measured departure at the end 2.5e-15 against
    # 2.4e-10.
    _assert_parity(pair)


@pytest.mark.slow
def test_v_p1_shared_lattice_cartesian():
    # V-P1 on an 8 x 8 Cartesian grid, m = 49, 200 um waist. Measured at the end:
    # 3.7e-14 of the state against 2.4e-10.
    pair = _pair("cartesian")
    _assert_premises(pair)
    assert _kerr_phase(pair) >= 1e-3
    assert max(_harmonic_share(state, pair) for _, state in pair.runs[0]) >= 1e-6
    _assert_parity(pair)


# V-P1, second form: physical parity on different lattices, through the driver.
#
# A field grid and an envelope grid with different windows and lattices, each built
# by its class from the same requested band, run the same crystal through
# Simulation.from_crystal as a user builds it: the envelope grid is qualified (its
# temporal collars and the default temporal absorber, the in-stage scheme) and the
# driver moves its carrier onto the lattice. The field run's laboratory field
# E = F a is moved onto the envelope run's grid with solprop.coupling.regrid and
# compared with the envelope run's on its active band.

PHYSICAL_LENGTH = 50e-6
"""The crystal's length, m (the grids' length: the run ends there)."""

PHYSICAL_FIELD = FieldGrid.from_limits(
    PHYSICAL_LENGTH, 1030e-9, (450e-9, 2400e-9), 2.6e-13
)
"""n_t 768, n_to 1536, a flat region of +/- 130 fs: a 30 fs pulse's field there is
5e-12 of its peak."""

PHYSICAL_ENVELOPE = EnvelopeGrid.from_limits(
    PHYSICAL_LENGTH, 1030e-9, (450e-9, 2400e-9), 3.0e-13, ffac=6.5
)
"""n_t = n_to = 1152, a flat region of +/- 150 fs, its carrier 116.77 lattice bins
from zero: the driver moves it by +0.23 of a bin to bin 117, odd, so that the
carrier's sign (-1)^m is seen; 3 h - l = 856 < 1152."""

PHYSICAL_STEPS = 50
"""Fixed equal steps of 1 um on both grids: the default temporal absorber's in-stage
rate (a reference length of 2.5 um) is stable at that step."""

PHYSICAL_PLANES = 11
"""Saved planes, every 5 um, at which the absorber's and the window's terms are
read."""


def _dispersive_medium(chi3: float | None) -> CrystalMedium:
    """One-pole indices, ordinary (1.7, 0.15 um) and extraordinary (1.5, 0.15 um).

    Test values, not crystal data, chosen so that type I ``o + o -> e`` at 1030 nm
    phase-matches at 0.818 rad (``crystal_runs.mixed_matching_angle``): the same
    indices and Kleinman-symmetric ``d12 = d26`` (with ``d22``), 2 pm/V each.
    """
    d = np.zeros((3, 6))
    d[1, 1] = d[0, 1] = d[1, 5] = 2e-12
    return uniaxial_medium(
        one_pole_index(1.7, 0.15), one_pole_index(1.5, 0.15), d, chi3=chi3
    )


PHYSICAL_FRAME = CrystalFrame.branch("ordinary", wavelength=1030e-9)
"""One explicit frame object for both runs, at the requested carrier."""

PHYSICAL_KINDS = {
    "plane_wave": (PlaneWaveGrid(), 20.0, None),
    "line": (LineGrid(300e-6, 32), 20.0 * math.sqrt(math.pi / 2.0) * 75e-6, 75e-6),
    "cartesian": (
        FreeGrid(300e-6, 16, 300e-6, 16),
        20.0 * math.pi * 160e-6**2 / 2.0,
        160e-6,
    ),
}
"""Each kind's transverse grid, energy and waist: the same peak fluence, 20 J/m^2
(about 1 % conversion over the length), J/m^2, J/m or J."""


def _physical_simulation(kind: str, grid, medium: CrystalMedium) -> Simulation:
    space, energy, waist = PHYSICAL_KINDS[kind]
    pulse = GaussianPulse(
        wavelength=1030e-9, fwhm=30e-15, energy=energy, phases=(0.7, 0, 2e-29)
    )
    beam = pulse if waist is None else SpatialPulse(pulse, waist)
    step = PHYSICAL_LENGTH / PHYSICAL_STEPS
    settings = SimulationSettings(
        backend="numpy_ref",
        controller=PIController(rtol=1e-6, atol=0.0),  # recorded, not used: fixed
        n_save=PHYSICAL_PLANES,
        schedule=FixedSchedule.uniform(0.0, PHYSICAL_LENGTH, step),
        dz_init=step,
        dz_max=step,
        stats=StatsSpec(names=("energy",)),
    )
    return Simulation.from_crystal(
        grid,
        space,
        medium,
        CrystalOrientation.from_wave_normal(mixed_matching_angle(), 0.0),
        CrystalLaunch.ordinary(beam),
        thresholds=KERR_TEST_THRESHOLDS,
        settings=settings,
        mask_warning=None,  # a test value: no warning
        launch_budget=1e-2,
        frame=PHYSICAL_FRAME,
        absorber_scheme="nonlinear",
    )


@dataclass(frozen=True)
class Physical:
    """A kind's two runs and the field grid's run without the Kerr term."""

    kind: str
    field: Simulation
    envelope: Simulation
    problems: tuple[PropagationProblem, PropagationProblem]
    states: tuple[np.ndarray, np.ndarray]
    """Each run's saved planes, kernel convention, (planes, columns, 2, n_omega)."""
    without_kerr: np.ndarray
    z: tuple[np.ndarray, np.ndarray]


@functools.cache
def _physical(kind: str) -> Physical:
    field = _physical_simulation(kind, PHYSICAL_FIELD, _dispersive_medium(CHI3))
    envelope = _physical_simulation(kind, PHYSICAL_ENVELOPE, _dispersive_medium(CHI3))
    plain = _physical_simulation(kind, PHYSICAL_FIELD, _dispersive_medium(None))
    outputs = [simulation.run() for simulation in (field, envelope, plain)]
    return Physical(
        kind,
        field,
        envelope,
        (field.translate(), envelope.translate()),
        (
            np.asarray(outputs[0].fields("fft")),
            np.asarray(outputs[1].fields("fft")),
        ),
        np.asarray(outputs[2].fields("fft"))[-1],
        (np.asarray(outputs[0]["z"]), np.asarray(outputs[1]["z"])),
    )


def _laboratory(problem: PropagationProblem, amplitudes: np.ndarray) -> np.ndarray:
    """``E = F a`` per column, component and bin, kernel convention."""
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    return np.einsum("cijb,cjb->cib", np.asarray(tables.field_map), amplitudes)


def _modal_plane(samples: np.ndarray, grid) -> FieldPlane:
    """Optics-convention laboratory samples as a plane of one column per component.

    Each (column, component) record is moved on its own: regrid acts on time alone.
    """
    n_columns = samples.shape[0] * samples.shape[1]
    labels = [f"record {index}" for index in range(n_columns)]
    basis = PlaneBasis(
        "modal", basis_identity("modal", {"modes": labels}), labels=labels
    )
    return FieldPlane.from_samples(
        samples.reshape(n_columns, 1, -1),
        grid,
        PlaneGeometry(0.0),
        exterior="zero",
        basis=basis,
    )


def _moved(
    physical: Physical, plane: int
) -> tuple[np.ndarray, np.ndarray, RegridReport]:
    """The field run's plane on the envelope grid, and the envelope run's, optics."""
    field_grid, envelope_grid = physical.field.grid, physical.envelope.grid
    field_lab = fourier.spectrum_to_optics(
        _laboratory(physical.problems[0], physical.states[0][plane]), kind="field"
    )
    envelope_lab = fourier.spectrum_to_optics(
        _laboratory(physical.problems[1], physical.states[1][plane]), kind="envelope"
    )
    # The field window (260 fs) lies inside the envelope's (401 fs): the record is
    # declared zero outside its window, which the edge terms bound.
    moved, report = regrid(
        _modal_plane(field_lab, field_grid), envelope_grid, truncate=True
    )
    return np.asarray(moved.samples).reshape(envelope_lab.shape), envelope_lab, report


def _band_edge(spectrum: np.ndarray, grid) -> float:
    """The largest amplitude in the outer 5 % of the active band, at either end."""
    omega = grid.omega[grid.active_mask]
    low, high = float(np.min(omega)), float(np.max(omega))
    margin = 0.05 * (high - low)
    outer = grid.active_mask & (
        (grid.omega < low + margin) | (grid.omega > high - margin)
    )
    magnitude = np.abs(spectrum)
    return float(np.max(magnitude[..., outer]) / np.max(magnitude))


def _carrier_coupling(
    problem: PropagationProblem, grid: EnvelopeGrid, amplitudes: np.ndarray, shape
) -> np.ndarray:
    """``M (-alpha / 2) conj(A) conj(c)^2``: what the envelope absorber leaves out.

    The real field's absorber term ``-alpha Re(A c) / 2`` has the envelope
    ``-alpha (A + conj(A) conj(c)^2) / 2``; the envelope pass forms the first part
    (SEP 8 section 6.5). This is the second, formed per laboratory node on four
    times the fine samples (so that the rate's harmonics fold only far above the
    band), with the carrier ``exp(+i omega0 t)`` from the frequency and the rate
    ``temporal_collar_rate`` of the grid's collar, at the stored samples.
    """
    samples = 4 * grid.n_to
    period = grid.n_to * grid.dt_fine
    t = (np.arange(samples) - samples / 2) * period / samples
    offsets = np.rint((grid.omega - grid.omega0) / grid.d_omega).astype(np.int64)
    nodes = amplitudes
    if shape is not None:
        nodes = np.fft.ifft2(
            amplitudes.reshape(*shape, *amplitudes.shape[1:]), axes=(0, 1)
        ).reshape(amplitudes.shape)
    fine = np.zeros((*nodes.shape[:-1], samples), complex)
    fine[..., offsets % samples] = nodes * (samples / grid.n_to)
    envelope = np.fft.ifft(fine, axis=-1)
    temporal = problem.responses.temporal_absorber_fine
    assert temporal is not None
    length = absorber(grid).in_stage_length
    # Premise: the oracle's rate is the run's at the shared fine samples.
    fine_rate = temporal_collar_rate(np.asarray(grid.t_fine), grid.t_collar, length)
    assert _relative(fine_rate, np.asarray(temporal)) <= 1e-12
    rate = temporal_collar_rate(t, grid.t_collar, length)
    carrier = np.exp(1j * grid.omega0 * t)
    product = -0.5 * rate * np.conj(envelope) * np.conj(carrier) ** 2
    term = np.fft.fft(product, axis=-1)[..., offsets % samples] * (grid.n_to / samples)
    if shape is not None:
        term = np.fft.fft2(term.reshape(*shape, *term.shape[1:]), axes=(0, 1)).reshape(
            term.shape
        )
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    return np.where(np.asarray(tables.admitted)[:, None, :], term, 0.0)


def _absorbed(problem: PropagationProblem, state: np.ndarray) -> float:
    """The largest ``|F T|`` of the run's own in-stage temporal absorber term ``T``."""
    term = CrystalPass(problem, node_chunk=4).absorber_term(state, channel="temporal")
    assert term is not None  # the in-stage scheme: the pass forms it
    return float(np.max(np.abs(_laboratory(problem, term))))


def _node_shape(kind: str):
    """The stored columns' (y, x) shape, None on the plane wave."""
    return {"plane_wave": None, "line": (1, 32), "cartesian": (16, 16)}[kind]


def _nyquist_columns(kind: str) -> np.ndarray:
    """The stored columns at a transverse Nyquist wavenumber, on either axis."""
    shape = _node_shape(kind)
    if shape is None:
        return np.zeros(1, dtype=bool)
    rows, columns = np.indices(shape)
    nyquist = (columns == shape[1] // 2) & (shape[1] > 1)
    nyquist |= (rows == shape[0] // 2) & (shape[0] > 1)
    return nyquist.ravel()


def _physical_terms(physical: Physical) -> dict[str, float]:
    """The tolerance's terms, each relative to the envelope run's largest |E|.

    - ``rounding``: form A's budget on the field grid's n_to (1536, 11 levels:
      45 456 unit roundoffs per stage), 50 steps of 7 stages, grown by
      ``exp(L z)``, ``L = 3 (phi_Kerr + Gamma) / length``: 1.8e-9 times the growth.
    - ``time_edges``: each window's largest field where its temporal window is
      below one, at the launch and every saved plane, field and envelope: light
      there is absorbed by each grid's own collar and window and, in the field
      run, is what the regrid's zero exterior cuts.
    - ``band_edges``: each band's largest amplitude in its outer 5 %, at the launch
      and the end: the two bands' edges fall at different frequencies, so light
      there is held by one run and absorbed or projected away by the other.
    - ``regrid``: the amplitude share regrid reports outside the target band or
      window, ``sqrt(band_loss + window_loss)``.
    - ``absorber``: the coupling the envelope absorber leaves out, integrated:
      ``growth length max |F coupling|`` over the saved planes (the oracle
      above), a stated assumption that the steps between planes hold no more.
    - ``collars``: each run's own temporal absorber term, integrated alike and
      added: the two collars begin at different times (130 and 150 fs), so what
      one absorbs the other may still hold; the sum of both bounds it, the left-out
      coupling included.
    - ``nyquist``: twice the largest amplitude either run holds in the columns at
      a transverse Nyquist wavenumber, over the saved planes. Those columns are
      filled only by products of columns outside the product box (the launch puts
      nothing there), and the two runs differ there by about 5e-5 of what the
      columns hold (measured on a 16-sample line: 5.4e-9 of the peak where the
      column holds 1.1e-4; on twin grids of one lattice they agree to rounding).
      The cause is not established; the term bounds the difference by the
      content, and the line and the Cartesian grid are sampled finely enough to
      keep that content small.
    - ``window``: the temporal window's part of each run's source (windowed less
      window one, from the pass), integrated alike: on different lattices it
      cannot be differenced, so both parts are added.
    - ``carrier``: 0. The frame is one object at the requested carrier (its group
      delay is asserted equal in the two runs' tables) and the launch is the
      requested pulse on both grids (asserted to agree at the launch plane), so the
      move of the envelope grid's carrier changes no physical quantity.
    - ``steps``: 0 as a separate term: both runs march the same interaction-picture
      equation, at the same absolute frequencies and frame, on the same fixed
      steps, so their truncation errors are those of one problem; what differs
      between the grids' samples is in the edge terms.
    """
    field_problem, envelope_problem = physical.problems
    field_grid, envelope_grid = physical.field.grid, physical.envelope.grid
    assert isinstance(envelope_grid, EnvelopeGrid)
    states_f, states_e = physical.states
    lab_e = [_laboratory(envelope_problem, state) for state in states_e]
    lab_f = [_laboratory(field_problem, state) for state in states_f]
    scale_e = [float(np.max(np.abs(lab))) for lab in lab_e]
    scale_f = [float(np.max(np.abs(lab))) for lab in lab_f]
    # Kerr phase at the end, against the run without the term; the harmonic's
    # amplitude share from its energy share above 1.5 omega(1030 nm).
    with_kerr, without = states_f[-1], physical.without_kerr
    peak = np.unravel_index(np.argmax(np.abs(without)), without.shape)
    phi = abs(float(np.angle(with_kerr[peak] / without[peak])))
    gamma = math.sqrt(_physical_harmonic_share(physical))
    lipschitz = 3.0 * (phi + gamma) / PHYSICAL_LENGTH
    growth = propagation_growth(lipschitz, PHYSICAL_LENGTH)
    assert isinstance(field_grid, FieldGrid)
    rounding = parity_tolerance(
        field_grid,
        steps=PHYSICAL_STEPS,
        stages=7,
        lipschitz=lipschitz,
        length=PHYSICAL_LENGTH,
        r_collar=0.0,
    )
    time_edges = max(
        _edge_amplitude(lab, field_grid, field_problem) for lab in lab_f
    ) + max(_edge_amplitude(lab, envelope_grid, envelope_problem) for lab in lab_e)
    band_edges = max(
        _band_edge(lab_f[0], field_grid), _band_edge(lab_f[-1], field_grid)
    ) + max(_band_edge(lab_e[0], envelope_grid), _band_edge(lab_e[-1], envelope_grid))
    _, _, report = _moved(physical, -1)
    shape = _node_shape(physical.kind)
    coupling = max(
        float(
            np.max(
                np.abs(
                    _laboratory(
                        envelope_problem,
                        _carrier_coupling(envelope_problem, envelope_grid, s, shape),
                    )
                )
            )
        )
        / scale
        for s, scale in zip(states_e, scale_e, strict=True)
    )
    window = max(
        float(
            np.max(np.abs(_laboratory(field_problem, _window_part(field_problem, f))))
        )
        / sf
        + float(
            np.max(
                np.abs(_laboratory(envelope_problem, _window_part(envelope_problem, e)))
            )
        )
        / se
        for f, e, sf, se in zip(states_f, states_e, scale_f, scale_e, strict=True)
    )
    absorbed = max(
        _absorbed(field_problem, f) / sf + _absorbed(envelope_problem, e) / se
        for f, e, sf, se in zip(states_f, states_e, scale_f, scale_e, strict=True)
    )
    nyquist = _nyquist_columns(physical.kind)
    held = max(
        float(np.max(np.abs(lab[nyquist]), initial=0.0)) / scale
        for lab, scale in zip(lab_f + lab_e, scale_f + scale_e, strict=True)
    )
    return {
        "phi": phi,
        "gamma": gamma,
        "nyquist": 2.0 * held,
        "collars": growth * PHYSICAL_LENGTH * absorbed,
        "rounding": rounding,
        "time_edges": time_edges,
        "band_edges": band_edges,
        "regrid": math.sqrt(report.band_loss + report.window_loss),
        "absorber": growth * PHYSICAL_LENGTH * coupling,
        "window": growth * PHYSICAL_LENGTH * window,
        "carrier": 0.0,
        "steps": 0.0,
    }


def _physical_harmonic_share(physical: Physical) -> float:
    """The envelope run's energy share above 1.5 omega(1030 nm) at the end."""
    grid = physical.envelope.grid
    tables = crystal_tables_of(physical.problems[1].route)
    assert tables is not None
    column = np.asarray(tables.column_weight)[:, None, None]
    energy = np.sum(column * np.abs(physical.states[1][-1]) ** 2, axis=(0, 1))
    upper = grid.omega > 1.5 * 2.0 * math.pi * C / 1030e-9
    return float(np.sum(energy[upper]) / np.sum(energy))


PHYSICAL_TERMS = (
    "rounding",
    "time_edges",
    "band_edges",
    "regrid",
    "absorber",
    "collars",
    "window",
    "nyquist",
)


def _assert_physical_parity(physical: Physical) -> None:
    field_problem, envelope_problem = physical.problems
    envelope_grid = physical.envelope.grid
    assert isinstance(envelope_grid, EnvelopeGrid)
    # Premises: the driver moved the carrier onto the lattice, to an odd bin.
    assert not carrier_lattice(PHYSICAL_ENVELOPE).on_lattice
    lattice = carrier_lattice(envelope_grid)
    assert lattice.on_lattice and lattice.bin % 2 == 1
    assert envelope_grid.omega0 != PHYSICAL_ENVELOPE.omega0
    assert envelope_grid.d_omega != physical.field.grid.d_omega  # other lattices
    # One frame: the same group delay in both runs' tables, exactly.
    tables_f = crystal_tables_of(field_problem.route)
    tables_e = crystal_tables_of(envelope_problem.route)
    assert tables_f is not None and tables_e is not None
    assert tables_f.beta1 == tables_e.beta1
    # The same planes on the same fixed steps; a temporal absorber on both, the
    # envelope grid qualified as the driver requires.
    assert np.array_equal(physical.z[0], physical.z[1])
    assert field_problem.responses.temporal_absorber is not None
    assert envelope_problem.responses.temporal_absorber is not None
    # The launch: the requested pulse on each grid agrees through the regrid.
    launch_moved, launch_e, _ = _moved(physical, 0)
    active = envelope_grid.active_mask
    launch_departure = float(
        np.max(np.abs(launch_moved - launch_e)[..., active])
    ) / float(np.max(np.abs(launch_e)))
    assert launch_departure <= 64 * fft_bound(physical.field.grid.n_t), launch_departure
    terms = _physical_terms(physical)
    tolerance = sum(terms[name] for name in PHYSICAL_TERMS)
    # Premises: conversion near a percent (1.1 % on the plane wave, 0.8 % on the
    # line, 0.57 % on the Cartesian grid), a Kerr phase, both far above the
    # tolerance; the tolerance itself far below any physical effect.
    share = _physical_harmonic_share(physical)
    assert share >= 5e-3 and share >= 1e3 * tolerance, (share, terms)
    assert terms["phi"] >= 1e-3, terms
    assert tolerance <= 1e-6, terms
    moved, envelope_lab, report = _moved(physical, -1)
    assert report.method == "direct"
    departure = float(np.max(np.abs(moved - envelope_lab)[..., active])) / float(
        np.max(np.abs(envelope_lab))
    )
    assert departure <= tolerance, (departure, terms)


def test_v_p1_regrid_matches_a_direct_sum():
    # The comparison's instrument: on the launch plane, regrid's samples on the
    # envelope grid equal the finite-time Fourier sum written out here, with no
    # transform: the field record's analytic signal at its own times,
    # a_j = sum_k q_k s_k exp(-i omega_k t_j) / n_t (q = 2 but at zero and the
    # Nyquist bin), and on each in-band target bin
    # s_b = dt_f / dt_e sum_j a_j exp(i omega_b t_j). Within
    # fft_bound(n_t) n_t of the largest sample (measured below).
    grid = moved_grid(PHYSICAL_ENVELOPE)
    space = PlaneWaveGrid()
    pulse = GaussianPulse(
        wavelength=1030e-9, fwhm=30e-15, energy=20.0, phases=(0.7, 0, 2e-29)
    )
    medium = _dispersive_medium(CHI3)
    orientation = CrystalOrientation.from_wave_normal(mixed_matching_angle(), 0.0)
    launched, tables = crystal_launch_state(
        CrystalLaunch.ordinary(pulse),
        PHYSICAL_FIELD,
        space,
        medium,
        orientation,
        frame=PHYSICAL_FRAME,
        thresholds=KERR_TEST_THRESHOLDS,
        launch_budget=1e-2,
    )
    lab = np.einsum("cijb,cjb->cib", np.asarray(tables.field_map), launched.state)
    samples = fourier.spectrum_to_optics(lab, kind="field")
    moved, report = regrid(_modal_plane(samples, PHYSICAL_FIELD), grid, truncate=True)
    assert report.method == "direct"
    found = np.asarray(moved.samples).reshape(*samples.shape[:-1], grid.n_omega)

    source = PHYSICAL_FIELD
    q = np.full(source.n_omega, 2.0)
    q[0] = q[-1] = 1.0
    t = np.asarray(source.t)
    analytic = (
        np.einsum(
            "cik,kj->cij",
            samples * q,
            np.exp(-1j * np.outer(source.omega, t)),
        )
        / source.n_t
    )
    in_band = (grid.omega >= np.min(grid.omega[grid.active_mask])) & (
        grid.omega <= np.max(grid.omega[grid.active_mask])
    )
    expected = np.zeros_like(found)
    expected[..., in_band] = (
        np.einsum(
            "cij,jb->cib", analytic, np.exp(1j * np.outer(t, grid.omega[in_band]))
        )
        * source.dt
        / grid.dt
    )
    # Premise: the launch is there, on the target's band.
    assert np.max(np.abs(expected)) > 0.0
    # Measured 2.1e-14 of the largest sample against 8.7e-10.
    assert _relative(found, expected) <= fft_bound(source.n_t) * source.n_t


@pytest.mark.medium
def test_v_p1_physical_plane_wave():
    # V-P1 on the plane wave through the driver: 30 fs at 1030 nm, type I
    # phase-matched at 0.818 rad in the one-pole crystal, chi(2) and Kerr, 50 um.
    # Measured: 1.1 % converted, Kerr phase 0.011 rad; departure 5.4e-11 of the
    # peak against 1.9e-8 (collars 1.5e-8, rounding 2.5e-9, band edges 1.7e-9,
    # time edges 9e-11, the left-out coupling 7.6e-13, window and regrid 0).
    _assert_physical_parity(_physical("plane_wave"))


@pytest.mark.medium
def test_v_p1_physical_line():
    # V-P1 on a 32-sample line (18.75 um spacing), 75 um waist: the extraordinary
    # harmonic walks off in x. Measured: 0.80 % converted, Kerr phase 6.6e-3 rad;
    # departure 2.5e-11 against 2.0e-7 (Nyquist column 1.9e-7, collars 6.5e-9,
    # rounding 2.4e-9, band edges 8.4e-10, time edges 4.3e-11).
    _assert_physical_parity(_physical("line"))


@pytest.mark.slow
def test_v_p1_physical_cartesian():
    # V-P1 on a 16 x 16 Cartesian grid (37.5 um spacing), 160 um waist. Measured:
    # 0.57 % converted; departure 1.2e-11 against 8.6e-8 (Nyquist columns 8.1e-8,
    # collars 2.9e-9, rounding 2.2e-9, band edges 4.2e-10).
    _assert_physical_parity(_physical("cartesian"))
