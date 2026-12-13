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
from bounds import fft_bound, propagation_growth
from envelope_grids import parity_tolerance, state_map, twin_envelope_grid
from sessions.runs import run, saved
from solprop import fourier
from solprop.backends.events import ObservationReady
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.backends.session import ExecutionOptions
from solprop.boundaries import absorber
from solprop.constants import C
from solprop.crystal import CrystalMedium, CrystalOrientation, forward_branches
from solprop.crystal.launch import CrystalLaunch
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule, PIController
from solprop.translate.crystal_assembly import assemble_crystal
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
