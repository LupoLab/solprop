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
  projection and rings into it (1.6e-5 to 1.6e-4 of the peak amplitude by the end in
  the weak cases, 7e-3 in the strong one), so each case adds the difference of the
  twins' window parts of the source to its budget, and asserts that the two parts
  agree to a tenth of the part: a window missing, squared or moved on one grid fails
  there. In the weak cases the window's whole effect is 8e-14 to 7e-11 of the state;
  the strong case is the one where it acts above the rounding (6e-8 of the state).

The cases: the plane wave at ``m = 48`` and ``49`` (the carrier's sign ``(-1)^m`` is
invisible at even ``m``), the line, the second harmonic generated and returned to the
fundamental within the run (conversion and back-conversion, SEP 8 section 11), the
Kerr term's groups at ``+/- 2 omega0`` formed (a band with ``3 l <= h``, a launch
whose products reach the band through them) and skipped (``3 l > h``, where only the
field twin can show a skip applied wrongly, since the skipped core conserves energy on
its own), the strong case (a dispersive crystal at type I phase matching: 2.8 %
converted, a Kerr phase of 0.15 rad), and the Cartesian grid in the slow tier. All
but the strong case are in the constant-index crystal, mismatched or matched for a
return, and convert at most 1.7e-4.

The tolerance counts the roundings of the operators, the stages and the source
(``_tolerances``); it is 6e-13 to 1.7e-12 in the weak cases and 1.1e-10 in the
strong one, 7.6 to 25 times the departure at the closest plane, and resolves a
relative error of 1e-10 in the envelope source. The single-colour cases see the
Kerr term's doubly conjugated group only through the tails of their spectra; the
two-colour case carries that group, by margins of 1e5 and more.

The second form of V-P1, after them: the same crystal through
``Simulation.from_crystal`` on a field grid and on an envelope grid of different
windows and lattices, the envelope grid qualified as the driver requires (temporal
collars, the default temporal absorber in-stage) and its carrier moved onto its
lattice, compared through ``solprop.coupling.regrid`` within a tolerance summed from
the terms each case states: rounding, the light at each window's and each band's
edges, what the regrid reports, the absorbers (each run's own, and the coupling the
envelope's leaves out), the window, and the transverse safety ramp, whose rate
follows each time grid's lowest in-band bin. Both absorber schemes are run. A
dispersive crystal (one-pole indices, test values) phase-matches type I at 1030 nm,
so the runs convert about a percent to the second harmonic.
"""

import dataclasses
import functools
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pytest

from backends.crystal_cases import (
    ENVELOPE_FRAME,
    KERR_TEST_THRESHOLDS,
    ORIENTATION,
    kerr_medium,
)
from backends.crystal_runs import mixed_matching_angle
from bounds import UNIT_ROUNDOFF, fft_bound, propagation_growth, step_budget
from builders import one_pole_index, uniaxial_medium
from envelope_grids import parity_tolerance, state_map, twin_envelope_grid
from sessions.runs import run, saved
from solprop import fourier
from solprop.backends.events import ObservationReady
from solprop.backends.numpy_ref.backend import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.backends.numpy_ref.passes.stepping import apply_temporal_rate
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
    kerr_phase_rate,
)
from solprop.crystal.launch import CrystalLaunch
from solprop.driver import Simulation
from solprop.driver.settings import SimulationSettings
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.physdata.glasses import GlassIndex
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


def _one_pole(n_800: float, n_400: float) -> GlassIndex:
    """The one-pole Sellmeier index through two values, at 800 nm and at 400 nm.

    ``n^2 = 1 + B l^2 / (l^2 - p^2)`` (``l`` in um), so ``1 / (n^2 - 1) = (1 - p^2 /
    l^2) / B`` is linear in ``1 / l^2``: the two values fix ``B`` and ``p``.
    """
    a, b = 1.0 / (n_800**2 - 1.0), 1.0 / (n_400**2 - 1.0)
    ratio = (a - b) / (1.0 / 0.16 - 1.0 / 0.64)  # p^2 / B, um^2
    strength = 1.0 / (a + ratio / 0.64)
    return one_pole_index(strength, math.sqrt(ratio * strength))


def _dispersive(chi3: float | None) -> CrystalMedium:
    """A normally dispersive negative uniaxial crystal: test values, no real material.

    Ordinary 1.66 at 800 nm and 1.69 at 400 nm, extraordinary 1.54 and 1.57, and the
    ``d`` of :data:`MEDIUM`: type I ``o + o -> e`` phase-matches at 800 nm near 0.5
    rad from the optic axis (:func:`_matched_angle`), the harmonic walks off the
    fundamental in time, and both branches' operators carry group-velocity
    dispersion.
    """
    return uniaxial_medium(
        _one_pole(1.66, 1.69), _one_pole(1.54, 1.57), np.array(MEDIUM.d), chi3=chi3
    )


MEDIA = {
    "constant": (MEDIUM, NO_KERR),
    "dispersive": (_dispersive(CHI3), _dispersive(None)),
}
"""Each crystal with and without its Kerr term."""

STATISTICS = StatsSpec(names=("energy", "mask_shares"))


def _transverse(kind: str) -> PlaneWaveGrid | FreeGrid:
    if kind == "plane_wave":
        return PlaneWaveGrid()
    if kind == "line":
        return LineGrid(300e-6, 16)
    return FreeGrid(300e-6, 8, 300e-6, 8)


@functools.cache
def _k_z(theta: float, omega: float, medium: str = "constant") -> np.ndarray:
    """The two branches' axial wavenumbers at ``q = 0``, ordinary first, rad/m."""
    frequencies = np.array([omega])
    zero = np.zeros(1)
    return forward_branches(
        MEDIA[medium][0].permittivity_lab(
            frequencies, CrystalOrientation.from_wave_normal(theta, 0.0)
        ),
        frequencies,
        zero,
        zero,
        separation_margin=KERR_TEST_THRESHOLDS.separation_margin,
    ).k_z[0]


def _mismatch(theta: float, medium: str = "constant") -> float:
    """``dk`` of ``o + o -> e`` at 800 nm: ``k_e(2 omega) - 2 k_o(omega)``, 1/m."""
    return float(
        _k_z(theta, 2.0 * OMEGA_800, medium)[1]
        - 2.0 * _k_z(theta, OMEGA_800, medium)[0]
    )


@functools.cache
def _matched_angle() -> float:
    """The angle from the optic axis at which ``dk = 0`` in the dispersive crystal.

    By bisection on the branches' own roots: ``dk`` is positive on the axis (normal
    dispersion) and falls as the extraordinary index does.
    """
    low, high = 0.2, 1.2
    assert _mismatch(low, "dispersive") > 0.0 > _mismatch(high, "dispersive")
    for _ in range(60):
        middle = 0.5 * (low + high)
        above = _mismatch(middle, "dispersive") > 0.0
        low, high = (middle, high) if above else (low, middle)
    return 0.5 * (low + high)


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
    rtol: float = 1e-8
    """The controller's tolerance. The steps are fixed, so it changes only the
    session's report of a step too coarse for it."""
    medium: str = "constant"
    """The crystal, a key of :data:`MEDIA`; the dispersive one is cut at its
    phase-matched angle (:func:`_matched_angle`)."""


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
    # Phase-matched in the dispersive crystal: 2.8 % of the energy converted and a
    # Kerr phase of 0.15 rad, so both terms act at a level where the pump is
    # depleted and the harmonic acts back on it. 40 J/m^2 is a test value.
    "strong": Case(
        "wide",
        "plane_wave",
        49,
        ((800e-9, 40.0),),
        100e-6,
        8,
        medium="dispersive",
        rtol=1e-4,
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
            MEDIA[case.medium][0],
            _orientation(case),
            frame=ENVELOPE_FRAME,
            thresholds=KERR_TEST_THRESHOLDS,
            launch_budget=1e-2,
        )[0].state
        state = launched if state.size == 0 else state + launched
    return state


def _orientation(case: Case) -> CrystalOrientation:
    if case.medium == "dispersive":
        return CrystalOrientation.from_wave_normal(_matched_angle(), 0.0)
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
        controller=PIController(rtol=case.rtol, atol=1e-14),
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
    medium, no_kerr = MEDIA[case.medium]
    translations = [
        _problem(case, field, launches[0], medium),
        _problem(case, twin, launches[1], medium),
        _problem(case, field, launches[0], no_kerr),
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
    # The linear phases differ by their rounding alone, since the difference enters
    # the tolerance: k_z from the branches' roots and beta_1 omega, then their
    # difference, about 8 u of |k_z| + |beta_1 omega| <= |phi| + 2 |beta_1 omega|,
    # doubled (measured 2.5 to 4.4 u of it).
    difference, largest = _operators(pair)
    omega = float(np.max(pair.twin.omega[pair.twin.active_mask]))
    scale = largest + 2.0 * abs(tables_e.beta1) * omega
    assert difference <= 16 * UNIT_ROUNDOFF * scale, (difference, scale)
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


STAGE_ROUNDINGS = 32
"""Unit roundoffs a stage adds relative to the state, outside its source: the two
phase factors of the interaction picture (a complex product each, 4 u) and the
tableau's sum of up to seven terms (7 u), 15 u, doubled and rounded up."""

STAGE_WEIGHT = 2.0
"""The default tableau's sum of ``|b_i|`` (1.65), rounded up: how much of the stages'
source rounding reaches a step."""

WINDOW_AGREEMENT = 0.1
"""How far the twins' window parts of the source may differ, relative to the part.

The window multiplies the polarisation on each grid's own fine samples, so the
parts differ by what aliases differently (measured 1e-5 to 6e-3 of the part over
the cases and planes). A window missing on one grid makes the ratio 1, one squared
or moved by one fine sample 0.28 or more.
"""


def _operators(pair: Pair) -> tuple[float, float]:
    """The largest difference of the twins' linear phases and the largest phase, 1/m.

    Each grid builds ``k_z - beta_1 omega`` on its own frequency axis (``k d_omega``
    against ``omega0 + j d_omega``), so the two differ by that difference's rounding.
    """
    phi_f, active = _shared(np.asarray(pair.problems[0].linear.phi_constant), pair)
    phi_e = np.asarray(pair.problems[1].linear.phi_constant)[..., active]
    return float(np.max(np.abs(phi_f - phi_e))), float(np.max(np.abs(phi_e)))


def _tolerances(pair: Pair) -> tuple[list[float], dict[str, float]]:
    """Each plane's tolerance relative to ``max |state|``, and the terms behind it.

    The twins' states part by roundings of three kinds, each from a count or from
    the tables and none from the departure:

    - **The operators.** The twins' linear phases differ by ``d_phi`` (the tables'
      own difference, :func:`_operators`; 1e-8 to 3e-8 1/m, about ``u |k_z|``),
      and each product ``phi z`` rounds by ``u |phi| z``: over a distance ``z`` the
      states part by at most ``z (d_phi + 2 u max |phi|)``. This is the floor the
      runs show: each case's departure is that of the same pair run without the
      nonlinear terms, to three digits.
    - **The stages.** :data:`STAGE_ROUNDINGS` unit roundoffs per stage.
    - **The source.** Four transforms of the field grid's ``n_to`` samples and 200
      roundings of products, maps and projection per evaluation, ``2 (4 512
      ceil(log2 n_to) + 200)`` = 37 264 unit roundoffs for ``n_to`` = 432 or 324,
      relative to the source. The source enters the state times the step, so over
      ``z`` this adds that count times ``z max |source| / max |state|`` (read from
      the field pass on the field run's planes, the reference) times
      :data:`STAGE_WEIGHT`.

    This differs from ``envelope_grids.parity_tolerance``, which charges the
    transform count against the state on every stage: the source moves the state by
    only 1e-2 to 0.3 of its magnitude over a run, and the linear part of a stage
    holds no transform (the operator is diagonal in the stored basis), so that
    budget is 200 to 400 times this one and would admit a relative error of 1e-9 in
    the envelope source.

    All three grow by ``exp(L z)``, ``L = 3 (phi_Kerr + Gamma_SHG) / length`` (a
    stated assumption, from the Kerr phase and the harmonic's amplitude share).

    The window's term: each grid's source is its source with the window set to one
    plus the window's part ``D``; the twins' parts differ by ``D_f - D_e`` (the
    field's mapped), read from the pass on each plane's pair of states, and over
    ``z`` that adds at most ``growth z max |D_f - D_e|``, a stated assumption that a
    step's stages hold no more collar content than the planes at its ends. The two
    parts are asserted to agree within :data:`WINDOW_AGREEMENT`, so that the term
    cannot grow to a window that one grid lacks or misplaces.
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
    difference, largest = _operators(pair)
    operations = 2 * (4 * 512 * math.ceil(math.log2(pair.field.n_to)) + 200)
    tolerances, window, source, agreement = [], 0.0, 0.0, 0.0
    for index, ((_, state_f), (_, state_e)) in enumerate(
        zip(pair.runs[0], pair.runs[1], strict=True)
    ):
        z = step * (index + 1)
        scale = float(np.max(np.abs(state_e)))
        part_f = state_map(
            _window_part(pair.problems[0], state_f), pair.field, pair.twin
        )
        part_e = _window_part(pair.problems[1], state_e)
        apart = float(np.max(np.abs(part_f - part_e)))
        part = float(np.max(np.abs(part_f)))
        agreement = max(agreement, apart / part if part > 0.0 else math.inf)
        window = max(window, apart / scale)
        source = max(
            source,
            float(np.max(np.abs(_source(pair.problems[0], state_f))))
            / float(np.max(np.abs(state_f))),
        )
        rounding = (
            z * (difference + 2.0 * UNIT_ROUNDOFF * largest)
            + step_budget(STAGE_ROUNDINGS, (index + 1) * pair.stages)
            + step_budget(operations * STAGE_WEIGHT * z * source, 1)
        )
        tolerances.append(propagation_growth(lipschitz, z) * (rounding + z * window))
    terms = {
        "phi": phi,
        "gamma": gamma,
        "growth": propagation_growth(lipschitz, pair.case.length),
        "operators": pair.case.length * (difference + 2.0 * UNIT_ROUNDOFF * largest),
        "stages": step_budget(STAGE_ROUNDINGS, pair.case.steps * pair.stages),
        "source": step_budget(operations * STAGE_WEIGHT * pair.case.length * source, 1),
        "window": window * pair.case.length,
        "agreement": agreement,
        "difference": difference,
    }
    # Premise: the window acts alike on the twins.
    assert agreement <= WINDOW_AGREEMENT, ", ".join(
        f"{name} {value:.3e}" for name, value in terms.items()
    )
    return tolerances, terms


def _assert_parity(pair: Pair) -> list[float]:
    tolerances, _ = _tolerances(pair)
    assert tolerances[-1] <= 2e-10, tolerances[-1]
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
    # state, against 1.1e-12 and 8.4e-13 (window term 4e-17); the smallest margin
    # over the planes is 24 and 16, at the first. The departure is the linear
    # propagator's rounding: the same pair run without the nonlinear terms departs
    # by the same amount.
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
    # 6.3e-14 of the state against 7.0e-13 (harmonic 3.3e-5 of the energy at most,
    # Kerr phase 4.7e-3 rad); the smallest margin is 9.3, at the first plane.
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
    # (middle) and 2.1e-13 (end) against 8.1e-13 and 1.7e-12; the smallest margin is
    # 7.6, at the fourth plane.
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
        # tolerance 1.1e-12). Measured departure at the end 6.2e-14.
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
    # 5.7e-13.
    _assert_parity(pair)


@pytest.mark.medium
def test_v_p1_shared_lattice_strong_conversion():
    # V-P1 where both terms are strong: the dispersive crystal (test values) cut for
    # type I phase matching at 800 nm, 10 fs, 100 um, 8 fixed steps, m = 49. The
    # harmonic takes 2.8 % of the energy, so the pump is depleted and the
    # difference-frequency term acts back on it at first order; the Kerr phase is
    # 0.15 rad; both branches' operators are dispersive (|phi| L = 460 rad) and the
    # harmonic walks off the pump in time. The generated light reaches the temporal
    # collar (7e-3 of the peak amplitude at the end), so the window's part of the
    # source is 6e-8 of the state over the length and the twins' parts agree to
    # 6e-4 of it: the one case in which the window acts above the rounding, and
    # alike on the two grids. Measured at the end: 1.3e-12 of the state (3.0e-13
    # with the window set to one on both grids, the linear run's departure) against
    # 1.1e-10 (operators 2.3e-12, stages 2e-13, source 1.8e-12, window 3.8e-11,
    # all grown by 2.6); the smallest margin over the planes is 17, at the first.
    pair = _pair("strong")
    assert abs(_mismatch(_matched_angle(), "dispersive")) * pair.case.length <= 1e-6
    _assert_premises(pair)
    share = _harmonic_share(pair.runs[0][-1][1], pair)
    phase = _kerr_phase(pair)
    assert 1e-2 <= share <= 0.2, share
    assert 0.05 <= phase <= 0.3, phase
    _assert_parity(pair)


@pytest.mark.slow
def test_v_p1_shared_lattice_cartesian():
    # V-P1 on an 8 x 8 Cartesian grid, m = 49, 200 um waist. Measured at the end:
    # 3.7e-14 of the state against 8.0e-13; the smallest margin is 16.
    pair = _pair("cartesian")
    _assert_premises(pair)
    assert _kerr_phase(pair) >= 1e-3
    assert max(_harmonic_share(state, pair) for _, state in pair.runs[0]) >= 1e-6
    _assert_parity(pair)


# V-P1, second form: physical parity on different lattices, through the driver.
#
# The first form (above) runs a field grid and its envelope twin on one lattice and
# compares their states to rounding. The second runs a field grid and an envelope
# grid with different windows and lattices, each built by its class from the same
# requested band, through Simulation.from_crystal as a user builds them: the envelope
# grid is qualified (its temporal collars and the default temporal absorber), the
# driver moves its carrier onto the lattice, and both carry the default transverse
# safety ramp. The field run's laboratory field E = F a is moved onto the envelope
# run's grid with solprop.coupling.regrid and compared with the envelope run's on its
# active band, within a tolerance summed from first-order bounds of measured
# quantities (one of them, the band edges' share, a calibrated choice).
#
# Both absorber schemes are run on the plane wave and the line: "split_step", the
# driver's default, which applies each grid's collar as an exact factor on its own
# coarse samples after each step, and "nonlinear", which forms it inside every
# stage. The pulse stays clear of both grids' collars (the absorbers act on 1e-10 of
# the peak or less), so the row tests parity of light away from them and does not
# test the temporal absorbers themselves: the envelope absorber against the real
# field's is tested in test_crystal_envelope_pass.py
# (test_envelope_absorber_term_is_the_field_term_less_the_conjugate_coupling,
# test_envelope_run_with_a_temporal_absorber_matches_the_field_run and
# test_envelope_absorber_drops_the_default_tapers_conjugate_coupling).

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
"""Fixed equal steps of 1 um on both grids. The default temporal collar's in-stage
rate is stable up to 1.31 um (the explicit method's limit, which the driver states
when it refuses a longer step): 76 % of it. A change of length or steps must stay
below that limit under the in-stage scheme."""

PHYSICAL_PLANES = 11
"""Saved planes, every 5 um, at which the absorbers', the window's and the ramp's
terms are read."""

PHYSICAL_FWHM = 30e-15
"""The pulse's intensity FWHM, s."""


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


@dataclass(frozen=True)
class PhysicalKind:
    """A transverse kind of the second form: its grid, peak fluence and beam."""

    space: PlaneWaveGrid | FreeGrid
    fluence: float
    """The peak fluence, J/m^2 (test values, set for about 1 % conversion)."""
    waist: float | None
    """The beam's 1/e field radius, m; None on the plane wave."""
    shape: tuple[int, int] | None
    """The stored columns' (y, x) shape; None on the plane wave."""

    @property
    def energy(self) -> float:
        """The launch energy: J/m^2, J/m or J."""
        if self.waist is None:
            return self.fluence
        if self.shape is not None and self.shape[0] == 1:
            return self.fluence * math.sqrt(math.pi / 2.0) * self.waist
        return self.fluence * math.pi * self.waist**2 / 2.0


PHYSICAL_KINDS = {
    "plane_wave": PhysicalKind(PlaneWaveGrid(), 20.0, None, None),
    "line": PhysicalKind(LineGrid(300e-6, 16), 28.0, 75e-6, (1, 16)),
    "cartesian": PhysicalKind(FreeGrid(300e-6, 8, 300e-6, 8), 40.0, 200e-6, (8, 8)),
}
"""A Gaussian beam converts less than a plane wave at its peak fluence, so the line
and the Cartesian grid have higher peak fluences: each converts about 1 %. On 16
samples (18.75 um apart) the transverse ramp covers the Nyquist column alone; on
the 8 x 8 grid (37.5 um) its row and column."""


Scheme = Literal["split_step", "nonlinear"]


def _physical_simulation(
    kind: str, grid, medium: CrystalMedium, scheme: Scheme
) -> Simulation:
    spec = PHYSICAL_KINDS[kind]
    pulse = GaussianPulse(
        wavelength=1030e-9,
        fwhm=PHYSICAL_FWHM,
        energy=spec.energy,
        phases=(0.7, 0, 2e-29),
    )
    beam = pulse if spec.waist is None else SpatialPulse(pulse, spec.waist)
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
        spec.space,
        medium,
        CrystalOrientation.from_wave_normal(mixed_matching_angle(), 0.0),
        CrystalLaunch.ordinary(beam),
        thresholds=KERR_TEST_THRESHOLDS,
        settings=settings,
        mask_warning=None,  # a test value: no warning
        launch_budget=1e-2,
        frame=PHYSICAL_FRAME,
        absorber_scheme=scheme,
    )


@dataclass(frozen=True)
class Physical:
    """A kind's two runs under one absorber scheme."""

    kind: str
    scheme: Scheme
    field: Simulation
    envelope: Simulation
    problems: tuple[PropagationProblem, PropagationProblem]
    states: tuple[np.ndarray, np.ndarray]
    """Each run's saved planes, kernel convention, (planes, columns, 2, n_omega)."""
    z: tuple[np.ndarray, np.ndarray]


@functools.cache
def _physical(kind: str, scheme: Scheme) -> Physical:
    medium = _dispersive_medium(CHI3)
    field = _physical_simulation(kind, PHYSICAL_FIELD, medium, scheme)
    envelope = _physical_simulation(kind, PHYSICAL_ENVELOPE, medium, scheme)
    outputs = [simulation.run() for simulation in (field, envelope)]
    return Physical(
        kind,
        scheme,
        field,
        envelope,
        (field.translate(), envelope.translate()),
        (
            np.asarray(outputs[0].fields("fft")),
            np.asarray(outputs[1].fields("fft")),
        ),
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


def _nodes(amplitudes: np.ndarray, shape) -> np.ndarray:
    """Stored columns to laboratory nodes (the identity on the plane wave)."""
    if shape is None:
        return amplitudes
    return np.fft.ifft2(
        amplitudes.reshape(*shape, *amplitudes.shape[1:]), axes=(0, 1)
    ).reshape(amplitudes.shape)


def _columns(nodes: np.ndarray, shape) -> np.ndarray:
    """Laboratory nodes to stored columns (the identity on the plane wave)."""
    if shape is None:
        return nodes
    return np.fft.fft2(nodes.reshape(*shape, *nodes.shape[1:]), axes=(0, 1)).reshape(
        nodes.shape
    )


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
    nodes = _nodes(amplitudes, shape)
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
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    return np.where(np.asarray(tables.admitted)[:, None, :], _columns(term, shape), 0.0)


def _absorbed(physical: Physical, run: int, state: np.ndarray) -> float:
    """The largest ``|F T|`` of a run's own temporal absorber's rate of removal.

    In-stage, ``T`` is the pass's temporal term. Split, it is what one step's exact
    factor removes, per metre: ``(a - S(a)) / dz`` with ``S`` the factor on the
    grid's coarse samples at each laboratory node, at most ``alpha a / 2``.
    """
    problem = physical.problems[run]
    if physical.scheme == "nonlinear":
        term = CrystalPass(problem, node_chunk=4).absorber_term(
            state, channel="temporal"
        )
        assert term is not None  # the in-stage scheme: the pass forms it
    else:
        rate = problem.responses.temporal_absorber
        assert rate is not None
        shape = PHYSICAL_KINDS[physical.kind].shape
        step = PHYSICAL_LENGTH / PHYSICAL_STEPS
        nodes = _nodes(state, shape)
        kind = "field" if run == 0 else "envelope"
        kept = apply_temporal_rate(nodes, np.asarray(rate), step, kind=kind)
        term = _columns(nodes - kept, shape) / step
    return float(np.max(np.abs(_laboratory(problem, term))))


def _physical_kerr_phase(physical: Physical) -> float:
    """The peak self-phase over the length, rad: ``kerr_phase_rate`` at the peak.

    From the tables' ``chi3``, the ordinary branch's equal-flux field at 1030 nm and
    the peak intensity of a Gaussian pulse of the kind's peak fluence, ``I = 2
    sqrt(ln 2 / pi) F / tau``; an upper estimate (conversion and dispersion lower
    the peak).
    """
    tables = crystal_tables_of(physical.problems[0].route)
    assert tables is not None and tables.chi3 == CHI3
    grid = physical.field.grid
    omega = 2.0 * math.pi * C / 1030e-9
    bin_ = int(np.argmin(np.abs(np.asarray(grid.omega) - omega)))
    field = np.asarray(tables.field_map)[0, :, 0, bin_]
    # The tables hold the equal-flux field real (a float64 table by contract).
    assert field.dtype == np.float64
    fluence = PHYSICAL_KINDS[physical.kind].fluence
    intensity = 2.0 * math.sqrt(math.log(2.0) / math.pi) * fluence / PHYSICAL_FWHM
    rate = kerr_phase_rate(
        tables.chi3, field=field, intensity=intensity, omega=omega
    )
    return rate * PHYSICAL_LENGTH


def _physical_harmonic_share(physical: Physical) -> float:
    """The envelope run's energy share above 1.5 omega(1030 nm) at the end."""
    grid = physical.envelope.grid
    tables = crystal_tables_of(physical.problems[1].route)
    assert tables is not None
    column = np.asarray(tables.column_weight)[:, None, None]
    energy = np.sum(column * np.abs(physical.states[1][-1]) ** 2, axis=(0, 1))
    upper = grid.omega > 1.5 * 2.0 * math.pi * C / 1030e-9
    return float(np.sum(energy[upper]) / np.sum(energy))


def _physical_terms(physical: Physical) -> dict[str, float]:
    """The tolerance's terms, each relative to the envelope run's largest |E|.

    Each but ``band_edges`` is a first-order bound of a measured quantity; the sum is
    a calibrated estimate through that one term.

    - ``rounding``: the first form's operation count as ``parity_tolerance`` states
      it, on the field grid's n_to (1536, 11 levels: 45 456 unit roundoffs per
      stage), 50 steps of 7 stages, grown by ``exp(L z)``,
      ``L = 3 (phi_Kerr + Gamma) / length``.
    - ``time_edges``: each window's largest field where its temporal window is
      below one, at every saved plane, field and envelope: light there is absorbed
      by each grid's own collar and window and, in the field run, is what the
      regrid's zero exterior cuts.
    - ``band_edges``: each band's largest amplitude in its outer 5 % (a choice), at
      the launch and the end: the two bands' edges fall at different frequencies,
      so light there is held by one run and absorbed or projected away by the
      other.
    - ``regrid``: the amplitude share regrid reports outside the target band or
      window, ``sqrt(band_loss + window_loss)``.
    - ``collars``: each run's own temporal absorber's rate of removal
      (:func:`_absorbed`), integrated, ``growth length max |F T|`` over the saved
      planes (a stated assumption that the steps between planes hold no more), the
      two runs added: their collars begin at different times (130 and 150 fs) and
      act on different samples, so what one removes the other may keep. The sum
      bounds any difference in how they remove, the rotating-wave coupling the
      envelope absorber leaves out (SEP 8 section 6.5) included.
    - ``absorber``: that left-out coupling formed on its own by an oracle, in the
      in-stage scheme (0 under the split scheme, where ``collars`` holds it).
    - ``window``: the temporal window's part of each run's source (windowed less
      window one, from the pass), integrated alike: on different lattices it
      cannot be differenced, so both parts are added.
    - ``ramp``: the transverse safety ramp (the spatial absorber on the outer 10 %
      of the transverse wavenumbers, in the route's linear operator) has its power
      rate set from the wavenumber at each time grid's lowest in-band bin, so the
      two runs' rates differ (0.3 % here). A ramp column obeys
      ``da/dz = S - (alpha / 2) a``, so the runs differ there by at most
      ``L |d_alpha| / 2`` times the largest amplitude the column holds, grown:
      ``growth L max |d_alpha| / 2 max |E|`` over the ramp's columns and the saved
      planes. For content growing linearly in z the difference is half of that.
    - ``carrier``: 0. The frame is one object at the requested carrier (its group
      delay is asserted equal in the two runs' tables) and the launch is the
      requested pulse on both grids (asserted to agree at the launch plane), so the
      move of the envelope grid's carrier changes no physical quantity.
    - ``steps``: 0 as a separate term: both runs march the same interaction-picture
      equation, at the same absolute frequencies and frame, on the same fixed
      steps, so their truncation errors are those of one problem (measured: the
      plane wave's parity is 7.0e-12, 4.5e-12 and 4.3e-12 at 50, 100 and 200 steps,
      while one route moves by 5.9e-10 between 50 and 100).
    """
    field_problem, envelope_problem = physical.problems
    field_grid, envelope_grid = physical.field.grid, physical.envelope.grid
    assert isinstance(envelope_grid, EnvelopeGrid)
    states_f, states_e = physical.states
    lab_e = [_laboratory(envelope_problem, state) for state in states_e]
    lab_f = [_laboratory(field_problem, state) for state in states_f]
    scale_e = [float(np.max(np.abs(lab))) for lab in lab_e]
    scale_f = [float(np.max(np.abs(lab))) for lab in lab_f]
    phi = _physical_kerr_phase(physical)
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
    shape = PHYSICAL_KINDS[physical.kind].shape
    coupling = 0.0
    if physical.scheme == "nonlinear":
        coupling = max(
            float(
                np.max(
                    np.abs(
                        _laboratory(
                            envelope_problem,
                            _carrier_coupling(
                                envelope_problem, envelope_grid, s, shape
                            ),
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
        _absorbed(physical, 0, f) / sf + _absorbed(physical, 1, e) / se
        for f, e, sf, se in zip(states_f, states_e, scale_f, scale_e, strict=True)
    )
    tables_f = crystal_tables_of(field_problem.route)
    tables_e = crystal_tables_of(envelope_problem.route)
    assert tables_f is not None and tables_e is not None
    rate_f = np.asarray(tables_f.transverse_rate)
    rate_e = np.asarray(tables_e.transverse_rate)
    ramp = (rate_f > 0.0) | (rate_e > 0.0)
    held = max(
        float(np.max(np.abs(lab[ramp]), initial=0.0)) / scale
        for lab, scale in zip(lab_f + lab_e, scale_f + scale_e, strict=True)
    )
    rate_difference = float(np.max(np.abs(rate_f - rate_e), initial=0.0))
    return {
        "phi": phi,
        "gamma": gamma,
        "rounding": rounding,
        "time_edges": time_edges,
        "band_edges": band_edges,
        "regrid": math.sqrt(report.band_loss + report.window_loss),
        "collars": growth * PHYSICAL_LENGTH * absorbed,
        "absorber": growth * PHYSICAL_LENGTH * coupling,
        "window": growth * PHYSICAL_LENGTH * window,
        "ramp": growth * PHYSICAL_LENGTH * 0.5 * rate_difference * held,
        "carrier": 0.0,
        "steps": 0.0,
    }


PHYSICAL_TERMS = (
    "rounding",
    "time_edges",
    "band_edges",
    "regrid",
    "collars",
    "absorber",
    "window",
    "ramp",
)


def _printed(values: dict[str, float]) -> str:
    return ", ".join(f"{name} {value:.3e}" for name, value in values.items())


def _assert_physical_parity(physical: Physical) -> tuple[float, dict[str, float]]:
    field_problem, envelope_problem = physical.problems
    envelope_grid = physical.envelope.grid
    assert isinstance(envelope_grid, EnvelopeGrid)
    # Premises: the driver moved the carrier onto the lattice, to an odd bin.
    assert not carrier_lattice(PHYSICAL_ENVELOPE).on_lattice
    lattice = carrier_lattice(envelope_grid)
    assert lattice.on_lattice and lattice.bin % 2 == 1
    assert envelope_grid.omega0 != PHYSICAL_ENVELOPE.omega0
    assert envelope_grid.d_omega != physical.field.grid.d_omega  # other lattices
    # One frame: the same group delay in both runs' tables, exactly; one scheme.
    tables_f = crystal_tables_of(field_problem.route)
    tables_e = crystal_tables_of(envelope_problem.route)
    assert tables_f is not None and tables_e is not None
    assert tables_f.beta1 == tables_e.beta1
    for problem in physical.problems:
        assert problem.responses.absorber_scheme == physical.scheme
        assert problem.responses.temporal_absorber is not None
    # The transverse ramp acts on the same columns of both runs.
    assert np.array_equal(
        np.asarray(tables_f.transverse_rate) > 0.0,
        np.asarray(tables_e.transverse_rate) > 0.0,
    )
    # The same planes on the same fixed steps.
    assert np.array_equal(physical.z[0], physical.z[1])
    # The launch: the requested pulse on each grid agrees through the regrid.
    launch_moved, launch_e, _ = _moved(physical, 0)
    active = envelope_grid.active_mask
    launch_departure = float(
        np.max(np.abs(launch_moved - launch_e)[..., active])
    ) / float(np.max(np.abs(launch_e)))
    assert launch_departure <= 64 * fft_bound(physical.field.grid.n_t), launch_departure
    terms = _physical_terms(physical)
    tolerance = sum(terms[name] for name in PHYSICAL_TERMS)
    # Premises: per cent conversion and a Kerr phase, both far above the tolerance;
    # the tolerance itself far below any physical effect.
    share = _physical_harmonic_share(physical)
    message = f"share {share:.3e}, tolerance {tolerance:.3e}: {_printed(terms)}"
    assert share >= 1e-2 and share >= 1e3 * tolerance, message
    assert terms["phi"] >= 1e-3, message
    assert tolerance <= 1e-6, message
    moved, envelope_lab, report = _moved(physical, -1)
    assert report.method == "direct"
    departure = float(np.max(np.abs(moved - envelope_lab)[..., active])) / float(
        np.max(np.abs(envelope_lab))
    )
    assert departure <= tolerance, f"departure {departure:.3e} > {message}"
    return departure, terms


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
@pytest.mark.parametrize("scheme", ["split_step", "nonlinear"])
def test_v_p1_physical_plane_wave(scheme):
    # V-P1 on the plane wave through the driver, under each absorber scheme: 30 fs
    # at 1030 nm, type I phase-matched at 0.818 rad in the one-pole crystal, chi(2)
    # and Kerr, 50 um. Measured: 1.13 % converted; departure 6.6e-11 (split) and
    # 5.4e-11 (in-stage) of the peak against 8.3e-9 and 1.9e-8, the collars' terms
    # 3.9e-9 and 1.5e-8, rounding 2.6e-9, band edges 1.8e-9. A relative error of
    # 1e-5 in the envelope's Kerr coefficient departs by 1.1e-7, one of 1e-6 in its
    # chi(2) by 9.0e-8 (1e-6 and 1e-7: 1.1e-8 and 9.0e-9, caught under split only).
    _assert_physical_parity(_physical("plane_wave", scheme))


@pytest.mark.medium
@pytest.mark.parametrize("scheme", ["split_step", "nonlinear"])
def test_v_p1_physical_line(scheme):
    # V-P1 on a 16-sample line, 75 um waist, under each absorber scheme: the
    # extraordinary harmonic walks off in x, and the transverse ramp covers the
    # Nyquist column, which holds 1e-4 of the peak, so the ramp's term is tested at
    # its own size here. Measured: 1.04 % converted; departure 7.5e-9 of the peak,
    # all of it in the ramp's column (4.9e-5 of what it holds, the rates 1319.17 and
    # 1323.27 1/m), against 3.0e-8 (split) and 3.8e-8 (in-stage), of which the ramp
    # 2.3e-8. Relative errors of 1e-5 in the envelope's Kerr coefficient and 1e-6 in
    # its chi(2) depart by 8.9e-8 and 7.5e-8: 2.0 to 3.0 times the tolerance.
    _assert_physical_parity(_physical("line", scheme))


@pytest.mark.slow
def test_v_p1_physical_cartesian():
    # V-P1 on an 8 x 8 Cartesian grid, 200 um waist, the driver's default scheme.
    # Measured: 1.17 % converted; departure 3.9e-10 against 9.1e-9 (collars 3.1e-9,
    # rounding 2.7e-9, ramp 1.8e-9, band edges 1.3e-9). Relative errors of 1e-5 in
    # the envelope's Kerr coefficient and 1e-6 in its chi(2) depart by 8.3e-8 and
    # 6.9e-8.
    _assert_physical_parity(_physical("cartesian", "split_step"))
