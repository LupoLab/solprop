# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Crystal runs launched from outside, from samples and from a plane (SEP 62 V17).

Each case is a run of ``Simulation.from_crystal`` on a field grid, in the crystal of the
parity rows with both nonlinear terms, over eight fixed steps, whose launch is one that
``crystal_cases.make_crystal_simulation`` does not make: a beam through a face, branch
amplitudes as given, or a field plane. A backend sees such a launch only as the array of
branch amplitudes it starts from, so the cases differ in what that array holds: light on
both branches or on one, on columns outside the product box, or on the absorber's ramp.

The bounds are the crystal rows', fixed before any native run: ``crystal_rows.
field_bound`` on a field, ``crystal_remaining_rows.remaining_rule`` on a statistic, and
:func:`exit_bounds` on what leaves the crystal. A case's ``without`` states what it is
there for, each as the launch or the problem without it: on the reference its removal
moves the final state by more than ``parity_ladder.DETECTION`` bounds.
"""

import dataclasses
import functools
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from backends import crystal_rows
from backends import crystal_statistics_rows as statistics_rows
from backends.crystal_cases import (
    FINE_LINE,
    FRAME,
    GRID,
    KERR_TEST_THRESHOLDS,
    LENGTH,
    ORIENTATION,
    WAIST,
    WAVELENGTH,
    generic_medium,
    temporal_absorber,
)
from bounds import gamma
from parity_ladder import Built
from solprop import fourier
from solprop.backends.session import ExecutionOptions
from solprop.coupling import FieldPlane, PlaneGeometry, PlaneReference
from solprop.crystal import GAUGE_RULE, CrystalLaunch
from solprop.crystal.face import Face
from solprop.driver import Simulation, SimulationSettings
from solprop.grid import FreeGrid
from solprop.output import Output
from solprop.processing import field_plane
from solprop.processing.crystal_exit import crystal_exit
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.stats.catalogue import CRYSTAL_STATISTICS
from solprop.stepper import FixedSchedule, PIController
from solprop.translate.crystal import BranchTables
from solprop.translate.crystal_face import apply_exit, sp_to_transverse
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import crystal_tables_of

AIR = SpatialMedium(material=1.0 + 0j)
FACE = Face(AIR, "fresnel")
"""Every entrance and every exit."""

STEPS = 8
PLANES = [LENGTH / 4, LENGTH / 2, 3 * LENGTH / 4, LENGTH]
"""The saved planes after the launch, two steps apart, m."""

BUDGET = 1e-2
"""The launch budget of a beam made here (a test value): the box cuts some of it."""

CARTESIAN = FreeGrid(300e-6, 24, 300e-6, 20)
"""A plane of 480 columns, whose march on the reference takes a second or two."""

WAISTS = {FINE_LINE: WAIST, CARTESIAN: 90e-6}
"""The beams' 1/e field radius on each grid, m."""

STRAY_ANGLES = {FINE_LINE: 0.024, CARTESIAN: 0.009}
"""The angle in air of the weak beam that lies across the product box's edge, rad.

About the largest each grid takes: the bluest light of the band, at 0.46 um, is then at
the grid's last column, and the light at 1030 nm at the edge of the box."""

STRAY_ENERGY = 1e-2
"""The energy of that beam, over the main one's."""

DARK = 1e-6
"""The energy of the weak launch of a warm session, over the bright one's."""


# --- the parts ------------------------------------------------------------------------


def _beam(
    space: FreeGrid,
    scale: float = 1.0,
    *,
    fwhm: float = 29e-15,
    t0: float = 0.0,
    **changes: Any,
) -> SpatialPulse:
    """A beam at 1030 nm: `scale` times 1 mJ/m on the line, 0.1 uJ on the plane."""
    energy = scale * (1e-3 if space is FINE_LINE else 1e-7)
    pulse = GaussianPulse(wavelength=WAVELENGTH, fwhm=fwhm, energy=energy, t0=t0)
    return SpatialPulse(pulse, WAISTS[space], **changes)


def _plane(beam: SpatialPulse, space: FreeGrid) -> FieldPlane:
    return FieldPlane.from_pulse(
        beam, GRID, PlaneGeometry(0.0), space=space, medium=AIR
    )


def simulation(
    launch: CrystalLaunch, space: FreeGrid, backend: str, **changes: Any
) -> Simulation:
    """Return the run of `launch` on `backend`, every statistic of the route asked.

    No absorber and no boundary check, unless `changes` states them.
    """
    given: dict[str, Any] = {
        "launch_budget": BUDGET,
        "absorber": False,
        "spatial_absorber": False,
        "boundary_check": None,
        "entrance": FACE,
    }
    return Simulation.from_crystal(
        GRID,
        space,
        generic_medium(crystal_rows.CHI3),
        ORIENTATION,
        launch,
        thresholds=KERR_TEST_THRESHOLDS,
        settings=SimulationSettings(
            backend=backend,
            controller=PIController(rtol=1e-8, atol=1e-14),
            schedule=FixedSchedule.uniform(0.0, LENGTH, LENGTH / STEPS),
            save_planes=PLANES,
            dz_init=LENGTH / STEPS,
            dz_max=LENGTH,
            stats=StatsSpec(
                names=tuple(sorted(CRYSTAL_STATISTICS)),
                energy_windows=np.array(statistics_rows.WINDOWS),
                spectral_regions=np.array(statistics_rows.REGIONS),
            ),
        ),
        mask_warning=None,
        frame=FRAME,
        **(given | changes),
    )


def built_of(run: Simulation) -> Built:
    """Return a run as the crystal rows' bounds read it."""
    return Built(
        run.translate(),
        run.run_request(),
        run.grid,
        options=ExecutionOptions(node_chunk=crystal_rows.NODE_CHUNK),
        simulation=run,
    )


# --- the launches ---------------------------------------------------------------------


def _external(backend: str) -> Simulation:
    # Between s and p, so that both branches are lit at once.
    launch = CrystalLaunch.external(
        _beam(CARTESIAN), angle=(4e-3, -3e-3), polarisation=(1.0, 0.7)
    )
    return simulation(launch, CARTESIAN, backend)


@functools.cache
def _amplitudes() -> np.ndarray:
    """The state of two beams inside, tilted apart, with a phase on each branch."""
    slow, fast = (
        SpatialPulse(
            GaussianPulse(
                wavelength=WAVELENGTH, fwhm=29e-15, energy=energy, phases=(phase,)
            ),
            WAIST,
            tilt=(tilt, 0.0),
        )
        for energy, phase, tilt in ((1e-3, 0.3, 2e-3), (4e-4, -1.1, -1e-3))
    )
    both = CrystalLaunch.slow(slow) + CrystalLaunch.fast(fast)
    return state_of(simulation(both, FINE_LINE, "numpy_ref"))


def _sampled(backend: str, *, fast: bool = True) -> Simulation:
    given = fourier.spectrum_to_optics(_amplitudes(), kind="field")
    if not fast:
        # Exactly zero: a face or a beam leaves the rounding of its maps there.
        given[:, 1] = 0.0
    launch = CrystalLaunch.sampled(
        branches=given, convention="optics", gauge=GAUGE_RULE
    )
    return simulation(launch, FINE_LINE, backend, launch_budget=0.0)


@functools.cache
def _first_exit() -> FieldPlane:
    """The exit of a first crystal, 20 um off its axis, with a phase and a delay."""
    launch = CrystalLaunch.ordinary(_beam(FINE_LINE))
    output = simulation(launch, FINE_LINE, "numpy_ref").run(progress="none")
    plane = field_plane(cast("Output", output), exit=FACE)
    return dataclasses.replace(
        plane,
        reference=PlaneReference(0.7, 1.3e-12),
        geometry=dataclasses.replace(plane.geometry, held=(20e-6, 0.0)),
    )


def _pump() -> CrystalLaunch:
    return CrystalLaunch.external(
        _beam(FINE_LINE, 0.3), angle=(0.0, 0.0), polarisation="p"
    )


def _beside(backend: str) -> Simulation:
    launch = CrystalLaunch.plane(_first_exit()) + _pump()
    return simulation(launch, FINE_LINE, backend)


def _box(space: FreeGrid, backend: str) -> Simulation:
    # Both polarisations, so that light lies outside the box on both branches.
    jones = (1.0, 0.7)
    main = _plane(_beam(space, jones=jones), space)
    stray = _beam(space, STRAY_ENERGY, jones=jones, tilt=(STRAY_ANGLES[space], 0.0))
    samples = main.samples + _plane(stray, space).samples
    launch = CrystalLaunch.plane(dataclasses.replace(main, samples=samples))
    return simulation(launch, space, backend)


def stage_launch(scale: float = 1.0) -> CrystalLaunch:
    """Return a plane and a beam on the absorber's ramp: `scale` times their energy.

    A plane is refused on the ramp, so the light there is a beam's, made inside.
    """
    plane = _plane(_beam(FINE_LINE, scale, fwhm=20e-15, jones=(1.0, 0.7)), FINE_LINE)
    late = _beam(FINE_LINE, scale, fwhm=20e-15, t0=50e-15)
    return CrystalLaunch.plane(plane) + CrystalLaunch.ordinary(late)


def _in_stage(backend: str) -> Simulation:
    return simulation(
        stage_launch(),
        FINE_LINE,
        backend,
        absorber=temporal_absorber(GRID),
        absorber_scheme="nonlinear",
    )


# --- what each is there for -----------------------------------------------------------


def _started(run: Simulation, keep: np.ndarray) -> PropagationProblem:
    """The run's problem with its launch zeroed where `keep` is false."""
    problem = run.translate()
    state = np.where(keep, np.asarray(problem.initial.field0), 0.0)
    state.setflags(write=False)
    initial = dataclasses.replace(problem.initial, field0=state)
    return dataclasses.replace(problem, initial=initial)


def _without_branch(branch: int, run: Simulation) -> PropagationProblem:
    return _started(run, np.arange(2)[None, :, None] != branch)


def in_box(run: Simulation) -> np.ndarray:
    """Return which columns lie in the run's product box, shape (n_columns, 1, 1)."""
    tables = crystal_tables_of(run.translate().route)
    assert tables is not None
    return np.asarray(tables.product_box, dtype=bool)[:, None, None]


def _without_stray(run: Simulation) -> PropagationProblem:
    return _started(run, in_box(run))


def _without_plane(run: Simulation) -> PropagationProblem:
    return run.with_input(_pump()).translate()


def _without_absorber(run: Simulation) -> PropagationProblem:
    return crystal_rows.without_absorber(run.translate())


def _without_response(run: Simulation) -> PropagationProblem:
    return crystal_rows.without_cubic(crystal_rows.without_quadratic(run.translate()))


Without = Callable[[Simulation], PropagationProblem]

BRANCHES: Mapping[str, Without] = MappingProxyType(
    {
        "the slow branch": functools.partial(_without_branch, 0),
        "the fast branch": functools.partial(_without_branch, 1),
    }
)


@dataclasses.dataclass(frozen=True)
class LaunchCase:
    """A case: its run on a backend, and its problem without each thing it tests."""

    build: Callable[[str], Simulation]
    without: Mapping[str, Without]


def launch_cases() -> dict[str, LaunchCase]:
    """Return every case by name."""
    stray = {"the light outside the box": _without_stray}
    return {
        "external_fresnel": LaunchCase(_external, BRANCHES),
        "sampled_branches": LaunchCase(_sampled, BRANCHES),
        "plane_beside_external": LaunchCase(
            _beside, {"the plane": _without_plane, **BRANCHES}
        ),
        "box_line": LaunchCase(functools.partial(_box, FINE_LINE), stray),
        "box_cartesian": LaunchCase(functools.partial(_box, CARTESIAN), stray),
        "plane_in_stage": LaunchCase(_in_stage, {"the absorber": _without_absorber}),
        "o_only": LaunchCase(
            functools.partial(_sampled, fast=False),
            {"the response": _without_response},
        ),
    }


# --- what is read ---------------------------------------------------------------------


def state_of(run: Simulation) -> np.ndarray:
    """Return the realised launch, (n_columns, 2, n_omega), kernel convention."""
    assert run.crystal is not None
    return run.crystal.launch_state.state


def final_state(built: Built) -> np.ndarray:
    """Return the reference's state at the end of a built run's schedule."""
    return statistics_rows.reference_states(built).steps[-1].finished


def run_of(run: Simulation, *arguments: Any, **keywords: Any) -> Output:
    """Run without a progress display and return the handler."""
    return cast("Output", run.run(*arguments, progress="none", **keywords))


# --- the exit's bounds ----------------------------------------------------------------

EXIT_ENERGIES = ("inside", "transmitted", "reflected", "totally_reflected")
"""The report's energies per bin."""


def _exit_map(run: Simulation) -> np.ndarray:
    """Return ``|E_i|`` outside per unit branch amplitude, (n_columns, 2, 2, n_omega).

    The exit is linear: each branch alone, of one V/m on every sample of the mask.
    """
    assert run.crystal is not None
    record = cast("Mapping[str, Any]", run.metadata().crystal)
    tables = BranchTables(
        field_map=np.asarray(record["field_map"]),
        admitted=np.asarray(record["admitted"], dtype=bool),
        k_z=np.asarray(record["k_z"]),
        anchor_bin=int(record["anchor_bin"]),
    )
    columns = []
    for branch in (0, 1):
        unit = np.zeros((*tables.admitted.shape, 2), complex)
        unit[..., branch] = tables.admitted
        amplitudes, fluxes = apply_exit(
            FACE, tables, np.moveaxis(unit, 2, 1), run.grid, run.crystal.space
        )
        field = sp_to_transverse(amplitudes, fluxes.index, run.grid, run.crystal.space)
        columns.append(np.abs(field))
    return np.stack(columns, axis=2)


def exit_bounds(built: Built) -> tuple[np.ndarray, float]:
    """Return the exit's bounds: of each sample, V/m, and of an energy in one bin.

    The final state moves by at most ``e = field_bound max |a|`` at every sample, so a
    sample outside, ``E_i = sum_j M_ij a_j``, by at most ``e sum_j |M_ij|``. Each energy
    is a form ``K sum w_c w_b a* F a`` with ``0 <= F <= 1``, since the last three add
    up to the first: it moves by at most ``K (2 ||a|| ||d|| + ||d||^2)`` over all bins
    together, and so in any one of them. Both exits are read by the same operations on
    two states: ``gamma(40)`` of the magnitudes covers the rounding of both.
    """
    assert built.simulation is not None
    state = final_state(built)
    field_bound = crystal_rows.field_bound(STEPS, built)
    maps = _exit_map(built.simulation)
    moved = field_bound * float(np.max(np.abs(state)))
    samples = np.sum(maps * (moved + gamma(40) * np.abs(state)[:, None]), axis=2)
    norm, spread = statistics_rows._norms(state, field_bound, built)  # pyright: ignore[reportPrivateUsage]
    energy = 2.0 * norm * spread + spread**2 + gamma(40 + state.size) * norm**2
    return samples, statistics_rows.K * energy


def exit_departures(built: Built, ours: Output, theirs: Output) -> dict[str, float]:
    """Return how far two runs' exits are apart, each quantity over its bound.

    The two planes must lie at one place, with one reference.
    """
    (plane, report), (other, expected) = (crystal_exit(o, FACE) for o in (ours, theirs))
    assert plane.geometry == other.geometry and plane.reference == other.reference
    samples, energy = exit_bounds(built)
    moved = np.abs(plane.samples - other.samples)
    # Where the map is zero, on both sides, so is the field.
    assert not np.any(moved[samples == 0.0])
    lit = samples > 0.0
    found = {"samples": float(np.max(moved[lit] / samples[lit]))}
    for name in EXIT_ENERGIES:
        gap = np.max(np.abs(getattr(report, name) - getattr(expected, name)))
        found[name] = float(gap) / energy
    return found
