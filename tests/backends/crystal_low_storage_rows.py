# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's low-storage rows, native against ``numpy_ref`` (SEP 8 V-P2).

Rows of the case catalogue (``tests/parity_ladder.py``) that march the crystal route
with ``LowStorageRungeKutta`` (RK4 in the midpoint interaction picture, RK4IP: four
source evaluations a step, ``P = Q = exp(h D / 2)`` on the constant operator) in place
of the embedded pair. Each row is a variant of ``backends.crystal_rows``, chosen as
those are, so that a wrong scale, a conjugated flow or a lost remainder shows: the
launch's branches at phases of 0.3 and -1.1 rad (where the variant's launch takes
phases), on the line and the plane a tilted beam in node chunks of seven that leave a
remainder, the 9 x 12 plane (108 columns, not a power of two), and ``n_to / n_t`` of 2
and 4.

**The rows** (:func:`low_storage_rows`), on the plane wave, the line and the 9 x 12
plane at ``n_to / n_t`` of 2 and 4: no absorber (the χ⁽²⁾ and Kerr terms, the guard
switching the χ⁽²⁾ tensor off); the temporal absorber in-stage; the temporal absorber
split after each step; on the line (32 nodes) and the 20 x 22 plane the designed node
collar; the node
collar in-stage beside the split temporal absorber on the line; the line whose
operator has ``Re D`` up to 1000 1/m (:func:`crystal_rows.loss_row`'s variant), where
``exp(+h D / 2)`` and ``exp(-h D / 2)`` differ by more than a conjugate; the line on a
schedule of two runs (:func:`two_run_schedule`), whose flow table is built twice; and
the cutoff line under the split, whose in-band samples off the mask take what the
split moves there, so that a mask left out after the split shows.

**The planes.** The 9 x 12 plane (108 columns, a remainder of 3 in chunks of seven)
carries every absorber but the collar, whose rows are on the catalogue's 20 x 22
collar plane (440 columns, a remainder of 6); neither is a power of two and neither is
square. The 37 x 42 plane of the statistics rows has no low-storage row: seven divides
its 1554 columns, so it would hide a lost remainder chunk, and its transverse
transforms are the source pass the Runge-Kutta rows hold there. The lines (16 and 32
nodes) and the ``n_to / n_t = 2`` grids (256 and 512 samples) are powers of two, as in
the Runge-Kutta catalogue; the planes and ``n_to / n_t = 4`` (216 and 864) are not.

**The statistics rows** (:func:`low_storage_statistics_rows`): the low-storage twins
of the line's two rows built through the driver, which between them ask all twenty
crystal statistics (eleven and nine, as the Runge-Kutta rows split them), and of the
off-mask line, the one row whose ``mask_shares`` has a class off the mask that is not
zero.

**The rungs** (:data:`LOW_STORAGE_RUNGS`): the schedule's first step (``one_step``),
all its steps (``steps``) and the complete run (``run``) with the crystal route's
default statistics (``solprop.stats.default_spec("crystal")``, :func:`run_statistics`)
at five saved planes, each an edge of the schedule (:data:`RUN_EDGES`, then the
request's last plane).

**The bounds** are the Runge-Kutta rows' rounding budgets with the low-storage
march's four evaluations a step in place of seven (:func:`low_storage_bound`): a
rounding bound, not a truncation tolerance, so that a step whose weights or flows
are wrong misses by far more than it. The statistics are compared by
``crystal_remaining_rows.remaining_rule`` under the rung's field bound.
"""

import dataclasses
import functools
from collections.abc import Callable
from functools import partial

import numpy as np

from backends import crystal_remaining_rows, crystal_rows
from backends import crystal_statistics_rows as statistics_rows
from backends.crystal_cases import LENGTH, CrystalVariant, make_crystal_simulation
from bounds import device_backend
from parity_ladder import Built, Row, Statistic
from solprop.backends.session import ExecutionOptions
from solprop.stats import StatsSpec, default_spec
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.schedule import FixedSchedule
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalKind
from solprop.translate.run_request import RunRequest
from solprop.translate.validation import validate_run

LOW_STORAGE_EVALUATIONS = LowStorageRungeKutta().evaluations
"""The source evaluations of one low-storage step: four."""

LOW_STORAGE_RUNGS = ("one_step", "steps", "run")
"""The rungs every low-storage row runs."""

RUN_EDGES = (1, 2, 4, 6)
"""The schedule edges, by index, of the run rung's first four saved planes; the fifth
is the request's last plane, the schedule's end. Index 4 is where
:func:`two_run_schedule`'s second run begins."""

PROPAGATOR_MODES = ("auto", "tabulate", "recompute")
"""The propagator modes a low-storage row may be built under; ``"auto"`` by default,
which tabulates on the crystal's constant operator."""

TWO_RUNS = (4, 4)
"""The steps of each of :func:`two_run_schedule`'s runs, ``h`` and then ``h / 2``."""


def low_storage_bound(steps: int, built: Built) -> float:
    """Return a field's bound after `steps` low-storage steps.

    ``crystal_rows.field_bound`` with :data:`LOW_STORAGE_EVALUATIONS` a step: the same
    budget per evaluation, the in-stage absorber's and the split's included.
    """
    return crystal_rows.field_bound(steps, built, LOW_STORAGE_EVALUATIONS)


def two_run_schedule(built: Built) -> FixedSchedule:
    """Return the schedule of two runs over the built row's length, m.

    :data:`TWO_RUNS` steps of ``h``, then as many of ``h / 2``, over the problem's span
    ``L`` from the launch to the request's last plane: ``h = L / 6``. The flow table
    is keyed on each run's mean step (``solprop.backends.low_storage.table_steps``),
    so it is built at the first step and again at the change, where the run rung
    saves a plane (:data:`RUN_EDGES`).
    """
    start = float(built.problem.initial.z)
    end = float(built.run_request.stepper.save_planes[-1])
    long, short = TWO_RUNS
    step = (end - start) / (long + 0.5 * short)
    return FixedSchedule(np.array([step] * long + [0.5 * step] * short))


def _two_run_steps() -> tuple[float, ...]:
    """:func:`two_run_schedule`'s steps over the catalogue's length, as a variant's."""
    long, short = TWO_RUNS
    step = LENGTH / (long + 0.5 * short)
    return tuple([step] * long + [0.5 * step] * short)


def run_planes(built: Built) -> tuple[float, ...]:
    """Return the run rung's five saved planes, m: :data:`RUN_EDGES`, then the end."""
    stepper = built.run_request.stepper
    return _planes(stepper.schedule, float(stepper.save_planes[-1]))


def _planes(schedule: FixedSchedule | None, end: float) -> tuple[float, ...]:
    """Return :data:`RUN_EDGES`' edges of `schedule` and then `end`, m."""
    assert schedule is not None, "a low-storage row replays a schedule"
    edges = np.asarray(schedule.edges)
    return (*(float(edges[index]) for index in RUN_EDGES), end)


def run_statistics(case: CrystalVariant) -> StatsSpec:
    """Return the statistics a row's request asks for: the crystal route's defaults.

    But for ``mask_shares`` on the cutoff configuration, whose crystal has no
    nonlinearity: its polarisation is zero, so are the four class sums the shares
    divide, and the rule's bound has no part on the mask to hold
    (``crystal_remaining_rows.mask_bounds`` refuses it). The off-mask statistics
    row carries the share instead (:func:`low_storage_statistics_rows`).
    """
    names = default_spec("crystal").names
    if case.cutoff:
        names = tuple(name for name in names if name != "mask_shares")
    return StatsSpec(names=names)


def low_storage_request(
    built: Built, *, propagator_mode: str = "auto", stats: StatsSpec | None = None
) -> RunRequest:
    """Return the built row's request under the low-storage march.

    Its integrator ``LowStorageRungeKutta()`` (``crystal_rows.built`` takes a tableau
    alone, so the method is replaced here), `propagator_mode` (one of
    :data:`PROPAGATOR_MODES`), its save planes :func:`run_planes`, its statistics
    `stats` or its own, its monitor kept; validated against the problem. Any
    assembled ``Built``: a driver's row runs its simulation's own settings, so it is
    built by :func:`low_storage_driver_built` instead.
    """
    assert propagator_mode in PROPAGATOR_MODES, propagator_mode
    request = built.run_request
    stepper = dataclasses.replace(
        request.stepper,
        integrator=LowStorageRungeKutta(),
        propagator_mode=propagator_mode,
        save_planes=np.asarray(run_planes(built), dtype=np.float64),
    )
    request = request.with_stepper(stepper)
    if stats is not None:
        request = request.for_run(stats=stats, monitor=request.boundary.monitor)
    validate_run(built.problem, request)
    return request


def low_storage_of(
    built: Built, *, propagator_mode: str = "auto", stats: StatsSpec | None = None
) -> Built:
    """Return an assembled ``Built`` under :func:`low_storage_request`'s request.

    Its problem, grid, node chunks and mode set kept; a fresh ``Built`` (no readings).
    """
    assert built.simulation is None, (
        "a driver's row runs its simulation's settings: low_storage_driver_built"
    )
    request = low_storage_request(built, propagator_mode=propagator_mode, stats=stats)
    return Built(
        built.problem, request, built.grid, options=built.options, modes=built.modes
    )


def low_storage_built(case: CrystalVariant, propagator_mode: str = "auto") -> Built:
    """Return a variant's row under the low-storage march.

    ``crystal_rows.built``'s problem, grid and node chunks, under
    :func:`low_storage_request` with `propagator_mode` and :func:`run_statistics`.
    """
    return low_storage_of(
        crystal_rows.built(case),
        propagator_mode=propagator_mode,
        stats=run_statistics(case),
    )


def low_storage_driver_built(
    case: CrystalVariant, propagator_mode: str = "auto"
) -> Built:
    """Return a variant's run built through the driver, under the low-storage march.

    ``crystal_statistics_rows.driver_built``'s run on a fresh
    ``Simulation.from_crystal`` (``make_crystal_simulation``; a translated one takes
    no new settings) whose settings name ``LowStorageRungeKutta()``,
    `propagator_mode` and :func:`run_planes`' five planes, before it translates; its
    request with the driver's own monitor when the variant asks one, the variant's
    node chunk (seven unless it states one). Its ``run`` rung runs the simulation.
    """
    assert propagator_mode in PROPAGATOR_MODES, propagator_mode
    simulation = make_crystal_simulation(case)
    settings = simulation.settings
    planes = _planes(settings.schedule, float(np.asarray(settings.save_planes)[-1]))
    simulation.settings = dataclasses.replace(
        settings,
        integrator=LowStorageRungeKutta(),
        propagator_mode=propagator_mode,
        save_planes=np.asarray(planes, dtype=np.float64),
    )
    request = simulation.run_request()
    if case.monitor:
        request = request.for_run(monitor=simulation._boundary_monitor())
    chunk = case.node_chunk or crystal_rows.NODE_CHUNK
    problem = simulation.translate()
    validate_run(problem, request)
    return Built(
        problem,
        request,
        simulation.grid,
        options=None
        if case.kind == "plane_wave"
        else ExecutionOptions(node_chunk=chunk),
        simulation=simulation,
    )


def case_premises(case: CrystalVariant) -> Callable[[Built], bool]:
    """Return the Runge-Kutta rows' predicate of a variant's features.

    ``crystal_rows.premises``, or ``crystal_rows.absorber_premises`` for a variant
    with an absorber or the cutoff configuration.
    """
    return (
        crystal_rows.absorber_premises(case)
        if case.absorbing
        else crystal_rows.premises(case)
    )


def low_storage_premises(
    earlier: Callable[[Built], bool],
    names: tuple[str, ...],
    *,
    propagator_mode: str = "auto",
    two_runs: bool = False,
) -> Callable[[Built], bool]:
    """Return the predicate that the built row has what it claims, marched low.

    `earlier` (the Runge-Kutta row's predicate of its features), and: the
    integrator ``LowStorageRungeKutta()``, `propagator_mode`, the five saved planes
    on the schedule's edges, the statistics `names`; the schedule
    :func:`two_run_schedule` with `two_runs`, else one of uniform steps.
    """

    def holds(row: Built) -> bool:
        stepper = row.run_request.stepper
        schedule = stepper.schedule
        planes = np.asarray(stepper.save_planes)
        checks = [
            earlier(row),
            stepper.integrator == LowStorageRungeKutta(),
            stepper.propagator_mode == propagator_mode,
            schedule is not None,
            planes.size == len(RUN_EDGES) + 1,
            tuple(planes) == run_planes(row),
            row.run_request.observation.stats.names == names,
        ]
        if schedule is not None:
            steps = np.asarray(schedule.steps)
            if two_runs:
                checks.append(np.array_equal(steps, two_run_schedule(row).steps))
            else:
                checks.append(np.ptp(steps) <= 1e-12 * float(steps.max()))
        return all(checks)

    holds.__name__ = "the low-storage row's premises hold"
    return holds


def low_storage_rule(built: Built, name: str, field_bound: float) -> Statistic:
    """Return a statistic's bound under a rung's field bound, compared absolutely.

    ``crystal_remaining_rows.remaining_rule``: ``peak_power_total`` and
    ``mask_shares`` by its own forms, every other default statistic by
    ``crystal_statistics_rows.statistic_rule``.
    """
    return crystal_remaining_rows.remaining_rule(built, name, field_bound)


BOUND_NOTE = (
    "The Runge-Kutta rows' rounding budget (crystal_rows.field_bound) with four "
    "evaluations a step in place of seven: 32 eps per FFT level and gamma(40) per "
    "evaluation, the in-stage absorber's chain per evaluation and the split's per "
    "step, added. A rounding bound, not a truncation tolerance. The statistics of "
    "the run rung (the crystal route's default ones at five planes) by "
    "crystal_remaining_rows.remaining_rule under that bound."
)

KIND_NAMES = crystal_rows.KIND_NAMES
"""Each kind's name in a row id."""


def low_storage_row(
    case: CrystalVariant,
    *,
    name: str,
    response: str,
    features: str,
    why: str,
    switch_off: Callable[[PropagationProblem], PropagationProblem],
    medium: bool = False,
    two_runs: bool = False,
    build: Callable[[], Built] | None = None,
    earlier: Callable[[Built], bool] | None = None,
    names: tuple[str, ...] | None = None,
    unguarded: dict[str, str] | None = None,
) -> Row:
    """Return a low-storage row: each rung at :func:`low_storage_bound`.

    ``one_step`` at one step, ``steps`` and ``run`` at the schedule's. Built by
    :func:`low_storage_built` of `case` unless `build` is given, with `earlier`
    (default :func:`case_premises`) and the statistics `names` (default
    :func:`run_statistics`) in its premises.
    """
    steps = len(case.step_lengths)
    counts = {"one_step": 1, "steps": steps, "run": steps}
    earlier = case_premises(case) if earlier is None else earlier
    names = run_statistics(case).names if names is None else names
    return Row(
        id=f"crystal low-storage {name}",
        why=why,
        axes={
            "route": f"crystal {case.kind}",
            "stepper": "low-storage rk4ip",
            "response": response,
            "features": features,
        },
        build=partial(low_storage_built, case) if build is None else build,
        rungs={
            rung: partial(low_storage_bound, counts[rung]) for rung in LOW_STORAGE_RUNGS
        },
        switch_off=switch_off,
        bound_note=BOUND_NOTE,
        expect={"": low_storage_premises(earlier, names, two_runs=two_runs)},
        unguarded={} if unguarded is None else unguarded,
        metric="peak",
        medium=medium,
        every_statistic=low_storage_rule,
    )


def _kind_rows(kind: CrystalKind, oversampling: int) -> list[Row]:
    """Return a kind's rows at one oversampling: none, in-stage, split, collar."""
    label = f"{KIND_NAMES[kind]} n_to/n_t {oversampling}"
    ratio = f"n_to/n_t = {oversampling}"
    medium = kind == "cartesian"
    plane_wave = kind == "plane_wave"
    chunked = "" if plane_wave else ", tilted beam, node chunk 7 with a remainder"
    found = [
        low_storage_row(
            crystal_rows.variant(kind, "chi2+kerr", oversampling=oversampling),
            name=f"{label} chi2+kerr",
            response="chi2+kerr",
            features=f"{ratio}, phased branches{chunked}",
            why=f"On the crystal {KIND_NAMES[kind]} the low-storage march of the "
            "chi(2) and Kerr terms is the reference's: one step, the schedule and "
            "the run with its statistics.",
            switch_off=crystal_rows.without_quadratic,
            medium=medium,
        ),
        low_storage_row(
            crystal_rows.temporal_variant(kind, oversampling=oversampling),
            name=f"{label} temporal in-stage",
            response="chi2+kerr",
            features=f"{ratio}, temporal absorber in-stage, pulse on the ramp{chunked}",
            why=f"On the crystal {KIND_NAMES[kind]} the temporal absorber acts in "
            "each of the low-storage march's four evaluations as the reference's "
            "does.",
            switch_off=crystal_rows.without_absorber,
            medium=medium,
        ),
        low_storage_row(
            crystal_rows.temporal_variant(
                kind, oversampling=oversampling, scheme="split_step"
            ),
            name=f"{label} temporal split",
            response="chi2+kerr",
            features=f"{ratio}, temporal absorber split, pulse on the ramp{chunked}",
            why=f"On the crystal {KIND_NAMES[kind]} the split temporal absorber acts "
            "on the low-storage march's accepted state as the reference's does.",
            switch_off=crystal_rows.without_absorber,
            medium=medium,
        ),
    ]
    if not plane_wave:
        # The collar's plane is the catalogue's 20 x 22 collar plane, not 9 x 12.
        collar = "cartesian 20x22" if kind == "cartesian" else KIND_NAMES[kind]
        found.append(
            low_storage_row(
                crystal_rows.collar_variant(kind, oversampling=oversampling),
                name=f"{collar} n_to/n_t {oversampling} collar",
                response="chi2+kerr",
                features=f"{ratio}, node collar in-stage, node chunk 7, a remainder",
                why=f"On the crystal {collar} the designed node collar acts "
                "in each of the low-storage march's four evaluations as the "
                "reference's does.",
                switch_off=crystal_rows.without_absorber,
                medium=medium,
            )
        )
    return found


@functools.cache
def low_storage_rows() -> tuple[Row, ...]:
    """Return every low-storage row."""
    found: list[Row] = []
    for oversampling in (2, 4):
        for kind in ("plane_wave", "line", "cartesian"):
            found += _kind_rows(kind, oversampling)
    found += [
        low_storage_row(
            crystal_rows.collar_variant(
                "line",
                absorber="temporal",
                delay=crystal_rows.TEMPORAL_DELAY,
                scheme="split_step",
            ),
            name="line n_to/n_t 2 collar + temporal split",
            response="chi2+kerr",
            features="node collar in-stage and temporal absorber split",
            why="On the crystal line the node collar stays in the low-storage march's "
            "evaluations beside the split temporal absorber, as the reference's does.",
            switch_off=crystal_rows.without_absorber,
        ),
        low_storage_row(
            crystal_rows.variant("line", "chi2", loss=crystal_rows.LOSS),
            name="line n_to/n_t 2 chi2 Re D",
            response="chi2",
            features="n_to/n_t = 2, phased branches, tilted beam, node chunk 7 with a "
            "remainder, Re D up to 1000 1/m",
            why="On the crystal line the low-storage march's flows of an operator "
            "that decays as well as turns are the reference's exp(+h D / 2).",
            switch_off=crystal_rows.without_quadratic,
        ),
        low_storage_row(
            dataclasses.replace(
                crystal_rows.variant("line", "chi2+kerr"), schedule=_two_run_steps()
            ),
            name="line n_to/n_t 2 chi2+kerr two runs",
            response="chi2+kerr",
            features="n_to/n_t = 2, phased branches, tilted beam, a schedule of two "
            "runs (h, then h / 2) with a saved plane at the change",
            why="On the crystal line the low-storage march's flow table follows the "
            "schedule's step from one run to the next as the reference's does.",
            switch_off=crystal_rows.without_quadratic,
            two_runs=True,
        ),
        low_storage_row(
            crystal_rows.cutoff_variant(
                "line", absorber="temporal", scheme="split_step"
            ),
            name="cutoff line temporal split",
            response="none",
            features="temporal absorber split, in-band samples off the mask, "
            f"{crystal_rows.CUTOFF_STEPS} steps",
            why="On the crystal cutoff line the mask after the split removes, under "
            "the low-storage march, what the reference's removes.",
            switch_off=crystal_rows.without_absorber,
            medium=True,
        ),
    ]
    return tuple(found)


DRIVER_LINE = "crystal line driver statistics"
"""The Runge-Kutta row whose eleven statistics the first twin asks."""

DRIVER_REMAINING = "crystal line driver remaining statistics"
"""The Runge-Kutta row whose nine statistics the second twin asks."""

OFF_MASK = "crystal off-mask line mask statistics"
"""The Runge-Kutta row whose launch puts a share of the polarisation off the mask."""


def _runge_kutta_rows() -> dict[str, Row]:
    """Return the Runge-Kutta statistics rows the twins are of, by id."""
    return {
        row.id: row
        for row in (
            *statistics_rows.statistics_rows(),
            *crystal_remaining_rows.remaining_rows(),
        )
        if row.id in {DRIVER_LINE, DRIVER_REMAINING, OFF_MASK}
    }


def _driver_case(row: Row) -> CrystalVariant:
    """Return the variant a driver's statistics row builds, named or not."""
    build = row.build
    assert isinstance(build, partial)
    if build.func is crystal_remaining_rows.named:
        build = build.args[0]
        assert isinstance(build, partial)
    assert build.func is statistics_rows.driver_built
    case = build.args[0]
    assert isinstance(case, CrystalVariant)
    return case


def off_mask_built(propagator_mode: str = "auto") -> Built:
    """Return the off-mask line (``crystal_remaining_rows.off_mask_built``), marched
    low: its white launch, its eight steps and its statistics, ``energy`` and
    ``mask_shares``."""
    return low_storage_of(
        crystal_remaining_rows.off_mask_built(), propagator_mode=propagator_mode
    )


@functools.cache
def low_storage_statistics_rows() -> tuple[Row, ...]:
    """Return the low-storage twins of three Runge-Kutta statistics rows.

    The line's two rows built through the driver, which ask eleven and nine
    statistics (all twenty between them) and run through the driver at the ``run``
    rung, unguarded there for the Runge-Kutta rows' reason; and the off-mask line.
    Each keeps its Runge-Kutta row's switch-off and predicate of its features.
    """
    found = _runge_kutta_rows()
    twins: list[Row] = []
    for row_id, name in (
        (DRIVER_LINE, "line driver statistics"),
        (DRIVER_REMAINING, "line driver remaining statistics"),
    ):
        row = found[row_id]
        case = _driver_case(row)
        twin_id = f"crystal low-storage {name}"
        twins.append(
            low_storage_row(
                case,
                name=name,
                response="chi2+kerr",
                features=row.axes["features"],
                why=f"{row.why[:-1]}, under the low-storage march.",
                switch_off=row.switch_off,
                medium=True,
                build=partial(
                    crystal_remaining_rows.named,
                    partial(low_storage_driver_built, case),
                    twin_id,
                ),
                earlier=case_premises(case),
                names=case.stats,
                unguarded={"run": statistics_rows.DRIVER_UNGUARDED},
            )
        )
    row = found[OFF_MASK]
    twin_id = "crystal low-storage off-mask line mask statistics"
    twins.append(
        Row(
            id=twin_id,
            why="On the crystal off-mask line the mask diagnostic's off-mask class "
            "is the reference's under the low-storage march.",
            axes=dict(row.axes) | {"stepper": "low-storage rk4ip"},
            build=partial(crystal_remaining_rows.named, off_mask_built, twin_id),
            rungs={
                rung: partial(low_storage_bound, 1 if rung == "one_step" else 8)
                for rung in LOW_STORAGE_RUNGS
            },
            switch_off=row.switch_off,
            bound_note=BOUND_NOTE,
            expect={
                "": low_storage_premises(
                    crystal_remaining_rows.off_mask_premises,
                    crystal_remaining_rows.OFF_MASK_STATISTICS,
                )
            },
            metric="peak",
            medium=True,
            every_statistic=low_storage_rule,
        )
    )
    return tuple(twins)


def every_low_storage_row() -> tuple[Row, ...]:
    """Return :func:`low_storage_rows` and :func:`low_storage_statistics_rows`."""
    return (*low_storage_rows(), *low_storage_statistics_rows())


def case_of_twin(row: Row) -> CrystalVariant:
    """Return the variant a driver twin builds (:func:`low_storage_driver_built`)."""
    build = row.build
    assert isinstance(build, partial) and build.func is crystal_remaining_rows.named
    inner = build.args[0]
    assert isinstance(inner, partial) and inner.func is low_storage_driver_built
    case = inner.args[0]
    assert isinstance(case, CrystalVariant)
    return case


def case_of(row: Row) -> CrystalVariant:
    """Return the variant a low-storage row builds (:func:`low_storage_built` of it)."""
    build = row.build
    assert isinstance(build, partial) and build.func is low_storage_built
    case = build.args[0]
    assert isinstance(case, CrystalVariant)
    return case


# --- the native half ------------------------------------------------------------------


def auto_resolved() -> str:
    """Return the propagator mode native's ``"auto"`` resolves to on the crystal route.

    ``"tabulate"`` on a host build, where the constant operator's flow is one volume
    reused while the step holds; ``"recompute"`` on a device build, which forms its
    flows per element (``solprop_native._load.propagator_mode``).
    """
    return "recompute" if device_backend("native") != "none" else "tabulate"


def resolved_by_the_build(mode: str) -> bool:
    """Whether `mode` is the one ``"auto"`` resolves to on the build under test."""
    return mode == auto_resolved()


LOW_STORAGE_METADATA = {
    "synthesis_provider": "kokkos-fft",
    "projection_provider": "kokkos-fft",
    "propagator_mode": resolved_by_the_build,
}
"""What the native backend's ``metadata()`` reports on a driver twin (``Row.metadata``):
the crystal route's transverse transforms are Kokkos-FFT plans, as on the
Runge-Kutta rows, and the propagator mode is what ``"auto"`` resolves to on the build
under test (:func:`auto_resolved`). Native reports no ``rk_march`` under this march:
that key names the embedded pair's native march (asserted apart, since a row's
metadata names only the keys it expects)."""


DRIVER_TWINS = (
    "crystal low-storage line driver statistics",
    "crystal low-storage line driver remaining statistics",
)
"""The ids of the twins built through the driver."""


def native_rows() -> tuple[Row, ...]:
    """Return :func:`every_low_storage_row`, the driver twins with their native
    :data:`LOW_STORAGE_METADATA`; an assembled row's metadata is none, as in the
    Runge-Kutta catalogue."""
    return tuple(
        dataclasses.replace(row, metadata=LOW_STORAGE_METADATA)
        if row.id in DRIVER_TWINS
        else row
        for row in every_low_storage_row()
    )


NAMED_MODES = ("tabulate", "recompute")
"""The propagator modes a row is also run under by name, beside ``"auto"``."""


def under(row: Row, mode: str) -> Row:
    """Return a row of :func:`low_storage_rows` under the propagator mode `mode`.

    Its ``one_step`` and ``steps`` rungs at their bounds, its premises with `mode`,
    and native's metadata naming `mode`, which a named mode is on every build: on a
    device build ``"tabulate"`` holds the table that ``"auto"`` resolves away there,
    and on a host ``"recompute"`` forms the flows that ``"auto"`` tabulates. Its id is
    the row's with the mode after it.
    """
    assert mode in NAMED_MODES, mode
    case = case_of(row)
    names = run_statistics(case).names
    return dataclasses.replace(
        row,
        id=f"{row.id} {mode}",
        build=partial(low_storage_built, case, mode),
        rungs={rung: row.rungs[rung] for rung in ("one_step", "steps")},
        expect={
            "": low_storage_premises(
                case_premises(case),
                names,
                propagator_mode=mode,
                two_runs=case.schedule is not None,
            )
        },
        metadata={"propagator_mode": mode},
        medium=case.kind == "cartesian" or case.cutoff,
    )


def _catalogue_tier(row: Row) -> Row:
    """Return a row of :func:`native_rows` in its catalogue tier.

    Medium as it states, and the line's collar rows medium too: native's complete
    run of an in-stage collar takes over a second there (pytest's durations on a
    laptop, ``docs/dev/testing.md`` section 2).
    """
    build = row.build
    assembled = isinstance(build, partial) and build.func is low_storage_built
    if assembled and case_of(row).collar:
        return dataclasses.replace(row, medium=True)
    return row


@functools.cache
def catalogue_rows() -> tuple[Row, ...]:
    """Return the low-storage rows of the parity catalogue.

    :func:`native_rows` (each row at every rung under ``"auto"``, the twins with
    their native metadata, :func:`_catalogue_tier`), then each of
    :func:`low_storage_rows` under each of :data:`NAMED_MODES` (:func:`under`: one
    step and the schedule, medium on the planes and the cutoff line).
    """
    return (
        *(_catalogue_tier(row) for row in native_rows()),
        *(under(row, mode) for row in low_storage_rows() for mode in NAMED_MODES),
    )
