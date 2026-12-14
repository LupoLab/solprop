# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The parity ladder: a catalogue row on native against ``numpy_ref``, rung by rung.

The data model and the rungs; the rows and the design are in
``tests/capability_routes.py``. Every rung constructs both backends on the row's built
problem and goes through the native binding (the native state's own trial, march and
projections) or the driver, never a Python re-implementation. A comparison is relative
to a finite, non-zero reference, strictly inside a bound the row declares from
``tests/bounds.py`` before the run, in the row's metric: normwise
(``||ours - theirs|| / ||theirs||``) or peak-normalised
(``max |ours - theirs| / max |theirs|``).
"""

import contextlib
import copy
import dataclasses
import inspect
import math
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from typing import Any, Literal, NamedTuple

import numpy as np

from bounds import departure
from builders import launch_derivative, load_reference
from sessions.runs import launch_statistics, native_source, saved, to_planes
from sessions.runs import run as session_run
from sessions.runs import summary as run_summary
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref.passes.stepping import apply_hard_mask
from solprop.backends.session import ExecutionOptions, Start
from solprop.driver import Simulation
from solprop.stats import StatsSpec
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import crystal_tables_of
from solprop.translate.run_request import RunRequest

FIELD_RUNGS = (
    "source",
    "derivative",
    "launch",
    "projected",
    "linear",
    "one_step",
    "steps",
    "run",
    "last_plane",
)
"""The rungs, cheapest first, each a field's but ``launch`` (the launch's statistics); a
row's statistics follow them."""

LINEAR_SCALE = 1e-20
"""Factor on the launch of the ``linear`` rung: its cubic terms are ``1e-40`` of it."""

DETECTION = 1000.0
"""How far above a rung's bound switching the row's term off must move the reference.

A backend that dropped the term then misses by a thousand bounds, and one that got the
term wrong by a tenth of a per cent of itself fails the rung: the guard the optmat
response parity tests held their first stage to, which their rows
(``tests/backends/optmat_rows.py``) now hold at every guarded rung. A rung that cannot
clear it lowers it with a :class:`Detection` that says why, never below
:data:`LEAST_DETECTION`."""

LEAST_DETECTION = 100.0
"""The lowest guard a rung may declare: a term wrong by one per cent still fails it."""


@dataclasses.dataclass(frozen=True)
class Detection:
    """A rung's guard set below :data:`DETECTION`, and why that is still enough.

    ``threshold`` is how many of the rung's bounds the term must move its reference by,
    at least :data:`LEAST_DETECTION`; ``reason`` says what limits it (the measured
    margin and what sets it).
    """

    threshold: float
    reason: str


@dataclasses.dataclass(frozen=True)
class Built:
    """A row's translated problem, its run's request, its grid and execution options.

    ``modes`` and ``simulation`` are the mode set and the driver's run the problem came
    from, when it came from one: a backend takes the mode set and the run's profiles
    (the statistics need them), and the ``run`` rung runs the driver. ``readings``
    holds the reference's measurement of each rung on this build, made once
    (:func:`reference`), so that a bound can read one, and what else a bound measures
    on the reference once, under a key that names no rung; a copy made with
    :func:`dataclasses.replace` starts without them.
    """

    problem: PropagationProblem
    run_request: RunRequest
    grid: Any
    options: ExecutionOptions | None = None
    modes: tuple[Any, ...] | None = None
    simulation: Simulation | None = None
    readings: dict[str, Any] = dataclasses.field(
        default_factory=dict, init=False, repr=False, compare=False
    )


Bound = Callable[[Built], float]
"""A rung's bound from the built row, fixed before native runs.

A bound may read the reference's own measurement of a rung that needs nothing of the
row (``derivative``, ``run``, ``last_plane``) through :func:`reference`: a growth
factor or a rate's sensitivity taken from the reference run, never from the backend
under test."""


@dataclasses.dataclass(frozen=True)
class Statistic:
    """A statistic's bound and how it is compared.

    Relative and peak-normalised by default (NaN where both sides are NaN); ``absolute``
    for a dimensionless diagnostic whose relative change measures nothing;
    ``elementwise`` relative at every element (:func:`elementwise_departure`, what
    ``numpy.allclose`` with ``rtol`` alone holds). ``positive`` also requires the
    reference's value to be positive somewhere, so that the comparison sees something;
    ``nan`` requires it to be NaN everywhere, a statistic that measures nothing on the
    row, which native must report as nothing too (compared peak-normalised, a NaN on
    one side only is an infinite departure).

    ``bounds``, for an ``absolute`` statistic only: one bound per element, in the
    statistic's own shape, each element held to its own (:func:`absolute_departure`);
    ``bound`` is then their largest. ``None``, the default, holds every element to
    ``bound``, as before.
    """

    bound: float
    absolute: bool = False
    elementwise: bool = False
    positive: bool = False
    nan: bool = False
    bounds: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.bounds is None:
            return
        bounds = np.asarray(self.bounds, dtype=float)
        assert self.absolute, "per-element bounds are for an absolute statistic"
        assert bounds.size > 0 and np.all(bounds > 0.0), (
            "a per-element bound is not positive"
        )
        assert np.all(np.isfinite(bounds)), "a per-element bound is not finite"
        assert self.bound == float(np.max(bounds)), (
            "the bound of a statistic with per-element bounds is their largest"
        )


StatisticRule = Callable[[Built, str, float], Statistic]
"""A statistic's bound from the built row, its name and its rung's bound."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class Row:
    """One catalogue row: a problem factory, the claim it holds and its rungs' bounds.

    ``why`` is the physical claim the row holds, in one sentence; every failure quotes
    it. ``bound_note`` explains a bound with a floor, a margin or a choice (what was
    measured against it, and what a wrong backend would miss by). ``rungs`` maps each
    rung of :data:`FIELD_RUNGS` the row runs to its bound; ``statistics`` maps a
    statistic, read at the end of the row's schedule and compared absolutely, to its
    bound. ``switch_off`` returns the problem with the row's term off: the guard that
    the term moves every field rung's reference by more than :data:`DETECTION` bounds,
    or by a rung's own ``detection``. It switches off every response only where the
    problem holds one (:func:`responses_held`), since otherwise any one of them could
    clear the guard for the term the row claims. ``floor`` builds a row whose own native
    disagreement at the same rung is added to the bound (a term beside the row's that
    is known to disagree by more than the row's own budget). ``source_z`` is where the
    source is evaluated, m.
    ``metadata`` is what the native backend's ``metadata()`` must report (a callable
    value is a predicate on it; not read when the class under check is the
    reference); ``expect`` maps a dotted path into the built row
    (``"problem.transform.n_nodes"``; a method is called, ``""`` is the row itself) to
    what it must be; ``quiet`` holds the warning filters the row's run needs.
    ``slow`` puts a row in the slow tier by cost (``docs/dev/testing.md`` section 2):
    why, with its time and what it is, ``"slow by cost (#792): ..."``; a slow row is not
    ``medium``.
    ``unguarded`` names a rung the term does not move far enough to guard, with why the
    rung is kept; it still runs at its bound, and the row's other rungs carry its guard.
    A row guards at least one rung, unless it is ``vacuous``: why a row whose term
    reaches none of its rungs (an old claim the guard found vacuous) is kept, with what
    was measured; its rungs run at their bounds, none guarded. ``metric`` is how every
    field rung and guard compares (``"normwise"`` or ``"peak"``, :data:`METRICS`).
    ``scale`` divides the peak metric's departure by a scale read off the built row
    instead of the reference's own peak, ``max |ours - theirs| / scale(built)``, at
    every field rung and in the guard: a claim stated relative to the launch's peak, as
    the coupled-flow parity bounds are (``tests/backends/flow_rows.py``).
    ``window`` cuts the ``steps`` rung to the schedule's first steps (the whole schedule
    by default). ``every_statistic``
    compares every statistic of the request's own specification at the launch (the
    ``launch`` rung's, one by one), at the end of the ``steps`` rung and of the ``run``
    rung, and at the ``last_plane`` rung's plane, each with the :class:`Statistic` it
    returns.
    ``context`` makes the context the whole check runs in, so that every backend of the
    row, the reference's and the guard's included, is constructed inside it (a coupled
    flow held off its eigenbasis route, ``tests/backends/flow_rows.py``). ``record``
    writes the row's readings into an accuracy record once every rung is inside its
    bound: it takes the test's pytest ``request`` and the readings
    (``tests/spatial_records.py`` and ``docs/dev/accuracy.md``).
    """

    id: str
    why: str
    axes: Mapping[str, str]
    build: Callable[[], Built]
    rungs: Mapping[str, Bound]
    switch_off: Callable[[PropagationProblem], PropagationProblem]
    bound_note: str = ""
    statistics: Mapping[str, Bound] = dataclasses.field(default_factory=dict)
    floor: Callable[[], Built] | None = None
    source_z: float = 0.0
    metadata: Mapping[str, object] = dataclasses.field(default_factory=dict)
    expect: Mapping[str, object] = dataclasses.field(default_factory=dict)
    medium: bool = False
    slow: str = ""
    quiet: tuple[str, ...] = ()
    unguarded: Mapping[str, str] = dataclasses.field(default_factory=dict)
    vacuous: str = ""
    detection: Mapping[str, Detection] = dataclasses.field(default_factory=dict)
    metric: Literal["normwise", "peak"] = "normwise"
    scale: Callable[[Built], float] | None = None
    window: int | None = None
    every_statistic: StatisticRule | None = None
    context: Callable[[], AbstractContextManager[object]] | None = None
    record: Callable[[Any, list["Reading"]], None] | None = None


@dataclasses.dataclass(frozen=True)
class Reading:
    """One rung's or statistic's comparison: what was measured against what bound.

    ``guard`` is how many bounds switching the term off moved the rung's reference
    (``None`` for an unguarded rung or a statistic).
    """

    rung: str
    measured: float
    bound: float
    guard: float | None = None


# --- the rungs ----------------------------------------------------------------------


class Marched(NamedTuple):
    """A march's field (a complete run's: every saved plane's) and its statistics."""

    field: np.ndarray
    statistics: dict[str, np.ndarray]


def _backend(backend_class: type, built: Built, request: RunRequest | None = None):
    """Construct a backend on the built row, its own request by default.

    With the row's mode set and its run's profiles where it has them, as the driver
    constructs one: the statistics read them. On a route that carries crystal tables,
    the backend's crystal statistics are bound with no mask-share warning
    (``bind_crystal_statistics(mask_warning=None)``), as the driver binds them after
    construction, when the backend has the method; nothing is bound on another route.
    Each backend forgets the binding at its own session's close.
    """
    given: dict[str, Any] = {}
    if built.modes is not None:
        given["modes"] = built.modes
    if built.simulation is not None and built.simulation.profiles:
        given["profiles"] = built.simulation.profiles
    backend = backend_class(
        built.problem,
        built.run_request if request is None else request,
        grid=built.grid,
        options=built.options,
        **given,
    )
    bind = getattr(backend, "bind_crystal_statistics", None)
    if bind is not None and crystal_tables_of(built.problem.route) is not None:
        # A test value: the ladder compares statistics; no level is set (SEP 8
        # Appendix E sets none), and a level would add the mask-share pass.
        bind(mask_warning=None)
    return backend


def masked_launch(problem: PropagationProblem) -> np.ndarray:
    """Return the launch hard-masked to the active band, as the native state loads it.

    The reference's lab-frame sample takes its field as given, so a rung that handed it
    the raw launch would compare two inputs on a launch with content outside the band
    (issue #824); the mask is idempotent, so native loads the same field.
    """
    return apply_hard_mask(problem.initial.field0, problem.grids.active_mask)


def source(backend_class: type, built: Built, *, z: float = 0.0) -> np.ndarray:
    """Return one evaluation of the whole stage source at the launch, lab frame, at `z`.

    Native's is its state's zero-length trial (:func:`sessions.runs.native_source`),
    the reference's its lab-frame sample, both of the launch masked to the active band
    (:func:`masked_launch`).
    """
    launch = masked_launch(built.problem)
    backend = _backend(backend_class, built)
    try:
        if backend.name == "native":
            return native_source(backend, launch, z)
        load_reference(backend, launch)
        return np.array(backend.workspace.lab_source(launch, z))
    finally:
        backend.close()


def derivative(backend_class: type, built: Built) -> np.ndarray:
    """Return the first stage's derivative at the launch, ``N(a_0)``.

    The probe of ``tests/backends/test_radial_nonlinear.py``: the reference's own
    nonlinear pass hoisted to the launch (:func:`builders.launch_derivative`), and
    native's state's zero-length trial on its staged rows, whose first stage is the same
    quantity in the interaction picture at its origin. Both sides evaluate the loaded,
    band-masked state, so this is :func:`source`, bit for bit on the reference
    (``tests/backends/test_optmat_cases.py``).
    """
    problem = built.problem
    assert problem.initial.noise0 is None, "the rung's launches carry no noise"
    backend = _backend(backend_class, built)
    try:
        if backend.name == "native":
            return native_source(backend, problem.initial.field0)
        return np.asarray(launch_derivative(backend, problem))
    finally:
        backend.close()


def launch(backend_class: type, built: Built) -> dict[str, np.ndarray]:
    """Return the statistics the session observes at the launch, nothing stepped.

    Those of the request's own specification, by name: the session loads the launch
    and reads them, as a run's first observation does
    (:func:`sessions.runs.launch_statistics`).
    """
    backend = _backend(backend_class, built)
    try:
        return launch_statistics(backend, built.problem, built.run_request)
    finally:
        backend.close()


def projected(backend_class: type, built: Built) -> list[np.ndarray | None]:
    """Return one evaluation's projected polarisation spectra, both rules, unnormalised.

    Native keeps its last evaluation's spectra, the embedded rule finished when read;
    the reference keeps its projections in time, whose transforms these are.
    """
    problem = built.problem
    backend = _backend(backend_class, built)
    try:
        if backend.name == "native":
            native_source(backend, problem.initial.field0)
            native = backend._workspace
            from solprop_native._core import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
                _testing,
            )

            return [
                np.array(_testing.projected_to_host(native, False)),
                np.array(_testing.projected_to_host(native, True))
                if embedded(problem)
                else None,
            ]
        forward = np.fft.rfft if problem.grid_kind == "field" else np.fft.fft
        # The launch native loads (:func:`masked_launch`).
        launch = masked_launch(problem)
        load_reference(backend, launch)
        backend.workspace.lab_source(launch, 0.0)
        coarse = backend.workspace.stage_source._last_coarse
        return [
            forward(
                np.asarray(backend.workspace.stage_source._last_projected), axis=-1
            ),
            None if coarse is None else forward(np.asarray(coarse), axis=-1),
        ]
    finally:
        backend.close()


def embedded(problem: PropagationProblem) -> bool:
    """Return whether the quadrature has an embedded rule of its own, as packed."""
    transform = problem.transform
    return transform.n_nodes > 1 and not np.array_equal(
        transform.projection, transform.projection_coarse
    )


def first_steps(request: RunRequest, count: int) -> RunRequest:
    """Return the request ending after the first `count` steps of its schedule.

    The schedule is kept whole, since a cut one would miss a hard kink further along
    it; the run observes the `count`-th edge and ends there
    (:func:`sessions.runs.to_planes`).
    """
    schedule = request.stepper.schedule
    assert schedule is not None and 0 < count <= len(schedule.steps)
    return to_planes(request, [float(schedule.edges[count])])


def first_step(request: RunRequest) -> RunRequest:
    """Return the request ending after the first step of its schedule."""
    return first_steps(request, 1)


def _march(
    backend_class: type,
    built: Built,
    request: RunRequest,
    names: tuple[str, ...] | None = (),
    start: Start | None = None,
):
    """Run the session to the request's last plane, observing the statistics `names`.

    ``None`` observes the request's own statistics. Returns the last field, the run's
    summary and the last observation's statistics. The last observation is at the
    plane, or at a schedule's last edge that overshoots it by rounding (:func:`lands`).
    """
    backend = _backend(backend_class, built, request)
    stats = None if names is None else StatsSpec(names=names)
    try:
        # The session owns the backend and closes it, as a service's run does.
        result = session_run(
            backend, built.problem, request.for_run(stats=stats), start, owns=True
        )
    finally:
        backend.close()  # idempotent: for a run that failed to start
    last = result.observations[-1]
    plane = float(request.stepper.save_planes[-1])
    assert lands(last.z, plane), (
        f"{backend.name}'s last observation is at z = {last.z} m, not at the request's "
        f"last plane, {plane} m"
    )
    statistics = {name: np.asarray(value) for name, value in last.stats.items()}
    return result.fields[-1], run_summary(result), statistics


def lands(z: float, plane: float) -> bool:
    """Return whether a run's end at `z` is the plane, exactly or past it by rounding.

    A schedule's accumulated edges can pass a plane by their rounding (ten steps of
    0.1 mm sum to 1.0000000000000002 mm); the run's last step then ends at the edge,
    within relative ``1e-12`` of the plane, as ``sessions.runs.final_field`` accepts.
    """
    return z == plane or (z > plane and math.isclose(z, plane, rel_tol=1e-12))


def one_step(
    backend_class: type, built: Built, start: Start | None = None
) -> np.ndarray:
    """Return the field after the schedule's first step, which must be one step."""
    field, summary, _ = _march(
        backend_class, built, first_step(built.run_request), start=start
    )
    assert summary.n_steps == 1, (
        f"{backend_class.__name__} took {summary.n_steps} steps over the schedule's "
        "first step, not one"
    )
    return field


def linear(backend_class: type, built: Built) -> np.ndarray:
    """Return one step of the launch scaled by :data:`LINEAR_SCALE`.

    Every pass of the step runs, and the cubic and delayed terms are ``1e-40`` of the
    linear one: what the rung compares is the linear operator.
    """
    problem = built.problem
    launch = problem.initial.field0 * LINEAR_SCALE
    return one_step(
        backend_class, built, Start(field=launch, z=float(problem.initial.z))
    )


def steps(
    backend_class: type,
    built: Built,
    names: tuple[str, ...] | None = (),
    window: int | None = None,
) -> Marched:
    """Return the field after the schedule, every step taken, and its statistics.

    `window` ends the march after the schedule's first steps; the statistics `names`
    (``None``: the request's own) are read at its end, from the same run. Without one,
    the request's last plane is the schedule's end: its last edge, or the plane that
    edge lands on when the accumulated edges overshoot it by their rounding, as the
    driver lands a step (``FixedSchedule.uniform``), relative ``1e-12``.
    """
    schedule = built.run_request.stepper.schedule
    assert schedule is not None, "the row's request has no fixed schedule to march"
    if window is None:
        request, count = built.run_request, len(schedule.steps)
        plane, end = float(request.stepper.save_planes[-1]), float(schedule.edges[-1])
        assert lands(end, plane), "the request's last plane is not the schedule's end"

    else:
        request, count = first_steps(built.run_request, window), window
    field, summary, statistics = _march(backend_class, built, request, names)
    assert summary.n_steps == count, (
        f"{backend_class.__name__} took {summary.n_steps} steps of the "
        f"{count} it marches"
    )
    return Marched(field, statistics)


def run(backend_class: Any, built: Built) -> Marched:
    """Return the complete run's saved fields and statistics, every step taken.

    A driver's row runs :meth:`solprop.driver.Simulation.run` through the output
    layer: the saved planes in the optics convention, the per-plane statistics and the
    periodic rows (``rows/<name>``), on the row's problem -- the simulation's own
    translation unless the row's term was switched off. An assembled row runs at the
    seam, through the backend's session.
    """
    if built.simulation is None:
        schedule = built.run_request.stepper.schedule
        assert schedule is not None, "the row's request has no fixed schedule to run"
        backend = _backend(backend_class, built)
        try:
            # The session owns the backend and closes it, as a service's run does.
            result = session_run(backend, built.problem, built.run_request, owns=True)
        finally:
            backend.close()  # idempotent: for a run that failed to start
        planes = saved(result)
        field = np.array([state for _, state in planes])
        statistics = {
            name: np.array([np.asarray(event.stats[name]) for event, _ in planes])
            for name in planes[-1][0].stats
        }
        accepted = run_summary(result).n_steps
        assert accepted == len(schedule.steps), (
            f"{backend_class.name}'s complete run accepted {accepted} steps of the "
            f"schedule's {len(schedule.steps)}"
        )
        return Marched(field, statistics)
    handler = _driver_run(backend_class, built)
    field = handler.fields("optics")
    statistics = {
        name: np.asarray(handler[f"stats/{name}"]) for name in handler.stat_names
    } | {
        f"rows/{name}": np.asarray(handler[f"step_stats/{name}"])
        for name in handler.step_stat_names
    }
    return Marched(field, statistics)


def _driver_run(backend_class: Any, built: Built) -> Any:
    """Run a driver's row through :meth:`solprop.driver.Simulation.run`; its output.

    On the row's problem -- the simulation's own translation unless the row's term was
    switched off -- with every step of its schedule accepted.
    """
    schedule = built.run_request.stepper.schedule
    assert schedule is not None, "the row's request has no fixed schedule to run"
    assert built.simulation is not None, "the row was not built from a driver's run"
    # A shallow copy whose settings name the backend and whose translation is the
    # row's, so the translation is shared and a switched-off problem runs too.
    simulation = copy.copy(built.simulation)
    simulation.settings = dataclasses.replace(
        simulation.settings, backend=backend_class.name
    )
    simulation._problem = built.problem
    handler = simulation.run(progress="none")
    accepted = int(np.count_nonzero(handler["step_history/accepted"]))
    assert accepted == len(schedule.steps), (
        f"{backend_class.name}'s complete run accepted {accepted} steps of the "
        f"schedule's {len(schedule.steps)}"
    )
    return handler


def last_plane(backend_class: Any, built: Built) -> Marched:
    """Return the driver's stored last plane: its field and its statistics.

    A driver's row runs :meth:`solprop.driver.Simulation.run` through the output layer
    (:func:`run`'s run) and reads its last saved plane back as the output gives it,
    ``MemoryOutput.planes()[-1]``: the field in the internal convention, which is
    ``fields("fft")[-1]``, and that plane's statistics. The plane is compared in its
    own norm or peak, where the ``run`` rung measures every saved plane together.
    """
    plane = _driver_run(backend_class, built).planes()[-1]
    assert plane.field is not None, "the last saved plane kept no field"
    statistics = {name: np.asarray(value) for name, value in plane.stats.items()}
    return Marched(np.asarray(plane.field), statistics)


RUNGS: dict[str, Callable[[type, Built, Any], Any]] = {
    "source": lambda backend_class, built, row: source(
        backend_class, built, z=row.source_z
    ),
    "derivative": lambda backend_class, built, row: derivative(backend_class, built),
    "launch": lambda backend_class, built, row: launch(backend_class, built),
    "projected": lambda backend_class, built, row: projected(backend_class, built),
    "linear": lambda backend_class, built, row: linear(backend_class, built),
    "one_step": lambda backend_class, built, row: one_step(backend_class, built),
    "steps": lambda backend_class, built, row: steps(
        backend_class,
        built,
        None if row.every_statistic is not None else tuple(row.statistics),
        row.window,
    ),
    "run": lambda backend_class, built, row: run(backend_class, built),
    "last_plane": lambda backend_class, built, row: last_plane(backend_class, built),
}
"""Each field rung's measurement, by name."""

ROW_FREE_RUNGS = frozenset(
    {"derivative", "launch", "projected", "linear", "one_step", "run", "last_plane"}
)
"""The rungs a bound may read the reference's measurement of (:func:`reference`)."""


def reference(built: Built, rung: str, row: Row | None = None) -> Any:
    """Return the reference's measurement of a rung on the built row, made once.

    A bound reads one without the row, of a rung in :data:`ROW_FREE_RUNGS`; the check
    passes its row, and both read the same measurement.
    """
    if rung not in built.readings:
        assert row is not None or rung in ROW_FREE_RUNGS, (
            f"the {rung} rung reads the row: a bound cannot read it"
        )
        built.readings[rung] = RUNGS[rung](NumpyRefBackend, built, row)
    return built.readings[rung]


# --- the comparison -------------------------------------------------------------------


def _pairs(ours, theirs) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the arrays a rung compares, the same ones present on both sides."""
    if isinstance(theirs, Mapping):
        assert set(ours) == set(theirs), (
            f"native reads {sorted(ours)}, the reference {sorted(theirs)}"
        )
        return [(np.asarray(ours[name]), np.asarray(theirs[name])) for name in theirs]
    if not isinstance(theirs, list):
        return [(np.asarray(ours), np.asarray(theirs))]
    assert [one is None for one in ours] == [one is None for one in theirs], (
        "native and the reference hold different quadrature rules (None: no rule): "
        f"{[one is None for one in ours]} against {[one is None for one in theirs]}"
    )
    return [
        (np.asarray(a), np.asarray(b))
        for a, b in zip(ours, theirs, strict=True)
        if b is not None
    ]


def peak_departure(got, expected) -> float:
    """Return ``max |got - expected| / max |expected|``, NaN where both are NaN.

    A NaN on one side only is an infinite departure; against a zero reference, zero
    when the other side is zero too.
    """
    got, expected = np.asarray(got), np.asarray(expected)
    if np.any(np.isnan(got) != np.isnan(expected)):
        return math.inf
    missing = np.isnan(expected)
    scale = float(np.max(np.abs(np.where(missing, 0.0, expected)), initial=0.0))
    if scale == 0.0:
        return 0.0 if np.all(np.where(missing, 0.0, got) == 0.0) else math.inf
    return float(np.max(np.abs(np.where(missing, 0.0, got - expected))) / scale)


def absolute_departure(got, expected, bounds=None) -> float:
    """Return ``max |got - expected|`` over the elements, an element NaN on both sides
    counting as none.

    A NaN on one side only is an infinite departure; an element NaN on both sides is
    none (a width the profile defines on neither side). Anything else as the plain
    difference: an infinity against itself is still NaN, a failure. With per-element
    `bounds` (:attr:`Statistic.bounds`), each element's departure is scaled by the
    largest bound over its own, ``max_i |d_i| max(b) / b_i``, so that the result is
    under the largest bound exactly when every element is under its own; `got` and
    `expected` must have one shape, whose trailing axes are `bounds`' (a statistic
    read at several planes stacks them on a leading axis).
    """
    got, expected = np.asarray(got, dtype=float), np.asarray(expected, dtype=float)
    if bounds is not None:
        bounds = np.asarray(bounds, dtype=float)
        assert got.shape == expected.shape, (
            f"a statistic of shape {got.shape} against one of {expected.shape}"
        )
        assert bounds.ndim <= got.ndim and got.shape[got.ndim - bounds.ndim :] == (
            bounds.shape
        ), f"per-element bounds of shape {bounds.shape} for a statistic of {got.shape}"
    missing = np.isnan(expected)
    if np.any(np.isnan(got) != missing):
        return math.inf
    with np.errstate(invalid="ignore"):  # inf - inf is NaN: a failure, read below
        difference = np.abs(
            np.where(missing, 0.0, got) - np.where(missing, 0.0, expected)
        )
    if bounds is not None:
        difference = difference * (float(np.max(bounds)) / bounds)
    return float(np.max(difference))


def elementwise_departure(got, expected) -> float:
    """Return the largest ``|got - expected| / |expected|`` over the elements.

    ``numpy.allclose(got, expected, rtol=r, atol=0)`` is this ``<= r``: a NaN on either
    side is an infinite departure, and so is a non-zero value against a zero reference;
    zero against zero is none.
    """
    got, expected = np.asarray(got, dtype=float), np.asarray(expected, dtype=float)
    if np.any(np.isnan(got)) or np.any(np.isnan(expected)):
        return math.inf
    difference, scale = np.abs(got - expected), np.abs(expected)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(
            scale > 0, difference / scale, np.where(difference == 0, 0.0, math.inf)
        )
    return float(np.max(ratios, initial=0.0))


METRICS: dict[str, Callable[[Any, Any], float]] = {
    "normwise": departure,
    "peak": peak_departure,
}
"""How a row compares its fields: ``||a - b|| / ||b||``, or the peak-normalised
``max |a - b| / max |b|`` of the optmat response parity, whose bounds count roundings
per sample of the peak."""


def disagreement(
    ours, theirs, metric: str = "normwise", scale: float | None = None
) -> float:
    """Return the worst relative departure over a rung's arrays, in `metric`.

    Every array finite, of one size on both sides (a backend may hold a column's
    polarisation axis flattened), and the reference's non-zero, so that a backend
    returning zeros cannot pass. A `scale` replaces the peak metric's denominator
    (:func:`scaled_departure`).
    """
    worst = 0.0
    for got, expected in _pairs(ours, theirs):
        a, b = np.ravel(got), np.ravel(expected)
        assert a.size == b.size, f"native holds {a.size} values, the reference {b.size}"
        assert np.all(np.isfinite(a)), "native's output is not finite"
        assert np.all(np.isfinite(b)), "the reference's output is not finite"
        assert np.linalg.norm(b) > 0, (
            "the reference's output is zero: nothing to compare"
        )
        worst = max(worst, _departure(a, b, metric, scale))
    return worst


def scaled_departure(got, expected, scale: float) -> float:
    """Return ``max |got - expected| / scale``: the peak metric over a given scale."""
    assert scale > 0, f"the scale is {scale}, not positive"
    return float(np.max(np.abs(np.asarray(got) - np.asarray(expected)))) / scale


def _departure(got, expected, metric: str, scale: float | None) -> float:
    """Return one array's departure in `metric`, over `scale` when one is given."""
    if scale is None:
        return METRICS[metric](got, expected)
    return scaled_departure(got, expected, scale)


def _field(measured):
    """Return a rung's field: a march's, or the measurement itself."""
    return measured.field if isinstance(measured, Marched) else measured


def check(native_class: type, row: Row, request: Any = None) -> list[Reading]:
    """Run every rung of a row on native and the reference; assert each in its bound.

    Also asserts the row's expectations, its native metadata and the guard: with the
    row's term switched off -- for a row with a floor, the floor's reference, which
    differs from the row by the term the floor replaces -- each guarded field rung's
    reference moves by more than :data:`DETECTION` times that rung's bound (or the
    rung's own :class:`Detection`). Every failure names the row and quotes its claim
    and bound note; a rung outside its bound gives the measured value, the bound and
    their ratio. A row's ``context`` holds for the whole check. A row that keeps a
    record writes its readings with the test's `request` once they all pass.
    """
    context = contextlib.nullcontext() if row.context is None else row.context()
    try:
        with context:
            readings = _check(native_class, row)
    except AssertionError as error:
        raise AssertionError(_failure(row, str(error))) from error
    if row.record is not None:
        row.record(request, readings)
    return readings


def _failure(row: Row, what: str) -> str:
    """Return a failure's message: the row, its claim and bound note, what failed."""
    lines = [f"row {row.id!r}", f"  claim: {row.why}"]
    if row.bound_note:
        lines.append(f"  bound: {row.bound_note}")
    lines += [f"  failed: {line}" for line in what.splitlines() or ["(no message)"]]
    return "\n".join(lines)


def _check(native_class: type, row: Row) -> list[Reading]:
    """Run :func:`check`'s comparisons; the caller adds the row to a failure."""
    _check_declarations(row)
    built = row.build()
    _matches(
        {path: _resolve(built, path) for path in row.expect}, row.expect, "built row"
    )
    # The expectation is native's: the reference reports none of its keys, and a
    # check of the reference against itself has no native metadata to compare.
    if row.metadata and not issubclass(native_class, NumpyRefBackend):
        backend = _backend(native_class, built)
        try:
            metadata = backend.metadata()
        finally:
            backend.close()
        _matches(metadata, row.metadata, "native metadata")
    floor = None if row.floor is None else row.floor()
    scale = None if row.scale is None else row.scale(built)
    off = dataclasses.replace(built, problem=row.switch_off(built.problem))
    held = responses_held(built.problem)
    assert responses_held(off.problem) or len(held) < 2, (
        f"the guard switches off every response, and the problem holds {held}: any "
        "one of them could satisfy it, so a row switches off the response it claims"
    )
    field_bounds: dict[str, float] = {}
    observed: dict[str, tuple[Mapping[str, Any], Mapping[str, Any]]] = {}
    readings: list[Reading] = []
    failures: list[str] = []
    for rung, bound_of in row.rungs.items():
        bound = bound_of(built)
        assert bound > 0, f"{rung}: the bound is {bound}, not positive"
        ours = RUNGS[rung](native_class, built, row)
        theirs = reference(built, rung, row)
        if isinstance(theirs, Marched):
            observed[rung] = (ours.statistics, theirs.statistics)
        elif rung == "launch":
            observed[rung] = (ours, theirs)
        reference_off = None
        if floor is not None:
            reference_off = _field(reference(floor, rung, row))
            bound += disagreement(
                _field(RUNGS[rung](native_class, floor, row)),
                reference_off,
                row.metric,
                scale,
            )
        field_bounds[rung] = bound
        guard = None
        if not row.vacuous and rung not in row.unguarded:
            if reference_off is None:
                reference_off = _field(reference(off, rung, row))
            guard = _share(reference_off, _field(theirs), row.metric, scale) / bound
            lowered = row.detection.get(rung)
            threshold = DETECTION if lowered is None else lowered.threshold
            if not guard > threshold:
                failures.append(
                    f"{rung} guard: switching the term off moves the reference by "
                    f"{guard:.3g} bounds, not more than {threshold:g}, so a backend "
                    "that dropped the term could pass"
                    + ("" if lowered is None else f" (lowered: {lowered.reason})")
                )
        # a statistic exactly zero at the launch is held by its absolute rule alone
        if (compared := _launch_compared(row, built, rung, (ours, theirs))) is not None:
            measured = disagreement(*compared, row.metric, scale)
            readings.append(Reading(rung, measured, bound, guard))
    readings += _named_statistics(row, built, observed)
    readings += _every_statistic(row, built, observed, field_bounds)
    failures += [
        f"{one.rung}: native departs from the reference by {one.measured:.3e}, "
        f"not inside its bound {one.bound:.3e} ({one.measured / one.bound:.3g} bounds)"
        for one in readings
        if not one.measured < one.bound
    ]
    assert not failures, "\n".join(failures)
    return readings


def _named_statistics(
    row: Row,
    built: Built,
    observed: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> list[Reading]:
    """Compare the row's named statistics at the end of its steps, absolutely."""
    if not row.statistics:
        return []
    ours, theirs = observed["steps"]
    readings = []
    for name, bound_of in row.statistics.items():
        found, expected = float(ours[name]), float(theirs[name])
        assert expected > 0, f"{name}: the reference's statistic is not positive"
        readings.append(Reading(name, abs(found - expected), bound_of(built)))
    return readings


def _launch_compared(
    row: Row, built: Built, rung: str, pair: tuple[Any, Any]
) -> tuple[Any, Any] | None:
    """Return what a rung's field comparison reads: its two fields, as they are, but
    at the ``launch`` rung of a row comparing every statistic.

    There the rung's output is the launch's statistics. One that is exactly zero on
    the reference and whose rule is absolute (an account before any step, a share
    inside its box) is held by that rule alone, :func:`_every_statistic`, against a
    positive bound, so native must still reproduce the zero within it; the field
    comparison, which refuses a zero reference (:func:`disagreement`), leaves it out,
    and ``None`` is returned when nothing is left. Anything else is compared exactly
    as before: a comparison this changes is one that refused the row outright.
    """
    ours, theirs = (_field(one) for one in pair)
    if rung != "launch" or row.every_statistic is None:
        return ours, theirs
    assert isinstance(ours, Mapping) and isinstance(theirs, Mapping)
    held = {
        name
        for name, value in theirs.items()
        if not np.any(np.asarray(value))
        and row.every_statistic(built, name, row.rungs[rung](built)).absolute
    }
    if not held:
        return ours, theirs
    kept = [name for name in theirs if name not in held]
    if not kept:
        return None
    return {name: ours[name] for name in kept}, {name: theirs[name] for name in kept}


def _every_statistic(
    row: Row,
    built: Built,
    observed: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any]]],
    field_bounds: Mapping[str, float],
) -> list[Reading]:
    """Compare every statistic the launch, steps and run rungs read, by its rule."""
    if row.every_statistic is None:
        return []
    readings = []
    for rung, (ours, theirs) in observed.items():
        assert set(ours) == set(theirs), (
            f"{rung}: native reads the statistics {sorted(ours)}, the "
            f"reference {sorted(theirs)}"
        )
        for name, expected in theirs.items():
            rule = row.every_statistic(built, name, field_bounds[rung])
            assert rule.absolute + rule.elementwise + rule.nan <= 1, (
                f"{rung} {name}: a statistic is compared absolutely, elementwise or as "
                "nothing"
            )
            assert not rule.positive or np.max(expected) > 0, (
                f"{rung} {name}: the reference's statistic is nowhere positive, so the "
                "comparison sees nothing"
            )
            assert not rule.nan or np.all(np.isnan(expected)), (
                f"{rung} {name}: the reference's statistic is not NaN everywhere: it "
                "measures something on this row"
            )
            found = ours[name]
            if rule.absolute:
                measured = absolute_departure(found, expected, rule.bounds)
            elif rule.elementwise:
                measured = elementwise_departure(found, expected)
            else:
                measured = peak_departure(found, expected)
            readings.append(Reading(f"{rung} {name}", measured, rule.bound))
    return readings


def responses_held(problem: PropagationProblem) -> tuple[str, ...]:
    """Return the response leaves `problem` compiles, by name, in a fixed order.

    A leaf switched off by zeroing its coefficients is still held; one removed is not.
    """
    responses = problem.responses
    held = {
        "kerr": responses.kerr_coefficients is not None,
        "dispersive kerr": responses.dispersive_kerr is not None,
        "raman": bool(responses.raman_terms),
        "plasma": bool(responses.plasma_channels),
        "envelope plasma": responses.envelope_plasma is not None,
    }
    return tuple(name for name, present in held.items() if present)


def _check_declarations(row: Row) -> None:
    """Assert the row states its claim and declares its guards completely."""
    assert row.why.strip(), "the row states no claim (`why`)"
    assert not (row.slow and row.medium), "a row is in one tier: slow or medium"
    if row.vacuous:
        assert row.vacuous.strip(), "a vacuous row gives no reason"
        assert not row.unguarded and not row.detection, (
            "a vacuous row guards no rung, so it names none unguarded or lowered"
        )
    assert row.vacuous or set(row.unguarded) < set(row.rungs), (
        "a row guards at least one rung (or says why it is `vacuous`), and names as "
        "unguarded only rungs it runs"
    )
    assert all(reason.strip() for reason in row.unguarded.values()), (
        "an unguarded rung gives no reason"
    )
    assert not row.statistics or "steps" in row.rungs, (
        "statistics are read at the end of the steps rung, which the row does not run"
    )
    assert row.every_statistic is None or not row.statistics, (
        "a row compares its named statistics or every statistic, not both"
    )
    assert row.every_statistic is None or {
        "launch",
        "steps",
        "run",
        "last_plane",
    } & set(row.rungs), (
        "every statistic is read at the launch, the end of the steps or run rung or "
        "the last plane, none of which the row runs"
    )
    assert row.window is None or "steps" in row.rungs, (
        "a window cuts the steps rung, which the row does not run"
    )
    assert row.metric in METRICS, f"no metric {row.metric!r}"
    assert row.scale is None or row.metric == "peak", (
        "a scale replaces the peak metric's denominator: the row compares peaks"
    )
    for rung, lowered in row.detection.items():
        assert rung in row.rungs and rung not in row.unguarded, (
            f"{rung}: a lowered guard names a guarded rung the row runs"
        )
        assert LEAST_DETECTION <= lowered.threshold < DETECTION, (
            f"{rung}: a lowered guard of {lowered.threshold:g} bounds is outside "
            f"[{LEAST_DETECTION:g}, {DETECTION:g})"
        )
        assert lowered.reason.strip(), f"{rung}: a lowered guard gives no reason"


def _resolve(built: Built, path: str) -> object:
    """Return the attribute at a dotted path from the built row, a method called."""
    found: Any = built
    for name in filter(None, path.split(".")):
        found = getattr(found, name)
    return found() if inspect.ismethod(found) else found


def _matches(actual: Mapping[str, Any], expected: Mapping[str, Any], what: str) -> None:
    """Assert every key `expected` names: equal, or satisfying it if it is callable."""
    for key, value in expected.items():
        if callable(value):
            assert value(actual[key]), (
                f"{what} {key or '(the row)'}: {actual[key]!r} fails "
                f"{getattr(value, '__name__', value)}"
            )
        else:
            assert actual[key] == value, (
                f"{what} {key}: {actual[key]!r}, expected {value!r}"
            )


def _share(off, on, metric: str, scale: float | None = None) -> float:
    """Return how far the term-off output is from the row's, relative to the row's.

    Over `scale` instead, when the row gives one.
    """
    return max(_departure(a, b, metric, scale) for a, b in _pairs(off, on))
