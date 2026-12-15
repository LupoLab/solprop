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
split after each step; on the line and the plane the designed node collar; the node
collar in-stage beside the split temporal absorber on the line; the line whose
operator has ``Re D`` up to 1000 1/m (:func:`crystal_rows.loss_row`'s variant), where
``exp(+h D / 2)`` and ``exp(-h D / 2)`` differ by more than a conjugate; the line on a
schedule of two runs (:func:`two_run_schedule`), whose flow table is built twice; and
the cutoff line under the split, whose in-band samples off the mask take what the
split moves there, so that a mask left out after the split shows.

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
from backends.crystal_cases import LENGTH, CrystalVariant
from parity_ladder import Built, Row, Statistic
from solprop.stats import StatsSpec, default_spec
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.schedule import FixedSchedule
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalKind
from solprop.translate.validation import validate_run

LOW_STORAGE_EVALUATIONS = LowStorageRungeKutta().evaluations
"""The source evaluations of one low-storage step: four."""

LOW_STORAGE_RUNGS = ("one_step", "steps", "run")
"""The rungs every low-storage row runs."""

RUN_EDGES = (1, 2, 4, 6)
"""The schedule edges, by index, of the run rung's first four saved planes; the fifth
is the request's last plane, the schedule's end. Index 4 is where
:func:`two_run_schedule`'s second run begins."""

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
    request = built.run_request
    schedule = request.stepper.schedule
    assert schedule is not None, "a low-storage row replays a schedule"
    edges = np.asarray(schedule.edges)
    return (
        *(float(edges[index]) for index in RUN_EDGES),
        float(request.stepper.save_planes[-1]),
    )


def run_statistics(case: CrystalVariant) -> StatsSpec:
    """Return the statistics a row's request asks for: the crystal route's defaults.

    But for ``mask_shares`` on the cutoff configuration, whose crystal has no
    nonlinearity: its polarisation, whose classes the shares divide, is zero, so the
    rule's bound has no part on the mask to hold (``crystal_remaining_rows.
    mask_bounds`` refuses it at every state from the 21st step on).
    """
    names = default_spec("crystal").names
    if case.cutoff:
        names = tuple(name for name in names if name != "mask_shares")
    return StatsSpec(names=names)


def low_storage_built(case: CrystalVariant) -> Built:
    """Return a variant's row under the low-storage march.

    ``crystal_rows.built``'s problem, grid and node chunks; its request's integrator
    replaced by ``LowStorageRungeKutta()`` (``crystal_rows.built`` takes a tableau
    alone), its propagators formed as ``"auto"`` resolves them (one table on the
    crystal's constant operator), its save planes :func:`run_planes`, its statistics
    :func:`run_statistics`, validated against the problem.
    """
    built = crystal_rows.built(case)
    request = built.run_request
    planes = run_planes(built)
    stepper = dataclasses.replace(
        request.stepper,
        integrator=LowStorageRungeKutta(),
        save_planes=np.asarray(planes, dtype=np.float64),
    )
    request = request.with_stepper(stepper).for_run(stats=run_statistics(case))
    validate_run(built.problem, request)
    return Built(built.problem, request, built.grid, options=built.options)


def low_storage_premises(
    case: CrystalVariant, *, two_runs: bool = False
) -> Callable[[Built], bool]:
    """Return the predicate that the built row has what its case claims, marched low.

    The Runge-Kutta rows' premises (``crystal_rows.premises``, or
    ``crystal_rows.absorber_premises`` for a variant with an absorber or the cutoff
    configuration), and: the integrator ``LowStorageRungeKutta()``, propagators
    ``"auto"``, the five saved planes on the schedule's edges, the statistics of
    :func:`run_statistics`; the schedule :func:`two_run_schedule` with `two_runs`,
    else one of uniform steps.
    """
    earlier = (
        crystal_rows.absorber_premises(case)
        if case.absorbing
        else crystal_rows.premises(case)
    )

    def holds(row: Built) -> bool:
        stepper = row.run_request.stepper
        schedule = stepper.schedule
        planes = np.asarray(stepper.save_planes)
        checks = [
            earlier(row),
            stepper.integrator == LowStorageRungeKutta(),
            stepper.propagator_mode == "auto",
            schedule is not None,
            planes.size == len(RUN_EDGES) + 1,
            tuple(planes) == run_planes(row),
            row.run_request.observation.stats.names == run_statistics(case).names,
        ]
        if schedule is not None:
            steps = np.asarray(schedule.steps)
            if two_runs:
                checks.append(np.array_equal(steps, two_run_schedule(row).steps))
            else:
                checks.append(np.ptp(steps) <= 1e-12 * float(steps.max()))
        return all(checks)

    holds.__name__ = "the low-storage case's premises hold"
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
) -> Row:
    """Return a low-storage row: each rung at :func:`low_storage_bound`.

    ``one_step`` at one step, ``steps`` and ``run`` at the schedule's.
    """
    steps = len(case.step_lengths)
    counts = {"one_step": 1, "steps": steps, "run": steps}
    return Row(
        id=f"crystal low-storage {name}",
        why=why,
        axes={
            "route": f"crystal {case.kind}",
            "stepper": "low-storage rk4ip",
            "response": response,
            "features": features,
        },
        build=partial(low_storage_built, case),
        rungs={
            rung: partial(low_storage_bound, counts[rung]) for rung in LOW_STORAGE_RUNGS
        },
        switch_off=switch_off,
        bound_note=BOUND_NOTE,
        expect={"": low_storage_premises(case, two_runs=two_runs)},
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
        found.append(
            low_storage_row(
                crystal_rows.collar_variant(kind, oversampling=oversampling),
                name=f"{label} collar",
                response="chi2+kerr",
                features=f"{ratio}, node collar in-stage, node chunk 7, a remainder",
                why=f"On the crystal {KIND_NAMES[kind]} the designed node collar acts "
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


def case_of(row: Row) -> CrystalVariant:
    """Return the variant a low-storage row builds (:func:`low_storage_built` of it)."""
    build = row.build
    assert isinstance(build, partial) and build.func is low_storage_built
    case = build.args[0]
    assert isinstance(case, CrystalVariant)
    return case
