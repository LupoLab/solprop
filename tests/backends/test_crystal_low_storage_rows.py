# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal low-storage rows' reference side: their cases, premises, guards, step.

``backends/crystal_low_storage_rows.py`` holds rows that compare native's low-storage
march with ``numpy_ref``'s; these tests hold what that comparison stands on, with
``numpy_ref`` alone: every row builds a valid problem with the features it claims and
keeps the catalogue's variants, every rung runs on the reference and switching the
row's term off moves it by more than ``parity_ladder.DETECTION`` of its bound, and the
reference's step is RK4IP as written out here from the march's specification (SEP 24
section 4.3): four passes, ``P = Q = exp(h D / 2)``. The Runge-Kutta rows' bounds,
which share ``crystal_rows.field_bound`` with these, are the ones they were before
the evaluation count became an argument, to the bit.
"""

import dataclasses
from functools import partial

import numpy as np
import pytest

import parity_ladder
from backends import crystal_low_storage_rows as low_storage
from backends import crystal_remaining_rows, crystal_rows
from backends import crystal_statistics_rows as statistics_rows
from backends.crystal_cases import COLLAR_CARTESIAN, VARIANT_CARTESIAN, with_node_rate
from builders import load_reference
from parity_ladder import DETECTION, Built, Row
from solprop.backends.low_storage import schedule_key, table_steps
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.exceptions import TranslationError
from solprop.stats import default_spec
from solprop.stepper.low_storage import LOW_STORAGE_REAL_INTERVAL
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import crystal_tables_of


def _param(row: Row):
    marks = [pytest.mark.medium] if row.medium else []
    return pytest.param(row, id=row.id, marks=marks)


ROWS = [_param(row) for row in low_storage.low_storage_rows()]

# --- the rows -------------------------------------------------------------------------


@pytest.mark.parametrize("row", ROWS)
def test_a_low_storage_row_builds_a_valid_problem_with_the_features_it_claims(
    row: Row,
):
    parity_ladder._check_declarations(row)
    built = row.build()
    built.problem.validate()
    assert tuple(row.rungs) == low_storage.LOW_STORAGE_RUNGS
    premises = row.expect[""]
    assert callable(premises) and premises(built), (
        "the row's premises fail on its build"
    )
    for rung, bound_of in row.rungs.items():
        bound = bound_of(built)
        assert 0 < bound < 1e-10, f"{rung}: bound {bound:.3e}"
    # Four evaluations a step, where the Runge-Kutta rows count seven.
    steps = len(low_storage.case_of(row).step_lengths)
    assert row.rungs["steps"](built) == crystal_rows.field_bound(steps, built, 4)
    assert row.rungs["steps"](built) < crystal_rows.field_bound(steps, built)


@pytest.mark.medium
def test_the_low_storage_rows_keep_the_catalogue_s_variants():
    """No power of two, no zero phase, a chunk that leaves a remainder, both
    oversamplings: what would hide a lost scale, a conjugated flow or a lost chunk.

    The plane's rows are the 9 x 12 variant or, with the node collar, the catalogue's
    20 x 22 collar plane; the launch's branches at ``PHASES`` wherever the variant's
    launch takes phases (an absorber's launch has its own, 0 and 0.4 rad); node chunks
    of seven off the plane wave; ``n_to / n_t`` of 2 and 4 on every kind and absorber.
    """
    assert crystal_rows.PHASES == (0.3, -1.1)
    assert crystal_rows.NODE_CHUNK == 7
    assert (VARIANT_CARTESIAN.n_x, VARIANT_CARTESIAN.n_y) == (9, 12)
    assert (COLLAR_CARTESIAN.n_x, COLLAR_CARTESIAN.n_y) == (20, 22)
    seen: set[tuple[str, str, int]] = set()
    for row in low_storage.low_storage_rows():
        case = low_storage.case_of(row)
        built = row.build()
        n_x, n_y = crystal_rows.transverse_shape(built.problem)
        assert built.grid.n_to == case.oversampling * built.grid.n_t
        assert case.oversampling in (2, 4)
        if case.kind == "cartesian":
            expected = (20, 22) if case.collar else (9, 12)
            assert (n_x, n_y) == expected, row.id
            assert (n_x * n_y) & (n_x * n_y - 1) != 0, row.id
        if case.kind == "plane_wave":
            assert built.options is None, row.id
        else:
            assert built.options is not None, row.id
            assert built.options.node_chunk == 7, row.id
            assert (n_x * n_y) % 7 != 0, row.id
        if not case.absorbing:
            assert case.phases == (0.3, -1.1), row.id
        family = (
            "collar"
            if case.collar
            else case.scheme
            if case.absorber == "temporal"
            else "none"
        )
        seen.add((case.kind, family, case.oversampling))
    for kind in ("plane_wave", "line", "cartesian"):
        families = ["none", "nonlinear", "split_step"]
        families += [] if kind == "plane_wave" else ["collar"]
        for family in families:
            for oversampling in (2, 4):
                assert (kind, family, oversampling) in seen, (
                    f"no low-storage row for {kind}, {family}, n_to/n_t {oversampling}"
                )


@pytest.mark.parametrize("row", ROWS)
def test_every_rung_runs_on_the_reference_and_the_term_moves_it(row: Row):
    """Each rung's reference is finite and non-zero, and switching the row's term off
    moves it by more than ``DETECTION`` of the rung's bound. The run rung saves five
    planes with the default statistics, each of whose bounds is positive."""
    built = row.build()
    off = dataclasses.replace(built, problem=row.switch_off(built.problem))
    for rung, bound_of in row.rungs.items():
        bound = bound_of(built)
        reference = parity_ladder._field(parity_ladder.reference(built, rung, row))
        assert np.all(np.isfinite(reference)), f"{rung}: the reference is not finite"
        assert np.max(np.abs(reference)) > 0, f"{rung}: the reference is zero"
        moved = parity_ladder._field(parity_ladder.reference(off, rung, row))
        guard = parity_ladder._share(moved, reference, row.metric) / bound
        assert guard > DETECTION, (
            f"{rung}: switching the term off moves the reference by {guard:.3g} "
            f"bounds, not more than {DETECTION:g}"
        )
    run = parity_ladder.reference(built, "run", row)
    assert run.field.shape[0] == len(low_storage.RUN_EDGES) + 1
    names = set(low_storage.run_statistics(low_storage.case_of(row)).names)
    assert set(run.statistics) == names
    assert names >= set(default_spec("crystal").names) - {"mask_shares"}
    bound = row.rungs["run"](built)
    for name in run.statistics:
        rule = low_storage.low_storage_rule(built, name, bound)
        assert rule.absolute and 0.0 < rule.bound < np.inf, f"{name}: {rule}"


def test_the_two_run_schedule_keys_two_tables_with_a_plane_at_the_change():
    """The schedule's steps are ``h`` and then ``h / 2``, keyed as two runs, and the
    run rung saves a plane where the second begins: a table built once and never
    rebuilt misses the second run's flows."""
    (row,) = (row for row in low_storage.low_storage_rows() if "two runs" in row.id)
    built = row.build()
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    steps = np.asarray(schedule.steps)
    long, short = low_storage.TWO_RUNS
    assert np.all(steps[:long] == steps[0])
    assert np.all(steps[long:] == 0.5 * steps[0])
    assert len(steps) == long + short
    keys = table_steps(schedule)
    assert len(set(keys.tolist())) == 2
    change = float(np.asarray(schedule.edges)[long])
    assert change in low_storage.run_planes(built)


# --- the bounds -----------------------------------------------------------------------


@pytest.mark.medium
def test_the_runge_kutta_bounds_are_unchanged():
    """Every crystal Runge-Kutta row's rung bound is its value before
    ``crystal_rows.field_bound`` took the evaluation count, to the bit
    (:data:`START_BOUNDS`, ``float.hex``)."""
    rows = (
        *crystal_rows.rows(),
        *statistics_rows.statistics_rows(),
        *crystal_remaining_rows.remaining_rows(),
    )
    found: dict[tuple[str, str], str] = {}
    for row in rows:
        built = row.build()
        for rung, bound_of in row.rungs.items():
            found[(row.id, rung)] = bound_of(built).hex()
    assert found == START_BOUNDS


# --- the step written out -------------------------------------------------------------


def _written_out(built: Built, count: int) -> np.ndarray:
    """Return the state after `count` RK4IP steps, written out from SEP 24 section 4.3.

    The register form of ``solprop.backends.low_storage``'s docstring, its four
    passes on the crystal's constant operator ``D``, ``P = Q = exp(h_t D / 2)`` with
    ``h_t`` the step's table key (``table_steps``, ``schedule_key``); the source is
    the reference's own pass (``workspace.lab_source``), the finish the sample mask
    ``M``. The launch is loaded as the session loads it (masked to ``M``).
    """
    problem = built.problem
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    admitted = np.asarray(tables.admitted)[:, None, :]
    operator = np.asarray(problem.linear.phi_constant)
    keys, edges = table_steps(schedule), np.asarray(schedule.edges)
    backend = parity_ladder._backend(NumpyRefBackend, built)
    try:
        workspace = backend.workspace
        state = np.array(load_reference(backend, parity_ladder.masked_launch(problem)))
        for step in range(count):
            z, h = float(edges[step]), float(schedule.steps[step])
            middle, end = z + 0.5 * h, z + h
            flow = np.exp(operator * (0.5 * schedule_key(keys, edges, z, h)))
            # Pass 1: F1 at z_n; A <- P A, g <- P S, B <- A + h/6 g, C <- A + h/2 g.
            source = np.asarray(workspace.lab_source(state, z))
            state = flow * state
            slope = flow * source
            accumulator = state + (h / 6.0) * slope
            stage = state + (0.5 * h) * slope
            # Pass 2: F2 at z_m; B <- B + h/3 S, C <- A + h/2 S.
            source = np.asarray(workspace.lab_source(stage, middle))
            accumulator = accumulator + (h / 3.0) * source
            stage = state + (0.5 * h) * source
            # Pass 3: F3 at z_m; B <- B + h/3 S, C <- Q (A + h S).
            source = np.asarray(workspace.lab_source(stage, middle))
            accumulator = accumulator + (h / 3.0) * source
            stage = flow * (state + h * source)
            # Pass 4: F4 at z_n + h; A <- Q B + h/6 S; then the mask.
            source = np.asarray(workspace.lab_source(stage, end))
            state = flow * accumulator + (h / 6.0) * source
            state = np.where(admitted, state, 0.0)
    finally:
        backend.close()
    return state


WRITTEN_OUT = [
    pytest.param(row, id=row.id, marks=[pytest.mark.medium] if row.medium else [])
    for row in low_storage.low_storage_rows()
    if "n_to/n_t 2 chi2+kerr" in row.id and "two runs" not in row.id
]
"""The plane wave's, the line's and the 9 x 12 plane's rows without an absorber."""


@pytest.mark.parametrize("row", WRITTEN_OUT)
def test_the_written_out_rk4ip_is_the_reference_s_step(row: Row):
    """One step and the schedule's eight of the written-out march are the reference's
    (``NumpyLowStorage`` through a session) within the rows' bounds."""
    built = row.build()
    for rung, count in (("one_step", 1), ("steps", 8)):
        reference = parity_ladder._field(parity_ladder.reference(built, rung, row))
        written = _written_out(built, count)
        departure = parity_ladder.peak_departure(written, reference)
        bound = low_storage.low_storage_bound(count, built)
        assert departure < bound, (
            f"{rung}: the written-out march departs by {departure:.3e}, bound "
            f"{bound:.3e}"
        )


# --- a collar beyond RK4's interval ---------------------------------------------------


def _scaled_temporal(problem: PropagationProblem, factor: float) -> PropagationProblem:
    """Return the problem with both temporal absorber rates times `factor`."""
    responses = problem.responses
    coarse = np.asarray(responses.temporal_absorber) * factor
    fine = np.asarray(responses.temporal_absorber_fine) * factor
    coarse.setflags(write=False)
    fine.setflags(write=False)
    responses = dataclasses.replace(
        responses, temporal_absorber=coarse, temporal_absorber_fine=fine
    )
    return dataclasses.replace(problem, responses=responses)


BEYOND = 3.0
"""``h alpha_max / 2`` of the collar beyond RK4's interval, 2.785, and inside
DOPRI5's, 3.3."""


def _beyond(kind: str, built: Built) -> PropagationProblem:
    """Return the row's problem with an in-stage collar at ``h alpha_max / 2 =``
    :data:`BEYOND`: a hand-built node rate (``with_node_rate``) or the temporal
    absorber's rates scaled."""
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    step = float(np.max(schedule.steps))
    peak = 2.0 * BEYOND / step
    if kind == "node":
        return with_node_rate(built.problem, peak)
    temporal = built.problem.responses.temporal_absorber
    assert temporal is not None, "the row has no temporal absorber"
    return _scaled_temporal(built.problem, peak / float(np.max(temporal)))


@pytest.mark.parametrize(
    ("kind", "variant", "message"),
    [
        (
            "node",
            partial(crystal_rows.variant, "line", "chi2+kerr"),
            r"exceeds the spatial collar stability limit",
        ),
        (
            "temporal",
            partial(crystal_rows.temporal_variant, "line"),
            r"an explicit method needs h alpha / 2 below 2\.785",
        ),
    ],
)
def test_a_collar_beyond_the_low_storage_interval_is_refused_by_the_reference(
    kind, variant, message
):
    """The reference refuses an in-stage collar at ``h alpha_max / 2 = 3.0`` under the
    low-storage march, by name, when the backend is constructed, before a step; under
    the embedded pair, whose interval is 3.3, it runs it."""
    assert LOW_STORAGE_REAL_INTERVAL < BEYOND < 3.3
    case = variant()
    low = low_storage.low_storage_built(case)
    problem = _beyond(kind, low)
    with pytest.raises(TranslationError, match=message):
        NumpyRefBackend(problem, low.run_request, grid=low.grid, options=low.options)
    runge_kutta = crystal_rows.built(case)
    problem = _beyond(kind, runge_kutta)
    field = parity_ladder.one_step(
        NumpyRefBackend, dataclasses.replace(runge_kutta, problem=problem)
    )
    assert np.all(np.isfinite(field))


START_BOUNDS: dict[tuple[str, str], str] = {
    ("crystal plane wave chi2 n_to/n_t 2", "source"): "0x1.4800000000006p-44",
    ("crystal plane wave chi2 n_to/n_t 2", "derivative"): "0x1.4800000000006p-44",
    ("crystal plane wave chi2 n_to/n_t 2", "linear"): "0x1.1f00000000005p-41",
    ("crystal plane wave chi2 n_to/n_t 2", "one_step"): "0x1.1f00000000005p-41",
    ("crystal plane wave chi2 n_to/n_t 2", "steps"): "0x1.1f00000000005p-38",
    ("crystal plane wave kerr n_to/n_t 2", "source"): "0x1.4800000000006p-44",
    ("crystal plane wave kerr n_to/n_t 2", "derivative"): "0x1.4800000000006p-44",
    ("crystal plane wave kerr n_to/n_t 2", "linear"): "0x1.1f00000000005p-41",
    ("crystal plane wave kerr n_to/n_t 2", "one_step"): "0x1.1f00000000005p-41",
    ("crystal plane wave kerr n_to/n_t 2", "steps"): "0x1.1f00000000005p-38",
    ("crystal plane wave chi2+kerr n_to/n_t 2", "source"): "0x1.4800000000006p-44",
    ("crystal plane wave chi2+kerr n_to/n_t 2", "derivative"): "0x1.4800000000006p-44",
    ("crystal plane wave chi2+kerr n_to/n_t 2", "linear"): "0x1.1f00000000005p-41",
    ("crystal plane wave chi2+kerr n_to/n_t 2", "one_step"): "0x1.1f00000000005p-41",
    ("crystal plane wave chi2+kerr n_to/n_t 2", "steps"): "0x1.1f00000000005p-38",
    (
        "crystal plane wave chi2+kerr n_to/n_t 2 kerr guard",
        "source",
    ): "0x1.4800000000006p-44",
    (
        "crystal plane wave chi2+kerr n_to/n_t 2 kerr guard",
        "derivative",
    ): "0x1.4800000000006p-44",
    (
        "crystal plane wave chi2+kerr n_to/n_t 2 kerr guard",
        "one_step",
    ): "0x1.1f00000000005p-41",
    (
        "crystal plane wave chi2+kerr n_to/n_t 2 kerr guard",
        "steps",
    ): "0x1.1f00000000005p-38",
    ("crystal line chi2 n_to/n_t 2", "source"): "0x1.c800000000006p-44",
    ("crystal line chi2 n_to/n_t 2", "derivative"): "0x1.c800000000006p-44",
    ("crystal line chi2 n_to/n_t 2", "linear"): "0x1.8f00000000005p-41",
    ("crystal line chi2 n_to/n_t 2", "one_step"): "0x1.8f00000000005p-41",
    ("crystal line chi2 n_to/n_t 2", "steps"): "0x1.8f00000000005p-38",
    ("crystal line kerr n_to/n_t 2", "source"): "0x1.c800000000006p-44",
    ("crystal line kerr n_to/n_t 2", "derivative"): "0x1.c800000000006p-44",
    ("crystal line kerr n_to/n_t 2", "linear"): "0x1.8f00000000005p-41",
    ("crystal line kerr n_to/n_t 2", "one_step"): "0x1.8f00000000005p-41",
    ("crystal line kerr n_to/n_t 2", "steps"): "0x1.8f00000000005p-38",
    ("crystal line chi2+kerr n_to/n_t 2", "source"): "0x1.c800000000006p-44",
    ("crystal line chi2+kerr n_to/n_t 2", "derivative"): "0x1.c800000000006p-44",
    ("crystal line chi2+kerr n_to/n_t 2", "linear"): "0x1.8f00000000005p-41",
    ("crystal line chi2+kerr n_to/n_t 2", "one_step"): "0x1.8f00000000005p-41",
    ("crystal line chi2+kerr n_to/n_t 2", "steps"): "0x1.8f00000000005p-38",
    ("crystal line chi2+kerr n_to/n_t 2 kerr guard", "source"): "0x1.c800000000006p-44",
    (
        "crystal line chi2+kerr n_to/n_t 2 kerr guard",
        "derivative",
    ): "0x1.c800000000006p-44",
    (
        "crystal line chi2+kerr n_to/n_t 2 kerr guard",
        "one_step",
    ): "0x1.8f00000000005p-41",
    ("crystal line chi2+kerr n_to/n_t 2 kerr guard", "steps"): "0x1.8f00000000005p-38",
    ("crystal cartesian 9x12 chi2 n_to/n_t 2", "source"): "0x1.2400000000003p-43",
    ("crystal cartesian 9x12 chi2 n_to/n_t 2", "derivative"): "0x1.2400000000003p-43",
    ("crystal cartesian 9x12 chi2 n_to/n_t 2", "linear"): "0x1.ff00000000005p-41",
    ("crystal cartesian 9x12 chi2 n_to/n_t 2", "one_step"): "0x1.ff00000000005p-41",
    ("crystal cartesian 9x12 chi2 n_to/n_t 2", "steps"): "0x1.ff00000000005p-38",
    ("crystal cartesian 9x12 kerr n_to/n_t 2", "source"): "0x1.2400000000003p-43",
    ("crystal cartesian 9x12 kerr n_to/n_t 2", "derivative"): "0x1.2400000000003p-43",
    ("crystal cartesian 9x12 kerr n_to/n_t 2", "linear"): "0x1.ff00000000005p-41",
    ("crystal cartesian 9x12 kerr n_to/n_t 2", "one_step"): "0x1.ff00000000005p-41",
    ("crystal cartesian 9x12 kerr n_to/n_t 2", "steps"): "0x1.ff00000000005p-38",
    ("crystal cartesian 9x12 chi2+kerr n_to/n_t 2", "source"): "0x1.2400000000003p-43",
    (
        "crystal cartesian 9x12 chi2+kerr n_to/n_t 2",
        "derivative",
    ): "0x1.2400000000003p-43",
    ("crystal cartesian 9x12 chi2+kerr n_to/n_t 2", "linear"): "0x1.ff00000000005p-41",
    (
        "crystal cartesian 9x12 chi2+kerr n_to/n_t 2",
        "one_step",
    ): "0x1.ff00000000005p-41",
    ("crystal cartesian 9x12 chi2+kerr n_to/n_t 2", "steps"): "0x1.ff00000000005p-38",
    (
        "crystal cartesian 9x12 chi2+kerr n_to/n_t 2 kerr guard",
        "source",
    ): "0x1.2400000000003p-43",
    (
        "crystal cartesian 9x12 chi2+kerr n_to/n_t 2 kerr guard",
        "derivative",
    ): "0x1.2400000000003p-43",
    (
        "crystal cartesian 9x12 chi2+kerr n_to/n_t 2 kerr guard",
        "one_step",
    ): "0x1.ff00000000005p-41",
    (
        "crystal cartesian 9x12 chi2+kerr n_to/n_t 2 kerr guard",
        "steps",
    ): "0x1.ff00000000005p-38",
    ("crystal plane wave chi2+kerr n_to/n_t 4", "source"): "0x1.6800000000006p-44",
    ("crystal plane wave chi2+kerr n_to/n_t 4", "derivative"): "0x1.6800000000006p-44",
    ("crystal plane wave chi2+kerr n_to/n_t 4", "linear"): "0x1.3b00000000005p-41",
    ("crystal plane wave chi2+kerr n_to/n_t 4", "one_step"): "0x1.3b00000000005p-41",
    ("crystal plane wave chi2+kerr n_to/n_t 4", "steps"): "0x1.3b00000000005p-38",
    (
        "crystal plane wave chi2+kerr n_to/n_t 4 kerr guard",
        "source",
    ): "0x1.6800000000006p-44",
    (
        "crystal plane wave chi2+kerr n_to/n_t 4 kerr guard",
        "derivative",
    ): "0x1.6800000000006p-44",
    (
        "crystal plane wave chi2+kerr n_to/n_t 4 kerr guard",
        "one_step",
    ): "0x1.3b00000000005p-41",
    (
        "crystal plane wave chi2+kerr n_to/n_t 4 kerr guard",
        "steps",
    ): "0x1.3b00000000005p-38",
    ("crystal line chi2+kerr n_to/n_t 4", "source"): "0x1.e800000000006p-44",
    ("crystal line chi2+kerr n_to/n_t 4", "derivative"): "0x1.e800000000006p-44",
    ("crystal line chi2+kerr n_to/n_t 4", "linear"): "0x1.ab00000000005p-41",
    ("crystal line chi2+kerr n_to/n_t 4", "one_step"): "0x1.ab00000000005p-41",
    ("crystal line chi2+kerr n_to/n_t 4", "steps"): "0x1.ab00000000005p-38",
    ("crystal line chi2+kerr n_to/n_t 4 kerr guard", "source"): "0x1.e800000000006p-44",
    (
        "crystal line chi2+kerr n_to/n_t 4 kerr guard",
        "derivative",
    ): "0x1.e800000000006p-44",
    (
        "crystal line chi2+kerr n_to/n_t 4 kerr guard",
        "one_step",
    ): "0x1.ab00000000005p-41",
    ("crystal line chi2+kerr n_to/n_t 4 kerr guard", "steps"): "0x1.ab00000000005p-38",
    ("crystal cartesian 9x12 chi2+kerr n_to/n_t 4", "source"): "0x1.3400000000003p-43",
    (
        "crystal cartesian 9x12 chi2+kerr n_to/n_t 4",
        "derivative",
    ): "0x1.3400000000003p-43",
    ("crystal cartesian 9x12 chi2+kerr n_to/n_t 4", "linear"): "0x1.0d80000000003p-40",
    (
        "crystal cartesian 9x12 chi2+kerr n_to/n_t 4",
        "one_step",
    ): "0x1.0d80000000003p-40",
    ("crystal cartesian 9x12 chi2+kerr n_to/n_t 4", "steps"): "0x1.0d80000000003p-37",
    (
        "crystal cartesian 9x12 chi2+kerr n_to/n_t 4 kerr guard",
        "source",
    ): "0x1.3400000000003p-43",
    (
        "crystal cartesian 9x12 chi2+kerr n_to/n_t 4 kerr guard",
        "derivative",
    ): "0x1.3400000000003p-43",
    (
        "crystal cartesian 9x12 chi2+kerr n_to/n_t 4 kerr guard",
        "one_step",
    ): "0x1.0d80000000003p-40",
    (
        "crystal cartesian 9x12 chi2+kerr n_to/n_t 4 kerr guard",
        "steps",
    ): "0x1.0d80000000003p-37",
    ("crystal line chi2 n_to/n_t 2 Re D", "source"): "0x1.c800000000006p-44",
    ("crystal line chi2 n_to/n_t 2 Re D", "derivative"): "0x1.c800000000006p-44",
    ("crystal line chi2 n_to/n_t 2 Re D", "linear"): "0x1.8f00000000005p-41",
    ("crystal line chi2 n_to/n_t 2 Re D", "one_step"): "0x1.8f00000000005p-41",
    ("crystal line chi2 n_to/n_t 2 Re D", "steps"): "0x1.8f00000000005p-38",
    ("crystal line chi2+kerr n_to/n_t 2 tsit5", "source"): "0x1.c800000000006p-44",
    ("crystal line chi2+kerr n_to/n_t 2 tsit5", "derivative"): "0x1.c800000000006p-44",
    ("crystal line chi2+kerr n_to/n_t 2 tsit5", "one_step"): "0x1.8f00000000005p-41",
    ("crystal line chi2+kerr n_to/n_t 2 tsit5", "steps"): "0x1.8f00000000005p-38",
    ("crystal line temporal in-stage", "derivative"): "0x1.b800000000003p-43",
    ("crystal line temporal in-stage", "one_step"): "0x1.8100000000003p-40",
    ("crystal line temporal in-stage", "steps"): "0x1.8100000000003p-37",
    ("crystal cartesian 9x12 temporal in-stage", "derivative"): "0x1.1c00000000002p-42",
    ("crystal cartesian 9x12 temporal in-stage", "one_step"): "0x1.f100000000004p-40",
    ("crystal cartesian 9x12 temporal in-stage", "steps"): "0x1.f100000000004p-37",
    (
        "crystal line temporal in-stage n_to/n_t 4",
        "derivative",
    ): "0x1.d800000000003p-43",
    ("crystal line temporal in-stage n_to/n_t 4", "one_step"): "0x1.9d00000000003p-40",
    ("crystal line temporal in-stage n_to/n_t 4", "steps"): "0x1.9d00000000003p-37",
    ("crystal plane wave temporal in-stage", "derivative"): "0x1.3800000000003p-43",
    ("crystal plane wave temporal in-stage", "one_step"): "0x1.1100000000003p-40",
    ("crystal plane wave temporal in-stage", "steps"): "0x1.1100000000003p-37",
    ("crystal line collar", "derivative"): "0x1.d800000000003p-43",
    ("crystal line collar", "one_step"): "0x1.9d00000000003p-40",
    ("crystal line collar", "steps"): "0x1.9d00000000003p-37",
    ("crystal cartesian 20x22 collar", "derivative"): "0x1.3c00000000002p-42",
    ("crystal cartesian 20x22 collar", "one_step"): "0x1.1480000000002p-39",
    ("crystal cartesian 20x22 collar", "steps"): "0x1.1480000000002p-36",
    ("crystal line collar + temporal in-stage", "derivative"): "0x1.d800000000003p-43",
    ("crystal line collar + temporal in-stage", "one_step"): "0x1.9d00000000003p-40",
    ("crystal line collar + temporal in-stage", "steps"): "0x1.9d00000000003p-37",
    (
        "crystal cartesian 20x22 collar + temporal in-stage",
        "derivative",
    ): "0x1.3c00000000002p-42",
    (
        "crystal cartesian 20x22 collar + temporal in-stage",
        "one_step",
    ): "0x1.1480000000002p-39",
    (
        "crystal cartesian 20x22 collar + temporal in-stage",
        "steps",
    ): "0x1.1480000000002p-36",
    ("crystal cutoff line temporal in-stage", "derivative"): "0x1.b800000000003p-43",
    ("crystal cutoff line temporal in-stage", "one_step"): "0x1.8100000000003p-40",
    ("crystal cutoff line temporal in-stage", "steps"): "0x1.8100000000003p-35",
    ("crystal cutoff line node rate", "derivative"): "0x1.b800000000003p-43",
    ("crystal cutoff line node rate", "one_step"): "0x1.8100000000003p-40",
    ("crystal cutoff line node rate", "steps"): "0x1.8100000000003p-35",
    ("crystal line temporal split", "one_step"): "0x1.bf80000000005p-41",
    ("crystal line temporal split", "steps"): "0x1.bf80000000005p-38",
    ("crystal cartesian 9x12 temporal split", "one_step"): "0x1.1fc0000000002p-40",
    ("crystal cartesian 9x12 temporal split", "steps"): "0x1.1fc0000000002p-37",
    ("crystal plane wave temporal split", "one_step"): "0x1.3f80000000005p-41",
    ("crystal plane wave temporal split", "steps"): "0x1.3f80000000005p-38",
    ("crystal cutoff line temporal split", "one_step"): "0x1.bf80000000005p-41",
    ("crystal cutoff line temporal split", "steps"): "0x1.bf80000000005p-36",
    ("crystal cutoff cartesian temporal split", "one_step"): "0x1.0fc0000000002p-40",
    ("crystal cutoff cartesian temporal split", "steps"): "0x1.0fc0000000002p-35",
    ("crystal line temporal split non-uniform", "steps"): "0x1.bf80000000005p-38",
    ("crystal line collar + temporal split", "one_step"): "0x1.b740000000003p-40",
    ("crystal line collar + temporal split", "steps"): "0x1.b740000000003p-37",
    (
        "crystal cartesian 20x22 collar + temporal split",
        "one_step",
    ): "0x1.26a0000000002p-39",
    (
        "crystal cartesian 20x22 collar + temporal split",
        "steps",
    ): "0x1.26a0000000002p-36",
    ("crystal line temporal split n_to/n_t 4", "one_step"): "0x1.db80000000005p-41",
    ("crystal line temporal split n_to/n_t 4", "steps"): "0x1.db80000000005p-38",
    ("crystal line statistics", "launch"): "0x1.c800000000006p-44",
    ("crystal line statistics", "steps"): "0x1.8f00000000005p-38",
    ("crystal line driver statistics", "launch"): "0x1.0400000000003p-43",
    ("crystal line driver statistics", "steps"): "0x1.c700000000005p-38",
    ("crystal line driver statistics", "run"): "0x1.c700000000005p-38",
    ("crystal line driver statistics", "last_plane"): "0x1.c700000000005p-38",
    ("crystal cartesian 37x42 driver statistics", "launch"): "0x1.6400000000003p-43",
    ("crystal cartesian 37x42 driver statistics", "steps"): "0x1.3780000000003p-39",
    ("crystal cartesian 37x42 driver statistics", "run"): "0x1.3780000000003p-39",
    (
        "crystal cartesian 37x42 driver statistics",
        "last_plane",
    ): "0x1.3780000000003p-39",
    ("crystal cartesian 9x12 statistics", "launch"): "0x1.2400000000003p-43",
    ("crystal cartesian 9x12 statistics", "steps"): "0x1.ff00000000005p-38",
    ("crystal plane wave statistics n_to/n_t 4", "launch"): "0x1.6800000000006p-44",
    ("crystal plane wave statistics n_to/n_t 4", "steps"): "0x1.3b00000000005p-38",
    ("crystal line Re D statistics", "launch"): "0x1.c800000000006p-44",
    ("crystal line Re D statistics", "steps"): "0x1.8f00000000005p-38",
    ("crystal line collar statistics", "launch"): "0x1.d800000000003p-43",
    ("crystal line collar statistics", "steps"): "0x1.9d00000000003p-37",
    ("crystal cartesian 20x22 collar statistics", "launch"): "0x1.3c00000000002p-42",
    ("crystal cartesian 20x22 collar statistics", "steps"): "0x1.1480000000002p-36",
    ("crystal line temporal in-stage statistics", "launch"): "0x1.b800000000003p-43",
    ("crystal line temporal in-stage statistics", "steps"): "0x1.8100000000003p-37",
    (
        "crystal line temporal in-stage non-uniform statistics",
        "launch",
    ): "0x1.b800000000003p-43",
    (
        "crystal line temporal in-stage non-uniform statistics",
        "steps",
    ): "0x1.8100000000003p-37",
    ("crystal line collar non-uniform statistics", "launch"): "0x1.d800000000003p-43",
    ("crystal line collar non-uniform statistics", "steps"): "0x1.9d00000000003p-37",
    ("crystal line temporal split statistics", "launch"): "0x1.0400000000003p-43",
    ("crystal line temporal split statistics", "steps"): "0x1.ff80000000005p-38",
    ("crystal line temporal split statistics", "run"): "0x1.ff80000000005p-38",
    ("crystal line temporal split statistics", "last_plane"): "0x1.ff80000000005p-38",
    (
        "crystal cartesian 9x12 temporal split statistics",
        "launch",
    ): "0x1.2400000000003p-43",
    (
        "crystal cartesian 9x12 temporal split statistics",
        "steps",
    ): "0x1.1fc0000000002p-37",
    (
        "crystal line collar + temporal split statistics",
        "launch",
    ): "0x1.d800000000003p-43",
    (
        "crystal line collar + temporal split statistics",
        "steps",
    ): "0x1.b740000000003p-37",
    (
        "crystal line collar + temporal in-stage statistics",
        "launch",
    ): "0x1.d800000000003p-43",
    (
        "crystal line collar + temporal in-stage statistics",
        "steps",
    ): "0x1.9d00000000003p-37",
    (
        "crystal cartesian collar + temporal split statistics",
        "launch",
    ): "0x1.3c00000000002p-42",
    (
        "crystal cartesian collar + temporal split statistics",
        "steps",
    ): "0x1.26a0000000002p-36",
    (
        "crystal cutoff line temporal split statistics",
        "launch",
    ): "0x1.c800000000006p-44",
    ("crystal cutoff line temporal split statistics", "steps"): "0x1.bf80000000005p-36",
    (
        "crystal cutoff line temporal split many buckets statistics",
        "launch",
    ): "0x1.c800000000006p-44",
    (
        "crystal cutoff line temporal split many buckets statistics",
        "steps",
    ): "0x1.bf80000000005p-36",
    ("crystal line driver remaining statistics", "launch"): "0x1.0400000000003p-43",
    ("crystal line driver remaining statistics", "steps"): "0x1.c700000000005p-38",
    ("crystal line driver remaining statistics", "run"): "0x1.c700000000005p-38",
    ("crystal line driver remaining statistics", "last_plane"): "0x1.c700000000005p-38",
    ("crystal cartesian 9x12 remaining statistics", "launch"): "0x1.2400000000003p-43",
    ("crystal cartesian 9x12 remaining statistics", "steps"): "0x1.ff00000000005p-38",
    (
        "crystal cartesian 37x42 driver remaining statistics",
        "launch",
    ): "0x1.6400000000003p-43",
    (
        "crystal cartesian 37x42 driver remaining statistics",
        "steps",
    ): "0x1.3780000000003p-39",
    (
        "crystal cartesian 37x42 driver remaining statistics",
        "run",
    ): "0x1.3780000000003p-39",
    (
        "crystal cartesian 37x42 driver remaining statistics",
        "last_plane",
    ): "0x1.3780000000003p-39",
    (
        "crystal plane wave remaining statistics n_to/n_t 4",
        "launch",
    ): "0x1.6800000000006p-44",
    (
        "crystal plane wave remaining statistics n_to/n_t 4",
        "steps",
    ): "0x1.3b00000000005p-38",
    (
        "crystal line temporal split remaining statistics",
        "launch",
    ): "0x1.0400000000003p-43",
    (
        "crystal line temporal split remaining statistics",
        "steps",
    ): "0x1.ff80000000005p-38",
    (
        "crystal line temporal split remaining statistics",
        "run",
    ): "0x1.ff80000000005p-38",
    (
        "crystal line temporal split remaining statistics",
        "last_plane",
    ): "0x1.ff80000000005p-38",
    ("crystal off-mask line mask statistics", "launch"): "0x1.c800000000006p-44",
    ("crystal off-mask line mask statistics", "steps"): "0x1.8f00000000005p-38",
}
"""Every crystal Runge-Kutta row's rung bound before the evaluation count became an
argument, as ``float.hex``: taken at the commit before."""
