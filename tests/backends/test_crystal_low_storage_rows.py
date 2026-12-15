# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal low-storage rows' reference side: their cases, premises, guards, step.

``backends/crystal_low_storage_rows.py`` holds rows that compare native's low-storage
march with ``numpy_ref``'s; these tests hold what that comparison stands on, with
``numpy_ref`` alone: every row builds a valid problem with the features it claims and
keeps the catalogue's variants, every rung runs on the reference and switching the
row's term off moves it by more than ``parity_ladder.DETECTION`` of its bound, the
statistics rows ask all twenty crystal statistics, and the reference's march is RK4IP
as written out from the march's specification (SEP 24 section 4.3) in
``backends/crystal_low_storage_faults.py``, which each of a low-storage march's faults
moves by more than ``DETECTION`` bounds. The Runge-Kutta rows' bounds, which share
``crystal_rows.field_bound`` with these, are the ones they were before the evaluation
count became an argument, to the bit.
"""

import dataclasses
import math
from functools import partial

import numpy as np
import pytest

import parity_ladder
from backends import crystal_low_storage_faults as faults
from backends import crystal_low_storage_rows as low_storage
from backends import crystal_remaining_rows, crystal_rows
from backends import crystal_statistics_rows as statistics_rows
from backends import test_crystal_remaining_reference as remaining_premises
from backends import test_crystal_statistics_reference as statistics_premises
from backends.crystal_cases import COLLAR_CARTESIAN, VARIANT_CARTESIAN, with_node_rate
from parity_ladder import DETECTION, Built, Row
from solprop.backends.low_storage import table_steps
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.exceptions import TranslationError
from solprop.stats import default_spec
from solprop.stats.catalogue import CRYSTAL_STATISTICS
from solprop.stepper.low_storage import LOW_STORAGE_REAL_INTERVAL, LowStorageRungeKutta
from solprop.translate.problem import PropagationProblem


def _param(row: Row):
    marks = [pytest.mark.medium] if row.medium else []
    return pytest.param(row, id=row.id, marks=marks)


VARIANT_ROWS = low_storage.low_storage_rows()
TWINS = low_storage.low_storage_statistics_rows()
ROWS = [_param(row) for row in (*VARIANT_ROWS, *TWINS)]
BY_ID = {row.id: row for row in (*VARIANT_ROWS, *TWINS)}


def _holds(row: Row, built: Built) -> bool:
    """Return whether the row's premises hold on its build."""
    premises = row.expect[""]
    assert callable(premises)
    return bool(premises(built))


PHASE_SLACK = 1e-12
"""How far, rad, the launch's branch phase difference may be from the case's."""

# --- the rows -------------------------------------------------------------------------


def _steps(built: Built) -> int:
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    return len(schedule.steps)


def _variant_premises(row: Row, built: Built) -> None:
    """Assert a variant row keeps the catalogue's variant: no power of two on the
    plane, a chunk of seven that leaves a remainder off the plane wave, the launch's
    branch phases (``PHASES``, or an absorber's launch's own 0 and 0.4 rad)."""
    case = low_storage.case_of(row)
    n_x, n_y = crystal_rows.transverse_shape(built.problem)
    assert built.grid.n_to == case.oversampling * built.grid.n_t
    assert case.oversampling in (2, 4)
    if case.kind == "cartesian":
        assert (n_x, n_y) == ((20, 22) if case.collar else (9, 12))
        assert (n_x * n_y) & (n_x * n_y - 1) != 0
    if case.kind == "plane_wave":
        assert built.options is None
    else:
        assert built.options is not None
        assert built.options.node_chunk == crystal_rows.NODE_CHUNK
        assert (n_x * n_y) % crystal_rows.NODE_CHUNK != 0
    if not case.cutoff:
        phases = (0.0, 0.4) if case.absorbing else crystal_rows.PHASES
        launch = np.asarray(built.problem.initial.field0)
        apart = float(np.angle(np.vdot(launch[:, 0], launch[:, 1])))
        assert abs(apart - (phases[1] - phases[0])) < PHASE_SLACK, apart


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
    steps = _steps(built)
    assert row.rungs["steps"](built) == crystal_rows.field_bound(steps, built, 4)
    assert row.rungs["steps"](built) < crystal_rows.field_bound(steps, built)
    if row in VARIANT_ROWS:
        _variant_premises(row, built)


def test_the_low_storage_rows_cover_every_kind_absorber_and_oversampling():
    """The catalogue's constants the rows stand on, and a row for each kind, absorber
    family and ``n_to / n_t`` of 2 and 4 (the collar off the plane wave)."""
    assert crystal_rows.PHASES == (0.3, -1.1)
    assert crystal_rows.NODE_CHUNK == 7
    assert (VARIANT_CARTESIAN.n_x, VARIANT_CARTESIAN.n_y) == (9, 12)
    assert (COLLAR_CARTESIAN.n_x, COLLAR_CARTESIAN.n_y) == (20, 22)
    seen: set[tuple[str, str, int]] = set()
    for row in VARIANT_ROWS:
        case = low_storage.case_of(row)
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
    moves it by more than ``DETECTION`` of the rung's bound where the rung is guarded.
    The run rung saves five planes (and a driver's the launch's) with the row's
    statistics, each of whose bounds is
    positive; only the cutoff row leaves ``mask_shares`` out of the defaults."""
    built = row.build()
    off = dataclasses.replace(built, problem=row.switch_off(built.problem))
    for rung, bound_of in row.rungs.items():
        bound = bound_of(built)
        reference = parity_ladder._field(parity_ladder.reference(built, rung, row))
        assert np.all(np.isfinite(reference)), f"{rung}: the reference is not finite"
        assert np.max(np.abs(reference)) > 0, f"{rung}: the reference is zero"
        if rung in row.unguarded:
            continue
        moved = parity_ladder._field(parity_ladder.reference(off, rung, row))
        guard = parity_ladder._share(moved, reference, row.metric) / bound
        assert guard > DETECTION, (
            f"{rung}: switching the term off moves the reference by {guard:.3g} "
            f"bounds, not more than {DETECTION:g}"
        )
    run = parity_ladder.reference(built, "run", row)
    # The driver's output keeps the launch's plane before the five it was asked for.
    launch = 0 if built.simulation is None else 1
    assert run.field.shape[0] == launch + len(low_storage.RUN_EDGES) + 1
    names = set(built.run_request.observation.stats.names)
    assert set(run.statistics) == names
    if row in VARIANT_ROWS:
        dropped = set(default_spec("crystal").names) - names
        assert dropped == (
            {"mask_shares"} if low_storage.case_of(row).cutoff else set()
        )
    bound = row.rungs["run"](built)
    for name in run.statistics:
        rule = low_storage.low_storage_rule(built, name, bound)
        assert rule.absolute and 0.0 < rule.bound < np.inf, f"{name}: {rule}"


def test_the_statistics_twins_ask_all_twenty_statistics():
    """The two driver twins ask eleven and nine statistics, as the Runge-Kutta rows
    split them, and all twenty crystal statistics between them; the off-mask twin
    asks ``energy`` and ``mask_shares``."""
    line, remaining, off_mask = (
        BY_ID[f"crystal low-storage {name}"]
        for name in (
            "line driver statistics",
            "line driver remaining statistics",
            "off-mask line mask statistics",
        )
    )
    asked = [low_storage.case_of_twin(row).stats for row in (line, remaining)]
    assert asked[0] == statistics_rows.COMPARED_STATISTICS
    assert asked[1] == crystal_remaining_rows.REMAINING
    assert (len(asked[0]), len(asked[1])) == (11, 9)
    assert set(asked[0]) | set(asked[1]) == CRYSTAL_STATISTICS
    assert len(CRYSTAL_STATISTICS) == 20
    assert _holds(off_mask, off_mask.build())
    assert (line, remaining, off_mask) == TWINS


@pytest.mark.medium
def test_the_off_mask_twin_has_a_share_off_the_mask():
    """The off-mask twin's ``mask_shares`` off the mask is more than ``DETECTION`` of
    its element's bound after the steps and at each of the run's planes (measured:
    0.21 against 5.6e-8 after the steps)."""
    row = BY_ID["crystal low-storage off-mask line mask statistics"]
    built = row.build()
    for rung in ("steps", "run"):
        bound = row.rungs[rung](built)
        rule = low_storage.low_storage_rule(built, "mask_shares", bound)
        assert rule.bounds is not None
        shares = np.atleast_2d(
            parity_ladder.reference(built, rung, row).statistics["mask_shares"]
        )
        assert np.all(shares[:, 2] > DETECTION * float(rule.bounds[2])), (
            rung,
            shares[:, 2],
            float(rule.bounds[2]),
        )


LINE_TWIN = "crystal low-storage line driver statistics"
REMAINING_TWIN = "crystal low-storage line driver remaining statistics"
OFF_MASK_TWIN = "crystal low-storage off-mask line mask statistics"

STATISTIC_PREMISES = (
    (statistics_premises, "test_the_branch_energies_differ", LINE_TWIN),
    (
        statistics_premises,
        "test_the_two_boxes_spectra_differ_on_a_tilted_row",
        LINE_TWIN,
    ),
    (statistics_premises, "test_the_margin_shares_clear_their_bound", LINE_TWIN),
    (statistics_premises, "test_the_zero_and_nyquist_bins_are_off_the_band", LINE_TWIN),
    (statistics_premises, "test_the_monitor_power_s_time_sum_is_the_energy", LINE_TWIN),
    (statistics_premises, "test_the_account_s_channels_are_claimed_or_zero", LINE_TWIN),
    (
        statistics_premises,
        "test_a_perturbation_aligned_at_the_peak_moves_the_flux_within_its_bound",
        LINE_TWIN,
    ),
    (
        statistics_premises,
        "test_an_in_stage_absorber_s_power_is_at_most_its_rate_times_the_energy",
        LINE_TWIN,
    ),
    (
        statistics_premises,
        "test_a_window_s_upper_edge_is_a_bin_that_holds_content",
        None,
    ),
    (
        statistics_premises,
        "test_a_box_s_upper_edge_is_a_stored_q_that_holds_content",
        None,
    ),
    (
        remaining_premises,
        "test_the_reference_is_the_written_out_formulas",
        REMAINING_TWIN,
    ),
    (remaining_premises, "test_no_peak_is_a_tie", REMAINING_TWIN),
    (remaining_premises, "test_on_a_line_the_peak_is_on_the_axis", REMAINING_TWIN),
    (
        remaining_premises,
        "test_peak_power_total_is_not_the_analytic_flux_on_a_plane",
        REMAINING_TWIN,
    ),
    (remaining_premises, "test_a_window_edge_is_a_bin", REMAINING_TWIN),
    (
        remaining_premises,
        "test_each_mask_ratio_is_held_to_its_own_bound",
        REMAINING_TWIN,
    ),
    (
        remaining_premises,
        "test_only_the_off_mask_row_has_a_share_off_the_mask",
        REMAINING_TWIN,
    ),
    (
        remaining_premises,
        "test_the_reference_is_the_written_out_formulas",
        OFF_MASK_TWIN,
    ),
    (
        remaining_premises,
        "test_each_mask_ratio_is_held_to_its_own_bound",
        OFF_MASK_TWIN,
    ),
    (
        remaining_premises,
        "test_only_the_off_mask_row_has_a_share_off_the_mask",
        OFF_MASK_TWIN,
    ),
)
"""Each statistic's own premise on the Runge-Kutta rows the twins are of, by the
Runge-Kutta tests' own checks, and the twin it is asserted on (``None``: a check
that walks the statistics rows, run over the line twin alone). The monitor's
guards are a split absorber's premise, which no twin has."""


@pytest.fixture
def as_twins(monkeypatch):
    """Let the Runge-Kutta premise checks read the twins.

    ``crystal_statistics_rows.case_of`` reads a twin's variant
    (:func:`case_of_twin`); the remaining checks' rows and their off-mask row id
    take the twins; the checks that walk the statistics rows walk the line twin.
    Each is restored after the test.
    """
    runge_kutta_case_of = statistics_rows.case_of

    def case_of(row: Row):
        if row in TWINS[:2]:
            return low_storage.case_of_twin(row)
        return runge_kutta_case_of(row)

    monkeypatch.setattr(statistics_rows, "case_of", case_of)
    monkeypatch.setattr(statistics_premises, "STATISTICS_ROWS", (BY_ID[LINE_TWIN],))
    for row_id in (REMAINING_TWIN, OFF_MASK_TWIN):
        monkeypatch.setitem(remaining_premises.ROWS, row_id, BY_ID[row_id])
    monkeypatch.setattr(remaining_premises, "OFF_MASK", OFF_MASK_TWIN)


@pytest.mark.medium
@pytest.mark.parametrize(
    ("module", "check", "twin"),
    [
        pytest.param(module, check, twin, id=f"{check} {twin or LINE_TWIN}")
        for module, check, twin in STATISTIC_PREMISES
    ],
)
@pytest.mark.usefixtures("as_twins")
def test_each_statistic_s_premise_holds_on_its_twin(module, check, twin):
    """The Runge-Kutta statistics rows' premises hold on the low-storage twins: the
    branch energies and the boxes differ, the margin shares and the account's
    channels clear their bounds, the monitor power sums to the energy, the zero and
    Nyquist bins are off the band, no peak is a tie and the line's is on the axis,
    the window and box edges are bins that hold content, each mask ratio is held to
    its own bound, and the reference is the written-out formulas."""
    function = getattr(module, check)
    if twin is None:
        function()
    elif module is statistics_premises:
        function(BY_ID[twin])
    else:
        function(twin)


def test_the_two_run_schedule_keys_two_tables_with_a_plane_at_the_change():
    """The schedule's steps are ``h`` and then ``h / 2``, keyed as two runs, and the
    run rung saves a plane where the second begins: a table built once and never
    rebuilt misses the second run's flows."""
    built = BY_ID["crystal low-storage line n_to/n_t 2 chi2+kerr two runs"].build()
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    steps = np.asarray(schedule.steps)
    long, short = low_storage.TWO_RUNS
    assert np.all(steps[:long] == steps[0])
    assert np.all(steps[long:] == 0.5 * steps[0])
    assert len(steps) == long + short
    keys = table_steps(schedule)
    assert len(set(keys.tolist())) == 2
    assert np.array_equal(faults.run_keys(schedule), keys)
    change = float(np.asarray(schedule.edges)[long])
    assert change in low_storage.run_planes(built)


@pytest.mark.parametrize("mode", low_storage.PROPAGATOR_MODES)
def test_a_low_storage_request_takes_each_propagator_mode(mode):
    """:func:`low_storage_request` builds any assembled row under each mode."""
    built = crystal_rows.built(crystal_rows.variant("line", "chi2+kerr"))
    request = low_storage.low_storage_request(built, propagator_mode=mode)
    assert request.stepper.propagator_mode == mode
    assert request.stepper.integrator == LowStorageRungeKutta()
    assert tuple(request.stepper.save_planes) == low_storage.run_planes(built)


# --- the bounds -----------------------------------------------------------------------

RUNGE_KUTTA_FAMILIES = {
    "crystal rows": crystal_rows.rows,
    "statistics rows": statistics_rows.statistics_rows,
    "remaining rows": crystal_remaining_rows.remaining_rows,
}


def test_the_runge_kutta_bounds_cover_every_rung():
    """:data:`START_BOUNDS` holds every rung of every crystal Runge-Kutta row."""
    expected = {
        (row.id, rung)
        for rows in RUNGE_KUTTA_FAMILIES.values()
        for row in rows()
        for rung in row.rungs
    }
    assert expected == set(START_BOUNDS)


@pytest.mark.medium
@pytest.mark.parametrize("family", list(RUNGE_KUTTA_FAMILIES))
def test_the_runge_kutta_bounds_are_unchanged(family):
    """Every crystal Runge-Kutta row's rung bound is its value before
    ``crystal_rows.field_bound`` took the evaluation count, to the bit
    (:data:`START_BOUNDS`, ``float.hex``)."""
    found: dict[tuple[str, str], str] = {}
    for row in RUNGE_KUTTA_FAMILIES[family]():
        built = row.build()
        for rung, bound_of in row.rungs.items():
            found[(row.id, rung)] = bound_of(built).hex()
    assert found == {key: START_BOUNDS[key] for key in found}


# --- the march written out ------------------------------------------------------------

WRITTEN_OUT = (
    ("crystal low-storage plane wave n_to/n_t 2 chi2+kerr", ("one_step", "steps")),
    ("crystal low-storage line n_to/n_t 2 chi2+kerr", ("one_step", "steps")),
    ("crystal low-storage cartesian 9x12 n_to/n_t 2 chi2+kerr", ("one_step", "steps")),
    ("crystal low-storage line n_to/n_t 2 chi2 Re D", ("one_step", "steps")),
    ("crystal low-storage line n_to/n_t 2 chi2+kerr two runs", ("steps",)),
    (
        "crystal low-storage line n_to/n_t 2 temporal in-stage",
        ("one_step", "steps", "run"),
    ),
    ("crystal low-storage line n_to/n_t 2 temporal split", ("steps", "run")),
    ("crystal low-storage line n_to/n_t 2 collar", ("steps", "run")),
    ("crystal low-storage line n_to/n_t 2 collar + temporal split", ("steps", "run")),
    ("crystal low-storage cutoff line temporal split", ("one_step",)),
)
"""Each row the written-out march is compared on, and its rungs: the field after one
step or the schedule's, the account (``absorbed_energy``) at the run's planes."""

WRITTEN_OUT_MEDIUM = frozenset(
    {
        "crystal low-storage line n_to/n_t 2 temporal in-stage",
        "crystal low-storage line n_to/n_t 2 temporal split",
        "crystal low-storage line n_to/n_t 2 collar",
        "crystal low-storage line n_to/n_t 2 collar + temporal split",
    }
)
"""The line rows whose comparison, with the account at the run's planes, is near a
second (``--durations``), past the fast tier's budget."""


def test_the_written_out_rows_are_low_storage_rows():
    assert len(WRITTEN_OUT) == 10
    assert {row_id for row_id, _ in WRITTEN_OUT} <= set(BY_ID)
    rows = {fault.row for fault in faults.FAULTS}
    assert rows <= {row_id for row_id, _ in WRITTEN_OUT}


@pytest.mark.parametrize(
    ("row_id", "rungs"),
    [
        pytest.param(
            row_id,
            rungs,
            id=row_id,
            marks=[pytest.mark.medium]
            if BY_ID[row_id].medium or row_id in WRITTEN_OUT_MEDIUM
            else [],
        )
        for row_id, rungs in WRITTEN_OUT
    ],
)
def test_the_written_out_rk4ip_is_the_reference_s_march(row_id, rungs):
    """The written-out march (``crystal_low_storage_faults.march``: the passes, the
    flows, the in-stage absorber's term, the mask, the split and the account) is the
    reference's (``NumpyLowStorage`` through a session) within each rung's bound
    (measured: at most 1.1e-4 of it, the split line after the steps)."""
    row = BY_ID[row_id]
    assert _holds(row, row.build())
    for rung in rungs:
        measured = faults.departure(row, rung)
        assert measured < 1.0, f"{rung}: {measured:.3g} bounds"


def test_the_fault_list_names_each_fault_once():
    names = [fault.name for fault in faults.FAULTS]
    assert len(names) == len(set(names)) == 12
    assert all(fault.rung in low_storage.LOW_STORAGE_RUNGS for fault in faults.FAULTS)


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(
            fault,
            id=fault.name,
            marks=[pytest.mark.medium] if BY_ID[fault.row].medium else [],
        )
        for fault in faults.FAULTS
    ],
)
def test_each_fault_moves_its_row_by_more_than_detection(fault):
    """Each fault of :data:`FAULTS` moves its row's compared quantity by more than
    ``DETECTION`` of the rung's bound (measured: 6.9e6 bounds at the least, the
    account without its end powers); a march that diverges is infinitely far."""
    row = faults.row_of(fault)
    assert _holds(row, row.build())
    measured = faults.factor(fault)
    assert measured > DETECTION, f"{fault.name}: {measured:.3g} bounds"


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
    absorber's rates scaled, both by the same factor."""
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    step = float(np.max(schedule.steps))
    peak = 2.0 * BEYOND / step
    if kind == "node":
        return with_node_rate(built.problem, peak)
    temporal = built.problem.responses.temporal_absorber
    assert temporal is not None, "the row has no temporal absorber"
    return _scaled_temporal(built.problem, peak / float(np.max(temporal)))


def _interval(kind: str, built: Built, problem: PropagationProblem) -> float:
    """Return ``h alpha_max / 2`` of `problem`'s in-stage collar on the row's steps."""
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    step = float(np.max(schedule.steps))
    if kind == "node":
        geometry = problem.transform.geometry
        assert geometry is not None and geometry.absorber_rate is not None
        return 0.5 * step * float(np.max(geometry.absorber_rate))
    temporal = problem.responses.temporal_absorber
    assert temporal is not None
    return 0.5 * step * float(np.max(temporal))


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
    assert math.isclose(_interval(kind, low, problem), BEYOND, rel_tol=1e-12)
    if kind == "temporal":
        before, after = low.problem.responses, problem.responses
        assert before.temporal_absorber is not None
        assert after.temporal_absorber is not None
        assert before.temporal_absorber_fine is not None
        assert after.temporal_absorber_fine is not None
        factor = float(np.max(after.temporal_absorber)) / float(
            np.max(before.temporal_absorber)
        )
        assert np.allclose(
            after.temporal_absorber_fine,
            factor * np.asarray(before.temporal_absorber_fine),
            rtol=1e-12,
            atol=0.0,
        )
    with pytest.raises(TranslationError, match=message):
        NumpyRefBackend(problem, low.run_request, grid=low.grid, options=low.options)
    runge_kutta = crystal_rows.built(case)
    problem = _beyond(kind, runge_kutta)
    assert math.isclose(_interval(kind, runge_kutta, problem), BEYOND, rel_tol=1e-12)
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
