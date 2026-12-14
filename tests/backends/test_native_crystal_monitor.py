# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""The crystal route's boundary monitor and analytic flux on native (SEP 8).

**The power** (section 6.5). Native's monitor reads the cycle-averaged power ``P(t) =
(1/2) sum_c w_c sum_j |z_{j, c}(t)|^2`` of the state's analytic signal on the coarse
samples: on every statistics row, at the launch and each finished state of the
reference's march, it is the reference's ``crystal_monitor_power`` within
``monitor_bound`` at the loaded state's field bound, and ``epsilon_0 c dt sum_t P`` is
native's own energy (the seam ``crystal_energy``) to rounding, which ties the coarse
count's ``1 / n_t``, the half and the interior bins' factor of 2 to the energy's
weights (the end bins hold nothing on these rows: their factor is
``CrystalMonitor.TheEndBinsAreNotDoubled``'s). The
analytic flux ``epsilon_0 c max_t P`` is the reference's on every row through the
ladder, within ``statistic_rule``.

**The record** (SEP 21). On the monitor rows each reading (total, the four weighted
sums) at every state the reference's march read, each split's sums from the state
before it, and each occupancy are the reference's within the fault table's bounds
(``crystal_statistics_faults.direct``), and a run's whole record is the reference's.
The split sums are also checked against the host's formulas applied to native's own
power of the same state, the structural guard the parity comparison cannot carry. An
adaptive march whose step the monitor's crossing cap shortens takes the reference's
steps; a fixed schedule the cap would shorten is refused as the reference refuses
it; a guard share above the check's budget warns, and one above its stop level stops,
as the reference does.

**The refusals** (section 11). A monitor the route does not admit (a transverse edge,
column weights other than the tables', another grid kind) is refused by name with the
reference's own reason.
"""

import dataclasses
import functools
import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import parity_ladder
from backends import crystal_rows
from backends import crystal_statistics_faults as faults
from backends import crystal_statistics_rows as rows
from backends.crystal_cases import (
    GRID,
    LENGTH,
    make_crystal_problem,
    make_crystal_variant,
    with_launch_limit,
)
from backends.spatial_cases import make_problem
from bounds import gamma
from parity_ladder import Built, Row
from sessions.runs import bind_native_monitor, load_native, native_reading, run
from solprop.backends.crystal_statistics import (
    crystal_monitor_power,
    crystal_monitor_refusal,
)
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.session import Start
from solprop.constants import EPS0, C
from solprop.exceptions import BoundaryError, TranslationError
from solprop.fourier import energy_weights
from solprop.grid import FieldGrid, FreeGrid
from solprop.monitor import BoundaryCheck, BoundaryMonitor
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import crystal_tables_of
from solprop.translate.run_request import RunRequest, describe_run
from solprop.translate.validation import _refuse_split_crossing, validate_run
from solprop.transverse_monitor import TransverseEdge

solprop_native = pytest.importorskip("solprop_native")
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _lowering as lowering,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    session as native_session,
)
from solprop_native._core import (  # noqa: E402  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    _testing,
)

K = 0.5 * EPS0 * C
"""The energy's intensity factor, ``epsilon_0 c / 2``, W/(V/m)^2."""

SPLIT = "crystal line temporal split statistics"
MANY_BUCKETS = "crystal cutoff line temporal split many buckets statistics"
MONITOR_ROWS = (
    SPLIT,
    "crystal cartesian 9x12 temporal split statistics",
    "crystal line collar + temporal split statistics",
)
"""The split rows that run with a monitor."""


@functools.cache
def _rows() -> dict[str, Row]:
    return {row.id: row for row in rows.statistics_rows()}


def _params(names: tuple[str, ...] | None = None) -> list[object]:
    chosen = _rows() if names is None else {name: _rows()[name] for name in names}
    return [
        pytest.param(row, id=name, marks=[pytest.mark.medium] if row.medium else [])
        for name, row in chosen.items()
    ]


def _native(built: Built, request: RunRequest | None = None) -> Any:
    """A native backend on the built row, its crystal statistics bound with no
    mask-share warning, as the ladder and the driver bind them."""
    return parity_ladder._backend(NativeBackend, built, request)


def _read_states(built: Built) -> tuple[np.ndarray, ...]:
    states = rows.reference_states(built)
    return (states.launch, *(step.finished for step in states.steps))


def _columns(built: Built) -> np.ndarray:
    tables = crystal_tables_of(built.problem.route)
    assert tables is not None
    return np.asarray(tables.column_weight, dtype=float)


def _monitor(built: Built) -> BoundaryMonitor:
    monitor = built.run_request.boundary.monitor
    assert monitor is not None
    return monitor


def _power(workspace: Any) -> np.ndarray:
    """Native's ``P(t)`` of the loaded state, ``(n_t,)``, a host copy."""
    return np.array(_testing.crystal_monitor_power(workspace)).reshape(-1)


def _final_field(result: Any) -> np.ndarray:
    return np.asarray(result.fields[-1])


# -- the power -------------------------------------------------------------------------


@pytest.mark.parametrize("row", _params())
def test_the_monitor_power_is_the_reference_s(row: Row):
    """Native's ``P(t)`` of each state the reference's march read is the reference's
    within ``monitor_bound`` (which bounds ``P`` at any one sample) at the loaded
    state's field bound."""
    built = rows.cut(row, stats=()).build()
    columns, n_t = _columns(built), built.grid.n_t
    bound = rows.monitor_bound(built, crystal_rows.field_bound(0, built))
    native = _native(built)
    worst = 0.0
    try:
        for state in _read_states(built):
            workspace = load_native(native, state)
            found = _power(workspace)
            expected = crystal_monitor_power(state, columns, n_t)
            # Premise: the state has power.
            assert expected.max() > 0.0
            worst = max(worst, float(np.max(np.abs(found - expected))) / bound)
    finally:
        native.close()
    assert worst <= 1.0, worst


@pytest.mark.parametrize("row", _params())
def test_the_power_s_time_integral_is_the_energy(row: Row):
    """``epsilon_0 c dt sum_t P`` is native's own energy ``K sum w_c w_b |a|^2`` of the
    same loaded state (Parseval over the coarse samples: the pack's ``1 / n_t``, the
    half and the interior bins' factor of 2 against the energy's weights; the zero and
    Nyquist bins are empty on every row, so their factor is not seen here), within the
    rounding
    of the two sums and the transform, ``(gamma(n_columns n_omega + n_t) + 64 eps
    ceil(log2 n_t)) E``, fixed before the run."""
    built = rows.cut(row, stats=()).build()
    grid = built.grid
    weights = np.ascontiguousarray(energy_weights(grid.n_omega, grid.dt, kind="field"))
    rounding = gamma(int(np.prod(built.problem.shape)) + grid.n_t) + 64.0 * float(
        np.finfo(float).eps
    ) * math.ceil(math.log2(grid.n_t))
    native = _native(built)
    worst = 0.0
    try:
        for state in _read_states(built):
            workspace = load_native(native, state)
            power = _power(workspace)
            energy = _testing.crystal_energy(workspace, K, weights)
            assert energy > 0.0
            integral = EPS0 * C * grid.dt * float(np.sum(power))
            worst = max(worst, abs(integral - energy) / (rounding * energy))
    finally:
        native.close()
    assert worst <= 1.0, worst


@pytest.mark.parametrize("row", _params())
def test_analytic_flux_is_the_reference_s(row: Row):
    """``analytic_flux`` at the launch and after the steps, the row's monitor kept."""
    parity_ladder.check(NativeBackend, rows.cut(row, stats=("analytic_flux",)))


# -- the record ------------------------------------------------------------------------

_NATIVE_READINGS: dict[tuple[str, str], tuple[np.ndarray, ...]] = {}
"""Native's side of a direct call on a row, kept per worker: ``(row id, call)``."""


def _native_direct(
    name: str, direct: faults.Direct, built: Built
) -> tuple[np.ndarray, ...]:
    """Native's results of a direct call on the reference's states.

    ``"reading"``: the state loaded, the monitor bound, its reading's total and four
    weighted sums. ``"split sums"``: the state before the split loaded and handed to
    the finish with its step (``_testing.adopt``: the split's hook reads it and masks
    it itself), the reading's ``removed`` and four found sums. ``"occupancy"``: the
    state loaded, the monitor bound with the problem's crossing, the reading's
    occupancy.
    """
    key = (name, direct.call)
    if key in _NATIVE_READINGS:
        return _NATIVE_READINGS[key]
    native = _native(built)
    found: list[np.ndarray] = []
    try:
        if direct.call == "split sums":
            for state, dz in zip(direct.states, direct.steps, strict=True):
                workspace = load_native(native, state)
                monitor = bind_native_monitor(native, built.problem, _monitor(built))
                _testing.adopt(workspace, np.ascontiguousarray(state), dz)
                reading = native_reading(native, monitor)
                assert reading.found is not None
                found.append(np.array([reading.removed, *reading.found]))
        else:
            for state in direct.states:
                load_native(native, state)
                monitor = bind_native_monitor(native, built.problem, _monitor(built))
                reading = native_reading(native, monitor)
                if direct.call == "occupancy":
                    assert reading.occupancy is not None
                    found.append(np.asarray(reading.occupancy))
                else:
                    found.append(np.array([reading.total, *reading.regions]))
    finally:
        native.close()
    _NATIVE_READINGS[key] = tuple(found)
    return _NATIVE_READINGS[key]


def _direct_worst(built: Built, name: str, fault: str) -> float:
    """The largest departure of native's direct call from the reference's, in the
    fault table's bound."""
    direct = faults.direct(fault, built)
    found = _native_direct(name, direct, built)
    worst = 0.0
    for native_value, expected in zip(found, direct.expected, strict=True):
        assert native_value.shape == expected.shape
        worst = max(worst, float(np.max(np.abs(native_value - expected))))
    return worst / direct.bound


_DIRECT_FAULTS = tuple(
    entry
    for entry in faults.FAULTS
    if entry.name[0] in "MQO" and "direct" in entry.paths
)


@pytest.mark.parametrize(
    "fault", [pytest.param(entry, id=entry.name) for entry in _DIRECT_FAULTS]
)
def test_the_monitor_s_direct_call_is_the_reference_s(fault: faults.Fault):
    """Each fault of the monitor's table with a direct path: native's call on the
    fault's row and states is the reference's within the table's bound, where the
    fault moves it by the table's figure (1000 bounds or more)."""
    name, _, figure = fault.direct_reading()
    assert figure >= 1000
    worst = _direct_worst(rows.cut(_rows()[name], stats=()).build(), name, fault.name)
    assert worst <= 1.0, (fault.name, worst)


@pytest.mark.parametrize("row", _params(MONITOR_ROWS))
def test_the_monitor_record_is_the_reference_s_step_by_step(row: Row):
    """Every reading the monitor takes on the row (total and four weighted sums at the
    launch and each finished state; ``removed`` and the four found sums at each
    split) is the reference's within ``monitor_bound``, and a whole run's record is
    the reference's: its counts and positions exactly, each share within the shares'
    movement under ``monitor_bound`` ``m``: ``(steps + 2) m / E_0`` for a sum over
    the run's splits, ``2 m / (E_min - m)`` for one reading's share, ``E_0`` and
    ``E_min`` the launch's and the least reading's ``sum_t P``; the launch energy
    within ``m`` in the record's units."""
    built = rows.cut(row, stats=()).build()
    for fault in ("M3", "Q2"):
        assert _direct_worst(built, row.id + " (cut)", fault) <= 1.0
    records: list[dict[str, object]] = []
    for backend_class in (NumpyRefBackend, NativeBackend):
        backend = parity_ladder._backend(backend_class, built)
        record: dict[str, object] = {}
        run(backend, built.problem, built.run_request, monitor=record, owns=True)
        records.append(record)
    reference, native = records
    _assert_records_agree(built, reference, native)


def _assert_records_agree(
    built: Built,
    reference: dict[str, object],
    native: dict[str, object],
    *,
    positions: float = 0.0,
) -> None:
    """Assert native's whole monitor record is the reference's on the built row: its
    counts exactly, its positions (where a guard peaked) within `positions` relative,
    exactly by default, each share within the shares' movement under
    ``monitor_bound`` (the docstring of
    :func:`test_the_monitor_record_is_the_reference_s_step_by_step`), the launch
    energy within that bound in the record's units. A fixed schedule's positions are
    its edges on both backends; an adaptive march's are sums of steps that agree only
    to the controller's rounding."""
    assert reference.keys() == native.keys()
    bound = faults.monitor_bound(built)
    totals = [
        float(np.sum(rows.monitor_power(state, built))) for state in _read_states(built)
    ]
    steps = len(rows.reference_states(built).steps)
    one = 2.0 * bound / (min(totals) - bound)
    summed = (steps + 2) * bound / totals[0]
    shares = {
        "launch_guard_low": one,
        "launch_guard_high": one,
        "launch_collar": one,
        "guard_low_max": one,
        "guard_high_max": one,
        "collar_max": one,
        "raw_guard_max": one,
        "removed_fraction": summed,
        "removed_signed": summed,
        "raw_removed_fraction": summed,
    }
    # The launch energy is the launch's sum_t P in the record's own units.
    launch = reference["launch_energy"]
    assert isinstance(launch, float)
    shares["launch_energy"] = launch / totals[0] * bound
    for key, expected in reference.items():
        value = native[key]
        if key == "planes":
            _compare_planes(expected, value, one, summed)
        elif key in shares:
            assert isinstance(expected, float) and isinstance(value, float)
            assert abs(value - expected) <= shares[key], (key, value, expected)
        elif key in {"guard_low_at", "guard_high_at"} and expected is not None:
            assert isinstance(expected, float) and isinstance(value, float)
            assert abs(value - expected) <= positions * abs(expected), key
        else:
            assert value == expected, key


def _compare_planes(expected: Any, value: Any, one: float, summed: float) -> None:
    """The record's readings at the save planes: their positions exactly, each share
    within one reading's movement, the removed fraction within the run's."""
    assert isinstance(expected, dict) and isinstance(value, dict)
    assert expected.keys() == value.keys()
    for key, reference in expected.items():
        native = value[key]
        if key == "z":
            assert native == reference
            continue
        tolerance = summed if "removed" in key else one
        difference = np.abs(np.asarray(native, float) - np.asarray(reference, float))
        assert np.all(difference <= tolerance), (key, native, reference)


def test_the_split_sums_are_the_host_s_from_the_monitor_power():
    """Native's ``[taken, sum half, three found]`` are the host's formulas on native's
    own ``P`` of the same state, within ``gamma(n_t + 8) sum_t P``.

    Structural, and the deciding check of the split sums: a split account read from the
    real signal's power (the other routes' monitor) moves the parity comparison by only
    5.7 to 17 bounds for ``removed`` and 2.8 to 8.6 for ``found`` (on the fault
    table's row, 22 bounds for ``taken`` and 11 for ``found``, the band sums 2.0e7),
    below the ladder's least guard of 100. This test
    and the GoogleTest ``CrystalMonitor.TheSplitSumsAreFormedBeforeTheFactor`` carry
    the guard: the state ``S`` is the row's launch, loaded on the sample mask, and
    handed to the finish with a step (``_testing.adopt``), so that the masked state
    before the split is ``S`` itself; native's ``P`` of ``S`` is read before.
    """
    built = rows.cut(_rows()[SPLIT], stats=()).build()
    monitor = _monitor(built)
    states = rows.reference_states(built)
    dz = float(states.steps[0].dz)
    native = _native(built)
    try:
        workspace = load_native(native, states.launch)
        power = _power(workspace)
        bound_monitor = bind_native_monitor(native, built.problem, monitor)
        _testing.adopt(workspace, np.ascontiguousarray(states.launch), dz)
        reading = native_reading(native, bound_monitor)
    finally:
        native.close()
    assert reading.found is not None
    rate = monitor.weights[3]
    half = power * np.exp(-0.5 * rate * dz)
    expected = np.array(
        [power @ -np.expm1(-rate * dz), half.sum(), *(monitor.weights[:3] @ half)]
    )
    found = np.array([reading.removed, *reading.found])
    # Premise: the split takes something.
    assert expected[0] > 0.0
    bound = gamma(built.grid.n_t + 8) * float(np.sum(power))
    assert np.max(np.abs(found - expected)) <= bound, (found - expected) / bound


@pytest.mark.parametrize("name", [SPLIT, MANY_BUCKETS])
def test_occupancy_is_the_reference_s(name: str):
    """The occupancy per walk-off bucket at each state the march read is
    ``SplitCrossing.occupancy`` with the monitor's columns, within the table's
    ``occupancy_bound``; on the many-buckets row at least 16 buckets hold light."""
    built = rows.cut(_rows()[name], stats=()).build()
    assert _direct_worst(built, name, "O1") <= 1.0
    found = _native_direct(name, faults.direct("O1", built), built)
    least = 16 if name == MANY_BUCKETS else 1
    assert max(int(np.count_nonzero(value)) for value in found) >= least


# -- the crossing clamp ----------------------------------------------------------------


def _clamp_fixture() -> tuple[Any, PropagationProblem, RunRequest, float]:
    """The cutoff line's split with its monitor, its launch limit raised four times
    (``with_launch_limit``). On the assembled split rows the cap the monitor reads
    never falls below the launch limit (measured on the reference), so the launch
    limit binds and never the cap; raised, the cap binds. Returns the variant, the
    raised problem, the request and the launch limit, m."""
    case = crystal_rows.cutoff_variant(
        "line", absorber="temporal", scheme="split_step", monitor=True
    )
    problem, request = make_crystal_variant(case)
    crossing = problem.split_crossing
    assert crossing is not None
    return case, with_launch_limit(problem, 4.0), request, crossing.launch_limit


def _march(
    backend_class: type, built: Built, problem: PropagationProblem, request: RunRequest
) -> tuple[Any, np.ndarray]:
    marching = dataclasses.replace(built, problem=problem, run_request=request)
    backend = parity_ladder._backend(backend_class, marching, request)
    result = run(backend, problem, request, owns=True)
    return result.joined[0], _final_field(result)


STEP_TOLERANCE = 1e-9
"""How far, relative, native's step may sit from the reference's on an adaptive march.

Not a rounding bound: the steps are measured to agree within 2e-13 on these marches,
and the records' guard positions, sums of these steps, are held to the same 1e-9."""

DECISION_MARGIN = 2.0
"""The factor by which each decision must clear what the tolerances can move."""


def _assert_same_steps(reference: Any, native: Any) -> None:
    """Assert native takes the reference's accepted and rejected trials, each step
    within :data:`STEP_TOLERANCE` relative.

    A trial is accepted when its error norm ``e`` is at most one. In the controller's
    model ``e`` goes as ``dz^5`` (the estimator's order plus one), so a step within
    the tolerance moves ``log e`` by at most ``5 STEP_TOLERANCE``; the norm's own
    arithmetic is allowed as much again. Native's norms are asserted within that
    allowance, ``10 STEP_TOLERANCE`` in the logarithm, and the premise on the
    reference is that every trial's ``|log e|`` exceeds it :data:`DECISION_MARGIN`
    times: then no decision sits near enough to its threshold for another build's
    rounding to flip it, and the same acceptances follow from the norms.

    A trial with no nonlinear response (the cutoff configuration) has every stage
    exactly zero, so its norm is exactly zero on any build: ``log e`` is ``-inf``, its
    decision infinitely clear, and native's norm must be zero too.
    """
    order = 5
    norms = np.asarray(reference.error_norm, dtype=float)
    native_norms = np.asarray(native.error_norm, dtype=float)
    assert np.all(norms >= 0.0) and np.all(native_norms >= 0.0)
    allowance = 2 * order * STEP_TOLERANCE
    with np.errstate(divide="ignore"):
        logs, native_logs = np.log(norms), np.log(native_norms)
    clearance = float(np.min(np.abs(logs)))
    assert clearance > DECISION_MARGIN * allowance, (
        f"a decision is {clearance:.3g} from its threshold in log e"
    )
    accepted = np.asarray(reference.accepted)
    dz = np.asarray(reference.dz)
    native_dz = np.asarray(native.dz)
    assert native_dz.shape == dz.shape and native_norms.shape == norms.shape
    exact = native_norms == norms
    assert np.all(exact | (norms > 0.0))
    gaps = np.abs(native_logs[~exact] - logs[~exact])
    assert np.all(gaps <= allowance), float(np.max(gaps))
    assert np.array_equal(np.asarray(native.accepted), accepted)
    assert np.max(np.abs(native_dz - dz) / dz) <= STEP_TOLERANCE


def test_an_adaptive_march_under_the_split_with_a_monitor_takes_the_reference_s_steps():
    """An adaptive start at 3.5 launch limits on :func:`_clamp_fixture`: on the
    reference the longest accepted step is at most the limit with the monitor and
    longer without it (the control), so the monitor's cap shortened the proposals;
    native takes the same accepted and rejected steps, its norms and steps as
    :func:`_assert_same_steps` holds them, every decision clear of its threshold on
    the reference, and ends within the row's field bound at its step count."""
    case, raised, request, limit = _clamp_fixture()
    built = crystal_rows.built(case)
    stepper = dataclasses.replace(
        request.stepper, schedule=None, dz_init=3.5 * limit, dz_max=LENGTH
    )
    adaptive = describe_run(
        stepper, stats=StatsSpec(), monitor=request.boundary.monitor
    )
    validate_run(raised, adaptive)
    reference, reference_field = _march(NumpyRefBackend, built, raised, adaptive)
    accepted = np.asarray(reference.accepted)
    dz = np.asarray(reference.dz)
    unwatched = describe_run(stepper, stats=StatsSpec(), monitor=None)
    control, _ = _march(NumpyRefBackend, built, raised, unwatched)
    # Premise: the cap shortened the proposals.
    assert float(np.max(dz[accepted])) <= limit
    assert float(np.max(np.asarray(control.dz)[np.asarray(control.accepted)])) > limit
    native, native_field = _march(NativeBackend, built, raised, adaptive)
    _assert_same_steps(reference, native)
    bound = crystal_rows.field_bound(int(np.count_nonzero(accepted)), built)
    peak = float(np.max(np.abs(reference_field)))
    assert np.max(np.abs(native_field - reference_field)) <= bound * peak


CAP_SCALE = 0.1
"""The crossing's factor (and so its launch limit) scaled on the line collar + split.

Its launch limit, 1.54e-4 m, exceeds the crystal (1e-4 m), so its monitor's cap never
binds; scaled by 0.1 the cap at the launch's check is 1.54e-5 m, below the controller's
first proposal (the crystal's length) and above the steps it accepts (8.6e-6 m,
measured on the reference): the cap shortens the first trials, which the controller
still rejects, and so moves every step that follows."""


def _adaptive(
    backend_class: type, built: Built, problem: PropagationProblem, request: RunRequest
) -> tuple[Any, np.ndarray, dict[str, np.ndarray], dict[str, object]]:
    """The run's step history, final field, last statistics and monitor record."""
    marching = dataclasses.replace(built, problem=problem, run_request=request)
    backend = parity_ladder._backend(backend_class, marching, request)
    record: dict[str, object] = {}
    result = run(backend, problem, request, monitor=record, owns=True)
    last = result.observations[-1]
    assert last.z == LENGTH
    statistics = {name: np.asarray(value) for name, value in last.stats.items()}
    return result.joined[0], _final_field(result), statistics, record


@pytest.mark.medium
def test_the_three_features_together_take_the_reference_s_adaptive_steps():
    """Every statistic, the account and a bound monitor whose cap binds, in one
    adaptive run under the split: native takes the reference's steps and its results
    are the reference's.

    The line collar + temporal split row, uncut (every statistic the rows compare, the
    node collar's and the split's account, the monitor), marched adaptively from a
    first proposal of the crystal's length with the crossing scaled by
    :data:`CAP_SCALE`. Premises on the reference: a trial was rejected, and the
    monitor's cap shortened the first proposal (without the monitor the first trial is
    the crystal's length). Native: the same accepted and rejected trials, its norms
    and steps as :func:`_assert_same_steps` holds them; the final field within the
    row's field bound at the accepted count; each statistic at the end, the account
    among them, within ``statistic_rule`` at that bound; the monitor's whole record
    within its bounds. The bounds read the reference's states along the accepted
    steps, replayed as a fixed schedule on the scaled problem.
    """
    built = _rows()["crystal line collar + temporal split statistics"].build()
    crossing = built.problem.split_crossing
    assert crossing is not None
    scaled = dataclasses.replace(
        crossing,
        factor=crossing.factor * CAP_SCALE,
        launch_limit=crossing.launch_limit * CAP_SCALE,
    )
    problem = dataclasses.replace(built.problem, split_crossing=scaled)
    stepper = dataclasses.replace(
        built.run_request.stepper, schedule=None, dz_init=LENGTH, dz_max=LENGTH
    )
    stats = built.run_request.observation.stats
    monitor = built.run_request.boundary.monitor
    assert set(stats.names) == set(rows.COMPARED_STATISTICS) and monitor is not None
    adaptive = describe_run(stepper, stats=stats, monitor=monitor)
    validate_run(problem, adaptive)
    reference, reference_field, expected, reference_record = _adaptive(
        NumpyRefBackend, built, problem, adaptive
    )
    accepted = np.asarray(reference.accepted)
    dz = np.asarray(reference.dz)
    control, _, _, _ = _adaptive(
        NumpyRefBackend,
        built,
        problem,
        describe_run(stepper, stats=StatsSpec(), monitor=None),
    )
    # Premises: a rejected trial, and the cap shortened the first proposal.
    assert np.count_nonzero(~accepted) >= 1
    assert math.isclose(dz[0], scaled.launch_limit, rel_tol=1e-12)
    assert np.asarray(control.dz)[0] == LENGTH > dz[0]
    native, native_field, found, native_record = _adaptive(
        NativeBackend, built, problem, adaptive
    )
    _assert_same_steps(reference, native)
    replay = dataclasses.replace(
        built,
        problem=problem,
        run_request=describe_run(
            dataclasses.replace(stepper, schedule=FixedSchedule(dz[accepted])),
            stats=stats,
            monitor=monitor,
        ),
    )
    steps = int(np.count_nonzero(accepted))
    field_bound = crystal_rows.field_bound(steps, replay)
    states = rows.reference_states(replay)
    peak = float(np.max(np.abs(reference_field)))
    # Premise: the replay's states are the adaptive run's.
    assert np.max(np.abs(states.steps[-1].finished - reference_field)) <= (
        field_bound * peak
    )
    assert np.max(np.abs(native_field - reference_field)) <= field_bound * peak
    assert found.keys() == expected.keys()
    for name, value in expected.items():
        rule = rows.statistic_rule(replay, name, field_bound)
        assert rule.absolute
        assert np.max(np.abs(found[name] - value)) < rule.bound, name
    # Premise: the account holds something on both channels.
    account = expected["absorbed_energy"]
    assert np.all(account > 1000 * rows.account_bound(replay, field_bound))
    # Where a guard peaked: a sum of steps, each within the step tolerance.
    _assert_records_agree(
        replay, reference_record, native_record, positions=STEP_TOLERANCE
    )


def test_a_fixed_schedule_the_crossing_would_shorten_is_refused_as_the_reference_refuses():  # noqa: E501
    """Steps of twice the launch limit on :func:`_clamp_fixture`: the raised limit's
    assembly check passes them (the bare limit's refuses them before any backend),
    and the monitor's cap at the launch's check stops both backends with the
    reference's ``BoundaryError`` and its text."""
    case, raised, request, limit = _clamp_fixture()
    count = math.ceil(LENGTH / (2 * limit))
    schedule = FixedSchedule.uniform(0.0, LENGTH, LENGTH / count)
    crossing = raised.split_crossing
    assert crossing is not None
    with pytest.raises(TranslationError):
        _refuse_split_crossing(
            dataclasses.replace(crossing, launch_limit=limit), schedule
        )
    _refuse_split_crossing(crossing, schedule)
    fixed = describe_run(
        dataclasses.replace(
            request.stepper, schedule=schedule, dz_init=LENGTH / count, dz_max=LENGTH
        ),
        stats=StatsSpec(),
        monitor=request.boundary.monitor,
    )
    built = crystal_rows.built(case)
    messages = []
    for backend_class in (NumpyRefBackend, NativeBackend):
        with pytest.raises(BoundaryError, match="crossing limit fell to") as error:
            _march(backend_class, built, raised, fixed)
        messages.append(str(error.value))
    assert messages[0] == messages[1]


# -- the alarm -------------------------------------------------------------------------


def _with_monitor(request: RunRequest, monitor: BoundaryMonitor) -> RunRequest:
    return dataclasses.replace(
        request, boundary=dataclasses.replace(request.boundary, monitor=monitor)
    )


def test_a_guard_share_above_the_check_s_levels_warns_and_stops_as_the_reference_s():
    """The alarm. On the line split row the launch holds 0.156 of its energy in the
    high guard (a square root of 0.395): under a budget of 0.2 both backends warn
    once with the reference's text and run on; under a budget of 0.03 (a stop level
    of 0.3) both stop at the launch's check with the reference's ``BoundaryError``."""
    built = rows.cut(_rows()[SPLIT], stats=()).build()
    monitor = _monitor(built)
    warned: list[list[str]] = []
    for backend_class in (NumpyRefBackend, NativeBackend):
        request = _with_monitor(
            built.run_request,
            dataclasses.replace(monitor, check=BoundaryCheck(budget=0.2)),
        )
        backend = parity_ladder._backend(backend_class, built, request)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run(backend, built.problem, request, owns=True)
        warned.append(
            [str(item.message) for item in caught if "guard" in str(item.message)]
        )
    assert len(warned[0]) == 1
    assert warned[0] == warned[1]
    stopped = []
    for backend_class in (NumpyRefBackend, NativeBackend):
        request = _with_monitor(
            built.run_request,
            dataclasses.replace(monitor, check=BoundaryCheck(budget=0.03)),
        )
        backend = parity_ladder._backend(backend_class, built, request)
        with pytest.raises(BoundaryError) as error:
            run(backend, built.problem, request, owns=True)
        stopped.append(str(error.value))
    assert stopped[0] == stopped[1]


# -- without the monitor, and a probe --------------------------------------------------


def test_a_split_run_without_a_monitor_is_the_reference_s_and_keeps_no_record():
    """The line split row without its monitor: native's final field is the
    reference's within the row's field bound, and the run keeps no record."""
    built = rows.cut(_rows()[SPLIT], stats=(), monitor=False).build()
    assert built.run_request.boundary.monitor is None
    fields = []
    for backend_class in (NumpyRefBackend, NativeBackend):
        backend = parity_ladder._backend(backend_class, built)
        record: dict[str, object] = {}
        result = run(
            backend, built.problem, built.run_request, monitor=record, owns=True
        )
        assert record == {}
        fields.append(_final_field(result))
    steps = len(rows.reference_states(built).steps)
    bound = crystal_rows.field_bound(steps, built) * float(np.max(np.abs(fields[0])))
    assert np.max(np.abs(fields[1] - fields[0])) <= bound


def test_a_probe_before_the_run_leaves_the_monitor_s_record_unchanged():
    """A timing probe (a trial and a field read-back) between two runs of one
    backend: the second run's record is the first's bit for bit. Exact by
    construction: the same workspace, plans and operations on the same launch, and a
    probe's load unbinds the monitor, so nothing of its trial reaches what the splits
    removed. Its premise holds whatever ``SOLPROP_CALIBRATION`` says: no second
    workspace is built, so no plan is made between the two runs and no stored FFTW
    plan can enter one of them alone."""
    built = rows.cut(_rows()[SPLIT], stats=()).build()
    backend = _native(built)
    try:
        first: dict[str, object] = {}
        run(backend, built.problem, built.run_request, monitor=first)
        probe = backend.timing_probe(Start.entrance(built.problem))
        probe.trial()
        probe.field()
        second: dict[str, object] = {}
        run(backend, built.problem, built.run_request, monitor=second)
    finally:
        backend.close()
    assert first == second


# -- the refusals ----------------------------------------------------------------------


def _admitted(problem: PropagationProblem) -> BoundaryMonitor:
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    return BoundaryMonitor.build(
        GRID, None, BoundaryCheck(), columns=np.asarray(tables.column_weight)
    )


def _columns_altered(monitor: BoundaryMonitor) -> BoundaryMonitor:
    columns = np.array(monitor.columns, dtype=float)
    columns[0] *= 1.5
    return dataclasses.replace(monitor, columns=columns)


def _transverse(monitor: BoundaryMonitor) -> BoundaryMonitor:
    # The refusal reads the edge only as present.
    return dataclasses.replace(monitor, transverse=object.__new__(TransverseEdge))


def _other_kind(monitor: BoundaryMonitor) -> BoundaryMonitor:
    return dataclasses.replace(
        monitor, kind="envelope" if monitor.kind != "envelope" else "field"
    )


REFUSED: dict[str, tuple[Callable[[BoundaryMonitor], BoundaryMonitor], str]] = {
    "transverse edge": (_transverse, "watches the time window's edges only"),
    "columns altered": (_columns_altered, "with the tables' column weights"),
    "another kind": (_other_kind, "with the tables' column weights"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_monitor_the_route_does_not_admit_is_refused_by_name(case: str):
    """Each fires with ``crystal_monitor_refusal``'s own reason where the request is
    lowered and by the session's own check; the admitted monitor is not refused."""
    problem, request = make_crystal_problem("line")
    admitted = _admitted(problem)
    assert lowering.crystal_refusal(problem, _with_monitor(request, admitted)) is None
    change, wording = REFUSED[case]
    monitor = change(admitted)
    asked = _with_monitor(request, monitor)
    reason = lowering.crystal_refusal(problem, asked)
    expected = crystal_monitor_refusal(monitor, problem)
    assert reason is not None and expected is not None
    assert wording in expected
    assert reason == (
        f"solprop-native's crystal route does not run this boundary monitor: {expected}"
    )
    assert native_session.refusal(problem, asked) == reason


def test_the_analytic_flux_is_admitted():
    """The route's monitor statistic lowers."""
    problem, request = make_crystal_problem("plane_wave")
    asked = request.for_run(stats=StatsSpec(names=("analytic_flux",)))
    assert lowering.crystal_refusal(problem, asked) is None


# -- the ledger ------------------------------------------------------------------------


def test_the_monitor_s_ledger_row_is_its_views_on_the_crystal_route_alone():
    """On a crystal line the row holds the rows ``(2 chunk, n_t)`` complex and ``P``,
    ``32 chunk n_t + 8 n_t`` B, before any run; on another route it is 0."""
    problem, request = make_crystal_problem("line")
    native = NativeBackend(problem, request, grid=GRID)
    try:
        ledger = native.memory_ledger()
        chunk = native.node_chunk
    finally:
        native.close()
    assert ledger["crystal_monitor_rows"] == 32 * chunk * GRID.n_t + 8 * GRID.n_t
    grid = FieldGrid.from_limits(1e-4, 800e-9, (600e-9, 1.2e-6), 150e-15)
    space = FreeGrid(4e-4, 8, 5e-4, 8, collar_fraction=0)
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 100e-6
    )
    initial = pulse.build(grid, space, medium=SpatialMedium()) * grid.active_mask
    other, other_request = make_problem(grid, space, initial, [])
    plain = NativeBackend(other, other_request)
    try:
        assert plain.memory_ledger()["crystal_monitor_rows"] == 0
    finally:
        plain.close()
