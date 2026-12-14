# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal statistics rows catch the faults a native build could hold.

Each fault of ``backends.crystal_statistics_faults.FAULTS`` is emulated on
``numpy_ref``; these tests pin its measured movement in bounds on its row: a fault the
table says a row kills moves that row by more than a thousand bounds (and by the
table's floored figure), a marginal or structural-plus-row one by its figure, and a
fault the table says a row cannot see is exactly invisible there, its patch shown to
act. A fault on the ``driver_rung`` path moves the driver row's ``run`` and
``last_plane`` rungs, and a ``direct`` fault's reference side (:func:`direct
<backends.crystal_statistics_faults.direct>`) is the reference's own monitor. They
also hold what the emulation stands on: the ports of the monitor's power, split sums
and occupancy are the reference's, the native design's ``analytic_flux`` is the
reference's within a thousandth of its bound, the transverse rate is read per
column (the reference's side of ``P2``'s structural test), and a second run on one
reference workspace repeats its first's account bit for bit.

Each row is built, and its unfaulted readings measured, once per module in the
``built`` fixture's setup, so that no test's call carries a row's build.
"""

import numpy as np
import pytest

from backends import crystal_statistics_faults as faults
from backends import crystal_statistics_rows as rows
from bounds import gamma
from parity_ladder import DETECTION, LEAST_DETECTION, Built, Row

ROWS = {row.id: row for row in rows.statistics_rows()}

PIN = 1e-6
"""How far a pinned figure may move relatively across library versions. Measured
with the launch moved by 1e-15 (two seeds): every pinned figure moves by at most
6.5e-14 relatively, but ``L7`` (915 bounds, a difference of near-equal energies) by
3.1e-10; ``PIN`` is more than 3000 times that."""


def _pinned(found: float, figure: int) -> bool:
    """Whether `found` is the floored `figure`, within :data:`PIN` either side: an
    interval, not ``floor``, so that a value a rounding away from an integer cannot
    flip its floor."""
    return figure * (1.0 - PIN) <= found < (figure + 1) * (1.0 + PIN)


BUILT: dict[str, Built] = {}


@pytest.fixture(scope="module")
def built(request: pytest.FixtureRequest) -> Built:
    """The row of the test's ``built`` parameter, built and prepared once per module
    (kept across the fixture's instances, which pytest sets up again as the
    parameter changes)."""
    if request.param not in BUILT:
        BUILT[request.param] = faults.prepare(ROWS[request.param].build())
    return BUILT[request.param]


def _param(row_id: str, *values, name: str = ""):
    row: Row = ROWS[row_id]
    marks = [pytest.mark.medium] if row.medium else []
    ident = f"{name} {row_id}" if name else row_id
    return pytest.param(*values, row_id, id=ident, marks=marks)


def _entries(*kinds: str):
    return [
        _param(entry.row, entry, name=entry.name)
        for entry in faults.FAULTS
        if entry.kind in kinds
    ]


def _zeros():
    return [
        _param(row_id, entry, name=entry.name)
        for entry in faults.FAULTS
        for row_id in entry.zero_on
    ]


def _roundings():
    return [
        _param(row_id, entry, name=entry.name)
        for entry in faults.FAULTS
        for row_id in entry.rounding_on
    ]


def _monitored(split: bool):
    return [
        _param(row.id)
        for row in ROWS.values()
        if rows.case_of(row).monitor
        and (not split or rows.case_of(row).scheme == "split_step")
    ]


def _direct():
    return [
        _param(entry.direct_reading()[0], entry, name=entry.name)
        for entry in faults.FAULTS
        if "direct" in entry.paths
    ]


def test_the_table_holds_every_fault_once_with_a_class_its_figure_supports():
    names = [entry.name for entry in faults.FAULTS]
    assert len(names) == len(set(names))
    for entry in faults.FAULTS:
        if entry.kind == "killed":
            assert entry.figure >= DETECTION and entry.paths, entry.name
        elif entry.kind == "marginal":
            assert LEAST_DETECTION <= entry.figure < DETECTION, entry.name
        elif entry.kind == "structural+row":
            assert 0 < entry.figure < DETECTION and entry.test, entry.name
        else:
            assert entry.figure == 0 and entry.test and not entry.paths, entry.name
        assert entry.kind == "not measurable" or entry.row in ROWS, entry.name
        if entry.paths:
            # a reading of the monitor's is direct alone; a statistic's is on a rung
            direct = entry.key.startswith("monitor")
            assert direct == (entry.paths == ("direct",)), entry.name
        assert bool(entry.zero_on) == bool(entry.zero_why), entry.name
        assert bool(entry.rounding_on) == bool(entry.rounding_why), entry.name
        if "direct" in entry.paths:
            row_id, key, figure = entry.direct_reading()
            assert row_id in ROWS and key.startswith("monitor"), entry.name
            assert figure >= DETECTION, entry.name


@pytest.mark.parametrize(
    ("entry", "built"),
    _entries("killed", "marginal", "structural+row"),
    indirect=["built"],
)
def test_a_fault_moves_its_row_by_the_table_s_figure(entry: faults.Fault, built: Built):
    measured = faults.measure(entry.name, built)
    assert measured.calls > 0
    found = measured.factors[entry.key]
    assert _pinned(found, entry.figure), found
    if entry.kind == "killed":
        assert found > DETECTION


@pytest.mark.parametrize(("entry", "built"), _zeros(), indirect=["built"])
def test_a_fault_a_row_cannot_see_is_exactly_invisible_there(
    entry: faults.Fault, built: Built
):
    """Bit for bit, on any platform: the fault's change multiplies an exact zero or
    reads the same numbers there (the entry's ``zero_why``), its patch shown to act.
    Each held with the launch moved by 1e-15 too (three seeds, measured)."""
    measured = faults.measure(entry.name, built)
    assert measured.calls > 0, "the patch did not act"
    assert measured.factors
    flux = set()
    if entry.name in faults.MONITOR_FAULTS:
        # analytic_flux from the port's power: as without the fault, bit for bit
        flux = {key for key in measured.factors if key.endswith("analytic_flux")}
        unfaulted = faults.measure_flux("none", built).factors
        assert {key: measured.factors[key] for key in flux} == {
            key: unfaulted[key] for key in flux
        }
    moved = {k: v for k, v in measured.factors.items() if k not in flux and v != 0.0}
    assert not moved


@pytest.mark.parametrize(("entry", "built"), _roundings(), indirect=["built"])
def test_a_fault_a_row_sees_only_to_rounding_stays_within_it(
    entry: faults.Fault, built: Built
):
    """A fault whose patch takes another arithmetic path to the same value on a row
    moves its statistic there by less than rounding alone may
    (:func:`faults.invisible`), its patch shown to act. ``L9`` on the uniform
    in-stage row: 0 under NumPy 2.5.2, 2.33e-7 bounds under the oldest supported
    NumPy and here with the launch moved by 1e-15; the threshold is 0.029 bounds."""
    measured = faults.measure(entry.name, built)
    assert measured.calls > 0, "the patch did not act"
    threshold = faults.invisible(built, entry.key.removeprefix("steps "))
    # rounding alone sits inside the bound, far under the structural line
    assert threshold < 1.0
    moved = {key: value for key, value in measured.factors.items() if value != 0.0}
    assert all(value < threshold for value in moved.values()), (moved, threshold)


@pytest.mark.parametrize(("entry", "built"), _direct(), indirect=["built"])
def test_a_direct_fault_s_reference_side_is_the_reference_s_monitor(
    entry: faults.Fault, built: Built
):
    """:func:`direct` gives, on the row's states, the reference's own monitor result
    and the bound the fault's figure is measured in; the fault moves its reading by
    the figure (pinned)."""
    _, key, figure = entry.direct_reading()
    found = faults.measure(entry.name, built).factors[key]
    assert _pinned(found, figure), found
    assert found > DETECTION
    side = faults.direct(entry.name, built)
    monitor = built.run_request.boundary.monitor
    assert monitor is not None and monitor.columns is not None
    assert side.states and len(side.expected) == len(side.states)
    reading = key.removeprefix("monitor ")
    if side.call == "occupancy":
        crossing = built.problem.split_crossing
        assert crossing is not None
        assert side.bound == faults.occupancy_bound(built, faults._steps_bound(built))
        for state, expected in zip(side.states, side.expected, strict=True):
            assert np.array_equal(expected, crossing.occupancy(state, monitor.columns))
        return
    assert reading in side.labels and side.bound == faults.monitor_bound(built)
    for k, (state, expected) in enumerate(zip(side.states, side.expected, strict=True)):
        if side.call == "split sums":
            again = faults.SPLIT_SUMS(monitor, state, side.steps[k])
        else:
            power = faults.MONITOR_POWER(
                state, monitor.columns, monitor.weights.shape[1]
            )
            again = np.array([power.sum(), *(monitor.weights @ power)])
        np.testing.assert_array_equal(expected, again)


@pytest.mark.parametrize("built", [_param(faults.COLLAR)], indirect=True)
def test_the_transverse_rate_is_read_per_column_on_the_reference(built: Built):
    """``P2``'s structural test, the reference's side: on a state with content in one
    collar column alone, whose mirror's rate differs, the transverse channel is the
    hand value within the rounding bound, and the reversed index moves it by the
    table's floored figure, far more than a thousand bounds."""
    read = faults.transverse_column(built)
    rate = faults.tables_of(built).transverse_rate
    assert (read.column, read.mirror) == (15, 16)
    assert rate[read.column] > 0 and rate[read.mirror] > 0
    assert rate[read.mirror] != rate[read.column]
    assert np.count_nonzero(np.any(read.state, axis=(1, 2))) == 1
    assert abs(read.reference - read.hand) <= read.bound
    moved = abs(read.reversed - read.reference) / read.bound
    assert _pinned(moved, faults.TRANSVERSE_COLUMN_FIGURE), moved
    assert read.figure() > DETECTION


@pytest.mark.parametrize("built", _monitored(split=False), indirect=True)
def test_the_ported_monitor_power_and_split_sums_are_the_reference_s(built: Built):
    states = rows.reference_states(built)
    monitor = built.run_request.boundary.monitor
    assert monitor is not None
    columns = np.asarray(faults.tables_of(built).column_weight)
    for state in (states.launch, *(step.finished for step in states.steps)):
        np.testing.assert_array_equal(
            faults.monitor_power(state, columns, built.grid.n_t),
            faults.MONITOR_POWER(state, columns, built.grid.n_t),
        )
    if monitor.split:
        for step in states.steps:
            np.testing.assert_array_equal(
                faults.split_sums(monitor, step.before, step.dz),
                faults.SPLIT_SUMS(monitor, step.before, step.dz),
            )


@pytest.mark.parametrize("built", _monitored(split=True), indirect=True)
def test_the_ported_occupancy_is_the_reference_s_to_its_sum_s_rounding(built: Built):
    crossing = built.problem.split_crossing
    monitor = built.run_request.boundary.monitor
    assert crossing is not None and monitor is not None
    assert monitor.columns is not None
    states = rows.reference_states(built)
    for state in (states.launch, *(step.finished for step in states.steps)):
        expected = crossing.occupancy(state, monitor.columns)
        found = faults.occupancy(crossing.buckets, state, monitor.columns)
        assert np.max(np.abs(found - expected)) <= gamma(state.size) * np.sum(expected)


@pytest.mark.parametrize(
    "built",
    [
        _param(row.id)
        for row in ROWS.values()
        if "analytic_flux" in rows.case_of(row).stats
    ],
    indirect=True,
)
def test_the_native_design_s_flux_is_the_reference_s(built: Built):
    measured = faults.measure_flux("none", built)
    assert measured.calls > 0
    assert max(measured.factors.values()) < 1 / DETECTION


@pytest.mark.parametrize(
    "built",
    [_param(faults.IN_STAGE), _param(faults.COLLAR), _param(faults.SPLIT)],
    indirect=True,
)
def test_a_second_reference_run_on_one_workspace_repeats_the_first_s_account(
    built: Built,
):
    second, _ = faults.account(built, runs=2)
    first, _ = faults.account(built)
    np.testing.assert_array_equal(second, first)


@pytest.mark.parametrize(
    ("entry", "built"),
    [
        _param(faults.DRIVER, entry, name=entry.name)
        for entry in faults.FAULTS
        if "driver_rung" in entry.paths
    ],
    indirect=["built"],
)
def test_the_driver_s_rungs_carry_a_driver_rung_fault_through_the_flux(
    entry: faults.Fault, built: Built
):
    """``last_plane`` by more than 1000 bounds, ``run`` by as much or more."""
    fired = faults.Fired()
    found, raised = faults.driver_departures(
        built, faults.flux_replacements(entry.name, built, fired)
    )
    assert not raised and fired.calls > 0
    assert found["last_plane analytic_flux"] > DETECTION
    assert found["run analytic_flux"] >= found["last_plane analytic_flux"]
