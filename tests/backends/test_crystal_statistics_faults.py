# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal statistics rows catch the faults a native build could hold.

Each fault of ``backends.crystal_statistics_faults.FAULTS`` is emulated on
``numpy_ref``; these tests pin its measured movement in bounds on its row: a fault the
table says a row kills moves that row by more than a thousand bounds (and by the
table's floored figure), a marginal one by its figure, and a fault the table says a
row cannot see is exactly invisible there, its patch shown to act. They also hold what
the emulation stands on: the ports of the monitor's power, split sums and occupancy
are the reference's, the native design's ``analytic_flux`` is the reference's within a
thousandth of its bound, and a second run on one reference workspace repeats its
first's account bit for bit.
"""

import math

import numpy as np
import pytest

from backends import crystal_statistics_faults as faults
from backends import crystal_statistics_rows as rows
from bounds import gamma
from parity_ladder import DETECTION, LEAST_DETECTION, Built, Row

ROWS = {row.id: row for row in rows.statistics_rows()}
BUILT: dict[str, Built] = {}


def _built(row_id: str) -> Built:
    """Return the row's build, once per row in this module."""
    if row_id not in BUILT:
        BUILT[row_id] = ROWS[row_id].build()
    return BUILT[row_id]


def _param(row: Row, *values, name: str = ""):
    marks = [pytest.mark.medium] if row.medium else []
    ident = f"{name} {row.id}" if name else row.id
    return pytest.param(*values, id=ident, marks=marks)


def _entries(*kinds: str):
    return [
        _param(ROWS[entry.row], entry, name=entry.name)
        for entry in faults.FAULTS
        if entry.kind in kinds
    ]


def _zeros():
    return [
        _param(ROWS[row_id], entry, row_id, name=entry.name)
        for entry in faults.FAULTS
        for row_id in entry.zero_on
    ]


def _monitored(split: bool):
    return [
        _param(row, row.id)
        for row in ROWS.values()
        if rows.case_of(row).monitor
        and (not split or rows.case_of(row).scheme == "split_step")
    ]


def test_the_table_holds_every_fault_once_with_a_class_its_figure_supports():
    names = [entry.name for entry in faults.FAULTS]
    assert len(names) == len(set(names))
    for entry in faults.FAULTS:
        if entry.kind == "killed":
            assert entry.figure >= DETECTION, entry.name
        elif entry.kind == "marginal":
            assert LEAST_DETECTION <= entry.figure < DETECTION, entry.name
        else:
            assert entry.figure < LEAST_DETECTION and entry.test, entry.name
        assert entry.kind == "not measurable" or entry.row in ROWS, entry.name


@pytest.mark.parametrize("entry", _entries("killed", "marginal"))
def test_a_fault_moves_its_row_by_the_table_s_figure(entry: faults.Fault):
    measured = faults.measure(entry.name, _built(entry.row))
    assert measured.calls > 0
    found = measured.factors[entry.key]
    assert math.floor(found) == pytest.approx(entry.figure, rel=1e-6), found
    if entry.kind == "killed":
        assert found > DETECTION


@pytest.mark.parametrize(("entry", "row_id"), _zeros())
def test_a_fault_a_row_cannot_see_is_exactly_invisible_there(
    entry: faults.Fault, row_id: str
):
    built = _built(row_id)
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


@pytest.mark.parametrize("row_id", _monitored(split=False))
def test_the_ported_monitor_power_and_split_sums_are_the_reference_s(row_id: str):
    built = _built(row_id)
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


@pytest.mark.parametrize("row_id", _monitored(split=True))
def test_the_ported_occupancy_is_the_reference_s_to_its_sum_s_rounding(row_id: str):
    built = _built(row_id)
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
    "row_id",
    [
        _param(row, row.id)
        for row in ROWS.values()
        if "analytic_flux" in rows.case_of(row).stats
    ],
)
def test_the_native_design_s_flux_is_the_reference_s(row_id: str):
    measured = faults.measure_flux("none", _built(row_id))
    assert measured.calls > 0
    assert max(measured.factors.values()) < 1 / DETECTION


@pytest.mark.parametrize("row_id", [faults.IN_STAGE, faults.COLLAR, faults.SPLIT])
def test_a_second_reference_run_on_one_workspace_repeats_the_first_s_account(
    row_id: str,
):
    built = _built(row_id)
    second, _ = faults.account(built, runs=2)
    first, _ = faults.account(built)
    np.testing.assert_array_equal(second, first)


@pytest.mark.medium
@pytest.mark.parametrize("fault", ["M1", "M3", "M4", "M5a", "M5b", "M7"])
def test_the_driver_s_last_plane_carries_a_monitor_fault_through_the_flux(fault: str):
    built = _built("crystal line driver statistics")
    fired = faults.Fired()
    found, raised = faults.driver_departures(
        built, faults.flux_replacements(fault, built, fired)
    )
    assert not raised and fired.calls > 0
    assert found["last_plane analytic_flux"] > DETECTION
    assert found["run analytic_flux"] >= found["last_plane analytic_flux"]
