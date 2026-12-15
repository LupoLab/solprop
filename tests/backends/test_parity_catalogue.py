# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Every row of the case catalogue on native against ``numpy_ref``, rung by rung.

The catalogue, its rungs and their bounds are ``tests/capability_routes.py`` and
``tests/parity_ladder.py``. A row is fast when it evaluates the source or takes one
step, medium when it marches its window, and slow when it says it is slow by cost.
The crystal route's control rows (``capability_routes.control_rows``) are held beside
them by their own comparisons: a weighted row's adaptive march attempt for attempt,
and a resumed row's run plane for plane after the plane it resumes from; each marches
the row, so each is medium.
"""

import pytest

import parity_ladder
from backends import crystal_control_rows as control
from backends.adams_source_cases import one_evaluation
from backends.planar_rows import without_responses
from capability_routes import catalogue, control_id, control_rows

solprop_native = pytest.importorskip("solprop_native")

from backends.test_native_crystal_absorber import (  # noqa: E402
    check_adaptive_march,
)


def _param(row: parity_ladder.Row):
    marks = [pytest.mark.filterwarnings(spec) for spec in row.quiet]
    if row.slow:
        marks.append(pytest.mark.slow)
    elif row.medium:
        marks.append(pytest.mark.medium)
    return pytest.param(row, id=row.id, marks=marks)


@pytest.mark.parametrize("row", [_param(row) for row in catalogue()])
def test_every_rung_agrees_with_the_reference(row, request):
    parity_ladder.check(solprop_native.NativeBackend, row, request)


# Medium: the argon capillary's translation takes about a second.
@pytest.mark.medium
def test_a_guard_that_switches_off_every_response_of_several_is_refused():
    """Kerr beside the plasma: removing both would let Kerr clear a plasma guard."""
    built = one_evaluation("envelope plasma")
    assert parity_ladder.responses_held(built.problem) == ("kerr", "envelope plasma")
    row = parity_ladder.Row(
        id="every response of two",
        why="The envelope plasma's source is the reference's.",
        axes={"response": "envelope plasma"},
        build=lambda: built,
        rungs={"source": lambda _: 1.0},
        switch_off=without_responses,
    )
    with pytest.raises(AssertionError, match=r"holds \('kerr', 'envelope plasma'\)"):
        parity_ladder.check(solprop_native.NativeBackend, row)


WEIGHTED = [
    pytest.param(row, id=control_id(row), marks=pytest.mark.medium)
    for row in control_rows()
    if isinstance(row, control.WeightedRow)
]
"""The weighted control rows."""

RESUMED = [
    pytest.param(row, id=control_id(row), marks=pytest.mark.medium)
    for row in control_rows()
    if isinstance(row, control.ResumedRow)
]
"""The resumed control rows, under the embedded pair and the low-storage march."""


@pytest.mark.parametrize("row", WEIGHTED)
def test_every_weighted_row_agrees_with_the_reference(row, record_property):
    """Each weighted row's adaptive march on native is the reference's: the same
    acceptances, each attempt's step and norm within the march check's tolerances,
    the end within ``field_bound(attempts)`` (``check_adaptive_march``, its premises
    asserted on the reference, the final landing under its own). The backends are
    built as the driver builds them, the split row's statistics bound."""
    built = row.build()
    assert built.run_request.stepper.controller.weights is not None
    check_adaptive_march(
        built.problem, built.run_request, record_property, grid=built.grid
    )


@pytest.mark.parametrize("row", RESUMED)
def test_every_resumed_row_continues_the_reference_s_run(row, record_property):
    """Each resumed row: a record the reference saved at the resume plane, resumed on
    native, continues the reference's unbroken run within the row's bounds
    (``crystal_control_rows.check_resumed``). Never compared to the bit: a resumed
    march evaluates again what the unbroken one recycles, or forms its flows for a
    shorter run."""
    control.check_resumed(row, solprop_native.NativeBackend, record_property)
