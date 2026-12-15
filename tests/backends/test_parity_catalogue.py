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
from backends import crystal_low_storage_rows as low_storage
from backends.adams_source_cases import one_evaluation
from backends.planar_rows import without_responses
from bounds import device_backend
from capability_routes import DEVICE_EXCLUDED, catalogue, control_id, control_rows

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
    readings = parity_ladder.check(solprop_native.NativeBackend, row, request)
    if row.id in low_storage.DRIVER_TWINS:
        # The driver twins' run rung reads the statistics between the planes, beside
        # the field.
        assert any(reading.rung.startswith("run ") for reading in readings)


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


ON_DEVICE = device_backend("native") != "none"
"""Whether the installed native build executes on an accelerator."""

HOST_MARCH = pytest.mark.skipif(
    ON_DEVICE,
    reason="the adaptive march check's premises hold at a CPU build's bound only: a "
    "device build compares a weighted row's norm (test_native_crystal_gpu.py)",
)
"""The weighted rows' march comparison, held on a CPU build."""

HOST_RESUME = pytest.mark.skipif(
    ON_DEVICE,
    reason="the row's premise holds at a CPU build's bound only "
    "(capability_routes.DEVICE_EXCLUDED)",
)
"""A resumed row a device build does not run, held on a CPU build."""

WEIGHTED = [
    pytest.param(row, id=control_id(row), marks=[pytest.mark.medium, HOST_MARCH])
    for row in control_rows()
    if isinstance(row, control.WeightedRow)
]
"""The weighted control rows."""

RESUMED = [
    pytest.param(
        row,
        id=control_id(row),
        marks=[pytest.mark.medium]
        + ([HOST_RESUME] if control_id(row) in DEVICE_EXCLUDED else []),
    )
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
    (``crystal_control_rows.check_resumed``), not to the bit: under a Runge-Kutta
    pair a resumed march evaluates again the stage the unbroken one recycles, and two
    backends' results are never compared to the bit. (Under the low-storage march a
    resumed native run is its unbroken run to the bit on a host build, plans pinned:
    its table is keyed by the step's position in the whole schedule, which a resumed
    request keeps, and it recycles no stage; ``test_native_crystal_resume.py``.)"""
    control.check_resumed(row, solprop_native.NativeBackend, record_property)
