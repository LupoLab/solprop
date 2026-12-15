# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal control rows' reference side: the weighted rows and the resumed rows.

``backends/crystal_control_rows.py`` builds them; these tests hold, with ``numpy_ref``
alone, what a comparison of another backend against them stands on. A weighted row
rejects a step, and its weights move its accepted steps away from both the unweighted
march's and the march at the uniform tolerance ``rtol * 0.01``, so a backend that
dropped the weights, or applied them as one scalar, would not take its steps. A run
resumed at a saved plane from the field and the account record saved there is the
unbroken run at every later plane, within the field's bound at the schedule's steps
and the account's own bound, on rows whose account at the resume plane is far above
that bound (SEP 8 section 6.6).
"""

import functools
import math

import numpy as np
import pytest

from backends import crystal_control_rows as control
from backends import crystal_statistics_rows as statistics_rows
from backends.crystal_cases import GRID
from solprop.backends.numpy_ref import NumpyRefBackend

WEIGHTED = [pytest.param(row, id=row.name) for row in control.weighted_rows()]
RESUMED = [pytest.param(row, id=row.name) for row in control.resumed_rows()]


def test_the_weights_tighten_the_second_harmonic_alone():
    """The weights are ``HARMONIC_WEIGHT`` on the band's active bins and 1 elsewhere;
    the band holds the launch's second harmonic and at least one active bin."""
    built = control.weighted_rows()[0].build()
    weights = control.weighted_controller(built).weights
    assert weights is not None
    active = np.asarray(GRID.active_mask)
    tightened = weights < 1.0
    assert control.harmonic_in_band()
    assert np.count_nonzero(tightened & active) == 7
    assert not np.any(tightened & ~active)
    assert set(np.unique(weights).tolist()) == {control.HARMONIC_WEIGHT, 1.0}


@pytest.mark.medium
@pytest.mark.parametrize("row", WEIGHTED)
def test_the_weighted_rows_reject_and_differ(row, record_property):
    """Each weighted row, an adaptive march from no start-up rule, rejects at least one
    step; its accepted steps differ by more than ``DIFFERS`` relative, in at least one
    step, from the same march's unweighted and from its march at ``rtol * 0.01``.

    The split row's request keeps the account. Medium: three adaptive marches a row,
    2 to 17 s (the 20 x 22 plane the longest)."""
    built = row.build()
    request = built.run_request
    controller = request.stepper.controller
    assert request.stepper.schedule is None
    assert not request.stepper.auto_init
    assert controller.weights is not None and controller.lag == 1
    assert ("absorbed_energy" in request.observation.stats.names) is row.account
    weighted = control.march(NumpyRefBackend, built)
    plain = control.march(
        NumpyRefBackend, control.with_controller(built, control.unweighted_controller())
    )
    uniform = control.march(
        NumpyRefBackend, control.with_controller(built, control.uniform_controller())
    )
    from_plain = control.largest_step_departure(weighted.steps, plain.steps)
    from_uniform = control.largest_step_departure(weighted.steps, uniform.steps)
    record_property("rejected", weighted.rejected)
    record_property("attempts", weighted.dz.size)
    record_property("from unweighted", from_plain)
    record_property("from uniform", from_uniform)
    assert weighted.rejected >= 1
    assert from_plain > control.DIFFERS
    assert from_uniform > control.DIFFERS


def test_the_resume_bound_is_the_account_s_own():
    """``ACCOUNT_RESUME_BOUND`` is the account's bound of the statistics rows, not a
    number of its own."""
    assert control.ACCOUNT_RESUME_BOUND is statistics_rows.account_bound


def test_the_resumed_rows_are_the_named_variants():
    """Six rows under ``RungeKutta`` (the line and the plane, each with the node
    collar, the in-stage temporal absorber and the split one on the cutoff
    configuration) and one low-storage row on the line's collar."""
    rows = control.resumed_rows()
    marches = [row.march for row in rows]
    assert marches.count("rk") == 6 and marches.count("low_storage") == 1
    (low,) = [row for row in rows if row.march == "low_storage"]
    assert low.case.kind == "line" and low.case.collar
    for kind in ("line", "cartesian"):
        cases = [
            row.case for row in rows if row.march == "rk" and row.case.kind == kind
        ]
        assert sorted(
            (case.collar, case.absorber, case.scheme, case.cutoff) for case in cases
        ) == [
            (False, "temporal", "nonlinear", False),
            (False, "temporal", "split_step", True),
            (True, "none", "nonlinear", False),
        ]


@pytest.mark.medium
@pytest.mark.parametrize("row", RESUMED)
def test_a_resumed_reference_run_is_the_unbroken_one(row, record_property):
    """The reference resumed at ``RESUME_PLANE`` from the field and the account record
    its unbroken run saved there is that run at every later plane: the field within
    the steps' field bound, the account's energies within ``ACCOUNT_RESUME_BOUND``, its
    start powers within ``start_power_bound``; and so is the account the resumed run
    reports at its own start. Within bounds, not to the bit.

    Premises (``resume_premises``): the resume plane inside the run; every channel the
    row has above a thousand bounds there; under the split the mask's removal above a
    hundred. A wrong record is held by ``test_a_wrong_record_is_outside_the_bound``.

    Medium: three marches of the row's schedule (the unbroken run, the account bound's
    states, the resumed run), 0.9 to 4.8 s a row.
    """
    built = row.build()
    whole = control.unbroken(NumpyRefBackend, built)
    found = control.resume_premises(row, built, whole)
    resumed = control.resumed(NumpyRefBackend, built, whole)
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    steps = len(schedule.steps)
    assert whole.accepted == steps
    assert (
        resumed.accepted
        == steps * (8 - control.PLANE_EIGHTHS[control.RESUME_PLANE]) // 8
    )
    assert sorted(resumed.fields) == list(
        range(control.RESUME_PLANE + 1, len(control.PLANE_EIGHTHS))
    )
    ratios = control.resume_ratios(built, resumed, whole)
    for name, value in found.items():
        record_property(f"{name} at the resume plane in bounds", value)
    for name, value in ratios.items():
        record_property(f"{name} ratio", value)
    assert all(math.isfinite(value) and value <= 1.0 for value in ratios.values()), (
        ratios
    )


FAULTS = [
    pytest.param(row, fault, id=f"{row}: {fault}")
    for row in control.FAULT_ROWS
    for fault in control.RECORD_FAULTS
]


@functools.cache
def _unbroken(name: str):
    (row,) = [one for one in control.resumed_rows() if one.name == name]
    built = row.build()
    return built, control.unbroken(NumpyRefBackend, built)


@pytest.mark.medium
@pytest.mark.parametrize(("row", "fault"), FAULTS)
def test_a_wrong_record_is_outside_the_bound(row, fault, record_property):
    """A resume handed a record with a planted fault (``RECORD_FAULTS``) lands outside
    the comparison's bounds by the sight ``FAULT_SIGHT`` states: more than
    ``DETECTION`` bounds, or ``LEAST_DETECTION`` for the mask's removal under the
    split; a fault the row cannot see moves nothing, exactly, for the reason stated.

    Medium: the unbroken run once a row, then one resumed run a fault (about 0.3 s).
    """
    built, whole = _unbroken(row)
    ratio = control.fault_ratio(NumpyRefBackend, built, whole, fault)
    sight, reason = control.FAULT_SIGHT[(row, fault)]
    record_property("ratio", ratio)
    if sight == control.UNSEEN:
        assert reason
        assert ratio == 0.0, (ratio, reason)
    else:
        assert isinstance(sight, float)
        assert ratio > sight, ratio


def test_every_fault_has_a_sight_on_every_fault_row():
    """``FAULT_SIGHT`` names every fault on every fault row, and nothing else."""
    assert set(control.FAULT_SIGHT) == {
        (row, fault) for row in control.FAULT_ROWS for fault in control.RECORD_FAULTS
    }
    names = {row.name for row in control.resumed_rows()}
    assert set(control.FAULT_ROWS) <= names


@pytest.mark.medium
@pytest.mark.parametrize("row", WEIGHTED)
def test_the_weights_move_a_checked_step_beyond_the_check_s_tolerance(
    row, record_property
):
    """On each weighted row, at one recorded attempt at least, the weighted march's step
    departs from the unweighted march's, and at one from the uniform march's, by more
    than ``WEIGHT_MARGIN`` (10) times the march check's step tolerance there, or the
    tolerance there is bit equality and the steps differ: so a backend that dropped
    the weights, or applied ``rtol * 0.01`` uniformly, fails the check at that
    attempt, which the check asserts with every other.

    Medium: three adaptive marches a row with a recording (2 to 20 s)."""
    found = control.weight_departures(row)
    recorded = control.WEIGHT_DEPARTURES[row.name]
    assert found.keys() == recorded.keys() == {"unweighted", "uniform"}
    for name, witness in found.items():
        record_property(f"{name} attempt", witness.attempt)
        record_property(f"{name} ratio", witness.ratio)
        assert 0 <= witness.attempt < control.RECORDED_ATTEMPTS
        assert witness.departure > control.DIFFERS
        assert witness.ratio > control.WEIGHT_MARGIN, (name, witness)
        # The recorded witness is one too, recomputed here: its attempt in the
        # recorded range, its ratio above the margin.
        expected = recorded[name]
        assert 0 <= expected.attempt < control.RECORDED_ATTEMPTS
        assert expected.ratio > control.WEIGHT_MARGIN
        if witness.attempt == expected.attempt:
            # Rounding allowance on recorded values across platforms (the error
            # norms behind a step are cancellations of the stages), not a bound of
            # the comparison: 1e-6 relative on the departure, 1e-3 on the tolerance.
            assert math.isclose(witness.departure, expected.departure, rel_tol=1e-6)
            assert math.isclose(witness.tolerance, expected.tolerance, rel_tol=1e-3)


@pytest.mark.medium
@pytest.mark.parametrize("row", control.FAULT_ROWS)
def test_start_powers_recomputed_at_the_resume_plane_are_the_saved_ones(row):
    """A resume that recomputed the start powers from the loaded state, instead of
    restoring the record's, would start from exactly the saved ones on the reference:
    the record's powers are those of the step's finished state, which is the saved
    field the resume loads. So that fault is not in ``RECORD_FAULTS``: on the
    reference it changes nothing, and on another backend its powers of the same state
    are held by ``start_power_bound`` at the start record.

    Medium: the row's unbroken run (about a second)."""
    built, whole = _unbroken(row)
    saved = whole.records[control.RESUME_PLANE]["start_powers"]
    assert list(control.recomputed_start_powers(built, whole)) == list(saved)
