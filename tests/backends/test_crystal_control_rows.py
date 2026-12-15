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

import math

import numpy as np
import pytest

import parity_ladder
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
    assert np.count_nonzero(tightened & active) >= 1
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
    start powers within ``start_power_bound``. Within bounds, not to the bit.

    Premises (``resume_premises``): the resume plane inside the run; every channel the
    row has above a thousand bounds there; under the split the mask's removal non-zero.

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
    # The guard of the comparison: a resume that restarted the account at zero would
    # be the unbroken account less the resume plane's, more than a thousand bounds.
    bound = control.account_resume_bound(built)
    before = whole.records[control.RESUME_PLANE]
    assert max(float(before[name]) for name in control.RECORD_ENERGIES) > (
        parity_ladder.DETECTION * bound
    )
