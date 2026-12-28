# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Launches through a face, from samples and from a plane, on native (SEP 62 V17).

The cases, and the bounds they are held to, are ``crystal_launch_cases.py``'s. The first
tests here are the reference's alone: that a case holds what it claims, and that the
comparison would see its loss. Field grids only: native refuses the crystal route on an
envelope grid by name.
"""

import dataclasses
import functools
from typing import Any, cast

import numpy as np
import pytest

from backends import crystal_control_rows as control
from backends import crystal_launch_cases as cases
from backends import crystal_rows
from backends.crystal_remaining_rows import remaining_rule
from parity_ladder import DETECTION, Built, peak_departure
from solprop.output import Output
from solprop.processing.crystal_exit import crystal_exit

CASES = cases.launch_cases()
BOXES = ("box_line", "box_cartesian")
STAGE = "plane_in_stage"

SAYS_NOTHING = 1e-6
"""A share outside the product box below which it is left out of the premises: that of
a launch cut at the box is of the order of rounding for the first steps."""


@functools.cache
def _reference(name: str) -> tuple[Built, Output]:
    """The case's run on the reference, as the bounds read it, and what it saved."""
    run = CASES[name].build("numpy_ref")
    return cases.built_of(run), cases.run_of(run)


def _account(output: Output) -> dict[str, Any]:
    outcome = cast("Any", output).outcome
    return dict(outcome.execution)["absorbed_energy"]


def _run_bound(built: Built) -> float:
    return crystal_rows.field_bound(cases.STEPS, built)


# --- the reference: each case can fail ------------------------------------------------


@pytest.mark.medium
@pytest.mark.parametrize("name", CASES)
def test_a_case_without_its_subject_is_far_outside_the_bound(name, record_property):
    built, _ = _reference(name)
    final = cases.final_state(built)
    # The bound is relative to the peak over both branches: each must stand above it.
    peaks = np.max(np.abs(final), axis=(0, 2))
    assert np.all(peaks > DETECTION * _run_bound(built) * np.max(peaks))
    assert built.simulation is not None
    for subject, without in CASES[name].without.items():
        other = dataclasses.replace(built, problem=without(built.simulation))
        moved = peak_departure(cases.final_state(other), final) / _run_bound(built)
        record_property(f"without {subject}, in bounds", moved)
        assert moved > DETECTION, subject


@pytest.mark.medium
@pytest.mark.parametrize("name", CASES)
def test_a_change_of_order_one_is_far_outside_every_other_bound(name):
    built, output = _reference(name)
    samples, energy = cases.exit_bounds(built)
    plane, report = crystal_exit(output, cases.FACE)
    assert DETECTION * np.max(samples) < np.max(np.abs(plane.samples))
    assert DETECTION * energy < np.sum(report.inside)
    for stat in built.run_request.observation.stats.names:
        value = np.max(np.abs(np.asarray(output[f"stats/{stat}"])))
        if value == 0.0 or (stat == "product_margin_share" and value < SAYS_NOTHING):
            continue
        assert DETECTION * remaining_rule(built, stat, _run_bound(built)).bound < value


@pytest.mark.medium
@pytest.mark.parametrize("name", BOXES)
def test_a_box_case_launches_light_outside_the_box(name, record_property):
    run = CASES[name].build("numpy_ref")
    assert run.crystal is not None
    (member,) = run.crystal.launch_state.members
    record_property("share outside the box", member.outside_box)
    assert member.outside_box >= 1e-3
    # On both branches.
    state = np.abs(cases.state_of(run))
    outside = np.where(cases.in_box(run), 0.0, state)
    peaks = np.max(outside, axis=(0, 2)) / np.max(state)
    assert np.all(peaks > DETECTION * _run_bound(cases.built_of(run)))


def test_the_branch_that_grows_from_nothing_starts_at_zero():
    state = cases.state_of(CASES["o_only"].build("numpy_ref"))
    assert np.any(state[:, 0]) and not np.any(state[:, 1])


@pytest.mark.medium
def test_the_start_power_and_the_account_are_far_above_their_bounds(record_property):
    # What a session or a resume could take from another launch.
    built, bright = _reference(STAGE)
    assert built.simulation is not None
    dark = built.simulation.with_input(cases.stage_launch(cases.DARK))
    bound = remaining_rule(built, "absorbed_energy", _run_bound(built)).bound
    powers, first = [], []
    for output in (bright, cases.run_of(dark)):
        powers.append(_account(output)["start_powers"][1])
        first.append(np.asarray(output["stats/absorbed_energy"])[1, 1])
    _, allowed = control.start_power_bound(built, cases.final_state(built))
    record_property("start power, in bounds", powers[0] / allowed)
    record_property("account at the first plane, in bounds", first[0] / bound)
    assert powers[0] - powers[1] > DETECTION * allowed
    # The first plane after the launch is where a run is interrupted.
    assert first[0] - first[1] > DETECTION * bound
