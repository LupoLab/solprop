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
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from backends import crystal_control_rows as control
from backends import crystal_launch_cases as cases
from backends import crystal_rows
from backends.crystal_remaining_rows import remaining_rule
from backends.forced_threads import assert_threaded
from backends.matched import native_thread_fields
from driver.test_resume import CrashError, Interrupt
from parity_ladder import DETECTION, Built, absolute_departure, peak_departure
from sessions.runs import pin_plans
from solprop.output import Output, open_file
from solprop.processing.crystal_exit import crystal_exit

pytest.importorskip("solprop_native")
from solprop_native._device import (  # pyright: ignore[reportMissingImports]
    _on_device,
)

PROBE = Path(__file__).with_name("native_crystal_launch_thread_probe.py")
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


# --- native against the reference -----------------------------------------------------


def _statistics(output: Output) -> dict[str, np.ndarray]:
    return {name: np.asarray(output[f"stats/{name}"]) for name in output.stat_names}


def _assert_statistics(
    built: Built,
    ours: Mapping[str, np.ndarray],
    theirs: Mapping[str, np.ndarray],
    record: Any,
) -> None:
    """Assert every statistic within its rule, at every plane both runs saved."""
    names = built.run_request.observation.stats.names
    assert set(ours) == set(theirs) == set(names)
    for name in names:
        # The rule at the last step's field bound holds at every plane before it.
        rule = remaining_rule(built, name, _run_bound(built))
        ratio = absolute_departure(ours[name], theirs[name], rule.bounds) / rule.bound
        record(f"{name}, in bounds", ratio)
        assert ratio <= 1.0, name


@pytest.mark.medium
@pytest.mark.parametrize("name", CASES)
def test_a_launch_on_native_is_the_reference_s(name, record_property):
    built, theirs = _reference(name)
    run = CASES[name].build("native")
    ours = cases.run_of(run)
    used = [cast("Any", one).metadata.backend.name for one in (ours, theirs)]
    assert used == ["native", "numpy_ref"]
    # The launch as it was realised, on each backend: nothing is cut or moved.
    launch = cases.state_of(run)
    for output in (ours, theirs):
        np.testing.assert_array_equal(output.plane_field(0, "fft"), launch)
    np.testing.assert_array_equal(ours["z"], [0.0, *cases.PLANES])
    for plane in range(1, len(cases.PLANES) + 1):
        ratio = peak_departure(
            ours.plane_field(plane, "fft"), theirs.plane_field(plane, "fft")
        ) / crystal_rows.field_bound(2 * plane, built)
        record_property(f"plane {plane}, in bounds", ratio)
        assert ratio <= 1.0, plane
    _assert_statistics(built, _statistics(ours), _statistics(theirs), record_property)
    powers = [_account(one)["start_powers"] for one in (ours, theirs)]
    allowed = control.start_power_bound(built, cases.final_state(built))
    assert np.all(np.abs(np.subtract(*powers)) <= allowed)
    exits = cases.exit_departures(built, ours, theirs)
    record_property("exit, in bounds", max(exits.values()))
    assert max(exits.values()) <= 1.0, exits


def _assert_same_run(ours: Output, theirs: Output) -> None:
    for plane in range(len(cases.PLANES) + 1):
        np.testing.assert_array_equal(
            ours.plane_field(plane, "fft"), theirs.plane_field(plane, "fft")
        )
    for name in theirs.stat_names:
        np.testing.assert_array_equal(
            ours[f"stats/{name}"], theirs[f"stats/{name}"], err_msg=name
        )
    assert _account(ours) == _account(theirs)


@pytest.mark.medium
def test_a_warm_session_keeps_nothing_of_the_launch_before(monkeypatch):
    if _on_device():
        pytest.skip("two runs on a device are not compared to the bit")
    pin_plans(monkeypatch)
    parent = CASES[STAGE].build("native")
    bright, dark = cases.stage_launch(), cases.stage_launch(cases.DARK)
    with parent.runner() as runner:
        for launch in (bright, dark, bright):
            warm = runner.run(launch, progress="none")
            _assert_same_run(warm, cases.run_of(parent.with_input(launch)))
        assert runner.runs == 3


@pytest.mark.medium
@pytest.mark.parametrize(
    ("first", "then"), [("native", "numpy_ref"), ("numpy_ref", "native")]
)
@pytest.mark.parametrize("name", ["box_line", STAGE])
def test_a_launch_resumes_on_the_other_backend(
    name, first, then, tmp_path, record_property
):
    built, whole = _reference(name)
    path = tmp_path / "run.h5"
    with pytest.raises(CrashError):
        CASES[name].build(first).run(path, progress=Interrupt(1))
    with open_file(path) as part:
        assert part.n_saved == 2  # the launch and the first plane
        kept = np.asarray(part["field"])
        account = _account(part)
    if name == STAGE:
        bound = remaining_rule(built, "absorbed_energy", _run_bound(built)).bound
        assert account["temporal"] > DETECTION * bound
        assert account["start_powers"][1] > 0.0
    cases.run_of(CASES[name].build(then), path, resume=True)
    with open_file(path) as resumed:
        assert cast("Any", resumed).outcome.execution["backend"] == then
        np.testing.assert_array_equal(np.asarray(resumed["field"])[:2], kept)
        np.testing.assert_array_equal(resumed["z"], whole["z"])
        ratio = peak_departure(
            resumed.plane_field(-1, "fft"), whole.plane_field(-1, "fft")
        ) / _run_bound(built)
        record_property("final state, in bounds", ratio)
        assert ratio <= 1.0
        _assert_statistics(
            built, _statistics(resumed), _statistics(whole), record_property
        )


def _probed(threads: int, names: list[str], directory: Path) -> dict[str, Any]:
    """The probe's fields and sizing at a width, and each case's ``"statistics"``."""
    where = directory / f"{threads}"
    where.mkdir()
    found = native_thread_fields(PROBE, threads, names, where)
    (path,) = where.glob("*.npz")
    statistics = {}
    with np.load(path) as saved:
        for index, name in enumerate(names):
            prefix = f"case{index}/"
            statistics[name] = {
                key.removeprefix(prefix): saved[key]
                for key in saved.files
                if key.startswith(prefix)
            }
    return found | {"statistics": statistics}


@pytest.mark.medium
def test_a_launch_agrees_across_thread_counts(tmp_path, record_property):
    if _on_device():
        pytest.skip("a device build has no host thread pool to widen")
    names = ["box_cartesian", STAGE]
    one, four = (_probed(threads, names, tmp_path) for threads in (1, 4))
    assert_threaded(four["sizing"], 4, "kernels.stage", "kernels.response", "fft.fft")
    for name in names:
        built = cases.built_of(CASES[name].build("numpy_ref"))
        ratio = peak_departure(four[name], one[name]) / _run_bound(built)
        record_property(f"{name}, in bounds", ratio)
        assert ratio <= 1.0, name
        # The threaded sums behind them are no part of the field.
        _assert_statistics(
            built,
            four["statistics"][name],
            one["statistics"][name],
            lambda stat, value, case=name: record_property(f"{case} {stat}", value),
        )
