# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's weighted error controller on native (SEP 8 sections 6.6, 6.9).

``PIController(weights=...)`` scales each bin's share of the error norm by its own
tolerance, ``rtol w_b max(|y|, |y'|) + atol``. Native's weighted norm reads the
residual the crystal's accept already writes, over the norm mask, as on every other
route. Each weighted row of ``crystal_control_rows`` weights the second harmonic's
band at ``0.01``; on it native takes the reference's adaptive march, attempt for
attempt, within the march check's tolerances (``check_adaptive_march``).

A weight vector of ones or one uniform weight would let a backend that drops the
weights, or applies one of them as a scalar, pass: on the rows the weighted march's
steps leave the unweighted march's and the march at the uniform tolerance ``rtol *
0.01`` by more than ``WEIGHT_MARGIN`` times the check's tolerance at a witness attempt,
on both backends; the march check fails native handed the unweighted or the uniform
controller, as such a backend would run. A weight on a bin outside the norm mask
changes nothing; weights of ones run as the unweighted controller on the reference,
to the bit, and native's weights of ones are the reference's within the check; the
split keeps the account, and a rejected trial leaves it as it was; the
ledger holds the weighted control's two buffers; a weighted run through the driver is
the reference's. Under the low-storage march, which takes no norm, the weights are
accepted and do nothing, as on the reference.
"""

import dataclasses
from typing import Any

import numpy as np
import pytest

import parity_ladder
from backends import crystal_control_rows as control
from backends import crystal_rows
from backends import crystal_statistics_rows as statistics_rows
from backends import test_native_crystal_absorber as absorber
from backends.crystal_cases import GRID, LENGTH, make_crystal_simulation
from backends.crystal_low_storage_rows import low_storage_of
from backends.test_native_crystal_absorber import check_adaptive_march
from parity_ladder import Built
from sessions.runs import load_native, native_trial, pin_plans, run
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.constants import EPS0, C
from solprop.driver.routes import crystal as crystal_routes
from solprop.exceptions import BackendError
from solprop.fourier import energy_weights
from solprop.stepper import PIController, band_weights
from solprop.stepper.low_storage import LowStorageRungeKutta

solprop_native = pytest.importorskip("solprop_native")

from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
)
from solprop_native._core import (  # noqa: E402  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    _testing,
)

ROWS = {row.name: row for row in control.weighted_rows()}

IN_STAGE = "line temporal in-stage weighted"
COLLAR = "cartesian 20x22 collar weighted"
SPLIT = "line temporal split weighted account"

GRID_BINS = control.GRID.n_omega
"""The rows' bins."""

K = 0.5 * EPS0 * C
"""The energy's intensity factor, ``epsilon_0 c / 2``, W/(V/m)^2."""


def _weighted(name: str) -> Built:
    return ROWS[name].build()


def _controlled(built: Built, weights: np.ndarray | None) -> Built:
    """The row under the rows' tolerances with `weights` (none for the plain norm)."""
    controller = PIController(rtol=control.RTOL, atol=control.ATOL, weights=weights)
    return control.with_controller(built, controller)


def _witness_ratio(
    ours: control.March, other: control.March, tolerances: np.ndarray, attempt: int
) -> float:
    """``|dz_other / dz_ours - 1|`` at `attempt` over the check's tolerance there."""
    departure = float(abs(other.dz[attempt] / ours.dz[attempt] - 1.0))
    tolerance = float(tolerances[attempt])
    if tolerance > 0.0:
        return departure / tolerance
    return np.inf if departure > 0.0 else 0.0


# --- the march-------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(IN_STAGE, marks=pytest.mark.medium),
        pytest.param(COLLAR, marks=pytest.mark.medium),
        pytest.param(SPLIT, marks=pytest.mark.medium),
    ],
)
def test_every_weighted_row_agrees_with_the_reference(name: str, record_property):
    """Each weighted row's adaptive march on native is the reference's: the same
    acceptances, each attempt's step and norm within the march check's tolerances,
    the end within ``field_bound(attempts)`` (``check_adaptive_march``, its premises
    asserted on the reference, the final landing under its own). The backends are
    built as the driver builds them, the split row's statistics bound.

    Medium: the march check, three marches a row (about 20 s on the 20 x 22 plane, a
    few on each line)."""
    built = _weighted(name)
    assert built.run_request.stepper.controller.weights is not None
    check_adaptive_march(
        built.problem, built.run_request, record_property, grid=built.grid
    )


@pytest.mark.medium
def test_a_band_weight_changes_the_step_sequence_as_the_reference_s(record_property):
    """The split row, weighted on the second harmonic's band at ``0.01``.

    Premises, on both backends: at least one rejected step; the accepted steps differ
    from the same backend's unweighted march and from its march at ``rtol * 0.01`` by
    more than ``DIFFERS`` relative in at least one step; and at the recorded witness
    attempts native's weighted march leaves the reference's unweighted and uniform
    marches by more than ``WEIGHT_MARGIN`` times the march check's tolerance. Then
    the march check passes on the row."""
    built = _weighted(SPLIT)
    alternatives = {
        "unweighted": control.with_controller(built, control.unweighted_controller()),
        "uniform": control.with_controller(built, control.uniform_controller()),
    }
    reference, trials = control.recorded_march(built)
    tolerances = control.step_tolerances(built, reference, trials)
    for backend_class in (NumpyRefBackend, NativeBackend):
        weighted = control.march(backend_class, built)
        assert weighted.rejected >= 1
        for other in alternatives.values():
            unlike = control.march(backend_class, other)
            assert control.largest_step_departure(weighted.steps, unlike.steps) > (
                control.DIFFERS
            )
    ours = control.march(NativeBackend, built)
    for name, other in alternatives.items():
        theirs = control.march(NumpyRefBackend, other)
        witness = control.WEIGHT_DEPARTURES[SPLIT][name]
        ratio = _witness_ratio(ours, theirs, tolerances, witness.attempt)
        record_property(f"{name} witness ratio", ratio)
        assert ratio > control.WEIGHT_MARGIN, (name, ratio)
    check_adaptive_march(
        built.problem, built.run_request, record_property, grid=built.grid
    )


@pytest.mark.medium
@pytest.mark.parametrize("name", [IN_STAGE, SPLIT])
@pytest.mark.parametrize("fault", ["unweighted", "uniform"])
def test_a_backend_that_drops_or_flattens_the_weights_is_caught(
    name: str, fault: str, monkeypatch, record_property
):
    """The march check, with native handed the unweighted controller (weights
    dropped) or the uniform one (``rtol * 0.01`` applied as a scalar), the march such
    a backend would run, while the reference keeps the weighted row: the check fails
    it, at its comparison of the acceptances. At the recorded witness attempt the faulty
    step also leaves the reference's weighted march by more than ``WEIGHT_MARGIN``
    times the check's tolerance (``test_crystal_control_rows``)."""
    built = _weighted(name)
    controller = {
        "unweighted": control.unweighted_controller(),
        "uniform": control.uniform_controller(),
    }[fault]
    faulty = control.with_controller(built, controller).run_request
    constructed, march = absorber._constructed, absorber._march  # pyright: ignore[reportPrivateUsage]

    def constructed_faulty(
        cls: type, problem: Any, request: Any, grid: Any = None
    ) -> Any:
        return constructed(
            cls, problem, faulty if cls is NativeBackend else request, grid
        )

    def march_faulty(backend: Any, problem: Any, request: Any) -> Any:
        native = isinstance(backend, NativeBackend)
        return march(backend, problem, faulty if native else request)

    monkeypatch.setattr(absorber, "_constructed", constructed_faulty)
    monkeypatch.setattr(absorber, "_march", march_faulty)
    with pytest.raises(AssertionError, match=absorber.ACCEPTANCES_DIFFER):
        check_adaptive_march(
            built.problem, built.run_request, record_property, grid=built.grid
        )


# --- what the weights do not change----------------------------------------------------


@pytest.mark.medium
def test_a_weight_outside_the_norm_mask_changes_nothing(monkeypatch):
    """On the split row, weights of ones against weights of ones with ``0.01`` on
    every bin outside the norm mask: native's march is the same to the bit (plans
    pinned), every attempt's step and norm and the end. Premise: such bins exist."""
    pin_plans(monkeypatch)
    built = _weighted(SPLIT)
    outside = ~np.asarray(built.problem.grids.norm_mask, dtype=bool)
    assert np.any(outside)
    ones = np.ones(built.problem.shape[-1])
    marked = np.where(outside, control.HARMONIC_WEIGHT, 1.0)
    plain = control.march(NativeBackend, _controlled(built, ones))
    weighted = control.march(NativeBackend, _controlled(built, marked))
    np.testing.assert_array_equal(weighted.dz, plain.dz)
    np.testing.assert_array_equal(weighted.accepted, plain.accepted)
    np.testing.assert_array_equal(weighted.norm, plain.norm)
    np.testing.assert_array_equal(weighted.end, plain.end)


@pytest.mark.medium
def test_weights_of_one_are_the_unweighted_run(record_property):
    """Weights of ones on the split row. On the reference the run is the unweighted
    one to the bit (the scale ``rtol 1 m + atol`` is the scalar's, bin by bin, and the
    division comes before the same 2-norm). Native's weighted norm is other
    arithmetic than its unweighted one (measured 6.0e-16 relative on a step), so it
    is held to the reference's weights-of-ones march by the march check."""
    built = _controlled(_weighted(SPLIT), np.ones(GRID_BINS))
    plain = control.with_controller(built, control.unweighted_controller())
    ones = control.march(NumpyRefBackend, built)
    unweighted = control.march(NumpyRefBackend, plain)
    np.testing.assert_array_equal(ones.dz, unweighted.dz)
    np.testing.assert_array_equal(ones.norm, unweighted.norm)
    np.testing.assert_array_equal(ones.end, unweighted.end)
    check_adaptive_march(
        built.problem, built.run_request, record_property, grid=built.grid
    )


# --- the split's account---------------------------------------------------------------


def _reference_states(
    built: Built,
) -> tuple[control.March, statistics_rows.ReferenceStates]:
    """The reference's adaptive march of the row and its accepted states.

    Its workspace's ``finish`` and split wrapped to read the states they are given
    and return, as ``statistics_rows.reference_states`` reads a schedule's: a
    rejected trial never reaches either.
    """
    problem, request = built.problem, built.run_request
    backend = parity_ladder._backend(NumpyRefBackend, built)  # pyright: ignore[reportPrivateUsage]
    workspace = backend.workspace
    steps: list[statistics_rows.Step] = []
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    finish, split = workspace.finish, workspace._split  # pyright: ignore[reportPrivateUsage]

    def wrapped_finish(state: np.ndarray, dz: float) -> Any:
        finished, record = finish(state, dz)
        steps.append(
            statistics_rows.Step(float(dz), np.array(state), np.array(finished))
        )
        return finished, record

    def wrapped_split(masked: np.ndarray, rate: Any, dz: float, *, removed=None) -> Any:
        after = split(masked, rate, dz, removed=removed)
        splits.append((np.array(masked), np.array(after)))
        return after

    workspace.finish, workspace._split = wrapped_finish, wrapped_split  # pyright: ignore[reportPrivateUsage]
    try:
        result = run(backend, problem, request)
    finally:
        backend.close()
    attempts = result.joined[0]
    march = control.March(
        np.asarray(attempts.dz, dtype=float),
        np.asarray(attempts.accepted, dtype=bool),
        np.asarray(result.fields[-1]),
        np.asarray(attempts.error_norm, dtype=float),
    )
    states = statistics_rows.ReferenceStates(
        np.array(parity_ladder.masked_launch(problem)), tuple(steps), tuple(splits)
    )
    return march, states


def _account(result: Any) -> np.ndarray:
    return np.asarray(result.observations[-1].stats["absorbed_energy"], dtype=float)


@pytest.mark.medium
def test_a_weighted_run_with_the_split_keeps_the_account(record_property):
    """The split row keeps the account. At the end native's account is the
    reference's within ``account_bound`` over the reference's accepted states at the
    field bound of every attempt (a rejected trial reaches neither the finish nor
    the split). And a trial of the row's first step, which the reference rejects,
    leaves native's account record as it was, to the bit."""
    built = _weighted(SPLIT)
    problem, request = built.problem, built.run_request
    theirs, states = _reference_states(built)
    assert theirs.rejected >= 1 and not theirs.accepted[0]
    reference = parity_ladder._backend(NumpyRefBackend, built)  # pyright: ignore[reportPrivateUsage]
    try:
        theirs_account = _account(run(reference, problem, request))
    finally:
        reference.close()
    native = parity_ladder._backend(NativeBackend, built)  # pyright: ignore[reportPrivateUsage]
    try:
        ours_run = run(native, problem, request)
    finally:
        native.close()
    ours_attempts = ours_run.joined[0]
    assert np.array_equal(np.asarray(ours_attempts.accepted), theirs.accepted)
    built.readings[statistics_rows._STATES] = states  # pyright: ignore[reportPrivateUsage]
    bound = statistics_rows.account_bound(
        built, crystal_rows.field_bound(theirs.dz.size, built)
    )
    departure = float(np.max(np.abs(_account(ours_run) - theirs_account)))
    record_property("account departure", departure)
    record_property("account bound", bound)
    # Premise: the account is far enough from zero in its bounds that agreeing within
    # them says something; it guards only against two zero accounts agreeing, and is
    # no claim of what the comparison detects. The account is 827 of its bounds, the
    # bound taken at the field bound of all 107 attempts, so the guard is the floor
    # ``LEAST_DETECTION`` and not ``DETECTION``. The premise is on the largest channel.
    assert float(np.max(np.abs(theirs_account))) > parity_ladder.LEAST_DETECTION * bound
    assert departure <= bound
    # A rejected trial on native's own workspace, its account kept.
    native = parity_ladder._backend(NativeBackend, built)  # pyright: ignore[reportPrivateUsage]
    try:
        workspace = native._workspace  # pyright: ignore[reportPrivateUsage]
        weights = energy_weights(
            int(problem.shape[-1]), float(problem.grids.dt), kind="field"
        )
        _testing.crystal_bind_account(workspace, True, K, weights)
        load_native(native, parity_ladder.masked_launch(problem))
        before = dict(workspace.crystal_account())
        native_trial(native, 0.0, float(theirs.dz[0]))
        after = dict(workspace.crystal_account())
    finally:
        native.close()
    assert after == before


# --- the ledger------------------------------------------------------------------------


def test_the_weighted_ledger_row_holds_its_bytes():
    """``weighted_control`` is the per-bin scale and the per-column partials:
    ``8 n_omega + 8 n_columns slots`` bytes, ``n_columns = 2 n_modes`` and the
    reduction's slots read from ``error_partials = 24 n_columns slots``."""
    built = _weighted(IN_STAGE)
    native = parity_ladder._backend(NativeBackend, built)  # pyright: ignore[reportPrivateUsage]
    try:
        ledger = native.memory_ledger()
    finally:
        native.close()
    n_modes, _, n_omega = built.problem.shape
    columns = 2 * n_modes
    slots, remainder = divmod(int(ledger["error_partials"]), 24 * columns)
    assert remainder == 0 and slots >= 1
    assert ledger["weighted_control"] == 8 * n_omega + 8 * columns * slots


# --- the low-storage march-------------------------------------------------------------


@pytest.mark.medium
def test_weights_under_the_low_storage_march_change_nothing(monkeypatch):
    """The line's collar row on the low-storage march, which takes no error norm,
    with the weighted rows' weights and without: on the reference the run is the same
    to the bit, every saved plane. On native, while the low-storage march is not among
    the marches it runs (``_NATIVE_MARCHES``), the run is refused for the march alone;
    once it is, the run is the unweighted one to the bit, every saved plane (plans
    pinned). Premise: the weighted request is still the low-storage march."""
    pin_plans(monkeypatch)
    plain = low_storage_of(crystal_rows.built(crystal_rows.collar_variant("line")))
    weighted = control.with_controller(plain, control.weighted_controller(plain))
    assert weighted.run_request.stepper.controller.weights is not None
    assert isinstance(weighted.run_request.stepper.integrator, LowStorageRungeKutta)
    for backend_class in (NumpyRefBackend, NativeBackend):
        if (
            backend_class is NativeBackend
            and "LowStorageRungeKutta" not in crystal_routes._NATIVE_MARCHES  # pyright: ignore[reportPrivateUsage]
        ):
            with pytest.raises(BackendError, match="the low-storage march") as refused:
                parity_ladder._backend(NativeBackend, weighted)  # pyright: ignore[reportPrivateUsage]
            assert "weight" not in str(refused.value)
            continue
        planes = []
        for built in (plain, weighted):
            backend = parity_ladder._backend(backend_class, built)  # pyright: ignore[reportPrivateUsage]
            try:
                planes.append(
                    np.asarray(run(backend, built.problem, built.run_request).fields)
                )
            finally:
                backend.close()
        assert planes[0].shape[0] >= 2
        np.testing.assert_array_equal(planes[1], planes[0])


# --- through the driver ---------------------------------------------------------------


def _driver_run(backend: str, controller: PIController) -> tuple[Any, Any]:
    """The driver's split line under `controller`, adaptive from ``LENGTH``, on
    `backend`: the simulation and its output."""
    from backends.test_native_crystal_driver import (  # noqa: PLC0415
        DRIVER_ROWS,
        SPLIT,
        _run,
    )

    simulation = make_crystal_simulation(statistics_rows.case_of(DRIVER_ROWS[SPLIT]))
    simulation.settings = dataclasses.replace(
        simulation.settings,
        backend=backend,
        controller=controller,
        schedule=None,
        dz_init=LENGTH,
        dz_max=LENGTH,
        save_planes=[LENGTH],
    )
    return simulation, _run(simulation)


def _history(output: Any) -> dict[str, np.ndarray]:
    return {
        name: np.asarray(output[f"step_history/{name}"])
        for name in ("z", "h", "norm", "accepted")
    }


@pytest.mark.medium
def test_a_weighted_crystal_run_through_the_driver_is_the_reference_s(
    record_property,
):
    """The driver's split line, adaptive from the whole crystal, weighted on the
    second harmonic's band. The driver resolves native and hands it the problem and
    request it translates, which the march check holds against the reference (its
    premises asserted). Run through the driver on both backends: the same attempts
    and acceptances, and the end within ``field_bound(attempts)`` of the reference's
    peak. Premise: on the reference the weights move the driver's march (a step
    differs from the unweighted run's by more than ``DIFFERS``)."""
    weights = band_weights(GRID, [control.HARMONIC_BAND], control.HARMONIC_WEIGHT)
    weighted = PIController(rtol=control.RTOL, atol=control.ATOL, weights=weights)
    simulation, ours = _driver_run("native", weighted)
    assert simulation.settings.backend == "native"
    problem, request = simulation.translate(), simulation.run_request()
    assert request.stepper.controller.weights is not None
    check_adaptive_march(problem, request, record_property, grid=simulation.grid)
    _, theirs = _driver_run("numpy_ref", weighted)
    _, plain = _driver_run("numpy_ref", control.unweighted_controller())
    found, expected = _history(ours), _history(theirs)
    np.testing.assert_array_equal(found["accepted"], expected["accepted"])
    assert control.largest_step_departure(
        expected["h"][expected["accepted"]],
        _history(plain)["h"][_history(plain)["accepted"]],
    ) > (control.DIFFERS)
    built = Built(problem, request, simulation.grid)
    bound = crystal_rows.field_bound(expected["h"].size, built)
    end, reference_end = (
        np.asarray(output.fields("optics"))[-1] for output in (ours, theirs)
    )
    peak = float(np.max(np.abs(reference_end)))
    moved = float(np.max(np.abs(end - reference_end)))
    record_property("end over bound", moved / (bound * peak))
    assert moved <= bound * peak
