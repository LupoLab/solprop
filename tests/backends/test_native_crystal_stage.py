# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's Runge-Kutta stage on native against ``numpy_ref`` (SEP 8 6.7).

Native runs the crystal route on a field grid: the stage input carried to the
laboratory picture by ``exp(+delta D)`` and synthesised through the field map at
``1 / (n_x n_y)``, the node pass, and the finish, the projection times the prefactor
and the omega window, zero off the sample mask M, carried back by ``exp(-delta D)``;
the accepted state is masked by M after every step, as the reference's.

**Parity.** Every row of ``backends/crystal_rows.py`` (each kind, both oversamplings,
the chi(2), Kerr and combined terms, the ``Re D`` loss row) runs its rungs through
``parity_ladder.check``: one evaluation (``source``, ``derivative``), one step
(``linear``, ``one_step``) and the schedule's eight steps (``steps``), each within the
row's bound (``crystal_rows.field_bound``), each guarded rung's reference moved by more
than a thousand bounds when the row's term is switched off. Beside them, one embedded
step's three outputs are compared directly: the solution, the embedded error estimate
and the error norm, at bounds formed from the same per-evaluation budget.

**The mask.** The rows put no light off M, so the mask is tested on its own: a state
with content at in-band samples off M, on the line whose grid has them, is exactly
zero there after one native step, as on the reference; and an end state with that
content is zeroed there by the step's finish.

**The rest.** The recycled first stage is the one it replaces; the memory ledger
holds the node pass's rows and the operator's and prefactor's, zero on another
route; and each feature the route does not run is refused by name, by the backend
in the user's terms, and by the native workspace itself when the Python checks are
bypassed.
"""

import dataclasses
import math
import re
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import parity_ladder
from backends import crystal_rows
from backends.crystal_cases import GRID, LENGTH, make_crystal_problem
from builders import load_reference
from parity_ladder import Built, Row
from sessions.runs import load_native, native_trial, run
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.boundaries import SpatialAbsorber
from solprop.boundaries import absorber as build_absorber
from solprop.exceptions import BackendError
from solprop.grid import LineGrid
from solprop.monitor import BoundaryCheck, BoundaryMonitor
from solprop.stats import StatsSpec
from solprop.stepper.lattice import layout_lattice
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.multistep import Multistep
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalRoute
from solprop.translate.run_request import RunRequest

solprop_native = pytest.importorskip("solprop_native")

from solprop_native import NativeBackend, _core, backend  # noqa: E402
from solprop_native import _lowering as lowering  # noqa: E402
from solprop_native import session as native_session  # noqa: E402
from solprop_native._core import _testing  # noqa: E402

EPS = float(np.finfo(float).eps)
"""The machine epsilon."""


def _param(row: Row):
    marks = [pytest.mark.medium] if row.medium else []
    return pytest.param(row, id=row.id, marks=marks)


ROWS = [_param(row) for row in crystal_rows.rows()]
"""Every crystal parity row."""


def _native(built: Built, request: RunRequest | None = None) -> Any:
    """Return native on the built row, in its own node chunks."""
    return NativeBackend(
        built.problem,
        built.run_request if request is None else request,
        grid=built.grid,
        options=built.options,
    )


def _first_dz(request: RunRequest) -> float:
    """Return the schedule's first step, m."""
    schedule = request.stepper.schedule
    assert schedule is not None
    return float(schedule.edges[1] - schedule.edges[0])


# -- parity ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", ROWS)
def test_each_row_s_rungs_are_within_their_bounds(row: Row, record_property):
    """One evaluation, one step and eight steps, each within the row's bound."""
    readings = parity_ladder.check(NativeBackend, row)
    # Premise: the three rungs the stage is judged on were run.
    assert {"source", "one_step", "steps"} <= {one.rung for one in readings}
    for one in readings:
        record_property(f"{one.rung} measured", one.measured)
        record_property(f"{one.rung} bound", float(one.bound))


@dataclasses.dataclass(frozen=True)
class _Trial:
    """One embedded step's outputs: the norm, the end state and the stages."""

    norm: float
    advanced: np.ndarray
    stages: list[np.ndarray]


def _reference_trial(built: Built, launch: np.ndarray, dz: float) -> _Trial:
    """The reference's Runge-Kutta trial from `launch` over `dz`, its end unfinished."""
    reference = NumpyRefBackend(
        built.problem, built.run_request, grid=built.grid, options=built.options
    )
    try:
        load_reference(reference, launch)
        engine = reference._runge_kutta(reference.workspace)  # pyright: ignore[reportPrivateUsage]
        norm = float(engine.trial(0.0, dz))
        return _Trial(
            norm,
            np.asarray(engine.trial_state),
            [np.asarray(stage) for stage in engine.stages],
        )
    finally:
        reference.close()


def _native_trial(built: Built, launch: np.ndarray, dz: float) -> _Trial:
    """Native's trial from `launch` over `dz`, scored as its march scores it."""
    problem, request = built.problem, built.run_request
    native = _native(built)
    try:
        load_native(native, launch)
        partials = native_trial(native, 0.0, dz)
        controller = request.stepper.controller
        norm = float(
            _testing.rk_score(
                np.ascontiguousarray(partials, dtype=np.float64),
                controller.rtol,
                controller.atol,
            )
        )
        state = native._workspace  # pyright: ignore[reportPrivateUsage]
        stages = [
            np.asarray(_testing.stage_to_host(state, index)).reshape(problem.shape)
            for index in range(len(request.stepper.tableau.nodes))
        ]
        _testing.finish(state, dz)
        advanced = np.asarray(_testing.field(state)).reshape(problem.shape)
        return _Trial(norm, advanced, stages)
    finally:
        native.close()


@pytest.mark.parametrize("row", ROWS)
def test_one_embedded_step_is_the_reference_s(row: Row, record_property):
    """The solution, the embedded error estimate and the error norm of one trial.

    Each stage is at most seven evaluations from the state, so it departs from the
    reference's by at most ``b = field_bound(1)`` of the stages' peak ``K``. The
    solution is compared as the ``one_step`` rung is, at ``b`` of its peak. The error
    estimate ``sum e_i k_i`` departs by at most ``b K sum |e_i|``. The norm
    ``||P dz sum e_i k_i||_M / s`` departs by the estimate's departure carried to the
    end (``|P| <= 1``, ``Re D <= 0``), at most ``sqrt(N_M)`` times its peak, over the
    scale ``s``, plus the norm's relative change with ``s``: the end state's, at most
    ``sqrt(N_M) b`` of its peak over its norm, and ``3 eps`` for the norm's own sums.
    """
    built = row.build()
    problem, request = built.problem, built.run_request
    launch = parity_ladder.masked_launch(problem)
    dz = _first_dz(request)
    reference = _reference_trial(built, launch, dz)
    ours = _native_trial(built, launch, dz)
    bound = crystal_rows.field_bound(1, built)
    weights = np.asarray(request.stepper.tableau.error_weights, dtype=float)
    peak = max(float(np.max(np.abs(stage))) for stage in reference.stages)
    spread = float(np.sum(np.abs(weights)))
    estimate = sum(w * k for w, k in zip(weights, reference.stages, strict=True))
    ours_estimate = sum(w * k for w, k in zip(weights, ours.stages, strict=True))
    mask = np.broadcast_to(problem.grids.norm_mask, problem.shape)
    counted = int(np.count_nonzero(mask))
    controller = request.stepper.controller
    scale = float(
        controller.scale(
            float(np.linalg.norm(launch[mask])),
            float(np.linalg.norm(reference.advanced[mask])),
        )
    )
    phi = np.asarray(problem.linear.phi_constant)
    # Premises: the error estimate is not zero, the operator does not grow, and every
    # side is finite.
    assert np.max(np.abs(estimate)) > 0.0 and reference.norm > 0.0
    assert np.max(np.real(phi)) <= 0.0
    assert all(np.all(np.isfinite(stage)) for stage in ours.stages)
    norm_bound = (
        reference.norm
        * (
            math.sqrt(counted)
            * bound
            * float(np.max(np.abs(reference.advanced)))
            / float(np.linalg.norm(reference.advanced[mask]))
            + 3 * EPS
        )
        + math.sqrt(counted) * dz * spread * bound * peak / scale
    )
    # The norm's bound leaves it meaning: far below the norm itself.
    assert norm_bound < 1e-6 * reference.norm
    solution = parity_ladder.peak_departure(ours.advanced, reference.advanced)
    error = float(np.max(np.abs(ours_estimate - estimate))) / (spread * peak)
    norm = abs(ours.norm - reference.norm)
    record_property("solution measured", solution)
    record_property("error estimate measured", error)
    record_property("bound", bound)
    record_property("norm measured", norm / reference.norm)
    record_property("norm bound", norm_bound / reference.norm)
    assert solution <= bound
    assert error <= bound
    assert norm <= norm_bound


def test_the_loss_row_s_operator_decays():
    """The loss row's premise: ``Re D`` non-zero, through D alone (no absorber)."""
    (row,) = [one for one in crystal_rows.rows() if crystal_rows.case_of(one).loss]
    problem = row.build().problem
    phi = np.asarray(problem.linear.phi_constant)
    assert np.min(np.real(phi)) < 0.0
    assert problem.responses.temporal_absorber is None
    assert problem.split_crossing is None


# -- the mask -------------------------------------------------------------------------


def _off_mask_state(problem: PropagationProblem) -> tuple[np.ndarray, np.ndarray]:
    """The off-mask line's launch with content at every in-band sample off M.

    Returns the state and the samples, ``(n_modes, 2, n_omega)``, in-band and off M.
    """
    route = problem.route
    assert isinstance(route, CrystalRoute)
    admitted = np.asarray(route.tables.admitted)
    off = (~admitted & np.asarray(problem.grids.active_mask))[:, None, :]
    off = np.broadcast_to(off, problem.shape)
    state = np.array(problem.initial.field0, dtype=complex)
    peak = float(np.max(np.abs(state)))
    state[off] = peak * (1.0 + 0.5j)
    return state, off


def test_a_step_leaves_nothing_off_the_mask():
    """In-band samples off M hold content before the step and exact zeros after."""
    problem, request = make_crystal_problem("line", off_mask=True)
    state, off = _off_mask_state(problem)
    # Premise: there are such samples, and the state holds content there.
    assert np.count_nonzero(off) > 0
    assert np.all(state[off] != 0.0)
    dz = _first_dz(request)
    native = NativeBackend(problem, request)
    try:
        load_native(native, state)
        native_trial(native, 0.0, dz)
        workspace = native._workspace  # pyright: ignore[reportPrivateUsage]
        _testing.finish(workspace, dz)
        ours = np.asarray(_testing.field(workspace)).reshape(problem.shape)
    finally:
        native.close()
    reference = NumpyRefBackend(problem, request)
    try:
        load_reference(reference, state)
        engine = reference._runge_kutta(reference.workspace)  # pyright: ignore[reportPrivateUsage]
        engine.trial(0.0, dz)
        engine.accept(dz)
        theirs = np.asarray(reference.workspace.committed())
    finally:
        reference.close()
    assert np.all(theirs[off] == 0.0)
    assert np.all(ours[off] == 0.0)
    # And the step moved the samples on M.
    assert np.any(ours[~off] != state[~off])


def test_the_step_s_finish_zeroes_an_end_state_off_the_mask():
    """The accepted step's mask: an end state with content off M, zeroed there only."""
    problem, request = make_crystal_problem("line", off_mask=True)
    state, off = _off_mask_state(problem)
    assert np.count_nonzero(off) > 0
    native = NativeBackend(problem, request)
    try:
        workspace = load_native(native, problem.initial.field0)
        _testing.adopt(
            workspace, np.ascontiguousarray(state.reshape(-1, state.shape[-1])), 1e-6
        )
        ours = np.asarray(_testing.field(workspace)).reshape(problem.shape)
    finally:
        native.close()
    assert np.all(ours[off] == 0.0)
    route = problem.route
    assert isinstance(route, CrystalRoute)
    admitted = np.broadcast_to(
        np.asarray(route.tables.admitted)[:, None, :], state.shape
    )
    assert np.array_equal(ours[admitted], state[admitted])


# -- the recycled stage ---------------------------------------------------------------


def test_the_recycled_stage_is_the_one_it_replaces(record_property):
    """``k_1^{n+1} = exp(delta_s D) k_7^n`` after an accepted step, six evaluations.

    The recycled stage and a fresh evaluation at the same state differ by the two
    routes' rounding: each at most seven evaluations from the state, so within
    ``field_bound(1)`` of the stage's peak twice over.
    """
    (row,) = [
        one
        for one in crystal_rows.rows()
        if one.id == "crystal cartesian 9x12 chi2 n_to/n_t 2"
    ]
    built = row.build()
    request = parity_ladder.first_steps(built.run_request, 2)
    native = _native(built, request)
    try:
        landed = run(native, built.problem, request)
        state = native._workspace  # pyright: ignore[reportPrivateUsage]
        assert native._diagnostics()["fsal_ready"]  # pyright: ignore[reportPrivateUsage]
        z = float(landed.observations[-1].z)
        dz = _first_dz(request)
        before = native._diagnostics()["rk_source_evaluations"]  # pyright: ignore[reportPrivateUsage]
        native_trial(native, z, dz)
        evaluations = native._diagnostics()["rk_source_evaluations"] - before  # pyright: ignore[reportPrivateUsage]
        recycled = np.asarray(_testing.stage_to_host(state, 0)).copy()
        _testing.clear_fsal(state)
        native_trial(native, z, dz)
        fresh = np.asarray(_testing.stage_to_host(state, 0)).copy()
    finally:
        native.close()
    assert evaluations == 6
    assert np.max(np.abs(fresh)) > 0.0
    gap = float(np.max(np.abs(recycled - fresh)) / np.max(np.abs(fresh)))
    bound = 2 * crystal_rows.field_bound(1, built)
    record_property("measured", gap)
    record_property("bound", bound)
    assert gap <= bound


# -- the memory ledger ----------------------------------------------------------------


def test_the_ledger_holds_the_route_s_allocations():
    """The node pass's rows, D and the prefactor, at the bytes the views hold."""
    (row,) = [
        one
        for one in crystal_rows.rows()
        if one.id == "crystal cartesian 9x12 chi2 n_to/n_t 2"
    ]
    built = row.build()
    problem = built.problem
    native = _native(built)
    try:
        ledger = native.memory_ledger()
    finally:
        native.close()
    n_modes, n_pol, n_omega = problem.shape
    n_to = problem.grids.n_to
    chunk = crystal_rows.NODE_CHUNK
    route = problem.route
    assert isinstance(route, CrystalRoute)
    # Premise: a chunk that leaves a remainder, and a grid whose fine spectrum is wider
    # than the stored one.
    assert n_modes % chunk != 0 and n_to // 2 + 1 > n_omega
    stride = -(-n_modes * n_omega // 4) * 4
    gaps = n_to // 2 + 1 - n_omega
    assert ledger["crystal_scratch"] == 3 * stride * 16
    assert ledger["crystal_node_buffers"] == 3 * chunk * (
        (n_to // 2 + 1) * 16 + n_to * 8
    )
    assert (
        ledger["crystal_tables"]
        == (route.tables.field_map.size + n_to) * 8 + (n_omega + gaps) * 8
    )
    assert ledger["crystal_operator"] == n_modes * n_pol * n_omega * 16
    assert ledger["crystal_prefactor"] == n_omega * 16
    # The two-branch scratch and the statistics weight are not allocated.
    assert ledger["transverse_scratch"] == 0
    assert ledger["statistics_power_weight"] == 0


def test_the_crystal_rows_are_zero_on_another_route(capillary_problem, field_grid):
    problem, request = capillary_problem()
    native = NativeBackend(problem, request, grid=field_grid)
    try:
        ledger = native.memory_ledger()
    finally:
        native.close()
    rows = (
        "crystal_scratch",
        "crystal_node_buffers",
        "crystal_tables",
        "crystal_operator",
        "crystal_prefactor",
    )
    assert all(ledger[name] == 0 for name in rows)


# -- the refusals: the backend, in the user's terms ------------------------------------


def _plane_wave() -> tuple[PropagationProblem, RunRequest]:
    return make_crystal_problem("plane_wave")


def _integrator(request: RunRequest, integrator: object) -> RunRequest:
    return dataclasses.replace(
        request,
        integration=dataclasses.replace(request.integration, method=integrator),
    )


def test_a_device_build_refuses_the_route_by_name(monkeypatch):
    problem, request = _plane_wave()
    monkeypatch.setattr(backend, "_on_device", lambda: True)
    facts = SimpleNamespace(info={"device_backend": "cuda"})
    monkeypatch.setattr(backend, "_build_facts", lambda: facts)
    with pytest.raises(BackendError, match=r"CrystalRoute\) does not run a device "):
        NativeBackend(problem, request)
    # The private constant lifts it, for a device's own tests.
    monkeypatch.setattr(backend, "_CRYSTAL_ON_DEVICE", True)
    try:
        backend._refuse_crystal_route(problem, request.stepper)  # pyright: ignore[reportPrivateUsage]
    except BackendError as error:  # pragma: no cover - the assertion below
        pytest.fail(str(error))


@pytest.mark.parametrize(
    ("integrator", "message"),
    [
        (Multistep(), r"a multistep march \(Multistep\)"),
        (LowStorageRungeKutta(), r"the low-storage march \(LowStorageRungeKutta\)"),
    ],
    ids=["multistep", "low_storage"],
)
def test_a_march_the_route_does_not_run_is_refused_by_name(integrator, message):
    problem, request = _plane_wave()
    with pytest.raises(BackendError, match=r"CrystalRoute\) does not run " + message):
        NativeBackend(problem, _integrator(request, integrator))


def test_each_absorber_is_refused_in_the_user_s_terms():
    from backends.test_native_crystal_seam import _assembled_with  # noqa: PLC0415

    temporal = _assembled_with("plane_wave", steps=40, absorber=build_absorber(GRID))
    with pytest.raises(BackendError, match=r"does not run a TemporalAbsorber"):
        NativeBackend(*temporal)
    split = _assembled_with(
        "plane_wave", absorber=build_absorber(GRID), absorber_scheme="split_step"
    )
    with pytest.raises(BackendError, match=r"does not run a TemporalAbsorber"):
        NativeBackend(*split)
    collar = _assembled_with(
        "line",
        LineGrid(300e-6, 32, collar_fraction=1.5),
        spatial_absorber=SpatialAbsorber(),
    )
    with pytest.raises(BackendError, match=r"does not run a SpatialAbsorber's collar"):
        NativeBackend(*collar)


def _observation(request: RunRequest, **changes: object) -> RunRequest:
    return dataclasses.replace(
        request, observation=dataclasses.replace(request.observation, **changes)
    )


RUN_FEATURES: dict[str, tuple[Any, str, str]] = {
    "statistics": (
        lambda request: request.for_run(stats=StatsSpec(names=("energy",))),
        r"statistics \(names \('energy',\)",
        "a statistic",
    ),
    "lattice": (
        lambda request: dataclasses.replace(
            request, lattice=layout_lattice(0.0, LENGTH, spacing=LENGTH / 4)
        ),
        r"a phase-plane lattice",
        "a lattice of phase planes",
    ),
    "monitor": (
        lambda request: dataclasses.replace(
            request,
            boundary=dataclasses.replace(
                request.boundary,
                monitor=BoundaryMonitor.build(GRID, None, BoundaryCheck()),
            ),
        ),
        r"a boundary monitor or transverse edge",
        "a boundary monitor",
    ),
}
"""A run's feature: the request that asks for it, the session's refusal, and the
native workspace's own."""


@pytest.mark.parametrize("name", RUN_FEATURES)
def test_the_session_refuses_a_run_s_feature_by_name(name: str):
    problem, request = _plane_wave()
    change, message, _ = RUN_FEATURES[name]
    reason = native_session.refusal(problem, change(request))
    assert reason is not None
    assert reason.startswith("solprop-native's crystal route does not run ")
    assert re.search(message, reason)


# -- the refusals: the native workspace, the Python checks bypassed --------------------


def _refused_natively(message: str) -> Any:
    return pytest.raises((ValueError, BackendError), match=message)


NATIVE = "is not run on the crystal route by solprop-native"
"""The native workspace's refusal, after the feature's name."""


@pytest.mark.parametrize("name", RUN_FEATURES)
def test_the_workspace_refuses_a_run_s_feature_by_name(name: str, monkeypatch):
    """With the session's and the lowering's refusals bypassed, the start refuses."""
    problem, request = _plane_wave()
    change, _, feature = RUN_FEATURES[name]
    monkeypatch.setattr(native_session, "crystal_refusal", lambda *_: None)
    monkeypatch.setattr(lowering, "crystal_refusal", lambda *_: None)
    native = NativeBackend(problem, request)
    try:
        with _refused_natively(f"{feature} {NATIVE}"):
            run(native, problem, change(request))
    finally:
        native.close()


def _lowered_plane_wave() -> Any:
    from backends.test_native_crystal_seam import _kind  # noqa: PLC0415

    return _kind("plane_wave")[2]


SETUP: dict[str, tuple[str, Any, str]] = {
    "z_slots": (
        "z_slots",
        {"phi": True, "prefactor": False, "slots": 2, "rate": False},
        "a z table's slots",
    ),
    "z_tables": (
        "z_tables",
        [
            {
                "kind": "phi",
                "edges": np.array([0.0, 1.0]),
                "lower": 0.0,
                "upper": 1.0,
                "coefficients": np.zeros((1, 1, 2), dtype=complex),
            }
        ],
        "a z table",
    ),
    "flow_guard": (
        "flow_guard",
        {
            "row_sum": np.ones(1),
            "condition_bound": np.ones((1, 2)),
            "taylor_scale": 1.0,
            "max_squarings": 4,
            "allowance": 1.0,
        },
        "a coupled flow's guard",
    ),
    "runge_kutta dense": (
        "runge_kutta",
        {
            "nodes": np.array([0.0, 0.2, 0.3, 0.8, 8 / 9, 1.0, 1.0]),
            "rtol": 1e-6,
            "atol": 0.0,
            "weights": np.empty(0),
            "dense_weights": np.ones(7),
        },
        "dense output",
    ),
    "adams": (
        "adams",
        {
            "slots": 4,
            "compensated": False,
            "interpolate": False,
            "fused": False,
            "rtol": 1e-6,
            "atol": 0.0,
            "weights": np.empty(0),
        },
        "the Adams march",
    ),
    "low_storage": (
        "low_storage",
        {"flows": 0, "separable": False, "origin": 0.0},
        "the low-storage march",
    ),
    "occupancy": (
        "occupancy",
        {"buckets": np.zeros(4, dtype=np.uint8), "count": 2},
        "a split collar's occupancy",
    ),
}
"""Each set-once record the route does not take: its field, a valid record, and the
feature the workspace names."""


@pytest.mark.parametrize("name", SETUP)
def test_the_workspace_refuses_each_setup_record_by_name(name: str):
    native = _lowered_plane_wave()
    # Premise: the problem alone builds.
    _core.Workspace(native).close()
    native = _lowered_plane_wave()
    field, value, feature = SETUP[name]
    setattr(native, field, value)
    with _refused_natively(f"{feature} {NATIVE}"):
        _core.Workspace(native)


STATE_ENTRIES: dict[str, tuple[Any, str]] = {
    "statistics": (
        lambda workspace: _testing.statistics(
            workspace, 1, np.empty(0), np.empty(0), 0.0, 1.0, 0.0, 1.0
        ),
        "a statistic",
    ),
    "spatial_statistics": (
        lambda workspace: _testing.spatial_statistics(workspace, 1, 1.0, 0.0),
        "a statistic",
    ),
    "aperture_statistics": (
        lambda workspace: _testing.aperture_statistics(
            workspace, 1, np.zeros((1, 11 + GRID.n_omega)), 2, np.zeros((0, 4)), 1.0
        ),
        "a statistic",
    ),
    "plane_fluence_trace": (
        lambda workspace: _testing.plane_fluence_trace(
            workspace, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1, np.ones(1), np.zeros(1)
        ),
        "a statistic",
    ),
    "hold_launch": (
        lambda workspace: _testing.hold_launch(workspace, 0.0),
        "a statistic",
    ),
    "bind_monitor": (
        lambda workspace: _testing.bind_monitor(
            workspace,
            {"weights": np.zeros(4), "column_weights": np.ones(1), "split": False},
            None,
            None,
        ),
        "a boundary monitor",
    ),
    "monitor_reading": (
        _testing.monitor_reading,
        "a boundary monitor",
    ),
    "edge_reading": (
        lambda workspace: _testing.edge_reading(
            workspace, False, False, False, False, False
        ),
        "a boundary monitor",
    ),
}
"""Each state entry a statistic or a monitor reaches, through the private seam."""


@pytest.mark.parametrize("name", STATE_ENTRIES)
def test_the_state_refuses_a_statistic_or_monitor_by_name(name: str):
    """The state's own entry points, reached without a run's start."""
    problem, request = _plane_wave()
    native = NativeBackend(problem, request)
    try:
        workspace = load_native(native, problem.initial.field0)
        call, feature = STATE_ENTRIES[name]
        with _refused_natively(f"{feature} {NATIVE}"):
            call(workspace)
    finally:
        native.close()
