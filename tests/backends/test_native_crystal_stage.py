# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's Runge-Kutta stage on native against ``numpy_ref`` (SEP 8 6.7).

Native runs the crystal route on a field grid: the stage input carried to the
laboratory picture by ``exp(+delta D)`` and synthesised through the field map at
``1 / (n_x n_y)``, the node pass, and the finish, the projection times the prefactor
and the omega window, zero off the sample mask M, carried back by ``exp(-delta D)``;
the accepted state is masked by M after every step, as the reference's.

**Parity.** Every row of ``backends/crystal_rows.py`` without an absorber (each kind,
both oversamplings, the chi(2), Kerr and combined terms, the ``Re D`` loss row) runs
its rungs in the case catalogue (``test_parity_catalogue.py``): one evaluation
(``source``, ``derivative``), one step (``linear``, ``one_step``) and the schedule's
eight steps (``steps``), each within the row's bound (``crystal_rows.field_bound``),
each guarded rung's reference moved by more than a thousand bounds when the row's
term is switched off. Here, one embedded step's three outputs are compared directly:
the solution, the embedded error estimate and the error norm, at bounds formed from
the same per-evaluation budget.

**The mask.** The rows put no light off M, so the mask is tested on its own, on the
line whose grid has in-band samples off M: a launch with content there loads as zero
there, and a step's stage rows are exactly zero there on both backends; and an end
state with that content is zeroed there by the step's finish.

**Other tableaux.** Any embedded pair is admitted: two that are not first-same-as-last
and end at a node below one (``c_last`` 0.5 and 0.75) hold the step's propagator to the
whole step, not the last stage's.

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
from backends import crystal_cases, crystal_rows
from backends.crystal_cases import GRID, LENGTH, make_crystal_problem
from bounds import ladder_bound
from builders import load_reference
from parity_ladder import Built, Row
from sessions.runs import final_field, load_native, native_trial, run
from solprop.backends.export import ExportRecipe
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.session import Start
from solprop.boundaries import SpatialAbsorber
from solprop.boundaries import absorber as build_absorber
from solprop.exceptions import BackendError
from solprop.grid import LineGrid
from solprop.monitor import BoundaryCheck, BoundaryMonitor
from solprop.stats import StatsSpec
from solprop.stepper.controller import PIController
from solprop.stepper.lattice import layout_lattice
from solprop.stepper.multistep import Multistep
from solprop.stepper.tableau import Tableau
from solprop.translate.crystal_assembly import assemble_crystal
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalRoute
from solprop.translate.run_request import RunRequest
from solprop.translate.stage import terms

solprop_native = pytest.importorskip("solprop_native")

from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
    _core,  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    backend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _lowering as lowering,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _statistics as native_statistics,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    session as native_session,
)
from solprop_native._core import (  # noqa: E402  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    _testing,
)
from solprop_native._lowering import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _lower,  # pyright: ignore[reportPrivateUsage]
    _LowerPlan,  # pyright: ignore[reportPrivateUsage]
)

EPS = float(np.finfo(float).eps)
"""The machine epsilon."""


def _param(row: Row):
    marks = [pytest.mark.medium] if row.medium else []
    return pytest.param(row, id=row.id, marks=marks)


ROWS = [_param(row) for row in crystal_rows.base_rows()]
"""Every crystal parity row without an absorber (``test_native_crystal_absorber.py``
holds the in-stage absorbers' rows)."""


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


@dataclasses.dataclass(frozen=True)
class _Trial:
    """One embedded step's outputs: the norm, the end state and the stages.

    ``finished`` is the end state after the accepted step's boundary treatments (the
    mask, and a split-step absorber with the mask after it).
    """

    norm: float
    advanced: np.ndarray
    stages: list[np.ndarray]
    finished: np.ndarray


def _reference_trial(built: Built, launch: np.ndarray, dz: float) -> _Trial:
    """The reference's Runge-Kutta trial from `launch` over `dz`, its end unfinished.

    Its end finished too, as the reference's workspace finishes an accepted step.
    """
    reference = NumpyRefBackend(
        built.problem, built.run_request, grid=built.grid, options=built.options
    )
    try:
        load_reference(reference, launch)
        engine = reference._runge_kutta(reference.workspace)  # pyright: ignore[reportPrivateUsage]
        norm = float(engine.trial(0.0, dz))
        advanced = np.asarray(engine.trial_state)
        finished, _ = reference.workspace.finish(advanced, dz)
        return _Trial(
            norm,
            advanced,
            [np.asarray(stage) for stage in engine.stages],
            np.asarray(finished),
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
        return _Trial(norm, advanced, stages, advanced)
    finally:
        native.close()


@pytest.mark.parametrize("row", ROWS)
def test_one_embedded_step_is_the_reference_s(row: Row, record_property):
    """The solution, the embedded error estimate and the error norm of one trial.

    As :func:`check_embedded_step` holds them.
    """
    check_embedded_step(row, record_property)


def check_embedded_step(
    row: Row,
    record_property: Any,
    *,
    resolution: float = 1e-6,
    finished: bool = False,
) -> None:
    """Assert one trial's solution, error estimate and norm are the reference's.

    Each stage is at most seven evaluations from the state, so it departs from the
    reference's by at most ``b = field_bound(1)`` of the stages' peak ``K``. The
    solution is compared as the ``one_step`` rung is, at ``b`` of its peak: native's
    finished end against the reference's end as its trial leaves it, or, when
    `finished`, as its finish leaves it (a split-step absorber acts there). The error
    estimate ``sum e_i k_i`` departs by at most ``b K sum |e_i|``. The norm
    ``||P dz sum e_i k_i||_M / s`` departs by the estimate's departure carried to the
    end (``|P| <= 1``, ``Re D <= 0``), at most ``sqrt(N_M)`` times its peak, over the
    scale ``s``, plus the norm's relative change with ``s``: the end state's, at most
    ``sqrt(N_M) b`` of its peak over its norm, and ``3 eps`` for the norm's own sums.
    The norm's bound is premised below `resolution` of the norm.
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
    phi = np.asarray(problem.linear.phi_constant)
    # Premises: the error estimate is not zero, the operator does not grow, and every
    # side is finite.
    assert np.max(np.abs(estimate)) > 0.0 and reference.norm > 0.0
    assert np.max(np.real(phi)) <= 0.0
    assert all(np.all(np.isfinite(stage)) for stage in ours.stages)
    norm_bound = embedded_norm_bound(
        built, launch, reference.advanced, reference.stages, reference.norm, dz, bound
    )
    # The norm's bound leaves it meaning: far below the norm itself.
    assert norm_bound < resolution * reference.norm
    expected = reference.finished if finished else reference.advanced
    solution = parity_ladder.peak_departure(ours.advanced, expected)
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


def embedded_norm_bound(
    built: Built,
    state: np.ndarray,
    advanced: np.ndarray,
    stages: list[np.ndarray],
    norm: float,
    dz: float,
    bound: float,
) -> float:
    """Return how far a backend's error norm of one trial departs from `norm`.

    The trial from `state` over `dz` ends at `advanced` with `stages`, as the
    reference takes it, and scores `norm`; each of the other backend's stages departs
    from the reference's by at most `bound` of the stages' peak. The bound of
    :func:`check_embedded_step`: the estimate's departure carried to the end, at most
    ``sqrt(N_M)`` times its peak, over the scale, plus the norm's relative change
    with the scale and ``3 eps`` for its own sums.

    Both backends' norm is the 2-norm over the masked samples ``i`` of ``e_i / s_i``,
    ``s_i`` the scale of the sample's bin. Departures ``delta_i`` of at most ``d``
    each move it, by the triangle inequality, by at most ``||delta / s|| <= d
    sqrt(sum_i 1 / s_i^2)``. One scale ``s`` for every bin makes that ``d sqrt(N_M) /
    s``, the form used then, unchanged. Under a controller's weights each bin's
    scale is ``rtol w_b max(|y|, |y'|) + atol``, and the sum is taken over the masked
    samples' scales. The relative change with the scale is the same either way:
    every bin's scale moves with the one magnitude ``max(|y|, |y'|)``, and ``atol``
    only damps that.
    """
    problem, request = built.problem, built.run_request
    weights = np.asarray(request.stepper.tableau.error_weights, dtype=float)
    peak = max(float(np.max(np.abs(stage))) for stage in stages)
    spread = float(np.sum(np.abs(weights)))
    mask = np.broadcast_to(problem.grids.norm_mask, problem.shape)
    counted = int(np.count_nonzero(mask))
    scale = request.stepper.controller.scale(
        float(np.linalg.norm(state[mask])),
        float(np.linalg.norm(advanced[mask])),
    )
    if isinstance(scale, np.ndarray):
        inverse = 1.0 / np.broadcast_to(scale, problem.shape)[mask]
        carried = dz * spread * bound * peak * math.sqrt(float(np.sum(inverse**2)))
    else:
        carried = math.sqrt(counted) * dz * spread * bound * peak / float(scale)
    return (
        norm
        * (
            math.sqrt(counted)
            * bound
            * float(np.max(np.abs(advanced)))
            / float(np.linalg.norm(advanced[mask]))
            + 3 * EPS
        )
        + carried
    )


def test_the_loss_row_s_operator_decays():
    """The loss row's premise: ``Re D`` non-zero, through D alone (no absorber)."""
    (row,) = [one for one in crystal_rows.base_rows() if crystal_rows.case_of(one).loss]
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


def test_the_load_and_the_stages_leave_nothing_off_the_mask():
    """A launch's content off M loads as zero, and every stage row is zero off M.

    Neither backend carries content off M into a step: the load masks the state by M
    (the column mask), not by the band. What a step can put there is its stages'
    rows, which the finish zeroes off M; with the loaded state zero there, the step's
    end is zero there too. The post-step mask on its own is
    :func:`test_the_step_s_finish_zeroes_an_end_state_off_the_mask`'s.
    """
    problem, request = make_crystal_problem("line", off_mask=True)
    state, off = _off_mask_state(problem)
    # Premise: there are such samples, and the launch holds content there.
    assert np.count_nonzero(off) > 0
    assert np.all(state[off] != 0.0)
    route = problem.route
    assert isinstance(route, CrystalRoute)
    outside = ~np.broadcast_to(
        np.asarray(route.tables.admitted)[:, None, :], problem.shape
    )
    dz = _first_dz(request)
    native = NativeBackend(problem, request)
    try:
        workspace = load_native(native, state)
        loaded = np.asarray(_testing.field(workspace)).reshape(problem.shape).copy()
        native_trial(native, 0.0, dz)
        stages = [
            np.asarray(_testing.stage_to_host(workspace, index)).reshape(problem.shape)
            for index in range(len(request.stepper.tableau.nodes))
        ]
        _testing.finish(workspace, dz)
        ours = np.asarray(_testing.field(workspace)).reshape(problem.shape)
    finally:
        native.close()
    reference = NumpyRefBackend(problem, request)
    try:
        load_reference(reference, state)
        engine = reference._runge_kutta(reference.workspace)  # pyright: ignore[reportPrivateUsage]
        engine.trial(0.0, dz)
        their_stages = [np.asarray(stage).copy() for stage in engine.stages]
        engine.accept(dz)
        theirs = np.asarray(reference.workspace.committed())
    finally:
        reference.close()
    assert np.all(loaded[off] == 0.0)
    # Premise: the stages are not zero on M.
    assert all(np.any(stage[~outside] != 0.0) for stage in stages)
    assert all(np.all(stage[outside] == 0.0) for stage in stages)
    assert all(np.all(stage[outside] == 0.0) for stage in their_stages)
    assert np.all(theirs[off] == 0.0)
    assert np.all(ours[off] == 0.0)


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
        for one in crystal_rows.base_rows()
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


def _row(row_id: str) -> Row:
    """The crystal row `row_id`, with or without an absorber."""
    (row,) = [
        one
        for one in (
            *crystal_rows.base_rows(),
            *crystal_rows.in_stage_rows(),
            *crystal_rows.split_rows(),
        )
        if one.id == row_id
    ]
    return row


def native_crystal_rows(
    built: Built, chunk: int, *, device: bool = False
) -> dict[str, int]:
    """The crystal route's rows of native's ledger, bytes, from the problem's extents.

    Written from the allocations the route makes, not read from native: the three
    padded component volumes (``stride``: the samples rounded up to four complex
    values, 64 B); the node pass's rows, ``3 chunk`` of ``n_to / 2 + 1`` complex and
    ``n_to`` real values; the tables, the source's views alone (the field map, the
    fine window, the crop and the fine bins outside it as 8-byte indices), with the
    in-stage temporal factor (``n_to``), the collar's (``n_nodes``) and the split's
    rate and factor (``n_t`` each), each when it acts; the two branch volumes under an
    in-stage absorber or the split; the split's own rows, ``2 chunk`` of
    ``n_t / 2 + 1`` complex and ``n_t`` real values. Beside them the workspace's
    temporal rates as lowered: ``absorber.fine`` (``n_to``) under an in-stage absorber
    and ``absorber.coarse`` (``n_t``) beside a temporal absorber under either scheme;
    a device build holds its own split factor (``n_t``) as well. There is no
    projection row (the reference holds 32 B a sample in ``crystal_projection``): the
    projection is formed in the stage's finish.

    The problem's host copies (``host_problem_arrays``) are the grid's (the crop as
    8-byte indices, the two byte masks, the frequency window and the frequencies,
    ``n_omega`` each; the fine time window and the carrier, ``n_to`` real and complex),
    the tableau's (``s^2 + 3 s`` values of ``s`` stages), the two temporal rates where
    they are lowered, and the crystal arrays kept after upload: the column weights
    (``n_modes``) and the statistics' tables, ``q`` (``2 n_modes``), the product box
    (``n_modes`` bytes), the spectral rate (``n_omega``) and the transverse rate
    (``n_modes``), and the on-axis weights (``n_modes`` complex); the field map, D,
    the prefactor row, the sample mask, the laboratory tensor and the collar's rates
    are released there.
    """
    problem = built.problem
    route = problem.route
    assert isinstance(route, CrystalRoute)
    n_modes, n_pol, n_omega = problem.shape
    n_t, n_to = problem.grids.n_t, problem.grids.n_to
    geometry = problem.transform.geometry
    collar = geometry is not None and bool(np.any(geometry.absorber_rate))
    responses = problem.responses
    temporal = responses.temporal_absorber is not None
    in_stage = temporal and responses.absorber_scheme == "nonlinear"
    split = temporal and responses.absorber_scheme == "split_step"
    stride = -(-n_modes * n_omega // 4) * 4
    gaps = n_to // 2 + 1 - n_omega
    tables = (
        8 * (route.tables.field_map.size + n_to + n_omega + gaps)
        + (8 * n_to if in_stage else 0)
        + (8 * n_modes if collar else 0)
        + (16 * n_t if split else 0)
    )
    stages = built.run_request.stepper.tableau.n_stages
    rates = (8 * n_to if collar or in_stage else 0) + (8 * n_t if temporal else 0)
    host = (
        (8 + 2 + 16) * n_omega
        + (8 + 16) * n_to
        + 8 * (stages * stages + 3 * stages)
        + rates
        + 8 * n_modes
        + (16 + 1 + 8) * n_modes
        + 8 * n_omega
        + 16 * n_modes
    )
    return {
        "crystal_scratch": 3 * stride * 16,
        "crystal_node_buffers": 3 * chunk * ((n_to // 2 + 1) * 16 + n_to * 8),
        "crystal_tables": tables,
        "crystal_absorber": 2 * stride * 16 if collar or in_stage or split else 0,
        "crystal_split_rows": (
            2 * chunk * ((n_t // 2 + 1) * 16 + n_t * 8) if split else 0
        ),
        "crystal_operator": n_modes * n_pol * n_omega * 16,
        "crystal_prefactor": n_omega * 16,
        "absorber_rates": rates + (8 * n_t if split and device else 0),
        # The separable stage's gaps are not allocated: the node pass holds its own.
        "fine_gaps": 0,
        "host_problem_arrays": host,
    }


LEDGER_CASES = {
    "9x12 no absorber": "crystal cartesian 9x12 chi2 n_to/n_t 2",
    "9x12 temporal in-stage": "crystal cartesian 9x12 temporal in-stage",
    "9x12 split": "crystal cartesian 9x12 temporal split",
    "line no absorber": "crystal line chi2 n_to/n_t 2",
    "line temporal in-stage": "crystal line temporal in-stage",
    "line collar": "crystal line collar",
    "line collar + temporal in-stage": "crystal line collar + temporal in-stage",
    "line split": "crystal line temporal split",
    "line collar + split": "crystal line collar + temporal split",
    "plane wave no absorber": "crystal plane wave chi2 n_to/n_t 2",
    "plane wave temporal in-stage": "crystal plane wave temporal in-stage",
    "plane wave split": "crystal plane wave temporal split",
}
"""Each absorber configuration's row: on the 9 x 12 plane where the catalogue has
one, on the line otherwise and beside it, and on the plane wave under both schemes."""


def _ledger_param(name: str):
    marks = [pytest.mark.medium] if _row(LEDGER_CASES[name]).medium else []
    return pytest.param(LEDGER_CASES[name], id=name, marks=marks)


LEDGER_PARAMS = [_ledger_param(name) for name in LEDGER_CASES]
"""The ledger's configurations, each medium as its row is."""


@pytest.mark.parametrize("row_id", LEDGER_PARAMS)
def test_the_ledger_holds_the_absorber_s_allocations(row_id: str):
    """Every crystal row at its bytes, by configuration, the rates the workspace
    still holds and the problem's host copies (:func:`native_crystal_rows`).

    The collar's factor is a table row of its own only when a rate is not zero; the
    split's rows and its rate and factor only under ``"split_step"``; the branch
    volumes under either. The node pass's rows are the same with every absorber:
    the in-stage temporal pair runs on their leading rows. The column weights are
    host copies, with the problem's others; the host keeps no other crystal array,
    so a build that kept the collar's rates (``8 n_nodes``) or the laboratory tensor
    (144 B) after upload fails here.
    """
    built = _row(row_id).build()
    problem = built.problem
    native = _native(built)
    try:
        ledger = native.memory_ledger()
        chunk = native.metadata()["node_chunk"]
    finally:
        native.close()
    assert isinstance(chunk, int)
    n_modes, _, n_omega = problem.shape
    # Premises: the node chunk the route runs, with a remainder off the plane wave,
    # and a fine spectrum wider than the stored one.
    if problem.transform.geometry is None:
        assert n_modes == 1 and chunk == 1
    else:
        assert chunk == crystal_rows.NODE_CHUNK and n_modes % chunk != 0
    assert problem.grids.n_to // 2 + 1 > n_omega
    # The host copies' premises: the grid's arrays at their extents and a tableau
    # with an error row, as lowered.
    grids = problem.grids
    assert grids.crop_index.size == grids.omega.size == n_omega
    assert grids.t_window_fine.size == grids.n_to
    tableau = built.run_request.stepper.tableau
    assert tableau.matrix.size == tableau.n_stages**2
    assert tableau.error_weights is not None
    expected = native_crystal_rows(built, chunk)
    assert {name: ledger[name] for name in expected} == expected


def test_the_ledger_holds_the_route_s_allocations():
    """The workspace's own buffers the route does not read are not allocated: the
    node pass holds its own. The route's rows are asserted by configuration in
    :func:`test_the_ledger_holds_the_absorber_s_allocations`, this row among them."""
    built = _row("crystal cartesian 9x12 chi2 n_to/n_t 2").build()
    native = _native(built)
    try:
        ledger = native.memory_ledger()
    finally:
        native.close()
    # The two-branch scratch and the statistics weight are not allocated, nor the
    # workspace's own chunk-sized temporal rows and spectra: the node pass holds its
    # own (``crystal_node_buffers``).
    assert ledger["transverse_scratch"] == 0
    assert ledger["statistics_power_weight"] == 0
    unused = (
        "absorber_spectrum",
        "absorber_time",
        "fine_spectrum",
        "modal_time",
        "projected",
        "projected_spectrum",
        "statistics_power",
        "statistics_spectrum",
        "statistics_time",
        "statistics_weighted_time",
    )
    assert {name: ledger[name] for name in unused} == dict.fromkeys(unused, 0)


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
        "crystal_absorber",
        "crystal_split_rows",
        "crystal_operator",
        "crystal_prefactor",
        "crystal_statistics",
        "crystal_monitor_rows",
        "crystal_time_domain",
        "crystal_real_space",
    )
    assert {name: ledger[name] for name in rows} == dict.fromkeys(rows, 0)


# -- the refusals: the backend, in the user's terms ------------------------------------


def _plane_wave() -> tuple[PropagationProblem, RunRequest]:
    return make_crystal_problem("plane_wave")


def _integrator(request: RunRequest, integrator: object) -> RunRequest:
    return dataclasses.replace(
        request,
        integration=dataclasses.replace(request.integration, method=integrator),
    )


@pytest.mark.gpu
def test_a_cuda_build_runs_the_route():
    """On a CUDA build, as installed and with nothing patched, the backend builds the
    plane wave and steps it to a finite field."""
    if not backend._on_device():  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
        pytest.skip("the installed solprop-native build has no accelerator backend")
    problem, request = _plane_wave()
    native = NativeBackend(problem, request)
    try:
        result = run(native, problem, request)
    finally:
        native.close()
    assert np.all(np.isfinite(np.asarray(result.fields[-1])))


def test_a_hip_build_refuses_the_route_by_name(monkeypatch):
    """Any build taken for a HIP device build: the backend refuses the route before
    anything is built, naming HIP and saying that its kernels are compile-checked
    only."""
    problem, request = _plane_wave()
    monkeypatch.setattr(backend, "_on_device", lambda: True)
    facts = SimpleNamespace(info={"device_backend": "hip"})
    monkeypatch.setattr(backend, "_build_facts", lambda: facts)
    with pytest.raises(BackendError) as refused:
        NativeBackend(problem, request)
    text = str(refused.value)
    assert "CrystalRoute) does not run a HIP device build" in text
    assert "compile-checked only" in text


@pytest.mark.parametrize(
    ("integrator", "message"),
    [
        (Multistep(), r"a multistep march \(Multistep\)"),
    ],
    ids=["multistep"],
)
def test_a_march_the_route_does_not_run_is_refused_by_name(integrator, message):
    problem, request = _plane_wave()
    with pytest.raises(BackendError, match=r"CrystalRoute\) does not run " + message):
        NativeBackend(problem, _integrator(request, integrator))


def test_a_weighted_controller_is_built_with_its_scale_and_partials():
    """The weighted error norm is built on the route: a backend is constructed, and
    its ledger holds the weighted control's row, which only the weighted norm
    allocates."""
    problem, request = _plane_wave()
    controller = request.error_control.controller
    weighted = PIController(
        rtol=controller.rtol,
        atol=controller.atol,
        weights=np.ones(problem.shape[-1]),
    )
    asked = dataclasses.replace(
        request,
        error_control=dataclasses.replace(request.error_control, controller=weighted),
    )
    # Premise: the request asks for the weighted norm, the plain one does not.
    assert asked.stepper.controller.weights is not None
    native = NativeBackend(problem, asked)
    plain = NativeBackend(problem, request)
    try:
        assert native.memory_ledger()["weighted_control"] > 0
        assert plain.memory_ledger().get("weighted_control", 0) == 0
    finally:
        native.close()
        plain.close()


@pytest.mark.medium
def test_a_user_s_split_step_absorber_is_built_and_runs(record_property):
    """Alone and beside a node collar: the split is built and its march is the
    reference's, within ``field_bound(8)``, each on its eight steps.

    Switching every absorber off moves the reference's end by more than a thousand of
    that bound; beside the collar, so does switching the split alone off.
    """
    from backends.test_native_crystal_seam import _assembled_with  # noqa: PLC0415

    split = _assembled_with(
        "plane_wave", absorber=build_absorber(GRID), absorber_scheme="split_step"
    )
    collared = _assembled_with(
        "line",
        LineGrid(300e-6, 32, collar_fraction=1.5),
        absorber=build_absorber(GRID),
        absorber_scheme="split_step",
        spatial_absorber=SpatialAbsorber(),
    )
    for name, (problem, request) in (("plane wave", split), ("collar", collared)):
        # Premise: the split scheme with its crossing limit.
        assert crystal_rows.split_absorber(problem)
        assert problem.split_crossing is not None
        ours = final_field(NativeBackend(problem, request), problem, owns=True)
        theirs = final_field(NumpyRefBackend(problem, request), problem, owns=True)
        bound = crystal_rows.field_bound(8, Built(problem, request, GRID))
        switched = {"every absorber": crystal_rows.without_absorber(problem)}
        if name == "collar":
            responses = dataclasses.replace(
                problem.responses, temporal_absorber=None, temporal_absorber_fine=None
            )
            # Premise: the collar stays when the split is switched off.
            geometry = problem.transform.geometry
            assert geometry is not None and np.any(geometry.absorber_rate)
            switched["the split"] = dataclasses.replace(
                problem, responses=responses, split_crossing=None
            )
        measured = parity_ladder.peak_departure(ours, theirs)
        record_property(f"{name} measured", measured)
        record_property(f"{name} bound", bound)
        for what, off_problem in switched.items():
            off = final_field(
                NumpyRefBackend(off_problem, request), off_problem, owns=True
            )
            guard = parity_ladder.peak_departure(off, theirs) / bound
            record_property(f"{name} guard, {what} off", guard)
            assert guard > parity_ladder.DETECTION, (name, what, guard)
        assert measured <= bound


@pytest.mark.medium
def test_a_user_s_in_stage_absorbers_are_built_and_run(record_property):
    """A user's own temporal absorber, its spectral rate in ``D``, and a node collar.

    The temporal absorber's spectral collar makes ``Re D`` non-zero on M, where the
    in-stage term meets it: its march's end is the reference's within
    ``field_bound(40)``, and switching every absorber off moves the reference's end by
    more than a thousand of that bound. The collar's march, on its eight steps, is
    the reference's within ``field_bound(8)``, and switching the collar off moves the
    reference's end by more than a thousand of that bound.
    """
    from backends.test_native_crystal_seam import _assembled_with  # noqa: PLC0415

    problem, request = _assembled_with(
        "plane_wave", steps=40, absorber=build_absorber(GRID)
    )
    route = problem.route
    assert isinstance(route, CrystalRoute)
    admitted = np.broadcast_to(
        np.asarray(route.tables.admitted)[:, None, :], problem.shape
    )
    # Premise: the spectral rate is not zeroed, so D decays on M.
    assert np.any(np.real(np.asarray(problem.linear.phi_constant))[admitted] < 0.0)
    ours = final_field(NativeBackend(problem, request), problem, owns=True)
    theirs = final_field(NumpyRefBackend(problem, request), problem, owns=True)
    bound = crystal_rows.field_bound(40, Built(problem, request, GRID))
    plain = crystal_rows.without_absorber(problem)
    off = final_field(NumpyRefBackend(plain, request), plain, owns=True)
    measured = parity_ladder.peak_departure(ours, theirs)
    guard = parity_ladder.peak_departure(off, theirs) / bound
    record_property("measured", measured)
    record_property("bound", bound)
    record_property("ratio", measured / bound)
    record_property("guard", guard)
    assert guard > parity_ladder.DETECTION
    assert measured <= bound
    collar = _assembled_with(
        "line",
        LineGrid(300e-6, 32, collar_fraction=1.5),
        spatial_absorber=SpatialAbsorber(),
    )
    collar_problem, collar_request = collar
    # Premise: a node collar in-stage, no temporal absorber.
    assert crystal_rows.in_stage_absorber(collar_problem)
    assert collar_problem.responses.temporal_absorber is None
    ended = final_field(NativeBackend(*collar), collar_problem, owns=True)
    reference_end = final_field(NumpyRefBackend(*collar), collar_problem, owns=True)
    collar_bound = crystal_rows.field_bound(8, Built(*collar, GRID))
    no_collar = crystal_rows.without_absorber(collar_problem)
    collar_off = final_field(
        NumpyRefBackend(no_collar, collar_request), no_collar, owns=True
    )
    collar_measured = parity_ladder.peak_departure(ended, reference_end)
    collar_guard = (
        parity_ladder.peak_departure(collar_off, reference_end) / collar_bound
    )
    record_property("collar measured", collar_measured)
    record_property("collar bound", collar_bound)
    record_property("collar guard", collar_guard)
    assert collar_guard > parity_ladder.DETECTION
    assert collar_measured <= collar_bound


def _observation(request: RunRequest, **changes: object) -> RunRequest:
    return dataclasses.replace(
        request, observation=dataclasses.replace(request.observation, **changes)
    )


NATIVE = "is not run on the crystal route by solprop-native"
"""The native workspace's refusal, after the feature's name."""


RUN_FEATURES: dict[str, tuple[Any, str, str]] = {
    "statistics": (
        lambda request: request.for_run(stats=StatsSpec(names=("fwhm_t",))),
        r"statistics \('fwhm_t',\)",
        r"statistic `fwhm_t` is not evaluated on the crystal route",
    ),
    "lattice": (
        lambda request: dataclasses.replace(
            request, lattice=layout_lattice(0.0, LENGTH, spacing=LENGTH / 4)
        ),
        r"a phase-plane lattice",
        f"a lattice of phase planes {NATIVE}",
    ),
    "monitor": (
        lambda request: dataclasses.replace(
            request,
            boundary=dataclasses.replace(
                request.boundary,
                monitor=BoundaryMonitor.build(GRID, None, BoundaryCheck()),
            ),
        ),
        r"this boundary monitor: a boundary monitor on the plane-wave crystal route "
        r"reads the branch amplitudes with the tables' column weights",
        "a boundary monitor on the crystal route reads the tables' column weights",
    ),
}
"""A run's feature: the request that asks for it, the session's refusal, and
native's own: the workspace's at the run's start, and for a statistic the route never
evaluates the native plan's, as it is built."""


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


@pytest.mark.parametrize(
    "name", [name for name in RUN_FEATURES if name != "statistics"]
)
def test_the_workspace_refuses_a_run_s_feature_by_name(name: str, monkeypatch):
    """With the session's and the lowering's refusals bypassed, native refuses.

    The adapter's own check of the statistics' names is bypassed too, so that the
    plan reaches native. The statistics' entry is not run here: the catalogue refuses
    ``fwhm_t`` before native on every backend, and the adapter lowers no output for
    it; the native plan's check of it is held by the seam's
    ``test_a_statistic_outside_the_crystal_set_is_refused_by_the_plan``.
    """
    problem, request = _plane_wave()
    change, _, native_message = RUN_FEATURES[name]
    monkeypatch.setattr(native_session, "crystal_refusal", lambda *_: None)
    monkeypatch.setattr(lowering, "crystal_refusal", lambda *_: None)
    monkeypatch.setattr(native_statistics, "uncovered", lambda *_: ())
    native = NativeBackend(problem, request)
    try:
        with _refused_natively(native_message):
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


# -- dense output at a run's start and a probe's ---------------------------------------


def _adaptive_dense() -> tuple[PropagationProblem, RunRequest, RunRequest]:
    """The plane wave on adaptive steps, and the same request asking for dense output.

    A fixed schedule's dense output is refused by ``validate_run`` before any backend
    sees it; on adaptive steps the request reaches the backend. The backend is built
    on the request without it, whose records configure no dense weights (the setup's
    own refusal), so that the run's or the probe's start is the one that refuses.
    """
    case = crystal_cases.crystal_case("plane_wave")
    problem, request = assemble_crystal(
        GRID,
        case.space,
        case.medium,
        case.orientation,
        crystal_cases.crystal_launch("plane_wave"),
        frame=crystal_cases.FRAME,
        thresholds=case.thresholds,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[LENGTH / 2, LENGTH],
        dz_max=LENGTH,
        dz_init=LENGTH / 8,
    )
    dense = _observation(request, dense=True)
    assert request.stepper.schedule is None and dense.stepper.interpolate_planes
    return problem, request, dense


def _bypassed(monkeypatch) -> None:
    monkeypatch.setattr(native_session, "crystal_refusal", lambda *_: None)
    monkeypatch.setattr(lowering, "crystal_refusal", lambda *_: None)


def test_a_run_s_start_refuses_dense_output_by_name(monkeypatch):
    """With the session's and the lowering's refusals bypassed, the start refuses."""
    problem, request, dense = _adaptive_dense()
    _bypassed(monkeypatch)
    native = NativeBackend(problem, request)
    try:
        # The start's own name, not the state's dense extension's below it.
        with _refused_natively(f"^dense output {NATIVE}"):
            run(native, problem, dense)
    finally:
        native.close()


def test_a_probe_s_start_refuses_dense_output_by_name(monkeypatch):
    """A probe's start reads the backend's own request, swapped after the build."""
    problem, request, dense = _adaptive_dense()
    _bypassed(monkeypatch)
    native = NativeBackend(problem, request)
    try:
        native._request = dense  # pyright: ignore[reportPrivateUsage]
        with _refused_natively(f"^dense output {NATIVE}"):
            native.timing_probe(Start.entrance(problem))
    finally:
        native.close()


# -- exports -------------------------------------------------------------------------


def test_a_plane_wave_s_power_export_is_the_reference_s():
    """A crystal's equal-flux amplitudes are the stored quantity (SEP 8 section 4.4).

    Both backends drop the power conversion on the crystal route, the plane wave's
    included, and export the field as the identity recipe does.
    """
    problem, request = _plane_wave()
    # Premise: the plane wave has no spatial geometry, so only the route drops it.
    assert problem.transform.geometry is None
    recipe = ExportRecipe(power=True, optics=False)
    identity = ExportRecipe(power=False, optics=False)
    fields = {}
    for name, backend_class in (("native", NativeBackend), ("ref", NumpyRefBackend)):
        for label, chosen in (("power", recipe), ("identity", identity)):
            built = backend_class(problem, request)
            try:
                landed = run(built, problem, request, export=chosen)
            finally:
                built.close()
            fields[name, label] = np.asarray(landed.fields[-1])
    assert np.array_equal(fields["native", "power"], fields["native", "identity"])
    assert np.array_equal(fields["ref", "power"], fields["ref", "identity"])
    bound = crystal_rows.field_bound(8, Built(problem, request, GRID))
    departure = parity_ladder.peak_departure(
        fields["native", "power"], fields["ref", "power"]
    )
    assert departure <= bound


# -- the lowering's node chunk --------------------------------------------------------


def test_a_given_node_chunk_is_clamped_to_the_node_count():
    problem, request = make_crystal_problem("cartesian")
    n_nodes = problem.transform.n_nodes
    native = _lower(
        problem, request, _LowerPlan(terms=terms(problem), node_chunk=10 * n_nodes)
    )
    assert native.dims.node_chunk == n_nodes
    # And a chunk below the count is kept.
    native = _lower(problem, request, _LowerPlan(terms=terms(problem), node_chunk=3))
    assert native.dims.node_chunk == 3


# -- the linear rung against the exact propagator -------------------------------------


LINEAR_ROWS = [
    _param(row)
    for row in crystal_rows.base_rows()
    if row.id
    in {
        "crystal plane wave chi2 n_to/n_t 2",
        "crystal cartesian 9x12 chi2 n_to/n_t 2",
        "crystal line chi2 n_to/n_t 2 Re D",
    }
]
"""One row of each kind, the loss row for ``Re D``."""


@pytest.mark.parametrize("row", LINEAR_ROWS)
def test_the_linear_rung_is_the_exact_propagator_s(row: Row, record_property):
    """One step of a launch at ``1e-20`` against ``exp(D dz) u`` on M, zero off it.

    The step's nonlinear part is at most the full-scale step's departure from the
    exact linear one, ``r``, times ``1e-20`` (chi(2)) of the field; the bound is
    the one-step budget plus that, both fixed before the native run.
    """
    built = row.build()
    problem, request = built.problem, built.run_request
    route = problem.route
    assert isinstance(route, CrystalRoute)
    dz = _first_dz(request)
    phi = np.asarray(problem.linear.phi_constant)
    admitted = np.broadcast_to(
        np.asarray(route.tables.admitted)[:, None, :], problem.shape
    )
    launch = parity_ladder.masked_launch(problem)
    exact = np.where(admitted, np.exp(phi * dz) * launch, 0.0)
    full = parity_ladder.one_step(NumpyRefBackend, built)
    nonlinear = parity_ladder.peak_departure(full, exact)
    # Premises: the propagator turns the field (a missing or conjugated one fails), and
    # the full-scale step's nonlinear part is below the field.
    assert float(np.max(np.abs(np.imag(phi)))) * dz > 1.0
    assert nonlinear < 1.0
    bound = crystal_rows.field_bound(1, built) + parity_ladder.LINEAR_SCALE * nonlinear
    ours = parity_ladder.linear(NativeBackend, built)
    departure = parity_ladder.peak_departure(ours, parity_ladder.LINEAR_SCALE * exact)
    record_property("measured", departure)
    record_property("bound", bound)
    assert departure <= bound


# -- an embedded pair that is not first-same-as-last ----------------------------------


MIDPOINT = Tableau(
    name="midpoint-euler",
    nodes=np.array([0.0, 0.5]),
    matrix=np.array([[0.0, 0.0], [0.5, 0.0]]),
    solution_weights=np.array([0.0, 1.0]),
    error_weights=np.array([-1.0, 1.0]),
    order=2,
    embedded_order=1,
    first_same_as_last=False,
)
"""The explicit midpoint rule with Euler embedded: two stages, ``c_last = 1/2``."""

THREE_STAGE = Tableau(
    name="three-stage",
    nodes=np.array([0.0, 0.5, 0.75]),
    matrix=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.75, 0.0]]),
    solution_weights=np.array([2 / 9, 1 / 3, 4 / 9]),
    error_weights=np.array([2 / 9, 1 / 3 - 1.0, 4 / 9]),
    order=3,
    embedded_order=1,
    first_same_as_last=False,
)
"""Bogacki-Shampine's first three stages, ``c_last = 3/4``, not first-same-as-last."""


@pytest.mark.parametrize("tableau", [MIDPOINT, THREE_STAGE], ids=lambda one: one.name)
def test_a_pair_ending_below_one_carries_the_whole_step(
    tableau: Tableau, record_property
):
    """One step and eight on the loss row, at the row's budget per evaluation.

    The step's propagator is ``exp(dz D)``, not the last stage's ``exp(c_last dz D)``:
    on the loss row the two differ by far more than the bound. Each step takes
    ``n_stages`` evaluations, none recycled; the bound is the row's per-evaluation
    budget times the evaluations, as ``crystal_rows.field_bound`` forms it for seven.
    """
    (row,) = [one for one in crystal_rows.base_rows() if crystal_rows.case_of(one).loss]
    built = row.build()
    problem = built.problem
    request = dataclasses.replace(
        built.run_request,
        integration=dataclasses.replace(built.run_request.integration, tableau=tableau),
    )
    built = dataclasses.replace(built, run_request=request)
    stages = len(tableau.nodes)
    dz = _first_dz(request)

    def bound(steps: int) -> float:
        evaluations = stages * steps
        return ladder_bound(
            "native",
            evaluations * crystal_rows.per_evaluation(built),
            built.grid.n_to,
            evaluations,
        )

    one, eight = bound(1), bound(8)
    launch = parity_ladder.masked_launch(problem)
    reference = _reference_trial(built, launch, dz)
    phi = np.asarray(problem.linear.phi_constant)
    stale = np.exp(phi * dz * (float(tableau.nodes[-1]) - 1.0)) * reference.advanced
    # Premises: the pair is the kind asked for, and the last stage's propagator would
    # miss by far more than the bound.
    assert not tableau.first_same_as_last and tableau.nodes[-1] < 1.0
    assert request.stepper.tableau is tableau
    assert parity_ladder.peak_departure(stale, reference.advanced) > 1e3 * one
    native = _native(built)
    try:
        load_native(native, launch)
        before = native._diagnostics()["rk_source_evaluations"]  # pyright: ignore[reportPrivateUsage]
        native_trial(native, 0.0, dz)
        evaluations = native._diagnostics()["rk_source_evaluations"] - before  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()
    assert evaluations == stages
    ours = _native_trial(built, launch, dz)
    step = parity_ladder.peak_departure(ours.advanced, reference.advanced)
    marched = []
    for backend_class in (NativeBackend, NumpyRefBackend):
        made = backend_class(problem, request, grid=built.grid, options=built.options)
        try:
            marched.append(np.asarray(run(made, problem, request).fields[-1]))
        finally:
            made.close()
    steps = parity_ladder.peak_departure(*marched)
    record_property("one step measured", step)
    record_property("one step bound", one)
    record_property("eight steps measured", steps)
    record_property("eight steps bound", eight)
    assert step <= one
    assert steps <= eight
