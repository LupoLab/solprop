# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's absorbers on native against ``numpy_ref`` (SEP 8 6.5).

Inside each stage the node collar (under either absorber scheme) and the temporal
absorber (under the ``"nonlinear"`` scheme) add their term to the stage's derivative:
the branch amplitudes at the laboratory nodes times minus half of each power rate, the
temporal one applied on the fine time grid, zero off the sample mask M, carried back
by ``exp(-delta D)`` beside the normalised polarisation and not multiplied by the
prefactor.

**Parity.** Each row of ``crystal_rows.in_stage_rows`` runs its rungs (the
derivative, one step, the schedule's steps) in the case catalogue
(``test_parity_catalogue.py``) within ``crystal_rows.field_bound``, switching every
absorber off moving the reference by more than a thousand bounds. Here, one embedded
step's solution, error estimate and norm are compared as for the rows without an
absorber; and an adaptive march, which rejects its first steps, takes the reference's
accepted and rejected steps and ends at its state.

**The mask.** On the cutoff line, whose band has samples off M, the term has content
there before its mask: every stage row is exactly zero there on both backends; and a
step on which ``exp(-delta D)`` overflows off M leaves no NaN and no infinity, because
the finish never forms it there.

**No rate.** A problem whose temporal rate is zero everywhere carries no absorber to
native and takes the stage without one, bit for bit.

**The split.** Under the ``"split_step"`` scheme the temporal absorber acts once after
each accepted step: the state masked by M, carried to the laboratory nodes, each
node's time signal times ``exp(-rate(t) dz / 2)`` on the coarse grid, carried back and
masked by M again. Each row of ``crystal_rows.split_rows`` runs its rungs (one step,
the schedule's steps) in the case catalogue; here, one embedded step against the
reference's finished end; the energy the split removes over a row's march; the trial
state of an assembled split problem zero off M, and a state seeded off M masked before
the split and after it; the step after a split evaluates its first stage again; the
node collar beside the split stays in the stages; a monitor admitted on a split
problem; and an adaptive march, which rejects its first step, takes the reference's
steps, with the split's walk-off buckets passed for its crossing limit.
"""

import dataclasses
import math
from typing import Any, cast

import numpy as np
import pytest

import parity_ladder
from backends import crystal_rows
from backends.crystal_cases import COLLAR_LINE, GRID, LENGTH, make_crystal_variant
from backends.test_native_crystal_seam import (
    _assembled_with,  # pyright: ignore[reportPrivateUsage]
    _lowered,  # pyright: ignore[reportPrivateUsage]
)
from backends.test_native_crystal_stage import (
    _first_dz,  # pyright: ignore[reportPrivateUsage]
    _native_trial,  # pyright: ignore[reportPrivateUsage]
    _reference_trial,  # pyright: ignore[reportPrivateUsage]
    check_embedded_step,
    embedded_norm_bound,
)
from bounds import ladder_bound
from builders import load_reference
from parity_ladder import DETECTION, Built, Row
from sessions.runs import final_field, load_native, native_trial, run
from solprop.backends import node_chunk, rk_core
from solprop.backends.node_chunk import crystal_node_bytes, plan_node_chunk
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.backends.numpy_ref.engines import NumpyRungeKutta
from solprop.backends.records import runge_kutta_policy
from solprop.backends.session import ExecutionOptions
from solprop.boundaries import SpatialAbsorber, absorber
from solprop.constants import EPS0, C
from solprop.fourier import energy_weights
from solprop.grid import TimeGrid
from solprop.monitor import BoundaryCheck, BoundaryMonitor
from solprop.stepper.schedule import StepTargets, landing
from solprop.translate import crystal_assembly
from solprop.translate.problem import PropagationProblem
from solprop.translate.routes import CrystalRoute
from solprop.translate.run_request import RunRequest

solprop_native = pytest.importorskip("solprop_native")

from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
    _core,  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    session as native_session,
)
from solprop_native._core import (  # noqa: E402  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    _testing,
)


def _param(row: Row):
    marks = [pytest.mark.medium] if row.medium else []
    return pytest.param(row, id=row.id, marks=marks)


IN_STAGE = [_param(row) for row in crystal_rows.in_stage_rows()]
"""Every row with an in-stage absorber alone."""

CUTOFF = [
    _param(row)
    for row in crystal_rows.in_stage_rows()
    if crystal_rows.case_of(row).cutoff
]
"""The in-stage rows on the cutoff line: in-band samples off M."""

LEAST_OFF_MASK = 250
"""The least in-band samples off M on the cutoff line (measured: 275)."""

OFF_MASK_SHARE = 0.25
"""The least peak of the term at in-band samples off M before its mask, relative to
its peak on M, on the cutoff rows' launch (measured: 0.765 with the temporal rate,
0.573 with the node rate)."""


NORM_RESOLUTION = {
    "crystal cartesian 9x12 temporal in-stage": 1e-5,
    "crystal cartesian 20x22 collar + temporal in-stage": 1e-5,
}
"""The embedded step's norm bound, at most this share of the norm, on the rows that
need more than the helper's ``1e-6``. On the 9 x 12 plane's in-stage row the bound is
7.407e-6 of the norm: the temporal term raises the stages' peak K to 3.383e10 from
6.765e7 without it while the error estimate and the norm stay where they were, and
the bound's dominant term grows with K. On the 20 x 22 plane with the temporal term
beside the collar the bound is 1.262e-6 of the norm, against 3.245e-8 with the
collar alone. Every other row keeps ``1e-6``; the closest, ``line temporal in-stage
n_to/n_t 4``, sits at 9.712e-7."""


# -- parity ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", IN_STAGE)
def test_one_embedded_step_of_each_in_stage_row_is_the_reference_s(
    row: Row, record_property
):
    """One trial's solution, error estimate and norm, each stage carrying the term.

    The norm's bound is premised below ``1e-6`` of the norm, as on the rows without an
    absorber, but on the rows :data:`NORM_RESOLUTION` names.
    """
    if row.id in NORM_RESOLUTION:
        check_embedded_step(row, record_property, resolution=NORM_RESOLUTION[row.id])
    else:
        check_embedded_step(row, record_property)


# -- the mask -------------------------------------------------------------------------


def _in_band_off_mask(problem: PropagationProblem) -> np.ndarray:
    """The state's in-band samples off M, ``(n_modes, 2, n_omega)``."""
    route = problem.route
    assert isinstance(route, CrystalRoute)
    admitted = np.asarray(route.tables.admitted)
    active = np.asarray(problem.grids.active_mask)
    return np.broadcast_to((~admitted & active[None, :])[:, None, :], problem.shape)


def _off_mask(problem: PropagationProblem) -> np.ndarray:
    """The state's samples off M, ``(n_modes, 2, n_omega)``."""
    route = problem.route
    assert isinstance(route, CrystalRoute)
    admitted = np.asarray(route.tables.admitted)
    return np.broadcast_to(~admitted[:, None, :], problem.shape)


@pytest.mark.parametrize("row", CUTOFF)
def test_the_term_is_zero_off_the_mask(row: Row):
    """Each stage row of one trial is exactly zero off M, on both backends.

    The term has content there before its mask: the reference's term of the launch
    with M taken as every sample peaks at more than :data:`OFF_MASK_SHARE` of its
    peak at in-band samples off M.
    """
    built = row.build()
    problem = built.problem
    in_band = _in_band_off_mask(problem)
    outside = _off_mask(problem)
    launch = parity_ladder.masked_launch(problem)
    # The reference's term in one chunk: the chunking does not change it.
    term = CrystalPass(problem, node_chunk=problem.shape[0])
    masked = term.absorber_term(launch)
    term._admitted = np.ones_like(term._admitted)  # pyright: ignore[reportPrivateUsage]
    unmasked = term.absorber_term(launch)
    # Premises: enough samples, and the term reaches them before its mask.
    assert masked is not None and unmasked is not None
    assert np.count_nonzero(in_band[:, 0, :]) >= LEAST_OFF_MASK
    share = float(np.max(np.abs(unmasked[in_band])) / np.max(np.abs(masked)))
    assert share > OFF_MASK_SHARE, f"the term off M peaks at {share:.3g} of its peak"
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    dz = float(schedule.steps[0])
    ours = _native_trial(built, launch, dz)
    theirs = _reference_trial(built, launch, dz)
    for stages in (ours.stages, theirs.stages):
        # Premise: the stages are not zero on M.
        assert all(np.any(stage[~outside] != 0.0) for stage in stages)
        assert all(np.all(stage[outside] == 0.0) for stage in stages)


EVANESCENT = 1e8
"""The evanescent cap the long step's problem is assembled with, 1/m: ``Re D`` at
the in-band samples off M (the assembly's own is 200 1/m)."""


def test_a_long_step_leaves_no_nan_off_the_mask(monkeypatch):
    """A trial whose ``exp(-delta D)`` overflows off M is finite there, and zero.

    The cutoff line in-stage row assembled with an evanescent cap of
    :data:`EVANESCENT`, so that ``Re D = -1e8`` 1/m at the in-band samples off M; one
    trial of ``dz = L``, the longest the prefactor's span holds (native refuses a
    stage position past it). At every stage node from ``c = 0.2`` the stage's
    ``exp(-delta D)`` is ``exp(2000)`` or more off M, which overflows: the finish
    forms it on M alone. Off M the stage input's ``exp(+delta D)`` underflows to zero
    on a state that is zero there. The launch is scaled by ``1e-20``; on M ``Re D``
    is zero, so nothing there comes near overflow.
    """
    (row,) = [
        one
        for one in crystal_rows.in_stage_rows()
        if one.id == "crystal cutoff line temporal in-stage"
    ]
    # The row's own build first (shared, cached), then the same variant assembled
    # afresh under the cap, outside the cache.
    built = row.build()
    own = built.problem.linear.phi_constant
    assert own is not None
    assert np.all(np.real(own)[_in_band_off_mask(built.problem)] == -200.0)
    monkeypatch.setattr(crystal_assembly, "EVANESCENT_RATE", EVANESCENT)
    problem, request = make_crystal_variant.__wrapped__(crystal_rows.case_of(row))
    built = Built(problem, request, built.grid, options=built.options)
    phi = np.asarray(problem.linear.phi_constant)
    # The shared row, built again, is untouched by the patched build.
    cached = row.build().problem
    assert cached.linear.phi_constant is not None
    assert np.all(
        np.real(cached.linear.phi_constant)[_in_band_off_mask(cached)] == -200.0
    )
    in_band = _in_band_off_mask(problem)
    outside = _off_mask(problem)
    dz = LENGTH
    nodes = np.asarray(built.run_request.stepper.tableau.nodes)
    first = float(np.min(nodes[nodes > 0.0]))
    # Premises: the step lies in the prefactor's span, the factor overflows off M at
    # every stage that moves, and nothing grows.
    low, high = problem.responses.prefactor_span
    assert low <= 0.0 and dz <= high
    with np.errstate(over="ignore"):
        assert np.isinf(np.exp(EVANESCENT * first * dz))
    assert np.all(np.real(phi)[in_band] <= -EVANESCENT)
    assert np.max(np.real(phi)) <= 0.0
    launch = 1e-20 * parity_ladder.masked_launch(problem)
    native = NativeBackend(
        problem, built.run_request, grid=built.grid, options=built.options
    )
    try:
        load_native(native, launch)
        partials = native_trial(native, 0.0, dz)
        stages = [
            np.asarray(_testing.stage_to_host(native._workspace, index)).reshape(  # pyright: ignore[reportPrivateUsage]
                problem.shape
            )
            for index in range(len(built.run_request.stepper.tableau.nodes))
        ]
    finally:
        native.close()
    assert np.all(np.isfinite(partials))
    assert all(np.any(stage[~outside] != 0.0) for stage in stages)
    assert all(np.all(np.isfinite(stage)) for stage in stages)
    assert all(np.all(stage[outside] == 0.0) for stage in stages)


# -- no rate --------------------------------------------------------------------------


def _trial_bits(problem: PropagationProblem, request: RunRequest) -> list[bytes]:
    """Native's stage rows and partials of one trial from the launch, as bytes."""
    native = NativeBackend(problem, request)
    try:
        load_native(native, parity_ladder.masked_launch(problem))
        partials = native_trial(native, 0.0, LENGTH / 40)
        stages = [
            np.asarray(_testing.stage_to_host(native._workspace, index)).tobytes()  # pyright: ignore[reportPrivateUsage]
            for index in range(len(request.stepper.tableau.nodes))
        ]
    finally:
        native.close()
    return [np.ascontiguousarray(partials).tobytes(), *stages]


def test_a_zero_rate_takes_the_plain_stage(monkeypatch):
    """A temporal rate of zero everywhere lowers to no absorber and keeps the bits.

    The line's temporal absorber with no temporal rate (its spectral collar is in D)
    against the same assembly with the rate and then every absorber removed
    (``crystal_rows.without_absorber``): one trial's stage rows and partials are the
    same bits. With the rate, they are not. Equal bits need the same FFT plans in both
    runs: a plan measured afresh may choose another exact algorithm, with other
    rounding, so the plans are pinned (``SOLPROP_FFTW_PLAN=estimate``).
    """
    monkeypatch.setenv("SOLPROP_FFTW_PLAN", "estimate")
    zero, request = _assembled_with(
        "line", steps=40, absorber=absorber(GRID, temporal=False)
    )
    rated, rated_request = _assembled_with("line", steps=40, absorber=absorber(GRID))
    plain = crystal_rows.without_absorber(rated)
    lowered = _lowered(zero, request)
    # Premises: no rate reaches native, the node rates included, and the two
    # problems carry the same operator.
    assert not lowered.absorber.in_stage and not lowered.absorber.split_step
    assert not lowered.crystal.temporal_in_stage
    assert lowered.absorber.fine.size == 0
    assert lowered.crystal.node_rate.size == lowered.dims.n_nodes
    assert not np.any(lowered.crystal.node_rate)
    assert np.array_equal(
        np.asarray(zero.linear.phi_constant), np.asarray(plain.linear.phi_constant)
    )
    bits = _trial_bits(zero, request)
    assert bits == _trial_bits(plain, request)
    assert bits[1:] != _trial_bits(rated, rated_request)[1:]


def _row_named(name: str) -> Row:
    """The absorber row `name`, without its ``crystal`` prefix."""
    (row,) = [
        one
        for one in (*crystal_rows.in_stage_rows(), *crystal_rows.split_rows())
        if one.id == f"crystal {name}"
    ]
    return row


def _native_end(
    built: Built, problem: PropagationProblem, **options: Any
) -> np.ndarray:
    """Native's end of the row's schedule on `problem`, its options `options`."""
    execution = built.options if not options else ExecutionOptions(**options)
    native = NativeBackend(
        problem, built.run_request, grid=built.grid, options=execution
    )
    return np.asarray(final_field(native, problem, built.run_request, owns=True))


def test_an_in_stage_flag_with_a_zero_rate_is_the_march_without_an_absorber(
    monkeypatch, record_property
):
    """The in-stage term switched on with a rate of zero everywhere changes nothing.

    The row ``line temporal in-stage`` with its coarse and fine rates replaced by
    zeros: lowered, the flag ``crystal.temporal_in_stage`` is set, ``absorber.in_stage``
    too, and the fine rate is ``n_to`` zeros, so every stage takes the in-stage
    term's path and adds ``-0.5 * 0 * E``. Its march's end is native's end without an
    absorber (``crystal_rows.without_absorber``) within ``field_bound(8)`` of the row,
    and, the FFT plans pinned (``SOLPROP_FFTW_PLAN=estimate``) so that both marches
    run the same plans, the same bits: the zero term adds exactly nothing. Unpinned, a
    plan measured afresh may choose another exact algorithm with other rounding, so
    equal bits would not follow. The row's own rate moves native's end by more than a
    thousand of that bound, so the path is live.
    """
    monkeypatch.setenv("SOLPROP_FFTW_PLAN", "estimate")
    built = _row_named("line temporal in-stage").build()
    problem = built.problem
    responses = problem.responses
    assert responses.temporal_absorber is not None
    assert responses.temporal_absorber_fine is not None
    zeros = {
        name: np.zeros_like(np.asarray(getattr(responses, name)))
        for name in ("temporal_absorber", "temporal_absorber_fine")
    }
    for array in zeros.values():
        array.setflags(write=False)
    zero = dataclasses.replace(
        problem, responses=dataclasses.replace(responses, **zeros)
    )
    lowered = _lowered(zero, built.run_request)
    # Premises: the flag and the in-stage path, on a rate that is zero everywhere.
    assert lowered.crystal.temporal_in_stage and lowered.absorber.in_stage
    assert lowered.absorber.fine.size == built.grid.n_to
    assert not np.any(lowered.absorber.fine)
    assert not np.any(lowered.crystal.node_rate)
    plain = crystal_rows.without_absorber(problem)
    ours = _native_end(built, zero)
    without = _native_end(built, plain)
    rated = _native_end(built, problem)
    bound = crystal_rows.field_bound(8, Built(zero, built.run_request, built.grid))
    measured = parity_ladder.peak_departure(ours, without)
    guard = parity_ladder.peak_departure(rated, without) / bound
    record_property("measured", measured)
    record_property("bound", bound)
    record_property("guard", guard)
    assert guard > DETECTION
    assert math.isfinite(measured) and measured <= bound
    assert np.array_equal(ours, without)


# -- the node chunk -------------------------------------------------------------------


CHUNK_ROWS = ["line temporal in-stage", "line temporal split", "line collar"]
"""The rows run in several automatic chunks: the in-stage temporal term on the line's
16 nodes, the split on them, and the collar on the collar line's 32."""

CHUNKS = 3
"""The chunks the automatic rule is given room for, at least: a budget of the node
count over three, rounded up, nodes."""


def _on_device() -> bool:
    """Whether the installed native build executes on an accelerator."""
    return solprop_native.build_info().device_backend != "none"


@pytest.mark.skipif(
    _on_device(),
    reason="the host rule plans the chunk only on a CPU build: a device build's "
    "automatic plan takes the device's rule, which may plan one chunk",
)
@pytest.mark.parametrize("name", CHUNK_ROWS)
def test_an_automatic_chunk_of_several_passes_is_one_chunk_s_march(
    name: str, monkeypatch, record_property
):
    """The host rule's own chunk, smaller than the node count, on a CPU build.

    With no chunk and no budget given, the host rule plans within the route's default
    node budget: one chunk of every node on these grids. That default lowered to
    ``ceil(n_nodes / 3)`` nodes' bytes (``node_chunk.crystal_node_bytes``) makes the
    same rule plan more than one chunk, still from the default (``node_chunk_source``
    ``"default"``, ``node_chunk_rule`` ``"host"``). The row's schedule in those
    chunks ends within ``field_bound(steps)`` of the one-chunk march (measured: up to
    1.1e-15 of the peak, varying between runs). Each chunk size is another batched
    transform, whose plan, measured afresh in each process, may choose another exact
    algorithm, so equal bits are not claimed. Switching every absorber off moves the
    reference's end by more than a thousand of that bound.
    """
    built = dataclasses.replace(_row_named(name).build(), options=None)
    problem, request = built.problem, built.run_request
    nodes = problem.transform.n_nodes
    one = plan_node_chunk(problem)
    # Premise: the default plans one chunk of every node.
    assert one.automatic and one.chunk == nodes
    one_record: dict[str, object] = {}
    whole = final_field(
        NativeBackend(problem, request, grid=built.grid),
        problem,
        request,
        owns=True,
        record=one_record,
    )
    per_node = crystal_node_bytes(built.grid.n_to, problem.grid_kind)
    monkeypatch.setattr(
        node_chunk, "DEFAULT_SPATIAL_NODE_BUDGET", -(-nodes // CHUNKS) * per_node
    )
    plan = plan_node_chunk(problem)
    # Premises: the rule's own chunk, from the default, in more than one pass.
    assert plan.automatic and 1 < plan.chunk < nodes
    record: dict[str, object] = {}
    chunked = final_field(
        NativeBackend(problem, request, grid=built.grid),
        problem,
        request,
        owns=True,
        record=record,
    )
    assert one_record["node_chunk"] == nodes
    assert record["node_chunk"] == plan.chunk
    assert record["node_chunk_source"] == "default"
    assert record["node_chunk_rule"] == "host"
    steps = len(crystal_rows.case_of(_row_named(name)).step_lengths)
    bound = crystal_rows.field_bound(steps, built)
    plain = crystal_rows.without_absorber(problem)
    off = final_field(NumpyRefBackend(plain, request), plain, request, owns=True)
    theirs = final_field(NumpyRefBackend(problem, request), problem, request, owns=True)
    measured = parity_ladder.peak_departure(np.asarray(chunked), np.asarray(whole))
    guard = parity_ladder.peak_departure(np.asarray(off), np.asarray(theirs)) / bound
    record_property("chunk", plan.chunk)
    record_property("measured", measured)
    record_property("bound", bound)
    record_property("guard", guard)
    assert guard > DETECTION
    assert math.isfinite(measured) and measured <= bound


# -- an adaptive march ----------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _March:
    """An adaptive march's final state and every attempt's step, acceptance, norm,
    and where it ends, m."""

    end: np.ndarray
    dz: np.ndarray
    accepted: np.ndarray
    norm: np.ndarray
    z: np.ndarray


def _march(backend: Any, problem: PropagationProblem, request: RunRequest) -> _March:
    """Run `backend` (closed afterwards) and return its march."""
    try:
        result = run(backend, problem, request)
    finally:
        backend.close()
    attempts = result.joined[0]
    return _March(
        np.asarray(result.fields[-1]),
        np.asarray(attempts.dz, dtype=float),
        np.asarray(attempts.accepted, dtype=bool),
        np.asarray(attempts.error_norm, dtype=float),
        np.asarray(attempts.z, dtype=float),
    )


@dataclasses.dataclass(frozen=True)
class _Attempt:
    """One reference trial: its start, its state there and its end, its stages."""

    z: float
    dz: float
    norm: float
    state: np.ndarray
    advanced: np.ndarray
    stages: list[np.ndarray]


def _constructed(
    backend_class: type,
    problem: PropagationProblem,
    request: RunRequest,
    grid: TimeGrid | None = None,
) -> Any:
    """A backend on the problem: bare, or with `grid` given as the driver gives it.

    With `grid`, through ``parity_ladder``'s construction: the grid passed and the
    crystal statistics bound, which a request that keeps statistics needs.
    """
    if grid is None:
        return backend_class(problem, request)
    return parity_ladder._backend(backend_class, Built(problem, request, grid))  # pyright: ignore[reportPrivateUsage]


def _reference_march(
    problem: PropagationProblem, request: RunRequest, grid: TimeGrid | None = None
) -> tuple[_March, list[_Attempt]]:
    """The reference's adaptive march, and every trial it took, read as it took it.

    Its engine's trials are wrapped to copy their inputs and outputs; the arithmetic
    is the engine's own. The backend is built by :func:`_constructed`.
    """
    reference = _constructed(NumpyRefBackend, problem, request, grid)
    taken: list[_Attempt] = []

    class Recording(NumpyRungeKutta):
        def trial(self, z: float, dz: float) -> float:
            state = np.array(self._workspace.committed())  # pyright: ignore[reportPrivateUsage]
            norm = super().trial(z, dz)
            stages = [np.array(stage) for stage in self.stages]
            taken.append(
                _Attempt(z, dz, norm, state, np.array(self.trial_state), stages)
            )
            return norm

    tableau = request.stepper.tableau
    reference._runge_kutta = lambda workspace: Recording(workspace, tableau)  # pyright: ignore[reportPrivateUsage]
    return _march(reference, problem, request), taken


MODEL_MARGIN = 2.0
"""The margin on the error model's step and norm departures (``tau``, ``nu``) and on
the decisions' clearance. The model is the controller's own (``e = C h^5``) with a
drift estimated from the reference's march; injecting a relative change into each
attempt's norm in turn and summing the measured responses gives the true first-order
worst case at up to 1.04 of ``tau`` (split march from ``L / 24``) and 1.00 (in-stage
from ``L / 30``): two covers that."""

FIRST_ORDER = 0.1
"""The largest estimate of an error norm's logarithmic departure (``nu``, without
:data:`MODEL_MARGIN`) the propagation of :func:`_step_departures` is taken to first
order at: the terms it drops are then about this share of the ones it keeps."""


def _step_departures(
    problem: PropagationProblem,
    request: RunRequest,
    march: _March,
    rounding: np.ndarray,
    drift: np.ndarray,
    *,
    final_landing: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Estimate, to first order, how far another backend's steps and norms depart.

    Replays the reference's decisions through its own controller functions
    (``rk_core``, ``landing``) and carries each attempt's departures as linear
    combinations of independent sources, two an attempt: its error constant's
    rounding (`rounding`) and its drift with the attempt's position (`drift` times the
    estimate of the position's departure), under the controller's error model with
    the drift estimated from the reference's march. Returns, per attempt, the
    estimate ``tau`` of the worst ``|log(dz' / dz)|`` of the executed step and ``nu``
    of the worst ``|log(e' / e)|`` of its norm; and, per decision, the least ratio of
    its distance from its threshold, in the logarithm, to its departure's estimate:
    ``"accept"`` (the norm against one), ``"factor"`` (a factor against its clip) and
    ``"landing"`` (the gap to the end against the capped step and the stretch).
    """
    policy = runge_kutta_policy(problem, request.stepper)
    controller = policy.controller
    targets = _targets(policy)
    count = len(march.dz)
    order = controller.estimator_order + 1
    sources = np.zeros(2 * count)
    proposal_departure = np.zeros(2 * count)
    position_departure = np.zeros(2 * count)
    history: list[tuple[float, np.ndarray]] = []
    tau, nu = np.zeros(count), np.zeros(count)
    clearance: dict[str, float] = {}

    def size(departure: np.ndarray) -> float:
        return float(np.abs(departure) @ sources)

    def clear(kind: str, distance: float, bound: float) -> None:
        ratio = abs(distance) / bound if bound > 0.0 else math.inf
        clearance[kind] = min(clearance.get(kind, math.inf), ratio)

    proposal, z = float(request.stepper.dz_init), 0.0
    for k in range(count):
        sources[2 * k] = rounding[k]
        sources[2 * k + 1] = drift[k] * size(position_departure)
        constant = np.zeros(2 * count)
        constant[2 * k : 2 * k + 2] = 1.0
        stop = landing(z, proposal, targets)
        # Premises: the replay's step is the march's, and the only landing is the
        # end, the gap the step is measured from.
        assert stop.dz == march.dz[k] and stop.z_target in (None, policy.z_end), (
            f"the replay's step {k} is not the march's, or lands short of the end"
        )
        capped = min(proposal, policy.dz_max)
        capped_departure = (
            proposal_departure if proposal < policy.dz_max else np.zeros(2 * count)
        )
        gap = policy.z_end - z
        for edge in (capped, policy.stretch * capped):
            clear(
                "landing",
                math.log(gap / edge),
                size(capped_departure) + size(position_departure) / gap,
            )
        executed = (
            -position_departure / gap if stop.z_target is not None else capped_departure
        )
        tau[k] = size(executed)
        nu[k] = size(constant + order * executed)
        # A final landing (`final_landing`, the last attempt the remainder to the
        # end) has its own acceptance premise, check_adaptive_march's.
        if not (final_landing and k == count - 1):
            clear("accept", math.log(march.norm[k]), nu[k])
        # The equivalent norm is the constant times the proposal to the order.
        equivalent_departure = constant + order * proposal_departure
        equivalent, accepted = rk_core.decide(
            policy, float(march.norm[k]), stop.dz, proposal
        )
        assert accepted == march.accepted[k]
        if accepted:
            position_departure = position_departure + stop.dz * executed
            z = stop.z_target if stop.z_target is not None else z + stop.dz
            history.append((equivalent, equivalent_departure))
            following = rk_core.propose(policy, proposal, [norm for norm, _ in history])
        else:
            following = rk_core.reject(policy, proposal, equivalent)
        raw, change, limits = _factor(
            controller,
            history if accepted else [(equivalent, equivalent_departure)],
            rejected=not accepted,
        )
        for limit in limits:
            clear("factor", math.log(raw / limit), size(change))
        if limits and limits[0] < raw < limits[1]:
            proposal_departure = proposal_departure + change
        clear("factor", math.log(following / policy.dz_max), size(proposal_departure))
        if following >= policy.dz_max:
            proposal_departure = np.zeros(2 * count)
        proposal = following
    return tau, nu, clearance


def _targets(policy: Any) -> StepTargets:
    """The landing targets of the run's Runge-Kutta policy."""
    return StepTargets(
        save_planes=np.asarray(policy.save_planes, dtype=np.float64),
        hard_kinks=np.asarray(policy.hard_kinks, dtype=np.float64),
        breakpoints=np.asarray(policy.breakpoints, dtype=np.float64),
        dz_max=policy.dz_max,
        z_end=policy.z_end,
        stretch=policy.stretch,
    )


def _final_landing(march: _March, z_end: float) -> bool:
    """Whether the march's last attempt is the remainder to the end.

    Accepted, it ends exactly on `z_end`, and its step is exactly the gap from where
    the accepted steps before it ended: a length the end fixed, not one the
    controller chose.
    """
    earlier = march.z[:-1][march.accepted[:-1]]
    start = float(earlier[-1]) if earlier.size else 0.0
    return (
        bool(march.accepted[-1])
        and float(march.z[-1]) == z_end
        and float(march.dz[-1]) == z_end - start
    )


def _check_the_end(
    built: Built,
    ours: _March,
    theirs: _March,
    attempts: int,
    record_property: Any,
    grid: TimeGrid | None,
) -> None:
    """Assert native's end is within ``field_bound(attempts)`` of the reference's.

    Premise: switching the absorber off moves the reference's end by more than
    ``DETECTION`` of that bound.
    """
    problem, request = built.problem, built.run_request
    bound = crystal_rows.field_bound(attempts, built)
    plain = crystal_rows.without_absorber(problem)
    off = _march(_constructed(NumpyRefBackend, plain, request, grid), plain, request)
    guard = parity_ladder.peak_departure(off.end, theirs.end) / bound
    measured = parity_ladder.peak_departure(ours.end, theirs.end)
    record_property("measured", measured)
    record_property("bound", bound)
    record_property("guard", guard)
    assert guard > DETECTION
    assert math.isfinite(measured) and measured <= bound


def _certain_landing(
    norm: float, rounding: float, tau: float, drift: float, record_property: Any
) -> float:
    """Assert a final landing is accepted on any backend; return its norm's tolerance.

    The tolerance is :func:`_landing_norm_tolerance`'s. The premise: the norm grown
    by it is accepted with :data:`MODEL_MARGIN` to spare in the logarithm,
    ``log(1 / e) > MODEL_MARGIN log(1 + tolerance)``, the clearance every other
    acceptance is held to.
    """
    tolerance = _landing_norm_tolerance(rounding, tau, drift)
    certain = math.log(1.0 / norm) / math.log1p(tolerance)
    record_property("landing acceptance clearance", certain)
    record_property("landing norm tolerance", tolerance)
    assert certain > MODEL_MARGIN, f"the landing's acceptance clears {certain:.3g}"
    return tolerance


def _roundings(built: Built, march: _March, attempts: list[_Attempt]) -> np.ndarray:
    """Each attempt's norm bound over its norm.

    ``test_native_crystal_stage.embedded_norm_bound`` at ``field_bound(a + 1)``,
    ``a`` the steps the reference accepted before the attempt.
    """
    before = np.concatenate([[0], np.cumsum(march.accepted)[:-1]])
    return np.array(
        [
            embedded_norm_bound(
                built,
                attempt.state,
                attempt.advanced,
                attempt.stages,
                attempt.norm,
                attempt.dz,
                crystal_rows.field_bound(int(accepted) + 1, built),
            )
            / attempt.norm
            for attempt, accepted in zip(attempts, before, strict=True)
        ]
    )


def _landing_norm_tolerance(rounding: float, tau: float, drift: float) -> float:
    """The relative tolerance of a final landing's norm, and of its acceptance.

    `rounding` is the landing's norm bound over its norm, `tau` its step's departure
    estimate and `drift` its drift source (its error constant's drift with position
    times the estimate of the position's departure, unmargined).

    At a final landing the reference's step is the gap to the end, ``dz = z_end -
    z``, and another backend's is the gap from its own position, ``dz' = dz -
    Delta z``: linear in ``Delta z``, with no exponential. Under the model's margin
    ``|Delta z| <= MODEL_MARGIN size(Delta z)`` and ``tau = size(Delta z) / dz``, so
    ``|dz' / dz - 1| <= MODEL_MARGIN tau``. The other backend's norm is, in the
    controller's error model, its norm at the reference's step and position (within
    ``rounding`` of the reference's), times ``(dz' / dz)^5`` for the step, times
    ``exp(c' Delta z)`` for the constant's drift, ``|c' Delta z| <= MODEL_MARGIN
    drift``. The rounding part of the norm goes as the step to the first power, not
    the fifth; on the upper side ``(dz' / dz)^5`` exceeds ``dz' / dz``, so applying
    the fifth power to it as well bounds it from above. Every factor is carried
    exactly, the cross terms included::

        (1 + rounding) (1 + MODEL_MARGIN tau)^5 exp(MODEL_MARGIN drift) - 1.

    This bounds the norm's departure on the lower side too: for nonnegative ``a, b,
    c``, ``1 - (1 - a)(1 - b)(1 - c) <= (1 + a)(1 + b)(1 + c) - 1``.
    """
    return math.expm1(
        math.log1p(rounding) + 5 * math.log1p(MODEL_MARGIN * tau) + MODEL_MARGIN * drift
    )


def _factor(
    controller: Any, history: list[tuple[float, np.ndarray]], *, rejected: bool
) -> tuple[float, np.ndarray, tuple[float, ...]]:
    """Return a step factor before its clip, its departure, and its clip's limits.

    After a rejection, `history` is the rejected attempt's equivalent norm and its
    departure: ``0.8 e^(-1/5)`` between ``min_factor`` and one. After an accepted
    step it is the accepted steps' equivalent norms and departures: the PI rule of
    a lag of one, ``0.8 e_(n-1)^(-beta1) e_(n-2)^(-beta2)`` between ``min_factor``
    and ``max_factor``, or one, unclipped, while the history is shorter than the lag
    and one.
    """
    if rejected:
        ((equivalent, departure),) = history
        order = controller.estimator_order + 1
        raw = controller.safety * equivalent ** (-1.0 / order)
        return raw, -departure / order, (controller.min_factor, 1.0)
    index = len(history) - 1 - controller.lag
    if index < 0:
        return 1.0, np.zeros_like(history[0][1]), ()
    current, current_departure = history[index]
    previous, previous_departure = (
        history[index - 1] if index >= 1 else (1.0, np.zeros_like(current_departure))
    )
    raw = controller.safety * current**-controller.beta1 * previous**-controller.beta2
    change = (
        -controller.beta1 * current_departure - controller.beta2 * previous_departure
    )
    return raw, change, (controller.min_factor, controller.max_factor)


def _drift(attempts: list[_Attempt], march: _March, order: int) -> np.ndarray:
    """Each attempt's bound on how fast its error constant moves with its position.

    The constant is ``e / dz^order``; its logarithm's change over each accepted
    step, per metre, on the reference's march; at each attempt the largest of the
    three accepted steps around it, 1/m.
    """
    accepted = np.flatnonzero(march.accepted)
    constant = np.log(march.norm) - order * np.log(march.dz)
    z = np.array([attempt.z for attempt in attempts])
    slopes = np.abs(np.diff(constant[accepted])) / np.diff(z[accepted])
    drift = np.zeros(len(attempts))
    for k in range(len(attempts)):
        after = int(np.searchsorted(accepted, k))
        around = [
            slopes[i] for i in (after - 2, after - 1, after) if 0 <= i < slopes.size
        ]
        drift[k] = max(around)
    return drift


ACCEPTANCES_DIFFER = "native's acceptances are not the reference's"
"""The message of :func:`check_adaptive_march`'s comparison of the acceptances."""


def check_adaptive_march(
    problem: PropagationProblem,
    request: RunRequest,
    record_property: Any,
    *,
    grid: TimeGrid | None = None,
) -> None:
    """Assert native's adaptive march takes the reference's decisions and steps.

    **Each attempt's norm.** Another backend's trial from the same state over the
    same step scores the reference's norm ``e_k`` within
    ``test_native_crystal_stage.embedded_norm_bound`` at ``field_bound(a + 1)``,
    ``a`` steps accepted before it: a relative departure ``rho_k`` of the error
    constant ``C_k = e_k / dz_k^(q + 1)``, ``q + 1 = 5`` the estimator's order plus
    one, the model the controller's equivalent norm and rejection factor rest on.
    Native's attempt also starts where its own steps put it, ``Delta z_k`` from the
    reference's, which is taken to move ``log C`` by ``sigma_k |Delta z_k|``,
    ``sigma_k`` the largest change of the reference's ``log C`` per metre over the
    three accepted steps around the attempt: an estimate from the reference's march,
    not a bound.

    **The controller's propagation**, in logarithms, where it is linear. Write ``p``
    for the proposal's departure, ``c_k`` for the constant's. The norm departs by
    ``c_k + 5 p_exec``, the equivalent norm by ``c_k + 5 p``. A rejection takes the
    proposal by ``0.8 e_hat^(-1/5)``, so ``p`` moves by ``-(c_k + 5 p) / 5``; an
    accepted step, with a lag of one, by ``0.8 e_hat_(n-1)^(-beta1)
    e_hat_(n-2)^(-beta2)``, so ``p`` moves by ``-beta1 (c + 5 p)_(n-1) - beta2
    (c + 5 p)_(n-2)``; a clipped factor or ``dz_max`` leaves ``p`` (or sets it to
    zero). The executed step is the proposal's, or on landing the gap to the end, which
    departs by ``-Delta z / gap``; ``Delta z`` sums the executed steps' departures. Each
    ``p`` is carried as a combination of the sources, so that the controller's own
    damping is kept, and sized by its coefficients' magnitudes times each source's
    size (:func:`_step_departures`): ``tau_k`` for the executed step, ``nu_k`` for
    the norm. These are the first-order worst case under the controller's error model,
    with the drift estimated from the reference's march: an estimate, not a proven
    bound. The terms dropped are second order: products of departures, and the
    schedules' different truncation errors (a departure times a local error). Both are
    used with :data:`MODEL_MARGIN`.

    **Premises, on the reference.** Every decision is clear of its threshold by more
    than :data:`MODEL_MARGIN` times its departure's estimate: each norm's logarithm
    from zero, each factor from its clip, each landing from the capped step and from
    its stretch, so that a backend whose norms are within their bounds takes the same
    decision under that model; every unmargined ``nu_k`` below :data:`FIRST_ORDER`;
    at least one rejected step; the only landing is the end; the replay takes the
    march's steps exactly.

    **The final landing.** A march's last attempt is usually the remainder to the
    end: accepted, ending exactly on it, its step exactly the gap from the step before
    (:func:`_final_landing`, the same on both backends). That length is set by where
    the crystal ends, not by the controller, and is often a sliver of a step. Its
    error norm goes as the step to the fifth power while the norm's rounding goes as
    the step to the first, so the norm can be dominated by rounding there and the
    first-order model of ``nu`` says nothing about it. Nothing is decided after it,
    so only its acceptance matters. For it alone, the premise on ``nu`` and its
    acceptance's clearance are replaced by this: the norm grown by its tolerance
    (:func:`_landing_norm_tolerance`) is still accepted with :data:`MODEL_MARGIN` to
    spare in the logarithm (:func:`_certain_landing`), so every backend within the
    tolerance accepts it. Its norm is compared within that tolerance: the rounding
    bound, the step's departure (the gap less the position's departure, which the
    earlier attempts accumulate, ``tau``) to the fifth power, and the constant's
    drift over the position's departure, multiplied, cross terms kept. Every other
    premise, at every attempt, stands.

    **Assertions.** The same acceptances; each attempt's step within
    ``expm1(MODEL_MARGIN tau_k)`` and norm within ``expm1(MODEL_MARGIN nu_k)``
    relative. Where ``tau_k = 0`` (the first attempts, ``dz_init`` and its products
    with a clipped constant factor) the step check is bit equality: both backends
    form that step from the same input by the same correctly rounded products, so it
    is exact by construction, a structural comparison. The end within
    ``field_bound(attempts)`` of the reference's: the rounding bound of seven
    evaluations an attempt along the reference's steps. It assumes the two backends'
    steps agree as closely as they are measured to; it is not derived from ``tau``,
    and is tighter than ``tau`` implies (a step departure ``x`` moves the end by
    about ``5 x`` of that step's local error), so a backend using the whole step
    tolerance could fail it without being wrong. Switching the absorber off moves the
    reference's end by more than a thousand of that bound.

    The backends are built bare, or with `grid` as the driver builds them, statistics
    bound (:func:`_constructed`): a request that keeps statistics needs that.
    """
    built = Built(problem, request, GRID)
    # Premises: adaptive, from no start-up rule, the PI rule of a lag of one, the
    # operator does not grow.
    assert request.stepper.schedule is None
    assert not request.stepper.auto_init
    controller = request.stepper.controller
    assert controller.lag == 1
    assert controller.weights is None or np.shape(controller.weights) == (
        problem.shape[-1],
    )
    assert controller.estimator_order + 1 == 5
    assert np.max(np.real(np.asarray(problem.linear.phi_constant))) <= 0.0
    theirs, attempts = _reference_march(problem, request, grid)
    ours = _march(_constructed(NativeBackend, problem, request, grid), problem, request)
    rejected = int(np.count_nonzero(~theirs.accepted))
    rounding = _roundings(built, theirs, attempts)
    z_end = runge_kutta_policy(problem, request.stepper).z_end
    landed = _final_landing(theirs, z_end)
    drift = _drift(attempts, theirs, 5)
    tau, nu, clearance = _step_departures(
        problem, request, theirs, rounding, drift, final_landing=landed
    )
    # The first-order premise and the norm's tolerance hold every attempt but a
    # final landing, which has its own (below).
    modelled = np.arange(len(attempts)) < len(attempts) - int(landed)
    norm_tolerance = np.expm1(MODEL_MARGIN * nu)
    record_property("attempts", len(attempts))
    record_property("rejected", rejected)
    record_property("largest step estimate", float(np.max(tau)))
    record_property("largest norm estimate", float(np.max(nu)))
    record_property("final landing", landed)
    for kind, ratio in clearance.items():
        record_property(f"{kind} clearance", ratio)
    assert rejected >= 1
    assert np.unique(theirs.dz[theirs.accepted]).size >= 2
    largest = float(np.max(nu[modelled]))
    assert largest < FIRST_ORDER, f"a norm's estimate is {largest:.3g}"
    assert all(ratio > MODEL_MARGIN for ratio in clearance.values()), clearance
    if landed:
        # The landing's drift source: its constant's drift times the size of the
        # position's departure, which is ``tau`` times the gap (the landing's step).
        source = float(drift[-1] * tau[-1] * theirs.dz[-1])
        norm_tolerance[-1] = _certain_landing(
            float(theirs.norm[-1]),
            float(rounding[-1]),
            float(tau[-1]),
            source,
            record_property,
        )
    assert np.array_equal(ours.accepted, theirs.accepted), ACCEPTANCES_DIFFER
    assert _final_landing(ours, z_end) is landed
    step_gap = np.abs(ours.dz / theirs.dz - 1.0)
    norm_gap = np.abs(ours.norm / theirs.norm - 1.0)
    moved = tau > 0.0
    record_property(
        "step gap in bounds",
        float(np.max(step_gap[moved] / np.expm1(MODEL_MARGIN * tau[moved]))),
    )
    record_property(
        "norm gap in bounds",
        float(np.max(norm_gap[modelled] / norm_tolerance[modelled])),
    )
    if landed:
        record_property(
            "landing norm gap in bounds", float(norm_gap[-1] / norm_tolerance[-1])
        )
    assert np.all(step_gap <= np.expm1(MODEL_MARGIN * tau))
    assert np.all(norm_gap <= norm_tolerance)
    _check_the_end(built, ours, theirs, len(attempts), record_property, grid)


IN_STAGE_START = 30
"""The in-stage adaptive march's first step, ``L / 30``. From ``L``, the first two
attempts' norm bounds exceed their norms 2.5e249 and 1.1e39 times, so no premise of
a decision can hold there; from ``L / 30`` two steps are rejected and every decision
clears its bound."""


@pytest.mark.medium
def test_an_adaptive_march_with_an_in_stage_absorber_is_the_reference_s(
    record_property,
):
    """The line's in-stage temporal absorber on an adaptive march from ``L / 30``.

    Its first steps are rejected; :func:`check_adaptive_march` holds it.
    """
    problem, request = _assembled_with(
        "line", steps=IN_STAGE_START, schedule=None, absorber=absorber(GRID)
    )
    # Premises: an in-stage temporal term.
    assert crystal_rows.in_stage_absorber(problem)
    assert _lowered(problem, request).crystal.temporal_in_stage
    check_adaptive_march(problem, request, record_property)


# -- the split step -------------------------------------------------------------------


SPLIT = [_param(row) for row in crystal_rows.split_rows()]
"""Every row with the temporal absorber split after each accepted step."""

SPLIT_SOURCED = [
    _param(row)
    for row in crystal_rows.split_rows()
    if not crystal_rows.case_of(row).cutoff
]
"""The split rows with a nonlinear source: the cutoff rows are linear, so a trial's
stages, its error estimate and its norm are zero, and their split is the ``one_step``
rung's alone."""


def _split_row(name: str) -> Row:
    """The split row `name`, without its ``crystal`` prefix."""
    (row,) = [one for one in crystal_rows.split_rows() if one.id == f"crystal {name}"]
    return row


@pytest.mark.parametrize("row", SPLIT_SOURCED)
def test_one_embedded_step_of_each_split_row_is_the_reference_s(
    row: Row, record_property
):
    """One trial's error estimate and norm, and its end after the split.

    Native's end after its finish against the reference's end after its own
    (``reference.workspace.finish``): the split acts there, after the trial.
    """
    check_embedded_step(row, record_property, finished=True)


def test_the_split_masks_a_trial_state_seeded_off_the_mask(record_property):
    """An end state with content off M is masked before the split and after it.

    A run's load masks by M, so the state is seeded through the step's finish
    (``_testing.adopt``): the cutoff line's launch with every in-band sample off M
    set to ``P (1 + 0.5i)``. The reference's is its workspace's ``finish``. Native's
    is exactly zero off M afterwards and the reference's on M within one split's
    budget (``crystal_rows.split_budget``). A split of the content off M would put
    it on M through the product in time: the premise is that this content is
    there, at more than :data:`LEAST_OFF_MASK` samples, with a non-zero imaginary
    part.
    """
    built = _split_row("cutoff line temporal split").build()
    problem = built.problem
    in_band = _in_band_off_mask(problem)
    outside = _off_mask(problem)
    launch = parity_ladder.masked_launch(problem)
    state = np.array(launch, dtype=complex)
    peak = float(np.max(np.abs(state)))
    state[in_band] = peak * (1.0 + 0.5j)
    dz = _first_dz(built.run_request)
    # Premises: content at enough in-band samples off M, complex there.
    assert np.count_nonzero(in_band[:, 0, :]) >= LEAST_OFF_MASK
    assert np.all(np.imag(state[in_band]) != 0.0)
    native = NativeBackend(
        problem, built.run_request, grid=built.grid, options=built.options
    )
    try:
        workspace = load_native(native, launch)
        _testing.adopt(
            workspace, np.ascontiguousarray(state.reshape(-1, state.shape[-1])), dz
        )
        ours = np.asarray(_testing.field(workspace)).reshape(problem.shape)
    finally:
        native.close()
    reference = NumpyRefBackend(
        problem, built.run_request, grid=built.grid, options=built.options
    )
    try:
        load_reference(reference, launch)
        theirs, _ = reference.workspace.finish(state, dz)
    finally:
        reference.close()
    theirs = np.asarray(theirs)
    bound = ladder_bound("native", crystal_rows.split_budget(built), built.grid.n_to, 1)
    measured = parity_ladder.peak_departure(
        np.where(outside, 0.0, ours), np.where(outside, 0.0, theirs)
    )
    record_property("measured", measured)
    record_property("bound", bound)
    assert np.all(theirs[outside] == 0.0)
    assert np.all(ours[outside] == 0.0)
    assert measured <= bound


def _energy(state: np.ndarray, built: Built) -> float:
    """The energy of SEP 8 section 4.4: ``(eps0 c / 2) sum w_c w_b |a|^2``."""
    route = built.problem.route
    assert isinstance(route, CrystalRoute)
    weights = np.asarray(route.tables.column_weight)[:, None, None] * energy_weights(
        built.grid.n_omega, built.grid.dt, kind="field"
    )
    return 0.5 * EPS0 * C * math.fsum((weights * np.abs(state) ** 2).ravel())


def _reference_split_march(
    built: Built,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """The reference's march of the row's schedule: its end, and each step's states
    around the split (the masked state before it, the state after it and its mask),
    read by wrapping the workspace's split, which it then calls unchanged."""
    reference = NumpyRefBackend(
        built.problem, built.run_request, grid=built.grid, options=built.options
    )
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    workspace = reference.workspace
    split = workspace._split  # pyright: ignore[reportPrivateUsage]

    def wrapped(masked, rate, dz, *, removed=None):
        after = split(masked, rate, dz, removed=removed)
        pairs.append((np.array(masked), np.array(after)))
        return after

    workspace._split = wrapped  # pyright: ignore[reportPrivateUsage]
    end = final_field(reference, built.problem, built.run_request, owns=True)
    return np.asarray(end), pairs


REMOVED = 4e-2
"""The least share of the launch's energy the line's split removes over its eight
steps (measured: 4.878e-2)."""


def _removal_param(name: str, *, medium: bool = False):
    marks = [pytest.mark.medium] if medium else []
    return pytest.param(name, id=name, marks=marks)


@pytest.mark.parametrize(
    "name",
    [
        _removal_param("line temporal split"),
        _removal_param("cutoff line temporal split", medium=True),
    ],
)
def test_the_split_s_energy_removal_is_the_reference_s(name: str, record_property):
    """The energy a row's march loses, on native, is the reference's.

    ``R = E(launch) - E(end)``, with the energy of SEP 8 section 4.4, after the row's
    schedule on each backend. The launch is one host array, so ``R_native - R_ref =
    E_ref(end) - E_native(end)``, held to ``crystal_rows.split_removal_bound`` of the
    reference's states around each split, ``S``: that sum holds the end state's own
    term at the schedule's field bound, which bounds this difference whenever native's
    end is within that field bound (the row's ``steps`` rung). The split's removal,
    ``sum_k E(before_k) - E(after_k)`` on the reference, is premised above a thousand
    ``S``, so a native split that is absent or misses its half moves ``R`` by more
    than a thousand bounds. A missing mask after the split is not claimed: on the
    cutoff line it moves the removal by 961.6 ``S`` at most, under a thousand; the
    field rungs hold it. On the line the split removes more than :data:`REMOVED` of
    the launch's energy.
    """
    built = _split_row(name).build()
    problem = built.problem
    launch = parity_ladder.masked_launch(problem)
    theirs, pairs = _reference_split_march(built)
    ours = final_field(
        NativeBackend(
            problem, built.run_request, grid=built.grid, options=built.options
        ),
        problem,
        built.run_request,
        owns=True,
    )
    bound = crystal_rows.split_removal_bound(pairs, built)
    removal = math.fsum(_energy(x, built) - _energy(y, built) for x, y in pairs)
    launched = _energy(launch, built)
    removed_theirs = launched - _energy(theirs, built)
    removed_ours = launched - _energy(np.asarray(ours), built)
    measured = abs(removed_ours - removed_theirs)
    record_property("removal over launch", removal / launched)
    record_property("removal in bounds", removal / bound)
    record_property("measured", measured)
    record_property("bound", bound)
    # Premises: a split after every step, and a removal far above the bound.
    assert len(pairs) == len(crystal_rows.case_of(_split_row(name)).step_lengths)
    assert removal > DETECTION * bound
    if not crystal_rows.case_of(_split_row(name)).cutoff:
        assert removal > REMOVED * launched
    assert math.isfinite(measured) and measured <= bound


def _trial_state_param(name: str):
    row = _split_row(name)
    marks = [pytest.mark.medium] if row.medium else []
    return pytest.param(row, id=name, marks=marks)


@pytest.mark.parametrize(
    "row",
    [
        _trial_state_param("cutoff line temporal split"),
        _trial_state_param("cutoff cartesian temporal split"),
    ],
)
def test_the_trial_state_of_an_assembled_split_problem_is_zero_off_the_mask(row: Row):
    """The state each accepted step hands the split is already zero off M.

    So the mask before the split changes nothing on an assembled problem: a run loads
    its launch masked by M, every stage is zero off M, and the trial's end is the
    state plus the stages, times ``exp(dz D)``, sample by sample. On the reference,
    every state its finish takes over the row's march; on native, the state and every
    stage of each of the march's trials. The mask before the split is held by the
    seeded test, :func:`test_the_split_masks_a_trial_state_seeded_off_the_mask`.
    """
    built = row.build()
    problem, request = built.problem, built.run_request
    outside = _off_mask(problem)
    schedule = request.stepper.schedule
    assert schedule is not None
    # Premise: in-band samples off M, which the launch reaches before its load.
    assert np.count_nonzero(_in_band_off_mask(problem)[:, 0, :]) >= LEAST_OFF_MASK
    reference = NumpyRefBackend(
        problem, request, grid=built.grid, options=built.options
    )
    taken: list[np.ndarray] = []
    workspace = reference.workspace
    finish = workspace.finish

    def wrapped(state, dz):
        taken.append(np.array(state))
        return finish(state, dz)

    workspace.finish = wrapped
    final_field(reference, problem, request, owns=True)
    assert len(taken) == len(schedule.steps)
    assert all(np.all(state[outside] == 0.0) for state in taken)
    native = NativeBackend(problem, request, grid=built.grid, options=built.options)
    try:
        state = load_native(native, problem.initial.field0)
        z = 0.0
        for dz in np.asarray(schedule.steps, dtype=float):
            loaded = np.asarray(_testing.field(state)).reshape(problem.shape)
            assert np.all(loaded[outside] == 0.0)
            native_trial(native, z, float(dz))
            for index in range(len(request.stepper.tableau.nodes)):
                stage = np.asarray(_testing.stage_to_host(state, index))
                assert np.all(stage.reshape(problem.shape)[outside] == 0.0)
            _testing.finish(state, float(dz))
            z += float(dz)
    finally:
        native.close()


@pytest.mark.parametrize(
    "name", ["line temporal split", "line collar + temporal split"]
)
def test_the_first_stage_after_a_split_is_evaluated_again(name: str, record_property):
    """No recycled first stage after a split: the next trial takes seven evaluations.

    Two steps through the session, as the march promotes a recycled stage. The
    split changed the state after the last stage, so the step's last stage is not
    the next step's first: the next trial's first stage is a fresh evaluation of the
    committed state, equal to the one taken with the recycled stage cleared within
    two of ``field_bound(1)``.
    """
    built = _split_row(name).build()
    request = parity_ladder.first_steps(built.run_request, 2)
    # Premise: the tableau would recycle its last stage without the split.
    assert request.stepper.tableau.first_same_as_last
    native = NativeBackend(
        built.problem, request, grid=built.grid, options=built.options
    )
    try:
        landed = run(native, built.problem, request)
        state = native._workspace  # pyright: ignore[reportPrivateUsage]
        ready = native._diagnostics()["fsal_ready"]  # pyright: ignore[reportPrivateUsage]
        z = float(landed.observations[-1].z)
        dz = _first_dz(request)
        before = native._diagnostics()["rk_source_evaluations"]  # pyright: ignore[reportPrivateUsage]
        native_trial(native, z, dz)
        evaluations = native._diagnostics()["rk_source_evaluations"] - before  # pyright: ignore[reportPrivateUsage]
        first = np.asarray(_testing.stage_to_host(state, 0)).copy()
        _testing.clear_fsal(state)
        native_trial(native, z, dz)
        fresh = np.asarray(_testing.stage_to_host(state, 0)).copy()
    finally:
        native.close()
    assert not ready
    assert evaluations == 7
    assert np.max(np.abs(fresh)) > 0.0
    gap = float(np.max(np.abs(first - fresh)) / np.max(np.abs(fresh)))
    bound = 2 * crystal_rows.field_bound(1, built)
    record_property("measured", gap)
    record_property("bound", bound)
    assert gap <= bound


def test_the_collar_is_not_applied_in_the_split(record_property):
    """Beside the split, the node collar acts in the stages alone: two steps.

    The row ``line collar + temporal split``'s first two steps on both backends,
    within ``field_bound(2)``: the collar's rate is non-zero and the split acts.
    """
    built = _split_row("line collar + temporal split").build()
    problem = built.problem
    geometry = problem.transform.geometry
    # Premises: a node collar in-stage and the split.
    assert geometry is not None and np.any(np.asarray(geometry.absorber_rate) > 0.0)
    assert crystal_rows.split_absorber(problem)
    request = parity_ladder.first_steps(built.run_request, 2)
    fields = [
        final_field(
            backend_class(problem, request, grid=built.grid, options=built.options),
            problem,
            request,
            owns=True,
        )
        for backend_class in (NativeBackend, NumpyRefBackend)
    ]
    measured = parity_ladder.peak_departure(*fields)
    bound = crystal_rows.field_bound(2, built)
    record_property("measured", measured)
    record_property("bound", bound)
    assert measured <= bound


SPLIT_START = 24
"""The split adaptive march's first step, ``L / 24``. From ``L`` the first two
attempts' norm bounds exceed the norm 4.7e244 and 3.4e36 times, so no premise of a
decision can hold there; from ``L / 25`` no step is rejected; from ``L / 24`` the
first is, and every decision clears its bound."""


def _split_adaptive() -> tuple[PropagationProblem, RunRequest]:
    """The line's split temporal absorber, marched adaptively from ``L / 24``."""
    return _assembled_with(
        "line",
        steps=SPLIT_START,
        schedule=None,
        absorber=absorber(GRID),
        absorber_scheme="split_step",
    )


@pytest.mark.medium
def test_an_adaptive_march_under_the_split_is_the_reference_s(record_property):
    """The line's split temporal absorber on an adaptive march from ``L / 24``.

    Without a boundary monitor the split's crossing limit clamps no step of the
    reference (it reads it into the monitor alone), so native admits the march. The
    first step is rejected, and every accepted step's split is formed from that
    step's ``dz``; :func:`check_adaptive_march` holds it.
    """
    problem, request = _split_adaptive()
    # Premises: a split with its crossing, no monitor.
    assert request.boundary.monitor is None
    assert crystal_rows.split_absorber(problem)
    assert problem.split_crossing is not None
    assert _lowered(problem, request).absorber.split_step
    check_adaptive_march(problem, request, record_property)


def _other_adaptive(name: str) -> tuple[PropagationProblem, RunRequest]:
    """One of :data:`OTHER_ADAPTIVE`'s marches, assembled with its first step."""
    temporal = {"absorber": absorber(GRID)}
    kind, space, start, changes = {
        "line collar": (
            "line",
            COLLAR_LINE,
            1,
            {"spatial_absorber": SpatialAbsorber()},
        ),
        "cartesian temporal in-stage": ("cartesian", None, IN_STAGE_START, temporal),
        "plane wave temporal in-stage": ("plane_wave", None, IN_STAGE_START, temporal),
        "plane wave temporal split": (
            "plane_wave",
            None,
            SPLIT_START,
            temporal | {"absorber_scheme": "split_step"},
        ),
    }[name]
    return _assembled_with(kind, space, steps=start, schedule=None, **changes)


OTHER_ADAPTIVE = [
    pytest.param("line collar", id="line collar", marks=pytest.mark.medium),
    pytest.param(
        "cartesian temporal in-stage",
        id="cartesian temporal in-stage",
        marks=pytest.mark.medium,
    ),
    pytest.param(
        "plane wave temporal in-stage",
        id="plane wave temporal in-stage",
        marks=pytest.mark.medium,
    ),
    pytest.param(
        "plane wave temporal split",
        id="plane wave temporal split",
        marks=pytest.mark.medium,
    ),
]
"""The adaptive marches beside the line's temporal ones: the node collar alone on
:data:`~backends.crystal_cases.COLLAR_LINE` from ``L`` (two steps rejected); the
temporal absorber in-stage on the 16 x 8 plane and on the plane wave from ``L / 30``
(two rejected each; from ``L`` the plane wave's first norm bound is 1.2e249 of its
norm); and split on the plane wave from ``L / 24`` (one rejected; from ``L`` its first
norm bound is 2.4e244 of its norm, from ``L / 30`` none is rejected). Each test,
assembly included, took 1.3 s (the collar), 9.4 s (the plane), 1.6 s and 0.8 s (the
plane wave's) on one process. Each is a functional check on a real short march, so
each is medium."""


@pytest.mark.parametrize("name", OTHER_ADAPTIVE)
def test_another_adaptive_absorber_march_is_the_reference_s(name: str, record_property):
    """A node collar, a plane and the plane wave, each on an adaptive march.

    Each march's first steps are rejected; :func:`check_adaptive_march` holds it.
    """
    problem, request = _other_adaptive(name)
    lowered = _lowered(problem, request)
    # Premises: the absorber the march names, under its scheme.
    split = name.endswith("split")
    temporal = name != "line collar"
    assert crystal_rows.split_absorber(problem) is split
    assert crystal_rows.in_stage_absorber(problem) is not split
    assert lowered.crystal.temporal_in_stage is (temporal and not split)
    assert (problem.responses.temporal_absorber is not None) is temporal
    assert (
        lowered.crystal.node_rate.size > 0 and bool(np.any(lowered.crystal.node_rate))
    ) is (name == "line collar")
    assert crystal_rows.transverse_shape(problem) == {
        "line collar": (32, 1),
        "cartesian temporal in-stage": (16, 8),
    }.get(name, (1, 1))
    check_adaptive_march(problem, request, record_property)


def test_a_monitor_on_a_split_problem_is_admitted():
    """A boundary monitor of the split's own kind, on a split problem, is admitted.

    The line's split row with a monitor built for its coarse rate, ``split=True``:
    neither the session nor the lowering refuses it, and the run's record holds a
    reading at every step.
    """
    built = _split_row("line temporal split").build()
    problem, request = built.problem, built.run_request
    route = problem.route
    assert isinstance(route, CrystalRoute)
    rate = problem.responses.temporal_absorber
    # Premises: the split with its crossing, and a coarse rate to build the monitor on.
    assert crystal_rows.split_absorber(problem)
    assert problem.split_crossing is not None
    assert rate is not None
    monitor = BoundaryMonitor.build(
        built.grid,
        np.asarray(rate),
        BoundaryCheck(budget=1.0),
        columns=np.asarray(route.tables.column_weight),
        split=True,
    )
    asked = dataclasses.replace(
        request, boundary=dataclasses.replace(request.boundary, monitor=monitor)
    )
    assert native_session.refusal(problem, asked) is None
    native = NativeBackend(problem, request, grid=built.grid, options=built.options)
    record: dict[str, object] = {}
    try:
        run(native, problem, asked, monitor=record)
    finally:
        native.close()
    schedule = request.stepper.schedule
    assert schedule is not None
    assert record["steps"] == len(np.asarray(schedule.steps))


def test_an_adaptive_split_run_passes_the_occupancy():
    """The split's crossing reaches native as its walk-off buckets.

    The backend is built on an adaptive split problem whose ``split_crossing`` is
    set: its set-once data carries the occupancy, a bucket per ``(mode, bin)``, and
    the lowered problem with it builds a workspace. Nothing is read here: the bound
    monitor's reading of the buckets is held by the monitor's own tests.
    """
    problem, request = _split_adaptive()
    crossing = problem.split_crossing
    assert crossing is not None
    native = NativeBackend(problem, request)
    try:
        setup = native._setup()  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()
    occupancy = setup["occupancy"]
    assert isinstance(occupancy, dict)
    occupancy = cast("dict[str, Any]", occupancy)
    buckets = np.asarray(occupancy["buckets"])
    n_modes, _, n_omega = problem.shape
    assert buckets.size == n_modes * n_omega
    assert np.array_equal(
        buckets,
        np.broadcast_to(np.asarray(crossing.buckets), (n_modes, n_omega)).reshape(-1),
    )
    lowered = _lowered(problem, request)
    lowered.occupancy = occupancy
    _core.Workspace(lowered)
