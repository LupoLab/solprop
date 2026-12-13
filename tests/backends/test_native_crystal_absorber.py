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
node collar beside the split stays in the stages; a monitor refused on a split
problem; and an adaptive march, which rejects its first steps, takes the reference's
steps, with no occupancy passed for the split's crossing limit.
"""

import dataclasses
import math

import numpy as np
import pytest

import parity_ladder
from backends import crystal_rows
from backends.crystal_cases import GRID, LENGTH, make_crystal_variant
from backends.test_native_crystal_seam import (
    _assembled_with,  # pyright: ignore[reportPrivateUsage]
    _lowered,  # pyright: ignore[reportPrivateUsage]
)
from backends.test_native_crystal_stage import (
    NATIVE,
    SETUP,
    _first_dz,  # pyright: ignore[reportPrivateUsage]
    _native_trial,  # pyright: ignore[reportPrivateUsage]
    _reference_trial,  # pyright: ignore[reportPrivateUsage]
    _refused_natively,  # pyright: ignore[reportPrivateUsage]
    check_embedded_step,
)
from bounds import ladder_bound
from builders import load_reference
from parity_ladder import DETECTION, Built, Row
from sessions.runs import final_field, load_native, native_trial, run
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.boundaries import absorber
from solprop.constants import EPS0, C
from solprop.fourier import energy_weights
from solprop.monitor import BoundaryCheck, BoundaryMonitor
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
    _lowering as lowering,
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


NORM_RESOLUTION = {"crystal cartesian 9x12 temporal in-stage": 1e-5}
"""The embedded step's norm bound, at most this share of the norm, on the rows that
need more than the helper's ``1e-6``. On the 9 x 12 plane's in-stage row the bound is
7.407e-6 of the norm: the temporal term raises the stages' peak K to 3.383e10 from
6.765e7 without it while the error estimate and the norm stay where they were, and
the bound's dominant term grows with K. Every other row keeps ``1e-6``; the closest,
``line temporal in-stage n_to/n_t 4``, sits at 9.712e-7."""


# -- parity ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", IN_STAGE)
def test_one_embedded_step_of_each_in_stage_row_is_the_reference_s(
    row: Row, record_property
):
    """One trial's solution, error estimate and norm, each stage carrying the term.

    The norm's bound is premised below ``1e-6`` of the norm, as on the rows without an
    absorber, but on the row :data:`NORM_RESOLUTION` names.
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


def test_a_zero_rate_takes_the_plain_stage():
    """A temporal rate of zero everywhere lowers to no absorber and keeps the bits.

    The line's temporal absorber with no temporal rate (its spectral collar is in D)
    against the same assembly with the rate and then every absorber removed
    (``crystal_rows.without_absorber``): one trial's stage rows and partials are the
    same bits. With the rate, they are not.
    """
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


# -- an adaptive march ----------------------------------------------------------------


def _adaptive(
    backend: type, problem: PropagationProblem, request: RunRequest
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The march's final state and every attempt's step and acceptance."""
    marching = backend(problem, request)
    try:
        result = run(marching, problem, request)
    finally:
        marching.close()
    attempts = result.joined[0]
    return (
        np.asarray(result.fields[-1]),
        np.asarray(attempts.dz, dtype=float),
        np.asarray(attempts.accepted, dtype=bool),
    )


@pytest.mark.medium
def test_an_adaptive_march_with_an_in_stage_absorber_is_the_reference_s(
    record_property,
):
    """The line's in-stage temporal absorber on an adaptive march from ``dz = L``.

    The first steps are rejected. Both backends take the same attempts, each
    accepted step equal within ``1e-9`` relative, and end within
    ``field_bound(attempts)`` of each other: each attempt is at most seven
    evaluations. Switching the absorber off moves the reference's end by more than a
    thousand of that bound.
    """
    problem, request = _assembled_with(
        "line", steps=1, schedule=None, absorber=absorber(GRID)
    )
    # Premises: adaptive, an in-stage temporal term, and a first step of the length.
    assert request.stepper.schedule is None
    assert crystal_rows.in_stage_absorber(problem)
    assert _lowered(problem, request).crystal.temporal_in_stage
    theirs, their_dz, their_accepted = _adaptive(NumpyRefBackend, problem, request)
    ours, our_dz, our_accepted = _adaptive(NativeBackend, problem, request)
    rejected = int(np.count_nonzero(~their_accepted))
    assert rejected >= 1
    assert np.array_equal(our_accepted, their_accepted)
    accepted_gap = float(
        np.max(np.abs(our_dz[our_accepted] / their_dz[their_accepted] - 1.0))
    )
    assert accepted_gap <= 1e-9
    built = Built(problem, request, GRID)
    attempts = len(their_accepted)
    bound = crystal_rows.field_bound(attempts, built)
    off, _, _ = _adaptive(
        NumpyRefBackend, crystal_rows.without_absorber(problem), request
    )
    guard = parity_ladder.peak_departure(off, theirs) / bound
    measured = parity_ladder.peak_departure(ours, theirs)
    record_property("attempts", attempts)
    record_property("rejected", rejected)
    record_property("accepted dz gap", accepted_gap)
    record_property("measured", measured)
    record_property("bound", bound)
    record_property("guard", guard)
    assert guard > DETECTION
    assert math.isfinite(measured) and measured <= bound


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


def _split_adaptive() -> tuple[PropagationProblem, RunRequest]:
    """The line's split temporal absorber, marched adaptively from ``dz = L``."""
    return _assembled_with(
        "line",
        steps=1,
        schedule=None,
        absorber=absorber(GRID),
        absorber_scheme="split_step",
    )


@pytest.mark.medium
def test_an_adaptive_march_under_the_split_is_the_reference_s(record_property):
    """The line's split temporal absorber on an adaptive march from ``dz = L``.

    Without a boundary monitor the split's crossing limit clamps no step of the
    reference (it reads it into the monitor alone), so native admits the march. The
    first steps are rejected, and every accepted step's split is formed from that
    step's ``dz``: both backends take the same attempts, each accepted step equal
    within ``1e-9`` relative, and end within ``field_bound(attempts)`` of each other.
    Switching the absorber off moves the reference's end by more than a thousand of
    that bound.
    """
    problem, request = _split_adaptive()
    # Premises: adaptive, a split with its crossing, no monitor.
    assert request.stepper.schedule is None
    assert request.boundary.monitor is None
    assert crystal_rows.split_absorber(problem)
    assert problem.split_crossing is not None
    assert _lowered(problem, request).absorber.split_step
    theirs, their_dz, their_accepted = _adaptive(NumpyRefBackend, problem, request)
    ours, our_dz, our_accepted = _adaptive(NativeBackend, problem, request)
    rejected = int(np.count_nonzero(~their_accepted))
    # Premises: a rejected trial, and steps of more than one length.
    assert rejected >= 1
    assert np.unique(their_dz[their_accepted]).size >= 2
    assert np.array_equal(our_accepted, their_accepted)
    accepted_gap = float(
        np.max(np.abs(our_dz[our_accepted] / their_dz[their_accepted] - 1.0))
    )
    assert accepted_gap <= 1e-9
    built = Built(problem, request, GRID)
    attempts = len(their_accepted)
    bound = crystal_rows.field_bound(attempts, built)
    off, _, _ = _adaptive(
        NumpyRefBackend, crystal_rows.without_absorber(problem), request
    )
    guard = parity_ladder.peak_departure(off, theirs) / bound
    measured = parity_ladder.peak_departure(ours, theirs)
    record_property("attempts", attempts)
    record_property("rejected", rejected)
    record_property("accepted dz gap", accepted_gap)
    record_property("measured", measured)
    record_property("bound", bound)
    record_property("guard", guard)
    assert guard > DETECTION
    assert math.isfinite(measured) and measured <= bound


def test_a_monitor_on_a_split_problem_is_refused_by_name(monkeypatch):
    """A boundary monitor of the split's own kind, on a split problem, is refused.

    Native admits a march under the split only without a monitor: the reference's
    crossing limit clamps a step through a bound monitor alone. The line's split row
    with a monitor built for its coarse rate, ``split=True``: the session names the
    monitor; with the session's and the lowering's refusals bypassed, so does the
    workspace at the run's start.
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
        BoundaryCheck(),
        columns=np.asarray(route.tables.column_weight),
        split=True,
    )
    asked = dataclasses.replace(
        request, boundary=dataclasses.replace(request.boundary, monitor=monitor)
    )
    reason = native_session.refusal(problem, asked)
    assert reason is not None
    assert reason.startswith("solprop-native's crystal route does not run ")
    assert "a boundary monitor or transverse edge" in reason
    monkeypatch.setattr(native_session, "crystal_refusal", lambda *_: None)
    monkeypatch.setattr(lowering, "crystal_refusal", lambda *_: None)
    native = NativeBackend(problem, request, grid=built.grid, options=built.options)
    try:
        with _refused_natively(f"a boundary monitor {NATIVE}"):
            run(native, problem, asked)
    finally:
        native.close()


def test_an_adaptive_split_run_passes_no_occupancy():
    """The split's crossing reaches native as no occupancy, which it still refuses.

    The backend is built on an adaptive split problem whose ``split_crossing`` is
    set: its set-once data carries no occupancy, so the workspace's refusal of one is
    not met. The same problem lowered with an occupancy is refused by name.
    """
    problem, request = _split_adaptive()
    assert problem.split_crossing is not None
    native = NativeBackend(problem, request)
    try:
        assert native._setup()["occupancy"] is None  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()
    lowered = _lowered(problem, request)
    field, value, feature = SETUP["occupancy"]
    setattr(lowered, field, value)
    with _refused_natively(f"{feature} {NATIVE}"):
        _core.Workspace(lowered)
