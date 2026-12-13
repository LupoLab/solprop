# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's in-stage absorbers on native against ``numpy_ref`` (SEP 8 6.5).

Inside each stage the node collar (under either absorber scheme) and the temporal
absorber (under the ``"nonlinear"`` scheme) add their term to the stage's derivative:
the branch amplitudes at the laboratory nodes times minus half of each power rate, the
temporal one applied on the fine time grid, zero off the sample mask M, carried back
by ``exp(-delta D)`` beside the normalised polarisation and not multiplied by the
prefactor.

**Parity.** Each row of ``crystal_rows.in_stage_rows`` runs its rungs (the
derivative, one step, the schedule's steps) within ``crystal_rows.field_bound``,
switching every absorber off moving the reference by more than a thousand bounds;
one embedded step's solution, error estimate and norm are compared as for the rows
without an absorber; and an adaptive march, which rejects its first steps, takes the
reference's accepted and rejected steps and ends at its state.

**The mask.** On the cutoff line, whose band has samples off M, the term has content
there before its mask: every stage row is exactly zero there on both backends; and a
step on which ``exp(-delta D)`` overflows off M leaves no NaN and no infinity, because
the finish never forms it there.

**No rate.** A problem whose temporal rate is zero everywhere carries no absorber to
native and takes the stage without one, bit for bit.
"""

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
    _native_trial,  # pyright: ignore[reportPrivateUsage]
    _reference_trial,  # pyright: ignore[reportPrivateUsage]
    check_embedded_step,
)
from parity_ladder import DETECTION, Built, Row
from sessions.runs import load_native, native_trial, run
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref.crystal_pass import CrystalPass
from solprop.boundaries import absorber
from solprop.translate import crystal_assembly
from solprop.translate.problem import PropagationProblem
from solprop.translate.run_request import RunRequest

solprop_native = pytest.importorskip("solprop_native")

from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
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


NORM_RESOLUTION = 1e-5
"""The embedded step's norm bound, at most this share of the norm (measured: 7.41e-6
on the 9 x 12 plane, 9.72e-7 at most on the other in-stage rows)."""


# -- parity ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", IN_STAGE)
def test_each_in_stage_row_s_derivative_is_the_reference_s(row: Row, record_property):
    """The row's derivative, and from it one step and the schedule's steps.

    Each rung within the row's bound, its reference moved by more than a thousand
    bounds when every absorber is switched off (``parity_ladder.check``).
    """
    readings = parity_ladder.check(NativeBackend, row)
    # Premise: the rungs the term is judged on were run.
    assert {"derivative", "one_step", "steps"} <= {one.rung for one in readings}
    for one in readings:
        record_property(f"{one.rung} measured", one.measured)
        record_property(f"{one.rung} bound", float(one.bound))
        record_property(f"{one.rung} guard", one.guard)


@pytest.mark.parametrize("row", IN_STAGE)
def test_one_embedded_step_of_each_in_stage_row_is_the_reference_s(
    row: Row, record_property
):
    """One trial's solution, error estimate and norm, each stage carrying the term.

    The norm's bound is premised below :data:`NORM_RESOLUTION` of the norm, not the
    rows' ``1e-6`` without an absorber: the term raises the stages' peak against the
    norm's scale.
    """
    check_embedded_step(row, record_property, resolution=NORM_RESOLUTION)


# -- the mask -------------------------------------------------------------------------


def _in_band_off_mask(problem: PropagationProblem) -> np.ndarray:
    """The state's in-band samples off M, ``(n_modes, 2, n_omega)``."""
    admitted = np.asarray(problem.route.tables.admitted)  # pyright: ignore[reportAttributeAccessIssue]
    active = np.asarray(problem.grids.active_mask)
    return np.broadcast_to((~admitted & active[None, :])[:, None, :], problem.shape)


def _off_mask(problem: PropagationProblem) -> np.ndarray:
    """The state's samples off M, ``(n_modes, 2, n_omega)``."""
    admitted = np.asarray(problem.route.tables.admitted)  # pyright: ignore[reportAttributeAccessIssue]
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
