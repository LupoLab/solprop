# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's low-storage march on native against ``numpy_ref`` (SEP 8 §11).

Native marches the crystal route with ``LowStorageRungeKutta`` (RK4 in the midpoint
interaction picture, four source evaluations a step): each pass synthesises its
register (A, then C) at ``1 / (n_x n_y)``, runs the node pass and, under an in-stage
absorber, the term beside it, and folds the source (the projection times the
prefactor and the omega window, plus the term, on the sample mask M and exactly zero
off it) into the registers; the flows ``exp(h_t D / 2)`` come from a table built when
the schedule's key changes (``"auto"`` and ``"tabulate"`` on a host build) or are
formed in the fold from the step's own intervals (``"recompute"``). The accepted step
takes the workspace's finish, whose account takes the step's end powers first.

**Parity.** Every low-storage row (``backends/crystal_low_storage_rows.py``) at its
``one_step`` and ``steps`` rungs under each propagator mode, and at its ``run`` rung
with its statistics under ``"auto"``, within the row's rounding bound; the driver
twins and the off-mask twin carry all twenty statistics and the off-mask share.

**What the parity cannot see.** The whole propagator of a step with no source, on an
operator that decays (a fold that kept ``exp(-delta D)`` or flowed twice); the fold's
mask on a state whose source is not zero off M; the table rebuilt at a change of key
and built once on a uniform schedule; four evaluations a step; the stiffness
indicator; the account's in-stage channels; the monitor under the split; the
statistics between steps; the collar beyond RK4's stability interval; the ledger; the
driver; and a controller's weights, which the march takes no norm to use.
"""

import dataclasses
import math
import warnings
from functools import partial
from typing import Any
from unittest import mock

import numpy as np
import pytest

import parity_ladder
from backends import crystal_low_storage_rows as low_storage
from backends import crystal_rows
from backends import crystal_statistics_rows as statistics_rows
from backends.crystal_cases import make_crystal_simulation
from backends.test_crystal_low_storage_rows import (
    _beyond,  # pyright: ignore[reportPrivateUsage]
)
from backends.test_native_crystal_monitor import (
    _assert_records_agree,  # pyright: ignore[reportPrivateUsage]
)
from backends.test_native_crystal_seam import built_below_the_refusals
from parity_ladder import Built, Row
from sessions.runs import pin_plans, run
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref.engines import NumpyLowStorage
from solprop.exceptions import TranslationError
from solprop.monitor import BoundaryWarning
from solprop.stats import StatsSpec
from solprop.stepper.controller import PIController
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.translate.run_request import RunRequest

solprop_native = pytest.importorskip("solprop_native")

from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    session as native_session,
)
from solprop_native._core import (  # noqa: E402  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    _testing,
)

LINE = "crystal low-storage line n_to/n_t 2 chi2+kerr"
LOSS = "crystal low-storage line n_to/n_t 2 chi2 Re D"
TWO_RUNS = "crystal low-storage line n_to/n_t 2 chi2+kerr two runs"
COLLAR = "crystal low-storage line n_to/n_t 2 collar"
IN_STAGE = "crystal low-storage line n_to/n_t 2 temporal in-stage"
SPLIT_STATISTICS = "crystal line temporal split statistics"
DRIVER_LINE = "crystal line driver statistics"
DRIVER_CARTESIAN = "crystal cartesian 37x42 driver statistics"

MODES = low_storage.PROPAGATOR_MODES
"""The propagator modes: ``"auto"``, ``"tabulate"``, ``"recompute"``."""

TABULATED = tuple(
    mode
    for mode in ("auto", "tabulate")
    if low_storage.auto_resolved() == "tabulate" or mode == "tabulate"
)
"""The modes that hold a table: ``"tabulate"``, and ``"auto"`` on a host build."""


def _rows() -> dict[str, Row]:
    return {row.id: row for row in low_storage.native_rows()}


def _row(row_id: str) -> Row:
    return _rows()[row_id]


def _marks(row: Row) -> list[Any]:
    return [pytest.mark.medium] if row.medium else []


def _built(row_id: str, mode: str = "auto") -> Built:
    """The assembled low-storage row `row_id` under `mode`, built."""
    return low_storage.low_storage_built(low_storage.case_of(_row(row_id)), mode)


def _under(row: Row, mode: str) -> Row:
    """`row`'s ``one_step`` and ``steps`` rungs under the propagator mode `mode`."""
    case = low_storage.case_of(row)
    names = low_storage.run_statistics(case).names
    return dataclasses.replace(
        row,
        build=partial(low_storage.low_storage_built, case, mode),
        rungs={rung: row.rungs[rung] for rung in ("one_step", "steps")},
        expect={
            "": low_storage.low_storage_premises(
                low_storage.case_premises(case),
                names,
                propagator_mode=mode,
                two_runs=case.schedule is not None,
            )
        },
    )


def _native(built: Built, request: RunRequest | None = None) -> Any:
    return parity_ladder._backend(NativeBackend, built, request)  # pyright: ignore[reportPrivateUsage]


def _reference(built: Built, request: RunRequest | None = None) -> Any:
    return parity_ladder._backend(NumpyRefBackend, built, request)  # pyright: ignore[reportPrivateUsage]


def _steps(built: Built) -> int:
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    return len(schedule.steps)


def _final(backend: Any, built: Built, request: RunRequest | None = None) -> np.ndarray:
    """The field after `backend`'s run of the built row's request (or `request`)."""
    result = run(backend, built.problem, request or built.run_request)
    return np.asarray(result.fields[-1])


# -- the whole propagator and the mask -------------------------------------------------


@pytest.mark.parametrize("mode", ["tabulate", "recompute"])
def test_one_low_storage_step_without_a_source_is_the_whole_propagator(mode: str):
    """One step of the loss row (``Re D`` down to -1000 1/m) with the χ⁽²⁾ and Kerr
    terms off is ``exp(h D) u``, at the catalogue's ``linear`` rung bound for one step.

    With no source, A is flowed by ``P`` in pass 1 and by ``Q`` in pass 4 and nothing
    else, so the step is ``Q P u = exp(h D) u``. On an operator with a real part a fold
    that kept ``exp(-delta D)``, or flowed once or three times, is off by a factor
    ``exp(h Re D)`` (premise: that factor departs from one by more than a thousand
    bounds); the rounding of the phase argument grows with ``|h D|``, which the bound
    holds (``crystal_rows.field_bound``, seven evaluations, the ``linear`` rung's)."""
    base = _built(LOSS, mode)
    problem = crystal_rows.without_cubic(crystal_rows.without_quadratic(base.problem))
    built = dataclasses.replace(base, problem=problem)
    launch = parity_ladder.masked_launch(problem)
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    step = float(schedule.steps[0])
    operator = np.asarray(problem.linear.phi_constant)
    expected = np.exp(step * operator) * launch
    bound = crystal_rows.field_bound(crystal_rows.STEPS["linear"], built)
    # Premise: the loss moves the state by far more than the bound.
    decayed = parity_ladder.peak_departure(
        np.exp(1j * step * np.imag(operator)) * launch, expected
    )
    assert decayed > parity_ladder.DETECTION * bound
    ours = parity_ladder.one_step(NativeBackend, built)
    assert parity_ladder.peak_departure(ours, expected) < bound


def _armed_prepare(original: Any) -> Any:
    """`NativeSession._prepare`, then the native march armed to fail after the first
    step's passes and before its finish (``ResidentLowStorage``)."""

    def prepare(self: Any, backend: Any, start: Any) -> Any:
        prepared = original(self, backend, start)
        _testing.inject_fault(backend._workspace, "trial", 0, "backend")  # pyright: ignore[reportPrivateUsage]
        return prepared

    return prepare


@pytest.mark.parametrize("mode", ["tabulate", "recompute"])
def test_the_low_storage_fold_is_zero_off_the_mask(mode: str):
    """The step's state before its finish is exactly 0.0 at every in-band sample off M.

    The native checks refuse a field map that is non-zero off M (the seam's
    refused fields), so the projection is zero there by construction; the source
    that is not is the in-stage temporal absorber's term, a product in time at each
    node that spreads over every bin. On the cutoff line under the in-stage temporal
    absorber, whose grid holds in-band samples off M, a fold that left the mask out
    would carry the term into A off M before the finish's mask hides it. The state
    is read where the march leaves it: a failure injected after the first step's
    passes stops the run before its finish. Premise, on the reference: the term is
    non-zero off M before its mask."""
    case = crystal_rows.cutoff_variant(
        "line", absorber="temporal", delay=crystal_rows.TEMPORAL_DELAY
    )
    built = low_storage.low_storage_built(case, mode)
    problem = built.problem
    tables = problem.route.tables  # pyright: ignore[reportAttributeAccessIssue]
    admitted = np.asarray(tables.admitted)
    off = np.broadcast_to(
        (~admitted & np.asarray(problem.grids.active_mask))[:, None, :], problem.shape
    )
    assert np.count_nonzero(off) > 0
    launch = parity_ladder.masked_launch(problem)
    reference = _reference(built)
    try:
        crystal = reference.workspace._crystal  # pyright: ignore[reportPrivateUsage]
        # The term before the reference's own mask removes what lies off M.
        everywhere = np.ones_like(crystal._admitted)  # pyright: ignore[reportPrivateUsage]
        with mock.patch.object(crystal, "_admitted", everywhere):
            term = np.asarray(crystal.absorber_term(launch))
    finally:
        reference.close()
    # The term's step off M, relative to the launch's peak, clears a thousand of the
    # row's one-step bound: a fold that let it in would be seen.
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    step = float(schedule.steps[0])
    peak = float(np.max(np.abs(launch)))
    reach = step * float(np.max(np.abs(term[off]))) / peak
    assert reach > parity_ladder.DETECTION * low_storage.low_storage_bound(1, built)
    native = _native(built)
    try:
        prepare = _armed_prepare(native_session.NativeSession._prepare)  # pyright: ignore[reportPrivateUsage]
        with mock.patch.object(native_session.NativeSession, "_prepare", prepare):
            result = run(native, problem, raises=False)
        assert str(result.terminal.error) == "an injected native failure"
        state = np.asarray(_testing.field(native._workspace)).reshape(problem.shape)  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()
    # Premise: the step moved the state on M.
    assert np.any(state[~off] != launch[~off])
    assert np.all(state[off] == 0.0)


# -- the rows --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row", "mode"),
    [
        pytest.param(row, mode, id=f"{row.id} {mode}", marks=_marks(row))
        for row in low_storage.low_storage_rows()
        for mode in MODES
    ],
)
def test_every_low_storage_rung_agrees_with_the_reference(row: Row, mode: str):
    """Every low-storage row at ``one_step`` and ``steps`` under each propagator mode,
    within the row's bound (``low_storage_bound``), each rung's guard clear; under
    ``"auto"`` also the ``run`` rung with the row's statistics at five planes."""
    if mode == "auto":
        parity_ladder.check(NativeBackend, row)
    else:
        parity_ladder.check(NativeBackend, _under(row, mode))


@pytest.mark.parametrize("row_id", [LINE, LOSS, IN_STAGE])
def test_tabulated_and_recomputed_runs_agree(row_id: str):
    """Native's ``"tabulate"`` and ``"recompute"`` runs of the row agree within its
    ``steps`` bound. They are not bit-equal on a vectorised host (the table's
    exponentials are the vector maths', the fold's the scalar ones), and neither is
    asked to be. Premise: they are two runs, one holding a table and one none."""
    fields = []
    for mode in ("tabulate", "recompute"):
        built = _built(row_id, mode)
        native = _native(built)
        try:
            fields.append(_final(native, built))
            ledger = native.memory_ledger()
        finally:
            native.close()
        assert (ledger.get("propagators", 0) > 0) == (mode == "tabulate")
    built = _built(row_id)
    bound = low_storage.low_storage_bound(_steps(built), built)
    assert parity_ladder.peak_departure(fields[1], fields[0]) < bound


# -- the table -------------------------------------------------------------------------


@pytest.mark.parametrize("mode", TABULATED)
def test_the_table_is_rebuilt_when_the_step_changes(mode: str):
    """On the schedule of two runs (four steps of ``h``, four of ``h / 2``) the table
    is built twice, and the field after the schedule is the reference's within the
    row's ``steps`` bound; a table built once and never rebuilt would flow the second
    run's steps by ``exp(h D / 2)``."""
    built = _built(TWO_RUNS, mode)
    request = parity_ladder.first_steps(built.run_request, _steps(built))
    native = _native(built, request)
    try:
        ours = _final(native, built, request)
        builds = _testing.crystal_low_storage_table_builds(native._workspace)  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()
    assert builds == 2
    theirs = parity_ladder._field(
        parity_ladder.reference(built, "steps", _row(TWO_RUNS))
    )  # pyright: ignore[reportPrivateUsage]
    bound = _row(TWO_RUNS).rungs["steps"](built)
    assert parity_ladder.peak_departure(ours, theirs) < bound


@pytest.mark.parametrize("mode", MODES)
def test_a_uniform_schedule_builds_its_table_once(mode: str):
    """A uniform schedule keys one table: built once under ``"auto"`` and
    ``"tabulate"``, never under ``"recompute"``, over the run's eight steps and its
    saved planes."""
    built = _built(LINE, mode)
    native = _native(built)
    try:
        run(native, built.problem)
        builds = _testing.crystal_low_storage_table_builds(native._workspace)  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()
    assert builds == (1 if mode in TABULATED else 0)


# -- the evaluations -------------------------------------------------------------------


def _driver_simulation(case: Any, backend: str, *, weights: bool = False) -> Any:
    """The variant's driver run on `backend` under the low-storage march."""
    simulation = make_crystal_simulation(case)
    settings = simulation.settings
    changes: dict[str, Any] = {
        "backend": backend,
        "integrator": LowStorageRungeKutta(),
    }
    if weights:
        controller = settings.controller
        assert controller is not None
        changes["controller"] = PIController(
            rtol=controller.rtol,
            atol=controller.atol,
            weights=np.full(simulation.grid.n_omega, 0.5),
        )
    simulation.settings = dataclasses.replace(settings, **changes)
    return simulation


def _driver_run(simulation: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        return simulation.run(progress="none")


def _statistics_case(row_id: str) -> Any:
    (row,) = [one for one in statistics_rows.statistics_rows() if one.id == row_id]
    return statistics_rows.case_of(row)


@pytest.mark.medium
def test_a_low_storage_run_reports_four_evaluations_a_step():
    """``source_evaluations`` is four a step and nothing is rejected, on both backends,
    through the driver's own record (the outcome's execution record and its step
    history) on a first run and a second run of the same simulation, and at the
    seam's execution record on a first and a second run of one backend: a march
    counted as the embedded pair's would read six or seven a step, and a second run
    that read the first's count or none would read zero or double."""
    case = _statistics_case(DRIVER_LINE)
    for backend in ("native", "numpy_ref"):
        simulation = _driver_simulation(case, backend)
        for _ in range(2):
            output = _driver_run(simulation)
            execution = dict(output.outcome.execution)
            accepted = np.asarray(output["step_history/accepted"], dtype=bool)
            steps = int(np.count_nonzero(accepted))
            assert steps == len(case.step_lengths)
            assert int(np.count_nonzero(~accepted)) == 0
            assert execution["backend"] == backend
            assert execution["source_evaluations"] == 4 * steps
    built = _built(LINE)
    for backend_class in (NativeBackend, NumpyRefBackend):
        backend = parity_ladder._backend(backend_class, built)  # pyright: ignore[reportPrivateUsage]
        try:
            for run_index in range(2):
                if run_index:
                    # A session's close forgets the binding; the driver binds again.
                    backend.bind_crystal_statistics(mask_warning=None)
                record: dict[str, object] = {}
                result = run(backend, built.problem, record=record)
                summary = result.joined[0]
                assert int(np.count_nonzero(~np.asarray(summary.accepted))) == 0
                assert record["source_evaluations"] == 4 * _steps(built)
        finally:
            backend.close()


# -- the stiffness indicator -----------------------------------------------------------


def test_the_stiffness_indicator_is_the_reference_s(monkeypatch):
    """On the node collar row (its eight steps) the native session's largest ``h rho``
    (native keeps the largest since the last read) is the reference's largest within
    1e-6 relative, both finite. Premise, on the reference: at that step ``||F3 - F2||
    > 1e-6 ||F2||`` over the norm mask, so the ratio is not one of rounding: a fold
    that reduced the wrong differences would give another ratio, or NaN."""
    built = _built(COLLAR)
    request = built.run_request.for_run(stats=StatsSpec())
    seen: list[float] = []
    original = native_session.NativeSession._native_records  # pyright: ignore[reportPrivateUsage]

    def records(self: Any, *names: str) -> Any:
        found = original(self, *names)
        stiffness = found.get("stiffness_peak")
        if stiffness is not None and math.isfinite(stiffness[0]):
            seen.append(float(stiffness[0]))
        return found

    monkeypatch.setattr(native_session.NativeSession, "_native_records", records)
    native = _native(built, request)
    try:
        run(native, built.problem, request)
    finally:
        native.close()
    theirs: list[float] = []
    step = NumpyLowStorage._step  # pyright: ignore[reportPrivateUsage]

    def stepped(self: Any, state: Any, z: float, dz: float) -> float:
        squared = step(self, state, z, dz)
        theirs.append(float(self.stiffness))
        return squared

    monkeypatch.setattr(NumpyLowStorage, "_step", stepped)
    sources: list[np.ndarray] = []
    reference = _reference(built, request)
    try:
        workspace = reference.workspace
        lab_source = workspace.lab_source

        def recorded(values: Any, position: float, **keywords: Any) -> Any:
            found = lab_source(values, position, **keywords)
            sources.append(np.array(found))
            return found

        monkeypatch.setattr(workspace, "lab_source", recorded)
        run(reference, built.problem, request)
    finally:
        reference.close()
    assert len(theirs) == _steps(built) and len(sources) == 4 * _steps(built)
    largest = max(theirs)
    which = theirs.index(largest)
    mask = built.problem.grids.norm_mask
    second, third = sources[4 * which + 1], sources[4 * which + 2]
    moved = float(np.linalg.norm((third - second)[..., mask]))
    assert moved > 1e-6 * float(np.linalg.norm(second[..., mask]))
    assert math.isfinite(largest) and seen
    assert abs(max(seen) - largest) <= 1e-6 * largest


# -- the account and the monitor -------------------------------------------------------


@pytest.mark.parametrize("row_id", [COLLAR, IN_STAGE])
def test_the_account_under_the_low_storage_march_is_the_reference_s(row_id: str):
    """The account's record after the row's eight steps, the account alone asked: each
    in-stage channel the row has exceeds a thousand of the account's bound on the
    reference (so a finish that took no end powers, which reads about half of it,
    misses by far more than the bound), and native's ``node_collar``, ``temporal``
    and ``mask_after_split`` are the reference's within that bound
    (``crystal_statistics_rows.account_bound`` at the rung's field bound)."""
    built = low_storage.low_storage_of(
        crystal_rows.built(low_storage.case_of(_row(row_id))),
        stats=StatsSpec(names=("absorbed_energy",)),
    )
    native = _native(built)
    try:
        run(native, built.problem)
        ours = native._workspace.crystal_account()  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()
    reference = _reference(built)
    try:
        run(reference, built.problem)
        theirs = reference.workspace.absorbed_ledger
    finally:
        reference.close()
    assert theirs is not None
    bound = statistics_rows.account_bound(
        built, low_storage.low_storage_bound(_steps(built), built)
    )
    rates = statistics_rows.in_stage_rates(built.problem)
    for channel, rate in zip(("node_collar", "temporal"), rates, strict=True):
        if rate > 0.0:
            assert abs(getattr(theirs, channel)) > parity_ladder.DETECTION * bound
    assert any(rate > 0.0 for rate in rates)
    for name in ("node_collar", "temporal", "mask_after_split"):
        assert abs(ours[name] - getattr(theirs, name)) <= bound, name


@pytest.mark.medium
def test_the_monitor_under_the_low_storage_march_is_the_reference_s():
    """The split line's monitor under the low-storage march: native's whole record (its
    readings' counts and positions exactly, each share and the split's sums within
    their movement under the monitor's bound) is the reference's, as under the
    embedded pair (``test_native_crystal_monitor``'s comparison and bounds)."""
    (row,) = [
        one for one in statistics_rows.statistics_rows() if one.id == SPLIT_STATISTICS
    ]
    built = low_storage.low_storage_driver_built(statistics_rows.case_of(row))
    assert built.run_request.boundary.monitor is not None
    records: list[dict[str, object]] = []
    for backend_class in (NumpyRefBackend, NativeBackend):
        backend = parity_ladder._backend(backend_class, built)  # pyright: ignore[reportPrivateUsage]
        record: dict[str, object] = {}
        run(backend, built.problem, built.run_request, monitor=record, owns=True)
        records.append(record)
    reference, native = records
    assert reference
    _assert_records_agree(built, reference, native)


# -- the statistics --------------------------------------------------------------------


@pytest.mark.medium
@pytest.mark.parametrize("row_id", low_storage.DRIVER_TWINS)
def test_a_default_run_under_the_low_storage_march_is_the_reference_s(row_id: str):
    """The driver twins at every rung: ``run`` through the driver with all twenty
    statistics between them at five planes, each at its rule's bound under the
    rung's field bound, and the twin's native metadata."""
    readings = parity_ladder.check(NativeBackend, _row(row_id))
    assert any(reading.rung.startswith("run ") for reading in readings)


@pytest.mark.medium
def test_the_off_mask_share_under_the_low_storage_march_is_the_reference_s():
    """The off-mask twin: ``mask_shares``' class off the mask, the one row where it is
    not zero, at every rung within its rule's bound."""
    parity_ladder.check(
        NativeBackend, _row("crystal low-storage off-mask line mask statistics")
    )


def test_a_statistic_between_steps_changes_no_field_bit(monkeypatch):
    """The line's schedule with a plane and the default statistics at every step, and
    with planes at its ends only: the final states are bit-equal (plans pinned). A
    statistic overwrites the source's scratch; pass 1 synthesises its input again from
    A, so nothing it leaves is read."""
    pin_plans(monkeypatch)
    built = _built(LINE)
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    every = np.asarray(schedule.edges[1:], dtype=np.float64)
    fields = []
    for planes in (every, every[-1:]):
        stepper = dataclasses.replace(built.run_request.stepper, save_planes=planes)
        request = built.run_request.with_stepper(stepper)
        native = _native(built, request)
        try:
            result = run(native, built.problem, request)
        finally:
            native.close()
        assert len(result.observations) == planes.size + 1
        fields.append(np.asarray(result.fields[-1]))
    assert np.array_equal(fields[0], fields[1])


# -- the collar beyond the interval ----------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "variant"),
    [
        ("node", partial(crystal_rows.variant, "line", "chi2+kerr")),
        ("temporal", partial(crystal_rows.temporal_variant, "line")),
    ],
)
def test_a_collar_beyond_the_low_storage_interval_does_what_the_reference_does(
    kind: str, variant: Any
):
    """An in-stage collar at ``h alpha_max / 2 = 3.0`` (inside DOPRI5's 3.3, outside
    RK4's 2.785) under the low-storage march: native refuses it at construction with
    the reference's ``TranslationError``, text for text (both call the translation's
    ``validate_run``)."""
    built = low_storage.low_storage_built(variant())
    problem = _beyond(kind, built)
    errors = []
    for backend_class in (NumpyRefBackend, NativeBackend):
        with pytest.raises(TranslationError) as raised:
            backend_class(
                problem, built.run_request, grid=built.grid, options=built.options
            )
        errors.append(str(raised.value))
    assert "2.785" in errors[0] or "stability limit" in errors[0]
    assert errors[0] == errors[1]


# -- the ledger ------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_the_low_storage_ledger_holds_its_rows(mode: str):
    """The march's rows, 32 B a sample (a node and bin with both branches): the table
    (``propagators``) under ``"tabulate"``, and ``"auto"`` on a host build, none
    under ``"recompute"``; both registers always (C is held on the crystal); none of
    the embedded pair's views. The metadata names the mode the run uses, ``"auto"``
    resolved as the build resolves it, and no Runge-Kutta march: this march is not the
    embedded pair's."""
    built = _built(LINE, mode)
    samples = built.problem.shape[0] * built.problem.shape[-1]
    native = _native(built)
    try:
        ledger = native.memory_ledger()
        metadata = native.metadata()
    finally:
        native.close()
    resolved = low_storage.auto_resolved() if mode == "auto" else mode
    assert metadata["propagator_mode"] == resolved
    assert "rk_march" not in metadata
    assert ledger.get("propagators", 0) == (32 * samples if mode in TABULATED else 0)
    assert ledger["register_accumulator"] == 32 * samples
    assert ledger["register_stage"] == 32 * samples
    for name in ("stages", "advanced", "weighted_residual", "recycled_stage"):
        assert ledger.get(name, 0) == 0, name


# -- the driver ------------------------------------------------------------------------


@pytest.mark.medium
@pytest.mark.parametrize("row_id", [DRIVER_LINE, DRIVER_CARTESIAN])
def test_a_low_storage_crystal_run_through_the_driver_is_the_reference_s(row_id: str):
    """``Simulation.from_crystal`` under ``LowStorageRungeKutta()`` with
    ``backend="native"`` and left at ``"auto"`` (which resolves to native): the run is
    native's, and its last field is ``numpy_ref``'s within the low-storage bound at the
    schedule's step count, relative to the reference's peak."""
    case = _statistics_case(row_id)
    (row,) = [one for one in statistics_rows.statistics_rows() if one.id == row_id]
    built = row.build()
    bound = low_storage.low_storage_bound(len(case.step_lengths), built)
    theirs = np.asarray(
        _driver_run(_driver_simulation(case, "numpy_ref")).fields("optics")
    )[-1]
    peak = float(np.max(np.abs(theirs)))
    for backend in ("native", "auto"):
        simulation = _driver_simulation(case, backend)
        assert simulation.settings.backend_named == (backend == "native")
        output = _driver_run(simulation)
        assert dict(output.outcome.execution)["backend"] == "native"
        ours = np.asarray(output.fields("optics"))[-1]
        assert float(np.max(np.abs(ours - theirs))) <= bound * peak, backend


def _weighted(request: RunRequest, weights: np.ndarray) -> RunRequest:
    controller = request.error_control.controller
    weighted = PIController(rtol=controller.rtol, atol=controller.atol, weights=weights)
    return dataclasses.replace(
        request,
        error_control=dataclasses.replace(request.error_control, controller=weighted),
    )


def test_weights_under_the_low_storage_march_are_ignored_on_both_backends(monkeypatch):
    """A controller's weights under the low-storage march, which takes no error norm,
    change no bit of the run on either backend (plans pinned on native): each backend
    with and without them, against itself. On native the weights' own refusal is
    passed over at construction (``built_below_the_refusals``)."""
    pin_plans(monkeypatch)
    built = _built(LINE)
    weights = np.linspace(0.1, 2.0, built.problem.shape[-1])
    asked = _weighted(built.run_request, weights)
    assert asked.stepper.controller.weights is not None
    for make in (
        partial(_reference_backend, built),
        partial(_native_below, built),
    ):
        fields = []
        for request in (built.run_request, asked):
            backend = make(request)
            try:
                fields.append(_final(backend, built, request))
            finally:
                backend.close()
        assert np.array_equal(fields[0], fields[1])


def _reference_backend(built: Built, request: RunRequest) -> Any:
    return _reference(built, request)


def _native_below(built: Built, request: RunRequest) -> Any:
    native = built_below_the_refusals(
        built.problem, request, grid=built.grid, options=built.options
    )
    native.bind_crystal_statistics(mask_warning=None)
    return native
