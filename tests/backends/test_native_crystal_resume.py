# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A resumed crystal run on native continues its absorbed-energy account (SEP 8
section 6.6).

The account record a run saves at a plane travels in a resumed start's ledgers; the
native session validates it as the reference does
(:func:`solprop.backends.records.absorbed_energy_record`) and hands it to the state in
the start (``RunStart.crystal_account``), where the start's load continues it in place
of zero, its start powers as recorded, and consumes it. Held on the resumed rows of
``backends/crystal_control_rows.py``:

- a native run resumed at ``RESUME_PLANE`` from the field and the record its unbroken
  run saved there is that run at every later plane, the field within the steps' bound
  and the account within its own bound; under a Runge-Kutta pair not to the bit (a
  resumed march evaluates again the stage the unbroken one recycles), under the
  low-storage march to the bit on a host build, plans pinned (its table is keyed by
  the step's position in the whole schedule, which a resumed request keeps, and it
  recycles no stage);
- a record native wrote resumes on the reference at the same bounds (a record the
  reference wrote resumes on native in the parity catalogue's control rows);
- a record with a planted fault lands outside the bounds where the row can see the
  fault and moves nothing where it cannot;
- a timing probe before a resumed start leaves the account the record's, and a fresh
  run after a resumed one starts its account at zero;
- what the reference refuses of a record, native refuses in the same words, and a run
  that keeps no account ignores the record.
"""

import dataclasses
import functools
import json
import math
import warnings
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import parity_ladder
from backends import crystal_control_rows as control
from backends import crystal_rows
from backends import crystal_statistics_rows as statistics_rows
from backends.test_native_crystal_driver import (
    DRIVER_ROWS,
    PLANES,
    SPLIT,
    _account_bound,  # pyright: ignore[reportPrivateUsage]
    _case,  # pyright: ignore[reportPrivateUsage]
    _file_execution,  # pyright: ignore[reportPrivateUsage]
    _read,  # pyright: ignore[reportPrivateUsage]
    _run,  # pyright: ignore[reportPrivateUsage]
    _simulation,  # pyright: ignore[reportPrivateUsage]
)
from driver.test_resume import CrashError, Interrupt
from parity_ladder import DETECTION, Built
from sessions.runs import pin_plans, run
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.records import NO_ABSORBED_ENERGY_RECORD
from solprop.backends.session import Start
from solprop.exceptions import BackendError
from solprop.monitor import BoundaryWarning
from solprop.stats import StatsSpec

solprop_native = pytest.importorskip("solprop_native")
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _lowering as lowering,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    backend as native_backend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    session as native_session,
)
from solprop_native._device import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _on_device,
)

ROWS = {row.name: row for row in control.resumed_rows()}
"""The resumed rows by name."""

RUNGE_KUTTA = [
    pytest.param(row, id=row.name) for row in ROWS.values() if row.march == "rk"
]
"""The rows under the embedded Runge-Kutta pair."""

LOW_STORAGE = [
    pytest.param(row, id=row.name)
    for row in ROWS.values()
    if row.march == "low_storage"
]
"""The rows under the low-storage march."""

IN_STAGE = [
    pytest.param(row, id=row.name)
    for row in ROWS.values()
    if row.march == "rk" and "split" not in row.name
]
"""The rows whose absorber acts inside the stages: their start powers are not
zero."""

WRITERS = {"numpy_ref": NumpyRefBackend, "native": NativeBackend}
"""The backends a resumed record is written by, by name."""

PROBED = "line temporal in-stage resumed"
"""The row a probe precedes, and a fresh run follows, a resumed start on: its
temporal account and start power are both far from zero at the resume plane."""


@pytest.fixture(autouse=True)
def _pinned(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    """Every native workspace here is built under pinned plans, so that two native
    runs compared to the bit round alike."""
    pin_plans(monkeypatch)


@functools.cache
def _whole(name: str, writer: str = "native") -> tuple[Built, control.PlaneRun]:
    """The row's built problem and its unbroken run on `writer`."""
    built = ROWS[name].build()
    return built, control.unbroken(WRITERS[writer], built)


def _bit_equal(ours: control.PlaneRun, theirs: control.PlaneRun) -> bool:
    """Whether two runs saved the same planes with the same bits and records."""
    return (
        sorted(ours.fields) == sorted(theirs.fields)
        and all(np.array_equal(ours.fields[p], theirs.fields[p]) for p in ours.fields)
        and ours.records == theirs.records
        and ours.start_record == theirs.start_record
    )


def _check_resumed(
    row: control.ResumedRow, record_property: Any
) -> tuple[Built, control.PlaneRun, control.PlaneRun]:
    """Resume `row` on native from its unbroken native run; assert the comparison
    within bounds and return the built row, the unbroken and the resumed run."""
    built, whole = _whole(row.name)
    found = control.resume_premises(row, built, whole)
    resumed = control.resumed(NativeBackend, built, whole)
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    steps = len(schedule.steps)
    assert whole.accepted == steps
    eighths = control.PLANE_EIGHTHS[control.RESUME_PLANE]
    assert resumed.accepted == steps * (8 - eighths) // 8
    assert sorted(resumed.fields) == list(
        range(control.RESUME_PLANE + 1, len(control.PLANE_EIGHTHS))
    )
    ratios = control.resume_ratios(built, resumed, whole)
    for name, value in found.items():
        record_property(f"{name} at the resume plane in bounds", value)
    for name, value in ratios.items():
        record_property(f"{name} ratio", value)
    record_property("bit-identical", _bit_equal(resumed, _unbroken_tail(whole)))
    assert all(math.isfinite(value) and value <= 1.0 for value in ratios.values()), (
        ratios
    )
    return built, whole, resumed


def _unbroken_tail(whole: control.PlaneRun) -> control.PlaneRun:
    """`whole`'s planes after the resume plane, its record there as the start's."""
    after = [plane for plane in whole.fields if plane > control.RESUME_PLANE]
    return control.PlaneRun(
        {plane: whole.z[plane] for plane in after},
        {plane: whole.fields[plane] for plane in after},
        {plane: whole.records[plane] for plane in after},
        whole.accepted,
        whole.z[control.RESUME_PLANE],
        whole.records[control.RESUME_PLANE],
    )


# -- a resumed run is the unbroken run ------------------------------------------------


@pytest.mark.medium
@pytest.mark.parametrize("row", RUNGE_KUTTA)
def test_a_resumed_native_run_is_the_unbroken_native_run(row, record_property):
    """Native resumed at ``RESUME_PLANE`` from the field and the account record its
    unbroken run saved there is that run at every later plane: the field within the
    steps' bound, the account's three energies within ``ACCOUNT_RESUME_BOUND``, the
    start powers within ``start_power_bound``, and so is the account it reports at
    its own start. Within bounds, never to the bit (whether the bits agree is
    recorded, not asserted).

    Medium: two marches of the row on native and the account bound's states, 1 to
    6 s a row."""
    _check_resumed(row, record_property)


@pytest.mark.medium
@pytest.mark.parametrize("row", LOW_STORAGE)
def test_a_resumed_low_storage_run_is_the_unbroken_one_to_the_bit(row, record_property):
    """Under the low-storage march a resumed run is compared at the bounds the
    Runge-Kutta rows are, and on a host build, plans pinned, it is the unbroken run to
    the bit: every later field, the account and its start powers. Its propagator
    table is keyed by the step's position in the whole schedule, which a resumed
    request keeps, so it rebuilds the unbroken run's table; and the march recycles no
    stage, so each step is a function of the state, z, dz and the table alone. Two
    device results are never compared to the bit.

    Medium: as the Runge-Kutta rows."""
    _, whole, resumed = _check_resumed(row, record_property)
    if not _on_device():
        assert _bit_equal(resumed, _unbroken_tail(whole))


@pytest.mark.medium
@pytest.mark.parametrize("row", RUNGE_KUTTA)
def test_a_resumed_run_continues_the_account(row):
    """Premises at the resume plane, the third of five: every channel the row has
    holds more than a thousand of the account's bounds, and under the split the
    mask's removal is not zero (``resume_premises``), so a resume at the launch, or
    of a run that removed nothing, could not pass. The resumed run's own start
    reports the record it was handed, every number to the bit, the start powers
    included: the record is installed as it is, not recomputed.

    Medium: as the comparison."""
    built, whole = _whole(row.name)
    control.resume_premises(row, built, whole)
    resumed = control.resumed(NativeBackend, built, whole)
    assert resumed.start_z == whole.z[control.RESUME_PLANE]
    assert resumed.start_record == whole.records[control.RESUME_PLANE]
    assert any(
        float(resumed.start_record[name]) != 0.0 for name in control.RECORD_ENERGIES
    )


@pytest.mark.medium
@pytest.mark.parametrize("row", RUNGE_KUTTA)
def test_a_record_native_wrote_resumes_on_the_reference(row):
    """The field and the record native's unbroken run saved at the resume plane,
    resumed on the reference: every later plane is native's unbroken run's within
    the steps' bound on the field, the account's bound on its energies and the
    start-power bound on its powers, and so is the resumed start's account. The
    other way, a record the reference wrote resumed on native, is each resumed row's
    control row in the parity catalogue (``tests/backends/test_parity_catalogue.py``).

    Medium: native's unbroken run and one resumed run."""
    built, whole = _whole(row.name, "native")
    resumed = control.resumed(NumpyRefBackend, built, whole)
    assert resumed.start_record == whole.records[control.RESUME_PLANE]
    ratios = control.resume_ratios(built, resumed, whole)
    assert all(math.isfinite(value) and value <= 1.0 for value in ratios.values()), (
        ratios
    )


@pytest.mark.medium
@pytest.mark.parametrize("row", IN_STAGE)
def test_the_recorded_start_powers_are_installed(row, record_property):
    """A record whose start powers are doubled moves the account at the next saved
    plane away from the unaltered resume's by more than a thousand of the account's
    bounds: the first resumed step's trapezoid opens from the record's powers, not
    from powers recomputed from the loaded state (which equal the record's at a
    plane a step landed on, so only an altered record shows the difference).

    Medium: two resumed runs of the row."""
    built, whole = _whole(row.name)
    plain = control.resumed(NativeBackend, built, whole)
    doubled = control.resumed(
        NativeBackend,
        built,
        whole,
        record=control.tampered_record(whole, "start powers doubled"),
    )
    plane = control.RESUME_PLANE + 1
    gap = max(
        abs(float(doubled.records[plane][name]) - float(plain.records[plane][name]))
        for name in control.RECORD_ENERGIES
    )
    ratio = gap / control.account_resume_bound(built)
    record_property("account gap in bounds", ratio)
    assert ratio > DETECTION, ratio


FAULTS = [
    pytest.param(row, fault, id=f"{row}: {fault}")
    for row in control.FAULT_ROWS
    for fault in control.RECORD_FAULTS
]


@pytest.mark.medium
@pytest.mark.parametrize(("row", "fault"), FAULTS)
def test_a_wrong_record_on_native_is_outside_the_bound(row, fault, record_property):
    """Native handed a record with a planted fault (``RECORD_FAULTS``) lands outside
    the comparison's bounds by the sight ``FAULT_SIGHT`` states for the reference.
    A fault the row cannot see moves nothing: the faulted resume is the unfaulted
    resume to the bit (its departure from the unbroken run is the resume's own,
    which on native need not be zero).

    Medium: one or two resumed runs, about a second."""
    built, whole = _whole(row)
    sight, reason = control.FAULT_SIGHT[(row, fault)]
    if sight == control.UNSEEN:
        assert reason
        # The fault leaves the record as it was: the two resumes get one input.
        original = json.loads(json.dumps(whole.records[control.RESUME_PLANE]))
        assert control.tampered_record(whole, fault) == original
        faulted = control.resumed(
            NativeBackend,
            built,
            whole,
            record=control.tampered_record(whole, fault),
        )
        plain = control.resumed(NativeBackend, built, whole)
        assert _bit_equal(faulted, plain), reason
        return
    ratio = control.fault_ratio(NativeBackend, built, whole, fault)
    record_property("ratio", ratio)
    assert isinstance(sight, float)
    assert ratio > sight, ratio


# -- one backend, several starts ------------------------------------------------------


@pytest.mark.medium
def test_a_probe_before_a_resumed_start_leaves_the_account_the_record_s():
    """A timing probe from the entrance and its trial, then the resumed run on the
    same backend: the account the resumed run reports at its start and at every
    saved plane is the unprobed resumed run's, to the bit (both plans pinned). On a
    backend no start has bound, the probe's load keeps no account; the resumed start
    binds it and its load continues the record. (A probe after a kept account is
    ``test_a_probe_after_a_resumed_run_finds_the_record_consumed``.)

    Medium: a probe and two resumed runs of the line."""
    built, whole = _whole(PROBED)
    start = control.resume_start(whole)
    request = built.run_request.for_run(start_plane=start.plane_index)
    native = parity_ladder._backend(NativeBackend, built, request)  # pyright: ignore[reportPrivateUsage]
    try:
        probe = native.timing_probe(Start.entrance(built.problem))
        probe.trial()
        probed = control.planes_run_on(native, built, control.resume_start(whole))
    finally:
        native.close()
    unprobed = control.resumed(NativeBackend, built, whole)
    assert probed.start_record == whole.records[control.RESUME_PLANE]
    assert probed.start_record == unprobed.start_record
    assert probed.records == unprobed.records
    assert _bit_equal(probed, unprobed)


@pytest.mark.medium
def test_a_probe_after_a_resumed_run_finds_the_record_consumed():
    """A resumed run, then a timing probe from the entrance on the same backend, whose
    load binds nothing: the account the probe's load leaves is ``0.0`` in each of the
    three sums with the launch's start powers, not the record's, so the resumed
    start's launch consumed the record (a launch that kept it would install it again
    here). A resumed run after the probe is the unprobed resume to the bit.

    Medium: three resumed runs of the line and a probe."""
    built, whole = _whole(PROBED)
    start = control.resume_start(whole)
    request = built.run_request.for_run(start_plane=start.plane_index)
    native = parity_ladder._backend(NativeBackend, built, request)  # pyright: ignore[reportPrivateUsage]
    try:
        control.planes_run_on(native, built, control.resume_start(whole))
        probe = native.timing_probe(Start.entrance(built.problem))
        account = native._workspace.crystal_account()  # pyright: ignore[reportPrivateUsage]
        probe.trial()
        again = control.planes_run_on(native, built, control.resume_start(whole))
    finally:
        native.close()
    for name in control.RECORD_ENERGIES:
        assert account[name] == 0.0, account
    recorded = whole.records[control.RESUME_PLANE]["start_powers"]
    assert list(account["start_powers"]) != recorded
    assert list(account["start_powers"]) == whole.start_record["start_powers"]
    assert _bit_equal(again, control.resumed(NativeBackend, built, whole))


@pytest.mark.medium
def test_a_fresh_run_after_a_resumed_one_starts_its_account_at_zero():
    """A resumed run, then a run from the launch on the same backend: the second
    run's account at the launch plane is ``0.0`` in each of the three sums, its start
    powers the launch's (the next start's bind clears the part, whatever the launch
    before it left), and every plane it saves is the unbroken run's on a backend of
    its own, to the bit. That the launch itself consumes the record is
    ``test_a_probe_after_a_resumed_run_finds_the_record_consumed``.

    Medium: a resumed run and an unbroken run of the line."""
    built, whole = _whole(PROBED)
    native = parity_ladder._backend(NativeBackend, built)  # pyright: ignore[reportPrivateUsage]
    try:
        control.planes_run_on(native, built, control.resume_start(whole))
        fresh = control.planes_run_on(native, built)
    finally:
        native.close()
    for name in control.RECORD_ENERGIES:
        assert fresh.start_record[name] == 0.0
    recorded = whole.records[control.RESUME_PLANE]["start_powers"]
    assert fresh.start_record["start_powers"] != recorded
    assert fresh.start_record == whole.start_record
    assert _bit_equal(fresh, whole)


# -- through the driver ---------------------------------------------------------------


def _interrupted_on(case: Any, backend: str, path: Path) -> None:
    """A driver run of the variant on `backend` with ``PLANES``, stopped once it has
    saved the launch and the first plane."""
    simulation = _simulation(case, backend, planes=PLANES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        with pytest.raises(CrashError):
            simulation.run(path, progress=Interrupt(1))


@pytest.mark.medium
def test_a_file_numpy_ref_wrote_resumes_on_native(tmp_path: Path):
    """A reference run that keeps the account, stopped after its first plane and
    resumed with ``backend='native'``: native continues the reference's account from
    the file's record, and at the end the account is the unbroken native run's within
    the account bound at the steps, the field within ``field_bound`` at the steps.
    Premise: the account at the first plane is more than a thousand bounds, so a
    resume that restarted it at zero would fail.

    Medium: three driver runs of the 64-column line."""
    case = _case(SPLIT)
    built = DRIVER_ROWS[SPLIT].build()
    part, whole = tmp_path / "part.h5", tmp_path / "whole.h5"
    _interrupted_on(case, "numpy_ref", part)
    assert _read(part, "z").tolist() == [0.0, PLANES[0]]
    kept = _read(part, "stats/absorbed_energy")
    record = _file_execution(part)["absorbed_energy"]
    assert record["interpolated"] is False
    assert record["temporal"] == kept[-1, 1]
    bound = _account_bound(built)
    assert kept[-1, 1] > DETECTION * bound
    _run(_simulation(case, "native", planes=PLANES), part, resume=True)
    assert _file_execution(part)["backend"] == "native"
    _run(_simulation(case, "native", planes=PLANES), whole)
    assert np.array_equal(_read(part, "z"), _read(whole, "z"))
    # The planes the reference wrote are kept as they were.
    assert np.array_equal(_read(part, "stats/absorbed_energy")[:2], kept)
    resumed = _read(part, "stats/absorbed_energy")
    unbroken = _read(whole, "stats/absorbed_energy")
    assert float(np.max(np.abs(resumed - unbroken))) <= bound
    steps = len(statistics_rows.reference_states(built).steps)
    field_bound = crystal_rows.field_bound(steps, built)
    ours, theirs = _read(part, "field")[-1], _read(whole, "field")[-1]
    assert float(np.max(np.abs(ours - theirs))) <= field_bound * float(
        np.max(np.abs(theirs))
    )


# -- the record's refusals, in the reference's words ----------------------------------


def _refusal(backend_class: type, built: Built, start: Start) -> str:
    """The text `backend_class` refuses `start` of the row with, before any step."""
    request = built.run_request.for_run(start_plane=start.plane_index)
    backend = parity_ladder._backend(backend_class, built, request)  # pyright: ignore[reportPrivateUsage]
    try:
        with pytest.raises(BackendError) as refused:
            run(backend, built.problem, request, start)
    finally:
        backend.close()
    return str(refused.value)


def _same_refusal(change: Any) -> str:
    """The text both backends refuse a resume with whose record `change` altered,
    asserted equal; `change` takes the record and returns the start's ledgers."""
    built, whole = _whole(PROBED)
    start = control.resume_start(whole)
    assert start.ledgers is not None
    record = dict(cast("dict[str, Any]", start.ledgers["absorbed_energy"]))
    start = dataclasses.replace(start, ledgers=change(record))
    theirs = _refusal(NumpyRefBackend, built, start)
    ours = _refusal(NativeBackend, built, start)
    assert ours == theirs
    return ours


@pytest.mark.medium
def test_an_interpolated_record_is_refused_in_the_reference_s_words():
    """A record written at a plane interpolated inside a step (``interpolated`` not
    ``False``) is refused by both backends with one text."""
    text = _same_refusal(
        lambda record: {"absorbed_energy": {**record, "interpolated": True}}
    )
    assert "interpolated inside a step" in text


@pytest.mark.medium
def test_an_incomplete_record_is_refused_in_the_reference_s_words():
    """A record without one of its energies is refused by both with one text."""

    def incomplete(record: dict[str, Any]) -> dict[str, object]:
        del record["temporal"]
        return {"absorbed_energy": record}

    assert "is incomplete" in _same_refusal(incomplete)


@pytest.mark.medium
def test_a_non_finite_record_is_refused_in_the_reference_s_words():
    """A record with a non-finite energy is refused by both with one text."""
    text = _same_refusal(
        lambda record: {"absorbed_energy": {**record, "temporal": math.nan}}
    )
    assert "is not finite" in text


@pytest.mark.medium
def test_a_resumed_start_without_a_record_is_refused_in_the_reference_s_words():
    """A resumed start of a run that keeps the account, with no record, is refused by
    both with one text: the account would start again at zero."""
    assert _same_refusal(lambda record: {}) == NO_ABSORBED_ENERGY_RECORD


@pytest.mark.medium
def test_a_resumed_run_that_keeps_no_account_ignores_the_file_s_record():
    """A resumed start carrying the record of a run that kept the account, for a run
    that asks only ``energy``: both backends run it to the end, and native's fields
    are the account-keeping resume's to the bit (the record changes nothing it does
    not keep). Held at the session: the driver refuses a resume whose statistics
    differ from the file's by its configuration hash.

    Medium: three resumed runs of the line."""
    built, whole = _whole(PROBED)
    stats = StatsSpec(names=("energy",))
    plain = dataclasses.replace(
        built, run_request=built.run_request.for_run(stats=stats)
    )
    kept = control.resumed(NativeBackend, built, whole)
    for backend_class in WRITERS.values():
        start = control.resume_start(whole)
        request = plain.run_request.for_run(start_plane=start.plane_index)
        backend = parity_ladder._backend(backend_class, plain, request)  # pyright: ignore[reportPrivateUsage]
        try:
            result = run(backend, plain.problem, request, start)
        finally:
            backend.close()
        saved = {
            event.plane_index: np.asarray(one)
            for event, one in zip(result.observations, result.fields, strict=True)
            if event.plane_index >= 0
        }
        assert sorted(saved) == sorted(kept.fields)
        for event in result.observations:
            assert "absorbed_energy" not in event.stats
        if backend_class is NativeBackend:
            for plane, one in saved.items():
                assert np.array_equal(one, kept.fields[plane])


# -- the native start's record --------------------------------------------------------


def test_the_record_is_handed_only_to_a_resumed_start_that_keeps_the_account():
    """``_crystal_account_restored`` hands on the record's numbers, start powers as a
    pair, for a resumed start whose run keeps the account; a fresh start, a run that
    keeps none, and a resumed start with no record hand on nothing."""
    built = ROWS[PROBED].build()
    problem, request = built.problem, built.run_request
    record = {
        "node_collar": 1.0,
        "temporal": 2.0,
        "mask_after_split": 0.5,
        "start_powers": [3.0, 4.0],
        "interpolated": False,
    }
    resumed = dataclasses.replace(
        Start.entrance(problem), ledgers={"absorbed_energy": record}, resume=True
    )
    restored = lowering._crystal_account_restored  # pyright: ignore[reportPrivateUsage]
    assert restored(problem, request, resumed) == {
        "node_collar": 1.0,
        "temporal": 2.0,
        "mask_after_split": 0.5,
        "start_powers": [3.0, 4.0],
    }
    fresh = dataclasses.replace(resumed, resume=False)
    assert restored(problem, request, fresh) is None
    unkept = request.for_run(stats=StatsSpec(names=("energy",)))
    assert restored(problem, unkept, resumed) is None
    bare = dataclasses.replace(resumed, ledgers=None)
    assert restored(problem, request, bare) is None
    assert lowering._refuse_crystal_resume(problem, unkept, bare) is None  # pyright: ignore[reportPrivateUsage]


def test_the_session_s_start_asks_the_record_s_refusal_and_the_probe_does_not(
    monkeypatch,
):
    """The session's start asks the record's refusal and raises what it returns; a
    timing probe asks nothing (its callers start at the entrance, and it reads no
    ledgers) and runs its trial."""
    built = ROWS[PROBED].build()
    asked: list[bool] = []

    def refusal(_problem: object, _request: object, start: Start) -> str:
        asked.append(start.resume)
        return "the record's refusal"

    monkeypatch.setattr(native_session, "_refuse_crystal_resume", refusal)
    assert not hasattr(native_backend, "_refuse_crystal_resume")
    native = parity_ladder._backend(NativeBackend, built)  # pyright: ignore[reportPrivateUsage]
    try:
        with pytest.raises(BackendError, match="the record's refusal"):
            run(native, built.problem, built.run_request)
        resumed = dataclasses.replace(Start.entrance(built.problem), resume=True)
        native.timing_probe(resumed).trial()
    finally:
        native.close()
    assert asked == [False]


def _carrying(monkeypatch: pytest.MonkeyPatch, record: dict[str, object]) -> None:
    """Every native session's start carries `record` (``RunStart.crystal_account``)."""
    prepare = native_session.NativeSession._prepare  # pyright: ignore[reportPrivateUsage]

    def carrying(self: Any, driver: Any, start: Start) -> dict[str, object]:
        return {**prepare(self, driver, start), "crystal_account": record}

    monkeypatch.setattr(native_session.NativeSession, "_prepare", carrying)


_RECORD: dict[str, object] = {
    "node_collar": 1.0,
    "temporal": 2.0,
    "mask_after_split": 0.5,
    "start_powers": [3.0, 4.0],
}
"""An account record as a native start carries it."""


def test_a_record_off_the_crystal_route_is_refused_by_name(
    capillary_problem, monkeypatch
):
    """Another route's start without a record runs as it did; with one, the state
    refuses it by name: the account is the crystal route's."""
    problem, request = capillary_problem()
    native = NativeBackend(problem, request)
    try:
        run(native, problem, request)
        _carrying(monkeypatch, _RECORD)
        with pytest.raises(
            RuntimeError,
            match=r"^a resumed start's absorbed-energy account record is the crystal "
            r"route's",
        ):
            run(native, problem, request)
    finally:
        native.close()


def test_a_record_for_a_start_that_keeps_no_account_is_ignored(monkeypatch):
    """A crystal start that keeps no account and carries a record runs to the end,
    its field the same as without the record, to the bit, and reports no account:
    the state ignores the record, as the reference's workspace does."""
    built = ROWS[PROBED].build()
    request = built.run_request.for_run(stats=StatsSpec(names=("energy",)))
    found = []
    for carried in (False, True):
        if carried:
            _carrying(monkeypatch, _RECORD)
        native = parity_ladder._backend(NativeBackend, built, request)  # pyright: ignore[reportPrivateUsage]
        try:
            result = run(native, built.problem, request)
            assert "absorbed_energy" not in native.metadata()
        finally:
            native.close()
        found.append(np.asarray(result.fields[-1]))
    assert np.array_equal(found[0], found[1])
