# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route on native through the driver (SEP 8 section 11).

A run that names any statistics of the route (``CRYSTAL_STATISTICS``) with
``mask_warning=None`` goes through ``Simulation.from_crystal`` to native: its saved
planes, its statistics, its boundary monitor and the absorbed-energy account it
records are the reference's within the statistics rows' bounds
(``tests/backends/crystal_statistics_rows.py``), and a file it wrote resumes on
``numpy_ref``, which continues its account. Native refuses by name what it does not
run: a resumed run that keeps the account, crystal statistics before a warning level
is bound, an invalid level.
"""

import dataclasses
import functools
import logging
import math
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

import parity_ladder
from backends import crystal_remaining_rows as remaining
from backends import crystal_rows
from backends import crystal_statistics_faults as faults
from backends import crystal_statistics_rows as rows
from backends.crystal_cases import (
    FINE_LINE,
    GRID,
    LENGTH,
    MASK_LEVEL,
    MEDIUM,
    ORIENTATION,
    TEST_THRESHOLDS,
    WAVELENGTH,
    make_crystal_problem,
    make_crystal_simulation,
    temporal_absorber,
)
from bounds import gamma
from driver.test_resume import CrashError, Interrupt
from parity_ladder import DETECTION, Built, Row
from sessions.runs import run
from solprop.backends.crystal_statistics import warn_mask_share
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.boundaries import SpatialAbsorber
from solprop.crystal import CrystalLaunch
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import BackendError
from solprop.grid import FieldGrid, LineGrid, PlaneWaveGrid
from solprop.monitor import BoundaryWarning
from solprop.output import open_file
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.stats import StatsSpec, default_spec
from solprop.stats.catalogue import CRYSTAL_STATISTICS
from solprop.stepper import PIController
from solprop.stepper.schedule import FixedSchedule
from solprop.translate.routes import CrystalKind
from solprop.translate.run_request import describe_run
from solprop.translate.validation import validate_run

solprop_native = pytest.importorskip("solprop_native")
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    session as native_session,
)
from solprop_native._device import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _build_facts,
    _on_device,
)

DRIVER_ROWS = {
    row.id: row for row in rows.statistics_rows() if "driver" in row.axes["features"]
}
"""The statistics rows built through ``Simulation.from_crystal``."""

SPLIT = "crystal line temporal split statistics"
LINE = "crystal line driver statistics"
CARTESIAN = "crystal cartesian 37x42 driver statistics"

PLANES = [LENGTH / 4, LENGTH / 2, 3 * LENGTH / 4, LENGTH]
"""Save planes on the line rows' uniform schedules' edges (eight steps of LENGTH /
8)."""

PLANES_OF = {CARTESIAN: [LENGTH / 2, LENGTH]}
"""Save planes of the rows on other schedules: the 37 x 42 plane's two steps."""

RECORD_KEYS = {"node_collar", "temporal", "mask_after_split", "start_powers"}
"""The reference's account record's numbers (``NumpyWorkspace.metadata``)."""

WARNINGS = "solprop.backends.crystal_statistics"
"""The logger the mask-share warning is logged through, on both backends."""


def _case(row_id: str):
    return rows.case_of(DRIVER_ROWS[row_id])


def _in_stage_case():
    """The temporal absorber inside the stages on the 64-column line, the account
    asked: the in-stage start powers are not zero (the rows' split leaves them 0.0)."""
    return dataclasses.replace(
        crystal_rows.temporal_variant("line", fine_line=True), stats=rows.LEDGER
    )


def _simulation(case: Any, backend: str, *, planes=None, stats=None) -> Any:
    """The variant's driver run on `backend`, with other save planes or statistics."""
    simulation = make_crystal_simulation(case)
    changes: dict[str, Any] = {"backend": backend}
    if planes is not None:
        changes["save_planes"] = planes
    if stats is not None:
        # The variant's windows and regions kept, as the statistics read them.
        spec = simulation.settings.stats
        assert spec is not None
        changes["stats"] = dataclasses.replace(spec, names=stats)
    simulation.settings = dataclasses.replace(simulation.settings, **changes)
    return simulation


def _unnamed(case: Any, backend: str = "auto", *, planes=None) -> Any:
    """The variant's driver run with the default statistics (``stats=None``), on a
    backend left at ``"auto"`` (a copy of named settings given ``"auto"`` reads as
    unnamed) or on `backend` named."""
    simulation = make_crystal_simulation(case)
    changes: dict[str, Any] = {"backend": backend, "stats": None}
    if planes is not None:
        changes["save_planes"] = planes
    simulation.settings = dataclasses.replace(simulation.settings, **changes)
    assert simulation.settings.backend_named == (backend != "auto")
    return simulation


def _run(simulation: Any, *arguments: Any, **keywords: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        return simulation.run(*arguments, progress="none", **keywords)


def _execution(handler: Any) -> dict[str, Any]:
    outcome = handler.outcome
    assert outcome is not None
    return dict(outcome.execution)


def _file_execution(path: Path) -> dict[str, Any]:
    with open_file(path) as handler:
        return _execution(handler)


def _read(path: Path, key: str) -> np.ndarray:
    with h5py.File(path, "r") as file:
        dataset: Any = file[key]
        return np.asarray(dataset[()])


def _steps_at(built: Built, z: float) -> int:
    """The accepted steps of the row's fixed schedule up to the plane at `z`."""
    schedule = built.run_request.stepper.schedule
    assert schedule is not None
    edges = np.asarray(schedule.edges, dtype=float)
    (index,) = np.flatnonzero(np.isclose(edges, z, rtol=0.0, atol=1e-15 * LENGTH))
    return int(index)


def _assert_start_powers(
    built: Built, ours: list[float], theirs: list[float] | tuple[float, ...]
) -> tuple[float, float]:
    """Assert the record's start powers, the last finished state's, are the
    reference's: each within ``K r (2 ||a|| ||d|| + ||d||^2 + tau (||a|| + ||d||)^2)
    + 2 gamma(n) r K ||a||^2`` (``r`` the channel's in-stage rate, ``||d||`` the
    state's movement under the steps' field bound); a channel that does not act
    in-stage is assigned 0.0 on both sides. Returns the rates."""
    steps = len(rows.reference_states(built).steps)
    field_bound = crystal_rows.field_bound(steps, built)
    last = rows.reference_states(built).steps[-1].finished
    norm, spread = rows._norms(last, field_bound, built)  # pyright: ignore[reportPrivateUsage]
    tau = crystal_rows.absorber_evaluation(built)
    rates = rows.in_stage_rates(built.problem)
    assert len(ours) == 2
    for channel, rate in enumerate(rates):
        if rate == 0.0:
            assert ours[channel] == 0.0 == theirs[channel]
            continue
        moved = (
            rows.K
            * rate
            * (2.0 * norm * spread + spread**2 + tau * (norm + spread) ** 2)
            + 2.0 * gamma(last.size) * rate * rows.K * norm**2
        )
        assert abs(ours[channel] - theirs[channel]) <= moved, channel
    return rates


def _account_bound(built: Built) -> float:
    steps = len(rows.reference_states(built).steps)
    field_bound = crystal_rows.field_bound(steps, built)
    return rows.statistic_rule(built, "absorbed_energy", field_bound).bound


# -- the driver's rows -------------------------------------------------------------


@pytest.mark.medium
@pytest.mark.parametrize("row", DRIVER_ROWS.values(), ids=DRIVER_ROWS.keys())
def test_each_driver_row_is_the_reference_s_on_native_at_every_rung(row: Row):
    """``parity_ladder.check`` of native on the driver's rows (the two lines and the
    37 x 42 plane) at ``launch``, ``steps``, ``run`` and ``last_plane``: every field
    within ``field_bound`` at the row's step count, every statistic within
    ``statistic_rule``, the guards as the row declares them, and native's metadata as
    :data:`rows.NATIVE_METADATA` states it.

    Medium: four rungs of the 64-column line or the 1554-column plane on both
    backends (seconds)."""
    assert set(DRIVER_ROWS) == {LINE, SPLIT, CARTESIAN}
    assert row.metadata == rows.NATIVE_METADATA
    readings = parity_ladder.check(NativeBackend, row)
    asked = rows.case_of(row).stats
    compared = {reading.rung for reading in readings}
    for rung in ("run", "last_plane"):
        assert {f"{rung} {name}" for name in asked} <= compared
    # The run's accepted steps are the schedule's (asserted by the rung itself) and
    # the bound is the one at that count.
    built = row.build()
    steps = len(rows.reference_states(built).steps)
    assert row.rungs["run"](built) == crystal_rows.field_bound(steps, built)


@pytest.mark.medium
def test_a_driver_row_s_metadata_is_checked_on_native_alone():
    """A driver row whose stated metadata native does not report fails native's
    check by the key, before any rung; the reference's check of the same row reads
    no metadata and passes.

    Medium: the reference's check runs the launch and steps rungs (about a second)."""
    row = rows.cut(DRIVER_ROWS[LINE], stats=("energy",), monitor=False)
    assert row.metadata == rows.NATIVE_METADATA
    altered = dataclasses.replace(row, metadata={**row.metadata, "rk_march": "other"})
    with pytest.raises(AssertionError, match="native metadata rk_march"):
        parity_ladder.check(NativeBackend, altered)
    parity_ladder.check(NumpyRefBackend, altered)


@pytest.mark.medium
@pytest.mark.parametrize("name", [LINE, SPLIT, CARTESIAN])
def test_a_named_statistics_run_is_the_reference_s_plane_by_plane(name: str):
    """The row's driver run on native and on ``numpy_ref`` with save planes on the
    schedule's edges (four on the lines, two on the plane): each plane's field within
    ``field_bound`` at that plane's step count, relative to the plane's peak, and each
    statistic within ``statistic_rule`` at that bound (the largest over the
    reference's states, so it holds at any of them).

    Medium: two driver runs of the 64-column line (about a second each), or of the
    1554-column plane (about two seconds each)."""
    case = _case(name)
    built = DRIVER_ROWS[name].build()
    planes = PLANES_OF.get(name, PLANES)
    handlers = [
        _run(_simulation(case, backend, planes=planes))
        for backend in (
            "native",
            "numpy_ref",
        )
    ]
    ours, theirs = handlers
    z = np.asarray(theirs["z"])
    assert z.tolist() == [0.0, *planes]
    assert np.array_equal(np.asarray(ours["z"]), z)
    fields = [np.asarray(handler.fields("optics")) for handler in handlers]
    assert set(ours.stat_names) == set(theirs.stat_names) == set(case.stats)
    for plane, position in enumerate(z):
        field_bound = crystal_rows.field_bound(_steps_at(built, position), built)
        peak = float(np.max(np.abs(fields[1][plane])))
        moved = float(np.max(np.abs(fields[0][plane] - fields[1][plane])))
        assert moved <= field_bound * peak, (position, moved / (field_bound * peak))
        for stat in case.stats:
            bound = rows.statistic_rule(built, stat, field_bound).bound
            found = np.asarray(ours[f"stats/{stat}"])[plane]
            expected = np.asarray(theirs[f"stats/{stat}"])[plane]
            assert float(np.max(np.abs(found - expected))) <= bound, (position, stat)


@pytest.mark.medium
@pytest.mark.parametrize("name", [LINE, CARTESIAN])
def test_an_unnamed_default_run_is_the_reference_s_plane_by_plane(name: str):
    """``SimulationSettings()``'s backend and statistics on the row's driver run: the
    backend left at ``"auto"`` with the default statistics, against the same run with
    ``backend="numpy_ref"`` named (``mask_warning=None``, as the rows build them).
    The run is native's (its metadata says so) and records the seven default
    statistics; each plane's field within ``field_bound`` at that plane's step count,
    relative to the plane's peak, and each statistic within ``remaining_rule``'s
    bound at that field bound (its per-element bounds where it has them).

    Medium: two driver runs of the 64-column line (about a second each), or of the
    1554-column plane (about two seconds each)."""
    case = _case(name)
    defaults = default_spec("crystal").names
    assert len(defaults) == 7
    # The row's problem asking for the default statistics, which the rules read.
    built = rows.driver_built(dataclasses.replace(case, stats=defaults))
    planes = PLANES_OF.get(name, PLANES)
    ours, theirs = (
        _run(_unnamed(case, backend, planes=planes))
        for backend in ("auto", "numpy_ref")
    )
    assert ours.metadata.backend is not None and theirs.metadata.backend is not None
    assert ours.metadata.backend.name == "native"
    assert theirs.metadata.backend.name == "numpy_ref"
    assert set(ours.stat_names) == set(theirs.stat_names) == set(defaults)
    z = np.asarray(theirs["z"])
    assert z.tolist() == [0.0, *planes]
    assert np.array_equal(np.asarray(ours["z"]), z)
    fields = [np.asarray(handler.fields("optics")) for handler in (ours, theirs)]
    for plane, position in enumerate(z):
        field_bound = crystal_rows.field_bound(_steps_at(built, position), built)
        peak = float(np.max(np.abs(fields[1][plane])))
        moved = float(np.max(np.abs(fields[0][plane] - fields[1][plane])))
        assert moved <= field_bound * peak, (position, moved / (field_bound * peak))
        for stat in defaults:
            rule = remaining.remaining_rule(built, stat, field_bound)
            departure = parity_ladder.absolute_departure(
                np.asarray(ours[f"stats/{stat}"])[plane],
                np.asarray(theirs[f"stats/{stat}"])[plane],
                rule.bounds,
            )
            assert departure <= rule.bound, (position, stat, departure / rule.bound)


def test_an_unnamed_run_hands_its_level_to_native_and_is_silent_on_a_line(
    caplog, monkeypatch
):
    """A line run built with the backend left at ``"auto"``, the default statistics
    and a level: native is bound with the level before its session starts, the
    session hands the diagnostic to the warning at every plane, and the line's share
    off the mask is far below the level, so the run is silent. The warning itself is
    fired at the backend level only: the driver builds no run with a share off the
    mask near a level (``make_crystal_simulation`` refuses the cutoff
    configuration)."""
    bound: list[tuple[float | None, bool | None]] = []
    seen: list[float] = []
    original_bind = NativeBackend.bind_crystal_statistics

    def bind(self: Any, *, mask_warning: float | None) -> None:
        # No session runs at the bind: none has planned its statistics yet.
        bound.append((mask_warning, self._crystal_mask_planned))
        original_bind(self, mask_warning=mask_warning)

    def warn(shares: np.ndarray, level: float | None, *, z: float) -> bool:
        seen.append(float(shares[2]))
        assert level == 1e-3
        return warn_mask_share(shares, level, z=z)

    monkeypatch.setattr(NativeBackend, "bind_crystal_statistics", bind)
    monkeypatch.setattr(native_session, "warn_mask_share", warn)
    simulation = _beam_run(FINE_LINE, backend="auto", level=1e-3)
    assert simulation.settings.backend == "native"
    assert not simulation.settings.backend_named
    with caplog.at_level(logging.WARNING, logger=WARNINGS):
        handler = _run(simulation)
    assert handler.metadata.backend.name == "native"
    assert "mask_shares" in handler.stat_names
    assert bound == [(1e-3, None)]
    assert len(seen) >= 2
    assert all(share < 1e-3 for share in seen)
    assert [
        record
        for record in caplog.records
        if record.name == WARNINGS and record.levelno == logging.WARNING
    ] == []


@pytest.mark.medium
def test_the_default_check_s_monitor_runs_on_native():
    """The driver's default boundary check binds its monitor on the 64-column line
    (``DEFAULT_BOUNDARY_CHECK``), which native admits: the run's monitor record is
    the reference's, its configuration, counts and positions exactly, each share
    within one reading's movement under ``monitor_bound`` ``m`` (``2 m / (E_min -
    m)``, ``E_min`` the least ``sum_t P`` the monitor reads), the removed fractions,
    zero without an absorber, exactly, and the launch energy within ``m`` in the
    record's units (as ``test_native_crystal_monitor.py`` bounds them).

    Medium: two driver runs (about a second each)."""
    case = _case(LINE)
    assert not case.absorbing
    built = DRIVER_ROWS[LINE].build()
    monitor = built.run_request.boundary.monitor
    assert monitor is not None and monitor.transverse is None
    reference, native = (
        _execution(_run(_simulation(case, backend)))["boundary_monitor"]
        for backend in ("numpy_ref", "native")
    )
    assert reference.keys() == native.keys()
    bound = faults.monitor_bound(built)
    states = rows.reference_states(built)
    totals = [
        float(np.sum(rows.monitor_power(state, built)))
        for state in (states.launch, *(step.finished for step in states.steps))
    ]
    one = 2.0 * bound / (min(totals) - bound)
    shares: dict[str, float] = dict.fromkeys(
        (
            "launch_guard_low",
            "launch_guard_high",
            "launch_collar",
            "guard_low_max",
            "guard_high_max",
            "collar_max",
            "raw_guard_max",
        ),
        one,
    )
    shares["launch_energy"] = reference["launch_energy"] / totals[0] * bound
    for key, expected in reference.items():
        value = native[key]
        if key == "planes":
            assert value["z"] == expected["z"]
            for name in set(expected) - {"z"}:
                tolerance = 0.0 if "removed" in name else one
                moved = np.abs(np.asarray(value[name]) - np.asarray(expected[name]))
                assert np.all(moved <= tolerance), name
        elif key in shares:
            assert abs(value - expected) <= shares[key], key
        else:
            assert value == expected, key


# -- the account's record ----------------------------------------------------------


@pytest.mark.medium
@pytest.mark.parametrize("which", ["split", "in-stage"])
def test_the_account_s_record_is_the_reference_s(which: str):
    """A driver run that keeps the account records it in its outcome as the reference
    does: the five keys, ``interpolated`` exactly ``False`` (native interpolates no
    plane on the route), the energies within ``statistic_rule``'s account bound at
    the steps, and each start power, the last finished state's, within ``K r (2 ||a||
    ||d|| + ||d||^2 + tau (||a|| + ||d||)^2) + 2 gamma(n) r K ||a||^2`` (``r`` the
    channel's in-stage rate, ``||d||`` the state's movement under the steps' field
    bound); a channel that does not act in-stage is assigned 0.0 on both sides. The
    record is absent where the run does not ask for ``absorbed_energy``, and from
    the opening record, which the driver writes before the first step.

    Medium: driver runs of the 64-column line (about a second each)."""
    case = _case(SPLIT) if which == "split" else _in_stage_case()
    built = rows.driver_built(case)
    handlers = {
        backend: _run(_simulation(case, backend)) for backend in ("numpy_ref", "native")
    }
    theirs = _execution(handlers["numpy_ref"])["absorbed_energy"]
    ours = _execution(handlers["native"])["absorbed_energy"]
    assert ours.keys() == theirs.keys() == {*RECORD_KEYS, "interpolated"}
    assert ours["interpolated"] is False
    assert handlers["native"].metadata.backend is not None
    assert "absorbed_energy" not in handlers["native"].metadata.backend.settings
    bound = _account_bound(built)
    for name in ("node_collar", "temporal", "mask_after_split"):
        assert isinstance(ours[name], float)
        assert abs(ours[name] - theirs[name]) <= bound, name
    assert ours["temporal"] > DETECTION * bound
    rates = _assert_start_powers(built, ours["start_powers"], theirs["start_powers"])
    assert (which == "in-stage") == any(rate > 0.0 for rate in rates)
    without = tuple(name for name in case.stats if name != "absorbed_energy")
    assert without
    execution = _execution(_run(_simulation(case, "native", stats=without)))
    assert "absorbed_energy" not in execution


@pytest.mark.medium
@pytest.mark.parametrize(
    ("name", "claimed"),
    [
        ("cutoff line temporal split", "mask_after_split"),
        ("line collar + temporal split", "node_collar"),
    ],
)
def test_the_record_is_the_workspace_s_account_after_each_run_that_keeps_it(
    name: str, claimed: str
):
    """On a backend built directly: no record before a run; after a run that keeps
    the account, the workspace's numbers exactly, each under its own key, and the
    reference's ledger: each energy within the account bound, the start powers
    within their bound (:func:`_assert_start_powers`); after a run on the same
    backend that does not ask for the account, no record. Each row claims one entry
    the driver's rows leave at zero or under one bound, more than 100 bounds here:
    the cutoff line's off-mask removal (``mask_after_split``), and the node collar's
    channel and in-stage start power beside the split.

    Medium: two runs on each backend (about a second)."""
    (row,) = (
        one for one in rows.statistics_rows() if one.id == f"crystal {name} statistics"
    )
    built = rows.cut(row, stats=rows.LEDGER, monitor=False).build()
    problem = built.problem
    request = built.run_request.for_run(stats=StatsSpec(names=rows.LEDGER))
    native = parity_ladder._backend(NativeBackend, built, request)  # pyright: ignore[reportPrivateUsage]
    try:
        assert "absorbed_energy" not in native.metadata()
        run(native, problem, request)
        record = native.metadata()["absorbed_energy"]
        account = native._workspace.crystal_account()  # pyright: ignore[reportPrivateUsage]
        for entry in ("node_collar", "temporal", "mask_after_split"):
            assert record[entry] == account[entry], entry
        assert record["start_powers"] == list(account["start_powers"])
        assert record["interpolated"] is False
        native.bind_crystal_statistics(mask_warning=None)
        run(native, problem, request.for_run(stats=StatsSpec(names=("energy",))))
        assert "absorbed_energy" not in native.metadata()
    finally:
        native.close()
    reference = parity_ladder._backend(NumpyRefBackend, built, request)  # pyright: ignore[reportPrivateUsage]
    try:
        run(reference, problem, request)
        ledger = reference.workspace.absorbed_ledger
    finally:
        reference.close()
    assert ledger is not None
    bound = _account_bound(built)
    for entry in ("node_collar", "temporal", "mask_after_split"):
        assert abs(record[entry] - getattr(ledger, entry)) <= bound, entry
    assert record[claimed] > 100.0 * bound, record[claimed] / bound
    rates = _assert_start_powers(built, record["start_powers"], ledger.start_powers)
    assert (claimed == "node_collar") == (rates[0] > 0.0)


def _native_record(case: Any) -> dict[str, Any]:
    return _execution(_run(_simulation(case, "native")))["absorbed_energy"]


@pytest.mark.medium
def test_numpy_ref_restores_the_record_native_wrote():
    """``restore_absorbed_ledger`` on a ``numpy_ref`` workspace that keeps the account
    accepts native's record, and a resumed load continues from its numbers exactly
    (JSON floats, handed on as they are). Without a record the reference refuses the
    resumed load by name, and with ``interpolated`` removed it refuses the record: the
    key is what makes the record one a step committed.

    Medium: a driver run of the 64-column line."""
    case = _in_stage_case()
    record = _native_record(case)
    assert record["start_powers"][1] > 0.0
    built = rows.driver_built(case)
    request = built.run_request.for_run(stats=StatsSpec(names=rows.LEDGER))
    launch = parity_ladder.masked_launch(built.problem)

    def workspace() -> Any:
        backend = parity_ladder._backend(NumpyRefBackend, built, request)  # pyright: ignore[reportPrivateUsage]
        return backend.workspace

    restored = workspace()
    restored.restore_absorbed_ledger(record)
    restored.load(launch, None, z=LENGTH / 2, resume=True)
    ledger = restored.absorbed_ledger
    assert ledger is not None
    for name in ("node_collar", "temporal", "mask_after_split"):
        assert getattr(ledger, name) == record[name]
    assert list(ledger.start_powers) == record["start_powers"]
    with pytest.raises(BackendError, match="records no account"):
        workspace().load(launch, None, z=LENGTH / 2, resume=True)
    partial = {key: value for key, value in record.items() if key != "interpolated"}
    with pytest.raises(BackendError, match="interpolated inside a step"):
        workspace().restore_absorbed_ledger(partial)


def _interrupted(case: Any, path: Path) -> None:
    """A native driver run of the variant with :data:`PLANES`, stopped once it has
    saved the launch and the first plane (the reporter sees the planes after the
    launch)."""
    simulation = _simulation(case, "native", planes=PLANES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        with pytest.raises(CrashError):
            simulation.run(path, progress=Interrupt(1))


@pytest.mark.medium
def test_a_file_native_wrote_resumes_on_numpy_ref_with_its_account(tmp_path: Path):
    """A native run that keeps the account, stopped after its first plane and resumed
    with ``backend='numpy_ref'`` (the configuration hash leaves the backend out, so
    the file resumes): the reference continues native's account from the record, and
    at the end the account is the unbroken reference run's within the account bound
    at the steps, the field within ``field_bound`` at the steps. Premise: the account
    at the first plane is more than 1000 bounds, so a resume that restarted it at
    zero would fail.

    Medium: three driver runs of the 64-column line."""
    case = _case(SPLIT)
    built = DRIVER_ROWS[SPLIT].build()
    part, whole = tmp_path / "part.h5", tmp_path / "whole.h5"
    _interrupted(case, part)
    assert _read(part, "z").tolist() == [0.0, PLANES[0]]
    kept = _read(part, "stats/absorbed_energy")
    record = _file_execution(part)["absorbed_energy"]
    assert record["interpolated"] is False
    assert record["temporal"] == kept[-1, 1]
    bound = _account_bound(built)
    assert kept[-1, 1] > DETECTION * bound
    _run(_simulation(case, "numpy_ref", planes=PLANES), part, resume=True)
    _run(_simulation(case, "numpy_ref", planes=PLANES), whole)
    assert np.array_equal(_read(part, "z"), _read(whole, "z"))
    # The planes native wrote are kept as they were.
    assert np.array_equal(_read(part, "stats/absorbed_energy")[:2], kept)
    resumed = _read(part, "stats/absorbed_energy")
    unbroken = _read(whole, "stats/absorbed_energy")
    assert float(np.max(np.abs(resumed - unbroken))) <= bound
    steps = len(rows.reference_states(built).steps)
    field_bound = crystal_rows.field_bound(steps, built)
    ours, theirs = _read(part, "field")[-1], _read(whole, "field")[-1]
    assert float(np.max(np.abs(ours - theirs))) <= field_bound * float(
        np.max(np.abs(theirs))
    )


@pytest.mark.medium
def test_a_resumed_native_run_with_the_account_is_refused_by_name(tmp_path: Path):
    """Native restores no account: a file native wrote, resumed with
    ``backend='native'``, is refused before any step, naming ``absorbed_energy``,
    the resume and the backend that continues it; the file keeps its planes.

    Medium: a driver run of the 64-column line."""
    case = _case(SPLIT)
    part = tmp_path / "part.h5"
    _interrupted(case, part)
    before = _read(part, "z")
    with pytest.raises(BackendError) as refused:
        _run(_simulation(case, "native", planes=PLANES), part, resume=True)
    text = str(refused.value)
    for word in ("absorbed_energy", "resume", "backend='numpy_ref'"):
        assert word in text, text
    assert np.array_equal(_read(part, "z"), before)


@pytest.mark.medium
def test_an_unnamed_default_run_resumed_is_refused_by_name_with_the_backend_that_resumes_it(  # noqa: E501 - the test's name states its claim
    tmp_path: Path,
):
    """The default statistics hold ``absorbed_energy``, and native restores no account:
    a run with the backend left at ``"auto"`` and the default statistics, stopped
    after its first plane and resumed as it was built, is refused before any step,
    naming ``absorbed_energy``, the resume and ``backend='numpy_ref'``, never resumed
    on the reference unasked; the file is untouched, byte for byte. Resumed with
    ``backend='numpy_ref'`` named, the same file continues to the end.

    Medium: two driver runs of the 64-column line."""
    case = _case(SPLIT)
    assert "absorbed_energy" in default_spec("crystal").names
    part = tmp_path / "part.h5"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        with pytest.raises(CrashError):
            _unnamed(case, planes=PLANES).run(part, progress=Interrupt(1))
    before = _read(part, "z")
    assert before.tolist() == [0.0, PLANES[0]]
    assert _file_execution(part)["absorbed_energy"]["interpolated"] is False
    written = part.read_bytes()
    with pytest.raises(BackendError) as refused:
        _run(_unnamed(case, planes=PLANES), part, resume=True)
    text = str(refused.value)
    for word in ("absorbed_energy", "resume", "backend='numpy_ref'"):
        assert word in text, text
    # The file is untouched: its size and its bytes.
    assert part.stat().st_size == len(written)
    assert part.read_bytes() == written
    _run(_unnamed(case, "numpy_ref", planes=PLANES), part, resume=True)
    assert _read(part, "z").tolist() == [0.0, *PLANES]


def _beam_run(
    space: Any,
    *,
    backend: str = "numpy_ref",
    level: float | None = None,
    **keywords: Any,
) -> Any:
    """A 30 fs pulse at ``WAVELENGTH`` on the ordinary branch, as a beam of 60 um
    waist off the plane wave, through ``Simulation.from_crystal`` with the driver's
    default boundaries unless `keywords` name one: a stated tolerance, eight uniform
    steps, the launch budget 1e-6 and the energy 1 J/m^2 or 1 mJ/m (test values)."""
    plane_wave = isinstance(space, PlaneWaveGrid)
    pulse = GaussianPulse(
        wavelength=WAVELENGTH, fwhm=30e-15, energy=1.0 if plane_wave else 1e-3
    )
    step = LENGTH / 8
    settings = SimulationSettings(
        backend=backend,
        controller=PIController(rtol=1e-6, atol=0.0),
        n_save=2,
        schedule=FixedSchedule.uniform(0.0, LENGTH, step),
        dz_init=step,
        dz_max=step,
    )
    return Simulation.from_crystal(
        GRID,
        space,
        MEDIUM,
        ORIENTATION,
        CrystalLaunch.ordinary(pulse if plane_wave else SpatialPulse(pulse, 60e-6)),
        thresholds=TEST_THRESHOLDS,
        settings=settings,
        mask_warning=level,
        launch_budget=1e-6,
        **keywords,
    )


def _with_temporal(scheme: str) -> Callable[[], Any]:
    def build() -> Any:
        simulation = make_crystal_simulation(rows.fine_cartesian())
        assert isinstance(simulation.grid, FieldGrid)
        simulation.settings = dataclasses.replace(
            simulation.settings,
            absorber=temporal_absorber(simulation.grid),
            absorber_scheme=scheme,
        )
        return simulation

    return build


_LINE_VARIANT = dataclasses.replace(
    crystal_rows.variant("line", "chi2+kerr"), fine_line=True
)

DRIVER_BUILT: dict[str, Callable[[], Any]] = {
    "plane_wave": lambda: make_crystal_simulation(
        crystal_rows.variant("plane_wave", "chi2+kerr")
    ),
    "plane_wave temporal nonlinear": lambda: make_crystal_simulation(
        crystal_rows.temporal_variant("plane_wave", scheme="nonlinear")
    ),
    "plane_wave temporal split_step": lambda: make_crystal_simulation(
        crystal_rows.temporal_variant("plane_wave", scheme="split_step")
    ),
    "plane_wave driver defaults": lambda: _beam_run(PlaneWaveGrid()),
    "line": lambda: make_crystal_simulation(_LINE_VARIANT),
    "line temporal nonlinear": lambda: make_crystal_simulation(
        crystal_rows.temporal_variant("line", scheme="nonlinear", fine_line=True)
    ),
    "line temporal split_step": lambda: make_crystal_simulation(
        crystal_rows.temporal_variant("line", scheme="split_step", fine_line=True)
    ),
    "line driver defaults": lambda: _beam_run(FINE_LINE),
    "line node collar": lambda: _beam_run(
        LineGrid(300e-6, 64, collar_fraction=1.1), spatial_absorber=SpatialAbsorber()
    ),
    "cartesian": lambda: make_crystal_simulation(rows.fine_cartesian()),
    "cartesian temporal nonlinear": _with_temporal("nonlinear"),
    "cartesian temporal split_step": _with_temporal("split_step"),
}
"""Each kind, absorber and scheme a driver builds: ``make_crystal_simulation``'s
variants (no absorber, the temporal absorber under each scheme; the 37 x 42 plane
given it through its settings), the driver's own defaults, and a node collar."""


@pytest.mark.parametrize("which", DRIVER_BUILT)
def test_every_driver_built_variant_constructs_and_takes_a_step_unnamed(which: str):
    """Each run the driver builds, given the backend left at ``"auto"`` and the
    default statistics, is admitted at construction and runs on native to its end:
    no check of native's refuses a problem the driver built and admitted, so no
    default run fails at its start or in its march for a reason the driver did not
    name first."""
    simulation = DRIVER_BUILT[which]()
    simulation.settings = dataclasses.replace(
        simulation.settings, backend="auto", stats=None
    )
    assert simulation.settings.backend == "native"
    assert not simulation.settings.backend_named
    handler = _run(simulation)
    assert handler.metadata.backend.name == "native"
    assert int(np.count_nonzero(handler["step_history/accepted"])) >= 1
    assert set(handler.stat_names) == set(default_spec("crystal").names)


# -- every statistic on an adaptive march ------------------------------------------


ADAPTIVE_ROW = "crystal line collar + temporal split statistics"
"""The row the adaptive march is built on: the node collar in-stage, the temporal
absorber split after each step and the split's boundary monitor, on the line."""


def _statistics_row(row_id: str) -> Row:
    return next(row for row in rows.statistics_rows() if row.id == row_id)


def _adaptive_steps(
    backend_class: type, built: Built, request: Any, level: float
) -> tuple[np.ndarray, list[str]]:
    """The run's accepted flags, one per attempt, and the statistics of its last
    plane, the warning level bound after the ladder's binding."""
    backend = parity_ladder._backend(backend_class, built, request)  # pyright: ignore[reportPrivateUsage]
    backend.bind_crystal_statistics(mask_warning=level)
    record: dict[str, object] = {}
    result = run(backend, built.problem, request, monitor=record, owns=True)
    assert record, "the run bound no monitor"
    last = result.observations[-1]
    assert last.z == LENGTH
    return np.asarray(result.joined[0].accepted, dtype=bool), sorted(last.stats)


@pytest.mark.medium
def test_all_twenty_statistics_and_a_level_take_the_reference_s_adaptive_steps(
    caplog, record_property
):
    """Every statistic of the route and a warning level on one adaptive march: native
    accepts and rejects as many trials as the reference.

    The line collar + temporal split row asking for every name of
    ``CRYSTAL_STATISTICS`` (its windows and regions kept), its monitor bound, no
    schedule and a first proposal of the crystal's length, a level bound on both
    backends (:data:`~backends.crystal_cases.MASK_LEVEL`, far above this line's share
    off the mask, so the mask diagnostic runs at every plane for the warning and is
    silent). Premise on the reference: a trial was rejected. Native: the same count
    of accepted trials and of rejected ones, the same decision at each trial, and
    every name at the last plane. A
    statistic native's march evaluated otherwise than its admission said, or one whose
    evaluation disturbed the state the controller reads, would change a decision.

    Medium: two adaptive runs of the 64-column line with every statistic (seconds)."""
    built = rows.cut(
        _statistics_row(ADAPTIVE_ROW), stats=tuple(sorted(CRYSTAL_STATISTICS))
    ).build()
    stepper = dataclasses.replace(
        built.run_request.stepper, schedule=None, dz_init=LENGTH, dz_max=LENGTH
    )
    stats = built.run_request.observation.stats
    monitor = built.run_request.boundary.monitor
    assert monitor is not None
    assert set(stats.names) == CRYSTAL_STATISTICS
    adaptive = describe_run(stepper, stats=stats, monitor=monitor)
    validate_run(built.problem, adaptive)
    with caplog.at_level(logging.WARNING, logger=WARNINGS):
        theirs, their_names = _adaptive_steps(
            NumpyRefBackend, built, adaptive, MASK_LEVEL
        )
        ours, our_names = _adaptive_steps(NativeBackend, built, adaptive, MASK_LEVEL)
    assert [record for record in caplog.records if record.name == WARNINGS] == []
    rejected = int(np.count_nonzero(~theirs))
    record_property("accepted", int(np.count_nonzero(theirs)))
    record_property("rejected", rejected)
    assert rejected >= 1
    assert int(np.count_nonzero(ours)) == int(np.count_nonzero(theirs))
    assert int(np.count_nonzero(~ours)) == rejected
    # Each trial's decision, in order, not the counts alone.
    assert np.array_equal(ours, theirs)
    assert our_names == their_names == sorted(CRYSTAL_STATISTICS)


TOGETHER_ROWS = (
    ADAPTIVE_ROW,
    "crystal cartesian 9x12 statistics",
    "crystal line driver statistics",
)
"""The rows all twenty statistics are compared on together: the line with the collar,
the split, its monitor and the account, the 9 x 12 plane (two axes), and the line the
driver builds, whose ``run`` and ``last_plane`` rungs take the twenty through the
driver."""


@pytest.mark.medium
@pytest.mark.parametrize("row_id", TOGETHER_ROWS)
def test_all_twenty_statistics_together_are_the_reference_s_on_native(
    row_id: str, record_property
):
    """``parity_ladder.check`` of native on a statistics row cut to every name of
    ``CRYSTAL_STATISTICS`` on its fixed schedule, at each of its rungs: every
    statistic within its own bound (``crystal_remaining_rows.remaining_rule``, which
    keeps ``statistic_rule`` for the eleven earlier names), the fields within theirs.

    Each statistic is compared alone or beside its own set on the registered rows;
    here all twenty share one plane's scratch on native (the node partials, the
    monitor's rows, the mask sums' transforms), so a statistic that left scratch
    another reads would move a value only here.

    Medium: the 64-column lines or the 9 x 12 plane on both backends with every
    statistic (measured 1.6 to 2.9 s a row on a laptop)."""
    row = _statistics_row(row_id)
    cut = rows.cut(row, stats=tuple(sorted(CRYSTAL_STATISTICS)), rungs=tuple(row.rungs))
    together = dataclasses.replace(
        cut,
        build=functools.partial(remaining.named, cut.build, cut.id),
        every_statistic=remaining.remaining_rule,
    )
    case = rows.case_of(row)
    if row_id == ADAPTIVE_ROW:
        assert case.monitor and "absorbed_energy" in case.stats
    readings = parity_ladder.check(NativeBackend, together)
    compared = {reading.rung for reading in readings}
    for rung in together.rungs:
        assert {f"{rung} {name}" for name in CRYSTAL_STATISTICS} <= compared
    worst = max(
        (reading for reading in readings if reading.rung.count(" ")),
        key=lambda reading: reading.measured / reading.bound,
    )
    record_property("worst", f"{worst.rung} {worst.measured / worst.bound:.3e}")


# -- the metadata ------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["plane_wave", "line", "cartesian"])
def test_the_metadata_names_the_transform_provider_it_used(kind: CrystalKind):
    """On a grid with columns the crystal route's transverse transforms are Kokkos-FFT
    plans over the build's host FFT (``fft_backend``), which the synthesis and
    projection keys name; the plane wave's one node takes none, and neither key is
    reported there."""
    problem, request = make_crystal_problem(kind)
    native = NativeBackend(problem, request)
    try:
        metadata = native.metadata()
    finally:
        native.close()
    assert metadata["fft_backend"] == _build_facts().info["fft_backend"]
    providers = ("synthesis_provider", "projection_provider")
    if kind == "plane_wave":
        assert not set(providers) & set(metadata)
    else:
        assert {key: metadata[key] for key in providers} == dict.fromkeys(
            providers, "kokkos-fft"
        )
        assert {key: metadata[key] for key in rows.NATIVE_METADATA} == (
            rows.NATIVE_METADATA
        )


@pytest.mark.gpu
def test_a_device_build_refuses_the_route_for_a_user():
    """A device build refuses the crystal route by name, in the user's terms, before
    anything is allocated; a CPU build runs it (every other test here)."""
    if not _on_device():
        pytest.skip("the installed solprop-native build has no accelerator backend")
    with pytest.raises(BackendError, match="does not run a device build"):
        _run(_simulation(_case(LINE), "native"))


def test_a_device_build_s_refusal_names_the_remedies_a_user_can_take(monkeypatch):
    """Any build taken for a device build (its device test answering so): a run
    through the driver stops at its start with the refusal, which names the remedies
    a user with that build alone can take: a CPU build of solprop-native, or
    ``backend='numpy_ref'``, which then runs the same simulation."""
    native_backend = pytest.importorskip("solprop_native.backend")
    monkeypatch.setattr(native_backend, "_on_device", lambda: True)
    simulation = _simulation(_case(LINE), "native")
    with pytest.raises(BackendError, match="does not run a device build") as error:
        _run(simulation)
    flat = " ".join(str(error.value).split())
    assert "a CPU build of solprop-native" in flat
    assert "backend='numpy_ref'" in flat
    simulation.settings = dataclasses.replace(simulation.settings, backend="numpy_ref")
    # The launch plane and the one saved plane, at the crystal's end.
    assert _run(simulation).n_saved == 2


def test_a_device_build_s_refusal_names_numpy_ref_for_an_unnamed_backend(monkeypatch):
    """Any build taken for a device build (its device test answering so, and the
    registry's): a default run with the backend left at ``"auto"`` is admitted at
    construction, as the device's memory check counts it, and stops at its start
    with native's refusal, which names ``backend='numpy_ref'`` whether or not the
    backend was named; the copy given it runs."""
    native_backend = pytest.importorskip("solprop_native.backend")
    monkeypatch.setattr(native_backend, "_on_device", lambda: True)
    monkeypatch.setattr(
        "solprop.driver.routes.crystal._device_build", lambda name: name == "native"
    )
    _assert_device_refusal(_unnamed(_case(LINE)))


@pytest.mark.gpu
def test_a_device_build_refuses_an_unnamed_backend_by_name():
    """On a device build, a default run with the backend left at ``"auto"`` stops at
    its start with the refusal naming ``backend='numpy_ref'``; the copy given it
    runs."""
    if not _on_device():
        pytest.skip("the installed solprop-native build has no accelerator backend")
    _assert_device_refusal(_unnamed(_case(LINE)))


def _assert_device_refusal(simulation: Any) -> None:
    assert simulation.settings.backend == "native"
    assert not simulation.settings.backend_named
    with pytest.raises(BackendError, match="does not run a device build") as error:
        _run(simulation)
    flat = " ".join(str(error.value).split())
    assert "a CPU build of solprop-native" in flat
    assert "backend='numpy_ref'" in flat
    simulation.settings = dataclasses.replace(simulation.settings, backend="numpy_ref")
    assert _run(simulation).n_saved == 2


# -- the warning level, bound before the statistics ---------------------------------


def _line_request(names: tuple[str, ...] = ("energy",)) -> tuple[Any, Any]:
    problem, request = make_crystal_problem("line")
    return problem, request.for_run(stats=StatsSpec(names=names))


@pytest.mark.parametrize("backend_class", [NumpyRefBackend, NativeBackend])
def test_crystal_statistics_are_refused_until_a_warning_level_is_bound(
    backend_class: type,
):
    """As the reference: a run of a backend built directly whose crystal statistics
    were not bound (``bind_crystal_statistics``) is refused by name before a plane is
    delivered; bound, the same run runs; a run's session forgets the binding at its
    close, so the next run is refused again. A run that asks for no statistic needs
    no level."""
    problem, request = _line_request()
    backend = backend_class(problem, request, grid=GRID)
    try:
        with pytest.raises(BackendError) as refused:
            run(backend, problem, request)
        text = str(refused.value)
        assert "['energy']" in text and "bind_crystal_statistics" in text, text
        assert "SEP 8 Appendix E sets no value" in text
        backend.bind_crystal_statistics(mask_warning=None)
        result = run(backend, problem, request)
        assert len(result.observations) >= 2
        with pytest.raises(BackendError, match="bind_crystal_statistics"):
            run(backend, problem, request)
        quiet = request.for_run(stats=StatsSpec())
        assert len(run(backend, problem, quiet).observations) >= 2
    finally:
        backend.close()


@pytest.mark.parametrize("level", [0, 0.0, -1.0, math.nan, math.inf, True], ids=repr)
def test_an_invalid_warning_level_is_refused_as_the_reference_refuses_it(level: Any):
    """A level that is not finite and positive (or ``None``) is refused as invalid, in
    the reference's words, before native's own refusal of a stated level."""
    problem, request = _line_request()
    texts = []
    for backend_class in (NumpyRefBackend, NativeBackend):
        backend = backend_class(problem, request, grid=GRID)
        try:
            with pytest.raises(BackendError) as refused:
                backend.bind_crystal_statistics(mask_warning=level)
        finally:
            backend.close()
        texts.append(str(refused.value))
    assert texts[0] == texts[1]
    assert "must be finite and positive" in texts[1]
