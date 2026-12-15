# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's parity rows on a device build of native (SEP 8 V-P2, note 2).

The catalogue's crystal rows (``backends/crystal_rows.py`` and the families after
it), rung by rung against
``numpy_ref`` through ``parity_ladder.check``, as ``test_parity_catalogue.py`` runs them
on a CPU build, with the same bounds: :func:`backends.crystal_rows.field_bound` goes
through ``bounds.ladder_bound``, which on a device build takes the larger of the CPU
budget and the predeclared device envelope (``bounds.fft_bound`` per evaluation). A
device build refuses the crystal route by name until V-P2 has passed on a device
(SEP 8 section 6.9); this module lifts that refusal through the backend's private
switch (:func:`lift_the_device_refusal`, the one place a test does), for its own
tests and the device memory tests only.

The rows are every crystal row of the catalogue: those without an absorber and the
absorber rows (the node collar and the temporal absorber in-stage, the temporal
absorber split after each step, on the plane wave, the line and the plane), and the
statistics rows (``backends/crystal_statistics_rows.py``: every whole-plane statistic,
the analytic flux and the absorbed-energy account at the launch and after the steps,
and through the driver, with its boundary monitor, the complete run and its last
plane), and the remaining statistics rows (``backends/crystal_remaining_rows.py``:
the time-domain peaks, the real-space statistics and the mask diagnostic on the line,
the 9 x 12 and 37 x 42 planes and the plane wave, through the driver and under the
split with its monitor, and ``mask_shares`` on the off-mask line), and the
low-storage rows (``backends/crystal_low_storage_rows.py``: each at every rung under
``"auto"``, which a device build resolves to forming the flows in the fold, the driver
and off-mask twins among them, and each again under ``"tabulate"``, which holds the
flow table a device builds with its scalar kernel, and under ``"recompute"``). The
line's and the
plane's rows state their node chunk (seven, or eleven on the 37 x 42 plane, leaving a
remainder); four more rows run with the chunk left automatic, the 9 x 12 plane with
both terms and with the split, the line's split statistics row through the driver
(64 columns, every statistic, the account and the monitor) and its remaining
statistics row (every remaining statistic, the monitor), which a device build plans
through ``solprop_native._device.device_node_chunk``, as native's metadata must say
(the plane wave has one node, so its rows' automatic chunk is that node). The fixture
asserts that the build is a device one and sees a device.

The control rows (``capability_routes.control_rows``) run too, each premise evaluated
at the device's bound: each resumed row continued on the device from the reference's
saved field and account record, and on each weighted row the error norm of one attempt
from the entrance, reduced on the device (the adaptive march itself is compared on a
CPU build: at the device's envelope its premises fail, and two correct builds may take
different decisions). A row whose premise does not hold at the device's bound is not
run here and says why (:data:`DEVICE_EXCLUDED`). The set of rows run here is the
catalogue's crystal rows and control rows less exactly those
(``test_the_device_rows_are_the_catalogue_s_crystal_rows``), the automatic-chunk rows
beside them.

Beside the rows: the monitor's whole record on the rows that bind one, the crystal
rows of the memory ledger, the statistics', the monitor's, the time-domain and the
real-space rows among them, a per-bin statistic evaluated twice on one state, which a
reduction that races (one that loses or doubles a contribution) moves past the sum's
rounding, and the remaining statistics' rows and sums read twice through the test
seams, held to the same rounding (no comparison requires equal bits); the low-storage
table built on the device under ``"tabulate"``, twice on a schedule of two runs, and
none under ``"auto"``; and a controller's weights under the low-storage march through
the driver, which change the device's run by no more than two runs of it may differ
by, the row's own rounding bound (two device runs are never compared to the bit).

Every rung's residual, bound and ratio is printed as it is measured, and each is a
property of the test's report; each row then prints and records its worst ratio to its
bound (``worst ratio``), as each test beside the rows records its own. ``poe test-gpu``
runs with ``-rs``, which hides a passing test's output: a qualification run keeps the
record with ``-rP`` (the captured output of the passing tests) or ``--junitxml`` (the
properties). A failing rung's numbers are in its failure too.
"""

import dataclasses
import warnings
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import pytest

import capability_routes
import parity_ladder
from backends import crystal_control_rows as control
from backends import crystal_low_storage_rows as low_storage
from backends import crystal_remaining_rows as remaining
from backends import crystal_rows
from backends import crystal_statistics_rows as statistics_rows
from backends.crystal_cases import LENGTH, CrystalVariant, make_crystal_simulation
from backends.test_native_crystal_monitor import (
    _assert_records_agree,  # pyright: ignore[reportPrivateUsage]
)
from backends.test_native_crystal_stage import (
    LEDGER_CASES,
    _row,  # pyright: ignore[reportPrivateUsage]
    native_crystal_rows,
)
from bounds import device_backend, gamma
from parity_ladder import Built, Reading, Row
from sessions.runs import launch_statistics, load_native, pin_plans, run
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.monitor import BoundaryWarning
from solprop.stats import StatsSpec
from solprop.stepper import PIController
from solprop.stepper.low_storage import LowStorageRungeKutta

pytestmark = pytest.mark.gpu

solprop_native = pytest.importorskip("solprop_native")
native_backend = pytest.importorskip("solprop_native.backend")
native_statistics = pytest.importorskip("solprop_native._statistics")
from solprop_native._core import (  # noqa: E402  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    _testing,
)


def _automatic_built(
    build: Callable[[CrystalVariant], Built], case: CrystalVariant
) -> Built:
    """Return the row's build with its node chunk left to the backend's plan."""
    return dataclasses.replace(build(case), options=None)


AUTOMATIC_TWINS = (
    "crystal cartesian 9x12 chi2+kerr n_to/n_t 4",
    "crystal cartesian 9x12 temporal split",
    "crystal line temporal split statistics",
    "crystal line temporal split remaining statistics",
)
"""The rows run again with the chunk left automatic: both terms, the split, the
split's statistics, account and monitor through the driver, and its remaining
statistics."""


def catalogue_rows() -> tuple[Row, ...]:
    """Return the catalogue's crystal rows: the field rows, the statistics rows, the
    remaining statistics rows and the low-storage rows under each propagator mode."""
    return (
        *crystal_rows.rows(),
        *statistics_rows.statistics_rows(),
        *remaining.remaining_rows(),
        *low_storage.catalogue_rows(),
    )


def device_control_rows() -> tuple[Any, ...]:
    """Return the control rows run here: the weighted rows, then the resumed rows,
    each but those :data:`DEVICE_EXCLUDED` names."""
    return tuple(
        row
        for row in (*control.weighted_rows(), *control.resumed_rows())
        if capability_routes.control_id(row) not in DEVICE_EXCLUDED
    )


DEVICE_EXCLUDED: dict[str, str] = {
    "crystal cutoff line temporal split resumed": (
        "at the device's rounding envelope the split's mask removal at the resume "
        "plane is 47 account bounds, under the 100 the premise asks, so the account's "
        "comparison would detect nothing; the record's restore is host code, which the "
        "row holds on a CPU build"
    ),
    "crystal cutoff cartesian temporal split resumed": (
        "at the device's rounding envelope the split's mask removal at the resume "
        "plane is 32 account bounds, under the 100 the premise asks, so the account's "
        "comparison would detect nothing; the record's restore is host code, which the "
        "row holds on a CPU build"
    ),
    "crystal line temporal in-stage weighted": (
        "at the device's rounding envelope the first attempt's weighted norm is 1.0 "
        "times the two norms' bounds from the unweighted controller's, under the 10 "
        "the premise asks, so dropped weights would pass; the adaptive march's "
        "premises fail there too, and the march is compared on a CPU build"
    ),
    "crystal line temporal split weighted account": (
        "at the device's rounding envelope the first attempt's weighted norm is 0.13 "
        "times the two norms' bounds from the uniform controller's, under the 10 the "
        "premise asks, so uniform weights would pass; the adaptive march's premises "
        "fail there too, and the march is compared on a CPU build"
    ),
}
"""Crystal rows a device build does not run, by id, each with its reason: the premise
a row's comparison needs, evaluated at the device's bound (``bounds.ladder_bound``'s
envelope), does not hold there. Every catalogue row runs; of the control rows, two
resumed and two weighted rows do not."""


def _variant_build(
    row: Row,
) -> tuple[Callable[[CrystalVariant], Built], CrystalVariant]:
    """Return the function a crystal row builds its variant with, and the variant:
    under the remaining rows' naming wrapper (``crystal_remaining_rows.named``) where
    the row has one."""
    build = row.build
    assert isinstance(build, partial)
    if build.func is remaining.named:
        inner = build.args[0]
        assert isinstance(inner, partial)
        case = inner.args[0]
        assert isinstance(case, CrystalVariant)
        return inner.func, case
    return build.func, statistics_rows.case_of(row)


def automatic_row(twin_id: str) -> Row:
    """Return the catalogue's row `twin_id` with its node chunk left automatic.

    Its premises are its chunked twin's on the same problem (the explicit chunk put
    back for the check of them), and the chunk is left automatic; native must report
    that it planned the chunk by the device's rule (``node_chunk_rule``), beside the
    twin's own metadata.
    """
    twin = next(row for row in catalogue_rows() if row.id == twin_id)
    function, case = _variant_build(twin)
    premises = twin.expect[""]
    assert callable(premises)

    def holds(built: Built) -> bool:
        # The twin's own chunk, put back (the variant's assembly is cached).
        chunked = dataclasses.replace(built, options=function(case).options)
        return built.options is None and bool(premises(chunked))

    holds.__name__ = "the case's premises hold, its chunk automatic"
    row_id = f"{twin.id} automatic chunk"
    automatic = partial(_automatic_built, function, case)
    named = isinstance(twin.build, partial) and twin.build.func is remaining.named
    return dataclasses.replace(
        twin,
        id=row_id,
        build=partial(remaining.named, automatic, row_id) if named else automatic,
        expect={"": holds},
        metadata={**twin.metadata, "node_chunk_rule": "device"},
    )


def device_rows() -> tuple[Row, ...]:
    """Return the catalogue's crystal rows and the automatic-chunk rows."""
    return (*catalogue_rows(), *(automatic_row(twin) for twin in AUTOMATIC_TWINS))


def lift_the_device_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lift the backend's refusal of the crystal route on a device build, for a test.

    The one place a test lifts it (here and in ``test_native_crystal_memory.py``):
    the backend's private switch, set for the test alone.
    """
    monkeypatch.setattr(native_backend, "_CRYSTAL_ON_DEVICE", True)


@pytest.fixture
def crystal_on_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip without a device build; on one, lift the backend's refusal of the route."""
    if device_backend("native") == "none":
        pytest.skip("the installed solprop-native build has no accelerator backend")
    # A device build that sees a device, so that what passes ran there.
    info = solprop_native.build_info()
    assert info.device_backend in {"cuda", "hip"}
    assert info.execution_space in {"Cuda", "HIP"}
    assert info.device_count >= 1
    lift_the_device_refusal(monkeypatch)


def _printed(row_id: str, record_property):
    """Return a :class:`parity_ladder.Reading` maker that prints and records each."""

    def make(rung: str, measured: float, bound: float, guard=None) -> Reading:
        guarded = "unguarded" if guard is None else f"guard {guard:.3g} bounds"
        print(  # noqa: T201 - the device's record
            f"{row_id} | {rung}: residual {measured:.3e}, bound {bound:.3e}, "
            f"ratio {measured / bound:.3e}, {guarded}"
        )
        record_property(rung, {"residual": measured, "bound": bound, "guard": guard})
        return Reading(rung, measured, bound, guard)

    return make


@pytest.mark.parametrize("row", [pytest.param(row, id=row.id) for row in device_rows()])
def test_every_rung_agrees_with_the_reference_on_a_device(
    row: Row,
    crystal_on_device: None,
    monkeypatch: pytest.MonkeyPatch,
    record_property,
) -> None:
    del crystal_on_device
    info = solprop_native.build_info()
    built = row.build()
    backend = solprop_native.NativeBackend(
        built.problem, built.run_request, grid=built.grid, options=built.options
    )
    try:
        metadata = backend.metadata()
    finally:
        backend.close()
    print(  # noqa: T201 - the device's record
        f"{row.id} | build {info.device_backend} {info.device_arch}, node chunk "
        f"{metadata['node_chunk']} ({metadata['node_chunk_rule']} rule)"
    )
    # Each rung's reading printed as the check makes it, so that a rung that passes
    # beside one that fails is in the log too.
    monkeypatch.setattr(parity_ladder, "Reading", _printed(row.id, record_property))
    readings = parity_ladder.check(solprop_native.NativeBackend, row)
    worst = max(readings, key=lambda reading: reading.measured / reading.bound)
    print(  # noqa: T201 - the device's record
        f"{row.id} | worst ratio {worst.measured / worst.bound:.3e} ({worst.rung})"
    )
    record_property("worst ratio", worst.measured / worst.bound)
    # Every rung read: its field, or on a statistics row its statistics
    # ("<rung> <statistic>"), where the launch's statistics may all be zeros held by
    # their absolute rule alone.
    assert {reading.rung.split(" ")[0] for reading in readings} == set(row.rungs)


def test_the_device_rows_are_the_catalogue_s_crystal_rows() -> None:
    """The rows this module runs on a device are every crystal row of the catalogue
    and every control row (``capability_routes.crystal_row_ids``), by id, but exactly
    those :data:`DEVICE_EXCLUDED` names, each with its reason, and none of its own but
    the automatic-chunk rows, each the twin of a catalogue row. Needs no device: it
    compares sets."""
    rows = {row.id for row in catalogue_rows()}
    controls = {capability_routes.control_id(row) for row in device_control_rows()}
    excluded = set(DEVICE_EXCLUDED)
    assert all(DEVICE_EXCLUDED.values())
    assert len(rows) == len(catalogue_rows())
    assert not rows & controls
    assert not (rows | controls) & excluded
    assert excluded <= capability_routes.crystal_row_ids()
    assert rows | controls == capability_routes.crystal_row_ids() - excluded
    automatic = {row.id for row in device_rows()} - rows
    assert automatic == {f"{twin} automatic chunk" for twin in AUTOMATIC_TWINS}
    assert set(AUTOMATIC_TWINS) <= rows


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(row, id=capability_routes.control_id(row))
        for row in device_control_rows()
        if isinstance(row, control.WeightedRow)
    ],
)
def test_the_weighted_norm_of_a_first_attempt_is_the_reference_s_on_a_device(
    row: control.WeightedRow, crystal_on_device: None, record_property
) -> None:
    """Each weighted row's error norm of one attempt from the entrance over its first
    step, reduced on the device, is the reference's within the norm's bound at the
    device's envelope (``crystal_control_rows.check_first_norm``), premised on its
    distance from the unweighted and the uniform controller's norms of the attempt.
    No decision of the controller is compared: at the device's envelope the adaptive
    march's premises do not hold, and two correct builds may decide differently."""
    del crystal_on_device
    ratio = control.check_first_norm(row, solprop_native.NativeBackend, record_property)
    print(f"{capability_routes.control_id(row)} | worst ratio {ratio:.3e}")  # noqa: T201


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(row, id=capability_routes.control_id(row))
        for row in device_control_rows()
        if isinstance(row, control.ResumedRow)
    ],
)
def test_every_resumed_row_continues_the_reference_s_run_on_a_device(
    row: control.ResumedRow, crystal_on_device: None, record_property
) -> None:
    """Each resumed row, under the embedded pair or the low-storage march: the field
    and the account record the reference saved at the resume plane, resumed on the
    device, continue the reference's unbroken run within the row's bounds
    (``crystal_control_rows.check_resumed``: the field at the steps' bound, the
    account's energies and start powers at theirs), its worst ratio ``worst ratio``."""
    del crystal_on_device
    ratios = control.check_resumed(row, solprop_native.NativeBackend, record_property)
    print(  # noqa: T201 - the device's record
        f"{capability_routes.control_id(row)} | worst ratio {max(ratios.values()):.3e}"
    )


# -- the low-storage march's flows on the device ---------------------------------------

TWO_RUNS = "crystal low-storage line n_to/n_t 2 chi2+kerr two runs"
"""The low-storage row on a schedule of two runs (``h``, then ``h / 2``)."""


def _low_storage_row(row_id: str) -> Row:
    return next(row for row in low_storage.native_rows() if row.id == row_id)


@pytest.mark.parametrize(
    ("mode", "builds"), [("tabulate", 2), ("auto", 0)], ids=["tabulate", "auto"]
)
def test_the_low_storage_table_is_built_on_a_device_under_tabulate_alone(
    mode: str, builds: int, crystal_on_device: None, record_property
) -> None:
    """On the schedule of two runs, on the device: under ``"tabulate"`` the scalar
    table kernel builds the flow table at the first step and again at the change of
    step, and the ledger holds it; under ``"auto"``, which a device resolves to
    forming the flows in the fold, no table is built or held. Either way the field
    after the schedule is the reference's within the row's ``steps`` bound, its
    ratio ``worst ratio``."""
    del crystal_on_device
    row = _low_storage_row(TWO_RUNS)
    case = low_storage.case_of(row)
    built = low_storage.low_storage_built(case, mode)
    request = parity_ladder.first_steps(built.run_request, len(case.step_lengths))
    native = parity_ladder._backend(solprop_native.NativeBackend, built, request)  # pyright: ignore[reportPrivateUsage]
    try:
        resolved = native.metadata()["propagator_mode"]
        held = native.memory_ledger().get("propagators", 0)
        result = run(native, built.problem, request)
        tables = _testing.crystal_low_storage_table_builds(native._workspace)  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()
    samples = built.problem.shape[0] * built.problem.shape[-1]
    assert resolved == ("tabulate" if mode == "tabulate" else "recompute")
    assert held == (32 * samples if mode == "tabulate" else 0)
    assert tables == builds
    ours = np.asarray(result.fields[-1])
    theirs = parity_ladder._field(parity_ladder.reference(built, "steps", row))  # pyright: ignore[reportPrivateUsage]
    ratio = parity_ladder.peak_departure(ours, theirs) / row.rungs["steps"](built)
    print(f"{TWO_RUNS} {mode} | table builds {tables}, ratio {ratio:.3e}")  # noqa: T201
    record_property("worst ratio", ratio)
    assert ratio < 1.0


def test_weights_under_the_low_storage_march_are_ignored_through_the_driver_on_a_device(
    crystal_on_device: None, record_property
) -> None:
    """``Simulation.from_crystal`` under ``LowStorageRungeKutta()`` on the line's
    driver row, on the device, with a controller's weights and without: the march
    takes no error norm, so the weighted run is the plain one within what two runs
    of it on the device may differ by, the row's own rounding bound at its steps
    (``low_storage_bound``, peak-normalised, plane by plane), never compared to the
    bit. Its ratio is ``worst ratio``. Premise: the weighted settings carry weights
    and still name the low-storage march."""
    del crystal_on_device
    row = _low_storage_row(low_storage.DRIVER_TWINS[0])
    case = low_storage.case_of_twin(row)
    planes = []
    for weighted in (False, True):
        simulation = make_crystal_simulation(case)
        settings = simulation.settings
        controller = settings.controller
        assert controller is not None
        changes: dict[str, object] = {
            "backend": "native",
            "integrator": LowStorageRungeKutta(),
        }
        if weighted:
            changes["controller"] = PIController(
                rtol=controller.rtol,
                atol=controller.atol,
                weights=np.linspace(0.1, 2.0, simulation.grid.n_omega),
            )
        simulation.settings = dataclasses.replace(settings, **changes)
        asked = simulation.settings.controller
        assert isinstance(simulation.settings.integrator, LowStorageRungeKutta)
        assert asked is not None and (asked.weights is not None) == weighted
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BoundaryWarning)
            output: Any = simulation.run(progress="none")
        assert dict(output.outcome.execution)["backend"] == "native"
        planes.append(np.asarray(output.fields("optics")))
    assert planes[0].shape == planes[1].shape
    assert planes[0].shape[0] >= 2
    bound = low_storage.low_storage_bound(len(case.step_lengths), row.build())
    departure = max(
        parity_ladder.peak_departure(weighted, plain)
        for weighted, plain in zip(planes[1], planes[0], strict=True)
    )
    ratio = departure / bound
    print(f"{row.id} | weights against none: ratio {ratio:.3e}")  # noqa: T201
    record_property("worst ratio", ratio)
    assert ratio < 1.0


@pytest.mark.parametrize(
    "row_id", [pytest.param(v, id=k) for k, v in LEDGER_CASES.items()]
)
def test_the_ledger_holds_the_absorber_s_allocations_on_a_device(
    row_id: str, crystal_on_device: None
) -> None:
    """The crystal rows of the ledger on a device, as on a CPU build but one row.

    The workspace holds a split factor of its own (``n_t``) on a device build, which
    its own split step reads and the route's does not: ``absorber_rates`` grows by
    8 n_t bytes under the split. The row plans' work rows and the transverse work
    area are the plans' device growth (``fft_plan_device_growth``), not a crystal
    row.
    """
    del crystal_on_device
    built = _row(row_id).build()
    backend = solprop_native.NativeBackend(
        built.problem, built.run_request, grid=built.grid, options=built.options
    )
    try:
        ledger = backend.memory_ledger()
        chunk = backend.metadata()["node_chunk"]
    finally:
        backend.close()
    assert isinstance(chunk, int)
    if built.problem.transform.geometry is None:
        assert chunk == 1
    else:
        assert chunk == crystal_rows.NODE_CHUNK
    expected = native_crystal_rows(built, chunk, device=True)
    print(  # noqa: T201 - the device's record
        f"{row_id} | crystal ledger {expected}, plan device growth "
        f"{ledger['fft_plan_device_growth']} B"
    )
    assert {name: ledger[name] for name in expected} == expected


# -- the statistics, the monitor and the account beside the rows -----------------------

MONITOR_ROWS = (
    "crystal line temporal split statistics",
    "crystal cartesian 9x12 temporal split statistics",
    "crystal line collar + temporal split statistics",
)
"""The statistics rows whose request binds a boundary monitor under the split."""


def _statistics_row(row_id: str) -> Row:
    return next(row for row in statistics_rows.statistics_rows() if row.id == row_id)


@pytest.mark.parametrize(
    "row_id", [pytest.param(name, id=name) for name in MONITOR_ROWS]
)
def test_the_monitor_s_record_is_the_reference_s_on_a_device(
    row_id: str, crystal_on_device: None
) -> None:
    """The whole record of each split row's monitor, a run on each backend: its counts
    and positions exactly, its shares within ``monitor_bound`` at the steps' field
    bound, which on a device build takes the device envelope
    (:func:`backends.test_native_crystal_monitor._assert_records_agree`)."""
    del crystal_on_device
    built = statistics_rows.cut(_statistics_row(row_id), stats=()).build()
    assert built.run_request.boundary.monitor is not None
    records: list[dict[str, object]] = []
    for backend_class in (NumpyRefBackend, solprop_native.NativeBackend):
        backend = parity_ladder._backend(backend_class, built)  # pyright: ignore[reportPrivateUsage]
        record: dict[str, object] = {}
        run(backend, built.problem, built.run_request, monitor=record, owns=True)
        records.append(record)
    print(  # noqa: T201 - the device's record
        f"{row_id} | monitor record: {records[1].get('steps')} steps, removed "
        f"{records[1].get('removed_fraction')} against "
        f"{records[0].get('removed_fraction')}"
    )
    reference, native = records
    _assert_records_agree(built, reference, native)


STATISTICS_LEDGER = (
    "crystal plane wave statistics n_to/n_t 4",
    "crystal line statistics",
    "crystal cartesian 9x12 statistics",
    "crystal line temporal split statistics",
)
"""The statistics rows whose ledger is checked: each grid kind, the driver's line."""


@pytest.mark.parametrize(
    "row_id", [pytest.param(name, id=name) for name in STATISTICS_LEDGER]
)
def test_the_statistics_and_monitor_rows_hold_their_bytes_on_a_device(
    row_id: str, crystal_on_device: None
) -> None:
    """Before any run, ``crystal_statistics`` holds the bin weights on the device and
    as given and the column weights on the device, ``8 (n_modes + 2 n_omega)`` bytes,
    and the whole-plane sums' views (the stored ``q`` and the column sums, ``(n_modes,
    2)`` each; the branch sums ``(2, n_omega)``; one region's row ``(n_omega)``), ``8
    (4 n_modes + 3 n_omega)`` bytes; ``crystal_monitor_rows`` the monitor's rows ``(2
    chunk, n_t)`` complex and its power ``(n_t)``, ``32 chunk n_t + 8 n_t`` bytes, at
    the node chunk native planned. The same on a CPU build: the views are device
    views there too."""
    del crystal_on_device
    built = _statistics_row(row_id).build()
    backend = solprop_native.NativeBackend(
        built.problem, built.run_request, grid=built.grid, options=built.options
    )
    try:
        ledger = backend.memory_ledger()
        chunk = backend.metadata()["node_chunk"]
    finally:
        backend.close()
    assert isinstance(chunk, int)
    n_modes, _, n_omega = built.problem.shape
    n_t = built.grid.n_t
    expected = {
        "crystal_statistics": 8 * (n_modes + 2 * n_omega)
        + 8 * (4 * n_modes + 3 * n_omega),
        "crystal_monitor_rows": 32 * chunk * n_t + 8 * n_t,
    }
    print(  # noqa: T201 - the device's record
        f"{row_id} | node chunk {chunk}, statistics and monitor rows {expected}"
    )
    assert {name: ledger[name] for name in expected} == expected


def _twice(row_id: str) -> tuple[Built, list[dict[str, np.ndarray]], list[np.ndarray]]:
    """Two per-bin statistics, two whole-plane sums and the monitor's ``P(t)``
    evaluated twice, on one native backend, on the reference's state at the end of the
    row's steps."""
    built = _statistics_row(row_id).build()
    state = statistics_rows.reference_states(built).steps[-1].finished
    asked = built.run_request.observation.stats
    stats = StatsSpec(
        names=("branch_spectrum", "region_spectrum", "energy", "energy_window"),
        energy_windows=asked.energy_windows,
        spectral_regions=asked.spectral_regions,
    )
    backend = parity_ladder._backend(solprop_native.NativeBackend, built)  # pyright: ignore[reportPrivateUsage]
    spectra: list[dict[str, np.ndarray]] = []
    powers: list[np.ndarray] = []
    try:
        for _ in range(2):
            # Each session's close forgets the warning level: bound again, as the
            # driver binds it before each run.
            backend.bind_crystal_statistics(mask_warning=None)
            spectra.append(
                launch_statistics(
                    backend, built.problem, built.run_request, field=state, stats=stats
                )
            )
        for _ in range(2):
            workspace = load_native(backend, state)
            powers.append(
                np.array(_testing.crystal_monitor_power(workspace)).reshape(-1)
            )
    finally:
        backend.close()
    return built, spectra, powers


TWICE = "crystal cartesian 9x12 statistics"
"""The row a statistic is evaluated twice on: 108 columns, both region boxes filled."""


def test_a_statistic_evaluated_twice_on_a_device_agrees_to_its_rounding(
    crystal_on_device: None,
) -> None:
    """``branch_spectrum``, ``region_spectrum``, ``energy``, ``energy_window`` and the
    monitor's ``P(t)``, evaluated twice on one state with the same plans: each element
    within twice the rounding of its own sum of non-negative terms, of the larger of
    the two: ``2 gamma(2 n_modes)`` for the per-bin outputs (a bin of a branch sums
    ``n_modes`` terms, a region's bin and ``P`` at one time sample at most
    ``2 n_modes``), ``2 gamma(2 n_modes n_omega)`` for the whole-plane sums, reduced
    across threads over every sample. A reduction whose order varies between launches
    stays inside; one that races, losing or doubling a term, moves an element by that
    term, far outside on every bin that holds light."""
    del crystal_on_device
    built, spectra, powers = _twice(TWICE)
    n_modes, n_omega = built.problem.shape[0], built.grid.n_omega
    per_bin = 2.0 * gamma(2 * n_modes)
    whole_plane = 2.0 * gamma(2 * n_modes * n_omega)
    worst = 0.0
    pairs = [
        (
            spectra[0][name],
            spectra[1][name],
            whole_plane if name in {"energy", "energy_window"} else per_bin,
        )
        for name in spectra[0]
    ]
    assert {"energy", "energy_window"} <= set(spectra[0])
    pairs.append((powers[0], powers[1], per_bin))
    for one, other, rounding in pairs:
        first, second = np.asarray(one, float), np.asarray(other, float)
        # Premise: the output holds light.
        assert first.max() > 0.0
        scale = np.maximum(np.abs(first), np.abs(second))
        assert np.all(np.abs(first - second) <= rounding * scale)
        held = scale > 0.0
        worst = max(
            worst, float(np.max(np.abs(first - second)[held] / scale[held])) / rounding
        )
    print(f"{TWICE} | evaluated twice: worst {worst:.3e} of the rounding")  # noqa: T201


# -- the remaining statistics beside the rows ------------------------------------------

REMAINING_LEDGER = (
    "crystal plane wave remaining statistics n_to/n_t 4",
    "crystal line driver remaining statistics",
    "crystal cartesian 9x12 remaining statistics",
)
"""The remaining statistics rows whose two ledger rows are checked: each grid kind."""


def _remaining_row(row_id: str) -> Row:
    return next(row for row in remaining.remaining_rows() if row.id == row_id)


@pytest.mark.parametrize(
    "row_id", [pytest.param(name, id=name) for name in REMAINING_LEDGER]
)
def test_the_time_domain_and_real_space_rows_hold_their_bytes_on_a_device(
    row_id: str, crystal_on_device: None
) -> None:
    """After a run asking for every remaining statistic, ``crystal_time_domain`` holds
    the power rows, ``8 (3 + 2 n_windows) n_t`` B, the windows' gates, ``n_windows
    n_omega`` B, and the device frequencies, ``8 n_omega`` B; ``crystal_real_space``
    the four on-axis rows, ``4 16 n_omega`` B, their power row, ``8 n_t`` B, the device
    on-axis weights, ``16 n_modes`` B, the fourth component volume, ``16 n_omega
    n_nodes`` B, and the intensity rows, ``8 chunk n_t`` B, at the node chunk native
    planned. The same on a CPU build: the views are device views there too."""
    del crystal_on_device
    built = _remaining_row(row_id).build()
    asked = built.run_request.observation.stats
    assert set(remaining.REMAINING) - set(remaining.WIDTHS) <= set(asked.names)
    backend = parity_ladder._backend(solprop_native.NativeBackend, built)  # pyright: ignore[reportPrivateUsage]
    try:
        run(backend, built.problem, built.run_request)
        ledger = backend.memory_ledger()
        chunk = backend.metadata()["node_chunk"]
    finally:
        backend.close()
    assert isinstance(chunk, int)
    n_modes, _, n_omega = built.problem.shape
    n_t = built.grid.n_t
    n_windows = len(np.asarray(asked.energy_windows).reshape(-1, 2))
    n_nodes = int(built.problem.transform.n_nodes)
    expected = {
        "crystal_time_domain": 8 * (3 + 2 * n_windows) * n_t
        + n_windows * n_omega
        + 8 * n_omega,
        "crystal_real_space": 4 * 16 * n_omega
        + 8 * n_t
        + 16 * n_modes
        + 16 * n_omega * n_nodes
        + 8 * chunk * n_t,
    }
    print(  # noqa: T201 - the device's record
        f"{row_id} | node chunk {chunk}, time-domain and real-space rows {expected}"
    )
    assert {name: ledger[name] for name in expected} == expected


TWICE_REMAINING = "crystal cartesian 9x12 remaining statistics"
"""The row the remaining statistics' seams are read twice on: 108 columns, the axis
between nodes along x."""


def test_a_remaining_statistic_evaluated_twice_on_a_device_agrees_to_its_rounding(
    crystal_on_device: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The power rows, the on-axis rows and their power row, the node partials and the
    mask's four class sums, read through the test seams after two loads of one state
    on one backend, agree to twice the rounding of each element's own sum, of the
    larger of the two readings, as the whole-plane statistics do (the test above).

    One workspace, one set of plans (pinned: ESTIMATE planning, no calibration), one
    state (the reference's at the end of the row's steps): every kernel of these
    statistics runs twice on the same input. Each output holds light (premise). The
    rounding: ``2 gamma(2 n_modes)`` for the power rows and the on-axis power (a time
    sample sums ``n_modes`` columns of two branches) and for the on-axis rows (the
    weighted sum over the columns, complex: held to the largest modulus of the
    output, since its terms cancel), the on-axis power held to its largest value too
    (a transform of the on-axis rows, whose terms cancel at a sample far below the
    peak); ``2 gamma(2 n_t)`` for a node's partials (its
    time samples, two branches); ``2 gamma(2 n_modes n_omega)`` for the mask's class
    sums, reduced across threads over every sample. A reduction whose order varies
    between launches stays inside; one that races, losing or doubling a contribution,
    moves an element by that contribution, far outside on every element that holds
    light."""
    del crystal_on_device
    pin_plans(monkeypatch)
    built = _remaining_row(TWICE_REMAINING).build()
    state = statistics_rows.reference_states(built).steps[-1].finished
    spec = built.run_request.observation.stats
    names = tuple(name for name in remaining.REMAINING if name not in remaining.MASK)
    assert set(names) <= set(spec.names)
    plan = native_statistics.lower(
        built.problem, spec, names, grid=built.grid, z_end=LENGTH
    ).plan
    assert plan is not None
    backend = parity_ladder._backend(solprop_native.NativeBackend, built)  # pyright: ignore[reportPrivateUsage]
    readings: list[dict[str, np.ndarray]] = []
    try:
        for _ in range(2):
            workspace = load_native(backend, state)
            _testing.crystal_bind_statistics(workspace, plan)
            readings.append(
                {
                    "power rows": np.array(_testing.crystal_power_rows(workspace)),
                    "on-axis rows": np.array(_testing.crystal_on_axis_rows(workspace)),
                    "on-axis power": np.array(
                        _testing.crystal_on_axis_power(workspace)
                    ),
                    "node partials": np.array(
                        _testing.crystal_node_partials(workspace)
                    ),
                    "mask sums": np.array(_testing.crystal_mask_sums(workspace)),
                }
            )
    finally:
        backend.close()
    first, second = readings
    assert first.keys() == second.keys()
    n_modes, _, n_omega = built.problem.shape
    n_t = built.grid.n_t
    rounding = {
        "power rows": 2.0 * gamma(2 * n_modes),
        "on-axis rows": 2.0 * gamma(2 * n_modes),
        "on-axis power": 2.0 * gamma(2 * n_modes),
        "node partials": 2.0 * gamma(2 * n_t),
        "mask sums": 2.0 * gamma(2 * n_modes * n_omega),
    }
    assert rounding.keys() == first.keys()
    for name, value in first.items():
        other = second[name]
        assert value.shape == other.shape, name
        # Premise: the output holds light.
        assert np.max(np.abs(value)) > 0.0, name
        # Output-wide where terms cancel: the complex on-axis rows and the on-axis
        # power transformed from them.
        if np.iscomplexobj(value) or name == "on-axis power":
            scale = np.full(value.shape, max(np.abs(value).max(), np.abs(other).max()))
        else:
            scale = np.maximum(np.abs(value), np.abs(other))
        moved = np.abs(value - other)
        held = scale > 0.0
        worst = float(np.max(moved[held] / scale[held])) / rounding[name]
        print(  # noqa: T201 - the device's record
            f"{TWICE_REMAINING} | {name} {value.shape}: worst {worst:.3e} of the "
            "rounding"
        )
        assert np.all(moved <= rounding[name] * scale), name
