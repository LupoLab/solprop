# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's memory check on native (SEP 8 section 6.8).

On a host build the construction check counts native's views on the host
(``solprop.crystal.construction_memory``, ``backend="native"``); each of its rows is
held whole by a native run, which a native ledger and a traced driver run show. On a
device build those views are the device's: the device's free memory crosses as
``_core.available_device_memory`` (``None`` on a host build, read as zero), and
``NativeBackend`` asks
``_memory.crystal_device_refusal`` about a crystal problem there, before its workspace
is built, with that count. The device half is tested here with an injected count.
"""

import dataclasses
import gc
import itertools
import tracemalloc
import warnings
import weakref
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest

from backends import crystal_rows, crystal_statistics_rows
from backends.crystal_cases import (
    GRID,
    KINDS,
    CrystalVariant,
    make_crystal_problem,
    make_crystal_simulation,
    make_crystal_variant,
)
from backends.native_host_pass import host_pass
from backends.test_native_crystal_seam import built_below_the_refusals
from sessions.runs import run
from solprop.backends.registry import available
from solprop.backends.session import ExecutionOptions
from solprop.crystal import construction_memory
from solprop.driver.routes import crystal_memory as memory_route
from solprop.exceptions import BackendError, DriverError
from solprop.monitor import BoundaryWarning
from solprop.output.memory import MemoryOutput
from solprop.stats import default_spec
from solprop.stepper import DOPRI5, TSIT5, LowStorageRungeKutta, RungeKutta
from solprop.stepper.tableau import Tableau
from solprop.translate.problem import PropagationProblem
from solprop.translate.run_request import RunRequest

solprop_native = pytest.importorskip("solprop_native")

from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    EXECUTION,
    _core,  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    backend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _memory as memory,
)
from solprop_native._device import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _low_storage_flows,  # pyright: ignore[reportPrivateUsage]
)


def _on_device() -> bool:
    """Whether the installed native build executes on an accelerator."""
    if "native" not in available():
        return False
    return solprop_native.build_info().device_backend != "none"


@pytest.mark.skipif(_on_device(), reason="a device build reports its free memory")
def test_available_device_memory_is_none_on_a_host_build():
    assert _core.available_device_memory() is None


@pytest.mark.gpu
def test_available_device_memory_is_positive_on_a_device():
    if not _on_device():
        pytest.skip("the installed solprop-native build has no accelerator backend")
    free = _core.available_device_memory()
    assert isinstance(free, int)
    assert free > 0


def test_a_crystal_problem_on_a_device_asks_the_budget_before_its_workspace(
    monkeypatch,
):
    """The call site, with the build's facts patched to a CUDA device build, which
    the route's refusal of other device backends admits. The budget is asked with
    the backend's node chunk
    and the device's free count, and its refusal is raised by name before any
    workspace is built; the count is read whatever it is (a zero does not decide)."""
    problem, request = make_crystal_problem("line")
    asked = _ask_the_device(monkeypatch, problem, request, backend.NativeBackend)
    held, chunk, free, integrator, propagators = asked
    assert held is problem
    assert isinstance(chunk, int)
    assert chunk >= 1
    assert free == 0
    # The run's stepping policy, whose tableau sets the stages the device count takes
    # (its `integrator` is None for Runge-Kutta, which would count the least march).
    assert integrator is request.stepper
    assert propagators == 0
    assert memory.crystal_device_bytes(
        problem, chunk, integrator=integrator
    ) == memory.crystal_device_bytes(problem, chunk, integrator=RungeKutta())


def _ask_the_device(
    monkeypatch, problem, request, build: Callable[..., object]
) -> tuple[object, int, int, object, int]:
    """Build `problem` as on a device whose check refuses it, and return what the
    check was asked: the problem, the node chunk, the free count, the integrator and
    the propagator volumes.

    The build's facts are patched to a CUDA device build, which the route's refusal
    of other device backends admits; no workspace is built. A device that reports no
    figure (``None``) is asked with zero free bytes.
    """
    asked: list[tuple[object, int, int, object, int]] = []

    def refusal(
        problem: object,
        node_chunk: int,
        free: int,
        *,
        integrator: object,
        propagators: int,
    ) -> str:
        asked.append((problem, node_chunk, free, integrator, propagators))
        return "the crystal statistics do not fit"

    def no_workspace(*_: object) -> None:
        msg = "a workspace was built"
        raise AssertionError(msg)

    monkeypatch.setattr(backend, "_on_device", lambda: True)
    facts = SimpleNamespace(info={"device_backend": "cuda"})
    monkeypatch.setattr(backend, "_build_facts", lambda: facts)
    monkeypatch.setattr(backend, "crystal_device_refusal", refusal)
    monkeypatch.setattr(backend._core, "Workspace", no_workspace)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(backend._core, "available_device_memory", lambda: None)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(BackendError, match="the crystal statistics do not fit"):
        build(problem, request)
    assert len(asked) == 1
    return asked[0]


def _low_storage(request: RunRequest, mode: str) -> RunRequest:
    """The request under the low-storage march with propagator mode `mode`."""
    stepper = dataclasses.replace(
        request.stepper, integrator=LowStorageRungeKutta(), propagator_mode=mode
    )
    return request.with_stepper(stepper)


def _node_terms(problem: PropagationProblem) -> int:
    """One node of native's pass buffers and monitor rows, bytes."""
    n_t, n_to = problem.grids.n_t, problem.grids.n_to
    return 3 * ((n_to // 2 + 1) * 16 + 8 * n_to) + 32 * n_t


def _node_rows(run: dict[str, int]) -> tuple[int, int]:
    """The check's node buffers and node monitor rows, bytes, whatever their chunk."""
    (buffers,) = (size for name, size in run.items() if name.startswith("node buffers"))
    (monitor,) = (
        size for name, size in run.items() if name.startswith("node monitor rows")
    )
    return buffers, monitor


@pytest.mark.parametrize(("mode", "propagators"), [("auto", 0), ("tabulate", 1)])
def test_a_device_low_storage_run_is_counted_as_low_storage(
    monkeypatch, mode, propagators
):
    # The call site passes the low-storage march's own integrator, which has no
    # tableau, and the propagator volumes the device holds as lowered: none under
    # "auto", which recomputes on a device, and the table under "tabulate". The
    # stepping policy carries a tableau under every march, so passed instead it
    # would count a seven-stage pair, 578 B per sample where the march holds 226.
    problem, request = make_crystal_problem("line")
    request = _low_storage(request, mode)
    asked = _ask_the_device(monkeypatch, problem, request, built_below_the_refusals)
    held, chunk, _, integrator, counted = asked
    assert held is problem
    assert integrator is request.stepper.integrator
    assert isinstance(integrator, LowStorageRungeKutta)
    assert counted == propagators
    samples = problem.shape[0] * problem.shape[-1]
    needed = memory.crystal_device_bytes(
        problem, chunk, integrator=integrator, propagators=counted
    )
    node = chunk * _node_terms(problem)
    assert needed == (226 + 32 * propagators) * samples + node
    assert (
        memory.crystal_device_bytes(problem, chunk, integrator=request.stepper)
        == 578 * samples + node
    )


def test_the_device_low_storage_bytes_are_226_a_sample_and_the_node_rows():
    # The low-storage march on the device: the state, its two registers and D, 128 B;
    # the scratch and the tables, 48 B each; the column mask, 2 B; and the node rows
    # at the chunk, counted once; 32 B more per sample with the table. No integrator
    # counts the same as recomputing. Exact on the 9 x 12 plane at a chunk of seven.
    problem, _ = make_crystal_variant(CrystalVariant("cartesian"))
    samples = problem.shape[0] * problem.shape[-1]
    assert samples == 108 * 129
    node = 7 * _node_terms(problem)
    assert node == 7 * 32_816
    method = LowStorageRungeKutta()
    needed = memory.crystal_device_bytes(problem, 7, integrator=method)
    assert needed == 226 * samples + node == 3_378_344
    assert memory.crystal_device_bytes(problem, 7) == needed
    tabulated = memory.crystal_device_bytes(
        problem, 7, integrator=method, propagators=1
    )
    assert tabulated == 258 * samples + node == 3_824_168
    refusal = memory.crystal_device_refusal(
        problem, 7, tabulated - 1, integrator=method, propagators=1
    )
    assert refusal is not None
    assert f"at least {tabulated} B" in refusal
    assert (
        "its low-storage march with a propagator table, scratch, tables and column "
        "mask on 108 columns x 129 frequency bins"
    ) in refusal
    assert "monitor rows on a chunk of 7 nodes" in refusal
    assert (
        memory.crystal_device_refusal(
            problem, 7, tabulated, integrator=method, propagators=1
        )
        is None
    )


@pytest.mark.parametrize("chunk", [1, 7, 12])
def test_the_device_bytes_count_the_chunk_once(chunk):
    # The construction check counts the node rows at the chunk it is given, and the
    # device's bytes are the sum of its native rows at the backend's chunk: the node
    # rows taken `chunk` times, not `chunk` squared, and the column mask beside the
    # march. The run record's axial wavenumbers are the host's, outside them.
    problem, _ = make_crystal_variant(CrystalVariant("cartesian"))
    n_modes, _, n_omega = problem.shape
    rows = construction_memory(
        n_columns=n_modes,
        n_omega=n_omega,
        backend="native",
        integrator=RungeKutta(),
        n_t=problem.grids.n_t,
        n_to=problem.grids.n_to,
        node_chunk=chunk,
    ).run
    nodes = "1 node" if chunk == 1 else f"{chunk} nodes"
    run = dict(rows)
    assert _node_rows(run) == (
        run[f"node buffers ({nodes})"],
        run[f"node monitor rows ({nodes})"],
    )
    assert sum(_node_rows(run)) == chunk * _node_terms(problem)
    needed = memory.crystal_device_bytes(problem, chunk, integrator=RungeKutta())
    assert needed == sum(size for _, size in rows)
    assert needed == 578 * n_modes * n_omega + chunk * _node_terms(problem)


LOW_STORAGE_MARCH_ROWS = (
    "state",
    "register_accumulator",
    "register_stage",
    "crystal_operator",
    "propagators",
)
"""Native's low-storage march's views on a crystal problem, each held from setup."""


@pytest.mark.parametrize(
    "plane",
    [
        pytest.param(CrystalVariant("cartesian"), id="9x12"),
        pytest.param(
            CrystalVariant("cartesian", fine_cartesian=True),
            id="37x42",
            marks=pytest.mark.medium,
        ),
    ],
)
@pytest.mark.parametrize(("mode", "propagators"), [("recompute", 0), ("tabulate", 1)])
def test_the_low_storage_bound_never_exceeds_the_ledger(plane, mode, propagators):
    # A low-storage crystal workspace built, no step taken: with the resident count
    # the backend lowers passed, the check's march is the ledger's five march rows
    # to the byte; its run rows (the march, scratch, tables, column mask and one
    # node), and its device bytes at the backend's chunk, are at most the ledger's
    # total; the check without the count is lower by the table. The translated rows
    # are the host's Python arrays, outside the native ledger (a traced driver run
    # holds them, test_native_s_bound_is_under_what_a_native_run_holds).
    problem, request = make_crystal_variant(plane)
    request = _low_storage(request, mode)
    # The chunked pass, whose node rows the check counts without `block_nodes` and a
    # device build holds, whatever node blocks this machine's rule would choose.
    with host_pass("chunked"):
        native = built_below_the_refusals(problem, request)
    try:
        ledger = native.memory_ledger()
        chunk = native._node_chunk  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()
    resident = _low_storage_flows(problem, request.stepper, device=False)
    assert resident is not None
    assert resident == propagators
    # Premise: the Runge-Kutta march's own views are not held.
    others = {
        name: ledger.get(name, 0)
        for name in MARCH_ROWS
        if name not in LOW_STORAGE_MARCH_ROWS
    }
    assert set(others.values()) == {0}, others
    n_modes, _, n_omega = problem.shape
    samples = n_modes * n_omega
    check = construction_memory(
        n_columns=n_modes,
        n_omega=n_omega,
        backend="native",
        integrator=LowStorageRungeKutta(),
        n_t=problem.grids.n_t,
        n_to=problem.grids.n_to,
        propagators=resident,
    )
    run = dict(check.run)
    march = sum(ledger.get(name, 0) for name in LOW_STORAGE_MARCH_ROWS)
    assert run["march"] == march == 32 * (4 + propagators) * samples
    assert run["scratch"] <= ledger["crystal_scratch"]
    assert run["tables"] <= ledger["crystal_tables"]
    assert run["column mask"] == 2 * samples <= ledger["masks"]
    buffers, monitor = _node_rows(run)
    assert buffers <= ledger["crystal_node_buffers"]
    assert monitor <= ledger["crystal_monitor_rows"]
    total = sum(ledger.values())
    held = sum(size for _, size in check.run)
    assert held <= total, (held, total)
    device = memory.crystal_device_bytes(
        problem,
        chunk,
        integrator=LowStorageRungeKutta(),
        propagators=resident,
    )
    assert device <= total, (device, total)
    bare = construction_memory(
        n_columns=n_modes,
        n_omega=n_omega,
        backend="native",
        n_t=problem.grids.n_t,
        n_to=problem.grids.n_to,
    )
    assert bare.bound == check.bound - 32 * propagators * samples


@pytest.mark.parametrize(
    ("mode", "propagators"), [("auto", 1), ("tabulate", 1), ("recompute", 0)]
)
def test_the_driver_s_low_storage_march_is_the_ledger_s(mode, propagators):
    # A driver-built native low-storage run on a host build: the driver's check
    # counts the propagator volumes the backend resolves for the mode, so its march
    # is the ledger's five march rows to the byte (160 B a sample tabulated, 547 B
    # per sample and the node rows in the bound; 128 B recomputed), and its run rows
    # are at most the ledger's total.
    simulation = make_crystal_simulation(DRIVER_CASES["line"])
    simulation.settings = dataclasses.replace(
        simulation.settings,
        backend="native",
        integrator=LowStorageRungeKutta(),
        propagator_mode=mode,
    )
    spec = simulation.crystal
    assert spec is not None
    memory = memory_route._construction_memory(  # pyright: ignore[reportPrivateUsage]
        spec.space, simulation.grid, simulation.settings
    )
    ledger, _ = _native_ledger(simulation.translate(), simulation.run_request())
    march = sum(ledger.get(name, 0) for name in LOW_STORAGE_MARCH_ROWS)
    assert dict(memory.run)["march"] == march
    assert march == 32 * (4 + propagators) * memory.samples
    assert sum(size for _, size in memory.run) <= sum(ledger.values())


def test_the_runge_kutta_figures_are_unchanged():
    # Under a seven-stage pair: native's host bound 867 B per sample and one node,
    # its device bytes 578 B per sample and the node rows at the chunk; numpy_ref's
    # 625 B, and 401 B under its low-storage march. Exact on the 37 x 42 plane (the
    # device's on the 9 x 12 plane at a chunk of seven); a propagator count changes
    # none of them.
    for propagators in (0, 1):
        native = construction_memory(
            n_columns=37 * 42,
            n_omega=129,
            backend="native",
            integrator=RungeKutta(),
            n_t=256,
            n_to=512,
            propagators=propagators,
        )
        assert native.bound == 867 * 200_466 + 32_816 == 173_836_838
        reference = construction_memory(
            n_columns=37 * 42,
            n_omega=129,
            integrator=RungeKutta(),
            propagators=propagators,
        )
        assert reference.bound == 625 * 200_466 == 125_291_250
        low_storage = construction_memory(
            n_columns=37 * 42,
            n_omega=129,
            integrator=LowStorageRungeKutta(),
            propagators=propagators,
        )
        assert low_storage.bound == 401 * 200_466 == 80_386_866
        problem, request = make_crystal_variant(CrystalVariant("cartesian"))
        for integrator in (RungeKutta(), request.stepper):
            device = memory.crystal_device_bytes(
                problem, 7, integrator=integrator, propagators=propagators
            )
            assert device == 578 * 108 * 129 + 7 * 32_816 == 8_282_408


FOUR_STAGE = Tableau(
    name="Bogacki-Shampine 3(2)",
    nodes=np.array([0.0, 1 / 2, 3 / 4, 1.0]),
    matrix=np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1 / 2, 0.0, 0.0, 0.0],
            [0.0, 3 / 4, 0.0, 0.0],
            [2 / 9, 1 / 3, 4 / 9, 0.0],
        ]
    ),
    solution_weights=np.array([2 / 9, 1 / 3, 4 / 9, 0.0]),
    error_weights=np.array([2 / 9 - 7 / 24, 1 / 3 - 1 / 4, 4 / 9 - 1 / 3, -1 / 8]),
    order=3,
    embedded_order=2,
    first_same_as_last=True,
)
"""A pair of four stages (Bogacki and Shampine 1989, doi:10.1016/0893-9659(89)90079-7),
fewer than DOPRI5's and TSIT5's seven: native's stage storage follows the tableau."""

MARCH_ROWS = (
    "stages",
    "state",
    "accumulator_solution",
    "accumulator_error",
    "advanced",
    "crystal_operator",
    "propagators",
    "recycled_stage",
    "weighted_residual",
)
"""Native's Runge-Kutta march's views on a crystal problem, each held from setup."""

PASS_ROWS = (
    "crystal_scratch",
    "crystal_tables",
    "crystal_node_buffers",
    "crystal_monitor_rows",
)
"""The crystal pass's ledger rows the check stands for beside the march's."""

DEVICE_ROWS = (*MARCH_ROWS, *PASS_ROWS, "masks")
"""The ledger rows the device check stands for: ``masks`` holds the column mask."""


def _with_tableau(request, tableau: Tableau):
    """The request with its Runge-Kutta pair replaced by `tableau`."""
    integration = dataclasses.replace(request.integration, tableau=tableau)
    return dataclasses.replace(request, integration=integration)


def _native_ledger(
    problem, request, options=None, *, chunked: bool = False
) -> tuple[dict[str, int], int]:
    """A native backend's ledger on the problem and its node chunk.

    With `chunked` the host takes the chunked pass, whose node rows are a device
    build's, whatever node blocks this machine's rule would choose.
    """
    with host_pass("chunked" if chunked else "automatic"):
        native = backend.NativeBackend(problem, request, options=options)
    try:
        return native.memory_ledger(), native._node_chunk  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()


def _check(problem, tableau: Tableau):
    """The construction check's rows for native on a host build, for the problem."""
    n_modes, _, n_omega = problem.shape
    return construction_memory(
        n_columns=n_modes,
        n_omega=n_omega,
        backend="native",
        integrator=RungeKutta(tableau=tableau),
        n_t=problem.grids.n_t,
        n_to=problem.grids.n_to,
    )


NATIVE_LEDGER_CASES = [
    pytest.param(
        kind,
        scheme,
        tableau,
        id=f"{kind}-{scheme}-{name}",
        marks=[pytest.mark.medium] if kind == "cartesian" or scheme else [],
    )
    for kind in KINDS
    for scheme, tableau, name in (
        (None, DOPRI5, "dopri5"),
        ("nonlinear", DOPRI5, "dopri5"),
        ("split_step", DOPRI5, "dopri5"),
        (None, TSIT5, "tsit5"),
        (None, FOUR_STAGE, "four"),
    )
]
"""Each kind under each absorber scheme at seven stages, and with no absorber under
the other seven-stage pair and the four-stage one: the march rows read the tableau,
not the scheme. Medium where an absorber's variant is assembled cold (1.4 to 1.7 s
the first time) or on the 37 x 42 plane."""


@pytest.mark.parametrize(("kind", "scheme", "tableau"), NATIVE_LEDGER_CASES)
def test_the_check_s_native_rows_are_under_the_native_ledger(kind, scheme, tableau):
    # Each row the check counts for native is at most the ledger rows it stands for,
    # whatever the absorber's scheme: the march's views exactly, 32 (s + 8) B per
    # sample, its stages following the tableau (32 s B); the scratch and the tables
    # at least 48 B per sample (the scratch is padded per volume, the tables add the
    # window, crop and gaps); the column mask the ledger's masks less their two
    # frequency rows; the node rows at least one node's.
    variant = (
        CrystalVariant(kind)
        if scheme is None
        else CrystalVariant(kind, absorber="temporal", scheme=scheme)
    )
    problem, request = make_crystal_variant(variant)
    ledger, _ = _native_ledger(problem, _with_tableau(request, tableau))
    run = dict(_check(problem, tableau).run)
    n_modes, _, n_omega = problem.shape
    samples = n_modes * n_omega
    stages = tableau.n_stages
    assert ledger["stages"] == 32 * stages * samples
    assert sum(ledger[name] for name in MARCH_ROWS) == run["march"]
    assert run["march"] == 32 * (stages + 8) * samples
    assert run["scratch"] == 48 * samples <= ledger["crystal_scratch"]
    assert run["tables"] == 48 * samples <= ledger["crystal_tables"]
    assert run["column mask"] == 2 * samples == ledger["masks"] - 2 * n_omega
    buffers, monitor = _node_rows(run)
    assert buffers <= ledger["crystal_node_buffers"]
    assert monitor <= ledger["crystal_monitor_rows"]


DRIVER_CASES = {
    "line": dataclasses.replace(
        crystal_rows.variant("line", "chi2+kerr"),
        fine_line=True,
    ),
    "cartesian": crystal_statistics_rows.fine_cartesian(),
}
"""The driver-built rows: the 64-column line and the 37 x 42 plane."""


def _translated_arrays(simulation) -> dict[str, weakref.ReferenceType]:
    """Weak references to the arrays the check's translated rows stand for.

    Each its own buffer: no two share memory, so that no row is counted twice.
    """
    problem = simulation.translate()
    tables = problem.route.tables
    prefactor = problem.responses.prefactor
    arrays = {
        "field map": tables.field_map,
        "sample mask": tables.admitted,
        "operator": problem.linear.phi_constant,
        "operator coefficients": problem.linear.phi_coefficients,
        "prefactor": prefactor.coefficients,
        "prefactor constant": problem.responses.prefactor_constant,
        "launch state": simulation.crystal.launch_state.state,
        "initial field": problem.initial.field0,
    }
    shared = {
        (first, second)
        for first, second in itertools.combinations(arrays, 2)
        if np.shares_memory(arrays[first], arrays[second])
    }
    assert shared == set()
    return {name: weakref.ref(array) for name, array in arrays.items()}


@pytest.mark.medium
@pytest.mark.parametrize(
    ("integrator", "march_rows"),
    [(None, MARCH_ROWS), (LowStorageRungeKutta(), LOW_STORAGE_MARCH_ROWS)],
    ids=["runge-kutta", "low-storage"],
)
@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_native_s_bound_is_under_what_a_native_run_holds(  # noqa: PLR0915 - each row beside its ledger
    monkeypatch, kind, integrator, march_rows
):
    # In a native driver run, at each saved plane: every array the check's
    # translated rows stand for is alive (a weak reference to it is: the simulation
    # keeps the problem and native copies it, so both copies exist) and the traced
    # bytes are at least those rows and the record's axial wavenumbers; native's
    # ledger is at least the check's run rows, its node rows counted at the chunk
    # the backend took; so the bound the check compared is at most the two together.
    # Should a host copy be released after lowering, its weak reference dies and
    # this fails.
    # Under the run's default march (no integrator named), and under the low-storage
    # march, whose rows are its own (its registers, and on a host the table that
    # "auto" holds, which the driver's check counts). Measured when written: traced
    # 3.44 (line) and 1.42 (plane) times the rows.
    built: list[object] = []
    node_blocks: list[dict[str, int]] = []
    original = backend.NativeBackend.__init__

    def recording(self, *arguments, **keywords):
        original(self, *arguments, **keywords)
        built.append(self)
        node_blocks.append(self._diagnostics()["crystal_node_blocks"])

    monkeypatch.setattr(backend.NativeBackend, "__init__", recording)
    readings: list[tuple[int, dict[str, int], set[str]]] = []
    arrays: dict[str, weakref.ReferenceType] = {}

    class Reading(MemoryOutput):
        def save(self, plane):
            super().save(plane)
            gc.collect()
            dead = {name for name, alive in arrays.items() if alive() is None}
            readings.append(
                (tracemalloc.get_traced_memory()[0], built[-1].memory_ledger(), dead)  # pyright: ignore[reportAttributeAccessIssue]
            )

    gc.collect()
    tracemalloc.start()
    try:
        simulation = make_crystal_simulation(DRIVER_CASES[kind])
        changes: dict[str, object] = {"backend": "native"}
        if integrator is not None:
            changes["integrator"] = integrator
        simulation.settings = dataclasses.replace(simulation.settings, **changes)
        arrays.update(_translated_arrays(simulation))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BoundaryWarning)
            simulation.run(Reading(), progress="none")
    finally:
        tracemalloc.stop()
    spec = simulation.crystal
    assert spec is not None
    memory = memory_route._construction_memory(  # pyright: ignore[reportPrivateUsage]
        spec.space, simulation.grid, simulation.settings
    )
    run = dict(memory.run)
    kept = memory_route._construction_memory(  # pyright: ignore[reportPrivateUsage]
        spec.space,
        simulation.grid,
        simulation.settings,
        simulation.run_request().observation.save_planes.size + 1,
    )
    # The route's chunk, planned before translation, is the backend's; the check
    # counts node buffers for the nodes native's host pass holds, every thread's
    # block under per-thread node blocks and otherwise the chunk, as the backend
    # chose, and monitor rows for the chunk.
    chunk = built[-1].node_chunk  # pyright: ignore[reportAttributeAccessIssue]
    assert {
        f"node buffers ({_held_nodes(node_blocks[-1], chunk)})",
        f"node monitor rows ({chunk} nodes)",
    } <= set(run)
    if integrator is not None:
        # Premise: the check counted the low-storage march with the table a host's
        # "auto" holds, 160 B a sample, not the embedded pair's.
        samples = spec.space.n_columns * simulation.grid.n_omega
        assert run["march"] == 32 * 5 * samples
    assert len(built) == 1
    assert len(readings) == 2
    assert len(arrays) == 8
    for traced, ledger, dead in readings:
        assert dead == set()
        assert traced >= memory.total + sum(size for _, size in memory.record)
        assert sum(ledger.get(name, 0) for name in march_rows) >= run["march"]
        assert ledger["crystal_scratch"] >= run["scratch"]
        assert ledger["crystal_tables"] >= run["tables"]
        assert ledger["masks"] >= run["column mask"]
        buffers, monitor = _node_rows(run)
        assert ledger["crystal_node_buffers"] >= buffers
        assert ledger["crystal_monitor_rows"] >= monitor
        rows = (*march_rows, *PASS_ROWS, "masks")
        held = traced + sum(ledger.get(name, 0) for name in rows)
        assert memory.bound <= held, (memory.bound, held)
        # The store's block holds every kept plane from the first: the bound and the
        # planes a plain MemoryOutput is counted with are held too.
        assert kept.with_output <= held, (kept.with_output, held)


@pytest.mark.parametrize("chunk", [16, None], ids=["chunk-16", "automatic"])
def test_the_check_s_nodes_are_the_built_pass_s_under_another_execution_record(chunk):
    # The driver's check counts native's node blocks without a workspace's CPU
    # execution record; a backend built with a record of other widths (one medium
    # thread, every response class below its full width: a narrower response
    # instance) holds the same blocks, the lowering's, whatever its instance's width.
    problem, request = make_crystal_problem("cartesian")
    narrow = dataclasses.replace(
        EXECUTION,
        medium_threads=1,
        response_full=2**62,
        response_full_samples=2**62,
        response_full_columns=2**62,
        stable_kernel_team=False,
    )
    options = None if chunk is None else ExecutionOptions(node_chunk=chunk)
    native = backend.NativeBackend(
        problem, request, cpu_execution=narrow, options=options
    )
    try:
        diagnostics = native._diagnostics()  # pyright: ignore[reportPrivateUsage]
        used = native._node_chunk  # pyright: ignore[reportPrivateUsage]
    finally:
        native.close()
    assert diagnostics["cpu_execution"]["medium_threads"] == 1
    n_nodes = problem.transform.n_nodes
    assert problem.grids.n_to == GRID.n_to
    counted = memory_route._native_host_nodes(  # pyright: ignore[reportPrivateUsage]
        n_nodes, GRID, used
    )
    assert _held_nodes(diagnostics["crystal_node_blocks"], used) == (
        "1 node" if counted == 1 else f"{counted} nodes"
    )


def _held_nodes(blocks: dict[str, int], chunk: int) -> str:
    """Name the nodes native's pass holds: every thread's block, or the chunk."""
    held = blocks["buffers"] * blocks["block"] if blocks["fused"] else chunk
    return "1 node" if held == 1 else f"{held} nodes"


@pytest.mark.medium
def test_settings_assigned_later_are_checked_against_construction_s_limit(
    monkeypatch,
):
    # The bound moves with the backend and the integrator, so settings assigned
    # after construction are compared with the limit construction read: under a
    # limit equal to numpy_ref's seven-stage bound on the 64-column line (625 B per
    # sample and its pass's node buffers), native's (867 B per sample and its node
    # rows) is refused by name, with nothing assigned, and the low-storage march's
    # (401 B and the pass's node buffers) admitted; the report then prints the bound
    # of the settings in force, never above the limit. The refusal names the
    # assignment and its remedy of keeping the settings held.
    # Native's pass held at its chunk, all 64 nodes, as the chunked pass holds them:
    # how many its per-thread node blocks hold follows the machine.
    monkeypatch.setattr(
        memory_route, "_native_host_nodes", lambda n_columns, grid, chunk: chunk
    )
    simulation = make_crystal_simulation(DRIVER_CASES["line"])
    spec = simulation.crystal
    assert spec is not None
    limit = memory_route._construction_memory(  # pyright: ignore[reportPrivateUsage]
        spec.space, simulation.grid, simulation.settings
    ).bound
    monkeypatch.setattr(memory_route, "_memory_limit", lambda: limit)
    simulation = make_crystal_simulation(DRIVER_CASES["line"])
    spec = simulation.crystal
    assert spec is not None
    assert spec.memory_limit == limit
    samples = spec.space.n_columns * simulation.grid.n_omega
    n_to = simulation.grid.n_to
    signals = 64 * 12 * 8 * n_to
    assert limit == 625 * samples + signals
    kept = simulation.settings
    native = dataclasses.replace(kept, backend="native")
    with pytest.raises(DriverError) as refused:
        simulation.settings = native
    text = str(refused.value)
    for words in (
        "the settings assigned to this crystal simulation are refused: the run on "
        "backend='native' would hold at least 8.83 MiB",
        f"memory limit of 7.92 MiB ({limit} B;",
        "the largest rows: march 480 B per sample",
        "use fewer transverse columns or frequency bins, or keep the settings the "
        "simulation holds",
    ):
        assert words in text, (words, text)
    assert simulation.settings is kept
    simulation.settings = dataclasses.replace(
        simulation.settings, integrator=LowStorageRungeKutta()
    )
    report = simulation.crystal_report()
    assert report.memory == 401 * samples + signals <= limit
    assert report.memory_limit == limit


@pytest.mark.medium
def test_settings_assigned_later_on_the_plane_wave_are_checked_alike(
    monkeypatch,
):
    # The bound moves with the backend and the integrator, so settings assigned
    # after construction are compared with the limit construction read: under a
    # limit equal to numpy_ref's seven-stage bound on the plane wave (625 B per
    # sample and its pass's twelve fine signals of its one node), native's (867 B
    # per sample and its one node's rows) is refused by name, with nothing assigned,
    # and the low-storage march's (401 B and the pass's node signals) admitted; the
    # report then prints the bound of the settings in force, never above the limit.
    # The refusal names the assignment and its remedy of keeping the settings held.
    # The plane wave's one node is held alike by either form of native's pass.
    case = CrystalVariant("plane_wave")
    simulation = make_crystal_simulation(case)
    spec = simulation.crystal
    assert spec is not None
    limit = memory_route._construction_memory(  # pyright: ignore[reportPrivateUsage]
        spec.space, simulation.grid, simulation.settings
    ).bound
    monkeypatch.setattr(memory_route, "_memory_limit", lambda: limit)
    simulation = make_crystal_simulation(case)
    spec = simulation.crystal
    assert spec is not None
    assert spec.memory_limit == limit
    samples = spec.space.n_columns * simulation.grid.n_omega
    n_to = simulation.grid.n_to
    signals = 12 * 8 * n_to
    assert limit == 625 * samples + signals
    kept = simulation.settings
    native = dataclasses.replace(kept, backend="native")
    with pytest.raises(DriverError) as refused:
        simulation.settings = native
    text = str(refused.value)
    for words in (
        "the settings assigned to this crystal simulation are refused: the run on "
        "backend='native' would hold at least 141 KiB",
        f"memory limit of 127 KiB ({limit} B;",
        "the largest rows: march 480 B per sample",
        "use fewer transverse columns or frequency bins, or keep the settings the "
        "simulation holds",
    ):
        assert words in text, (words, text)
    assert simulation.settings is kept
    simulation.settings = dataclasses.replace(
        simulation.settings, integrator=LowStorageRungeKutta()
    )
    report = simulation.crystal_report()
    assert report.memory == 401 * samples + signals <= limit
    assert report.memory_limit == limit


@pytest.mark.parametrize("chunk", [7, None], ids=["chunk-7", "automatic"])
@pytest.mark.parametrize("kind", KINDS)
def test_the_device_bytes_are_a_lower_bound_of_the_ledger_s_rows_at_the_chosen_chunk(
    kind, chunk
):
    # On a host build, whose views are the device's on a device build: the device
    # check's bytes at the backend's chunk are at most the ledger's rows and within
    # what they leave out of them, each term listed: the scratch's alignment padding
    # (three volumes, each to a multiple of four complex values: at most 3 x 3 x 16),
    # the tables' window (8 n_to), crop and gaps (at most 16 (n_omega + n_to)), and
    # the monitor's power and, once a monitor is bound, its weights (40 n_t), and
    # the masks' two frequency rows (2 n_omega).
    # Measured when written: 8200 to 8344 B below the rows. The host takes the
    # chunked pass, a device build's, not its per-thread node blocks.
    problem, request = make_crystal_problem(kind)
    options = None if chunk is None else ExecutionOptions(node_chunk=chunk)
    ledger, used = _native_ledger(problem, request, options, chunked=True)
    if chunk is not None:
        assert used == min(chunk, problem.shape[0])
    rows = sum(ledger[name] for name in DEVICE_ROWS)
    needed = memory.crystal_device_bytes(problem, used, integrator=RungeKutta())
    _, _, n_omega = problem.shape
    n_t, n_to = problem.grids.n_t, problem.grids.n_to
    left_out = 3 * 3 * 16 + 8 * n_to + 16 * (n_omega + n_to) + 40 * n_t + 2 * n_omega
    assert needed <= rows <= needed + left_out, (needed, rows)
    # Without the integrator, the least march, the low-storage one with no table:
    # four state volumes against the pair's fifteen.
    samples = problem.shape[0] * n_omega
    assert memory.crystal_device_bytes(problem, used) == needed - 32 * 11 * samples


def _needed() -> tuple[PropagationProblem, int]:
    """The line problem and its device bytes at a chunk of seven, DOPRI5."""
    problem, _ = make_crystal_problem("line")
    return problem, memory.crystal_device_bytes(problem, 7, integrator=RungeKutta())


def test_a_device_with_too_little_free_memory_refuses_by_name():
    problem, needed = _needed()
    refusal = memory.crystal_device_refusal(
        problem, 7, needed - 1, integrator=RungeKutta()
    )
    assert refusal is not None
    for words in (
        f"at least {needed} B",
        f"more than the {needed - 1} B",
        "on the device",
        "a chunk of 7 nodes",
        "backend='numpy_ref'",
    ):
        assert words in refusal, (words, refusal)


def test_a_device_with_enough_free_memory_is_not_refused():
    problem, needed = _needed()
    assert (
        memory.crystal_device_refusal(problem, 7, needed, integrator=RungeKutta())
        is None
    )


def test_a_device_reporting_no_free_memory_is_refused():
    problem, _ = _needed()
    refusal = memory.crystal_device_refusal(problem, 7, 0)
    assert refusal is not None
    assert "more than the 0 B (0.00 MiB) it has free now" in refusal


@pytest.mark.skipif(_on_device(), reason="a device build reports its free memory")
def test_a_host_build_never_asks_the_device(monkeypatch):
    # The device check's call site is reached on a device build alone: a host build
    # of a crystal problem builds its workspace without asking.
    def refusal(*_: object, **__: object) -> str:
        msg = "the device check was asked on a host build"
        raise AssertionError(msg)

    monkeypatch.setattr(backend, "crystal_device_refusal", refusal)
    problem, request = make_crystal_problem("line")
    native = backend.NativeBackend(problem, request)
    native.close()


@pytest.mark.gpu
def test_a_device_run_is_refused_one_byte_short(monkeypatch):
    # On a device, under a seven-stage pair on the line at a chunk of seven: the
    # device's free figure injected one byte below the check's bytes refuses the run
    # before its workspace is built, naming both figures and the march; injected at
    # the bytes, the run is built and runs to its end.
    if not _on_device():
        pytest.skip("the installed solprop-native build has no accelerator backend")
    problem, request = make_crystal_problem("line")
    options = ExecutionOptions(node_chunk=7)
    needed = memory.crystal_device_bytes(problem, 7, integrator=request.stepper)
    samples = problem.shape[0] * problem.shape[-1]
    assert needed == 578 * samples + 7 * _node_terms(problem)
    monkeypatch.setattr(backend._core, "available_device_memory", lambda: needed - 1)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(BackendError) as refused:
        backend.NativeBackend(problem, request, options=options)
    text = str(refused.value)
    for words in (
        f"at least {needed} B",
        f"more than the {needed - 1} B",
        "its Runge-Kutta march of 7 stages, scratch, tables and column mask",
        "a chunk of 7 nodes",
    ):
        assert words in text, (words, text)
    monkeypatch.setattr(backend._core, "available_device_memory", lambda: needed)  # pyright: ignore[reportPrivateUsage]
    native = backend.NativeBackend(problem, request, options=options)
    try:
        assert native._node_chunk == 7  # pyright: ignore[reportPrivateUsage]
        result = run(native, problem, request)
    finally:
        native.close()
    assert np.all(np.isfinite(np.asarray(result.fields[-1])))


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("mode", "propagators", "table"),
    [
        ("auto", 0, "with no propagator table"),
        ("tabulate", 1, "with a propagator table"),
    ],
)
def test_a_device_low_storage_run_is_refused_one_byte_short(
    monkeypatch, record_property, mode, propagators, table
):
    # The low-storage twin: on a device, the line at a chunk of seven under the
    # low-storage march, its flows formed in the fold ("auto", which recomputes on a
    # device) or held in the table ("tabulate"). The free figure injected one byte
    # below the check's bytes, 226 B a sample (258 with the table) and the node rows,
    # refuses the run before its workspace is built, naming both figures and the
    # march; injected at the bytes, the run is built, holds the table or none as
    # counted, and runs to its end. A device run counted as a seven-stage pair would
    # be refused at 578 B a sample though it fits.
    if not _on_device():
        pytest.skip("the installed solprop-native build has no accelerator backend")
    problem, request = make_crystal_problem("line")
    request = _low_storage(request, mode)
    integrator = request.stepper.integrator
    options = ExecutionOptions(node_chunk=7)
    needed = memory.crystal_device_bytes(
        problem, 7, integrator=integrator, propagators=propagators
    )
    samples = problem.shape[0] * problem.shape[-1]
    assert needed == (226 + 32 * propagators) * samples + 7 * _node_terms(problem)
    record_property("device bytes", needed)
    monkeypatch.setattr(backend._core, "available_device_memory", lambda: needed - 1)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(BackendError) as refused:
        backend.NativeBackend(problem, request, options=options)
    text = str(refused.value)
    for words in (
        f"at least {needed} B",
        f"more than the {needed - 1} B",
        f"its low-storage march {table}",
        "a chunk of 7 nodes",
    ):
        assert words in text, (words, text)
    monkeypatch.setattr(backend._core, "available_device_memory", lambda: needed)  # pyright: ignore[reportPrivateUsage]
    native = backend.NativeBackend(problem, request, options=options)
    try:
        assert native._node_chunk == 7  # pyright: ignore[reportPrivateUsage]
        held = native.memory_ledger().get("propagators", 0)
        resolved = native.metadata()["propagator_mode"]
        result = run(native, problem, request)
    finally:
        native.close()
    assert resolved == ("recompute" if mode == "auto" else "tabulate")
    assert held == 32 * propagators * samples
    assert np.all(np.isfinite(np.asarray(result.fields[-1])))


STATISTICS_ROWS = (
    "crystal_statistics",
    "crystal_time_domain",
    "statistics_outputs",
    "statistics_frequency_axis",
)
"""The ledger rows the route's statistics hold."""


def _ledgers_to_the_first_plane(
    monkeypatch, case: CrystalVariant, integrator: object
) -> tuple[dict[str, int], dict[str, int]]:
    """A native driver run's ledger once its backend is built and at its first saved
    plane, under `integrator`."""
    built: list[object] = []
    ledgers: list[dict[str, int]] = []
    original = backend.NativeBackend.__init__

    def recording(self, *arguments, **keywords):
        original(self, *arguments, **keywords)
        built.append(self)
        ledgers.append(self.memory_ledger())

    monkeypatch.setattr(backend.NativeBackend, "__init__", recording)

    class Reading(MemoryOutput):
        def save(self, plane):
            super().save(plane)
            ledgers.append(built[-1].memory_ledger())  # pyright: ignore[reportAttributeAccessIssue]

    simulation = make_crystal_simulation(case)
    simulation.settings = dataclasses.replace(
        simulation.settings, backend="native", integrator=integrator
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        simulation.run(Reading(), progress="none")
    assert len(built) == 1
    assert len(ledgers) >= 2
    return ledgers[0], ledgers[1]


@pytest.mark.medium
@pytest.mark.parametrize(
    "integrator",
    [RungeKutta(), LowStorageRungeKutta()],
    ids=["runge-kutta", "low-storage"],
)
def test_the_ledger_after_a_saved_plane_holds_the_statistics_rows(
    monkeypatch, integrator
):
    # The ledger a measurement reads after the first saved plane, against the one at
    # construction, on the 64-column line asking the route's default statistics,
    # under the embedded pair and under the low-storage march: the total is at least
    # construction's, and every row that changed is a statistics row (the
    # statistics' time-domain rows, absent at construction, and their outputs); the
    # march (the low-storage registers and table among it), the pass and the tables
    # are as built.
    case = dataclasses.replace(
        DRIVER_CASES["line"], stats=default_spec("crystal").names
    )
    built, saved = _ledgers_to_the_first_plane(monkeypatch, case, integrator)
    if isinstance(integrator, LowStorageRungeKutta):
        # Premise: the run holds the low-storage march's registers, not the pair's.
        assert built["register_stage"] > 0
        assert built.get("stages", 0) == 0
    assert sum(saved.values()) >= sum(built.values())
    changed = {
        name
        for name in set(built) | set(saved)
        if built.get(name, 0) != saved.get(name, 0)
    }
    assert changed == {"crystal_statistics", "crystal_time_domain"}, changed
    assert built.get("crystal_time_domain", 0) == 0
    assert (
        sum(saved.values()) - sum(built.values())
        == sum(saved.get(name, 0) - built.get(name, 0) for name in STATISTICS_ROWS)
        > 0
    )
