# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's memory check (SEP 8 section 6.8).

:func:`~solprop.driver.routes.crystal.from_crystal` compares the lower bound on what a
crystal run holds (:func:`~solprop.crystal.memory.construction_memory`, for the
settings' backend and integrator) with the machine's memory limit and refuses a run
that exceeds it, naming its largest rows; an assignment of settings is checked the same
way, and the start of a run adds the fields its output holds of the planes it has left
(``Simulation.run``). The crystal report prints the bound and the limit from here.
Layer D of ``docs/dev/architecture.md`` section 3.
"""

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, NoReturn, TypeIs, cast

from solprop.backends.node_chunk import crystal_planned_chunk
from solprop.backends.registry import device_build as _device_build
from solprop.crystal import ConstructionMemory, construction_memory
from solprop.driver.settings import SimulationSettings
from solprop.exceptions import DriverError, ExecutorError
from solprop.grid import EnvelopeGrid, FreeGrid, PlaneWaveGrid, TimeGrid
from solprop.output.memory import MemoryOutput
from solprop.output.store import FieldRetention, Output
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.runge_kutta import RungeKutta
from solprop.stepper.tableau import DOPRI5

if TYPE_CHECKING:
    from solprop.driver.simulation import Simulation
    from solprop.translate.run_request import RunRequest

__all__: list[str] = []

def _bytes_text(size: int) -> str:
    """Return a size in bytes in binary units, as the run summary prints memory."""
    # The summary imports the crystal route, which imports this module, so its
    # helper is imported when called.
    from solprop.driver.summary import memory_size  # noqa: PLC0415

    return memory_size(size)


def _memory_limit() -> int:
    """Return :func:`~solprop.driver.executors.pool.memory_limit`'s answer."""
    # The executors import the driver, so the pool is imported when called.
    from solprop.driver.executors.pool import memory_limit  # noqa: PLC0415

    return memory_limit()


def _read_limit() -> tuple[int | None, str]:
    """Return the machine's memory limit and ``""``, or ``None`` and why it is unknown.

    A failed query is an unknown limit, not an error of the run: the operating
    system refusing it (``ExecutorError``), or a malformed CPU-slice environment
    variable it reads (``DriverError``, a scan instance's variables). So is a limit
    of 0 B or less, which SLURM's ``--mem=0`` or an empty CPU slice can give.
    """
    try:
        limit = _memory_limit()
    except (ExecutorError, DriverError) as error:
        return None, f"the memory query failed ({error})"
    if limit <= 0:
        return None, f"the memory query returned {limit} B"
    return limit, ""


def _construction_memory(
    space: PlaneWaveGrid | FreeGrid,
    grid: TimeGrid,
    settings: SimulationSettings,
    output_planes: int = 0,
) -> ConstructionMemory:
    """Return :func:`~solprop.crystal.memory.construction_memory` for a run's settings.

    Its backend and integrator, whether that backend runs on an accelerator in
    this installation, from the build's facts (never from a free-memory figure),
    and the node chunk its pass will take (:func:`_node_chunk`); native on a host
    build holds node buffers for the nodes its pass takes on this machine
    (:func:`_native_host_nodes`), its other node rows at the chunk.

    - ``output_planes``: the planes of field the output holds at one time, which the
      start of a run counts (``_check_output_memory``); none by default, the
      bound alone.
    """
    device = _device_build(settings.backend)
    kind: Literal["field", "envelope"] = (
        "envelope" if isinstance(grid, EnvelopeGrid) else "field"
    )
    chunk = _node_chunk(space, grid, settings, kind)
    return construction_memory(
        n_columns=space.n_columns,
        n_omega=grid.n_omega,
        backend=settings.backend,
        integrator=settings.integrator,
        device=device,
        n_t=grid.n_t,
        n_to=grid.n_to,
        propagators=_native_flows(settings, device=device),
        node_chunk=chunk,
        kind=kind,
        output_planes=output_planes,
        block_nodes=_native_host_nodes(space.n_columns, grid, chunk)
        if settings.backend == "native" and not device
        else None,
    )


def _native_host_nodes(n_columns: int, grid: TimeGrid, chunk: int) -> int:
    """Return the nodes native's host pass holds node buffers for, at most `chunk`.

    Native's own decision (``solprop_native``'s ``crystal_host_nodes``), the one its
    lowering gives the problem and its pass takes as given: every thread's node block
    where the pass takes per-thread blocks in this process, otherwise the chunk. It
    reads the extents, this process's kernel width and this core's cache, never a
    workspace's execution record, so it is what the backend built in this process
    holds; a scan worker constructs its own simulation, and is checked at its own
    width. The chunk, the most the pass can hold, where the native package does not
    load or is a build without the decision (a stale extension), so that the check
    never counts fewer nodes than the pass holds.
    """
    try:
        from solprop_native._device import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
            crystal_host_nodes,
        )

        return int(crystal_host_nodes(n_columns, grid.n_to, chunk))
    except (ImportError, AttributeError):
        return chunk


def _node_chunk(
    space: PlaneWaveGrid | FreeGrid,
    grid: TimeGrid,
    settings: SimulationSettings,
    kind: Literal["field", "envelope"],
) -> int:
    """Return the node chunk the run's pass will take on the host, before translation.

    The host plan from the grid's counts and the settings' execution options
    (:func:`~solprop.backends.node_chunk.crystal_planned_chunk`), the chunk either
    backend takes on the host. 1 where the budget cannot hold one node, which the
    backend refuses itself. Native on a device build chooses its own chunk from the
    device's free memory when it is built, and counts it there.
    """
    chunk = crystal_planned_chunk(
        space.n_columns,
        grid.n_to,
        kind,
        settings.execution_options(),
        spatial=not isinstance(space, PlaneWaveGrid),
    )
    return 1 if chunk is None else chunk


def _native_flows(settings: SimulationSettings, *, device: bool) -> int:
    """Return the propagator volumes native's low-storage march holds on this route.

    The mode resolved as the native backend resolves it (SEP 24 section 4.3), less
    its test of a constant operator (``problem.flags.constant_linop``), which every
    crystal problem passes: ``"auto"`` tabulates the one flow,
    ``exp(h D / 2)``, on a host build and recomputes on a device, and
    ``"tabulate"`` holds it on either. Another backend or march holds none here.
    """
    if settings.backend != "native":
        return 0
    if not isinstance(settings.integrator, LowStorageRungeKutta):
        return 0
    mode = settings.propagator_mode
    return int(mode == "tabulate" or (mode == "auto" and not device))


def _device_march(settings: SimulationSettings) -> str | None:
    """Name the march native holds on a device, as its device check does, or None.

    ``None`` off a device build. An integrator left unnamed is the route's DOPRI5.
    """
    if settings.backend != "native" or not _device_build(settings.backend):
        return None
    integrator = settings.integrator
    if isinstance(integrator, LowStorageRungeKutta):
        held = _native_flows(settings, device=True)
        table = "a propagator table" if held else "no propagator table"
        return f"low-storage march with {table}"
    tableau = integrator.tableau if isinstance(integrator, RungeKutta) else DOPRI5
    return f"Runge-Kutta march of {tableau.n_stages} stages"


def _held_memory(
    space: PlaneWaveGrid | FreeGrid, grid: TimeGrid, settings: SimulationSettings
) -> int:
    """Return the lower bound on what a crystal run holds, bytes (SEP 8 section 6.8).

    :func:`_construction_memory`'s bound for the settings' backend and integrator:
    the one the memory check compares and the report prints.
    """
    return _construction_memory(space, grid, settings).bound


_LEFT_OUT: Final[Mapping[str, str]] = {
    "numpy_ref": (
        "it leaves out the transients, the transforms' plans, the statistics and the "
        "fields the output keeps"
    ),
    "native": (
        "it leaves out the transients, the transforms' plans, the statistics and the "
        "fields the output keeps"
    ),
    "device": (
        "on this device build it counts the host's part alone, and leaves out the "
        "transients and the fields the output keeps: the backend's own check counts "
        "what the device holds against its free memory"
    ),
}
"""What the memory refusal says its bound leaves out, by backend and on a device."""


def _row_text(name: str, size: int, samples: int) -> str:
    """Return a row of the memory refusal: per sample, or whole for a fine-grid row.

    A row is ``(name, bytes)`` (:class:`~solprop.crystal.memory.ConstructionMemory`),
    so its name says what it scales with: the node rows (``"node buffers (N
    nodes)"``, ``"node monitor rows (N nodes)"``) and the envelope grid's
    ``"carrier"`` scale with the fine grid, every other row with the samples.
    """
    if name.startswith("node ") or name == "carrier":
        return f"{name} ({_bytes_text(size)})"
    return f"{name} {size // samples} B per sample ({_bytes_text(size)})"


def _check_memory(
    space: PlaneWaveGrid | FreeGrid,
    grid: TimeGrid,
    *,
    settings: SimulationSettings,
) -> tuple[int | None, str]:
    """Refuse a run whose lower bound on held memory exceeds the machine's limit.

    The bound is the host's (:func:`_held_memory`), for the resolved settings'
    backend and integrator, compared with the host's limit alone: on a device build
    native's march is in the device's memory, which the backend's own check compares
    with the device's free memory. The output's fields are not counted here: the
    output is not known before the run, whose start counts them
    (``_check_output_memory``). Returns the limit checked against and ``""``, or
    ``None`` and why it was unknown (:func:`_read_limit`), when the check was
    skipped.
    """
    limit, unknown = _read_limit()
    if limit is not None:
        _refuse_memory(space, grid, settings, limit)
    return limit, unknown


@dataclass(frozen=True)
class _OutputHold:
    """What a run's output holds of its fields, for the memory check.

    - ``planes``: the planes of field it holds at one time, 32 B per sample each.
    - ``what``: which planes keep their field and what holds them, in words.
    - ``remedy``: how to hold fewer.
    """

    planes: int
    what: str
    remedy: str


_STORE_HOOKS: Final = ("save", "_append", "_stored_field")
"""The methods through which a plane store keeps a plane's field: where a
:class:`~solprop.output.memory.MemoryOutput` has its own, it keeps the fields in its
block."""


def _keeps_block(output: Output) -> TypeIs[MemoryOutput]:
    """Return whether `output` keeps its fields in a MemoryOutput's block of rows."""
    if not isinstance(output, MemoryOutput):
        return False
    kind = type(output)
    return all(
        getattr(kind, name) is getattr(MemoryOutput, name) for name in _STORE_HOOKS
    )


def _run_hold(
    output: Output,
    retention: FieldRetention,
    n_planes: int,
    next_plane: int | None,
) -> _OutputHold:
    """Return what a run's output holds of the fields of the planes it has left.

    - ``retention``: the rule, resolved against the run's `n_planes` saved planes,
      the entrance included.
    - ``next_plane``: on a resumed run, the index among the save positions of the
      next plane to save, which is saved plane ``next_plane + 1``; ``None`` on a
      fresh run, which saves every plane.

    A :class:`~solprop.output.memory.MemoryOutput` keeps every kept plane in its
    block to the end of the run, the block allocated whole at the first one; one
    that does not take exported fields is handed each as a new array, which it
    copies into its row, so it holds the plane being written as well. Any other
    output (a file, a callback, a store with its own ``save``, ``_append`` or
    ``_stored_field``) is counted with the plane it is writing: a file or a
    callback holds no more, and what another store keeps is its own code's choice.
    An output that says what it holds of the fields (``held_fields``, a scan's
    capture) is counted by its own answer.
    """
    first = 0 if next_plane is None else next_plane + 1
    left = n_planes - first
    kept = sum(1 for index in range(first, n_planes) if retention.keeps(index))
    verb = "keeps its field" if kept == 1 else "keep their field"
    planes = f"{kept} of {left} saved planes {verb}"
    name = type(output).__name__
    if kept == 0:
        return _OutputHold(0, planes, "")
    held_fields = getattr(output, "held_fields", None)
    if callable(held_fields):
        held, what = cast("tuple[int, str]", held_fields())
        return _OutputHold(
            held,
            f"{planes} and {what}",
            "keep fewer fields in the scan (run_scan's fields='planes' with fewer "
            "field_planes, or fields='none'), or reductions that read no field, or "
            "use fewer transverse columns or frequency bins",
        )
    fewer = (
        "keep fewer fields (fields='planes' or 'none'), or write to a file, which "
        "holds one plane at a time: run(output=path)"
    )
    if _keeps_block(output):
        if output.takes_exports:
            what = (
                f"the in-memory output ({name}) holds every one to the end of the run"
            )
            return _OutputHold(kept, f"{planes} and {what}", fewer)
        what = (
            f"{name}, a MemoryOutput that does not take exported fields, holds every "
            "one to the end of the run and the plane being written"
        )
        return _OutputHold(kept + 1, f"{planes} and {what}", fewer)
    what = f"the output ({name}) holds one plane at a time, the plane it is writing"
    return _OutputHold(1, f"{planes} and {what}", "keep no field (fields='none')")


def _check_output_memory(
    simulation: "Simulation",
    output: Output,
    request: "RunRequest",
    retention: FieldRetention,
    next_plane: int | None,
) -> None:
    """Refuse a crystal run whose output's fields take it past the memory limit.

    The run stage of the memory check, where the output is known: before the
    backend is selected, the bound of construction and the fields `output` holds
    of the planes the run has left are compared with the limit construction read,
    and :class:`DriverError` is raised where they exceed it. The planes are the
    entrance and `request`'s save positions, `retention` resolved against them;
    `next_plane` is, on a resumed run, the index among the save positions of the
    next plane to save, ``None`` on a fresh run. A
    :class:`~solprop.output.memory.MemoryOutput` holds every kept plane to the end
    of the run, and the plane being written as well where it does not take exported
    fields; any other output (a file, a callback, a store with its own ``save``,
    ``_append`` or ``_stored_field``) is counted with the plane it is writing; a
    scan's capture, by what it says it holds. A run whose limit was unknown is not
    checked.
    """
    spec = simulation.crystal
    assert spec is not None  # called for a crystal simulation alone
    if spec.memory_limit is None:
        return
    n_planes = request.observation.save_planes.size + 1
    hold = _run_hold(output, retention, n_planes, next_plane)
    _refuse_memory(
        spec.space, simulation.grid, simulation.settings, spec.memory_limit, hold=hold
    )


def _refuse_memory(
    space: PlaneWaveGrid | FreeGrid,
    grid: TimeGrid,
    settings: SimulationSettings,
    limit: int,
    *,
    assigned: bool = False,
    hold: _OutputHold | None = None,
) -> None:
    """Raise :class:`DriverError` where the settings' bound exceeds `limit`, bytes.

    What :func:`_check_memory` compares, against a limit already read: construction's,
    for settings given there or `assigned` later
    (:func:`~solprop.driver.routes.crystal.adopted_settings`). The message names the
    backend (a backend left at ``"auto"`` as that, with the reference's bound beside
    it), the bound, the two largest rows, the part held once
    translated and what the bound leaves out; for assigned settings, that the
    assignment is refused and the simulation keeps its settings.

    Then, at the start of a run (``_check_output_memory``), the output's fields,
    `hold`: a run whose bound fits but not with them is refused as such, with the
    bound, the fields' figure and what holds them. Construction and assigned
    settings give no `hold`, and `assigned` applies to the bound's refusal alone:
    the output is not known before the run.
    """
    memory = _construction_memory(space, grid, settings, hold.planes if hold else 0)
    bound = memory.bound
    if bound > limit:
        _refuse_bound(memory, settings, grid, space, limit, assigned=assigned)
    total = memory.with_output
    if hold is None or total <= limit:
        return
    backend = f"backend={settings.backend!r}"
    if not settings.backend_named:
        backend = f"backend='auto', which resolves to {settings.backend},"
    samples = (
        f"{_columns_text(space.n_columns)} x {grid.n_omega} frequency bins = "
        f"{memory.samples} samples"
    )
    machine = (
        f"this machine's memory limit of {_bytes_text(limit)} ({limit} B; the least "
        "of the physical memory, the control group's limit and the SLURM allocation)"
    )
    left_out = _LEFT_OUT[settings.backend if memory.run else "device"]
    fields = total - bound
    per_sample = fields // memory.samples
    msg = (
        f"the crystal run on {backend} would exceed {machine} with the fields its "
        f"output holds; its arrays fit: at least {_bytes_text(bound)} ({bound} B) on "
        f"{samples}, but its output does not: {hold.what}, {per_sample} B per "
        f"sample, {_bytes_text(fields)} ({fields} B), {_bytes_text(total)} "
        f"({total} B) in all. The arrays' figure is a lower bound ({left_out}): "
        f"{hold.remedy}"
    )
    raise DriverError(msg)


def _refuse_bound(
    memory: ConstructionMemory,
    settings: SimulationSettings,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    limit: int,
    *,
    assigned: bool,
) -> NoReturn:
    """Raise :class:`DriverError` for a run whose bound alone exceeds `limit`."""
    bound = memory.bound
    largest = sorted(
        (*memory.translated, *memory.run, *memory.record), key=lambda row: -row[1]
    )
    rows = ", ".join(
        _row_text(name, size, memory.samples) for name, size in largest[:2]
    )
    remedy = "use fewer transverse columns or frequency bins"
    held_by = (
        "the backend's march and the run's record" if memory.run else "the run's record"
    )
    left_out = _LEFT_OUT[settings.backend if memory.run else "device"]
    fine = sum(
        size
        for name, size in memory.run
        if name.startswith("node buffers") or name == "carrier"
    )
    if isinstance(grid, EnvelopeGrid) and fine:
        rows += (
            f"; on the envelope grid the pass's node buffers and the carrier, "
            f"{_bytes_text(fine)} on n_to = {grid.n_to} fine samples"
        )
        remedy += (
            ", or, on the envelope grid, fewer fine samples (a smaller ffac, as far "
            "as the temporal rules admit)"
        )
    march = f" and the rest by {held_by}"
    backend = f"backend={settings.backend!r}"
    if not settings.backend_named:
        # Left at "auto": named as given, and the reference beside the remedy where
        # its bound fits under the limit (its march is lower, its pass's node buffers
        # can be higher).
        backend = f"backend='auto', which resolves to {settings.backend},"
        reference = dataclasses.replace(settings, backend="numpy_ref")
        held = _held_memory(space, grid, reference)
        if held <= limit:
            remedy += (
                f"; or give SimulationSettings(backend='numpy_ref'), whose bound is "
                f"{_bytes_text(held)} ({held} B)"
            )
    subject = "the crystal run"
    if assigned:
        subject = (
            "the settings assigned to this crystal simulation are refused: the run"
        )
        remedy += ", or keep the settings the simulation holds"
    msg = (
        f"{subject} on {backend} would hold at least "
        f"{_bytes_text(bound)} ({bound} B) on {_columns_text(space.n_columns)} x "
        f"{grid.n_omega} frequency bins = {memory.samples} samples, more than this "
        "machine's memory limit of "
        f"{_bytes_text(limit)} ({limit} B; the least of the physical memory, the "
        f"control group's limit and the SLURM allocation); the largest rows: {rows}. "
        f"Of it, {_bytes_text(memory.total)} ({memory.total} B) is held once the run "
        f"is translated{march}. The figure is a lower bound ({left_out}): {remedy}"
    )
    raise DriverError(msg)


def _columns_text(count: int) -> str:
    """Return a count of transverse columns, singular for one."""
    return "1 column" if count == 1 else f"{count} columns"
