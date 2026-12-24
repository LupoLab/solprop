# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""What the installed build's execution space decides for a backend.

The build facts a backend reads once, whether the build runs on an accelerator, the
node chunk the native problem is built with (solprop SEP 47 section 6.5, issue #361),
what an accelerator has left for it and for the transforms' work area once the march's
own arrays are counted (issue #991), and the low-storage march's resident flow volumes.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import types
from collections.abc import Mapping
from importlib.metadata import version

from solprop.backends.memory import (
    adams_memory,
    low_storage_flows,
    low_storage_stage_register,
    march_memory,
)
from solprop.backends.node_chunk import (
    FREE_COLUMN_BUFFERS,
    NodeChunkPlan,
    plan_node_chunk,
)
from solprop.backends.session import ExecutionOptions
from solprop.exceptions import BackendError
from solprop.stepper.low_storage import LowStorageRungeKutta
from solprop.stepper.settings import StepperSettings
from solprop.translate.problem import PropagationProblem

from . import _core, build_info

__all__ = [
    "DEVICE_BUDGET_SHARE",
    "DEVICE_HEADROOM_SHARE",
    "DEVICE_PLANE_WORK_SHARE",
    "_build_facts",
    "_low_storage_flows",
    "_on_device",
    "_resident_flows",
    "crystal_host_blocks",
    "crystal_host_nodes",
    "device_node_chunk",
    "device_plane_limit",
    "device_resident_bytes",
    "device_transform_limit",
    "native_node_chunk",
    "native_transform_limits",
]


@dataclasses.dataclass(frozen=True)
class _BuildFacts:
    """The parts of a backend's metadata that are fixed for the process."""

    info: Mapping[str, object]
    solprop_version: str
    device_team_size: int
    device_reduction_size: int


@functools.cache
def _build_facts() -> _BuildFacts:
    """Return the build record and the installed solprop version, read once.

    Reading them costs about a millisecond (the package metadata lookup and the native
    record), which a per-plane metadata record paid at every saved plane.
    """
    native_record = {
        key: value for key, value in _core.build_record().items() if value is not None
    }
    return _BuildFacts(
        info=types.MappingProxyType(dataclasses.asdict(build_info())),
        solprop_version=version("solprop"),
        device_team_size=int(native_record["device_team_size"]),
        device_reduction_size=int(native_record["device_reduction_size"]),
    )


def _on_device() -> bool:
    """Return whether the installed build executes on an accelerator."""
    return _build_facts().info["device_backend"] != "none"


DEVICE_BUDGET_SHARE = 4
"""The share of the accelerator's free bytes an automatic plan budgets: one quarter.

The budget is spent on the host plan's conservative inventory (twenty column buffers a
Cartesian column, about three times the live buffers, solprop issue #349), so the live
space-domain buffers take near a twelfth of the free bytes, leaving the rest for the
state and the march's registers."""

DEVICE_HEADROOM_SHARE = 50
"""The share of the accelerator's free bytes kept clear of every plan: one fiftieth.

What the device's runtime and its transform library take beside the arrays a ledger
names (2.8 GiB of a 141 GB card), so that a layout planned to fit does fit."""

DEVICE_PLANE_WORK_SHARE = 8
"""The share of what the march leaves for the planes' transforms to work in: an eighth.

cuFFT's work area for a Cartesian state's planes, transformed as one batch, is the
state's own size at some plane sizes (768 and 1000 points a side among them, not 256,
512 or 1024); in slabs of the planes it is a slab's share of that (solprop issue #991).
An eighth of what is left keeps the slabs few and leaves the node chunk its quarter of
the rest."""


def device_resident_bytes(
    problem: PropagationProblem, stepper: StepperSettings | None
) -> int:
    """Return the bytes a device run's own state-sized arrays take.

    The state, a separable geometry's transverse scratch, the march's registers,
    stages or histories (:func:`solprop.backends.memory.march_memory` and
    :func:`~solprop.backends.memory.adams_memory`, with the low-storage march's stage
    register and flow volumes as this backend holds them on a device) and the noise.
    They are allocated after the node chunk is chosen, so the chunk's rule counts
    them first (solprop issue #991): a quarter of the free bytes is otherwise taken
    from memory the march is about to fill.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The validated problem.
    stepper : solprop.stepper.settings.StepperSettings or None
        The run's stepper section; without one only the state, the scratch and the
        noise are counted.

    Returns
    -------
    int
        The bytes, at least one state's.
    """
    state = 16 * math.prod(problem.shape)
    geometry = problem.transform.geometry
    scratch = 0
    if geometry is not None and geometry.kind == "slab":
        scratch = 16 * problem.transform.n_nodes * math.prod(problem.shape[1:])
    elif problem.linear.separable is not None:
        scratch = state
    noise = state if problem.flags.has_noise else 0
    if stepper is None:
        return state + scratch + noise
    rows = march_memory(
        problem, stepper, tabulating=stepper.propagator_mode == "tabulate"
    )
    if isinstance(stepper.integrator, LowStorageRungeKutta):
        flows = _resident_flows(
            low_storage_flows(problem, stepper), stepper, device=True
        )
        rows["propagators"] = flows * state
        if not low_storage_stage_register(problem, "native"):
            rows["register_stage"] = 0
    history = sum(adams_memory(problem, stepper).values())
    return state + scratch + noise + sum(rows.values()) + history


def _volume_transform_candidate(problem: PropagationProblem) -> bool:
    """Return whether free space's rank-3 Kerr transform may apply to `problem`.

    A superset of the engine's own conditions (an envelope on a Cartesian grid whose
    time grid the spectrum fills, with an instantaneous response alone), used only to
    reserve the transform's work area of one state before the node chunk takes its
    share; the engine decides the path.
    """
    geometry = problem.transform.geometry
    grids = problem.grids
    return (
        geometry is not None
        and geometry.kind == "free"
        and problem.grid_kind == "envelope"
        and grids.n_to == problem.shape[2]
        and not problem.flags.has_raman
        and not problem.flags.has_plasma
    )


def _left(free: int, resident: int) -> int:
    """Return the device bytes left once the run's own arrays and the headroom go."""
    return free - resident - free // DEVICE_HEADROOM_SHARE


def _work_reserve(problem: PropagationProblem, planned: int, left: int) -> int:
    """Return the bytes kept for the transforms' shared work area out of `left`.

    One state where the rank-3 transform may apply and the host plan's chunk fits
    beside it; otherwise the planes' share on a Cartesian grid, and nothing on the
    other geometries, whose transforms share no work area.
    """
    geometry = problem.transform.geometry
    if geometry is None or geometry.kind != "free" or left <= 0:
        return 0
    state = 16 * math.prod(problem.shape)
    if _volume_transform_candidate(problem) and left - state >= _chunk_bytes(
        problem, planned
    ):
        return state
    return left // DEVICE_PLANE_WORK_SHARE


def _chunk_bytes(problem: PropagationProblem, chunk: int) -> int:
    """Return the host plan's inventory for `chunk` Cartesian or planar columns.

    Twenty complex buffers a column
    (:data:`solprop.backends.node_chunk.FREE_COLUMN_BUFFERS`), about three times the
    live buffers, which leaves room for the row transforms' own work areas. Zero on
    the other geometries, whose transforms share no work area.
    """
    geometry = problem.transform.geometry
    if geometry is None or geometry.kind not in ("free", "slab"):
        return 0
    return chunk * FREE_COLUMN_BUFFERS * 16 * problem.shape[1] * problem.grids.n_to


def device_transform_limit(
    problem: PropagationProblem, chunk: int, free: int | None, *, resident: int
) -> int | None:
    """Return the bytes a device may give the transforms' shared work area.

    Free space's rank-3 Kerr transform needs a work area of the whole state's size
    beside the state (solprop issue #991). It is held only where that fits: within
    the free bytes less the run's own arrays (`resident`), the node chunk's buffers
    and :data:`DEVICE_HEADROOM_SHARE`'s share. Past the limit the engine takes the
    planes' transforms and the chunked rows, whose work area is small.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The validated problem.
    chunk : int
        The node chunk the problem is built with.
    free : int or None
        The accelerator's free bytes, or ``None`` where none is known.
    resident : int
        The run's own state-sized bytes (:func:`device_resident_bytes`).

    Returns
    -------
    int or None
        The limit in bytes, zero or more; ``None`` (no limit) where `free` is unknown.
    """
    if free is None:
        return None
    return max(0, _left(free, resident) - _chunk_bytes(problem, chunk))


def device_plane_limit(free: int | None, *, resident: int) -> int | None:
    """Return the bytes a device's plane transforms may take of the work area.

    :data:`DEVICE_PLANE_WORK_SHARE`'s share of the free bytes less the run's own
    arrays and the headroom. Where the whole batch of a Cartesian state's planes
    needs more, the engine transforms a slab of them at a time (solprop issue #991);
    where a rank-3 plan is held, the planes share its work area whatever this says.

    Parameters
    ----------
    free : int or None
        The accelerator's free bytes, or ``None`` where none is known.
    resident : int
        The run's own state-sized bytes (:func:`device_resident_bytes`).

    Returns
    -------
    int or None
        The limit in bytes, zero or more; ``None`` (no limit) where `free` is unknown.
    """
    if free is None:
        return None
    return max(0, _left(free, resident)) // DEVICE_PLANE_WORK_SHARE


def device_node_chunk(
    problem: PropagationProblem,
    planned: int,
    free: int | None,
    *,
    resident: int = 0,
) -> int:
    """Return the node chunk a device build takes when no budget or chunk is given.

    solprop issue #361: on a device a node chunk is a kernel launch, and fewer, larger
    launches are faster: one chunk took 0.74-0.92 of the default's time on AMD Instinct
    MI300X spatial routes (SEP 47 Part II), at the cost of space-domain buffers for
    every node at once. So an automatic plan budgets :data:`DEVICE_BUDGET_SHARE`'s share
    of the device bytes that will be free once the run's own arrays exist (`resident`,
    and the transforms' shared work area: one state where a rank-3 transform may apply
    and fits, else the planes' share, :data:`DEVICE_PLANE_WORK_SHARE`; solprop issue
    #991), through the host plan's own rule and response admissions
    (:func:`solprop.backends.node_chunk.plan_node_chunk`): one chunk wherever that fits,
    otherwise the largest that does, and never fewer nodes than the host plan's chunk
    at the route's default budget. It is consulted only for an automatic plan: an
    explicit budget or chunk always wins. It runs at backend construction, after the
    translation, so no device runtime starts before a scan spawns its workers.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The validated problem.
    planned : int
        The host plan's chunk at the default budget
        (:func:`solprop.backends.node_chunk.plan_node_chunk`).
    free : int or None
        The accelerator's free bytes, or ``None`` where none is known.
    resident : int, optional
        The run's own state-sized bytes (:func:`device_resident_bytes`), allocated
        after the chunk is chosen. Zero counts none.

    Returns
    -------
    int
        The device's chunk, between 1 and the node count.
    """
    if free is None:
        return planned
    left = _left(free, resident)
    left -= _work_reserve(problem, planned, left)
    budget = max(1, left // DEVICE_BUDGET_SHARE)
    try:
        roomy = plan_node_chunk(problem, ExecutionOptions(node_budget=budget))
    except BackendError:
        # A quarter of the free bytes cannot hold one node: the default plan stands,
        # and its own allocation reports what does not fit.
        return planned
    return max(planned, roomy.chunk)


def crystal_host_blocks(n_nodes: int, n_to: int, node_chunk: int) -> dict[str, int]:
    """Return native's crystal node blocks for a problem's extents on this host.

    The one decision both the lowering (the problem's ``crystal.host_block`` and
    ``host_buffers``, which the pass takes as given) and the driver's memory check
    read (``CrystalSource``, ``crystal_host_blocks``): per-thread blocks of
    ``block`` nodes, ``buffers`` of them held at once, at this process's kernel width
    and this core's level-2 cache, or all zero for the chunked pass. No workspace's
    CPU execution record enters it, so a record given to a backend, a stage-2
    refinement or a refreshed profile changes what the pass holds not at all. All
    zero on a device build.

    Parameters
    ----------
    n_nodes : int
        The transverse nodes (columns), positive.
    n_to : int
        The fine (oversampled) time samples, positive.
    node_chunk : int
        The pass's node chunk, between 1 and `n_nodes`.

    Returns
    -------
    dict of str to int
        ``fused`` (0 or 1), ``block`` and ``buffers``.
    """
    found = _core.crystal_host_blocks(n_nodes, n_to, node_chunk)
    return {name: int(found[name]) for name in ("fused", "block", "buffers")}


def crystal_host_nodes(n_nodes: int, n_to: int, node_chunk: int) -> int:
    """Return the nodes native's crystal pass holds node buffers for on this host.

    Every thread's block, ``buffers * block``, under :func:`crystal_host_blocks`'
    node blocks, otherwise the chunked pass's `node_chunk`.

    Parameters
    ----------
    n_nodes : int
        The transverse nodes (columns), positive.
    n_to : int
        The fine (oversampled) time samples, positive.
    node_chunk : int
        The pass's node chunk, between 1 and `n_nodes`.

    Returns
    -------
    int
        The nodes held, at most `node_chunk`.
    """
    blocks = crystal_host_blocks(n_nodes, n_to, node_chunk)
    return blocks["buffers"] * blocks["block"] if blocks["fused"] else node_chunk


def native_node_chunk(
    problem: PropagationProblem,
    plan: NodeChunkPlan,
    *,
    device: bool,
    stepper: StepperSettings | None = None,
) -> int:
    """Lower the host node-chunk plan to the chunk this backend executes.

    A device build's automatic plan goes through :func:`device_node_chunk`. The chunk
    is then bounded by the node count, and on the hybrid planar kind made whole y rows,
    as many as it holds and at least one, which is solprop's reference's own blocking.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The validated problem.
    plan : solprop.backends.node_chunk.NodeChunkPlan
        The host plan.
    device : bool
        Whether this build executes on an accelerator.
    stepper : solprop.stepper.settings.StepperSettings, optional
        The run's stepper section, which says what the march holds on the device
        (:func:`device_resident_bytes`).

    Returns
    -------
    int
        The chunk the native problem is built with.
    """
    chunk = plan.chunk
    if device and plan.automatic:
        chunk = device_node_chunk(
            problem,
            chunk,
            _core.available_device_memory(),
            resident=device_resident_bytes(problem, stepper),
        )
    chunk = min(chunk, problem.transform.n_nodes)
    geometry = problem.transform.geometry
    if geometry is not None and geometry.kind == "slab":
        n_x, n_y = geometry.shape
        chunk = min(n_y, max(1, chunk // n_x)) * n_x
    return chunk


def native_transform_limits(
    problem: PropagationProblem,
    chunk: int,
    *,
    device: bool,
    stepper: StepperSettings | None = None,
) -> tuple[int | None, int | None]:
    """Return the transform work area's two limits this backend lowers.

    A device build's are :func:`device_transform_limit` and
    :func:`device_plane_limit` at the device's free bytes; a CPU build shares no work
    area and has neither.

    Parameters
    ----------
    problem : solprop.translate.problem.PropagationProblem
        The validated problem.
    chunk : int
        The chunk the native problem is built with (:func:`native_node_chunk`).
    device : bool
        Whether this build executes on an accelerator.
    stepper : solprop.stepper.settings.StepperSettings, optional
        The run's stepper section.

    Returns
    -------
    whole : int or None
        The whole work area's limit in bytes, which a rank-3 plan must fit, or
        ``None``.
    planes : int or None
        The planes' own limit in bytes, or ``None``.
    """
    if not device:
        return None, None
    free = _core.available_device_memory()
    resident = device_resident_bytes(problem, stepper)
    return (
        device_transform_limit(problem, chunk, free, resident=resident),
        device_plane_limit(free, resident=resident),
    )


def _low_storage_flows(
    problem: PropagationProblem, stepper: StepperSettings, *, device: bool
) -> int | None:
    """Return the low-storage march's flow volumes, or None for another march.

    The flows solprop's estimate counts (solprop kernel schema 32) -- except that a
    device build recomputes under ``"auto"``, where the estimate's CPU count
    over-states it by the table. A device's input crosses the state's layout through
    tiles; a CPU's has its own.
    """
    if not isinstance(stepper.integrator, LowStorageRungeKutta):
        return None
    return _resident_flows(low_storage_flows(problem, stepper), stepper, device=device)


def _resident_flows(flows: int, stepper: StepperSettings, *, device: bool) -> int:
    """Return the flow volumes the native state holds for a CPU's count `flows`.

    A device build recomputes under ``"auto"`` and holds none
    (:class:`~solprop.backends.records.LowStorageSettings` counts a CPU's).
    """
    return 0 if device and stepper.propagator_mode == "auto" else flows
