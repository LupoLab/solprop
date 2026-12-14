# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's device memory check (solprop SEP 8 section 6.8).

Before a crystal problem's workspace is built on a device, ``NativeBackend`` asks
``crystal_device_refusal`` whether the views its march holds there fit in what the
device has free now. The bytes are those of solprop's construction check for native
(``solprop.crystal.construction_memory``): the march, the pass's scratch and its
tables per sample, and per node of the chunk the pass's buffers and the monitor's
rows. A lower bound of the workspace's ledger rows, not their sum: the scratch's
alignment padding, the tables' window, crop and gaps, the monitor's power and
weights, the transforms' plans and the statistics' views are left out, so the check
never refuses a run that would fit. The device's free memory alone is compared:
nothing the host holds is added to it, and on a device build the host's own check
counts the host's part alone.
"""

from __future__ import annotations

from solprop.crystal import construction_memory
from solprop.translate.problem import PropagationProblem

__all__ = ["crystal_device_bytes", "crystal_device_refusal"]

_NODE_ROWS = frozenset({"one node of buffers", "one node of monitor rows"})
"""The construction check's rows that each node of the chunk holds once."""


def crystal_device_bytes(
    problem: PropagationProblem, node_chunk: int, *, integrator: object | None = None
) -> int:
    """The bytes a crystal problem's march holds on the device, at least.

    Parameters
    ----------
    problem : PropagationProblem
        The assembled crystal problem.
    node_chunk : int
        The nodes the workspace transforms at once, positive.
    integrator : object or None, optional
        What carries the run's tableau, whose stages the march holds: the run's
        ``StepperSettings`` or its ``RungeKutta``, read as ``integrator.tableau``.
        ``None`` counts the fewest stages a tableau has, two, so that a caller that
        does not pass it never over-counts.

    Returns
    -------
    int
        The construction check's native rows on a host build, its node rows taken
        `node_chunk` times.
    """
    n_modes, _, n_omega = problem.shape
    memory = construction_memory(
        n_columns=n_modes,
        n_omega=n_omega,
        backend="native",
        integrator=integrator,
        n_t=problem.grids.n_t,
        n_to=problem.grids.n_to,
    )
    return sum(
        node_chunk * size if name in _NODE_ROWS else size for name, size in memory.run
    )


def crystal_device_refusal(
    problem: PropagationProblem,
    node_chunk: int,
    free: int,
    *,
    integrator: object | None = None,
) -> str | None:
    """The refusal of a crystal problem whose march does not fit on the device.

    Parameters
    ----------
    problem : PropagationProblem
        The assembled crystal problem.
    node_chunk : int
        The nodes the workspace transforms at once, positive.
    free : int
        The device's free memory now, in bytes (``_core.available_device_memory``,
        0 for its ``None`` on a host build). A device that reports none is refused,
        never passed.
    integrator : object or None, optional
        As :func:`crystal_device_bytes`.

    Returns
    -------
    str or None
        The refusal's message, or ``None`` where :func:`crystal_device_bytes` fits in
        `free`.
    """
    needed = crystal_device_bytes(problem, node_chunk, integrator=integrator)
    if needed <= free:
        return None
    n_modes, _, n_omega = problem.shape
    return (
        f"the crystal run would hold at least {needed} B ({needed / 2**20:.2f} MiB) "
        f"on the device, more than the {free} B ({free / 2**20:.2f} MiB) it has free "
        f"now: its march, scratch and tables on {n_modes} columns x {n_omega} "
        f"frequency bins and its pass's buffers and monitor rows on a chunk of "
        f"{node_chunk} nodes, a lower bound that leaves out alignment, plans and "
        "statistics; use fewer transverse columns or frequency bins, or give "
        "backend='numpy_ref'"
    )
