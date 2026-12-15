# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's device memory check (solprop SEP 8 section 6.8).

Before a crystal problem's workspace is built on a device, ``NativeBackend`` asks
``crystal_device_refusal`` whether the views its march holds there fit in what the
device has free now. The bytes are those of solprop's construction check for native
(``solprop.crystal.construction_memory``): the march (a Runge-Kutta pair's stages
and eight state volumes, or the low-storage march's four and the propagator volumes
it holds), the pass's scratch and its tables per sample, and per node of the chunk
the pass's buffers and the monitor's rows. A lower bound of the workspace's ledger
rows, not their sum: the scratch's alignment padding, the tables' window, crop and
gaps, the monitor's power and weights, the transforms' plans and the statistics'
views are left out, so the check never refuses a run that would fit. The device's
free memory alone is compared: nothing the host holds is added to it, and on a
device build the host's own check counts the host's part alone.
"""

from __future__ import annotations

from solprop.crystal import construction_memory
from solprop.translate.problem import PropagationProblem

__all__ = ["crystal_device_bytes", "crystal_device_refusal"]

_NODE_ROWS = frozenset({"one node of buffers", "one node of monitor rows"})
"""The construction check's rows that each node of the chunk holds once."""


def crystal_device_bytes(
    problem: PropagationProblem,
    node_chunk: int,
    *,
    integrator: object | None = None,
    propagators: int = 0,
) -> int:
    """The bytes a crystal problem's march holds on the device, at least.

    Parameters
    ----------
    problem : PropagationProblem
        The assembled crystal problem.
    node_chunk : int
        The nodes the workspace transforms at once, positive.
    integrator : object or None, optional
        The run's march. A Runge-Kutta march is passed as what carries its tableau,
        whose stages it holds, read as ``integrator.tableau``: the run's
        ``StepperSettings`` or its ``RungeKutta``. The low-storage march is passed as
        its ``LowStorageRungeKutta``, which has no tableau: a ``StepperSettings``
        always has one, and would count the low-storage march as a Runge-Kutta pair.
        ``None`` counts the least march, the low-storage one with no propagator
        volume, so that a caller that does not pass it never over-counts.
    propagators : int, optional
        The propagator volumes the low-storage march holds on the device, as
        lowered: 0 where it recomputes each flow (``"auto"`` on a device), 1 where
        it tabulates. Unread under a Runge-Kutta march.

    Returns
    -------
    int
        The construction check's native rows on a host build, its node rows taken
        `node_chunk` times: 576 B per sample under a seven-stage pair, 224 B under
        the low-storage march and 32 B more per propagator volume, and the node
        rows.
    """
    n_modes, _, n_omega = problem.shape
    memory = construction_memory(
        n_columns=n_modes,
        n_omega=n_omega,
        backend="native",
        integrator=integrator,
        n_t=problem.grids.n_t,
        n_to=problem.grids.n_to,
        propagators=propagators,
    )
    return sum(
        node_chunk * size if name in _NODE_ROWS else size for name, size in memory.run
    )


def _march_text(integrator: object | None, propagators: int) -> str:
    """Return the name of the march :func:`crystal_device_bytes` counted.

    Its stages are read as the construction check reads them, by attribute.
    """
    stages = getattr(getattr(integrator, "tableau", None), "n_stages", None)
    if stages is None:
        table = "a propagator table" if propagators else "no propagator table"
        return f"low-storage march with {table}"
    return f"Runge-Kutta march of {stages} stages"


def crystal_device_refusal(
    problem: PropagationProblem,
    node_chunk: int,
    free: int,
    *,
    integrator: object | None = None,
    propagators: int = 0,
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
    propagators : int, optional
        As :func:`crystal_device_bytes`.

    Returns
    -------
    str or None
        The refusal's message, naming the march counted, or ``None`` where
        :func:`crystal_device_bytes` fits in `free`.
    """
    needed = crystal_device_bytes(
        problem, node_chunk, integrator=integrator, propagators=propagators
    )
    if needed <= free:
        return None
    n_modes, _, n_omega = problem.shape
    march = _march_text(integrator, propagators)
    return (
        f"the crystal run would hold at least {needed} B ({needed / 2**20:.2f} MiB) "
        f"on the device, more than the {free} B ({free / 2**20:.2f} MiB) it has free "
        f"now: its {march}, scratch and tables on {n_modes} columns x {n_omega} "
        f"frequency bins and its pass's buffers and monitor rows on a chunk of "
        f"{node_chunk} nodes, a lower bound that leaves out alignment, plans and "
        "statistics; use fewer transverse columns or frequency bins, or give "
        "backend='numpy_ref'"
    )
