# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's device memory budget (solprop SEP 8 section 6.8).

Before a crystal problem's workspace is built on a device, ``NativeBackend`` asks
``crystal_device_refusal`` whether the memory its statistics would take fits in what
the device has free now. The budget is not formed yet: no statistic it would count is
built, so nothing is refused here.
"""

from __future__ import annotations

__all__ = ["crystal_device_refusal"]


def crystal_device_refusal(problem: object, node_chunk: int, free: int) -> str | None:
    """The refusal of a crystal problem whose statistics do not fit on the device.

    Parameters
    ----------
    problem : object
        The assembled crystal problem (``PropagationProblem``).
    node_chunk : int
        The nodes the workspace transforms at once.
    free : int
        The device's free memory now, in bytes (``_core.device_free_bytes``).

    Returns
    -------
    str or None
        The refusal's message, or ``None`` where the problem fits: always ``None``
        while no statistic the budget counts is built.
    """
    del problem, node_chunk, free
    return None
