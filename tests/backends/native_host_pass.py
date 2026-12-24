# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's host pass on native, forced for a test.

Native's ``CrystalSource`` takes per-thread node blocks or the chunked pass by a rule
that reads the machine's threads and cache (``crystal_node_blocks``). A test that
needs one form whatever the machine forces it here, through the private test hook
``_testing.set_crystal_host_pass``. The hook mirrors ``CrystalHostPass``: a mode, a
block, a cache and a width, each 0 for the rule's. The default, ``"automatic"`` with
no forced value, takes the blocks the lowering gave the problem.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal


@contextmanager
def host_pass(
    mode: Literal["automatic", "chunked", "fused"],
    *,
    block: int = 0,
    l2_bytes: int = 0,
    threads: int = 0,
) -> Iterator[None]:
    """Build native workspaces in the block with this host pass, then the one before.

    Parameters
    ----------
    mode : {"automatic", "chunked", "fused"}
        The pass: the rule's choice, the chunked pass, or node blocks.
    block, l2_bytes, threads : int, optional
        A forced block, cache and width; 0, the default, takes the rule's.

    Yields
    ------
    None
        Control, with the pass forced for every workspace built meanwhile.
    """
    # Optional wheel: absent from the base environment.
    from solprop_native._core import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
        _testing,
    )

    before = _testing.crystal_host_pass()
    _testing.set_crystal_host_pass(mode, block, l2_bytes, threads)
    try:
        yield
    finally:
        _testing.set_crystal_host_pass(
            before["mode"], before["block"], before["l2_bytes"], before["threads"]
        )
