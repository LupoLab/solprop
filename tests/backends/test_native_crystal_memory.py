# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's device memory budget on native (SEP 8 section 6.8).

The device's free memory crosses as ``_core.device_free_bytes`` (zero on a host
build); ``NativeBackend`` asks ``_memory.crystal_device_refusal`` about a crystal
problem on a device build, before its workspace is built, with that count.
"""

import pytest

from backends.crystal_cases import make_crystal_problem
from solprop.backends.registry import available
from solprop.exceptions import BackendError

solprop_native = pytest.importorskip("solprop_native")

from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _core,  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    backend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _memory as memory,
)


def _on_device() -> bool:
    """Whether the installed native build executes on an accelerator."""
    if "native" not in available():
        return False
    return solprop_native.build_info().device_backend != "none"


@pytest.mark.skipif(_on_device(), reason="a device build reports its free memory")
def test_device_free_bytes_is_zero_on_a_host_build():
    free = _core.device_free_bytes()
    assert isinstance(free, int)
    assert free == 0


@pytest.mark.gpu
def test_device_free_bytes_is_positive_on_a_device():
    if not _on_device():
        pytest.skip("the installed solprop-native build has no accelerator backend")
    free = _core.device_free_bytes()
    assert isinstance(free, int)
    assert free > 0


def test_the_budget_refuses_nothing_yet():
    problem, _ = make_crystal_problem("line")
    assert memory.crystal_device_refusal(problem, 7, 0) is None
    assert memory.crystal_device_refusal(problem, 7, 2**40) is None


def test_a_crystal_problem_on_a_device_asks_the_budget_before_its_workspace(
    monkeypatch,
):
    """The call site, with the build's facts patched to a device and the route's own
    refusal of a device build lifted. While ``_CRYSTAL_ON_DEVICE`` is ``False`` that
    refusal precedes the call on every device build, so the call is unreachable but
    through the private constant. The budget is asked with the backend's node chunk
    and the device's free count, and its refusal is raised by name before any
    workspace is built; the count is read whatever it is (a zero does not decide)."""
    problem, request = make_crystal_problem("line")
    asked: list[tuple[object, int, int]] = []

    def refusal(problem: object, node_chunk: int, free: int) -> str:
        asked.append((problem, node_chunk, free))
        return "the crystal statistics do not fit"

    def no_workspace(*_: object) -> None:
        msg = "a workspace was built"
        raise AssertionError(msg)

    monkeypatch.setattr(backend, "_CRYSTAL_ON_DEVICE", True)
    monkeypatch.setattr(backend, "_on_device", lambda: True)
    monkeypatch.setattr(backend, "crystal_device_refusal", refusal)
    monkeypatch.setattr(backend._core, "Workspace", no_workspace)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(backend._core, "device_free_bytes", lambda: 0)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(BackendError, match="the crystal statistics do not fit"):
        backend.NativeBackend(problem, request)
    assert len(asked) == 1
    held, chunk, free = asked[0]
    assert held is problem
    assert isinstance(chunk, int)
    assert chunk >= 1
    assert free == 0
