# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""The crystal route's boundary monitor and analytic flux on native (SEP 8).

**The refusals** (section 11). Native does not run the route's boundary monitor nor
the analytic flux read from it: each is refused by name where the request is lowered
and, with those refusals bypassed, by the workspace at the run's start.
"""

import dataclasses
import re
from collections.abc import Callable
from typing import Any

import pytest

from backends.crystal_cases import GRID, make_crystal_problem
from sessions.runs import run
from solprop.exceptions import BackendError
from solprop.monitor import BoundaryCheck, BoundaryMonitor
from solprop.stats import StatsSpec
from solprop.translate.run_request import RunRequest

solprop_native = pytest.importorskip("solprop_native")
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _lowering as lowering,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _statistics as native_statistics,
)
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    session as native_session,
)

NATIVE = "is not run on the crystal route by solprop-native"
"""The native workspace's refusal, after the feature's name."""


def _bypassed(monkeypatch) -> None:
    """Bypass the session's and the lowering's refusals and the adapter's own check of
    the names, so that the request reaches the workspace's start."""
    monkeypatch.setattr(native_session, "crystal_refusal", lambda *_: None)
    monkeypatch.setattr(lowering, "crystal_refusal", lambda *_: None)
    monkeypatch.setattr(native_statistics, "uncovered", lambda *_: ())


def _with_monitor(request: RunRequest) -> RunRequest:
    monitor = BoundaryMonitor.build(GRID, None, BoundaryCheck())
    return dataclasses.replace(
        request, boundary=dataclasses.replace(request.boundary, monitor=monitor)
    )


MONITOR: dict[str, tuple[Callable[[RunRequest], RunRequest], str, str]] = {
    "monitor": (
        _with_monitor,
        "a boundary monitor or transverse edge (boundary.monitor is set)",
        "a boundary monitor",
    ),
    "analytic_flux": (
        lambda request: request.for_run(stats=StatsSpec(names=("analytic_flux",))),
        "statistics ('analytic_flux',)",
        "the statistic `analytic_flux`",
    ),
}
"""The request that asks for each, the lowering's refusal and the workspace's."""


@pytest.mark.parametrize("name", MONITOR)
def test_the_boundary_monitor_and_analytic_flux_are_refused_by_name_until_built(
    name: str, monkeypatch
):
    problem, request = make_crystal_problem("plane_wave")
    change, message, feature = MONITOR[name]
    asked = change(request)
    reason = lowering.crystal_refusal(problem, asked)
    assert reason is not None
    assert reason.startswith(f"solprop-native's crystal route does not run {message}")
    assert native_session.refusal(problem, asked) == reason
    _bypassed(monkeypatch)
    native = NativeBackend(problem, request)
    try:
        refused: Any = pytest.raises(
            (ValueError, BackendError), match=re.escape(f"{feature} {NATIVE}")
        )
        with refused:
            run(native, problem, asked)
    finally:
        native.close()
