# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""The crystal route's absorbed-energy account on native (SEP 8).

**The refusals** (section 11). Native does not keep the route's absorbed-energy
account: ``absorbed_energy`` is refused by name where the request is lowered and, with
that refusal bypassed, by the workspace at the run's start. A session's start and a
timing probe each ask the account's refusal with their start's resume flag.
"""

import re
from typing import Any

import pytest

from backends.crystal_cases import make_crystal_problem
from sessions.runs import run
from solprop.backends.session import Start
from solprop.exceptions import BackendError
from solprop.stats import StatsSpec

solprop_native = pytest.importorskip("solprop_native")
from solprop_native import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    NativeBackend,
    backend,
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


def test_the_account_is_refused_by_name_until_built(monkeypatch):
    problem, request = make_crystal_problem("plane_wave")
    asked = request.for_run(stats=StatsSpec(names=("absorbed_energy",)))
    reason = lowering.crystal_refusal(problem, asked)
    assert reason is not None
    assert reason.startswith(
        "solprop-native's crystal route does not run statistics ('absorbed_energy',)"
    )
    assert native_session.refusal(problem, asked) == reason
    _bypassed(monkeypatch)
    native = NativeBackend(problem, request)
    try:
        refused: Any = pytest.raises(
            (ValueError, BackendError),
            match=re.escape(f"the statistic `absorbed_energy` {NATIVE}"),
        )
        with refused:
            run(native, problem, asked)
    finally:
        native.close()


def test_a_start_asks_the_account_s_refusal_with_its_resume_flag(monkeypatch):
    """The session's start and the timing probe each ask the account's refusal, with
    their start's resume flag, and raise what it returns by name."""
    problem, request = make_crystal_problem("plane_wave")
    asked: list[bool] = []

    def refusal(_problem: object, _request: object, resume: bool) -> str:
        asked.append(resume)
        return "the account's refusal"

    monkeypatch.setattr(native_session, "_crystal_ledger_refusal", refusal)
    monkeypatch.setattr(backend, "_crystal_ledger_refusal", refusal)
    native = NativeBackend(problem, request)
    try:
        with pytest.raises(BackendError, match="the account's refusal"):
            run(native, problem, request)
        with pytest.raises(BackendError, match="the account's refusal"):
            native.timing_probe(Start.entrance(problem))
    finally:
        native.close()
    assert asked == [False, False]
