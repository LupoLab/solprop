# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The native Runge-Kutta march on a lattice of phase planes, decision for decision.

SEP 57 section 4.4: the march lands on the lattice's next plane, opens a unit before
the attempt that begins it and applies the plane a committed step lands on. solprop's
march (:class:`~solprop.backends.numpy_ref.marches.runge_kutta.RungeKuttaMarch` with
its :class:`~solprop.backends.numpy_ref.marches.lattice.LatticeCursor`) and the native
one (``rk::run``, through ``_testing.ScriptedRkMarch``) are driven by the same script of
norms, rejections among them, and must make the same trials and apply the same planes,
in the same order, to the bit: the landing rule's arithmetic is strict on both sides.
"""

import math

import numpy as np
import pytest

from backends.test_index_planes import LATTICE, LENGTH, _Engine, _Host, _policy
from solprop.backends import available
from solprop.backends.numpy_ref.marches.lattice import LatticeCursor
from solprop.backends.numpy_ref.marches.runge_kutta import RungeKuttaMarch

pytestmark = pytest.mark.skipif(
    "native" not in available(), reason="native is not installed"
)
_testing = pytest.importorskip("solprop_native._core")._testing
FRESH_WATCH = pytest.importorskip("solprop_native._march").FRESH_WATCH
lattice_record = pytest.importorskip("solprop_native._load").lattice_record

SCRIPTS = {
    "quiet": [0.3] * 64,
    "rejections inside units": [0.3, 2.0, 0.4, 0.6, 5.0, 0.2, 0.9, 1.5, 0.1] * 12,
    "a growing proposal": [1e-3] * 64,
}
"""Each script's noise, one per attempt, longer than either march takes: an attempt
scores its noise times the model norm ``(dz / H0) ** power``, as the decision corpus's
harness forms it, so that a step clipped short of a plane scores less."""

H0 = 2e-4
"""The model norm's unit step, m."""

POWER = float(_policy().controller.estimator_order + 1)
"""The model norm's power, the controller's equivalent norm's."""

TARGETS = (4e-4, LENGTH)
"""The saved planes the marches advance to, one call after the other."""


def _reference(norms):
    """The reference's events: each trial ``(z, dz)``, each plane ``(kind, delta)``."""
    events = []

    class Engine(_Engine):
        def trial(self, z, dz):
            events.append(("trial", z, dz))
            return super().trial(z, dz) * (dz / H0) ** POWER

    def apply(kind, delta, plane):
        del plane
        events.append(("plane", int(kind), delta))

    march = RungeKuttaMarch(
        Engine(norms),
        _policy(),
        _Host(),
        schedule=None,
        proposal=1e-4,
        lattice=LatticeCursor(LATTICE, apply),
    )
    march.load(0.0, 1e-4, 0)
    for target in TARGETS:
        march.advance(target)
    return events, march.state.z


def _bounds(target):
    return {
        "target": target,
        "quiet": False,
        "host_step": 0,
        "monitor": False,
        "first_check": False,
        "check_interval": 0.0,
        "last_check": 0.0,
        "read_at": None,
        "read_spacing": math.inf,
        "step_cap": math.inf,
        "max_attempts": 1000,
        "max_seconds": 60.0,
        "replay": False,
        "slack": 0.0,
    }


def _native(norms):
    """The native march's events and its end, through the scripted engine."""
    march = _testing.ScriptedRkMarch(
        _policy(),
        np.asarray(norms, dtype=np.float64),
        H0,
        np.empty(0),
        np.empty(0),
        lattice_record(LATTICE),
    )
    state = {
        "z": 0.0,
        "proposal": 1e-4,
        "norms": [],
        "watch": dict(FRESH_WATCH),
        "cursor": 0,
        "lattice": {"plane": 0, "opened": False},
    }
    reached = 0  # the solprop enum's `reached`
    for target in TARGETS:
        result = march.run(state, _bounds(target))
        assert result["reason"] == reached, result["message"]
        state = result["state"]
    events = [
        ("plane", entry["plane"], entry["delta"])
        if "plane" in entry
        else ("trial", entry["z"], entry["dz"])
        for entry in march.log()
    ]
    return events, state


@pytest.mark.parametrize("name", list(SCRIPTS))
def test_the_native_march_lands_and_applies_the_planes_as_the_reference(name):
    """Every trial and every plane, in order, to the bit (class P: the decisions)."""
    norms = SCRIPTS[name]
    expected, z_end = _reference(norms)
    events, state = _native(norms)
    assert events == expected
    assert state["z"] == z_end
    assert state["lattice"] == {"plane": LATTICE.n_planes - 1, "opened": False}
    kinds = [event[1] for event in events if event[0] == "plane"]
    assert kinds == [0, 1, 2] * int(LATTICE.units.sum())
    trials = sum(event[0] == "trial" for event in events)
    if name == "rejections inside units":
        # Rejected attempts inside open units: more trials than intervals.
        assert trials > LATTICE.n_planes - 1
