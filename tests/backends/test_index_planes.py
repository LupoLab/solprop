# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The reference marches on a lattice of phase planes (SEP 57 section 4.4).

The real Runge-Kutta and low-storage marches over a scripted engine and host: a trial
changes nothing and scores a norm from a list, and the planes are recorded rather than
applied, so the order of the events, the landings and the stops can be read exactly.
"""

import numpy as np
import pytest

from solprop.backends.engines import AcceptRecord
from solprop.backends.numpy_ref.marches.lattice import LatticeCursor
from solprop.backends.numpy_ref.marches.low_storage import HostLowStorageMarch
from solprop.backends.numpy_ref.marches.runge_kutta import RungeKuttaMarch
from solprop.backends.records import RungeKuttaPolicy
from solprop.exceptions import BackendError, StopRequested
from solprop.stepper import LowStorageRungeKutta, PIController
from solprop.stepper.lattice import PlaneKind, layout_lattice
from solprop.stepper.schedule import LANDING_ULPS, FixedSchedule

LENGTH = 1e-3
LATTICE = layout_lattice(0.0, LENGTH, spacing=1e-4, save_planes=[4e-4])


class _Engine:
    """A trial that keeps the state and scores the next scripted norm."""

    def __init__(self, norms=()):
        self.norms = list(norms)
        self.in_flight = False
        self.trials = []

    def trial(self, z, dz):
        self.trials.append((z, dz))
        return self.norms.pop(0) if self.norms else 0.0

    def accept(self, dz):
        return AcceptRecord()


class _Host:
    collar_quiet = False

    def is_set(self):
        return self.stop

    def __init__(self):
        self.stop = False
        self.polls = 0

    def poll_stop(self):
        self.polls += 1
        if self.stop:
            raise StopRequested(self)

    def cap(self, proposal, z):
        return proposal

    def record(self, end, dz, norm, accepted):
        pass

    def absorb(self, record):
        pass

    def stepped(self):
        pass

    def natural_stop(self, target):
        return False


def _policy():
    return RungeKuttaPolicy(
        controller=PIController(rtol=1e-6, atol=0.0),
        dz_min=1e-12,
        dz_max=LATTICE.longest_interval,
        auto_init=False,
        stretch=1.1,
        z_end=LENGTH,
        save_planes=(4e-4, LENGTH),
        interpolate=False,
        hard_kinks=(),
        breakpoints=(0.0, LENGTH),
        landing_ulps=LANDING_ULPS,
        start_growth=10.0,
        quiet_interval=None,
    )


def _cursor(events, host=None, stop_after=None):
    def apply(kind, delta, plane):
        events.append((kind, delta))
        if host is not None and stop_after is not None and len(events) == stop_after:
            host.stop = True

    return LatticeCursor(LATTICE, apply)


def test_an_adaptive_march_applies_open_middle_close_on_every_unit():
    events = []
    host = _Host()
    march = RungeKuttaMarch(
        _Engine(),
        _policy(),
        host,
        schedule=None,
        proposal=1e-4,
        lattice=_cursor(events),
    )
    march.load(0.0, 1e-4, 0)
    march.advance(4e-4)
    march.advance(LENGTH)
    kinds = [kind for kind, _ in events]
    units = int(LATTICE.units.sum())
    assert kinds == [PlaneKind.OPEN, PlaneKind.MIDDLE, PlaneKind.CLOSE] * units
    # Each plane takes its own unit's interval: units differ across the saved plane.
    assert events[0][1] == LATTICE.half_lengths[0]
    assert events[-1][1] == LATTICE.half_lengths[1]
    assert march.state.z == LENGTH
    assert march.open_unit is None


def test_a_rejected_trial_does_not_open_its_unit_again():
    events = []
    engine = _Engine(norms=[1e3, 1e3])
    march = RungeKuttaMarch(
        engine,
        _policy(),
        _Host(),
        schedule=None,
        proposal=1e-4,
        lattice=_cursor(events),
    )
    march.load(0.0, 1e-4, 0)
    march.advance(4e-4)
    assert len(engine.trials) > int(LATTICE.units[0]) * 2
    kinds = [kind for kind, _ in events]
    assert kinds.count(PlaneKind.OPEN) == int(LATTICE.units[0])


def test_a_stop_waits_for_the_unit_boundary():
    events = []
    host = _Host()
    # Raise the flag as soon as the first unit's middle plane is applied.
    march = RungeKuttaMarch(
        _Engine(),
        _policy(),
        host,
        schedule=None,
        proposal=1e-4,
        lattice=_cursor(events, host, stop_after=2),
    )
    march.load(0.0, 1e-4, 0)
    with pytest.raises(StopRequested):
        march.advance(4e-4)
    assert [kind for kind, _ in events] == [
        PlaneKind.OPEN,
        PlaneKind.MIDDLE,
        PlaneKind.CLOSE,
    ]
    # The state is the field: the march stands at the unit's end, which it closed.
    assert march.open_unit is None
    assert march.state.z == LATTICE.position(2)


def test_a_load_inside_a_unit_is_refused_and_a_boundary_opens_once():
    events = []
    march = RungeKuttaMarch(
        _Engine(),
        _policy(),
        _Host(),
        schedule=None,
        proposal=1e-4,
        lattice=_cursor(events),
    )
    with pytest.raises(BackendError, match="not a boundary"):
        march.load(LATTICE.position(1), 1e-4, 0)
    march.load(LATTICE.position(2), 1e-4, 0)
    march.advance(4e-4)
    assert events[0][0] is PlaneKind.OPEN
    assert [kind for kind, _ in events].count(PlaneKind.OPEN) == int(
        LATTICE.units[0]
    ) - 1


def test_a_replay_applies_the_planes_at_the_schedule_edges():
    events = []
    schedule = FixedSchedule.from_edges(LATTICE.edges())
    march = HostLowStorageMarch(
        _Engine(),
        LowStorageRungeKutta(),
        _Host(),
        schedule=schedule,
        proposal=1e-4,
        lattice=_cursor(events),
    )
    march.load(0.0, 1e-4, 0)
    march.advance(4e-4)
    march.advance(LENGTH)
    assert len(events) == 3 * int(LATTICE.units.sum())
    assert march.state.z == LENGTH


def test_a_step_never_crosses_a_plane():
    events = []
    cursor = _cursor(events)
    cursor.open()
    with pytest.raises(BackendError, match="never crosses"):
        cursor.committed(1.5 * LATTICE.position(1), 0.0)
    assert cursor.committed(0.5 * LATTICE.position(1), 0.0) is None
    assert cursor.committed(LATTICE.position(1), 0.0) is PlaneKind.MIDDLE
    np.testing.assert_equal(cursor.open_unit(), (0.0, LATTICE.position(2)))


def test_the_cursor_opens_a_unit_once_and_has_no_plane_past_the_last():
    events = []
    cursor = _cursor(events)
    cursor.open()
    cursor.open()
    assert [kind for kind, _ in events] == [PlaneKind.OPEN]
    cursor.plane = LATTICE.n_planes - 1
    assert cursor.next_position() is None
    assert cursor.committed(LENGTH, 0.0) is None
