# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Saved planes, statistics, stops and resume on a lattice of phase planes (V16).

SEP 57 section 4.4: the state is the field only at a unit's boundary, every saved plane
is one, the periodic statistics are counted in units, and a run that fails inside a
unit falls back as one that abandons a low-storage step does. A run here is the fibre
of SEP 57 on a 200-point radial grid over twelve intervals, replayed on the lattice's
own schedule by the low-storage march, so that two runs that take the same steps can
be compared to rounding.
"""

import threading

import numpy as np
import pytest
from numpy.testing import assert_allclose

from index_profile_cases import FIBRE, INDEX, SPACE, mode_launch, unframed
from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.grid import EnvelopeGrid
from solprop.log import NullReporter
from solprop.output.hdf5 import open_file
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.stepper import LowStorageRungeKutta

pytestmark = pytest.mark.medium

SPACING = 25e-6
LENGTH = 12 * SPACING
GRID = EnvelopeGrid.from_limits(LENGTH, 1064e-9, (1000e-9, 1130e-9), 1e-12)


def _simulation(save_planes, *, stats=None):
    field, _ = mode_launch(GRID, [0, 1, 2], [0, 1, 2])
    settings = SimulationSettings(
        save_planes=save_planes,
        backend="numpy_ref",
        index_planes=SPACING,
        integrator=LowStorageRungeKutta(),
        boundary_check=None,
        stats=stats,
    )
    return Simulation.from_free(
        GRID,
        SPACE,
        SpatialMedium(INDEX, profile=FIBRE),
        [],
        field,
        settings=settings,
        noise=None,
        absorber=False,
        frame=unframed(GRID),
    )


def test_saved_planes_on_the_lattice_leave_the_end_unchanged():
    planes = [4 * SPACING, 8 * SPACING, LENGTH]
    saved = _simulation(planes).run()
    single = _simulation([LENGTH]).run()
    # The planes are unit boundaries of both lattices, whose positions agree to the
    # rounding of a segment's interval; the ends agree to the rounding of the run.
    end, reference = saved.plane_field(-1), single.plane_field(-1)
    assert_allclose(end, reference, rtol=0, atol=1e-13 * np.max(np.abs(reference)))


def test_periodic_statistics_are_counted_in_units_and_change_nothing():
    stats = StatsSpec(names=("energy",), periodic=("energy",), period=2)
    observed = _simulation([LENGTH], stats=stats).run()
    quiet = _simulation([LENGTH], stats=StatsSpec(names=("energy",))).run()
    rows = observed["step_stats/z"]
    # Six units over twelve intervals, a row every second unit: at its boundary.
    assert_allclose(rows, [4 * SPACING, 8 * SPACING, LENGTH], rtol=1e-12)
    # A read does not change the run: the same arithmetic, so the same numbers.
    np.testing.assert_array_equal(observed.plane_field(-1), quiet.plane_field(-1))


def test_a_stop_at_a_plane_resumes_to_the_uninterrupted_run(tmp_path):
    path = tmp_path / "run.h5"
    flag = threading.Event()

    class Stop(NullReporter):
        def plane(self, z, summary) -> None:
            flag.set()

    planes = [4 * SPACING, 8 * SPACING, LENGTH]
    _simulation(planes).run(path, progress=Stop(), stop=flag)
    with open_file(path) as stored:
        assert 0 < stored.n_saved < 4
    _simulation(planes).run(path, resume=True, progress="none")
    reference = _simulation(planes).run()
    with open_file(path) as stored:
        end = stored.plane_field(-1)
        assert stored["z"].tolist()[-1] == LENGTH
    # A resume loads the field at a unit boundary and opens the next unit once: the
    # same steps and planes as the run not interrupted, to the rounding of the file.
    assert_allclose(end, reference.plane_field(-1), rtol=0, atol=1e-13)


def test_a_failure_inside_a_unit_falls_back_to_the_last_saved_plane(
    monkeypatch, tmp_path
):
    from solprop.backends.numpy_ref import workspace  # noqa: PLC0415

    applied = []
    original = workspace.NumpyWorkspace.phase_plane

    class ScriptedError(RuntimeError):
        pass

    def failing(self, kind, delta, plane=0):
        original(self, kind, delta, plane)
        applied.append(kind)
        # The middle plane of the fifth unit, which starts at the second saved plane.
        if len(applied) == 14:
            raise ScriptedError("scripted")

    monkeypatch.setattr(workspace.NumpyWorkspace, "phase_plane", failing)
    path = tmp_path / "run.h5"
    with pytest.raises(ScriptedError) as caught:
        _simulation([4 * SPACING, 8 * SPACING, LENGTH]).run(path, progress="none")
    notes = " ".join(getattr(caught.value, "__notes__", []))
    assert "inside the unit of the index profile's lattice" in notes
    with open_file(path) as stored:
        assert stored.terminal_checkpoint is None
        assert stored["z"].tolist()[-1] == pytest.approx(8 * SPACING)
