# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A scan of crystal runs that keep statistics, on a pool that probes its first point.

The pool loads its first point's backend at the launch plane to measure its memory
(``_Work.probe``) before any point runs. On the crystal route that launch reads the
run's statistics, which the backend evaluates only once the run's mask-share warning
level is bound (SEP 8 section 5.6): the probe binds it as the run does, so a scanned
crystal run that asks a statistic completes on either backend.
"""

import dataclasses
import functools
import importlib.util
from typing import cast

import numpy as np
import pytest

from backends import crystal_rows
from backends.crystal_cases import make_crystal_simulation
from solprop.driver import Simulation, _scan_run
from solprop.driver._scan_model import ScanPoint
from solprop.driver._scan_run import _Job, _Options, _Work
from solprop.driver.executors import pool
from solprop.driver.executors.pool import Pool
from solprop.driver.scan import Scan, run_scan

NATIVE = pytest.mark.skipif(
    importlib.util.find_spec("solprop_native") is None,
    reason="the native backend is not installed",
)

STATISTIC = "energy"
"""The one statistic the scanned runs keep: among those native runs on the route."""


def crystal_point(point: ScanPoint, backend: str = "numpy_ref") -> Simulation:
    """Return the 64-column line's driver run at the point's phase on the fast branch.

    A module-level builder, so that the pool's spawned workers can import it.
    """
    case = dataclasses.replace(
        crystal_rows.variant("line", "chi2+kerr"),
        fine_line=True,
        stats=(STATISTIC,),
        phases=(0.0, cast(float, point.values["phase"])),
    )
    simulation = make_crystal_simulation(case)
    simulation.settings = dataclasses.replace(simulation.settings, backend=backend)
    return simulation


BACKENDS = ["numpy_ref", pytest.param("native", marks=NATIVE)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_memory_probe_of_a_crystal_point_reads_its_statistics(backend):
    # The probe alone, in this process: the launch's statistics are read with the
    # level bound, and the backend's memory is measured.
    point = Scan("crystal", phase=[0.4]).point(0)
    options = _Options((), "none", (), "none")
    work = _Work(functools.partial(crystal_point, backend=backend), options, "crystal")
    report = work.probe(_Job(point))
    assert report["ledger"] > 0
    assert report["output_bytes"] > 0


@pytest.mark.medium
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_pool_scan_of_crystal_runs_that_keep_a_statistic_completes(
    tmp_path, monkeypatch, backend
):
    # The pool's admission reserves the controller's peak resident memory, which here
    # is this test process's past, not the scan's (as in tests/driver/test_scans.py).
    monkeypatch.setattr(pool, "peak_rss", lambda: 0)
    scan = Scan("crystal", phase=[0.0, 0.4])
    output = run_scan(
        scan,
        functools.partial(crystal_point, backend=backend),
        executor=Pool(workers=1),
        output=tmp_path / "scan.h5",
        progress="none",
    )
    assert output.status.tolist() == ["done", "done"]
    for point in scan.points():
        energy = np.asarray(output.point(point.index)[f"stats/{STATISTIC}"])
        assert energy.shape[0] == 2  # the launch plane and the one saved plane
        assert np.all(np.isfinite(energy))
        assert np.all(energy > 0.0)


@pytest.mark.medium
@NATIVE
def test_a_local_scan_on_a_device_build_runs_its_crystal_points(tmp_path, monkeypatch):
    # A local scan on a device build keeps the backend from point to point through a
    # runner, which the crystal route does not offer: its points run one by one, as
    # on a CPU build. The device is mocked, so the CPU build runs the point.
    monkeypatch.setattr(_scan_run, "_device_build", lambda name: True)
    output = run_scan(
        Scan("crystal", phase=[0.4]),
        functools.partial(crystal_point, backend="native"),
        output=tmp_path / "scan.h5",
        progress="none",
    )
    point = output.point(0)
    assert point["status"] == "done", point["error"]
    assert np.all(np.isfinite(np.asarray(point[f"stats/{STATISTIC}"])))
