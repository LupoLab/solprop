# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The low-storage march's stiffness indicator warns before a replay diverges.

``h rho = 2 ||F3 - F2|| / ||F2 - g1||`` (SEP 24 section 6.3) on a radial run whose
replayed steps are far too long for its Kerr rate: a 6 um beam at 3 MW in silica on a
0.3 um radial grid, whose columns near grazing carry a rate hundreds of times the axial
one. Both backends log the warning, and the replay then diverges; a run well
inside the limit logs nothing. Native forms the indicator on the routes that hold the
stage register C, the radial among them, and rebuilds ``g1`` and ``F2`` from register
differences: on one step moderately past the limit its value is the reference's.
"""

import dataclasses
import importlib.util
import logging
import math
import re
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest

from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.exceptions import ConvergenceError, MaterialRangeWarning
from solprop.grid import EnvelopeGrid, RadialGrid
from solprop.nonlinear.responses import KerrResponse
from solprop.physdata import fused_silica
from solprop.physdata.nonlinear_data import chi3_from_n2
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import LowStorageRungeKutta
from solprop.stepper.schedule import FixedSchedule

BACKENDS = [
    "numpy_ref",
    pytest.param(
        "native",
        marks=pytest.mark.skipif(
            importlib.util.find_spec("solprop_native") is None,
            reason="the native backend is not installed",
        ),
    ),
]

WAVELENGTH = 1.064e-6
STEP = 50e-6
STEPS = 12
MESSAGE = "stiffness indicator h rho"
# One step of the 100 um grid at 14 MW: numpy_ref reads h rho = 6.27 on it and 1.68 at
# half the step, from the axial Kerr rate, and the field stays finite. Not the 20 um
# grid: a run's length is then the step, and the bound on that grid's attenuation,
# inversely proportional to the length, brings its propagator factor near overflow.
ONE_STEP_POWER = 1.4e7


def _run(backend, radius, power, *, step=STEP, steps=STEPS):
    """Run the strong-field radial case on a fixed low-storage schedule."""
    glass = fused_silica()
    grid = EnvelopeGrid.from_limits(
        step * steps, WAVELENGTH, (1.0e-6, 1.15e-6), 5e-12, thg=False
    )
    index = float(
        np.real(glass.index(np.array([2 * np.pi * 299792458.0 / WAVELENGTH]))[0])
    )
    # The exact prefactor 1 / Re k_z, whose grazing columns make the replay stiff: once
    # the nonlinear aperture bounds it (#1000), the run asks for it by name.
    exact: dict[str, Any] = (
        {"nonlinear_aperture": math.pi / 2}
        if "nonlinear_aperture"
        in {field.name for field in dataclasses.fields(SimulationSettings)}
        else {}
    )
    settings = SimulationSettings(
        n_save=2,
        integrator=LowStorageRungeKutta(),
        schedule=FixedSchedule(np.full(steps, step)),
        dz_max=step,
        boundary_check=None,
        backend=backend,
        **exact,
    )
    pulse = SpatialPulse(
        GaussianPulse(wavelength=WAVELENGTH, fwhm=1.5e-12, energy=power * 1.6e-12),
        6e-6,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        simulation = Simulation.from_free(
            grid,
            RadialGrid(radius, 64),
            SpatialMedium(glass),
            [KerrResponse(chi3_from_n2(2.7e-20, index), thg=False)],
            pulse,
            settings=settings,
            noise=None,
        )
        return simulation.run()


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_indicator_warns_before_a_stiff_replay_diverges(backend, caplog):
    caplog.set_level(logging.WARNING)
    with pytest.raises(ConvergenceError, match="diverged"):
        _run(backend, 20e-6, 3e6)
    # numpy_ref warns once a replayed stretch (between observations), native once a
    # session; either warns before the divergence it explains.
    warned = [one for one in caplog.records if MESSAGE in one.getMessage()]
    assert warned
    assert all(
        "passed RK4's stability interval 2.785" in one.getMessage() for one in warned
    )
    # Native's own indicator, not a reference march standing in for it.
    assert all(
        one.getMessage().startswith("native:") == (backend == "native")
        for one in warned
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_replay_well_inside_the_limit_logs_nothing(backend, caplog):
    # A 100 um grid reaches 31 degrees at most: no column near grazing.
    caplog.set_level(logging.WARNING)
    _run(backend, 100e-6, 1e6)
    assert not [one for one in caplog.records if MESSAGE in one.getMessage()]


@contextmanager
def _indicators() -> Iterator[list[float]]:
    """Collect the ``h rho`` values the stiffness warnings log, as printed."""
    values: list[float] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if found := re.search(r"h rho = (\S+) passed", record.getMessage()):
                values.append(float(found.group(1)))

    root = logging.getLogger()
    handler, level = _Collect(logging.WARNING), root.level
    root.addHandler(handler)
    root.setLevel(logging.WARNING)
    try:
        yield values
    finally:
        root.removeHandler(handler)
        root.setLevel(level)


def _one_step(backend, step):
    """Return the indicators the one-step replay of `step` logs on `backend`."""
    with _indicators() as values:
        _run(backend, 100e-6, ONE_STEP_POWER, step=step, steps=1)
    return values


@pytest.fixture(scope="module")
def reference():
    """numpy_ref's indicators on the one step and on half of it."""
    return _one_step("numpy_ref", STEP), _one_step("numpy_ref", STEP / 2)


def test_the_reference_reads_one_step_moderately_past_the_limit(reference):
    # The formula itself is pinned at |h lambda| on a linear step in test_low_storage;
    # here the step is the one native is compared on: past the limit (2.785), short of
    # the steep growth beyond it, and narrow enough (6.27 measured) that a factor of two
    # in either stage difference would leave it.
    full, half = reference
    assert len(full) == 1
    assert 5.0 < full[0] < 8.0
    # The step's own value: at half the step it falls inside the interval (1.68) and
    # logs nothing. It falls by more than half, as a Kerr rate does past the limit: the
    # second stage's state A + h g1 / 2 carries |u|^2 times 1 + |h lambda / 2|^2.
    assert not half


@pytest.mark.skipif(
    importlib.util.find_spec("solprop_native") is None,
    reason="the native backend is not installed",
)
def test_native_reads_the_reference_s_indicator_on_one_step(reference):
    values = _one_step("native", STEP)
    assert len(values) == 1
    # Each message rounds to three significant figures, so two equal values can print
    # one unit apart in the third, 1.6e-3 of 6.27, when they straddle a rounding
    # boundary. The arithmetic differs far less: the value moves 5.6 times the relative
    # change in the power, so the backends' rounding-level difference in the state
    # moves it by rounding units, and native's register differences B - A and C - A
    # are a sizeable part of the state on a step this far past the limit, so their
    # cancellation costs a few more. A factor 3 over the printing.
    assert values[0] == pytest.approx(reference[0][0], rel=5e-3)
