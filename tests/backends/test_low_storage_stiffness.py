# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The low-storage march's stiffness indicator warns before a replay diverges.

``h rho = 2 ||F3 - F2|| / ||F2 - g1||`` (SEP 24 section 6.3) on a radial run whose
replayed steps are far too long for its Kerr rate: a 6 um beam at 3 MW in silica on a
0.3 um radial grid, whose columns near grazing carry a rate hundreds of times the axial
one. Both backends log the warning, and the replay then diverges; a run well
inside the limit logs nothing. Native forms the indicator on the routes that hold the
stage register C, the radial among them.
"""

import dataclasses
import importlib.util
import logging
import math
import warnings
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


def _run(backend, radius, power):
    """Run the strong-field radial case on a fixed low-storage schedule."""
    glass = fused_silica()
    grid = EnvelopeGrid.from_limits(
        STEP * STEPS, WAVELENGTH, (1.0e-6, 1.15e-6), 5e-12, thg=False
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
        schedule=FixedSchedule(np.full(STEPS, STEP)),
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
