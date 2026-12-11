# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A strong field on a fine radial grid: the nonlinear aperture keeps a fixed march.

A 6 um beam at 3 MW in silica, on a radial grid of 0.3 um spacing whose transverse
wavenumbers pass ``k`` across the band, marched by ``LowStorageRungeKutta()`` on a fixed
50 um schedule. With the exact prefactor ``1 / Re k_z`` the columns just inside the
propagating cone carry a Kerr rate hundreds of times the axial one, the replayed step
passes the march's stability interval and the field diverges within a few steps. With
the default aperture the source is switched off beyond 45 degrees, never above 1.59
times the axial rate, and the run conserves its energy. A grid that never reaches the
aperture runs bit for bit as with the exact prefactor.
"""

import importlib.util
import math
import warnings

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
from solprop.stats import StatsSpec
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


def _run(backend, aperture, radius, power=3e6):
    """Return the energy history of the strong-field case, or raise its failure."""
    glass = fused_silica()
    grid = EnvelopeGrid.from_limits(
        STEP * STEPS, WAVELENGTH, (1.0e-6, 1.15e-6), 5e-12, thg=False
    )
    index = float(
        np.real(glass.index(np.array([2 * np.pi * 299792458.0 / WAVELENGTH]))[0])
    )
    settings = SimulationSettings(
        n_save=2,
        integrator=LowStorageRungeKutta(),
        schedule=FixedSchedule(np.full(STEPS, STEP)),
        stats=StatsSpec(names=("energy",)),
        boundary_check=None,
        nonlinear_aperture=aperture,
        backend=backend,
    )
    pulse = SpatialPulse(
        GaussianPulse(wavelength=WAVELENGTH, fwhm=1.5e-12, energy=power * 1.6e-12),
        6e-6,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        simulation = Simulation.from_free(
            grid,
            RadialGrid(radius, 64),
            SpatialMedium(glass),
            [KerrResponse(chi3_from_n2(2.7e-20, index), thg=False)],
            pulse,
            settings=settings,
            noise=None,
        )
        run = simulation.run()
    return np.asarray(run["stats/energy"]), np.asarray(run["field"])


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_bounded_prefactor_keeps_a_fixed_march_stable(backend):
    energy, _ = _run(backend, None, 20e-6)
    assert abs(energy[-1] / energy[0] - 1) < 1e-4


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_exact_prefactor_diverges_on_the_same_march(backend):
    # The diverging field overflows on its way to the non-finite state the march
    # refuses.
    with (
        warnings.catch_warnings(),
        pytest.raises(ConvergenceError, match="diverged"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        _run(backend, math.pi / 2, 20e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_grid_inside_the_aperture_runs_as_with_the_exact_prefactor(backend):
    # A 100 um grid reaches k_perp = 0.51 k at most: 31 degrees, inside 45.
    _, bounded = _run(backend, None, 100e-6, power=1e6)
    _, exact = _run(backend, math.pi / 2, 100e-6, power=1e6)
    assert np.array_equal(bounded, exact)
