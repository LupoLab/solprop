# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A time grid with ``collar_fraction=0`` is periodic: no temporal collar at all.

Before, the zero-width collar sat at the ends of the realised window: the slack the
transform's rounding adds beyond the request was damped, and with no slack the window
was zero at the first sample, which the nonlinear stage multiplies in at every step. A
continuous wave lost about a tenth of its energy in a few millimetres. Now the window is
one on every coarse and fine sample, the default absorbers are spectral only, and the
boundary check reads no temporal guards.
"""

import dataclasses
import warnings

import numpy as np
import pytest

from solprop.boundaries import absorber, warn_walkoff
from solprop.driver import SimulationSettings
from solprop.driver.settings import default_collar
from solprop.driver.simulation import Simulation
from solprop.driver.tdse_run import _refined_tdse_collar
from solprop.exceptions import GridError, MaterialRangeWarning
from solprop.grid import EnvelopeGrid, FieldGrid, RadialGrid
from solprop.monitor import BoundaryCheck, BoundaryMonitor
from solprop.nonlinear.responses import KerrResponse
from solprop.nonlinear.tdse import TDSESampling
from solprop.output.records import GridRecord
from solprop.physdata import fused_silica
from solprop.physdata.nonlinear_data import chi3_from_n2
from solprop.processing.axes import grid_from_record
from solprop.pulses import CWPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.translate.raman import PERIODIC_TAPER_SAMPLES, kernel_taper
from solprop.translate.tdse import refine_response_grid

WAVELENGTH = 1.064e-6


def _envelope(trange=20e-12, collar_fraction=0.0):
    return EnvelopeGrid.from_limits(
        1e-3,
        WAVELENGTH,
        (450e-9, 2.5e-6),
        trange,
        thg=False,
        collar_fraction=collar_fraction,
    )


def _exact():
    """A periodic grid whose request equals its realised window: no slack."""
    first = _envelope()
    return _envelope(trange=first.n_t * float(first.t[1] - first.t[0]))


@pytest.mark.parametrize(
    "grid",
    [
        _envelope(),
        _exact(),
        FieldGrid.from_limits(
            1e-3, WAVELENGTH, (450e-9, 2.5e-6), 2e-12, collar_fraction=0
        ),
    ],
    ids=["envelope-slack", "envelope-exact", "field"],
)
def test_a_zero_collar_fraction_is_a_periodic_window(grid):
    assert grid.periodic
    assert np.all(grid.t_window == 1.0)
    assert np.all(grid.t_window_fine == 1.0)
    # The default absorbers are spectral only, and asking for a temporal collar on a
    # periodic window is refused by name.
    assert not default_collar(grid).temporal
    with pytest.raises(GridError, match="periodic"):
        absorber(grid)
    assert not absorber(grid, temporal=False).temporal
    # The boundary check reads no temporal guard; the collar row is empty too.
    weights = BoundaryMonitor.build(grid, None, BoundaryCheck()).weights
    assert not np.any(weights[:3])
    # Nothing walks off a periodic window.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_walkoff(grid, 1e-12)


def test_a_collared_grid_is_not_periodic():
    grid = _envelope(collar_fraction=0.1)
    assert not grid.periodic
    assert grid.t_window[0] == 0.0
    assert default_collar(grid).temporal


@pytest.mark.parametrize("trange", [5e-12, None], ids=["slack", "exact"])
def test_a_continuous_wave_keeps_its_energy_in_a_periodic_window(trange):
    # Before, the slack was damped (about 1e-2 of the energy here) and the exact
    # window's first sample zeroed at every stage; the default boundary check refused
    # the launch, whose guards a continuous wave fills.
    grid = EnvelopeGrid.from_limits(
        2e-3, WAVELENGTH, (0.9e-6, 1.3e-6), 5e-12, thg=False, collar_fraction=0.0
    )
    if trange is None:
        grid = EnvelopeGrid.from_limits(
            2e-3,
            WAVELENGTH,
            (0.9e-6, 1.3e-6),
            grid.n_t * float(grid.t[1] - grid.t[0]),
            thg=False,
            collar_fraction=0.0,
        )
    glass = fused_silica()
    settings = SimulationSettings(n_save=3, stats=StatsSpec(names=("energy",)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        simulation = Simulation.from_free(
            grid,
            RadialGrid(200e-6, 32),
            SpatialMedium(glass),
            [KerrResponse(chi3_from_n2(2.7e-20, 1.45), thg=False)],
            SpatialPulse(CWPulse(wavelength=WAVELENGTH, average_power=1e4), 60e-6),
            settings=settings,
            noise=None,
        )
        run = simulation.run()
    energy = np.asarray(run["stats/energy"])
    assert abs(energy[-1] / energy[0] - 1.0) < 1e-6


def test_a_periodic_grid_comes_back_from_its_record():
    grid = _exact()
    rebuilt = grid_from_record(GridRecord.from_grid(grid))
    assert rebuilt.periodic
    assert rebuilt.t_collar == grid.t_collar
    assert np.all(rebuilt.t_window_fine == 1.0)


def test_a_periodic_raman_kernel_is_kept_whole_but_for_its_last_samples():
    grid = _envelope()
    taper = kernel_taper(grid)
    tail = PERIODIC_TAPER_SAMPLES
    assert np.all(taper[: -tail - 1] == 1.0)
    assert taper[-1] == 0.0


def test_a_spectral_only_collar_is_refined_for_a_tdse_run_on_a_periodic_grid():
    grid = FieldGrid.from_limits(
        1e-3, WAVELENGTH, (450e-9, 2.5e-6), 2e-12, collar_fraction=0
    )
    refined = refine_response_grid(grid, TDSESampling(2))
    boundary = absorber(grid, temporal=False)
    settings = dataclasses.replace(SimulationSettings(), absorber=boundary)
    resolved = _refined_tdse_collar(settings, grid, refined).absorber
    assert resolved is not None
    assert resolved.temporal_rate_fine.shape == (refined.n_to,)
    assert not np.any(resolved.temporal_rate_fine)
