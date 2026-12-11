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

import importlib.util
import warnings

import numpy as np
import pytest

from solprop.boundaries import absorber, warn_walkoff
from solprop.driver import SimulationSettings
from solprop.driver.settings import default_collar
from solprop.driver.simulation import Simulation
from solprop.exceptions import GridError, MaterialRangeWarning, TranslationError
from solprop.grid import EnvelopeGrid, FieldGrid, RadialGrid
from solprop.monitor import BoundaryCheck, BoundaryMonitor
from solprop.nonlinear.raman import SilicaTensorResponse, response_for
from solprop.nonlinear.responses import KerrResponse
from solprop.nonlinear.tdse import TDSESampling
from solprop.output.records import GridRecord
from solprop.physdata import fused_silica
from solprop.physdata.nonlinear_data import chi3_from_n2
from solprop.processing.axes import grid_from_record
from solprop.pulses import CWPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.translate.raman import PERIODIC_TAPER_SAMPLES, kernel_taper, sample_kernel
from solprop.translate.responses import regional_responses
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


def _raman_of_a_constant_drive(grid):
    """The Raman convolution of a drive of one over the window, relative to its end."""
    kernel = sample_kernel(response_for("SiO2"), grid, 1.0)
    drive = np.zeros(2 * grid.n_to)
    drive[: grid.n_to] = 1.0
    spectrum = np.fft.rfft(kernel) * grid.dt_fine * np.fft.rfft(drive)
    convolved = np.fft.irfft(spectrum, n=2 * grid.n_to)[: grid.n_to]
    return convolved / convolved[-1]


def test_a_periodic_raman_convolution_wraps_around_the_window():
    # A constant drive on a periodic window is a continuous wave: the delayed response
    # at the window's start has the drive of the window's end behind it, one period
    # earlier, and is the steady one everywhere. Silica's response has decayed long
    # before 5 ps, so the four tapered samples do not show.
    periodic = EnvelopeGrid.from_limits(
        1e-3, WAVELENGTH, (0.9e-6, 1.3e-6), 5e-12, thg=False, collar_fraction=0.0
    )
    assert periodic.periodic
    wrapped = _raman_of_a_constant_drive(periodic)
    assert np.max(np.abs(wrapped - 1.0)) < 1e-12
    # A collared window's linear convolution starts from rest: a response that has
    # seen no drive yet at its first sample (the defect the wrap removes).
    collared = EnvelopeGrid.from_limits(
        1e-3, WAVELENGTH, (0.9e-6, 1.3e-6), 5e-12, thg=False
    )
    assert _raman_of_a_constant_drive(collared)[0] < 0.01


@pytest.mark.parametrize("periodic", [False, True])
def test_a_general_modal_guide_s_delayed_response_wraps_around_a_periodic_window(
    periodic,
):
    # The general modal route's tensor Raman kernels, convolved with a constant drive
    # as both of its backends convolve them (the drive padded to the doubled axis):
    # on a periodic window the history is the steady one at every sample, and on a
    # collared one it starts from rest.
    n_to, dt = 4096, 2e-15
    tables = regional_responses(
        [2.2e-22],
        [0],
        raman=[SilicaTensorResponse()],
        n_to=n_to,
        dt_fine=dt,
        periodic=periodic,
    )
    kernels = tables.delayed_kernel[0, 0, 0]
    drive = np.fft.rfft(np.ones(n_to), n=2 * n_to)
    history = np.fft.irfft(np.fft.rfft(kernels, axis=-1) * drive, n=2 * n_to)
    history = history[..., :n_to] * dt
    steady = kernels[..., :n_to].sum(axis=-1)[..., None] * dt
    assert np.all(np.abs(steady) > 0.01)
    if periodic:
        np.testing.assert_allclose(history, np.broadcast_to(steady, history.shape))
    else:
        # The first sample has seen only the zero-delay one.
        np.testing.assert_allclose(history[..., 0], kernels[..., 0] * dt, atol=1e-15)
        assert np.all(np.abs(history[..., 0]) < 0.05 * np.abs(steady[..., 0]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_continuous_wave_keeps_a_uniform_phase_with_raman_in_a_periodic_window(
    backend,
):
    # Kerr and Raman rotate a continuous wave's phase uniformly; a Raman history cut
    # off at the window's start would rotate its first ~20 fs less.
    grid = EnvelopeGrid.from_limits(
        1.0, WAVELENGTH, (0.9e-6, 1.3e-6), 5e-12, thg=False, collar_fraction=0.0
    )
    simulation = Simulation.from_gnlse(
        0.01,
        1.0,
        [0.0, 0.0, -2e-26],
        wavelength=WAVELENGTH,
        grid=grid,
        pulses=[CWPulse(wavelength=WAVELENGTH, average_power=300.0)],
        shock=False,
        raman=True,
        noise=None,
        n_save=2,
        backend=backend,
    )
    spectrum = np.abs(np.asarray(simulation.run(progress="none")["field"][-1])) ** 2
    # Three radians of nonlinear phase, the same at every sample: the wave stays in its
    # one bin. A history cut off at the window's start put 1.4e-3 of the energy in
    # others.
    assert 1.0 - spectrum.max() / spectrum.sum() < 1e-12


def test_a_tdse_response_refuses_a_periodic_grid():
    # The collar switches the atom on; a periodic window has none to do it.
    grid = FieldGrid.from_limits(
        1e-3, WAVELENGTH, (450e-9, 2.5e-6), 2e-12, collar_fraction=0
    )
    with pytest.raises(TranslationError, match="periodic window"):
        refine_response_grid(grid, TDSESampling(2))
