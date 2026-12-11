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

from solprop import fourier
from solprop.constants import C
from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.exceptions import ConvergenceError, MaterialRangeWarning
from solprop.grid import EnvelopeGrid, RadialGrid
from solprop.nonlinear.responses import KerrResponse
from solprop.physdata import fused_silica
from solprop.physdata.nonlinear_data import chi3_from_n2
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import (
    NONLINEAR_APERTURE,
    SpatialFlux,
    SpatialMedium,
    spatial_energy,
)
from solprop.stats import StatsSpec
from solprop.stepper import LowStorageRungeKutta
from solprop.stepper.controller import PIController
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


def _weighted_energies(backend):
    """Return the reported energy ``F`` and the weighted ``G`` at each saved plane.

    A tight beam (0.6 um, 4 MW) in a lossless, dispersionless medium of index 1.45, its
    launch emptied beyond the aperture, through 10 um of Kerr response on the adaptive
    march with no absorber. ``F`` sums each propagating column's flux ``f``; ``G`` sums
    ``f / w`` with ``w = x**2 (3 - 2 x)``, ``x = Re k_z / a``, beyond the aperture's
    edge ``a = cos(45 deg) k`` (formed here from ``k`` and ``k_r``, not from the
    operator under test).
    """
    index, length = 1.45, 10e-6
    grid = EnvelopeGrid.from_limits(
        length, WAVELENGTH, (1.0e-6, 1.15e-6), 0.6e-12, thg=False
    )
    space = RadialGrid(20e-6, 64)
    medium = SpatialMedium(index)
    wavenumber = index * np.maximum(np.asarray(grid.omega), 0.0) / C
    square = wavenumber[None, :] ** 2 - (space.k_r**2)[:, None]
    propagating = (square > 0) & np.asarray(grid.active_mask)[None, :]
    kappa = np.sqrt(np.where(propagating, square, 1.0))
    edge = math.cos(NONLINEAR_APERTURE) * wavenumber[None, :]
    x = kappa / np.where(edge > 0, edge, 1.0)
    weight = np.where(x < 1, x * x * (3 - 2 * x), 1.0)
    pulse = GaussianPulse(wavelength=WAVELENGTH, fwhm=0.1e-12, energy=1.0)
    field = (
        np.exp(-((space.k_r * 0.6e-6) ** 2) / 4)[:, None, None]
        * np.asarray(pulse.build(grid)).reshape(-1)[None, None, :]
    )
    # Nothing is launched beyond the aperture, so G starts equal to F.
    field = field * (propagating & (x >= 1))[:, None, :]
    flux = SpatialFlux.resolve(grid, space, medium)
    field = field * np.sqrt(4e6 * 0.1e-12 / spatial_energy(field, flux))
    settings = SimulationSettings(
        n_save=5,
        controller=PIController(rtol=1e-8, atol=1e-14),
        stats=StatsSpec(names=("energy",)),
        boundary_check=None,
        spatial_absorber=False,
        backend=backend,
    )
    simulation = Simulation.from_free(
        grid,
        space,
        medium,
        [KerrResponse(chi3_from_n2(2.7e-20, index), thg=False)],
        field,
        settings=settings,
        noise=None,
        absorber=False,
    )
    planes = np.asarray(simulation.run(progress="none")["field"])
    measure = (
        space.spectral_weights[:, None]
        * fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)[None, :]
        * np.real(flux.admittance())
    )
    column = measure * np.sum(np.abs(planes) ** 2, axis=2)
    reported = np.sum(column, axis=(1, 2), where=propagating)
    weighted = np.sum(column / weight, axis=(1, 2), where=propagating)
    return reported, weighted


@pytest.mark.medium
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_lossless_response_conserves_the_weighted_energy(backend):
    # With the source factor w <= 1 beyond the aperture, a lossless instantaneous
    # response conserves G = sum f / w, where the exact prefactor conserves the
    # reported energy F = sum f (the free-space model page). For a launch inside the
    # aperture G(0) = F(0), so F never rises above its launch value: it lies below it
    # by G - F, the weighted energy the response has sent beyond the aperture.
    reported, weighted = _weighted_energies(backend)
    assert weighted[0] == pytest.approx(reported[0], rel=1e-14)
    # G holds to 1.6e-7 on numpy_ref. That residual is the work on the evanescent
    # columns, which take the clamped prefactor, and not the march's error or the
    # transform's: it does not move when the controller's tolerances are tightened a
    # hundredfold, and on a line grid, whose transform is exactly unitary, the same
    # case leaves the same fraction of the exchanged energy (3 to 6e-4 of it). The
    # allowance is six times what is measured.
    assert np.max(np.abs(weighted / weighted[0] - 1)) < 1e-6
    # F moves by far more, and only downward: 2.9e-4 at the first plane, part of
    # which comes back by the last (8.9e-5). The test is not vacuous: were w one, G
    # would be F and fail the bound above three hundred times over.
    change = reported / reported[0] - 1
    assert np.min(change) < -1e-4
    # Not a strict bound: F(z) <= F(0) + [G(z) - G(0)], the same residual.
    assert np.max(change) < 1e-6
    assert change[-1] > np.min(change) + 1e-4
    # What F has lost is what the columns beyond the aperture hold, weighted.
    assert np.allclose(
        (weighted - reported) / reported[0], -change, rtol=0.0, atol=1e-6
    )
