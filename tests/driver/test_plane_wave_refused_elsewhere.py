# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A plane-wave grid is refused by name on every route but the crystal's (SEP 8 5.1).

The plane-wave grid is the crystal route's transverse grid (SEP 8 section 5.1, Q1). The
free-space and planar constructors, their keyword interfaces and ``Simulation`` built
directly each refuse it before reading anything of it, naming the argument and the
route that takes it.
"""

import jaxtyping
import numpy as np
import pytest

from solprop.driver import Simulation, SimulationSettings, prop_free, prop_planar
from solprop.exceptions import DriverError
from solprop.grid import FieldGrid, PlaneWaveGrid
from solprop.profiles import Linear
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController

REFUSAL = (
    "a PlaneWaveGrid is the crystal route's grid: build the run with "
    "Simulation.from_crystal"
)


@pytest.fixture(autouse=True)
def _as_production_calls():
    """Call each entry as production does, past the test session's annotation checks.

    The annotations name the grids each entry takes, so under the runtime checks a
    plane-wave grid stops at the outermost signature; production has no such check, and
    the grid reached code that read attributes it lacks. The refusal under test is the
    one production meets.
    """
    disabled = jaxtyping.config.jaxtyping_disable
    jaxtyping.config.update("jaxtyping_disable", True)
    try:
        yield
    finally:
        jaxtyping.config.update("jaxtyping_disable", disabled)


def _case():
    """Return a time grid, a beam and settings that every entry accepts otherwise."""
    grid = FieldGrid.from_limits(1e-3, 800e-9, (600e-9, 1.2e-6), 150e-15)
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 80e-6
    )
    # Test values: any stated controller; the refusal comes before it is used.
    settings = SimulationSettings(
        controller=PIController(rtol=1e-6, atol=0.0), backend="numpy_ref"
    )
    return grid, pulse, settings


def _medium(kind: str) -> SpatialMedium:
    """Return a medium the free route accepts, or one it refuses on a Cartesian grid.

    A density varying along z is refused on a Cartesian or line grid by its own check,
    which must not run before the grid is refused.
    """
    if kind == "constant":
        return SpatialMedium()
    return SpatialMedium("Ar", pressure=Linear(0.1, 1.0, 1e-3))


def _assert_refused(refused: pytest.ExceptionInfo[DriverError], parameter: str):
    assert str(refused.value) == f"{parameter}: {REFUSAL}"
    assert refused.value.parameter == parameter


@pytest.mark.parametrize("medium", ["constant", "varying"])
def test_plane_wave_grid_refused_by_from_free(medium):
    grid, pulse, settings = _case()
    with pytest.raises(DriverError, match=r"Simulation\.from_crystal") as refused:
        Simulation.from_free(
            grid,
            PlaneWaveGrid(),  # pyright: ignore[reportArgumentType] - the refused grid
            _medium(medium),
            [],
            pulse,
            settings=settings,
        )
    _assert_refused(refused, "space")


@pytest.mark.parametrize("medium", ["constant", "varying"])
def test_plane_wave_grid_refused_by_prop_free(tmp_path, medium):
    grid, pulse, settings = _case()
    with pytest.raises(DriverError, match=r"Simulation\.from_crystal") as refused:
        prop_free(
            grid,
            PlaneWaveGrid(),  # pyright: ignore[reportArgumentType] - the refused grid
            _medium(medium),
            [],
            pulse,
            settings=settings,
            output=tmp_path / "refused.h5",
        )
    _assert_refused(refused, "space")
    assert not (tmp_path / "refused.h5").exists()


@pytest.mark.parametrize("beam", [False, True])
def test_plane_wave_grid_refused_by_from_planar(beam):
    # A beam is not a planar launch and is refused by its own check, after the grid's.
    grid, pulse, settings = _case()
    with pytest.raises(DriverError, match=r"Simulation\.from_crystal") as refused:
        Simulation.from_planar(
            grid,
            PlaneWaveGrid(),  # pyright: ignore[reportArgumentType] - the refused grid
            [],
            pulse if beam else pulse.temporal,  # pyright: ignore[reportArgumentType]
            settings=settings,
        )
    _assert_refused(refused, "space")


@pytest.mark.parametrize("beam", [False, True])
def test_plane_wave_grid_refused_by_prop_planar(tmp_path, beam):
    grid, pulse, settings = _case()
    with pytest.raises(DriverError, match=r"Simulation\.from_crystal") as refused:
        prop_planar(
            grid,
            PlaneWaveGrid(),  # pyright: ignore[reportArgumentType] - the refused grid
            [],
            pulse if beam else pulse.temporal,  # pyright: ignore[reportArgumentType]
            settings=settings,
            output=tmp_path / "refused.h5",
        )
    _assert_refused(refused, "space")
    assert not (tmp_path / "refused.h5").exists()


@pytest.mark.parametrize("initial", ["pulse", "spectrum"])
def test_plane_wave_grid_refused_by_simulation_init(initial):
    grid, pulse, settings = _case()
    given = (
        pulse if initial == "pulse" else np.zeros((1, 1, grid.n_omega), dtype=complex)
    )
    with pytest.raises(DriverError, match=r"Simulation\.from_crystal") as refused:
        Simulation(
            grid,
            (),
            [],
            given,
            settings=settings,
            spatial_grid=PlaneWaveGrid(),  # pyright: ignore[reportArgumentType]
            medium=SpatialMedium(),
        )
    _assert_refused(refused, "spatial_grid")
