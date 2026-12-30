# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The matched outcoupling of a modal plane with both polarisations (SEP 31)."""

import dataclasses
import math

import numpy as np
import pytest

from builders import axial_field_excess
from solprop.coupling import (
    FieldPlane,
    Outcouple,
    PlaneBasis,
    PlaneGeometry,
    ScalarModeBasis,
    regrid,
)
from solprop.exceptions import CouplingError
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, RadialGrid
from solprop.modes import MarcatiliMode
from solprop.profiles import Linear
from solprop.spatial import SpatialMedium


def test_both_polarisation_columns_of_a_mode_are_synthesised_as_x_and_y():
    grid = EnvelopeGrid.from_limits(1e-4, 800e-9, (700e-9, 920e-9), 200e-15)
    modes = [MarcatiliMode(75e-6, "Ar", 3.0, m=m) for m in (1, 2)]
    profiles = ScalarModeBasis.from_modes(modes, grid)
    width = 30e-15 / (2 * math.sqrt(math.log(2)))
    envelope = np.exp(-(((grid.omega - grid.omega0) * width) ** 2) / 4)
    envelope = envelope * grid.active_mask
    samples = np.zeros((2, 2, grid.n_omega), dtype=complex)
    # HE11 carries x and, a quarter period later, half its amplitude in y; HE12
    # carries a little x only.
    samples[0, 0] = envelope
    samples[0, 1] = 0.5j * envelope
    samples[1, 0] = 0.2 * envelope
    plane = FieldPlane.from_samples(
        samples,
        grid,
        PlaneGeometry(0.0),
        exterior="zero",
        basis=PlaneBasis("modal", "0" * 64, profiles.labels),
        profiles=profiles,
    )
    space = RadialGrid(500e-6, 512)
    result = Outcouple(space).apply(plane)
    synthesised = result.plane.samples
    assert synthesised.shape == (512, 2, grid.n_omega)
    # Orthonormal profiles: the y share is HE11's |0.5|^2 against the x columns'
    # 1 + 0.2^2, to the modes' effective-index factors (1e-4) and the synthesis
    # window.
    weights = np.asarray(space.spectral_weights)[:, None]
    x_energy = np.sum(weights * np.abs(synthesised[:, 0]) ** 2)
    y_energy = np.sum(weights * np.abs(synthesised[:, 1]) ** 2)
    assert y_energy / x_energy == pytest.approx(0.25 / 1.04, rel=1e-3)
    # Matched exit: the plane's exact flux against the modal power. What is left is the
    # wall's shift of n_eff and the synthesis window.
    excess = axial_field_excess(plane)
    np.testing.assert_allclose(
        np.sum(result.synthesised), np.sum(result.modal * (1 + excess)), rtol=1e-6
    )
    assert np.sum(result.modal) == pytest.approx(plane.energy(), rel=1e-15)


def _he11(grid, pressure=1.0, geometry=None):
    """A 30 fs pulse in the HE11 mode of a 75 um capillary, on the grid's band."""
    profiles = ScalarModeBasis.from_modes([MarcatiliMode(75e-6, "Ar", pressure)], grid)
    width = 30e-15 / (2 * math.sqrt(math.log(2)))
    envelope = np.exp(-(((grid.omega - grid.omega0) * width) ** 2) / 4)
    return FieldPlane.from_samples(
        (envelope * grid.active_mask)[None, None] + 0j,
        grid,
        PlaneGeometry(0.0) if geometry is None else geometry,
        exterior="zero",
        basis=PlaneBasis("modal", "0" * 64, profiles.labels),
        profiles=profiles,
    )


def test_light_off_the_band_has_an_energy_but_no_profile():
    grid = FieldGrid.from_limits(1e-3, 800e-9, (450e-9, 1.6e-6), 200e-15)
    plane = _he11(grid)
    everywhere = dataclasses.replace(plane, samples=np.ones_like(plane.samples))
    bare = dataclasses.replace(everywhere, profiles=None)
    assert everywhere.energy() == bare.energy() > 0
    with pytest.raises(CouplingError, match="its own grid's active band"):
        Outcouple(RadialGrid(75e-6, 32)).apply(everywhere)


def test_a_guide_s_own_gas_is_taken_after_a_regrid():
    # The direct sum leaves rounding, 1e-31 of the energy, in bins of the wider band
    # where the guide was not evaluated and has no core index.
    narrow, wide = (
        FieldGrid.from_limits(1e-4, 800e-9, (450e-9, longest), 400e-15)
        for longest in (0.9e-6, 1.6e-6)
    )
    assert np.array_equal(narrow.omega, wide.omega)
    plane = _he11(narrow)
    moved, _ = regrid(plane, wide, delay=5e-15)
    assert moved.profiles is not None
    empty = np.asarray(moved.profiles.core_index) == 0
    assert np.any(np.abs(moved.samples[0, 0, empty]) > 0)
    space = RadialGrid(300e-6, 64)
    gas = SpatialMedium("Ar", 1.0)
    result = Outcouple(space, medium=gas).apply(moved)
    direct = Outcouple(space, medium=gas).apply(plane)
    assert result.plane.energy() == pytest.approx(direct.plane.energy(), rel=1e-12)
    with pytest.raises(CouplingError, match="not the guide's core index"):
        Outcouple(space, medium=SpatialMedium("Ar", 1.1)).apply(moved)


@pytest.mark.parametrize(
    ("ends", "accepted"), [((1.0, 5.0), True), ((5.0, 1.0), False)]
)
def test_an_exit_medium_that_varies_along_z_is_read_at_the_plane(ends, accepted):
    grid = EnvelopeGrid.from_limits(1e-4, 800e-9, (700e-9, 920e-9), 200e-15)
    plane = _he11(grid, 5.0, PlaneGeometry(1.0))
    space = RadialGrid(300e-6, 64)
    outcouple = Outcouple(
        space, medium=SpatialMedium("Ar", Linear(ends[0], ends[1], 1.0))
    )
    if not accepted:
        with pytest.raises(CouplingError, match="not the guide's core index"):
            outcouple.apply(plane)
        return
    uniform = Outcouple(space, medium=SpatialMedium("Ar", 5.0)).apply(plane)
    varying = outcouple.apply(plane).plane
    assert varying.energy() == pytest.approx(uniform.plane.energy(), rel=1e-12)
    # The measure stays that of the plane through a conversion too.
    moved, _ = regrid(varying, grid, delay=5e-15)
    assert moved.energy() == pytest.approx(varying.energy(), rel=1e-9)


def test_a_held_shift_is_not_put_on_a_radial_plane():
    grid = EnvelopeGrid.from_limits(1e-4, 800e-9, (700e-9, 920e-9), 200e-15)
    plane = _he11(grid, geometry=PlaneGeometry(0.0, held=(1e-5, 0.0)))
    with pytest.raises(CouplingError, match="holds a shift"):
        Outcouple(RadialGrid(300e-6, 64)).apply(plane)
    space = FreeGrid(300e-6, 32, 300e-6, 32)
    assert Outcouple(space).apply(plane).plane.geometry.held == (1e-5, 0.0)
