# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Linear runs through a transverse index profile on numpy_ref (SEP 57, phase 1).

Each run is ten intervals of the lattice (about 0.3 mm of the fibre of SEP 57 section
2) on a 200-point radial grid with a handful of frequency bins, a fraction of a second
each. The independent reference is the dense one-frequency witness of
``tests/oracles/graded_grid.py``: the one-way operator ``M^(1/2)``, and the same launch
carried by its dense 4A units.
"""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from index_profile_cases import (
    CONTRAST,
    INDEX,
    RADIUS,
    SPACE,
    guided_run,
    lattice_rates,
    measured_rates,
    mode_launch,
    unframed,
)
from oracles.graded_grid import constant_offset, window
from solprop.constants import C
from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.grid import EnvelopeGrid, FieldGrid
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController
from solprop.transverse_profile import PowerLawProfile, ProfileShape, SeparableProfile

SPACING = 31e-6
"""The default spacing of the fibre, ``z_p / 20``, rounded."""
LENGTH = 10 * SPACING


def _envelope(wavelength, half_band):
    return EnvelopeGrid.from_limits(
        LENGTH, wavelength, (wavelength - half_band, wavelength + half_band), 1e-12
    )


GRIDS = {
    "envelope 600 nm": (_envelope(600e-9, 20e-9), 3),
    "envelope 1064 nm": (_envelope(1064e-9, 60e-9), 5),
    "envelope 2.1 um": (_envelope(2.1e-6, 100e-9), 3),
    "field 1064 nm": (
        FieldGrid.from_limits(LENGTH, 1064e-9, (1000e-9, 1130e-9), 0.4e-12),
        5,
    ),
}


def _bins(grid, count):
    """The first `count` active bins nearest the carrier, one per launched mode."""
    active = np.flatnonzero(grid.active_mask)
    nearest = active[np.argsort(np.abs(grid.omega[active] - grid.omega0))]
    return [int(index) for index in nearest[:count]]


@pytest.mark.parametrize("name", list(GRIDS))
def test_mode_spectrum_matches_the_dense_lattice_and_the_one_way_operator(name):
    """V3: each bound radial mode's phase rate over ten intervals."""
    grid, count = GRIDS[name]
    bins = _bins(grid, count)
    orders = list(range(count))
    field, guides = mode_launch(grid, bins, orders)
    _, output = guided_run(grid, field, spacing=SPACING)
    run = measured_rates(output, bins, guides, orders, LENGTH)
    lattice = lattice_rates(guides, orders, SPACING, LENGTH)
    exact = np.array(
        [beta[order] for (_, beta, _), order in zip(guides, orders, strict=True)]
    )
    # The same launch carried by the witness's dense units: the two differ by the
    # run's integration error at rtol 1e-10 and the basis (the witness's symmetric
    # Hankel matrix against the projection and its inverse), measured at 2e-5 rad/m
    # at worst; 1e-4 rad/m holds it, a thousandth of the lattice's own error.
    assert_allclose(run, lattice, rtol=0, atol=1e-4)
    # Against M^(1/2): the model's and the lattice's error, which SEP 57 sections
    # 4.2 and 4.4 measure at under 0.35 rad/m for LP01-LP05 at 31 um and 1064 nm; at
    # 600 nm and 2.1 um under 1.5 rad/m (and 3.6 for a mode near cut-off).
    assert np.max(np.abs(run - exact)) < 0.4
    # A non-vacuity guard: the profile moves each mode by thousands of rad/m from k.
    k = INDEX * grid.omega[bins] / C
    assert np.all(np.abs(run - k) > 1e3)


def test_ladder_holds_for_the_modes_inside_the_core():
    """V3: equation (2), independent of the witness, for LP01-LP04 at 1064 nm."""
    grid, _ = GRIDS["envelope 1064 nm"]
    bins = _bins(grid, 4)
    orders = [0, 1, 2, 3]
    field, guides = mode_launch(grid, bins, orders)
    _, output = guided_run(grid, field, spacing=SPACING)
    run = measured_rates(output, bins, guides, orders, LENGTH)
    k = INDEX * grid.omega[bins] / C
    epsilon = 2 * math.sqrt(2 * CONTRAST) / (k * RADIUS)
    ladder = k * np.sqrt(1 - epsilon * (2 * np.arange(1, 5) - 1))
    # Equation (2) holds for these modes to 0.006 rad/m on this grid (section 4.2);
    # the lattice at 31 um adds under 0.2 rad/m (section 4.4).
    assert_allclose(run, ladder, rtol=0, atol=0.25)


def test_zero_contrast_lowers_to_the_run_without_a_profile():
    """V1: a profile of zero contrast is the run without one, the same problem."""
    grid, _ = GRIDS["envelope 1064 nm"]
    field, _ = mode_launch(grid, _bins(grid, 2), [0, 1])
    runs = []
    for medium in (
        SpatialMedium(INDEX),
        SpatialMedium(INDEX, profile=PowerLawProfile(0.0, RADIUS)),
    ):
        settings = SimulationSettings(
            save_planes=[LENGTH],
            backend="numpy_ref",
            controller=PIController(rtol=1e-8, atol=0.0),
            integrator=None,
            boundary_check=None,
        )
        simulation = Simulation.from_free(
            grid,
            SPACE,
            medium,
            [],
            field,
            settings=settings,
            noise=None,
            absorber=False,
            frame=unframed(grid),
        )
        problem, request = simulation.translate(), simulation.run_request()
        assert problem.transform.geometry.profile is None
        assert request.lattice is None
        runs.append(simulation.run().plane_field(-1, convention="fft"))
    # The same problem down the same code path: structurally identical, so equal.
    np.testing.assert_array_equal(runs[0], runs[1])


def test_constant_offset_is_the_closed_form_column_by_column():
    """V2: ``Delta f = Delta`` everywhere against the closed form of section 4.3."""
    grid, _ = GRIDS["envelope 1064 nm"]
    bins = _bins(grid, 3)
    shape = ProfileShape(
        lambda x, y: np.ones_like(x),
        lambda x, y: (np.zeros_like(x), np.zeros_like(x)),
        "constant",
    )
    medium = SpatialMedium(INDEX, profile=SeparableProfile((shape,), (CONTRAST,)))
    # A beam with content in every column, so that the window's edge and the plain
    # obliquity beyond it are both exercised.
    hankel = SPACE.hankel
    field = np.zeros((SPACE.n_r, 1, grid.n_omega), dtype=complex)
    field[:, 0, bins] = np.exp(-((SPACE.k_r / 4e5) ** 2))[:, None]
    _, output = guided_run(grid, field, spacing=SPACING, medium=medium, rtol=1e-12)
    start = output.plane_field(0, convention="fft")[:, 0, bins]
    end = output.plane_field(-1, convention="fft")[:, 0, bins]
    k = INDEX * grid.omega[bins] / C
    for column in range(0, SPACE.n_r, 7):
        weights = window(
            SPACE.k_r[column : column + 1], k, aperture=math.sqrt(2 * CONTRAST)
        )
        model, _ = constant_offset(k, SPACE.k_r[column], CONTRAST, weights)
        expected = np.exp(-1j * model * LENGTH)
        # The planes commute with K_z here, and the remainder is integrated at
        # rtol 1e-12: the run is the closed form of its own model, to the
        # integration error of a phase of 0.06 rad a step, and in a column far
        # down the beam's spectrum to the transforms' rounding of the whole beam.
        scale = np.max(np.abs(start))
        assert_allclose(
            end[column], expected * start[column], rtol=1e-7, atol=1e-12 * scale
        )
    del hankel


def test_energy_does_not_drift_over_ten_units():
    """V6: the axial flux of a 10 um beam at unit boundaries."""
    grid, _ = GRIDS["envelope 1064 nm"]
    bins = _bins(grid, 3)
    field = np.zeros((SPACE.n_r, 1, grid.n_omega), dtype=complex)
    waist = 10e-6
    radial = np.exp(-((SPACE.r / waist) ** 2))
    hankel = SPACE.hankel
    for index in bins:
        field[:, 0, index] = hankel.forward(radial)
    length = 20 * SPACING
    long_grid = EnvelopeGrid.from_limits(length, 1064e-9, (1004e-9, 1124e-9), 1e-12)
    _, output = guided_run(
        long_grid,
        field,
        spacing=SPACING,
        save_planes=list(np.linspace(2 * SPACING, length, 10)),
    )
    weights = SPACE.spectral_weights
    kz = np.sqrt(
        (INDEX * long_grid.omega[bins] / C) ** 2 - SPACE.k_r[:, None] ** 2 + 0j
    ).real
    energies = []
    for plane in range(len(output["z"])):
        values = output.plane_field(plane, convention="fft")[:, 0, bins]
        energies.append(float(np.sum(weights[:, None] * kz * np.abs(values) ** 2)))
    energies = np.array(energies)
    # Sections 4.3 and 4.4: the flux inside the window is conserved by the model, and
    # the reported energy of this beam varies without drift by 9e-9 over ten periods
    # at 31 um (the composition's own variation, and the Hankel pair's departure from
    # orthogonality in these weights). It oscillates with the self-imaging; twice
    # the prototype's bound holds it, and the last plane is back within its tenth.
    variation = np.abs(energies / energies[0] - 1)
    assert np.max(variation) < 2e-8
    assert variation[-1] < 2e-9
