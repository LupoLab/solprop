# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A transverse index profile that varies along z: a taper (SEP 57 section 4.7)."""

import math

import numpy as np
import pytest

from index_profile_cases import CONTRAST, INDEX, RADIUS, SPACE, unframed
from oracles.graded_grid import Guide
from solprop.adiabatic import AdiabaticAccuracy
from solprop.constants import C
from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.exceptions import TranslationError
from solprop.grid import EnvelopeGrid
from solprop.profiles import Linear
from solprop.spatial import SpatialMedium
from solprop.stepper import LowStorageRungeKutta
from solprop.transverse_profile import PowerLawProfile

WIDE, NARROW = 26e-6, 18e-6


def _taper_run(length, *, field=None, accuracy=None, spacing=None):
    taper = PowerLawProfile(CONTRAST, Linear(WIDE, NARROW, length))
    grid = EnvelopeGrid.from_limits(length, 1064e-9, (1050e-9, 1080e-9), 1e-12)
    if field is None:
        hankel = SPACE.hankel
        j1 = hankel.j1
        projection = hankel.forward_scale * (j1[:, None] / j1[None, :]) * hankel.matrix
        k = INDEX * grid.omega[0] / C
        guide = Guide(
            "radial", k, WIDE, CONTRAST, n_points=200, extent=3 * RADIUS / WIDE
        )
        _, vectors = guide.bound(1)
        field = np.zeros((SPACE.n_r, 1, grid.n_omega), dtype=complex)
        field[:, 0, 0] = projection @ (vectors[:, 0] * j1)
    settings = SimulationSettings(
        save_planes=list(np.linspace(length / 4, length, 4)),
        backend="numpy_ref",
        integrator=LowStorageRungeKutta(),
        boundary_check=None,
        index_planes=spacing,
        adiabatic_accuracy=accuracy,
    )
    simulation = Simulation.from_free(
        grid,
        SPACE,
        SpatialMedium(INDEX, profile=taper),
        [],
        field,
        settings=settings,
        noise=None,
        absorber=False,
        frame=unframed(grid),
    )
    return grid, simulation


@pytest.mark.medium
def test_a_slow_taper_carries_its_fundamental_mode_and_records_its_reflection():
    """V19: LP01 through a linear taper 26 to 18 um over 5 mm."""
    length = 5e-3
    grid, simulation = _taper_run(length)
    output = simulation.run()
    request = simulation.run_request()
    # Section 4.7, derived again for this phase: at constant contrast the index at a
    # point the narrow core's edge reaches changes most, from (a1/a0)^2 to 1, so
    # Lambda = ln[(1 - 2 Delta a1^2/a0^2) / (1 - 2 Delta)] / 4. The certificate takes
    # the radii the edge sweeps through as points, so it is exact here.
    closed = 0.25 * math.log(
        (1 - 2 * CONTRAST * NARROW**2 / WIDE**2) / (1 - 2 * CONTRAST)
    )
    assert request.profile_path.variation == pytest.approx(closed, rel=1e-12)
    hankel = SPACE.hankel
    j1 = hankel.j1
    projection = hankel.forward_scale * (j1[:, None] / j1[None, :]) * hankel.matrix
    inverse = np.linalg.inv(projection)
    k = INDEX * grid.omega[0] / C
    exit_guide = Guide(
        "radial", k, NARROW, CONTRAST, n_points=200, extent=3 * RADIUS / NARROW
    )
    _, modes = exit_guide.bound(3)
    start = (inverse @ output.plane_field(0, convention="fft")[:, 0, 0]) / j1
    end = (inverse @ output.plane_field(-1, convention="fft")[:, 0, 0]) / j1
    shares = np.abs(modes.T @ end) ** 2 / np.vdot(end, end).real
    # Adiabatic over 5 mm, eight self-imaging periods: measured 2.2e-5 left in LP02.
    assert shares[0] > 1 - 1e-4

    def radius(values):
        intensity = SPACE.radial_weights * np.abs(values * j1) ** 2
        return math.sqrt(np.sum(intensity * SPACE.r**2) / np.sum(intensity))

    # The fundamental's radius goes as sqrt(a) (equation (2)'s mode size): measured
    # 0.8294 against 0.8321 over 5 mm, closer over a longer taper.
    assert radius(end) / radius(start) == pytest.approx(
        math.sqrt(NARROW / WIDE), rel=5e-3
    )
    kz = np.sqrt(k**2 - SPACE.k_r**2)
    energies = [
        float(
            np.sum(
                SPACE.spectral_weights
                * kz
                * np.abs(output.plane_field(plane, convention="fft")[:, 0, 0]) ** 2
            )
        )
        for plane in range(5)
    ]
    # The flux is conserved at every z (section 4.3); the planes' phases change from
    # plane to plane, and the beam narrows: measured 9e-7 over the taper.
    assert np.max(np.abs(np.array(energies) / energies[0] - 1)) < 5e-6


def test_a_taper_beyond_the_adiabatic_budget_is_refused():
    """V13: the certificate refuses a taper that reflects more than its budget."""
    tight = AdiabaticAccuracy(field_error=1e-4, reflected_energy=1e-6)
    with pytest.raises(TranslationError, match="adiabatic budgets"):
        _taper_run(1e-3, accuracy=tight)[1].translate()
    # Its reflection bound is tanh^2(2.3e-3) = 5.4e-6: one step inside admits it.
    _taper_run(1e-3, accuracy=AdiabaticAccuracy(reflected_energy=6e-6))[1].translate()


def test_a_taper_s_lattice_follows_its_ray_period():
    _, simulation = _taper_run(5e-3)
    lattice = simulation.run_request().lattice
    # The ray period falls in proportion to the radius: the last segment's interval
    # is shorter than the first's by about 18/26 (each segment takes the shortest
    # local spacing inside it, rounded up to a whole number of units).
    ratio = lattice.half_lengths[-1] / lattice.half_lengths[0]
    assert NARROW / WIDE * 0.9 < ratio < 0.85
    with pytest.raises(TranslationError, match="largest spacing the taper"):
        _taper_run(5e-3, spacing=50e-6)[1].translate()


@pytest.mark.medium
def test_a_taper_drives_a_mode_beyond_cut_off_into_the_cladding():
    """V21: LP02 through a taper from 26 to 4 um, past its cut-off near 5.3 um.

    Adiabatic while bound, the mode keeps its own channel (measured 0.9996 at 8.4 um);
    at the exit, where only LP01 is bound, nothing of it is bound, and it is leaving
    the core (0.64 of its energy within three core radii at the exit, falling).
    """
    from solprop.grid import RadialGrid  # noqa: PLC0415
    from solprop.stats import StatsSpec  # noqa: PLC0415

    narrow, length = 4e-6, 10e-3
    space = RadialGrid(150e-6, 400)
    grid = EnvelopeGrid.from_limits(length, 1064e-9, (1050e-9, 1080e-9), 1e-12)
    hankel = space.hankel
    j1 = hankel.j1
    projection = hankel.forward_scale * (j1[:, None] / j1[None, :]) * hankel.matrix
    inverse = np.linalg.inv(projection)
    k = INDEX * grid.omega[0] / C
    _, entrance = Guide(
        "radial", k, WIDE, CONTRAST, n_points=400, extent=150 / 26
    ).bound(2)
    field = np.zeros((space.n_r, 1, grid.n_omega), dtype=complex)
    field[:, 0, 0] = projection @ (entrance[:, 1] * j1)
    settings = SimulationSettings(
        save_planes=list(np.linspace(length / 5, length, 5)),
        backend="numpy_ref",
        integrator=LowStorageRungeKutta(),
        boundary_check=None,
        stats=StatsSpec(names=()),
    )
    output = Simulation.from_free(
        grid,
        space,
        SpatialMedium(
            INDEX, profile=PowerLawProfile(CONTRAST, Linear(WIDE, narrow, length))
        ),
        [],
        field,
        settings=settings,
        noise=None,
        absorber=False,
        frame=unframed(grid),
    ).run()

    def bound_shares(plane, radius):
        values = (inverse @ output.plane_field(plane, convention="fft")[:, 0, 0]) / j1
        guide = Guide(
            "radial", k, radius, CONTRAST, n_points=400, extent=150e-6 / radius
        )
        eigenvalues, vectors = guide.one_way()
        bound = eigenvalues > k**2 * (1 - 2 * CONTRAST)
        order = np.argsort(eigenvalues[bound])[::-1]
        overlaps = np.abs(vectors[:, bound][:, order].T @ values) ** 2
        return overlaps / np.vdot(values, values).real

    # At 8 mm the core is 8.4 um and holds three radial modes: still LP02.
    assert bound_shares(4, 8.4e-6)[1] > 0.999
    # At the exit only LP01 is bound, and none of the light is in it.
    exit_shares = bound_shares(5, narrow)
    assert exit_shares.size == 1
    assert exit_shares[0] < 1e-3
    end = np.abs(inverse @ output.plane_field(-1, convention="fft")[:, 0, 0]) ** 2
    inside = np.asarray(space.r) < 3 * narrow
    weights = space.radial_weights
    assert np.sum((weights * end)[inside]) / np.sum(weights * end) < 0.8
