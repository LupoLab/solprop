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
    FIBRE,
    INDEX,
    RADIUS,
    SPACE,
    Z_P,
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
from solprop.stepper import LowStorageRungeKutta, PIController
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
@pytest.mark.medium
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


@pytest.mark.medium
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


@pytest.mark.medium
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
        assert problem.transform.geometry is not None
        assert problem.transform.geometry.profile is None
        assert request.lattice is None
        runs.append(simulation.run().plane_field(-1, convention="fft"))
    # The same problem down the same code path: structurally identical, so equal.
    np.testing.assert_array_equal(runs[0], runs[1])


@pytest.mark.medium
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


@pytest.mark.medium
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
    kz = np.real(
        np.sqrt((INDEX * long_grid.omega[bins] / C) ** 2 - SPACE.k_r[:, None] ** 2 + 0j)
    )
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


def _spectrum_errors(wavelength, half_band, count, spacing, length):
    grid = EnvelopeGrid.from_limits(
        length, wavelength, (wavelength - half_band, wavelength + half_band), 1e-12
    )
    bins = _bins(grid, count)
    orders = list(range(count))
    field, guides = mode_launch(grid, bins, orders)
    _, output = guided_run(grid, field, spacing=spacing)
    run = measured_rates(output, bins, guides, orders, length)
    exact = np.array(
        [beta[order] for (_, beta, _), order in zip(guides, orders, strict=True)]
    )
    return run - exact


@pytest.mark.slow
def test_lattice_error_falls_with_the_spacing_to_the_model_floor():
    """V4: V3's error at four spacings, each half the last, at 1064 nm."""
    length = 0.8 * Z_P
    errors = {
        divisor: _spectrum_errors(1064e-9, 60e-9, 6, Z_P / divisor, length)
        for divisor in (10, 20, 40, 80)
    }
    # The measured table (phase 1 of SEP 57, within 0.02 of section 4.4's prototype
    # for LP01-LP05): under 0.8 rad/m at z_p/10, 0.45 at z_p/20 and 0.15 at z_p/40 for
    # LP01-LP06; at z_p/80 the error is the model's own (section 4.2), under 0.12.
    for divisor, bound in ((10, 0.8), (20, 0.45), (40, 0.15), (80, 0.12)):
        assert np.max(np.abs(errors[divisor])) < bound, divisor
    # The second difference of the spacings, which sets how long the self-imaging
    # stays sharp, moves by under 0.1 rad/m at the default spacing against -12.2.
    assert np.max(np.abs(np.diff(errors[20], 2))) < 0.1


@pytest.mark.slow
def test_window_at_twice_the_aperture_is_the_smallest_that_leaves_the_spectrum(
    monkeypatch,
):
    """V10: the remainder's window at one, two and four times the aperture."""
    from solprop.translate import index_profile  # noqa: PLC0415

    length = 0.8 * Z_P
    errors = {}
    for multiple in (1.0, 2.0, 4.0):
        monkeypatch.setattr(index_profile, "WINDOW_MULTIPLE", multiple)
        errors[multiple] = _spectrum_errors(1064e-9, 60e-9, 7, Z_P / 20, length)
    # Doubling the default changes nothing at V3's tolerance on LP01-LP06 (measured
    # 0.002 rad/m on LP06); halving it leaves the modes near the cladding without
    # their obliquity (measured 0.28, 1.36 and 0.97 rad/m on LP05-LP07). LP07, the
    # mode nearest the cladding, has its rate measured over 0.8 z_p only to a few
    # hundredths of a rad/m: at one window it differs by 0.02 between platforms' FFT
    # libraries, so its doubling is held to that measurement's own reach.
    doubled = np.abs(errors[4.0] - errors[2.0])
    assert np.max(doubled[:6]) < 0.01
    assert doubled[6] < 0.05
    assert np.max(np.abs(errors[1.0] - errors[2.0])) > 0.25


@pytest.mark.medium
def test_a_lossy_medium_changes_the_amplitude_by_the_absorption_across_the_profile():
    """V18: a complex index, against the closed form of the constant offset."""
    grid, _ = GRIDS["envelope 1064 nm"]
    bins = _bins(grid, 3)
    index = INDEX + 2e-5j
    shape = ProfileShape(
        lambda x, y: np.ones_like(x),
        lambda x, y: (np.zeros_like(x), np.zeros_like(x)),
        "constant",
    )
    medium = SpatialMedium(index, profile=SeparableProfile((shape,), (CONTRAST,)))
    field = np.zeros((SPACE.n_r, 1, grid.n_omega), dtype=complex)
    field[:, 0, bins] = np.exp(-((SPACE.k_r / 4e5) ** 2))[:, None]
    _, output = guided_run(grid, field, spacing=SPACING, medium=medium, rtol=1e-12)
    start = output.plane_field(0, convention="fft")[:, 0, bins]
    end = output.plane_field(-1, convention="fft")[:, 0, bins]
    root = np.sqrt((index * grid.omega[bins] / C) ** 2 - SPACE.k_r[:, None] ** 2)
    kappa = np.conj(np.sqrt((index * grid.omega[bins] / C) ** 2))
    k = kappa.real
    u0 = math.sqrt(1 - 2 * CONTRAST) - 1
    weights = window(SPACE.k_r[:, None], k[None, :], aperture=math.sqrt(2 * CONTRAST))
    kz = np.sqrt(np.maximum(k**2 - SPACE.k_r[:, None] ** 2, 0.0))
    obliquity = np.zeros_like(weights)
    live = weights > 0
    obliquity[live] = (weights * SPACE.k_r[:, None] ** 2 / (kz * (kz + k)))[live]
    # The route advances a column by exp(-i conj(root) z) (loss: Im root > 0); the
    # planes and the remainder add (1 + C) kappa u0, whose imaginary part is the
    # absorption the cladding lacks relative to the axis (section 4.3).
    rate = np.conj(root) + (1 + obliquity) * kappa * u0
    expected = np.exp(-1j * rate * LENGTH) * start
    scale = np.max(np.abs(start))
    assert_allclose(end, expected, rtol=1e-7, atol=1e-12 * scale)
    # Non-vacuity: the profile's share of the absorption changes the amplitude by
    # far more than the tolerance over the run.
    change = np.abs(np.exp(-1j * (1 + obliquity) * kappa * u0 * LENGTH)) - 1
    assert np.max(np.abs(change)) > 1e-5


@pytest.mark.medium
def test_line_grid_carries_the_graded_slab_modes():
    """The graded slab on a LineGrid: its modes against the witness and the ladder.

    V8's one-dimensional form of equation (2), ``k sqrt(1 - eps (g + 1/2))``, for the
    modes inside the core; the witness's dense units for all of them.
    """
    from oracles.graded_grid import Guide  # noqa: PLC0415
    from solprop.grid import LineGrid  # noqa: PLC0415

    space = LineGrid(3 * RADIUS, 256)
    grid, _ = GRIDS["envelope 1064 nm"]
    bins = _bins(grid, 4)
    field = np.zeros((space.n_columns, 1, grid.n_omega), dtype=complex)
    guides = []
    for order, index in enumerate(bins):
        k = INDEX * grid.omega[index] / C
        guide = Guide("line", k, RADIUS, CONTRAST, n_points=256, extent=3.0)
        # The witness's points are the grid's, its DFT is the unitary one.
        assert_allclose(guide.points, space.x, rtol=0, atol=1e-18)
        beta, vectors = guide.bound(order + 1)
        field[:, 0, index] = np.fft.fft(vectors[:, order])
        guides.append((guide, beta, vectors))
    chosen = SimulationSettings(
        save_planes=[LENGTH],
        backend="numpy_ref",
        index_planes=SPACING,
        controller=PIController(rtol=1e-10, atol=0.0),
        boundary_check=None,
    )
    simulation = Simulation.from_free(
        grid,
        space,
        SpatialMedium(INDEX, profile=FIBRE),
        [],
        field,
        settings=chosen,
        noise=None,
        absorber=False,
        frame=unframed(grid),
    )
    output = simulation.run()
    start = np.fft.ifft(output.plane_field(0, convention="fft")[:, 0, :], axis=0)
    end = np.fft.ifft(output.plane_field(-1, convention="fft")[:, 0, :], axis=0)
    weights = window
    for order, (index, (guide, beta, vectors)) in enumerate(
        zip(bins, guides, strict=True)
    ):
        amplitude = np.vdot(start[:, index], end[:, index]) / np.vdot(
            start[:, index], start[:, index]
        )
        rate = -np.angle(amplitude) / LENGTH
        rate += np.round((beta[order] - rate) * LENGTH / (2 * np.pi)) * (
            2 * np.pi / LENGTH
        )
        unit = guide.unit(
            SPACING, weights(guide.k_perp, guide.wavenumber, aperture=guide.aperture)
        )
        carried = np.linalg.matrix_power(unit, 5) @ vectors[:, order]
        dense = -np.angle(np.vdot(vectors[:, order], carried)) / LENGTH
        dense += np.round((beta[order] - dense) * LENGTH / (2 * np.pi)) * (
            2 * np.pi / LENGTH
        )
        # As V3 on the radial grid: the run carries the launch as the witness does,
        # to the integration error; the FFT pair is exact, so closer still.
        assert abs(rate - dense) < 1e-4
        # The slab ladder for the modes inside the core, to the lattice's error.
        assert abs(rate - guide.ladder(4)[order]) < 0.3


@pytest.mark.slow
def test_self_imaging_over_ten_periods_matches_the_dense_exponential():
    """V5: the on-axis intensity of a 10 um beam over ten periods, linear."""
    from scipy import linalg  # noqa: PLC0415

    from oracles.graded_grid import Guide  # noqa: PLC0415

    length = 10 * Z_P
    grid = EnvelopeGrid.from_limits(length, 1064e-9, (1004e-9, 1124e-9), 1e-12)
    index = 0
    k = INDEX * grid.omega[index] / C
    hankel = SPACE.hankel
    radial = np.exp(-((SPACE.r / 10e-6) ** 2))
    field = np.zeros((SPACE.n_r, 1, grid.n_omega), dtype=complex)
    field[:, 0, index] = hankel.forward(radial)
    planes = list(np.linspace(Z_P / 2, length, 40))
    _, output = guided_run(grid, field, spacing=Z_P / 20, save_planes=planes)
    j1 = hankel.j1
    projection = hankel.forward_scale * (j1[:, None] / j1[None, :]) * hankel.matrix
    inverse = np.linalg.inv(projection)
    run_axis = np.array(
        [
            abs(inverse[0] @ output.plane_field(p, convention="fft")[:, 0, index]) ** 2
            for p in range(1, len(planes) + 1)
        ]
    )
    guide = Guide("radial", k, RADIUS, CONTRAST, n_points=SPACE.n_r, extent=3.0)
    values, vectors = guide.one_way()
    root = vectors @ np.diag(np.sqrt(values.astype(complex))) @ vectors.T
    start = radial / j1
    dense_axis = np.array(
        [abs((linalg.expm(-1j * z * root) @ start)[0] * j1[0]) ** 2 for z in planes]
    )
    # The dense exponential of M^(1/2) holds the cladding and the light that is not
    # guided. Three terms separate the run from it: the lattice's and the model's
    # phase errors, 0.1 to 0.25 rad/m on the modes this beam fills (sections 4.2 and
    # 4.4), which reach 1e-3 rad over 6 mm, and the factor e^G between the model's
    # variable and the field, under 1e-3 inside a 10 um beam (section 4.2). Measured,
    # 1.3e-3 of the peak, largest at the refocusing planes; three times it holds.
    assert np.max(np.abs(run_axis - dense_axis)) < 3e-3 * np.max(dense_axis)
    # Non-vacuity: the beam does image itself; the sampled axis swings fourfold.
    assert np.max(dense_axis) > 4 * np.min(dense_axis)


@pytest.mark.slow
def test_an_offset_beam_oscillates_at_the_ray_period():
    """V12: the centroid of a beam launched off axis on the Cartesian grid, linear."""
    from solprop.grid import FreeGrid  # noqa: PLC0415

    length = 2 * Z_P
    grid = EnvelopeGrid.from_limits(length, 1064e-9, (1050e-9, 1080e-9), 1e-12)
    space = FreeGrid(40e-6, 72, 40e-6, 72)
    offset, waist = 6e-6, 8e-6
    x, y = np.asarray(space.x), np.asarray(space.y)
    beam = np.exp(-(((x[None, :] - offset) ** 2) + y[:, None] ** 2) / waist**2)
    field = np.zeros((space.n_columns, 1, grid.n_omega), dtype=complex)
    field[:, 0, 0] = np.fft.fft2(beam).ravel()
    planes = list(np.linspace(length / 16, length, 16))
    settings = SimulationSettings(
        save_planes=planes,
        backend="numpy_ref",
        index_planes=Z_P / 20,
        integrator=LowStorageRungeKutta(),
        boundary_check=None,
    )
    simulation = Simulation.from_free(
        grid,
        space,
        SpatialMedium(INDEX, profile=FIBRE),
        [],
        field,
        settings=settings,
        noise=None,
        absorber=False,
        frame=unframed(grid),
    )
    output = simulation.run()
    centroids = []
    for plane in range(len(planes) + 1):
        values = output.plane_field(plane, convention="fft")[:, 0, 0]
        intensity = np.abs(np.fft.ifft2(values.reshape(72, 72))) ** 2
        centroids.append(float(np.sum(intensity * x[None, :]) / np.sum(intensity)))
    z = np.concatenate(([0.0], planes))
    # The paraxial ray of the parabola: x0 cos(2 pi z / (2 z_p)). A 10 um beam fills
    # modes whose spacings depart from the ladder's by under a part in 1e3 (section
    # 4.1), and the lattice adds under 0.2 rad/m: the centroid follows the ray to
    # 2 % of the offset over one period.
    ray = offset * np.cos(np.pi * z / Z_P)
    assert np.max(np.abs(np.array(centroids) - ray)) < 0.02 * offset


def _kerr_run(grid, spacing, *, kerr, rtol, energy=1e-6, planes=None):
    from solprop.nonlinear.responses import KerrResponse  # noqa: PLC0415
    from solprop.physdata.nonlinear_data import chi3_from_n2  # noqa: PLC0415
    from solprop.pulses import GaussianPulse, SpatialPulse  # noqa: PLC0415

    # Fused silica's n2, 2.6e-20 m^2/W; a 300 fs pulse of 1 uJ in a 10 um beam has a
    # Kerr phase rate of about 1e3 rad/m on its axis, tens of times the use case's.
    responses = [KerrResponse(chi3_from_n2(2.6e-20, INDEX), thg=False)] if kerr else []
    pulse = SpatialPulse(
        GaussianPulse(wavelength=1064e-9, fwhm=300e-15, energy=energy), 10e-6
    )
    settings = SimulationSettings(
        save_planes=[grid.length] if planes is None else planes,
        backend="numpy_ref",
        index_planes=spacing,
        controller=PIController(rtol=rtol, atol=0.0),
        boundary_check=None,
    )
    simulation = Simulation.from_free(
        grid,
        SPACE,
        SpatialMedium(INDEX, profile=FIBRE),
        responses,
        pulse,
        settings=settings,
        noise=None,
        absorber=False,
    )
    return simulation.run()


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("envelope", marks=pytest.mark.medium),
        # The field grid's 0.8 to 1.5 um band takes 50 s on the reference.
        pytest.param("field", marks=pytest.mark.slow),
    ],
)
def test_kerr_conserves_the_energy_over_ten_units(kind):
    """V7: the energy statistic with a Kerr response and the absorbers off."""
    length = 10 * SPACING
    planes = list(np.linspace(2 * SPACING, length, 5))
    if kind == "envelope":
        grid = EnvelopeGrid.from_limits(length, 1064e-9, (1000e-9, 1130e-9), 1.5e-12)
    else:
        grid = FieldGrid.from_limits(length, 1064e-9, (800e-9, 1500e-9), 1.5e-12)
    output = _kerr_run(grid, SPACING, kerr=True, rtol=1e-9, planes=planes)
    energy = output["stats/energy"]
    # The Kerr term conserves the axial flux as the route without a profile does
    # (section 4.3), and the 10 um beam keeps its power inside the window: the energy
    # moves by the integration error at rtol 1e-9 over ten units, measured at under
    # 1e-8, and the linear model's own oscillation of 8e-9 (V6).
    assert np.max(np.abs(energy / energy[0] - 1)) < 1e-7


@pytest.mark.slow
def test_kerr_leaves_the_lattice_error_of_the_linear_run():
    """V7: a pulse's field after two periods at three spacings against a fourth."""
    length = 2 * Z_P
    grid = EnvelopeGrid.from_limits(length, 1064e-9, (1000e-9, 1130e-9), 2e-12)
    errors = {}
    for kerr in (False, True):
        reference = _kerr_run(grid, Z_P / 80, kerr=kerr, rtol=1e-9).plane_field(-1)
        errors[kerr] = [
            np.linalg.norm(
                _kerr_run(grid, Z_P / d, kerr=kerr, rtol=1e-9).plane_field(-1)
                - reference
            )
            / np.linalg.norm(reference)
            for d in (10, 20, 40)
        ]
    nonlinear = _kerr_run(grid, Z_P / 20, kerr=True, rtol=1e-9).plane_field(-1)
    linear = _kerr_run(grid, Z_P / 20, kerr=False, rtol=1e-9).plane_field(-1)
    # Non-vacuity: the Kerr term changes the field by more than its norm (measured
    # 1.24), so a composition that did not commute with it would show.
    assert np.linalg.norm(nonlinear - linear) > 0.5 * np.linalg.norm(linear)
    # Section 4.4: the phases commute with the response, so the lattice's error with
    # it is the linear run's within a factor two (measured 1.16, 1.98 and 1.90 at
    # z_p/10, /20 and /40 against z_p/80, which itself errs by about half the z_p/40
    # figure); 2.5 holds that reference's share.
    for nonlinear_error, linear_error in zip(errors[True], errors[False], strict=True):
        assert nonlinear_error < 2.5 * linear_error


@pytest.mark.medium
@pytest.mark.parametrize("kerr", [False, True])
def test_radial_and_cartesian_grids_agree_on_a_centred_beam(kerr):
    """V8: the same centred beam in the same fibre on RadialGrid and FreeGrid."""
    from solprop.grid import FreeGrid  # noqa: PLC0415
    from solprop.nonlinear.responses import KerrResponse  # noqa: PLC0415
    from solprop.physdata.nonlinear_data import chi3_from_n2  # noqa: PLC0415

    grid = EnvelopeGrid.from_limits(LENGTH, 1064e-9, (1050e-9, 1080e-9), 1e-12)
    responses = [KerrResponse(chi3_from_n2(2.6e-20, INDEX), thg=False)] if kerr else []
    waist = 8e-6
    radial = np.zeros((SPACE.n_r, 1, grid.n_omega), dtype=complex)
    profile = np.exp(-((SPACE.r / waist) ** 2))
    # A field of 1e9 V/m on the axis in every bin: a Kerr phase of tens of rad/m.
    radial[:, 0, :] = (1e9 * SPACE.hankel.forward(profile))[:, None] * grid.active_mask
    space = FreeGrid(40e-6, 72, 40e-6, 72)
    x, y = np.asarray(space.x), np.asarray(space.y)
    beam = np.exp(-(x[None, :] ** 2 + y[:, None] ** 2) / waist**2)
    cartesian = np.zeros((space.n_columns, 1, grid.n_omega), dtype=complex)
    cartesian[:, 0, :] = (1e9 * np.fft.fft2(beam).ravel())[:, None] * grid.active_mask
    axes = []
    for transverse, field in ((SPACE, radial), (space, cartesian)):
        settings = SimulationSettings(
            save_planes=[LENGTH],
            backend="numpy_ref",
            index_planes=SPACING,
            integrator=LowStorageRungeKutta(),
            boundary_check=None,
        )
        output = Simulation.from_free(
            grid,
            transverse,
            SpatialMedium(INDEX, profile=FIBRE),
            responses,
            field,
            settings=settings,
            noise=None,
            absorber=False,
            frame=unframed(grid),
        ).run()
        end = output.plane_field(-1, convention="fft")[:, 0, :]
        if transverse is SPACE:
            axes.append(SPACE.spectral_weights / (2 * np.pi) @ end)
        else:
            plane = np.fft.ifft2(end.reshape(72, 72, -1), axes=(0, 1))
            axes.append(plane[36, 36])
    # The on-axis field at the end, every bin: the radial grid read through its exact
    # axis weights. The two grids' own transverse resolution sets the difference,
    # measured at 2.6e-6 of the axis intensity with 128 x 128 points (converged with
    # 160 and 192) and a few 1e-5 with 72 x 72.
    scale = np.max(np.abs(axes[0]))
    assert np.max(np.abs(axes[0] - axes[1])) < 1e-4 * scale


@pytest.mark.medium
@pytest.mark.parametrize(("power", "bound"), [(5e4, 3e-6), (5e5, 3e-5)])
def test_the_production_configuration_runs_and_its_two_marches_agree(power, bound):
    """Kerr and Raman on an envelope grid, low-storage on the lattice's own schedule.

    The configuration the use case runs: the low-storage march takes one step per
    interval, four evaluations, where the adaptive march takes seven once its start
    has grown to the interval, whose error estimate there is about 1e-2 of its
    default tolerance: the lattice sets the step.
    """
    from solprop.nonlinear.raman import (  # noqa: PLC0415
        DampedOscillator,
        RamanResponse,
        undamped_dephasing,
    )
    from solprop.nonlinear.responses import KerrResponse  # noqa: PLC0415
    from solprop.physdata.nonlinear_data import chi3_from_n2  # noqa: PLC0415
    from solprop.pulses import GaussianPulse, SpatialPulse  # noqa: PLC0415

    grid = EnvelopeGrid.from_limits(LENGTH, 1064e-9, (1000e-9, 1130e-9), 3e-12)
    # Silica's n2 and a single damped oscillator for the delayed share, its shift
    # silica's 13 THz: what matters here is a Raman term the stages integrate.
    responses = [
        KerrResponse(0.82 * chi3_from_n2(2.6e-20, INDEX), thg=False),
        RamanResponse(
            (DampedOscillator(4e-23, 2 * np.pi * 13e12, undamped_dephasing()),),
            thg=False,
        ),
    ]
    pulse = SpatialPulse(
        GaussianPulse(wavelength=1064e-9, fwhm=500e-15, energy=power * 500e-15 * 1.064),
        10e-6,
    )
    ends = []
    for integrator in (LowStorageRungeKutta(), None):
        settings = SimulationSettings(
            save_planes=[LENGTH],
            backend="numpy_ref",
            integrator=integrator,
            boundary_check=None,
            controller=PIController(rtol=1e-8, atol=0.0),
        )
        simulation = Simulation.from_free(
            grid,
            SPACE,
            SpatialMedium(INDEX, profile=FIBRE),
            responses,
            pulse,
            settings=settings,
            noise=None,
        )
        output = simulation.run()
        ends.append(output.plane_field(-1))
        if integrator is not None:
            lattice = simulation.run_request().lattice
            assert lattice is not None
            intervals = 2 * int(np.sum(lattice.units))
            assert int(np.sum(output["step_history/counts"])) == intervals
    # RK4 against DOPRI5 at rtol 1e-8 on the same lattice: their difference is RK4's
    # error at one interval a step (DOPRI5's own, against rtol 1e-11, is 1e-8). Over
    # ten intervals, measured: 1.1e-7 of the field from the remainder alone, 5.3e-7
    # with Kerr at 50 kW (the use case's power) and 9.1e-6 at 500 kW.
    scale = np.max(np.abs(ends[1]))
    assert np.max(np.abs(ends[0] - ends[1])) < bound * scale
