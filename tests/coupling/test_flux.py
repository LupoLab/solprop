# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A spatial plane's energy as its exact axial Poynting flux (SEP 62 section 4.2)."""

import math

import h5py
import numpy as np
import pytest

from solprop.constants import EPS0, C
from solprop.coupling import FieldPlane, PlaneGeometry
from solprop.coupling.flux import column_flux, flux_amplitudes, per_component_flux
from solprop.fourier import energy_weights
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, RadialGrid
from solprop.processing.plane_file import load_field_plane, save_field_plane
from solprop.pulses import GaussianPulse, PulseSum, SpatialPulse
from solprop.spatial import SpatialFlux, SpatialMedium, spatial_energy_spectrum

MU0 = 1.0 / (EPS0 * C**2)
VACUUM = SpatialMedium()
PULSE = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
PEAK = GaussianPulse(wavelength=850e-9, fwhm=40e-15, peak_power=2e7)


def narrow_grid() -> EnvelopeGrid:
    """Return a cheap envelope grid around 800 nm."""
    return EnvelopeGrid.from_limits(0.1, 800e-9, (700e-9, 900e-9), 200e-15)


def poynting(q_x, q_y, k_z, omega, e_x, e_y) -> np.ndarray:
    """Return ``Re(E x H*)_z / (eps0 c)`` of plane waves, from ``H = k x E / (w mu0)``.

    The waves are transverse, ``k . E = 0``, which gives ``E_z``.
    """
    e_z = -(q_x * e_x + q_y * e_y) / k_z
    h_x = (q_y * e_z - k_z * e_y) / (omega * MU0)
    h_y = (k_z * e_x - q_x * e_z) / (omega * MU0)
    return np.real(e_x * np.conj(h_y) - e_y * np.conj(h_x)) / (EPS0 * C)


def random_field(shape, seed=62) -> np.ndarray:
    """Return a reproducible complex Gaussian array."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


@pytest.mark.parametrize("index", [1.0, 1.5 + 0.5j])
@pytest.mark.parametrize("n_pol", [1, 2])
@pytest.mark.parametrize(
    "space", [LineGrid(10e-6, 48), FreeGrid(8e-6, 32, 6e-6, 20)], ids=["line", "plane"]
)
def test_the_flux_is_the_poynting_flux_of_the_wave(space, n_pol, index):
    omega = 2 * np.pi * C / np.array([1530e-9, 810e-9, 410e-9])
    # A stored column's physical transverse wave vector is minus its own.
    q_x = -np.tile(space.k_x, space.n_y)[:, None]
    q_y = -np.repeat(space.k_y, space.n_x)[:, None]
    # Both grids reach past cutoff at 1530 nm in vacuum.
    k_z = np.sqrt((index * omega / C) ** 2 - q_x**2 - q_y**2 + 0j)
    samples = random_field((space.n_columns, n_pol, omega.size))
    e_y = samples[:, 1] if n_pol == 2 else np.zeros_like(samples[:, 0])
    expected = poynting(q_x, q_y, k_z, omega, samples[:, 0], e_y)
    flux = column_flux(samples, C * k_z / omega, omega, space)
    # A few products per value; the cancellation in the test's own E x H* near
    # grazing incidence, and in k_z itself, sets the margin over the unit roundoff.
    live = np.real(k_z) > 0
    np.testing.assert_allclose(flux[live], expected[live], rtol=1e-12, atol=0)
    # An evanescent column of a lossless medium carries none, exactly.
    assert np.any(~live) == (index == 1.0) and np.all(flux[~live] == 0.0)
    blocks = [
        column_flux(samples[part], (C * k_z / omega)[part], omega, space, columns=part)
        for part in (slice(0, 7), slice(7, None))
    ]
    # The same products, some of them in another SIMD lane: a few roundings.
    np.testing.assert_allclose(np.concatenate(blocks), flux, rtol=1e-14, atol=0)


def test_s_and_p_waves_carry_cos_and_one_over_cos():
    space = LineGrid(20e-6, 16)
    column = 3
    # The frequency at which this column travels at 30 degrees in vacuum.
    omega = np.array([2.0 * C * space.k_x[column]])
    cosine = np.sqrt(0.75)
    admittance = np.zeros((space.n_columns, 1), complex)
    admittance[column] = cosine
    samples = np.zeros((space.n_columns, 2, 1), complex)
    samples[column, 1] = 1.0
    s_wave = column_flux(samples, admittance, omega, space)[column, 0]
    p_wave = column_flux(samples[:, ::-1], admittance, omega, space)[column, 0]
    # Closed forms, evaluated in a handful of operations.
    assert s_wave == pytest.approx(cosine, rel=1e-14)
    assert p_wave == pytest.approx(1.0 / cosine, rel=1e-14)
    assert p_wave / s_wave == pytest.approx(4.0 / 3.0, rel=1e-14)
    # At k_z = 0, which the other columns hold here, there is no flux and no E_z.
    everywhere = column_flux(np.ones_like(samples), admittance, omega, space)
    assert np.flatnonzero(everywhere[:, 0]).tolist() == [column]


@pytest.mark.parametrize("index", [1.0, 1.5 + 0.5j])
def test_a_radial_plane_takes_the_azimuthal_mean(index):
    space = RadialGrid(20e-6, 24)
    omega = 2 * np.pi * C / np.array([1500e-9, 800e-9])
    q = np.asarray(space.k_r)[:, None]
    k_z = np.sqrt((index * omega / C) ** 2 - q**2 + 0j)
    samples = random_field((space.n_columns, 2, omega.size))
    # |q . E|^2 holds the azimuth's second harmonic at most: 64 angles average it
    # exactly.
    angles = 2 * np.pi * np.arange(64) / 64
    mean = np.mean(
        [
            poynting(
                q * np.cos(phi),
                q * np.sin(phi),
                k_z,
                omega,
                samples[:, 0],
                samples[:, 1],
            )
            for phi in angles
        ],
        axis=0,
    )
    flux = column_flux(samples, C * k_z / omega, omega, space)
    # The rounding of a 64-term mean of single products.
    np.testing.assert_allclose(flux, mean, rtol=1e-13, atol=0)


@pytest.mark.parametrize("n_pol", [1, 2])
@pytest.mark.parametrize(
    "space",
    [LineGrid(10e-6, 48), FreeGrid(8e-6, 32, 6e-6, 20), RadialGrid(20e-6, 24)],
    ids=["line", "plane", "radial"],
)
def test_the_amplitudes_squares_are_the_flux(space, n_pol):
    omega = 2 * np.pi * C / np.array([1530e-9, 810e-9, 410e-9])
    radial = isinstance(space, RadialGrid)
    square = np.asarray(space.k_r) ** 2 if radial else space.kperp_sq
    # Both Cartesian grids reach past cutoff at 1530 nm.
    k_z = np.sqrt((omega / C) ** 2 - square[:, None] + 0j)
    samples = random_field((space.n_columns, n_pol, omega.size))
    columns = slice(3, 19)
    amplitudes, flux = (
        measure(
            samples[columns], (C * k_z / omega)[columns], omega, space, columns=columns
        )
        for measure in (flux_amplitudes, column_flux)
    )
    squares = np.sum(np.abs(amplitudes) ** 2, axis=1)
    np.testing.assert_allclose(squares, flux, rtol=1e-13, atol=0)


def test_the_component_energy_is_the_old_measure():
    grid = narrow_grid()
    space = RadialGrid(60e-6, 64)
    beam = SpatialPulse(PULSE, 10e-6)
    plane = FieldPlane.from_pulse(
        beam, grid, PlaneGeometry(0.0), space=space, medium=VACUUM
    )
    flux = SpatialFlux.resolve(grid, space, VACUUM)
    # |E|^2 does not see the conjugation between the conventions, and the two sums
    # take the same products in the same order: equal to the bit.
    old = spatial_energy_spectrum(plane.samples, flux)
    assert plane.component_energy() == float(np.sum(old))
    # E_z adds 1 / (k w)^2 of the energy, 1.6e-4 here.
    assert plane.energy() / plane.component_energy() - 1 == pytest.approx(
        (800e-9 / (2 * np.pi * 10e-6)) ** 2, rel=0.05
    )
    np.testing.assert_array_equal(
        per_component_flux(plane.samples, flux.admittance()),
        np.real(flux.admittance()) * np.sum(np.abs(plane.samples) ** 2, axis=1),
    )


@pytest.mark.parametrize("waist", [10e-6, 100e-6])
@pytest.mark.parametrize("tilt", [0.0, 0.1])
def test_a_requested_energy_is_the_planes_energy(waist, tilt):
    grid = narrow_grid()
    space = LineGrid(4 * waist, 384)
    beam = SpatialPulse(PULSE, waist, tilt=(tilt, 0.0))
    plane = FieldPlane.from_pulse(
        beam, grid, PlaneGeometry(0.0), space=space, medium=VACUUM
    )
    # The launch's own normalisation and three sums over the plane.
    assert plane.energy() == pytest.approx(1e-6, rel=1e-12)
    # The p beam's E_z holds the mean square of its angles, tilt and divergence, to
    # leading order: the next is a few per cent of it at 0.1 rad.
    share = tilt**2 + (800e-9 / (2 * np.pi * waist)) ** 2
    assert plane.energy() / plane.component_energy() - 1 == pytest.approx(
        share, rel=0.05
    )


@pytest.mark.parametrize(
    "space", [FreeGrid(40e-6, 48, 40e-6, 32), RadialGrid(4e-5, 64)]
)
def test_a_requested_energy_is_the_energy_of_a_plane_in_two_dimensions(space):
    beam = SpatialPulse(PULSE, 10e-6)
    plane = FieldPlane.from_pulse(
        beam, narrow_grid(), PlaneGeometry(0.0), space=space, medium=VACUUM
    )
    # As on the line.
    assert plane.energy() == pytest.approx(1e-6, rel=1e-12)


@pytest.mark.parametrize(
    ("window", "share"), [(1.5, 0.988), (1.0, 0.860), (0.7, 0.619)]
)
def test_a_clipped_beam_is_not_restored(window, share):
    grid = narrow_grid()
    waist = 100e-6
    space = RadialGrid(window * waist, 64)
    index = np.where(grid.omega > 0, 1.0, 0.0)
    beam = SpatialPulse(PULSE, waist)
    plane = FieldPlane.from_pulse(
        beam, grid, PlaneGeometry(0.0), space=space, index=index
    )
    # The request is met over the beam's whole plane; the window's share of it is
    # the reference measure n eps0 c |E|^2 / 2 of the nodes the grid holds.
    nodes = np.column_stack((space.r, np.zeros(space.n_r)))
    field = beam.incident(grid, nodes, index=index).field[:, 0]
    columns = np.moveaxis(space.hankel.forward(np.moveaxis(field, 0, -1)), -1, 0)
    bins = energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    density = np.sum(space.spectral_weights[:, None] * np.abs(columns) ** 2, axis=0)
    expected = float(np.sum(0.5 * EPS0 * C * bins * index * density))
    # Two orders of the same weighted sum.
    assert plane.energy() == pytest.approx(expected, rel=1e-12)
    # The quoted digits.
    assert plane.energy() == pytest.approx(share * 1e-6, abs=6e-10)


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize(
    "temporal",
    [PULSE, PEAK, PulseSum((PULSE, PEAK))],
    ids=["energy", "peak-power", "sum"],
)
def test_a_request_on_a_line_is_per_metre(temporal, order):
    grid = narrow_grid()
    waist = 10e-6
    index = np.where(grid.omega > 0, 1.0, 0.0)
    plane = FieldPlane.from_pulse(
        SpatialPulse(temporal, waist, m=order),
        grid,
        PlaneGeometry(0.0),
        space=LineGrid(4 * waist, 384),
        index=index,
    )
    # In a medium without dispersion each member's profile integrates to one, so the
    # line carries per metre what the temporal pulse carries by itself.
    power = np.abs(temporal.build(grid)[0, 0]) ** 2
    bins = energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    # The pulses' content outside the grid's band, which the plane does not hold.
    assert plane.energy() == pytest.approx(float(np.sum(bins * power)), rel=1e-11)


def test_a_beam_clipped_by_a_line_is_not_restored():
    grid = narrow_grid()
    waist = 100e-6
    plane = FieldPlane.from_pulse(
        SpatialPulse(PULSE, waist),
        grid,
        PlaneGeometry(0.0),
        space=LineGrid(0.7 * waist, 256),
        index=np.where(grid.omega > 0, 1.0, 0.0),
    )
    # A Gaussian's share within |x| < X is erf(sqrt(2) X / w). The periodic sum over
    # the cut profile is a trapezoid rule, whose end correction is 5e-6 of it.
    expected = 1e-6 * math.erf(math.sqrt(2) * 0.7)
    assert plane.energy() == pytest.approx(expected, rel=1e-5)


def test_overlapping_members_interfere():
    space = RadialGrid(60e-6, 64)

    def launched(grid, *members):
        """Return the plane of a sum of pulses in one 10 um beam, and its build."""
        beam = SpatialPulse(PulseSum(members), 10e-6)
        plane = FieldPlane.from_pulse(
            beam, grid, PlaneGeometry(0.0), space=space, medium=VACUUM
        )
        return plane, beam.build(grid, space, medium=VACUUM)

    # Two equal fields add to twice the field.
    twice, _ = launched(narrow_grid(), PULSE, PULSE)
    # As for one beam: the launch's normalisation and the sums over the plane.
    assert twice.energy() == pytest.approx(4e-6, rel=1e-12)

    wide = FieldGrid.from_limits(0.1, 800e-9, (300e-9, 2500e-9), 300e-15)
    colours = [
        GaussianPulse(wavelength=wavelength, fwhm=30e-15, energy=1e-6)
        for wavelength in (400e-9, 1500e-9)
    ]
    plane, _ = launched(wide, *colours)
    blue = wide.omega > 2 * np.pi * C / 700e-9
    spectrum = plane.spectral_energy()
    # Each colour's bins keep the measure its own request was met in; what is left
    # is the colours' overlap at 700 nm.
    assert np.sum(spectrum[blue]) == pytest.approx(1e-6, rel=1e-9)
    assert np.sum(spectrum[~blue]) == pytest.approx(1e-6, rel=1e-9)

    grid = narrow_grid()
    mixed, built = launched(grid, PULSE, PEAK)
    flux = SpatialFlux.resolve(grid, space, VACUUM)
    # A square root, a product and the two sums over 64 columns, per bin.
    np.testing.assert_allclose(
        mixed.spectral_energy(), spatial_energy_spectrum(built, flux), rtol=1e-13
    )


def _names(file: h5py.File) -> list[str]:
    """Return the path of every item of a file, followed by its attributes' values."""
    names: list[str] = []

    def _visit(name: str, item: h5py.HLObject) -> None:
        names.append(" ".join([name, *map(str, item.attrs.values())]))

    file.visititems(_visit)
    return names


def test_a_plane_file_without_a_grid_in_its_metric_reads_back(tmp_path):
    grid = narrow_grid()
    index = np.where(grid.omega > 0, 1.0, 0.0)
    plane = FieldPlane.from_pulse(
        SpatialPulse(PULSE, 10e-6),
        grid,
        PlaneGeometry(0.0),
        space=RadialGrid(60e-6, 64),
        index=index,
    )
    path = tmp_path / "plane.h5"
    save_field_plane(plane, path)
    # The file holds the grid once, in the basis: it is the layout of every plane
    # file, those written before the metric held a grid included.
    with h5py.File(path) as file:
        text = [name for name in _names(file) if "metric" in name]
    assert text and not any("space" in name for name in text)
    loaded = load_field_plane(path)
    assert loaded.metric.space is loaded.basis.space
    # The same stored arrays through the same sums.
    assert loaded.energy() == plane.energy()
    assert loaded.energy() > loaded.component_energy()
