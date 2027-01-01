# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A radial plane on a Cartesian grid (SEP 62, V30).

The references are formed here: closed-form fields at the Cartesian nodes, which the
samples' own DFT is compared with, and energies by quadrature over the plane waves.
Tolerances are set by the radial transform's truncation and the light the two grids cut,
stated at each test.
"""

import dataclasses
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erf, j0, j1, jn_zeros

from solprop.constants import EPS0, C
from solprop.coupling import (
    FieldPlane,
    FreeSpace,
    PlaneBasis,
    PlaneGeometry,
    PlaneReference,
    ThinLens,
    cartesian,
    to_cartesian,
    transport,
)
from solprop.exceptions import CouplingError
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, RadialGrid
from solprop.physdata.glasses import SellmeierGlass
from solprop.spatial import SpatialMedium

GLASS = SpatialMedium(1.45)
VACUUM = SpatialMedium()
WAIST = 40e-6
WAVELENGTH = 800e-9
RADIAL = RadialGrid(300e-6, 96)
SQUARE = FreeGrid(200e-6, 64, 200e-6, 64)
LIMITS = (600e-9, 1.2e-6)


def _grid(kind="envelope"):
    maker = EnvelopeGrid if kind == "envelope" else FieldGrid
    return maker.from_limits(1.0, WAVELENGTH, LIMITS, 2e-13)


def _line(grid, width):
    """A Gaussian spectrum of relative width `width`, zero off the band."""
    detuning = (grid.omega - grid.omega0) / (width * grid.omega0)
    return np.exp(-(detuning**2)) * grid.active_mask


def _nodes(space, profile, grid, *, jones=(1.0,), width=0.02):
    """Sample ``profile(r) * line(omega) * jones`` at a grid's nodes, V/m."""
    r = np.asarray(space.r)[:, None, None]
    polarised = np.asarray(jones, dtype=complex)[None, :, None]
    return 1e9 * profile(r) * polarised * _line(grid, width)


def _plane(space, samples, grid, medium=GLASS):
    return FieldPlane.from_samples(
        samples, grid, PlaneGeometry(0.0), exterior="zero", space=space, medium=medium
    )


def _beam(space, grid=None, *, waist=WAIST, jones=(1.0,), medium=GLASS, width=0.02):
    grid = _grid() if grid is None else grid
    samples = _nodes(
        space, lambda r: np.exp(-((r / waist) ** 2)), grid, jones=jones, width=width
    )
    return _plane(space, samples, grid, medium)


def _at_nodes(plane):
    """The field at a Cartesian plane's nodes, by a DFT written out here.

    The stored columns are the raw forward DFT of the conjugate field, conjugated: the
    field is their forward DFT over the number of nodes.
    """
    space = plane.basis.space
    square = plane.samples.reshape(space.n_y, space.n_x, *plane.samples.shape[1:])
    field = np.fft.fft2(square, axes=(0, 1)) / space.n_columns
    return field.reshape(plane.samples.shape)


def _departure(plane, reference):
    """Relative error of the field at the nodes, in the norm over nodes and bins."""
    return np.linalg.norm(_at_nodes(plane) - reference) / np.linalg.norm(reference)


# ----------------------------------------------------------------- the field and energy


@pytest.mark.parametrize("kind", ["envelope", "field"])
@pytest.mark.parametrize(
    "space",
    [
        SQUARE,
        FreeGrid(200e-6, 63, 200e-6, 63),  # odd: no node on the axis
        FreeGrid(180e-6, 48, 220e-6, 80),  # unequal windows and spacings
        FreeGrid(170e-6, 64, 170e-6, 64, 0.2),  # room for a collar
    ],
)
@pytest.mark.parametrize("jones", [(1.0,), (0.6, 0.8j)])
def test_a_gaussian_is_its_samples_at_the_cartesian_nodes(kind, space, jones):
    # At the smallest window edge, 4.25 waists, the beam is exp(-18) = 1.4e-8, which
    # folds from one period into the next: 1e-7 allowed.
    grid = _grid(kind)
    moved, report = to_cartesian(_beam(RADIAL, grid, jones=jones), space)
    r = np.asarray(space.r)[:, None, None]
    reference = 1e9 * np.exp(-((r / WAIST) ** 2)) * _line(grid, 0.02)
    reference = reference * np.asarray(jones, dtype=complex)[None, :, None]
    assert _departure(moved, reference) < 1e-7
    assert (moved.units, moved.kind) == ("V/m", "cartesian")
    assert moved.basis.identity == PlaneBasis.of_space(space).identity
    # The radial measure is the azimuthal mean of the Cartesian one: the quadratures of
    # one smooth beam agree far below its tails' share.
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-12)
    assert moved.energy() == pytest.approx(report.energy_out, rel=1e-12)
    assert max(report.window_loss, report.band_loss, report.source_edge) < 1e-12


def test_a_structured_beam_is_its_samples_at_every_colour_and_on_the_axis():
    # A ring, a curved front and a width that varies with frequency, as a broadened beam
    # has. Each colour is held by itself, so an error of phase, order or scale in one
    # cannot hide. The widest, reddest beam is exp(-11) = 1.4e-5 at the edge.
    grid = _grid()
    lit = np.flatnonzero(np.abs(grid.omega / (2 * np.pi * C) - 1.25e6) < 0.4167e6)

    def field(space):
        r = np.asarray(space.r)[:, None]
        detuning = (grid.omega[lit] - grid.omega0) / (0.1 * grid.omega0)
        width = WAIST * grid.omega0 / grid.omega[lit]
        core = np.exp(-((r / width) ** 2) * (1 + 1.5j))
        ring = (r / WAIST) ** 4 * np.exp(-2.0 * (r / WAIST) ** 2 + 0.7j * detuning)
        values = np.zeros((r.size, 1, grid.n_omega), dtype=complex)
        values[:, 0, lit] = 1e9 * (core + 0.4j * ring) * np.exp(1j * detuning**2)
        return values

    moved, report = to_cartesian(_plane(RADIAL, field(RADIAL), grid), SQUARE)
    error = _at_nodes(moved)[:, 0, lit] - field(SQUARE)[:, 0, lit]
    size = np.linalg.norm(field(SQUARE)[:, 0, lit], axis=0)
    blue = grid.omega[lit] > grid.omega0
    assert np.all(np.linalg.norm(error, axis=0) < 2e-5 * size)
    assert np.all(np.linalg.norm(error[:, blue], axis=0) < 1e-7 * size[blue])
    # The node on the axis, where the core alone is 1e9 V/m: no radial node lies there.
    axis = np.flatnonzero(SQUARE.r == 0.0)
    detuning = (grid.omega[lit] - grid.omega0) / (0.1 * grid.omega0)
    np.testing.assert_allclose(
        _at_nodes(moved)[axis[0], 0, lit],
        1e9 * np.exp(1j * detuning**2),
        rtol=1e-7,  # the folded tails, four images of 1.4e-5 squared at the corner less
        atol=0.0,
    )
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-9)


@pytest.mark.parametrize("jones", [(1.0,), (0.6, 0.8j)])
def test_the_energies_are_the_flux_integral_of_the_plane_waves(jones):
    # A steep beam, 2 wavelengths in waist, whose axial field counts: per |E_perp|^2 a
    # ring carries the azimuthal mean of cos (s) and 1 / cos (p). Its spectrum at
    # grazing is exp(-79), so the integral is smooth.
    grid = _grid()
    waist = 2 * WAVELENGTH
    source = RadialGrid(10 * WAVELENGTH, 96)
    space = FreeGrid(8 * WAVELENGTH, 64, 8 * WAVELENGTH, 64)
    plane = _beam(source, grid, waist=waist, jones=jones, medium=VACUUM)
    _, report = to_cartesian(plane, space)

    def energy(omega):
        k = omega / C

        def ring(q):
            cosine = math.sqrt(1 - (q / k) ** 2)
            content = (math.pi * waist**2 * math.exp(-((q * waist) ** 2) / 4)) ** 2
            return q / (2 * math.pi) * content * (cosine + 1 / cosine) / 2

        return quad(ring, 0, 0.99 * k, epsabs=0, epsrel=1e-12)[0]

    power = 1e18 * _line(grid, 0.02) ** 2 * grid.dt / grid.n_t  # Parseval in time
    lit = np.flatnonzero(power > 1e-20 * np.max(power))
    total = 0.5 * EPS0 * C * sum(power[k] * energy(grid.omega[k]) for k in lit)
    # Set by the discrete Hankel sum and by the tail at 4 waists, exp(-32).
    assert report.energy_in == pytest.approx(total, rel=1e-10)
    assert report.energy_out == pytest.approx(total, rel=1e-10)


def test_conversion_commutes_with_a_lens_and_free_space():
    # The same optics on either side of the conversion: the lens curves the front and
    # the gap moves the focus, so a wrong phase, sign or scale of any column shows. The
    # lens is sampled at other nodes, with an error set by the tails at the edge.
    optics = [ThinLens(20e-3, model_error=0.01), FreeSpace(5e-3, GLASS)]
    plane = _beam(RADIAL)
    first, _ = to_cartesian(transport(plane, optics)[0], SQUARE)
    second, _ = transport(to_cartesian(plane, SQUARE)[0], optics)
    error = np.linalg.norm(first.samples - second.samples)
    assert error < 1e-6 * np.linalg.norm(second.samples)
    assert first.reference == second.reference
    assert first.geometry == second.geometry


def test_conversion_keeps_the_plane_around_the_field():
    plane = dataclasses.replace(
        _beam(RADIAL),
        reference=PlaneReference(0.3, 2e-13),
        geometry=PlaneGeometry(0.02, origin=(1e-3, 0.0, 0.02)),
    )
    moved, report = to_cartesian(plane, SQUARE)
    assert moved.reference == plane.reference
    assert moved.geometry == plane.geometry
    assert moved.medium == plane.medium
    assert moved.provenance.source == plane.provenance.source
    assert moved.provenance.history[:-1] == plane.provenance.history
    assert moved.provenance.history[-1].startswith("to_cartesian")
    assert not report.window_spectrum.flags.writeable


def test_a_scalar_plane_stays_scalar():
    # One component is light along x: the same field as two with nothing along y.
    space = FreeGrid(8e-6, 32, 9e-6, 40)
    source = RadialGrid(9e-6, 64)
    scalar, one = to_cartesian(_beam(source, waist=1.6e-6), space)
    vector, two = to_cartesian(_beam(source, waist=1.6e-6, jones=(1.0, 0.0)), space)
    assert scalar.samples.shape[1] == 1
    assert vector.samples.shape[1] == 2
    # The same sums on the same numbers: a rounding budget.
    size = np.max(np.abs(scalar.samples))
    assert np.max(np.abs(vector.samples[:, 0] - scalar.samples[:, 0])) < 1e-13 * size
    assert not np.any(vector.samples[:, 1])
    assert one.energy_out == pytest.approx(two.energy_out, rel=1e-13)


def test_an_empty_plane_and_dark_bins_stay_dark():
    grid = _grid()
    empty = _plane(RADIAL, np.zeros((RADIAL.n_r, 2, grid.n_omega), complex), grid)
    moved, report = to_cartesian(empty, SQUARE)
    assert not np.any(moved.samples)
    assert moved.samples.shape == (SQUARE.n_columns, 2, grid.n_omega)
    totals = (report.energy_in, report.energy_out, report.window_loss)
    assert (*totals, report.band_loss, report.source_edge) == (0.0,) * 5

    samples = _nodes(RADIAL, lambda r: np.exp(-((r / WAIST) ** 2)), grid)
    dark = np.arange(grid.n_omega) % 2 == 1
    samples[:, :, dark] = 0.0
    moved, report = to_cartesian(_plane(RADIAL, samples, grid), SQUARE)
    assert not np.any(moved.samples[:, :, dark])
    assert np.all(np.isfinite(report.window_spectrum))
    assert np.all(np.isfinite(report.edge_spectrum))
    in_report = dark[grid.active_mask & (grid.omega > 0)]
    assert not np.any(report.window_spectrum[in_report])
    assert not np.any(report.band_spectrum[in_report])
    assert not np.any(report.edge_spectrum[in_report])


# -------------------------------------------------------------- the window and the band


def test_light_outside_the_window_is_measured_and_refused():
    # The share of a Gaussian outside a centred square of half-width a is
    # 1 - erf(sqrt(2) a / w)^2. The radial rule sums across the arcs' kink at r = a, an
    # error that falls with the node spacing: 3 % of the share at 96 nodes, 0.3 % at
    # 384.
    plane = _beam(RadialGrid(300e-6, 384))
    half = 1.2 * WAIST
    small = FreeGrid(half, 32, half, 32)
    expected = 1 - erf(np.sqrt(2) * 1.2) ** 2
    with pytest.raises(CouplingError, match="outside the Cartesian window"):
        to_cartesian(plane, small)
    _, report = to_cartesian(plane, small, tolerance=0.1)
    assert report.window_loss == pytest.approx(expected, rel=1e-2)


def test_waves_beyond_the_band_are_measured_and_left_out():
    # |E(kappa)|^2 = exp(-(kappa w)^2 / 2), so the share outside a square of
    # half-width K is 1 - erf(K w / sqrt(2))^2, the flux's cos(theta) within 1e-3 of
    # one here. The kink again: 1.2 % of the share at this radial spacing in kappa.
    plane = _beam(RadialGrid(1200e-6, 384))
    coarse = FreeGrid(200e-6, 10, 200e-6, 10)
    band = np.pi / 40e-6
    expected = 1 - erf(band * WAIST / np.sqrt(2)) ** 2
    with pytest.raises(CouplingError, match="beyond the Cartesian grid's band"):
        to_cartesian(plane, coarse)
    _, report = to_cartesian(plane, coarse, tolerance=0.1)
    assert report.band_loss == pytest.approx(expected, rel=4e-2)
    # Left out, not folded back: the energy falls by about the share.
    assert report.energy_out < report.energy_in


@pytest.mark.parametrize(
    ("jones", "balance"),
    [((1.0,), 1.0), ((0.0, 1.0), -1.0), ((1.0, 1.0j), 0.0), ((1.0, 0.5j), 0.6)],
)
def test_the_band_loss_of_a_steep_ring_depends_on_its_polarisation(jones, balance):
    # A ring at 30 degrees, cut at q/2 in x and not in y: two thirds of the circle is
    # lost, and the lost arcs lie round the x axis, where light along x is a p wave and
    # carries 1/cos(theta) of |E|^2 against cos(theta) for an s wave. Integrated over
    # the arcs, the lost share of the flux is
    #   2/3 + balance (sqrt(3) / (2 pi)) sin^2(theta) / (1 + cos^2(theta)):
    # 0.706 along x, 0.627 along y. The ring's width, 5 % of q, sets the tolerance.
    grid = _grid()
    source = RadialGrid(30e-6, 96)
    space = FreeGrid(24e-6, 30, 24e-6, 96)
    q = 2 * np.pi / (space.x[1] - space.x[0])
    omega0 = 2 * q * C  # sin(theta) = 1/2 in vacuum
    omega = np.where(grid.active_mask, grid.omega, 0.0)
    r = np.asarray(source.r)
    profile = j0(q * r) * np.exp(-((r / 10e-6) ** 2))
    line = np.exp(-(((omega - omega0) / (0.01 * omega0)) ** 2)) * grid.active_mask
    samples = profile[:, None, None] * np.array(jones, complex)[None, :, None] * line
    plane = _plane(source, 1e9 * samples, grid, VACUUM)
    _, report = to_cartesian(plane, space, tolerance=0.9)
    expected = 2 / 3 + balance * np.sqrt(3) / (2 * np.pi) / 7
    assert report.band_loss == pytest.approx(expected, abs=5e-3)
    # What the conversion left out, counted on the Cartesian columns.
    assert 1 - report.energy_out / report.energy_in == pytest.approx(
        report.band_loss, abs=1e-2
    )


def _core_and_halo(space, along, share=5e-5, wide=1e-3):
    """A 30 um core along x and a wide halo holding a small share of its energy."""
    grid = _grid()
    samples = _nodes(space, lambda r: np.exp(-((r / 30e-6) ** 2)), grid, jones=(1, 0))
    height = np.sqrt(share) * 30e-6 / wide
    polarised = (1 - along, along)
    return samples + _nodes(
        space, lambda r: height * np.exp(-((r / wide) ** 2)), grid, jones=polarised
    )


@pytest.mark.parametrize("along", [0, 1])
def test_a_wide_halo_does_not_fold_into_the_window(along):
    # A share of 5e-5 passes the window's guard, but it covers some eighty periods,
    # whose images add in phase on the periodic grid: summed whole, it would add
    # 2 pi (w / L)^2 = 157 times its own energy, 0.8 % of the core's.
    source = RadialGrid(2.6e-3, 640)
    space = FreeGrid(100e-6, 32, 100e-6, 32)
    plane = _plane(source, _core_and_halo(source, along), _grid())
    moved, report = to_cartesian(plane, space)
    assert 4e-5 < report.window_loss < 6e-5
    # At most the lost light folds, once: error energy within the share lost.
    assert _departure(moved, _core_and_halo(space, along)) ** 2 < 5e-5
    assert report.energy_out <= report.energy_in
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-4)


def test_folding_in_a_narrow_window_counts_every_image():
    # The disc through the corners of a 5 to 1 window holds several periods of its short
    # side, so the same share outside is no longer within the budget.
    source = RadialGrid(2.6e-3, 640)
    narrow = FreeGrid(500e-6, 160, 100e-6, 32)
    plane = _plane(source, _core_and_halo(source, 1), _grid())
    with pytest.raises(CouplingError, match="outside the Cartesian window"):
        to_cartesian(plane, narrow)
    _, report = to_cartesian(plane, narrow, tolerance=1e-3)
    assert report.window_loss < 1e-4


def test_a_weak_wing_lost_to_the_window_shows_in_its_own_share():
    # A broadened seed: a small share of the energy near 650 nm in a beam four times
    # wider. The total passes the budget; the wing's own share says that it is cut.
    grid = _grid()
    blue = grid.omega > 2 * np.pi * C / 700e-9
    core = _nodes(RADIAL, lambda r: np.exp(-((r / WAIST) ** 2)), grid)
    wing = np.exp(-((np.asarray(RADIAL.r) / (4 * WAIST)) ** 2))[:, None, None]
    # 16 times the area and as many bins at 1e-8 of the peak power: some 1e-7 or 1e-6.
    samples = np.where(blue & grid.active_mask, 1e5 * wing, core * ~blue)
    window = FreeGrid(120e-6, 48, 120e-6, 48)
    _, report = to_cartesian(_plane(RADIAL, samples, grid), window)
    is_blue = report.omega > 2 * np.pi * C / 700e-9
    assert np.any(is_blue)
    assert report.window_loss < 1e-5
    # The wing's share over the disc of radius R = 300 um, by quadrature: outside the
    # square of half-width 120 um, exp(-2 (r / 160 um)^2). The rule across the arcs'
    # kink at 96 nodes is good to 3 %.
    half, wide, edge = 120.0, 160.0, 300.0

    def content(r):
        return r * math.exp(-2 * (r / wide) ** 2)

    def outside(r):
        arcs = min(1.0, 4 / math.pi * math.acos(min(1.0, half / r)))
        return arcs * content(r)

    lost = quad(outside, half, edge, points=[half * math.sqrt(2)])[0]
    expected = lost / quad(content, 0, edge)[0]
    np.testing.assert_allclose(
        report.window_spectrum[is_blue], expected, rtol=3e-2, atol=0.0
    )


# -------------------------------------------------------- what the grids do not resolve


def _focus(waist, source):
    return _beam(source, waist=waist, medium=VACUUM, width=0.01)


@pytest.mark.parametrize("mismatch", [1e-6, 1e-3])
def test_a_flux_the_grids_do_not_resolve_is_refused(mismatch):
    # A p wave's flux per |E|^2 goes as 1/cos(theta). A focus of half a wavelength fills
    # the propagating disc to its rim, where neither grid's sum resolves that weight,
    # with nothing outside the window or beyond the band. At two wavelengths the rim is
    # dark, exp(-79).
    source = RadialGrid(10 * WAVELENGTH, 128)
    half = 10 * WAVELENGTH * (1 + mismatch)
    space = FreeGrid(half, 64, half, 64)
    steep = _focus(0.5 * WAVELENGTH, source)
    with pytest.raises(CouplingError, match="grazing angles"):
        to_cartesian(steep, space)
    _, report = to_cartesian(steep, space, tolerance=0.2)
    assert max(report.window_loss, report.band_loss, report.source_edge) < 1e-12
    _, report = to_cartesian(_focus(2 * WAVELENGTH, source), space)
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-6)


def test_a_column_exactly_on_grazing():
    # A period of 20 wavelengths puts the twentieth column on q = k at the carrier,
    # where 1/cos(theta) has no value: the column carries no flux, and nothing is NaN.
    source = RadialGrid(10 * WAVELENGTH, 128)
    space = FreeGrid(10 * WAVELENGTH, 64, 10 * WAVELENGTH, 64)
    grid = _grid()
    carrier = np.argmin(np.abs(grid.omega - grid.omega0))
    cosine = 1 - (space.k_x[20] * C / grid.omega[carrier]) ** 2
    assert abs(cosine) < 1e-12
    steep = _focus(0.5 * WAVELENGTH, source)
    with pytest.raises(CouplingError, match="grazing angles"):
        to_cartesian(steep, space)
    moved, report = to_cartesian(steep, space, tolerance=0.2)
    assert np.all(np.isfinite(moved.spectral_energy()))
    assert np.all(np.isfinite(report.band_spectrum))
    moved, report = to_cartesian(_focus(2 * WAVELENGTH, source), space)
    assert np.all(np.isfinite(moved.spectral_energy()))
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-6)


def test_a_band_limit_clears_the_grazing_refusal():
    # The message's remedy: the steep light removed on the radial plane, over no
    # distance. The cut beam has a wide, weak foot, so the window is twice that above.
    source = RadialGrid(20 * WAVELENGTH, 256)
    space = FreeGrid(20.02 * WAVELENGTH, 128, 20.02 * WAVELENGTH, 128)
    steep = _focus(0.5 * WAVELENGTH, source)
    with pytest.raises(
        CouplingError, match=r"FreeSpace\(0\.0, medium, band_limit=1\.2"
    ):
        to_cartesian(steep, space)
    cut, ledger = transport(steep, [FreeSpace(0.0, VACUUM, band_limit=1.2)])
    assert 0.01 < ledger.removed / steep.energy() < 0.03
    _, report = to_cartesian(cut, space)
    # The sharp edge of the band across two sets of columns, within the tolerance.
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-4)


def test_light_that_only_decays_is_refused():
    # A ring steeper than grazing at every colour: a field, but no flux to compare.
    grid = _grid()
    source, space = RadialGrid(10e-6, 96), FreeGrid(10e-6, 128, 10e-6, 128)
    q = 1.5 * 2 * np.pi / LIMITS[0]
    samples = _nodes(source, lambda r: j0(q * r) * np.exp(-((r / 2e-6) ** 2)), grid)
    with pytest.raises(CouplingError, match="grazing angles"):
        to_cartesian(_plane(source, samples, grid, VACUUM), space)


EDGE_RADIUS = 0.8e-3


def _band_edge(n_r):
    """The end of a radial grid's band: zero n_r + 1 of J0 over the radius, rad/m."""
    return jn_zeros(0, n_r + 1)[-1] / EDGE_RADIUS


def _ring(n_r, fraction):
    """``J0(f k_max r) exp(-(r / 0.2 R)^2)`` as a function of the radius."""
    q = fraction * _band_edge(n_r)
    return lambda r: j0(q * r) * np.exp(-((r / (0.2 * EDGE_RADIUS)) ** 2))


def _finer(n_r):
    """A Cartesian grid that holds all of a radial grid's window and band."""
    count = 2 * math.ceil(1.1 * _band_edge(n_r) * 1.005 * EDGE_RADIUS / np.pi)
    return FreeGrid(1.005 * EDGE_RADIUS, count, 1.005 * EDGE_RADIUS, count)


def _few_colours():
    return EnvelopeGrid.from_limits(1.0, WAVELENGTH, (750e-9, 850e-9), 6e-14)


@pytest.mark.parametrize(
    ("n_r", "fraction", "share"),
    [(32, 0.70, 2.7e-5), (64, 0.80, 1.9e-5), (128, 0.85, 6.8e-6)],
)
def test_a_ring_inside_its_own_band_is_admitted(n_r, fraction, share):
    # The ring's width in kappa is 2 / (0.2 R), so on more nodes, of a wider band, it
    # may lie closer to the end. The shares were measured on these grids beforehand.
    grid, space = _few_colours(), _finer(n_r)
    source = RadialGrid(EDGE_RADIUS, n_r)
    ring = _ring(n_r, fraction)
    moved, report = to_cartesian(
        _plane(source, _nodes(source, ring, grid), grid, VACUUM), space
    )
    assert report.source_edge == pytest.approx(share, rel=0.05)  # two figures given
    # The error energy: what the ring's wing beyond the band folds back.
    assert _departure(moved, _nodes(space, ring, grid)) ** 2 < 1e-8


@pytest.mark.parametrize(
    ("n_r", "fraction", "least"),
    [(32, 0.95, 0.75), (64, 0.95, 0.75), (128, 0.95, 0.75), (32, 0.85, 0.15)],
)
def test_a_field_at_the_edge_of_its_own_band_is_refused(n_r, fraction, least):
    # Whatever the tolerance: nothing on the Cartesian side repairs the source.
    grid = _few_colours()
    source = RadialGrid(EDGE_RADIUS, n_r)
    plane = _plane(source, _nodes(source, _ring(n_r, fraction), grid), grid, VACUUM)
    for tolerance in (1e-4, 0.99):
        with pytest.raises(CouplingError, match="more nodes") as caught:
            to_cartesian(plane, _finer(n_r), tolerance=tolerance)
        assert "tolerance" not in str(caught.value)
        assert float(str(caught.value).split()[0]) > least


@pytest.mark.parametrize("share", [0.9e-4, 1.1e-4])
def test_the_band_edge_limit_lies_at_a_share_of_1e_4(share):
    # A Gaussian core, of norm pi w^2 / 2, and an eigenring of the grid's own band,
    # J0(j_m r / R), of norm pi R^2 J1(j_m)^2, at 0.95 of its end.
    n_r = 64
    grid = _few_colours()
    source = RadialGrid(EDGE_RADIUS, n_r)
    zero = jn_zeros(0, 62)[-1]
    assert 0.94 < zero / EDGE_RADIUS / _band_edge(n_r) < 0.97
    waist = 0.15 * EDGE_RADIUS
    core, ring = np.pi * waist**2 / 2, np.pi * EDGE_RADIUS**2 * j1(zero) ** 2
    height = np.sqrt(share / (1 - share) * core / ring)

    def profile(r):
        return np.exp(-((r / waist) ** 2)) + height * j0(zero * r / EDGE_RADIUS)

    plane = _plane(source, _nodes(source, profile, grid), grid, VACUUM)
    if share > 1e-4:
        with pytest.raises(CouplingError, match="more nodes"):
            to_cartesian(plane, _finer(n_r))
    else:
        _, report = to_cartesian(plane, _finer(n_r))
        # The discrete weights near the end of the band against the integral's.
        assert report.source_edge == pytest.approx(share, rel=1e-2)


def test_a_weak_wing_the_radial_grid_does_not_resolve_shows_in_its_own_share():
    # A pump and a wing with 1e-5 of the energy, a ring at 0.95 of the band's end. The
    # total passes the limit, and the field in the wing is wrong by some per cent of
    # its energy: only the wing's own share says so.
    grid = _grid()
    source = RadialGrid(EDGE_RADIUS, 64)
    pump = grid.active_mask & (grid.omega < 2 * np.pi * C / 850e-9)
    wing = grid.active_mask & (grid.omega > 2 * np.pi * C / 650e-9)
    waist = 0.2 * EDGE_RADIUS
    ring = _ring(64, 0.95)
    ring_norm = quad(lambda r: r * ring(r) ** 2, 0, EDGE_RADIUS, limit=500)[0]
    share = 1e-5 * waist**2 / 4 * np.sum(pump) / (ring_norm * np.sum(wing))

    def field(space):
        r = np.asarray(space.r)[:, None, None]
        core = np.exp(-((r / waist) ** 2)) * pump
        return 1e9 * (core + np.sqrt(share) * ring(r) * wing).astype(complex)

    space = _finer(64)
    moved, report = to_cartesian(_plane(source, field(source), grid, VACUUM), space)
    assert 0.8e-5 < report.source_edge < 1e-5
    colour = 2 * np.pi * C / report.omega
    # The ring's width puts some of it below 0.9 of the band's end.
    assert np.all(report.edge_spectrum[colour < 650e-9] > 0.9)
    assert np.all(report.edge_spectrum[colour > 850e-9] < 1e-12)  # rounding
    assert not report.edge_spectrum.flags.writeable
    error = _at_nodes(moved)[:, :, wing] - field(space)[:, :, wing]
    assert (
        np.linalg.norm(error) ** 2 > 1e-2 * np.linalg.norm(field(space)[..., wing]) ** 2
    )


def test_the_shares_weigh_each_colour_by_its_index():
    # n |E|^2, in a medium of 2.1 in the red and 2.2 in the blue, with all of the light
    # that is counted in the blue. A share without the index is 5 % lower.
    grid = _grid()
    glass = SellmeierGlass(
        name="dispersive",
        source="test",
        wavelength_range=(1e-9, 1.0),
        citation="none",
        poles=((3.0, 0.3),),
    )
    medium = SpatialMedium(glass)
    red = grid.active_mask & (grid.omega < 2 * np.pi * C / 1000e-9)
    blue = grid.active_mask & (np.abs(2 * np.pi * C / grid.omega - 620e-9) < 20e-9)

    def index(bins):
        micron = 2e6 * np.pi * C / grid.omega[bins]
        return np.sum(np.sqrt(1 + 3 / (1 - (0.3 / micron) ** 2)))

    def plane(n_r, red_profile, blue_profile):
        source = RadialGrid(EDGE_RADIUS, n_r)
        r = np.asarray(source.r)[:, None, None]
        samples = 1e9 * (red_profile(r) * red + blue_profile(r) * blue)
        return _plane(source, samples.astype(complex), grid, medium)

    # The edge: a core in the red, an eigenring of the outer band in the blue. Their
    # norms are pi w^2 / 2 and pi R^2 J1(j_m)^2.
    zero, waist = jn_zeros(0, 62)[-1], 0.15 * EDGE_RADIUS
    height = 1e-2
    _, report = to_cartesian(
        plane(
            64,
            lambda r: np.exp(-((r / waist) ** 2)),
            lambda r: height * j0(zero * r / EDGE_RADIUS),
        ),
        _finer(64),
    )
    ring = index(blue) * (height * EDGE_RADIUS * j1(zero)) ** 2
    expected = ring / (ring + index(red) * waist**2 / 2)
    # The discrete weights near the end of the band against the integral's.
    assert report.source_edge == pytest.approx(expected, rel=1e-2)

    # The window: narrow in the red, one waist from the edge in the blue.
    narrow, wide = 0.1 * EDGE_RADIUS, 0.3 * EDGE_RADIUS
    _, report = to_cartesian(
        plane(
            256,
            lambda r: np.exp(-((r / narrow) ** 2)),
            lambda r: np.exp(-((r / wide) ** 2)),
        ),
        FreeGrid(wide, 64, wide, 64),
        tolerance=0.9,
    )
    blue_light, red_light = index(blue) * wide**2, index(red) * narrow**2
    expected = (1 - erf(np.sqrt(2)) ** 2) * blue_light / (blue_light + red_light)
    # The rule's sum across the arcs' kink, at 77 nodes to the edge.
    assert report.window_loss == pytest.approx(expected, rel=1e-2)


def test_the_band_of_a_radial_grid_with_a_collar_ends_at_its_outer_radius():
    # The nodes reach over the collar's room, so the band of 64 ends at the last
    # zero over the outer radius, not over the aperture, 1.25 times less.
    grid = _few_colours()
    source = RadialGrid(EDGE_RADIUS / 1.25, 64, 0.25)
    inside, outside = (
        _plane(source, _nodes(source, _ring(64, f), grid), grid, VACUUM)
        for f in (0.80, 0.95)
    )
    moved, _ = to_cartesian(inside, _finer(64))
    reference = _nodes(_finer(64), _ring(64, 0.80), grid)
    assert _departure(moved, reference) ** 2 < 1e-8  # as without a collar
    with pytest.raises(CouplingError, match="more nodes"):
        to_cartesian(outside, _finer(64))


def _eigenring(n_r, order):
    """One column of a radial grid: ``J0(j_m r / R)``, which fills its window."""
    source = RadialGrid(EDGE_RADIUS, n_r)
    zero = jn_zeros(0, order)[-1]
    grid = _few_colours()
    samples = _nodes(source, lambda r: j0(zero * r / EDGE_RADIUS), grid)
    return _plane(source, samples, grid, VACUUM)


def test_the_last_wavenumber_of_a_small_grid_is_refused():
    # Light its nodes just represent and its quadrature does not integrate between them:
    # the Cartesian sum would gain 1.2 % with no loss to report.
    space = FreeGrid(1.005 * EDGE_RADIUS, 128, 1.005 * EDGE_RADIUS, 128)
    with pytest.raises(CouplingError, match="more nodes"):
        to_cartesian(_eigenring(32, 32), space, tolerance=0.9)


def test_a_norm_the_radial_grid_does_not_keep_is_refused():
    # An eigenring in the middle of the band, clear of its end, that fills the window to
    # the wall: its field has a kink there, whose waves reach past the 32-node band.
    # Nothing lies outside the window or beyond the band, and the flux changes in
    # proportion, but the norm changes by 3.7e-4.
    space = FreeGrid(1.005 * EDGE_RADIUS, 128, 1.005 * EDGE_RADIUS, 128)
    with pytest.raises(CouplingError, match="does not resolve the field"):
        to_cartesian(_eigenring(32, 16), space)
    _, report = to_cartesian(_eigenring(32, 16), space, tolerance=1e-3)
    assert max(report.window_loss, report.band_loss) == 0.0
    # The discrete transform's columns are orthogonal to 1e-9 or so in amplitude.
    assert report.source_edge < 1e-15
    change = abs(report.energy_out / report.energy_in - 1)
    assert change == pytest.approx(3.7e-4, rel=0.05)  # measured, to two figures


@pytest.mark.parametrize(("height", "admitted"), [(1.25e-3, False), (1.4e-3, True)])
def test_the_norm_may_change_by_what_the_losses_allow(height, admitted):
    # The eigenring above on a spacing that cuts the waves of its kink: its norm falls
    # by 1.43e-3. A steep eigenring beside it, partly beyond the Cartesian band, is a
    # loss that allows a change of 2 sqrt(s_b): 1.29e-3 and 1.45e-3, on either side of
    # the change less the tolerance, 1e-4.
    source, grid = RadialGrid(EDGE_RADIUS, 32), _few_colours()
    low, steep = jn_zeros(0, 28)[[15, 27]] / EDGE_RADIUS
    samples = _nodes(source, lambda r: j0(low * r) + height * j0(steep * r), grid)
    plane = _plane(source, samples, grid, VACUUM)
    space = FreeGrid(1.005 * EDGE_RADIUS, 52, 1.005 * EDGE_RADIUS, 52)
    if admitted:
        _, report = to_cartesian(plane, space)
        assert 1e-7 < report.band_loss < 1e-6
    else:
        with pytest.raises(CouplingError, match="finer spacing"):
            to_cartesian(plane, space)


def test_a_finer_spacing_keeps_the_norm_of_a_field_that_reaches_the_wall():
    # The same eigenring on 64 nodes, whose band holds its kink's waves up to 201 / R:
    # a spacing of 74 nodes holds them up to 116 / R only.
    plane = _eigenring(64, 16)
    half = 1.005 * EDGE_RADIUS
    with pytest.raises(CouplingError, match="finer spacing"):
        to_cartesian(plane, FreeGrid(half, 74, half, 74))
    _, report = to_cartesian(plane, FreeGrid(half, 300, half, 300))
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-4)


def test_more_nodes_clear_the_refusal():
    # The message's remedy: the ring refused on 32 nodes, the same light on 48.
    grid = _few_colours()
    ring = _ring(32, 0.85)
    space = _finer(48)
    coarse, fine = (RadialGrid(EDGE_RADIUS, n_r) for n_r in (32, 48))
    with pytest.raises(CouplingError, match="more nodes"):
        to_cartesian(_plane(coarse, _nodes(coarse, ring, grid), grid, VACUUM), space)
    plane = _plane(fine, _nodes(fine, ring, grid), grid, VACUUM)
    moved, _ = to_cartesian(plane, space)
    # As for the rings admitted above.
    assert _departure(moved, _nodes(space, ring, grid)) ** 2 < 1e-8


# ---------------------------------------------------------------------- what is refused


def test_a_nan_is_refused():
    # A plane holds no NaN itself, but a field whose square overflows has no shares.
    plane = _beam(RADIAL)
    huge = dataclasses.replace(plane, samples=plane.samples / 1e9 * 1e170)
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(CouplingError, match="nan"),
    ):
        to_cartesian(huge, SQUARE)
    with pytest.raises(CouplingError, match="refused"):
        cartesian._refuse_above(math.nan, 1.0, "refused")
    whole, each = cartesian._shares(np.array([0.0, 1.0]), np.array([1.0, math.nan]))
    assert math.isnan(whole)
    assert each[0] == 0.0
    assert math.isnan(each[1])
    with pytest.raises(CouplingError, match="share"):
        to_cartesian(plane, SQUARE, tolerance=math.nan)


def test_what_cannot_be_converted_is_refused():
    plane = _beam(RADIAL)
    with pytest.raises(CouplingError, match="takes a radial plane"):
        to_cartesian(_beam(SQUARE), SQUARE)
    with pytest.raises(CouplingError, match="uniform in y"):
        to_cartesian(plane, LineGrid(200e-6, 64))
    for tolerance in (-1e-9, 1.0, math.inf):
        with pytest.raises(CouplingError, match="share"):
            to_cartesian(plane, SQUARE, tolerance=tolerance)
    held = dataclasses.replace(plane, geometry=PlaneGeometry(0.0, held=(1e-6, 0.0)))
    with pytest.raises(CouplingError, match="holds no shift"):
        to_cartesian(held, SQUARE)
    with pytest.raises(CouplingError, match="medium"):
        to_cartesian(dataclasses.replace(plane, medium=None), SQUARE)


def test_the_first_cause_is_the_one_named():
    # A ring at the end of its own band, on a window and a band that cannot hold it.
    grid = _few_colours()
    source = RadialGrid(EDGE_RADIUS, 32)
    plane = _plane(source, _nodes(source, _ring(32, 0.95), grid), grid, VACUUM)
    small = FreeGrid(0.1 * EDGE_RADIUS, 4, 0.1 * EDGE_RADIUS, 4)
    with pytest.raises(CouplingError, match="more nodes"):
        to_cartesian(plane, small)
    inside = _plane(source, _nodes(source, _ring(32, 0.6), grid), grid, VACUUM)
    with pytest.raises(CouplingError, match="outside the Cartesian window"):
        to_cartesian(inside, small)
