# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The exact hard-disc weight and the nonlinear apertures' requests (SEP 53).

Section 7 of the proposal on the reference: the weight integrates a compact Gaussian's
spectrum over a disc to rounding, sums to the disc's area in pixels, and is the limit
that finer and finer padded renderings of a hard disc converge onto; the zero cases;
and the refusals of the request, the tables and a saved plane.
"""

import math

import numpy as np
import pytest
from scipy import integrate

from solprop.constants import C
from solprop.exceptions import OutputError, ProcessingError
from solprop.grid import EnvelopeGrid, FreeGrid, LineGrid
from solprop.output.records import SavedPlane
from solprop.spatial import (
    SpatialFlux,
    SpatialMedium,
    aperture_profile,
    aperture_scale,
    edge_profile,
    exact_disc_weights,
)
from solprop.stats import ApertureSet, StatsSpec, check_aperture_choices, collect
from solprop.stats.spec import far_field_tables
from solprop.translate.spatial import aperture_tables

N = 64
"""Transverse samples on each axis: even, so the positions are the centred lags."""

K = 2 * np.pi * np.fft.fftfreq(N, d=183e-6 / N)
"""The stored axis of a 183 um box, rad/m, FFT order."""

STEP = float(K[1])
"""Its spacing, rad/m."""

INDEX = 1.5
"""The medium's refractive index, whose admittance weighs the energy."""


def disc_weights(radius, centre, scale=1.0):
    """The weight of a disc of `radius` about `centre` in the stored axes, rad/m.

    The hole's image under the paraxial map: radius ``r/s`` about ``-X/s``, so a hole of
    ``r = R s`` at ``X = -k_c s``.
    """
    return exact_disc_weights(
        K,
        K,
        (-centre[0] * scale, -centre[1] * scale),
        radius * scale,
        np.array([scale]),
    )[0]


def compact_gaussian(centre, width):
    """A Gaussian spectrum ``g(k)`` on the stored columns, and its continuous form.

    Its real-space transform is a Gaussian of width ``1/width``, a few samples here,
    centred at the grid's origin (index ``n/2``) by the sign ``(-1)^(ix+iy)``, so it is
    compact in the box. Returns the field the grid stores and ``g`` itself.
    """

    def continuous(k_x, k_y):
        return np.exp(
            -((k_x - centre[0]) ** 2 + (k_y - centre[1]) ** 2) / (2 * width**2)
        )

    k_x, k_y = np.meshgrid(K, K)
    index = np.arange(N)
    sign = np.where((index[:, None] + index[None, :]) % 2, -1.0, 1.0)
    return (sign * continuous(k_x, k_y)).ravel(), continuous


def disc_integral(function, radius, centre):
    """The integral of `function` over a disc, by quadrature in polar coordinates."""
    value, _ = integrate.dblquad(
        lambda rho, theta: (
            rho
            * function(centre[0] + rho * np.cos(theta), centre[1] + rho * np.sin(theta))
        ),
        0.0,
        2 * np.pi,
        0.0,
        radius,
        epsabs=0.0,
        epsrel=1e-12,
    )
    return value


@pytest.mark.parametrize("wavelength", [190e-9, 260e-9, 400e-9])
def test_the_weight_integrates_a_compact_field_over_the_disc_exactly(wavelength):
    omega = 2 * np.pi * C / wavelength
    radius, centre = 5.3 * STEP, (-1.6 * STEP, 0.7 * STEP)
    field, gaussian = compact_gaussian((-4 * STEP, 2 * STEP), 4 * STEP)
    weights = disc_weights(radius, centre)
    k_x, k_y = (array.ravel() for array in np.meshgrid(K, K))
    square = (INDEX * omega / C) ** 2

    def eta(kx, ky):
        return C * np.sqrt(square - kx**2 - ky**2) / omega

    sign = np.where((np.arange(N)[:, None] + np.arange(N)[None, :]) % 2, -1.0, 1.0)
    # The energy, sum M eta |N|^2, and the on-axis amplitude, sum alpha M N with the
    # grid's (-1)^(ix+iy) / n^2, each against the disc's integral over the pixel area.
    energy = np.sum(weights * eta(k_x, k_y) * np.abs(field) ** 2)
    amplitude = np.sum(sign.ravel() * weights * field)
    expected_energy = (
        disc_integral(
            lambda kx, ky: eta(kx, ky) * gaussian(kx, ky) ** 2, radius, centre
        )
        / STEP**2
    )
    expected_amplitude = disc_integral(gaussian, radius, centre) / STEP**2
    # Rounding in sums of 4096 terms and the quadrature's own 1e-12 relative target:
    # SEP 53 section 7 fixes 1e-13 before measuring; the differences are near 1e-15.
    assert energy == pytest.approx(expected_energy, rel=1e-13)
    assert amplitude == pytest.approx(expected_amplitude, rel=1e-13)


def test_the_weight_sums_to_the_discs_area_in_pixels():
    radius = 7.25 * STEP
    for centre in ((0.0, 0.0), (3.5 * STEP, -2.0 * STEP)):
        weights = disc_weights(radius, centre)
        # sum_j M_j is W(0) over the pixel area, the disc's area: a sum of 4096 terms.
        assert np.sum(weights) == pytest.approx(
            math.pi * radius**2 / STEP**2, rel=1e-12
        )


def test_finer_padded_renderings_converge_onto_the_exact_value():
    rng = np.random.default_rng(53)
    # A compact real-space field, inside a quarter of the box on each axis, so that
    # its autocorrelation does not wrap.
    samples = np.zeros((N, N), complex)
    inner = slice(N // 2 - N // 8, N // 2 + N // 8)
    samples[inner, inner] = rng.standard_normal((N // 4, N // 4)) + 1j * (
        rng.standard_normal((N // 4, N // 4))
    )
    spectrum = np.fft.fft2(samples)
    radius, centre = 9.3 * STEP, (2.1 * STEP, -1.4 * STEP)
    exact = np.sum(disc_weights(radius, centre) * np.abs(spectrum.ravel()) ** 2)
    errors = []
    for pad in (4, 8, 16):
        # Zero-padding the box samples the same continuous spectrum `pad` times finer;
        # a hard disc rendered on that grid converges at first order in its spacing.
        padded = np.zeros((pad * N, pad * N), complex)
        padded[:N, :N] = samples
        fine = np.fft.fft2(padded)
        fine_k = 2 * np.pi * np.fft.fftfreq(pad * N, d=183e-6 / N)
        k_x, k_y = np.meshgrid(fine_k, fine_k)
        inside = np.hypot(k_x - centre[0], k_y - centre[1]) <= radius
        rendered = np.sum(np.abs(fine[inside]) ** 2) / pad**2
        errors.append(abs(rendered - exact) / exact)
    assert errors[0] > errors[1] > errors[2]
    # SEP 53 section 7's bound at 16-fold padding (4.3e-4 measured).
    assert errors[2] < 1e-3


def test_concentric_discs_are_each_their_own_disc():
    centre = (0.4 * STEP, 0.0)
    small = disc_weights(3.1 * STEP, centre)
    large = disc_weights(6.2 * STEP, centre)
    field, _ = compact_gaussian((STEP, -STEP), 4 * STEP)
    power = np.abs(field) ** 2
    assert np.sum(large * power) > np.sum(small * power) > 0


def test_a_bin_at_or_below_zero_frequency_and_a_zero_field_collect_nothing():
    weights = exact_disc_weights(K, K, (0.0, 0.0), 1.0, np.array([0.0, -1.0, 1e-5]))
    assert np.all(weights[:2] == 0.0)
    assert np.any(weights[2] != 0.0)
    assert np.sum(weights[2] * np.zeros(N * N)) == 0.0


def test_an_odd_grid_or_a_non_positive_radius_is_refused():
    odd = 2 * np.pi * np.fft.fftfreq(N - 1)
    with pytest.raises(OutputError, match="even"):
        exact_disc_weights(odd, K, (0.0, 0.0), 1.0, np.ones(1))
    with pytest.raises(OutputError, match="radius"):
        exact_disc_weights(K, K, (0.0, 0.0), 0.0, np.ones(1))


def test_the_exact_profile_is_no_weight_of_an_images_position():
    with pytest.raises(OutputError, match="exact"):
        aperture_profile(np.zeros(3), 1.0, 0.0, "exact")
    with pytest.raises(OutputError, match="exact"):
        edge_profile(np.zeros(3), 0.0, "exact")


def exact_set(**options):
    settings = {
        "centres": [[-1e-3, -1e-3], [-1e-3, -1e-3]],
        "diameters": [1e-3, 2e-3],
        "distances": [0.1, 0.1],
        "profile": "exact",
        "field": "nonlinear",
    } | options
    return ApertureSet(**settings)


def test_an_exact_set_records_its_field_and_compares_by_it():
    holes = exact_set()
    assert holes.row_profiles == ("exact", "exact")
    assert holes.field == "nonlinear"
    assert holes.same_as(exact_set())
    smooth = ApertureSet(
        centres=[[0.0, 0.0]], diameters=[1e-3], distances=[0.1], field="nonlinear"
    )
    assert not smooth.same_as(
        ApertureSet(centres=[[0.0, 0.0]], diameters=[1e-3], distances=[0.1])
    )


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"field": "total"}, "field='nonlinear'"),
        ({"weighting": "quadrature"}, "amplitude weighting"),
        ({"edges": [1e-4, 1e-4]}, "no edge"),
        (
            {
                "profile": "hard",
                "profiles": ("exact", "hard"),
                "shapes": ("ellipse", "circle"),
                "diameters": [0.0, 2e-3],
                "extents": [[1e-3, 2e-3], [0.0, 0.0]],
            },
            "a circle",
        ),
    ],
)
def test_an_exact_set_refuses_what_its_weight_cannot_mean(options, match):
    with pytest.raises(ProcessingError, match=match):
        exact_set(**options)


def test_an_unknown_field_is_refused_by_name():
    with pytest.raises(ProcessingError, match="unknown aperture field"):
        check_aperture_choices("hard", "amplitude", "linear")
    assert check_aperture_choices("exact", "amplitude", "nonlinear") is None


def test_the_tables_refuse_an_exact_row_on_a_line_or_an_odd_grid():
    grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (700e-9, 900e-9), 100e-15, thg=False)
    spec = StatsSpec(names=("aperture_spectrum",), apertures=exact_set())
    for space, match in (
        (LineGrid(2e-4, 16), "line"),
        (FreeGrid(2e-4, 15, 2e-4, 16), "even"),
    ):
        k_y = getattr(space, "k_y", np.zeros(1))
        with pytest.raises(ProcessingError, match=match):
            far_field_tables(
                spec,
                grid.omega,
                k_x=space.k_x,
                k_y=k_y,
                weights=space.spectral_weights,
                on_axis=space.on_axis,
            )


def test_a_saved_plane_refuses_the_nonlinear_apertures():
    grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (700e-9, 900e-9), 100e-15, thg=False)
    space = FreeGrid(2e-4, 16, 2e-4, 16)
    flux = SpatialFlux.resolve(grid, space, SpatialMedium())
    plane = SavedPlane(
        z=0.0, field=np.zeros((space.n_columns, 1, grid.n_omega), complex)
    )
    spec = StatsSpec(names=("aperture_spectrum",), apertures=exact_set())
    with pytest.raises(OutputError, match="launch field"):
        collect(spec, grid, plane, flux=flux)
    # The other statistics of the same plane are its own, and stay available.
    beam = StatsSpec(names=("beam_spectrum",), apertures=exact_set())
    assert np.all(collect(beam, grid, plane, flux=flux)["beam_spectrum"] == 0.0)


def test_the_exact_weight_follows_the_scale_table():
    omega = np.array([2e15, 3e15])
    scale = aperture_scale(np.array([0.1]), omega)[0]
    weights = exact_disc_weights(K, K, (1e-3, 0.0), 0.5e-3, scale)
    # The disc's radius r omega / (z c) grows with frequency, and its area with it.
    areas = [math.pi * (0.5e-3 / factor) ** 2 / STEP**2 for factor in scale]
    assert np.sum(weights, axis=1) == pytest.approx(areas, rel=1e-12)


def interpolant_disc_integral(samples, k_axis, radius):
    """The integral over a centred disc of the grid's interpolant of `samples`.

    The interpolant is ``f(k) = sum_l c_l e^{-i k.x_l}`` over the grid's centred
    positions, with ``c`` the real-space transform of the samples: the function the
    exact weight integrates. It is smooth, so a polar rule of 64 Gauss-Legendre radii
    and 128 periodic-trapezoid angles integrates it to rounding, independently of the
    weight's own closed form.
    """
    n = k_axis.size
    step = abs(float(k_axis[1]))
    positions = (np.arange(n) - n // 2) * (2 * np.pi / (n * step))
    sign = np.where((np.arange(n)[:, None] + np.arange(n)[None, :]) % 2, -1.0, 1.0)
    coefficients = np.fft.ifft2(samples * sign)
    nodes, node_weights = np.polynomial.legendre.leggauss(64)
    rho = 0.5 * radius * (nodes + 1)
    angles = 2 * np.pi * np.arange(128) / 128
    kx = (rho[:, None] * np.cos(angles)[None, :]).ravel()
    ky = (rho[:, None] * np.sin(angles)[None, :]).ravel()
    phase_x = np.exp(-1j * kx[:, None] * positions[None, :])
    phase_y = np.exp(-1j * ky[:, None] * positions[None, :])
    values = np.real(np.einsum("pi,ij,pj->p", phase_y, coefficients, phase_x))
    polar = values.reshape(rho.size, angles.size).mean(axis=1) * 2 * np.pi
    return float(np.sum(0.5 * radius * node_weights * rho * polar))


def test_the_weight_integrates_the_interpolant_of_the_sampled_integrand():
    # R1 of the review: a unit sample at the box centre has |N|^2 = 1 everywhere, so
    # the energy integrand is the admittance alone, which is no trigonometric
    # polynomial of the grid. The weight integrates its interpolant exactly, and that
    # differs from the admittance's own integral at a sub-pixel disc.
    n = 16
    k_axis = np.fft.fftfreq(n, d=1 / n)  # unit spacing
    k_x, k_y = np.meshgrid(k_axis, k_axis)
    cutoff, radius = 6.0, 0.5
    eta = np.sqrt(np.clip(1 - (k_x**2 + k_y**2) / cutoff**2, 0.0, None))
    weights = exact_disc_weights(k_axis, k_axis, (0.0, 0.0), radius, np.ones(1))[0]
    energy = float(np.sum(weights * eta.ravel()))
    # A constant integrand is a trigonometric polynomial: the disc's area exactly.
    assert np.sum(weights) == pytest.approx(math.pi * radius**2, rel=1e-13)
    expected = interpolant_disc_integral(eta, k_axis, radius)
    # Two sums of a few thousand terms, each rounded: well inside 1e-12.
    assert energy == pytest.approx(expected, rel=1e-12)
    continuous, _ = integrate.quad(
        lambda k: 2 * math.pi * k * math.sqrt(1 - (k / cutoff) ** 2), 0.0, radius
    )
    # Not the admittance's own integral: the difference is the interpolation's, far
    # above rounding (about 1e-3 here).
    assert abs(energy - continuous) / continuous > 1e-4


def nyquist_case(centre, diameter):
    """An exact hole on a rectangular grid, and the tables call that judges it."""
    grid = EnvelopeGrid.from_limits(1e-4, 800e-9, (700e-9, 900e-9), 100e-15, thg=False)
    space = FreeGrid(3e-4, 16, 2e-4, 12)
    holes = ApertureSet(
        centres=[centre],
        diameters=[diameter],
        distances=[0.25],
        profile="exact",
        field="nonlinear",
        labels=("signal",),
    )
    spec = StatsSpec(names=("aperture_spectrum",), apertures=holes)
    return grid, space, spec


def nyquist_hole(grid, space, reach_omega, *, along_y=False, radius=1e-4):
    """A hole whose disc reaches the Nyquist limit exactly at `reach_omega`."""
    limit = (
        0.5
        * (space.n_y if along_y else space.n_x)
        * abs(float((space.k_y if along_y else space.k_x)[1]))
    )
    # reach = (|X| + r) omega / (z c), so the edge meets the limit at reach_omega.
    offset = limit * 0.25 * C / reach_omega - radius
    return [0.0, offset] if along_y else [offset, 0.0], 2 * radius


def test_an_exact_disc_that_crosses_a_nyquist_limit_is_refused():
    grid = EnvelopeGrid.from_limits(1e-4, 800e-9, (700e-9, 900e-9), 100e-15, thg=False)
    space = FreeGrid(3e-4, 16, 2e-4, 12)
    live = grid.omega[grid.active_mask]
    middle = float(np.median(live))
    for along_y in (False, True):
        centre, diameter = nyquist_hole(grid, space, middle, along_y=along_y)
        _, _, spec = nyquist_case(centre, diameter)
        with pytest.raises(
            ProcessingError, match=f"'signal' reaches the {'xy'[along_y]}"
        ):
            aperture_tables(spec, grid, space)
    # A disc translated wholly beyond the limit, by more than its own width.
    centre, diameter = nyquist_hole(grid, space, 0.5 * float(live.min()))
    _, _, spec = nyquist_case(centre, diameter)
    with pytest.raises(ProcessingError, match="Nyquist"):
        aperture_tables(spec, grid, space)


def test_a_crossing_confined_to_inactive_bins_is_accepted():
    grid = EnvelopeGrid.from_limits(1e-4, 800e-9, (700e-9, 900e-9), 100e-15, thg=False)
    space = FreeGrid(3e-4, 16, 2e-4, 12)
    top = float(grid.omega[grid.active_mask].max())
    beyond = grid.omega[grid.omega > top]
    assert beyond.size  # the collar's inactive bins above the band
    # Reaches the limit between the band's top and the grid's top: inactive bins only.
    centre, diameter = nyquist_hole(grid, space, 0.5 * (top + float(beyond.max())))
    _, _, spec = nyquist_case(centre, diameter)
    tables = aperture_tables(spec, grid, space)
    assert tables is not None and tables.profiles == ("exact",)


@pytest.mark.parametrize(("n_x", "n_y"), [(2, 8), (8, 2), (2, 2)])
def test_the_smallest_even_axes_keep_the_area_identity(n_x, n_y):
    # R5 of the review: entry 1 of a two-sample FFT axis is the negative Nyquist
    # frequency, so the spacing is its magnitude.
    k_x = np.fft.fftfreq(n_x, d=1 / n_x)
    k_y = np.fft.fftfreq(n_y, d=1 / n_y)
    assert k_x[1] < 0 or n_x > 2
    weights = exact_disc_weights(k_x, k_y, (0.0, 0.0), 0.5, np.ones(1))
    # The disc's area over the unit pixel, a sum of at most 16 terms.
    assert np.sum(weights) == pytest.approx(math.pi / 4, rel=1e-14)
