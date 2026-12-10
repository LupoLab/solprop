# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The transverse index profiles of SEP 57: their values, gradients and refusals."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from solprop.exceptions import MaterialError
from solprop.physdata import fused_silica
from solprop.profiles import Constant
from solprop.spatial import SpatialMedium
from solprop.transverse_profile import (
    MAX_CONTRAST,
    PowerLawProfile,
    ProfileShape,
    SeparableProfile,
    ray_period_bound,
)

FIBRE = PowerLawProfile(contrast=0.0088, radius=26e-6)


def _points(rng, n=400, extent=40e-6):
    return rng.uniform(-extent, extent, n), rng.uniform(-extent, extent, n)


@pytest.mark.parametrize("exponent", [2.0, 2.5, 4.0])
def test_power_law_gradient_matches_finite_differences(exponent):
    profile = PowerLawProfile(0.005, 20e-6, exponent, centre=(3e-6, -2e-6))
    x, y = _points(np.random.default_rng(7))
    # Keep away from the core's edge, where the gradient jumps (the profile's kink).
    rho = np.hypot(x - 3e-6, y + 2e-6) / 20e-6
    keep = np.abs(rho - 1) > 0.02
    x, y = x[keep], y[keep]
    h = 1e-10
    gx, gy = profile.contrast_gradient(x, y)
    fx = (profile.contrast_shape(x + h, y) - profile.contrast_shape(x - h, y)) / (2 * h)
    fy = (profile.contrast_shape(x, y + h) - profile.contrast_shape(x, y - h)) / (2 * h)
    # Central differences at h = 1e-10 m on values of order 1e-2: truncation h^2 f'''
    # is negligible, rounding is about eps * f / h = 2e-8 per metre against gradients
    # of order Delta / a = 250 /m.
    assert_allclose(gx, fx, rtol=0, atol=1e-5)
    assert_allclose(gy, fy, rtol=0, atol=1e-5)


def test_power_law_is_the_cladding_outside_the_core():
    x = np.array([0.0, 13e-6, 26e-6, 40e-6])
    y = np.zeros_like(x)
    assert_allclose(FIBRE.contrast_shape(x, y), [0.0, 0.0022, 0.0088, 0.0088])
    gx, _ = FIBRE.contrast_gradient(x, y)
    assert gx[0] == 0.0
    assert gx[3] == 0.0


def test_power_law_ray_period_is_twice_the_self_imaging_period():
    z_p = math.pi * 26e-6 / math.sqrt(2 * 0.0088)
    # SEP 57 section 4.1: z_p = 0.616 mm for this fibre; the parabola's ray period is
    # 2 z_p by the closed form, exact up to rounding.
    assert FIBRE.shortest_ray_period == pytest.approx(2 * z_p, rel=1e-14)
    assert z_p == pytest.approx(0.616e-3, rel=1e-3)


def test_ray_period_bound_is_exact_for_the_parabola_and_short_for_steeper_cores():
    x = np.linspace(-50e-6, 50e-6, 2001)
    y = np.zeros_like(x)
    # The parabola's restoring force is linear in the distance from the axis, so the
    # secant is exact to rounding.
    bound = ray_period_bound(FIBRE, x, y)
    assert bound == pytest.approx(FIBRE.shortest_ray_period, rel=1e-9)
    quartic = PowerLawProfile(0.0088, 26e-6, 4.0)
    # The curvature bound is conservative: never longer than the exact shortest period.
    assert ray_period_bound(quartic, x, y) < quartic.shortest_ray_period


def test_zero_contrast_has_no_ray_period():
    assert PowerLawProfile(0.0, 26e-6).shortest_ray_period == math.inf


@pytest.mark.parametrize(
    ("fields", "parameter"),
    [
        ({"contrast": MAX_CONTRAST * 1.01, "radius": 1e-5}, "contrast"),
        ({"contrast": -1e-4, "radius": 1e-5}, "contrast"),
        ({"contrast": float("nan"), "radius": 1e-5}, "contrast"),
        ({"contrast": True, "radius": 1e-5}, "contrast"),
        ({"contrast": 0.005, "radius": 0.0}, "radius"),
        ({"contrast": 0.005, "radius": 1e-5, "exponent": 1.99}, "exponent"),
        ({"contrast": 0.005, "radius": 1e-5, "centre": (0.0, math.inf)}, "centre"),
    ],
)
def test_power_law_refuses_out_of_range_fields(fields, parameter):
    with pytest.raises(MaterialError) as raised:
        PowerLawProfile(**fields)
    assert raised.value.parameter == parameter


def test_power_law_admits_the_limits():
    PowerLawProfile(MAX_CONTRAST, 1e-5, 2.0)
    PowerLawProfile(0.0, 1e-5)


def test_a_constant_path_is_taken_as_its_number():
    profile = PowerLawProfile(Constant(0.0088), Constant(26e-6))
    assert (profile.contrast, profile.radius) == (0.0088, 26e-6)
    assert profile.numerical_aperture == math.sqrt(2 * 0.0088)


def test_ray_period_bound_is_infinite_on_the_axis_alone():
    assert ray_period_bound(FIBRE, np.zeros(1), np.zeros(1)) == math.inf


def _gaussian(width):
    def value(x, y):
        return 1 - np.exp(-(x**2 + y**2) / width**2)

    def gradient(x, y):
        common = 2 * np.exp(-(x**2 + y**2) / width**2) / width**2
        return common * x, common * y

    return ProfileShape(value, gradient, "gaussian")


def test_separable_profile_sums_its_terms():
    shape = _gaussian(20e-6)
    profile = SeparableProfile((shape, shape), (0.003, 0.002))
    x, y = _points(np.random.default_rng(3))
    assert_allclose(profile.contrast_shape(x, y), 0.005 * shape.value(x, y), rtol=1e-15)
    gx, gy = profile.contrast_gradient(x, y)
    sx, sy = shape.gradient(x, y)
    assert_allclose(gx, 0.005 * sx, rtol=1e-14)
    assert_allclose(gy, 0.005 * sy, rtol=1e-14)


@pytest.mark.parametrize(
    ("shapes", "contrasts"),
    [((), ()), ((_gaussian(1e-5),), (0.1, 0.2))],
)
def test_separable_profile_refuses_a_bad_pairing(shapes, contrasts):
    with pytest.raises(MaterialError):
        SeparableProfile(shapes, contrasts)


def test_spatial_medium_takes_a_profile_beside_a_glass():
    medium = SpatialMedium(fused_silica(), profile=FIBRE)
    assert medium.profile is FIBRE
    assert SpatialMedium(1.45).profile is None


def test_spatial_medium_refuses_a_profile_beside_a_gas():
    with pytest.raises(MaterialError) as raised:
        SpatialMedium("argon", pressure=1.0, profile=FIBRE)
    assert raised.value.parameter == "profile"
