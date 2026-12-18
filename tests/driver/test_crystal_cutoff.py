# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The cutoff fraction that sets a crystal's degeneracy cone to an angle (SEP 8 4.5).

``cutoff_fraction_for_angle`` returns ``n_hi cos(max_angle)`` over the band samples the
degeneracy check takes: the cone it gives back, its refusals, and the reach of each
branch under it.
"""

import dataclasses
import math

import numpy as np
import pytest

from backends.crystal_cases import GRID, MEDIUM, ORIENTATION, TEST_THRESHOLDS
from bounds import assert_within, gamma
from builders import polynomial_index, uniaxial_medium
from runtime_types import unchecked
from solprop.constants import C
from solprop.crystal import CrystalOrientation, masked_branches
from solprop.driver.routes.crystal import cone_report, cutoff_fraction_for_angle
from solprop.exceptions import DriverError
from solprop.grid import FieldGrid, LineGrid
from solprop.translate.crystal import degeneracy_cone
from solprop.translate.masks import build_masks


def test_cutoff_fraction_for_angle_sets_the_cone():
    # Once the grid reaches evanescence at the band's lowest frequency (a 0.5 um
    # line: q_max c / (n_lo omega_lo) > 1, the grid term pi / 2), the mask term
    # arccos(f_c / n_hi) binds, so the fraction for an angle a gives back a: one
    # cosine and one arccosine, to a few roundings amplified by arccos's
    # conditioning (5.6e-15 relative at 0.1 rad when written).
    fine = LineGrid(16e-6, 64)
    omega = GRID.omega[build_masks(GRID).active_mask]
    low, high = float(np.min(omega)), float(np.max(omega))
    for angle in (0.1, 0.3, 0.6):
        fraction = cutoff_fraction_for_angle(
            MEDIUM, GRID, angle, n_band_samples=TEST_THRESHOLDS.n_band_samples
        )
        thresholds = dataclasses.replace(TEST_THRESHOLDS, cutoff_fraction=fraction)
        cone = degeneracy_cone(
            MEDIUM,
            ORIENTATION,
            fine,
            omega_low=low,
            omega_high=high,
            thresholds=thresholds,
        )
        # arccos amplifies a rounding of its argument cos(a) by 1 / sin(a): a
        # relative error of cot(a) / a units of the product's rounding.
        bound = gamma(8) * (1.0 + 1.0 / (angle * math.tan(angle)))
        assert_within(cone, angle, bound, what=f"cone at {angle} rad")


def test_cone_and_fraction_take_the_index_extremes_over_the_whole_band():
    # A dispersive crystal: n_o = 1.66 + 2e-17 (omega - omega_0) and n_e = 1.55 +
    # 1.5e-17 (omega - omega_0), s/rad (test values), rise by 0.07 and 0.05 over
    # GRID's active band, so the least principal index lies at the band's lowest
    # sample (n_e) and the greatest at its highest (n_o). The references are the
    # closed forms over the n_band_samples equally spaced samples from the lowest to
    # the highest active bin, the indices evaluated from the polynomials here, not
    # by the medium: f_c = n_hi cos(a), the grid term arcsin(q c / (n_lo omega_lo))
    # with q the grid's corner, the mask term arccos(f_c / n_hi) and the cone their
    # lesser. Each is a handful of roundings; arccos and arcsin amplify their
    # argument's by 1 / sin and 1 / cos of the angle (the bound below).
    omega_0 = 2.0 * math.pi * C / GRID.reference_wavelength
    slopes = {"o": (1.66, 2e-17), "e": (1.55, 1.5e-17)}
    medium = uniaxial_medium(
        polynomial_index(slopes["o"], omega_0), polynomial_index(slopes["e"], omega_0)
    )
    samples = TEST_THRESHOLDS.n_band_samples
    active = np.asarray(GRID.omega)[build_masks(GRID).active_mask]
    band = np.linspace(float(np.min(active)), float(np.max(active)), samples)
    n_o, n_e = (base + slope * (band - omega_0) for base, slope in slopes.values())
    n_hi, n_lo = float(np.max(n_o)), float(np.min(n_e))
    assert n_hi - (1.66 + 2e-17 * (band[0] - omega_0)) > 0.05  # n_hi is not band[0]'s
    angle = 0.3
    fraction = cutoff_fraction_for_angle(medium, GRID, angle, n_band_samples=samples)
    assert_within(fraction, n_hi * math.cos(angle), gamma(4), what="fraction")
    thresholds = dataclasses.replace(TEST_THRESHOLDS, cutoff_fraction=fraction)
    for space in (LineGrid(300e-6, 64), LineGrid(16e-6, 64)):
        report = cone_report(medium, ORIENTATION, GRID, space, thresholds=thresholds)
        corner = math.hypot(np.max(np.abs(space.k_x)), np.max(np.abs(space.k_y)))
        grid_term = math.asin(min(1.0, corner * C / (n_lo * band[0])))
        mask_term = math.acos(fraction / n_hi)
        # Relative to the angle, a rounding of the argument becomes tan(t) / t
        # through arcsin and 1 / (t tan(t)) through arccos (arcsin(1) is exact).
        grid_bound = gamma(8) * (1.0 + math.tan(grid_term) / grid_term)
        if grid_term == math.pi / 2:
            grid_bound = gamma(8)
        mask_bound = gamma(8) * (1.0 + 1.0 / (mask_term * math.tan(mask_term)))
        assert_within(report.grid_term, grid_term, grid_bound, what="grid term")
        assert_within(report.mask_term, mask_term, mask_bound, what="mask term")
        cone, bound = min((grid_term, grid_bound), (mask_term, mask_bound))
        assert_within(report.cone, cone, bound, what="cone")


@pytest.mark.parametrize(
    ("angle", "samples", "parameter"),
    [
        (0.0, 16, "max_angle"),
        (math.pi / 2, 16, "max_angle"),
        (math.nan, 16, "max_angle"),
        (True, 16, "max_angle"),
        ("0.3", 16, "max_angle"),
        (0.3, 1, "n_band_samples"),
        (0.3, True, "n_band_samples"),
    ],
)
def test_cutoff_fraction_for_angle_refusals(angle, samples, parameter):
    # Each refusal names its parameter in the text and in the error's `parameter`,
    # which a front end reads to mark the field.
    match = {
        "max_angle": "max_angle must be a real number in",
        "n_band_samples": "n_band_samples must be an integer",
    }[parameter]
    with pytest.raises(DriverError, match=match) as refused:
        unchecked(cutoff_fraction_for_angle)(
            MEDIUM, GRID, angle, n_band_samples=samples
        )
    assert refused.value.parameter == parameter


@pytest.mark.parametrize(
    ("keywords", "parameter"),
    [({"medium": None}, "medium"), ({"orientation": (0.4, 0.0)}, "orientation")],
)
def test_cutoff_fraction_for_angle_refuses_a_medium_or_orientation_of_another_type(
    keywords, parameter
):
    # Refused by name before any attribute is read, past the session's type hook.
    arguments = {"medium": MEDIUM, "orientation": None} | keywords
    with pytest.raises(DriverError, match=f"{parameter} must be a Crystal") as refused:
        unchecked(cutoff_fraction_for_angle)(
            arguments["medium"],
            GRID,
            0.3,
            n_band_samples=16,
            orientation=arguments["orientation"],
        )
    assert refused.value.parameter == parameter


def test_cutoff_fraction_for_angle_takes_any_real_angle():
    # A numpy float of another width is an angle like any other: the fraction is
    # n_hi cos of its value, the same arithmetic as for the Python float. Past the
    # session's annotation hook, as production calls it.
    angle = np.float32(0.3)
    fraction = unchecked(cutoff_fraction_for_angle)(
        MEDIUM, GRID, angle, n_band_samples=TEST_THRESHOLDS.n_band_samples
    )
    assert fraction == cutoff_fraction_for_angle(
        MEDIUM, GRID, float(angle), n_band_samples=TEST_THRESHOLDS.n_band_samples
    )


def test_cutoff_fraction_for_angle_takes_any_integer_sample_count():
    # A numpy integer is a sample count like any other: the same fraction as for the
    # Python int. Past the session's annotation hook, as production calls it.
    fraction = unchecked(cutoff_fraction_for_angle)(
        MEDIUM, GRID, 0.3, n_band_samples=np.int64(16)
    )
    assert fraction == cutoff_fraction_for_angle(MEDIUM, GRID, 0.3, n_band_samples=16)


@pytest.mark.parametrize(
    ("keywords", "parameter"),
    [
        ({"medium": None}, "medium"),
        ({"orientation": (0.4, 0.0)}, "orientation"),
        ({"thresholds": None}, "thresholds"),
    ],
)
def test_cone_report_refuses_an_input_of_another_type(keywords, parameter):
    # Refused by name before any attribute is read, as cutoff_fraction_for_angle
    # refuses, past the session's type hook.
    arguments = {
        "medium": MEDIUM,
        "orientation": ORIENTATION,
        "thresholds": TEST_THRESHOLDS,
    } | keywords
    with pytest.raises(DriverError, match=f"{parameter} must be a Crystal") as refused:
        unchecked(cone_report)(
            arguments["medium"],
            arguments["orientation"],
            GRID,
            LineGrid(64e-6, 64),
            thresholds=arguments["thresholds"],
        )
    assert refused.value.parameter == parameter


def _type_one_case():
    """Uniaxial 1.66 / 1.55 with its optic axis 29 deg from z, dispersionless."""
    medium = uniaxial_medium(1.66, 1.55)
    orientation = CrystalOrientation.from_wave_normal(math.radians(29.0), 0.0)
    grid = FieldGrid.from_limits(1e-3, 800e-9, (4e-7, 2e-6), 200e-15)
    return medium, orientation, grid


def test_cutoff_fraction_for_angle_refuses_a_fraction_above_a_branch():
    # At normal incidence the extraordinary index at 29 deg from the axis is
    # n_e(29) = 1 / sqrt(cos^2 / n_o^2 + sin^2 / n_e^2) = 1.632, below n_hi = n_o.
    # A small angle's fraction, n_o cos(a) = 1.658 at 0.05 rad, exceeds it: the mask
    # compares the smaller root, so no sample of the band would be admitted. Given
    # the orientation the fraction is refused naming both numbers; without it the
    # number is returned, as the docstring says.
    medium, orientation, grid = _type_one_case()
    theta = math.radians(29.0)
    least = 1.0 / math.sqrt(
        math.cos(theta) ** 2 / 1.66**2 + math.sin(theta) ** 2 / 1.55**2
    )
    fraction = 1.66 * math.cos(0.05)
    with pytest.raises(DriverError) as refused:
        cutoff_fraction_for_angle(
            medium, grid, 0.05, n_band_samples=16, orientation=orientation
        )
    assert f"is {fraction:.6g}, at or above {least:.6g}" in str(refused.value)
    assert refused.value.parameter == "max_angle"
    unchecked_value = cutoff_fraction_for_angle(medium, grid, 0.05, n_band_samples=16)
    assert unchecked_value == 1.66 * math.cos(0.05)


def test_cutoff_fraction_for_angle_admits_each_branch_to_its_own_angle():
    # At 0.3 rad the fraction f = n_o cos(0.3) = 1.586 lies below 1.632 and is
    # returned. The mask admits a sample while its smaller forward root (the
    # extraordinary, of index below n_o) exceeds f omega / c, so along +k_x the
    # admitted samples end where the extraordinary root reaches f: on its index
    # surface (k.a)^2 / n_o^2 + (|k|^2 - (k.a)^2) / n_e^2 = 1 (k in units of
    # omega / c, a the optic axis), at k_z = f, the root q_e of a quadratic. Its
    # wave normal, at arctan(q_e / f) = arccos(f / n_e(theta)), lies short of the
    # 0.3 rad the ordinary branch alone would reach (arccos(f / n_o)). The mask
    # built from the fraction on a k_x line of spacing dq ends between the
    # samples about q_e (the Ritz roots it compares differ from the eigenvalues
    # by rounding).
    medium, orientation, grid = _type_one_case()
    fraction = cutoff_fraction_for_angle(
        medium, grid, 0.3, n_band_samples=16, orientation=orientation
    )
    assert fraction == 1.66 * math.cos(0.3)
    omega = 2.0 * math.pi * C / 800e-9
    permittivity = medium.permittivity_lab(np.array([omega]), orientation)[0]
    values, vectors = np.linalg.eigh(permittivity)
    axis = vectors[:, int(np.argmin(values))]  # the extraordinary principal axis
    split = 1.0 / 1.66**2 - 1.0 / 1.55**2
    # (q a_x + f a_z)^2 split + (q^2 + f^2) / n_e^2 = 1, a quadratic in q.
    quadratic = [
        axis[0] ** 2 * split + 1.0 / 1.55**2,
        2.0 * axis[0] * axis[2] * fraction * split,
        (axis[2] * fraction) ** 2 * split + fraction**2 / 1.55**2 - 1.0,
    ]
    q_e = float(np.max(np.roots(quadratic).real))
    dq = 1e-4
    q = np.arange(0.0, 1.0, dq)
    masked = masked_branches(
        np.broadcast_to(permittivity, (q.size, 3, 3)),
        np.full(q.size, omega),
        q * omega / C,
        np.zeros(q.size),
        separation_margin=1e-6,
        cutoff_fraction=fraction,
    )
    last = float(q[np.flatnonzero(masked.admitted)[-1]])
    assert last <= q_e < last + dq
    reach = math.atan(q_e / fraction)
    n_e = math.hypot(q_e, fraction)
    assert math.isclose(reach, math.acos(fraction / n_e), rel_tol=1e-12)
    assert reach < 0.3 - 0.01  # short of max_angle by more than the sampling
