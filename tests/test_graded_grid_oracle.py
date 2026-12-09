# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check the dense one-frequency witnesses of SEP 57 against their own references.

The witness (``tests/oracles/graded_grid.py``) is the independent reference of the
profile's tests, so it is checked first against what does not depend on it: the
analytic ladder of the parabola, the fourth order of algorithm 4A on a paraxial flow,
and the second order of the local-wavenumber model (SEP 57 sections 4.1, 4.2, 4.4).
"""

import math

import numpy as np
import pytest

from oracles.graded_grid import (
    Guide,
    constant_offset,
    effective,
    spectrum,
    window,
)

# The fibre of SEP 57 section 2 at 1064 nm; the axis index is a round value near
# silica's, which the witness does not need to match.
WAVENUMBER = 2 * math.pi * 1.4496 / 1.064e-6
RADIUS = 26e-6
CONTRAST = 0.0088


@pytest.fixture(scope="module")
def radial():
    guide = Guide("radial", WAVENUMBER, RADIUS, CONTRAST)
    beta, vectors = guide.bound(7)
    weights = window(guide.k_perp, WAVENUMBER, aperture=guide.aperture)
    return guide, beta, vectors, weights


def test_graded_grid_one_way_matches_the_ladder_inside_the_core(radial):
    guide, beta, _, _ = radial
    ladder = guide.ladder(7)
    # LP01-LP04 do not reach the cladding: 200 points over 3a resolve them to well
    # under the 0.006 rad/m SEP 57 section 4.2 quotes; LP05-LP07 feel the cladding,
    # which equation (2) lacks, by 0.26, 5.9 and 86 rad/m there.
    assert np.max(np.abs(ladder[:4] - beta[:4])) < 0.01
    assert np.abs(ladder[6] - beta[6]) > 50


def test_graded_grid_model_is_second_order_in_the_contrast(radial):
    guide, beta, vectors, weights = radial
    error = spectrum(guide.model(weights), vectors) - beta
    # Section 4.2: 2e-4 rad/m for LP01 to 0.25 for LP07, growing with the order; the
    # first-order form (3) is off by 0.76 to 101 rad/m.
    assert np.all(error > 0)
    assert error[0] < 1e-3
    assert error[6] < 0.3
    assert np.all(np.diff(error) > 0)


def test_graded_grid_4a_on_a_paraxial_flow_is_fourth_order():
    guide = Guide("radial", WAVENUMBER, RADIUS, CONTRAST, n_points=120)
    values, vectors = np.linalg.eig(guide.paraxial())
    order = np.argsort(values.real)[::-1][:4]
    beta, vectors = values.real[order], vectors[:, order]
    errors = [
        np.abs(effective(guide.paraxial_unit(d), 2 * d, vectors, beta) - beta)
        for d in (31e-6, 15.5e-6, 7.75e-6)
    ]
    ratios = errors[0] / errors[1], errors[1] / errors[2]
    # Fourth order: 16 for each halving; three levels, so the ratio is a slope and not
    # a coincidence, within 10 % for the residual higher terms.
    for ratio in ratios:
        assert np.all(np.abs(ratio - 16) < 1.6)


def test_graded_grid_4a_beats_plain_splitting_by_far(radial):
    guide, beta, vectors, weights = radial
    lattice = effective(guide.unit(31e-6, weights), 62e-6, vectors, beta) - beta
    strang = effective(guide.strang(31e-6, weights), 31e-6, vectors, beta) - beta
    # Section 4.4: 31 um planes give 0.004 to about 1 rad/m for 4A (the profile's kink
    # at LP06 and LP07 sets the upper end) and -5.3 to -69 for plain splitting.
    assert np.max(np.abs(lattice)) < 1.2
    assert np.min(np.abs(strang)) > 5


def test_graded_grid_line_matches_the_slab_ladder():
    guide = Guide("line", WAVENUMBER, RADIUS, CONTRAST, n_points=256)
    beta, _ = guide.bound(8)
    # Even and odd slab modes interleave; the first five sit inside the core and agree
    # with k sqrt(1 - eps (g + 1/2)) to the grid's resolution.
    assert np.max(np.abs(guide.ladder(5) - beta[:5])) < 0.05


def test_graded_grid_constant_offset_is_exact_outside_the_window():
    k_perp = np.linspace(0, 0.5, 50) * WAVENUMBER
    weights = window(k_perp, WAVENUMBER, aperture=math.sqrt(2 * CONTRAST))
    model, exact = constant_offset(WAVENUMBER, k_perp, CONTRAST, weights)
    inside = weights == 1
    # Inside the window the model is (4) itself, second order in the contrast: the
    # difference is O(Delta^2 k) times the obliquity, far below the offset k Delta.
    offset = WAVENUMBER * CONTRAST
    assert np.max(np.abs(model[inside] - exact[inside])) < 1e-3 * offset
    # Outside it the factor A is one: the difference is the plain obliquity term.
    outside = (weights == 0) & (k_perp < 0.4 * WAVENUMBER)
    assert np.all(np.abs(model[outside] - exact[outside]) > 1e-3 * offset)
