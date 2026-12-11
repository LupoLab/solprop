# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The nonlinear aperture: a free-space source switched off beyond it.

The free-space prefactor ``-i omega**2 / (2 eps0 c**2 Re k_z)`` grows without bound
towards grazing columns. Beyond the aperture it is multiplied by the smooth step
``x**2 (3 - 2 x)``, ``x = Re k_z / a``, ``a = cos(aperture) Re k``: exact inside,
continuous with its slope at the edge, zero at grazing incidence, and never above
``9 / (8 a)``.
"""

import math

import numpy as np
import pytest

from solprop.driver import SimulationSettings
from solprop.exceptions import (
    DriverError,
    MaterialError,
    TranslationError,
)
from solprop.grid import EnvelopeGrid, RadialGrid
from solprop.linear import Frame
from solprop.physdata import fused_silica
from solprop.spatial import (
    NONLINEAR_APERTURE,
    SpatialDispersion,
    SpatialMedium,
    _aperture_divisor,
)
from solprop.translate.spatial import (
    SeparableOperator,
    longitudinal_root,
    separable_values,
)
from solprop.translate.validation import _check_operator_settings


def _grid():
    return EnvelopeGrid.from_limits(1e-3, 1.064e-6, (1.0e-6, 1.15e-6), 2e-12, thg=False)


def _dispersion(aperture=NONLINEAR_APERTURE):
    grid = _grid()
    medium = SpatialMedium(fused_silica())
    return SpatialDispersion(
        medium, grid, Frame.comoving(grid), nonlinear_aperture=aperture
    )


def _operator(space, aperture):
    """The radial route's separable record of one material sample."""
    dispersion = _dispersion(aperture)
    square, frame, numerator, clamped = dispersion.shared_values()
    grid = dispersion.grid
    return SeparableOperator(
        k_squared=square,
        kperp_sq=space.k_r**2,
        k_squared_low=np.zeros_like(square),
        kperp_sq_low=np.zeros(space.n_r),
        frame=frame,
        spectral_rate=np.zeros(grid.n_omega),
        prefactor_numerator=numerator,
        prefactor_clamped=clamped,
        active=grid.active_mask,
        evanescent_rate=dispersion.evanescent_rate,
        n_pol=1,
        z_span=(0.0, 1e-3),
        aperture_edge=dispersion.aperture_wavenumber(square),
    )


def test_the_divisor_is_exact_inside_and_a_c1_switch_off_beyond():
    edge = np.array([2.0, 2.0, 2.0, 2.0, 0.0, 2.0])
    kz = np.array([[3.0, 2.0, 1.0, 1e-300, 0.5, 0.0]])
    bounded = _aperture_divisor(kz, edge)
    # Inside (and on) the edge the divisor is Re k_z, bit for bit; a zero edge
    # bounds nothing.
    assert bounded[0, 0] == 3.0
    assert bounded[0, 1] == 2.0
    assert bounded[0, 4] == 0.5
    # Halfway, a^3 / (k (3a - 2k)) = 8 / 4: the step is one half there.
    assert bounded[0, 2] == pytest.approx(2.0, rel=1e-15, abs=0.0)
    # Towards grazing it grows without bound, and at grazing it is infinite: the
    # source vanishes there.
    assert bounded[0, 3] > 1e299
    assert bounded[0, 5] == math.inf
    # The slope meets Re k_z's at the edge: d/dk a^3 / (k (3a - 2k)) = 1 at k = a.
    step = 1e-6
    slope = (
        _aperture_divisor(np.array([[2.0]]), edge[:1])
        - _aperture_divisor(np.array([[2.0 - step]]), edge[:1])
    ) / step
    assert slope[0, 0] == pytest.approx(1.0, abs=1e-5)


def test_the_aperture_wavenumber_is_the_cosine_of_k_and_zero_at_a_right_angle():
    squares = np.array([4.0, 9.0, -1.0], dtype=complex)
    assert np.allclose(
        _dispersion(math.pi / 3).aperture_wavenumber(squares),
        [1.0, 1.5, 0.0],
        rtol=1e-15,
        atol=0.0,
    )
    assert np.array_equal(
        _dispersion(math.pi / 2).aperture_wavenumber(squares), np.zeros(3)
    )


def test_the_prefactor_is_unchanged_inside_the_aperture_and_bounded_beyond():
    space = RadialGrid(20e-6, 64)
    exact = _operator(space, math.pi / 2)
    bounded = _operator(space, NONLINEAR_APERTURE)
    _, before = separable_values(exact)
    _, after = separable_values(bounded)
    root, propagating, _ = longitudinal_root(bounded)
    inside = propagating & (np.real(root) >= bounded.aperture_edge)
    beyond = propagating & ~inside
    # The grid reaches past the aperture at every active frequency, so both cases occur.
    assert np.any(inside) and np.any(beyond)
    assert np.array_equal(after[:, 0][inside], before[:, 0][inside])
    assert np.array_equal(after[:, 0][~propagating], before[:, 0][~propagating])
    # Beyond, the exact prefactor exceeds the axial one by far; the tapered one by at
    # most 9 / (8 cos(aperture)), and it is below the exact one everywhere.
    active = bounded.active
    axial = np.abs(bounded.prefactor_numerator[active]) / np.sqrt(
        np.real(bounded.k_squared[active])
    )
    ratio_before = np.abs(before[:, 0][:, active]) / axial
    ratio_after = np.abs(after[:, 0][:, active]) / axial
    limit = 9.0 / (8.0 * math.cos(NONLINEAR_APERTURE))
    assert np.max(ratio_before[propagating[:, active]]) > 10 * limit
    assert np.max(ratio_after[propagating[:, active]]) <= limit * (1 + 1e-12)
    assert np.all(ratio_after <= ratio_before * (1 + 1e-12))


@pytest.mark.parametrize("aperture", [NONLINEAR_APERTURE, math.pi / 2])
def test_the_public_prefactor_is_the_propagated_one(aperture):
    # SpatialDispersion.prefactor and the translated record form the same quotient,
    # beyond the aperture too.
    space = RadialGrid(20e-6, 64)
    record = _operator(space, aperture)
    _, propagated = separable_values(record)
    public = _dispersion(aperture).prefactor(space.k_r**2)
    np.testing.assert_allclose(propagated[:, 0], public, rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("aperture", [0.0, -0.1, math.pi / 2 + 1e-9, math.nan])
def test_an_aperture_outside_the_quarter_turn_is_refused(aperture):
    with pytest.raises(MaterialError, match="nonlinear_aperture"):
        _dispersion(aperture)
    with pytest.raises(DriverError, match="nonlinear_aperture"):
        SimulationSettings(nonlinear_aperture=aperture)
    with pytest.raises(TranslationError, match="nonlinear_aperture"):
        _check_operator_settings(
            spatial=True,
            evanescent_rate=None,
            spatial_absorber=None,
            nonlinear_aperture=aperture,
        )


def test_an_aperture_without_a_spatial_grid_is_refused():
    with pytest.raises(TranslationError, match="no spatial grid"):
        _check_operator_settings(
            spatial=False,
            evanescent_rate=None,
            spatial_absorber=None,
            nonlinear_aperture=1.0,
        )


@pytest.mark.parametrize(
    "spoil",
    [np.full(3, 1.0), -np.ones(1)],
    ids=["shape", "negative"],
)
def test_a_bad_aperture_record_is_refused(spoil):
    space = RadialGrid(20e-6, 8)
    record = _operator(space, NONLINEAR_APERTURE)
    edge = np.ones(record.k_squared.size)
    if spoil.size == 1:
        edge[0] = spoil[0]
    else:
        edge = spoil
    fields = {
        name: getattr(record, name)
        for name in (
            "k_squared",
            "kperp_sq",
            "k_squared_low",
            "kperp_sq_low",
            "frame",
            "spectral_rate",
            "prefactor_numerator",
            "prefactor_clamped",
            "active",
            "evanescent_rate",
            "n_pol",
            "z_span",
        )
    }
    with pytest.raises(TranslationError, match="aperture_edge"):
        SeparableOperator(**fields, aperture_edge=edge)
