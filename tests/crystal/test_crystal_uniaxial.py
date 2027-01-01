# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The closed-form uniaxial branches against SEP 8's solver (SEP 62 section 6.8)."""

import numpy as np
import pytest

from builders import biaxial_medium, uniaxial_medium
from solprop.constants import C
from solprop.crystal import CrystalOrientation
from solprop.crystal.branches import BRANCH_EVANESCENT, masked_branches
from solprop.crystal.plate import PlateSolver
from solprop.crystal.uniaxial import AXIS_ANGLE, uniaxial_branches
from solprop.spatial import SpatialMedium

OMEGA = 2 * np.pi * C / 800e-9
LIMITS = {"separation_margin": 1e-3, "cutoff_fraction": 0.05}
AXES = [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.4, -0.3, 0.7)]


def _unit(vector) -> np.ndarray:
    return np.asarray(vector, float) / np.linalg.norm(vector)


def _tensor(eps_o, eps_e, axis) -> np.ndarray:
    return eps_o * np.eye(3) + (eps_e - eps_o) * np.outer(axis, axis)


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize(("n_o", "n_e"), [(1.65, 1.49), (1.38, 1.39)])
def test_the_closed_form_is_the_general_solver(axis, n_o, n_e):
    # Wide angles, past cutoff for some samples: the mask, the roots and the fields
    # (up to each vector's sign) agree.
    axis = _unit(axis)
    rng = np.random.default_rng(0)
    omega = OMEGA * rng.uniform(0.5, 2.0, 4000)
    k_x, k_y = (rng.uniform(-1.3, 1.3, (2, 4000)) * omega) / C
    exact = masked_branches(_tensor(n_o**2, n_e**2, axis), omega, k_x, k_y, **LIMITS)
    closed = uniaxial_branches(n_o**2, n_e**2, axis, omega, k_x, k_y, **LIMITS)
    assert 0 < np.count_nonzero(~exact.admitted) < 4000
    np.testing.assert_array_equal(closed.admitted, exact.admitted)
    # The general solver calls a sample evanescent if either wave is.
    assert np.any(closed.evanescent)
    assert np.all(exact.reason[closed.evanescent] == BRANCH_EVANESCENT)
    scale = (omega / C)[:, None]
    # Rounding of a 4 x 4 eigenproblem with entries of order one (measured 1e-14).
    np.testing.assert_allclose(
        closed.k_z / scale, exact.branches.k_z / scale, rtol=0, atol=1e-13
    )
    general = exact.branches.electric
    sign = np.sign(np.sum(general * closed.electric, axis=1, keepdims=True))
    # The general solver's own fields lose precision as 1 / splitting.
    np.testing.assert_allclose(sign * closed.electric, general, rtol=0, atol=1e-9)


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
def test_a_plate_near_the_optic_axis_is_the_general_solvers(face):
    # J of a 1 mm plate through and around the axis, across the switch to the
    # general solver, which a medium of three models takes at every sample.
    axis = _unit((0.2, 0.1, 1.0))
    n_o, n_e = 1.65, 1.49
    angle = np.concatenate([[0.0], AXIS_ANGLE * np.logspace(-3, 2, 200)])
    azimuth = np.linspace(0.0, 7.0, angle.size)
    first = _unit(np.cross(axis, (0.0, 1.0, 0.0)))
    second = np.cross(axis, first)
    wave = np.cos(angle)[:, None] * axis + np.sin(angle)[:, None] * (
        np.cos(azimuth)[:, None] * first + np.sin(azimuth)[:, None] * second
    )
    kappa = (n_o * OMEGA / C * wave[:, 0], n_o * OMEGA / C * wave[:, 1])
    orientation = CrystalOrientation(np.stack([first, second, axis], axis=-1))
    closed, general = (
        PlateSolver(
            medium=medium,
            thickness=1e-3,
            outside=SpatialMedium(material=1.0 + 0j),
            face=face,
            orientation=orientation,
            rotation=np.eye(3),
        ).solve(np.array([OMEGA]), np.zeros(angle.size, dtype=int), *kappa)
        for medium in (uniaxial_medium(n_o, n_e), biaxial_medium(n_o, n_o, n_e))
    )
    assert np.all(closed.live)
    # The rounding of the phase, about 1e4 rad (measured 8e-12).
    np.testing.assert_allclose(closed.jones, general.jones, rtol=0, atol=3e-11)


@pytest.mark.parametrize("tangential", [0.0, 0.3])
def test_one_scalar_sample_is_solved(tangential):
    # On the axis (the general solver) and off it (the closed form).
    axis = np.array([0.0, 0.0, 1.0])
    k_x = np.array(tangential * OMEGA / C)
    table = uniaxial_branches(
        1.65**2, 1.49**2, axis, np.array(OMEGA), k_x, np.array(0.0), **LIMITS
    )
    assert table.admitted.shape == table.evanescent.shape == ()
    assert table.k_z.shape == (2,)
    assert table.electric.shape == (3, 2)
    exact = masked_branches(
        _tensor(1.65**2, 1.49**2, axis), np.array(OMEGA), k_x, np.array(0.0), **LIMITS
    )
    np.testing.assert_allclose(table.k_z, exact.branches.k_z, rtol=1e-13)  # rounding
