# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The algebra of the second-order tensor: contraction, rotation and full symmetry.

SEP 8 section 4.1: the tensor is given contracted, ``d`` of shape (3, 6) with the
products in the order (xx, yy, zz, yz, xz, xy), and rotates on all three indices.
"""

import numpy as np
import pytest

from bounds import assert_within, departure, gamma
from runtime_types import unchecked
from solprop.crystal.tensor import (
    contract,
    expand_contracted,
    kleinman_defect,
    rotate_tensor,
    symmetric_part,
)
from solprop.exceptions import CrystalError
from solprop.nonlinear.quadratic import quadratic_polarisation

_PERMUTATIONS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))

# A rotated entry R_ia R_jb R_kc d_abc is a sum of 27 products of four factors, within
# gamma_30(u) sum |R R R d| <= gamma_30(u) 3^(3/2) max|d| of exact (Higham), and two
# such computations within twice that: 2 * 30 * 5.2 = 312 units of u, ``gamma(160)``
# in the EPS ladder (EPS = 2u).
_ROTATION_ROUNDING = gamma(160)


def _random_contracted(rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, size=(3, 6)) * 1e-12


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    # QR of a Gaussian matrix with the signs of R's diagonal fixed is Haar-distributed
    # on O(3); flipping one column if needed gives a proper rotation.
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _three_m(d15: float, d22: float, d31: float, d33: float) -> np.ndarray:
    # Point group 3m with the mirror plane normal to x (the IEEE axis choice: d11 = 0,
    # d22 nonzero). The form was derived here from the group's two generators (the
    # invariant subspace of the 18 contracted entries under C3 about z and x -> -x is
    # four-dimensional, spanned by exactly these patterns); it matches the dot diagram
    # of R. W. Boyd, Nonlinear Optics, 4th ed. (Elsevier, 2020), section 1.5,
    # doi:10.1016/c2015-0-05510-1. The test below is the check.
    return np.array(
        [
            [0.0, 0.0, 0.0, 0.0, d15, -d22],
            [-d22, d22, 0.0, d15, 0.0, 0.0],
            [d31, d31, d33, 0.0, 0.0, 0.0],
        ]
    )


def test_expand_and_contract_round_trip():
    rng = np.random.default_rng(1)
    d = _random_contracted(rng)
    d3 = expand_contracted(d)
    # Structural: expansion copies entries, so the jk symmetry and the round trip are
    # exact.
    assert np.array_equal(d3, np.swapaxes(d3, 1, 2))
    assert np.array_equal(contract(d3), d)
    assert d3[0, 1, 2] == d[0, 3]
    assert d3[2, 0, 2] == d[2, 4]
    assert d3[1, 1, 0] == d[1, 5]


def test_contract_refuses_a_tensor_asymmetric_in_its_last_two_indices():
    d3 = expand_contracted(_random_contracted(np.random.default_rng(2)))
    d3[0, 1, 2] *= 1.0 + 1e-6
    with pytest.raises(CrystalError, match="symmetric in its last two indices"):
        contract(d3)


def test_contract_accepts_rounding_asymmetry_and_averages_it():
    rng = np.random.default_rng(3)
    d = _random_contracted(rng)
    rotation = _random_rotation(rng)
    rotated = rotate_tensor(expand_contracted(d), rotation)
    back = rotate_tensor(expand_contracted(contract(rotated)), rotation.T)
    # Two rotations, each within the rotation bound of exact.
    assert_within(back, expand_contracted(d), 2 * _ROTATION_ROUNDING)


@pytest.mark.parametrize(
    ("call", "argument", "message"),
    [
        (expand_contracted, np.zeros((3, 5)), r"d must have shape \(3, 6\)"),
        (expand_contracted, np.full((3, 6), np.nan), "d must be finite"),
        (contract, np.zeros((3, 3)), r"d3 must have shape \(3, 3, 3\)"),
        (contract, np.full((3, 3, 3), np.inf), "d3 must be finite"),
        (symmetric_part, np.zeros((3, 3, 2)), r"d3 must have shape \(3, 3, 3\)"),
        (kleinman_defect, np.full((3, 3, 3), np.nan), "d3 must be finite"),
    ],
)
def test_tensor_functions_refuse_a_malformed_tensor(call, argument, message):
    # Called past the test session's annotation checks, as production calls them.
    with pytest.raises(CrystalError, match=message):
        unchecked(call)(argument)


@pytest.mark.parametrize(
    ("d3", "rotation", "message"),
    [
        (np.zeros((3, 3, 3)), np.eye(2), r"rotation must have shape \(3, 3\)"),
        (np.zeros((3, 3, 3)), np.full((3, 3), np.nan), "rotation must be finite"),
        (np.zeros((3, 3)), np.eye(3), r"d3 must have shape \(3, 3, 3\)"),
    ],
)
def test_rotate_tensor_refuses_malformed_arguments(d3, rotation, message):
    with pytest.raises(CrystalError, match=message):
        unchecked(rotate_tensor)(d3, rotation)


def test_rotation_acts_on_all_three_indices():
    # SEP 8 section 7, V-A2's identity as Task 1 states it: the lab tensor
    # R_ia R_jb R_kc d_abc driven by the rotated field R E gives the rotated
    # polarisation R P(d, E).
    rng = np.random.default_rng(4)
    for _ in range(8):
        d = _random_contracted(rng)
        rotation = _random_rotation(rng)
        field = rng.uniform(-1.0, 1.0, size=(5, 3)) * 1e9
        lab = contract(rotate_tensor(expand_contracted(d), rotation))
        actual = quadratic_polarisation(lab, field @ rotation.T)
        expected = quadratic_polarisation(d, field) @ rotation.T
        # The rotations of tensor, field and polarisation each add a gamma_30-type
        # relative rounding on top of the contraction's: the tensor's bound covers
        # all of them, relative to the polarisation's natural scale
        # 2 eps0 max|d| |E|^2 (applied through the norm of the expected value).
        scale = np.linalg.norm(quadratic_polarisation(np.abs(d), np.abs(field)))
        assert_within(actual, expected, 4 * _ROTATION_ROUNDING, scale=scale)


def test_rotate_tensor_accepts_an_improper_rotation():
    # Inversion flips every component of a third-rank tensor.
    d3 = expand_contracted(_random_contracted(np.random.default_rng(5)))
    # Structural: multiplying by -1 and adding zeros is exact.
    assert np.array_equal(rotate_tensor(d3, -np.eye(3)), -d3)


def test_point_group_3m_tensor_is_invariant_under_its_operations():
    # SEP 8 section 7, V-A3.
    d = _three_m(d15=0.07e-12, d22=2.2e-12, d31=0.16e-12, d33=0.04e-12)
    d3 = expand_contracted(d)
    angle = 2.0 * np.pi / 3.0
    threefold = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    mirror = np.diag([-1.0, 1.0, 1.0])
    for operation in (threefold, mirror, threefold @ mirror):
        assert_within(rotate_tensor(d3, operation), d3, _ROTATION_ROUNDING)

    # An entry the group forbids breaks the invariance far beyond rounding: d11 of a
    # fifth of the largest entry moves the tensor by about that fraction of its norm.
    forbidden = d.copy()
    forbidden[0, 0] = 0.5e-12  # d11
    forbidden3 = expand_contracted(forbidden)
    for operation in (threefold, mirror):
        assert (
            departure(rotate_tensor(forbidden3, operation), forbidden3)
            > 1e6 * _ROTATION_ROUNDING
        )


def test_kleinman_defect_is_zero_when_symmetric_and_scales_with_the_asymmetry():
    rng = np.random.default_rng(6)
    symmetric = symmetric_part(expand_contracted(_random_contracted(rng)))
    # Rounding only: the mean of six equal values is within gamma(6) of each.
    assert kleinman_defect(symmetric) <= gamma(6)
    # Structural: the zero tensor is defined to have no defect.
    assert kleinman_defect(np.zeros((3, 3, 3))) == 0.0

    raw = expand_contracted(_random_contracted(rng))
    asymmetry = raw - symmetric_part(raw)
    for size in (1e-6, 1e-3, 1e-1):
        tensor = symmetric + size * asymmetry
        expected = size * np.max(np.abs(asymmetry)) / np.max(np.abs(tensor))
        # The defect divides by max|tensor| a difference that rounding moves by at
        # most gamma(7) max|tensor| (six-term mean, one subtraction) in each of the
        # two computations: an absolute error of 2 gamma(7) in the defect.
        assert kleinman_defect(tensor) == pytest.approx(expected, abs=2 * gamma(7))


def test_symmetric_part_is_idempotent_and_fully_symmetric():
    d3 = expand_contracted(_random_contracted(np.random.default_rng(7)))
    symmetric = symmetric_part(d3)
    # A sum of six terms and a division: gamma(6) relative, per evaluation.
    bound = 2 * gamma(7)
    for permutation in _PERMUTATIONS:
        assert_within(np.transpose(symmetric, permutation), symmetric, bound)
    assert_within(symmetric_part(symmetric), symmetric, bound)
    # It is a projection that changes a non-symmetric tensor.
    assert kleinman_defect(d3) > 1e-3
