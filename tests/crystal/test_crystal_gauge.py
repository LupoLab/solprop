# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The order and sign rule of the branch tables (SEP 8 section 6.3 parts 2-4).

The eigensolver returns each branch's field with a free sign. ``anchor_signs`` fixes the
anchor's from its laboratory components alone; ``apply_gauge`` gives every sample the
sign whose field has a positive dot product with the anchor's. The tests reverse the
solver's signs at random, at the anchor included, and require the gauged tables, and
the fields they synthesise from fixed amplitudes, to come back unchanged (V-G1, V-G2).

Tolerances. Reversing a sign is exact in binary64, and the rule only multiplies by
``+-1``, so the tables are compared bit for bit (class P, ``docs/dev/testing.md``
section 3): ``np.array_equal``, under which ``-0.0 == 0.0``. The threshold tests put a
value a relative ``_STEP = 1e-6`` either side of a threshold, far above the few
roundings (of order ``1e-16``) in the quantity compared with it.
"""

import re

import numpy as np
import pytest

from builders import one_pole_index, uniaxial_medium
from runtime_types import unchecked
from solprop.constants import C
from solprop.crystal.branches import ForwardBranches, forward_branches
from solprop.crystal.gauge import GAUGE_RULE, anchor_signs, apply_gauge
from solprop.crystal.medium import CrystalOrientation
from solprop.exceptions import CrystalError

_OMEGA_REF = 2.0 * np.pi * C / 800e-9
"""The anchor's frequency, 800 nm, rad/s."""
_K0 = _OMEGA_REF / C

# Test values: SEP 8 Appendix E sets none of these thresholds.
_SEPARATION_MARGIN = 1e-3
_ANCHOR_TOLERANCE = 1e-3
_SIGN_BOUND = 0.5

_STEP = 1e-6
"""Relative offset either side of a threshold; see the module docstring."""

_MEDIUM = uniaxial_medium(one_pole_index(1.7, 0.1), one_pole_index(1.5, 0.1))
"""A dispersive negative uniaxial crystal: ``n_o`` about 1.65 and ``n_e`` 1.60."""
_ORIENTATION = CrystalOrientation.from_wave_normal(0.5, 0.3, 0.2)
"""Tilted so that every laboratory component of both branch fields is nonzero."""


def _solve(omega: np.ndarray, k_x: np.ndarray) -> ForwardBranches:
    return forward_branches(
        _MEDIUM.permittivity_lab(omega, _ORIENTATION),
        omega,
        k_x,
        np.zeros_like(k_x),
        separation_margin=_SEPARATION_MARGIN,
    )


def _grid() -> ForwardBranches:
    # Five frequencies, 700 to 900 nm, by seven k_x, |k_x| <= 0.2 omega_ref / c; the
    # anchor (800 nm, q = 0) is the sample (2, 3).
    omega = 2.0 * np.pi * C / np.linspace(700e-9, 900e-9, 5)
    k_x = np.linspace(-0.2, 0.2, 7) * _K0
    omega_grid, k_x_grid = np.meshgrid(omega, k_x, indexing="ij")
    return _solve(omega_grid, k_x_grid)


def _anchor() -> ForwardBranches:
    return _solve(np.array(_OMEGA_REF), np.array(0.0))


def _resign(branches: ForwardBranches, signs: np.ndarray) -> ForwardBranches:
    # One sign per column, applied to e and h together, as the eigensolver's freedom is.
    return ForwardBranches(
        k_z=branches.k_z,
        electric=branches.electric * signs[..., None, :],
        magnetic=branches.magnetic * signs[..., None, :],
    )


def _random_signs(shape: tuple[int, ...], seed: int) -> np.ndarray:
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(*shape, 2))
    assert np.any(signs < 0.0)
    assert np.any(signs > 0.0)
    return signs


def _gauge(branches: ForwardBranches, anchor: ForwardBranches) -> ForwardBranches:
    return apply_gauge(
        branches, anchor, anchor_tolerance=_ANCHOR_TOLERANCE, sign_bound=_SIGN_BOUND
    )


def _assert_identical(first: ForwardBranches, second: ForwardBranches) -> None:
    # Bit for bit: the rule only multiplies by +-1 (module docstring).
    assert np.array_equal(first.k_z, second.k_z)
    assert np.array_equal(first.electric, second.electric)
    assert np.array_equal(first.magnetic, second.magnetic)


def test_gauge_rule_identifier() -> None:
    # SEP 8 section 6.3, "The rule has three consequences": the output records it.
    assert GAUGE_RULE == "sep8-slow-first-anchor-xyz-1"


def test_gauge_is_independent_of_the_solvers_signs() -> None:
    # SEP 8 section 7, V-G1: tables re-signed per sample at random, the anchor's too.
    branches, anchor = _grid(), _anchor()
    resigned = _resign(branches, _random_signs(branches.k_z.shape[:-1], seed=1))
    resigned_anchor = _resign(anchor, np.array([-1.0, 1.0]))
    assert not np.array_equal(branches.electric, resigned.electric)

    gauged = _gauge(branches, anchor)
    _assert_identical(gauged, _gauge(resigned, resigned_anchor))
    # Part 4 itself: every sample's field leans towards the gauged anchor's.
    anchor_field = anchor.electric * anchor_signs(
        anchor.electric, tolerance=_ANCHOR_TOLERANCE
    )
    assert np.all(np.einsum("...ij,ij->...j", gauged.electric, anchor_field) > 0.0)
    assert not gauged.electric.flags.writeable
    assert not gauged.magnetic.flags.writeable


@pytest.mark.parametrize("anchor_signs_in", [(-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)])
def test_gauge_is_independent_of_the_anchors_own_sign(
    anchor_signs_in: tuple[float, float],
) -> None:
    # SEP 8 section 7, V-G2: only the anchor's signs reversed. Propagating the solver's
    # own anchor sign would reverse the whole table here (section 6.3, consequences).
    branches, anchor = _grid(), _anchor()
    reversed_anchor = _resign(anchor, np.array(anchor_signs_in))
    _assert_identical(_gauge(branches, anchor), _gauge(branches, reversed_anchor))


def test_synthesised_field_changes_sign_with_the_amplitude_not_the_table() -> None:
    # SEP 8 section 7, V-G2: stored amplitudes held fixed and the solver's signs
    # reversed on read, the anchor's included; the fields F_E a and F_H a, and so the
    # relative phase of a coherent two-branch launch, must be unchanged.
    branches, anchor = _grid(), _anchor()
    amplitudes = np.array([1.0 + 0.5j, -0.3 + 0.8j])
    signs = _random_signs(branches.k_z.shape[:-1], seed=2)
    resigned = _resign(branches, signs)
    resigned_anchor = _resign(anchor, np.array([-1.0, -1.0]))

    gauged = _gauge(branches, anchor)
    regauged = _gauge(resigned, resigned_anchor)
    assert np.array_equal(gauged.electric @ amplitudes, regauged.electric @ amplitudes)
    assert np.array_equal(gauged.magnetic @ amplitudes, regauged.magnetic @ amplitudes)
    # Without the rule the same amplitudes give another field: the test can fail.
    assert not np.array_equal(
        branches.electric @ amplitudes, resigned.electric @ amplitudes
    )
    # The field's sign is carried by the amplitude: reversed amplitudes, reversed field.
    assert np.array_equal(
        gauged.electric @ -amplitudes, -(gauged.electric @ amplitudes)
    )


def test_gauge_is_idempotent() -> None:
    # SEP 8 section 6.3 part 4: a gauged table, or a gauged anchor, changes nothing.
    branches, anchor = _grid(), _anchor()
    gauged = _gauge(branches, anchor)
    _assert_identical(_gauge(gauged, anchor), gauged)
    _assert_identical(_gauge(branches, _gauge(anchor, anchor)), gauged)


def test_anchor_sign_makes_the_first_large_component_positive() -> None:
    # SEP 8 section 6.3 part 3: the first of x, y, z above half the largest decides.
    columns = np.array(
        [
            [0.3, -0.6],  # x: below half of 0.9 in column 0; decides column 1
            [-0.9, 0.8],
            [0.2, 0.1],
        ]
    )
    signs = anchor_signs(columns, tolerance=_ANCHOR_TOLERANCE)
    assert signs.tolist() == [-1, -1]
    assert np.issubdtype(signs.dtype, np.integer)
    # z decides when x and y are small; a positive decider keeps the sign.
    columns = np.array([[0.1, 0.7], [-0.2, -0.1], [-0.7, 0.3]])
    assert anchor_signs(columns, tolerance=_ANCHOR_TOLERANCE).tolist() == [-1, 1]
    # The gauged anchor of the test crystal: each decider is positive.
    anchor = _anchor()
    gauged = anchor.electric * anchor_signs(
        anchor.electric, tolerance=_ANCHOR_TOLERANCE
    )
    for column in gauged.T:
        largest = np.max(np.abs(column))
        decider = column[np.flatnonzero(np.abs(column) > 0.5 * largest)[0]]
        assert decider > 0.0


@pytest.mark.parametrize(
    ("row", "axis", "others"),
    [
        (0, "x", (0.1, 1.0)),  # x decides above the threshold, z below
        (1, "y", (0.1, 1.0)),  # y decides above the threshold, z below
        (2, "z", (-1.0, 0.1)),  # z follows the decider x, and is refused all the same
    ],
)
@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_anchor_component_at_the_threshold_is_refused_by_name(
    row: int, axis: str, others: tuple[float, float], side: float
) -> None:
    # SEP 8 section 6.3 part 3: a component within the tolerance (relative to the
    # largest, here 1) of half the largest is refused, by branch and component.
    def column(offset: float) -> np.ndarray:
        values = list(others)
        values.insert(row, -(0.5 + side * offset * _ANCHOR_TOLERANCE))
        return np.stack([np.array([0.0, 1.0, 0.0]), np.array(values)], axis=-1)

    near = column(1.0 - _STEP)
    value = re.escape(repr(float(near[row, 1])))
    expected = rf"anchor branch 1's {axis} component .*got {value}"
    with pytest.raises(CrystalError, match=expected):
        anchor_signs(near, tolerance=_ANCHOR_TOLERANCE)
    # Just outside the tolerance the column is accepted.
    signs = anchor_signs(column(1.0 + _STEP), tolerance=_ANCHOR_TOLERANCE)
    expected_sign = -1 if row == 2 or side > 0.0 else 1
    assert signs.tolist() == [1, expected_sign]


def test_anchor_zero_column_is_refused() -> None:
    # SEP 8 section 6.3 part 3: a vanishing vector has no sign to fix.
    columns = np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    with pytest.raises(CrystalError, match="anchor branch 0's x component"):
        anchor_signs(columns, tolerance=_ANCHOR_TOLERANCE)


def _with_column(
    anchor: ForwardBranches, branch: int, column: np.ndarray, index: tuple[int, int]
) -> ForwardBranches:
    # A (2, 3) table of the anchor's sample with one column replaced at `index`.
    electric = np.broadcast_to(anchor.electric, (2, 3, 3, 2)).copy()
    electric[(*index, slice(None), branch)] = column
    return ForwardBranches(
        k_z=np.broadcast_to(anchor.k_z, (2, 3, 2)),
        electric=electric,
        magnetic=np.broadcast_to(anchor.magnetic, (2, 3, 3, 2)),
    )


def _tilted(anchor: ForwardBranches, branch: int, cosine: float) -> np.ndarray:
    # A field of the same length as the signed anchor's, at the given cosine to it.
    signs = anchor_signs(anchor.electric, tolerance=_ANCHOR_TOLERANCE)
    field = signs[branch] * anchor.electric[:, branch]
    unit = field / np.linalg.norm(field)
    normal = np.cross(unit, np.array([1.0, 0.0, 0.0]))
    normal /= np.linalg.norm(normal)
    return np.linalg.norm(field) * (cosine * unit + np.sqrt(1.0 - cosine**2) * normal)


def test_ambiguous_sign_is_refused_by_name() -> None:
    # SEP 8 section 6.3 part 4: the branches swapped at one sample, as where the roots
    # cross, leave branch 0 nearly orthogonal to the anchor's branch 0.
    anchor = _anchor()
    electric = np.broadcast_to(anchor.electric, (2, 3, 3, 2)).copy()
    electric[1, 2] = anchor.electric[:, ::-1]
    swapped = ForwardBranches(
        k_z=np.broadcast_to(anchor.k_z, (2, 3, 2)),
        electric=electric,
        magnetic=np.broadcast_to(anchor.magnetic, (2, 3, 3, 2)),
    )
    with pytest.raises(CrystalError, match=r"branch 0 at sample \(1, 2\)"):
        _gauge(swapped, anchor)


@pytest.mark.parametrize("branch", [0, 1])
def test_sign_bound_is_the_threshold(branch: int) -> None:
    # SEP 8 section 6.3 part 4: a cosine just below the bound is refused with its
    # value; just above it, of either sign, it is accepted and made positive.
    anchor = _anchor()
    below = _SIGN_BOUND * (1.0 - _STEP)
    table = _with_column(anchor, branch, _tilted(anchor, branch, below), (0, 1))
    with pytest.raises(CrystalError, match=rf"branch {branch} at sample \(0, 1\)"):
        _gauge(table, anchor)
    for cosine in (_SIGN_BOUND * (1.0 + _STEP), -_SIGN_BOUND * (1.0 + _STEP)):
        tilted = _tilted(anchor, branch, cosine)
        gauged = _gauge(_with_column(anchor, branch, tilted, (0, 1)), anchor)
        assert np.array_equal(
            gauged.electric[0, 1, :, branch], np.sign(cosine) * tilted
        )


def test_single_sample_branches_are_gauged() -> None:
    # A table of one sample (leading shape ()) names its sample as ().
    anchor = _anchor()
    _assert_identical(
        _gauge(_resign(anchor, np.array([-1.0, -1.0])), anchor), _gauge(anchor, anchor)
    )
    swapped = ForwardBranches(
        k_z=anchor.k_z, electric=anchor.electric[:, ::-1], magnetic=anchor.magnetic
    )
    with pytest.raises(CrystalError, match=r"branch 0 at sample \(\)"):
        _gauge(swapped, anchor)


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        (np.ones((3, 3)), r"electric must have shape \(3, 2\), got \(3, 3\)"),
        (np.full((3, 2), np.nan), "electric must be finite"),
        (np.ones((3, 2), dtype=complex), "electric must be real"),
    ],
)
def test_anchor_signs_refuses_a_malformed_field(
    columns: np.ndarray, match: str
) -> None:
    with pytest.raises(CrystalError, match=match):
        unchecked(anchor_signs)(columns, tolerance=_ANCHOR_TOLERANCE)


@pytest.mark.parametrize("tolerance", [0.0, 0.5, np.nan, -1e-3])
def test_anchor_signs_refuses_a_tolerance_outside_its_range(tolerance: float) -> None:
    # Half the largest is the threshold, so a tolerance of 0.5 would refuse every field.
    with pytest.raises(CrystalError, match="tolerance must"):
        anchor_signs(np.eye(3, 2), tolerance=tolerance)


@pytest.mark.parametrize("sign_bound", [0.0, 1.0, np.nan, -0.5])
def test_apply_gauge_refuses_a_sign_bound_outside_its_range(sign_bound: float) -> None:
    anchor = _anchor()
    with pytest.raises(CrystalError, match="sign_bound must"):
        apply_gauge(
            anchor, anchor, anchor_tolerance=_ANCHOR_TOLERANCE, sign_bound=sign_bound
        )


def test_apply_gauge_refuses_an_anchor_off_normal_incidence() -> None:
    # The anchor is a sample at q = 0, where h_z = (k_x e_y - k_y e_x) / (omega mu0)
    # is exactly zero (SEP 8 section 6.3 part 3).
    oblique = _solve(np.array(_OMEGA_REF), np.array(0.1 * _K0))
    with pytest.raises(CrystalError, match="anchor must be a sample at q = 0"):
        _gauge(_anchor(), oblique)


def test_apply_gauge_refuses_malformed_tables() -> None:
    anchor, branches = _anchor(), _grid()
    with pytest.raises(CrystalError, match=r"anchor\.k_z must have shape \(2,\)"):
        _gauge(branches, branches)
    bad = ForwardBranches(
        k_z=branches.k_z, electric=branches.electric[:1], magnetic=branches.magnetic
    )
    with pytest.raises(CrystalError, match=r"branches\.electric must have shape"):
        _gauge(bad, anchor)
    bad = ForwardBranches(
        k_z=branches.k_z, electric=branches.electric, magnetic=branches.magnetic[:1]
    )
    with pytest.raises(CrystalError, match=r"branches\.magnetic must have shape"):
        _gauge(bad, anchor)
    electric = branches.electric.copy()
    electric[3, 4, 0, 1] = np.inf
    bad = ForwardBranches(
        k_z=branches.k_z, electric=electric, magnetic=branches.magnetic
    )
    with pytest.raises(CrystalError, match=r"branches\.electric must be finite"):
        _gauge(bad, anchor)
