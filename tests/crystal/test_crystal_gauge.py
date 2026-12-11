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
section 3) byte for byte through ``tobytes()``, which tells ``-0.0`` from ``0.0``.
The threshold tests put a value a relative ``_STEP = 1e-6`` either side of a
threshold, far above the few roundings (of order ``1e-16``) in the quantity compared
with it.
"""

import re
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from bounds import gamma
from builders import one_pole_index, uniaxial_medium
from runtime_types import unchecked
from solprop.constants import C
from solprop.crystal.branches import (
    BRANCH_BELOW_CUTOFF,
    BRANCH_EVANESCENT,
    ForwardBranches,
    MaskedBranches,
    forward_branches,
    masked_branches,
)
from solprop.crystal.gauge import GAUGE_RULE, anchor_signs, apply_gauge
from solprop.crystal.medium import CrystalOrientation
from solprop.exceptions import CrystalError, SignAmbiguityError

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


_FIELDS = ("k_z", "electric", "magnetic", "omega", "k_x", "k_y")
"""The arrays of a table, in the order of ``ForwardBranches``."""


def _resign(branches: ForwardBranches, signs: np.ndarray) -> ForwardBranches:
    # One sign per column, applied to e and h together, as the eigensolver's freedom is.
    return replace(
        branches,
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
    # tobytes() also tells -0.0 from +0.0, which np.array_equal does not.
    for name in _FIELDS:
        one, other = getattr(first, name), getattr(second, name)
        assert one.shape == other.shape
        assert one.dtype == other.dtype
        assert one.tobytes() == other.tobytes()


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
    ],
)
@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_anchor_component_at_the_threshold_is_refused_by_name(
    row: int, axis: str, others: tuple[float, float], side: float
) -> None:
    # SEP 8 section 6.3 part 3: a component before the decider within the tolerance
    # (relative to the largest, here 1) of half the largest is refused, by branch and
    # component. A z component can never be refused: the largest component is clearly
    # above half, so the decider comes no later than z.
    def column(offset: float) -> np.ndarray:
        values = list(others)
        values.insert(row, -(0.5 + side * offset * _ANCHOR_TOLERANCE))
        return np.stack([np.array([0.0, 1.0, 0.0]), np.array(values)], axis=-1)

    near = column(1.0 - _STEP)
    value = re.escape(repr(float(near[row, 1])))
    expected = rf"anchor branch 1's {axis} component .*got {value}"
    with pytest.raises(CrystalError, match=expected):
        anchor_signs(near, tolerance=_ANCHOR_TOLERANCE)
    # Just outside the tolerance the column is accepted: the component decides
    # (negative) above the threshold, and the largest, z = 1, below it.
    signs = anchor_signs(column(1.0 + _STEP), tolerance=_ANCHOR_TOLERANCE)
    expected_sign = -1 if side > 0.0 else 1
    assert signs.tolist() == [1, expected_sign]


@pytest.mark.parametrize("side", [-1.0, 0.0, 1.0])
def test_anchor_z_at_the_threshold_after_the_decider_is_not_examined(
    side: float,
) -> None:
    # SEP 8 section 6.3 part 3, as revised: x = -1 decides, and z within the tolerance
    # of the threshold, or exactly at it, does not matter.
    z = 0.5 + side * (1.0 - _STEP) * _ANCHOR_TOLERANCE
    assert anchor_signs(
        _pair((-1.0, 0.1, z)), tolerance=_ANCHOR_TOLERANCE
    ).tolist() == [
        1,
        -1,
    ]


@pytest.mark.parametrize("size", [0.0, 1e-310])
def test_anchor_zero_column_is_refused(size: float) -> None:
    # SEP 8 section 6.3 part 3: a vanishing (zero or subnormal) vector has no sign.
    columns = np.array([[1.0, size], [0.0, 0.0], [0.0, 0.0]])
    with pytest.raises(CrystalError, match="anchor branch 1's field must not vanish"):
        anchor_signs(columns, tolerance=_ANCHOR_TOLERANCE)


def _pair(column: tuple[float, float, float]) -> np.ndarray:
    # A (3, 2) anchor field: branch 0 the unit y vector, branch 1 the given column.
    return np.stack([np.array([0.0, 1.0, 0.0]), np.array(column)], axis=-1)


@pytest.mark.parametrize(
    ("column", "sign"),
    [((1.0, 0.5, 0.5), 1), ((-1.0, 0.5, 0.5), -1), ((0.2, 1.0, 0.5), 1)],
)
def test_anchor_signs_ignore_components_after_the_deciding_one(
    column: tuple[float, float, float], sign: int
) -> None:
    # SEP 8 section 6.3 part 3, as revised (finding F12): the first component clearly
    # above half the largest decides, and later ones are not examined, so a later
    # component exactly at the threshold is not refused. Both columns with x
    # deciding were refused in Phase 0.
    assert anchor_signs(_pair(column), tolerance=_ANCHOR_TOLERANCE).tolist() == [
        1,
        sign,
    ]


@pytest.mark.parametrize(
    ("column", "axis"),
    [
        ((0.5, 1.0, 0.2), "x"),  # x at the threshold, y would decide
        ((0.5 + 5e-4, 1.0, 0.0), "x"),  # within the tolerance 1e-3, above it
        ((0.2, 0.5, 1.0), "y"),  # y at the threshold, z would decide
    ],
)
def test_anchor_signs_refuse_a_component_near_the_threshold_before_the_decider(
    column: tuple[float, float, float], axis: str
) -> None:
    # SEP 8 section 6.3 part 3: a component before the decider within the tolerance
    # of half the largest is refused by branch, component and value.
    value = re.escape(repr(column["xyz".index(axis)]))
    with pytest.raises(
        CrystalError, match=rf"^anchor branch 1's {axis} component .*got {value}$"
    ):
        anchor_signs(_pair(column), tolerance=_ANCHOR_TOLERANCE)


def _phase_0_anchor_sign(column: np.ndarray, tolerance: float) -> int | None:
    # The Phase 0 rule, an independent copy: refuse (None) if any component lies
    # within the tolerance of half the largest; else the first above half decides.
    magnitude = np.abs(column)
    largest = float(np.max(magnitude))
    if np.any(np.abs(magnitude - 0.5 * largest) <= tolerance * largest):
        return None
    for value in column:
        if abs(value) > 0.5 * largest:
            return 1 if value > 0.0 else -1
    raise AssertionError("the largest component is above half the largest")


@given(
    column=st.lists(
        st.floats(-1.0, 1.0, allow_nan=False, allow_subnormal=False),
        min_size=3,
        max_size=3,
    ),
    tolerance=st.sampled_from([1e-3, 1e-2, 0.1, 0.4]),
)
def test_anchor_signs_agree_with_the_earlier_rule_where_it_admitted(
    column: list[float], tolerance: float
) -> None:
    # SEP 8 section 6.3 part 3 and section 5.6 (the rule's identifier): the revised
    # rule admits more columns and gives every column the earlier rule admitted the
    # same sign, so GAUGE_RULE keeps its identifier.
    field = np.array(column)
    assume(np.max(np.abs(field)) >= 1e-3)
    earlier = _phase_0_anchor_sign(field, tolerance)
    assume(earlier is not None)
    assert earlier is not None  # for the type checker; assume has refused None
    signs = anchor_signs(np.stack([field, -field], axis=-1), tolerance=tolerance)
    assert signs.tolist() == [earlier, -earlier]


def _with_column(
    anchor: ForwardBranches,
    branch: int,
    column: tuple[np.ndarray, np.ndarray],
    index: tuple[int, int],
) -> ForwardBranches:
    # A (2, 3) table of the anchor's sample with one (e, h) pair replaced at `index`.
    electric = np.broadcast_to(anchor.electric, (2, 3, 3, 2)).copy()
    magnetic = np.broadcast_to(anchor.magnetic, (2, 3, 3, 2)).copy()
    electric[(*index, slice(None), branch)] = column[0]
    magnetic[(*index, slice(None), branch)] = column[1]
    return _spread(anchor, electric, magnetic)


def _spread(
    anchor: ForwardBranches, electric: np.ndarray, magnetic: np.ndarray
) -> ForwardBranches:
    # A (2, 3) table of the anchor's sample with the given fields.
    return ForwardBranches(
        k_z=np.broadcast_to(anchor.k_z, (2, 3, 2)),
        electric=electric,
        magnetic=magnetic,
        omega=np.broadcast_to(anchor.omega, (2, 3)),
        k_x=np.broadcast_to(anchor.k_x, (2, 3)),
        k_y=np.broadcast_to(anchor.k_y, (2, 3)),
    )


def _tilted(
    anchor: ForwardBranches, branch: int, cosine: float
) -> tuple[np.ndarray, np.ndarray]:
    # A combination a (e_j, h_j) + b (e_k, h_k) of the signed anchor's two branches
    # whose e is at the given cosine to e_j. The branches carry no cross flux, so its
    # flux is (a^2 + b^2) eps0 c, positive: a consistent (e, h) pair.
    signs = anchor_signs(anchor.electric, tolerance=_ANCHOR_TOLERANCE)
    electric, magnetic = anchor.electric * signs, anchor.magnetic * signs
    own, other = electric[:, branch], electric[:, 1 - branch]
    unit = own / np.linalg.norm(own)
    normal = other - (other @ unit) * unit
    b = np.sqrt(1.0 - cosine**2) / np.linalg.norm(normal)
    a = (cosine - b * (other @ unit)) / np.linalg.norm(own)
    return (
        a * own + b * other,
        a * magnetic[:, branch] + b * magnetic[:, 1 - branch],
    )


def _swapped(anchor: ForwardBranches) -> tuple[np.ndarray, np.ndarray]:
    # The anchor's (e, h) pairs with the branch labels exchanged, roots kept.
    return anchor.electric[:, ::-1], anchor.magnetic[:, ::-1]


def test_ambiguous_sign_is_refused_by_name() -> None:
    # SEP 8 section 6.3 part 4: the branches swapped at one sample, as where the roots
    # cross, leave branch 0 nearly orthogonal to the anchor's branch 0.
    anchor = _anchor()
    electric = np.broadcast_to(anchor.electric, (2, 3, 3, 2)).copy()
    magnetic = np.broadcast_to(anchor.magnetic, (2, 3, 3, 2)).copy()
    electric[1, 2], magnetic[1, 2] = _swapped(anchor)
    swapped = _spread(anchor, electric, magnetic)
    with pytest.raises(
        CrystalError, match=r"^branch 0 at sample \(1, 2\) must have \|e_j"
    ):
        _gauge(swapped, anchor)


def _first_large_positive(column: np.ndarray) -> np.ndarray:
    # SEP 8 section 6.3 part 3, written out: the first component above half the
    # column's largest magnitude is made positive.
    deciding = column[np.flatnonzero(np.abs(column) > 0.5 * np.max(np.abs(column)))[0]]
    return column if deciding > 0.0 else -column


def test_ambiguous_sign_refusal_carries_its_sample_branch_and_cosine() -> None:
    # SEP 8 section 6.3 part 4: the refusal is a SignAmbiguityError, a CrystalError,
    # naming the first ambiguous admitted sample in C order of the batch's axes,
    # its branch and its cosine. Swapped branches at (1, 2) and (1, 0): (1, 0) comes
    # first, and its branch 0 before branch 1.
    anchor = _anchor()
    electric = np.broadcast_to(anchor.electric, (2, 3, 3, 2)).copy()
    magnetic = np.broadcast_to(anchor.magnetic, (2, 3, 3, 2)).copy()
    for index in ((1, 2), (1, 0)):
        electric[index], magnetic[index] = _swapped(anchor)
    with pytest.raises(SignAmbiguityError) as raised:
        _gauge(_spread(anchor, electric, magnetic), anchor)
    error = raised.value
    assert isinstance(error, CrystalError)
    assert error.sample == (1, 0)
    assert error.branch == 0
    # The cosine of the anchor's branch 1 field (now in column 0) against its signed
    # branch 0 field, computed here with dot and norm rather than the gauge's einsum.
    # Each side is a 3-term dot product over a product of norms, so the two agree to
    # a few roundings of a cosine at most 1 in magnitude: gamma(16) absolute.
    reference = _first_large_positive(anchor.electric[:, 0])
    column = anchor.electric[:, 1]
    expected = float(
        column @ reference / (np.linalg.norm(column) * np.linalg.norm(reference))
    )
    assert abs(expected) < _SIGN_BOUND  # the premise: this sample is ambiguous
    assert abs(error.cosine - expected) <= gamma(16)
    assert str(error).startswith("branch 0 at sample (1, 0) must have |e_j")


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("branch", [0, 1])
def test_sign_ambiguity_names_the_cosine_just_below_the_bound(
    branch: int, sign: float
) -> None:
    # SEP 8 section 6.3 part 4: the field at (0, 1) is built at a cosine just below
    # the bound in magnitude to the signed anchor's, of either sign, so the refusal
    # carries that signed cosine, to the few roundings of building the field and of
    # the gauge's dot product and norms (gamma(16) absolute on a cosine of magnitude
    # below 1). The negative case fails a refusal that carries the magnitude.
    anchor = _anchor()
    below = sign * _SIGN_BOUND * (1.0 - _STEP)
    table = _with_column(anchor, branch, _tilted(anchor, branch, below), (0, 1))
    with pytest.raises(SignAmbiguityError) as raised:
        _gauge(table, anchor)
    assert raised.value.sample == (0, 1)
    assert raised.value.branch == branch
    assert abs(raised.value.cosine - below) <= gamma(16)


def test_sign_ambiguity_of_a_single_sample_names_the_empty_index() -> None:
    # A table of one sample (leading shape ()) names its sample as ().
    anchor = _anchor()
    electric, magnetic = _swapped(anchor)
    with pytest.raises(SignAmbiguityError) as raised:
        _gauge(replace(anchor, electric=electric, magnetic=magnetic), anchor)
    assert raised.value.sample == ()
    assert raised.value.branch == 0


def _refusals() -> dict[str, Callable[[], object]]:
    # Every other refusal of apply_gauge, each from a table the gauge refuses before
    # or without judging the sign bound.
    branches, anchor = _grid(), _anchor()
    fast_first = _replace(branches, "k_z", (4, 0), branches.k_z[4, 0, ::-1])
    vanishing = _replace(branches, "electric", (1, 3, slice(None), 1), 0.0)
    backward = _replace(
        branches, "magnetic", (3, 6, slice(None), 0), -branches.magnetic[3, 6, :, 0]
    )
    off_q_zero = replace(anchor, k_x=np.array(0.1 * _K0))
    return {
        "sign_bound": lambda: apply_gauge(
            branches, anchor, anchor_tolerance=_ANCHOR_TOLERANCE, sign_bound=1.0
        ),
        "anchor_tolerance": lambda: apply_gauge(
            branches, anchor, anchor_tolerance=0.5, sign_bound=_SIGN_BOUND
        ),
        "non_finite": lambda: _gauge(
            _replace(branches, "k_z", (2, 5, 1), np.nan), anchor
        ),
        "fast_first": lambda: _gauge(fast_first, anchor),
        "vanishing": lambda: _gauge(vanishing, anchor),
        "backward": lambda: _gauge(backward, anchor),
        "anchor_off_q_zero": lambda: _gauge(branches, off_q_zero),
        # A tolerance that leaves every nonzero component below the largest too near
        # half of it: anchor_signs refuses the anchor.
        "anchor_tie": lambda: apply_gauge(
            branches, anchor, anchor_tolerance=0.4999, sign_bound=_SIGN_BOUND
        ),
        "mask": lambda: apply_gauge(
            branches,
            anchor,
            anchor_tolerance=_ANCHOR_TOLERANCE,
            sign_bound=_SIGN_BOUND,
            admitted=np.ones((5,), dtype=bool),
        ),
    }


@pytest.mark.parametrize(
    "name",
    [
        "sign_bound",
        "anchor_tolerance",
        "non_finite",
        "fast_first",
        "vanishing",
        "backward",
        "anchor_off_q_zero",
        "anchor_tie",
        "mask",
    ],
)
def test_other_gauge_refusals_are_not_sign_ambiguities(name: str) -> None:
    # Only the sign bound of SEP 8 section 6.3 part 4 raises SignAmbiguityError;
    # every other refusal is a plain CrystalError.
    with pytest.raises(CrystalError) as raised:
        _refusals()[name]()
    assert not isinstance(raised.value, SignAmbiguityError)


@pytest.mark.parametrize("branch", [0, 1])
def test_sign_bound_is_the_threshold(branch: int) -> None:
    # SEP 8 section 6.3 part 4: a cosine just below the bound is refused with its
    # value; just above it, of either sign, it is accepted and made positive.
    anchor = _anchor()
    below = _SIGN_BOUND * (1.0 - _STEP)
    table = _with_column(anchor, branch, _tilted(anchor, branch, below), (0, 1))
    with pytest.raises(
        CrystalError, match=rf"^branch {branch} at sample \(0, 1\) must have \|e_j"
    ):
        _gauge(table, anchor)
    for cosine in (_SIGN_BOUND * (1.0 + _STEP), -_SIGN_BOUND * (1.0 + _STEP)):
        tilted = _tilted(anchor, branch, cosine)
        gauged = _gauge(_with_column(anchor, branch, tilted, (0, 1)), anchor)
        sign = np.sign(cosine)
        assert np.array_equal(gauged.electric[0, 1, :, branch], sign * tilted[0])
        assert np.array_equal(gauged.magnetic[0, 1, :, branch], sign * tilted[1])


def test_single_sample_branches_are_gauged() -> None:
    # A table of one sample (leading shape ()) names its sample as ().
    anchor = _anchor()
    _assert_identical(
        _gauge(_resign(anchor, np.array([-1.0, -1.0])), anchor), _gauge(anchor, anchor)
    )
    electric, magnetic = _swapped(anchor)
    swapped = replace(anchor, electric=electric, magnetic=magnetic)
    with pytest.raises(CrystalError, match=r"^branch 0 at sample \(\) must have \|e_j"):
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


def test_gauge_refuses_an_anchor_off_q_zero() -> None:
    # SEP 8 section 6.3 part 3: the anchor is the sample at q = 0, which the table
    # records exactly. The field test h_z = 0 that this replaces was necessary only:
    # on a principal-plane cut (crystal axis in the lab xz plane) at k_x != 0 the
    # extraordinary branch, whose e lies in the xz plane, has
    # h_z = (k_x e_y - k_y e_x) / (omega mu0) = 0 exactly.
    cut = CrystalOrientation.from_wave_normal(0.5, 0.0)
    k_x = 0.1 * _K0
    oblique = forward_branches(
        _MEDIUM.permittivity_lab(np.array(_OMEGA_REF), cut),
        np.array(_OMEGA_REF),
        np.array(k_x),
        np.array(0.0),
        separation_margin=_SEPARATION_MARGIN,
    )
    extraordinary = int(np.argmax(np.abs(oblique.electric[0])))
    assert oblique.electric[1, extraordinary] == 0.0
    assert oblique.magnetic[2, extraordinary] == 0.0
    anchor_of_cut = forward_branches(
        _MEDIUM.permittivity_lab(np.array(_OMEGA_REF), cut),
        np.array(_OMEGA_REF),
        np.array(0.0),
        np.array(0.0),
        separation_margin=_SEPARATION_MARGIN,
    )
    value = re.escape(repr(k_x))
    off_q_zero = rf"^anchor must be a sample at q = 0, got anchor\.k_x = {value} rad/m"
    with pytest.raises(CrystalError, match=off_q_zero):
        _gauge(anchor_of_cut, oblique)
    # The ordinary branch of that sample has h_z != 0, so the old test refused the
    # solved table too. A table whose fields all have h_z = 0 exactly, the q = 0
    # fields recorded at k_x != 0 (or k_y != 0), passed it, and is refused here.
    # The message gives both coordinates; the one relabelled carries the value.
    zero = re.escape(repr(0.0))
    recorded = {"k_x": (value, zero), "k_y": (zero, value)}
    for name, (x_value, y_value) in recorded.items():
        relabelled = replace(anchor_of_cut, **{name: np.array(k_x)})
        assert np.all(relabelled.magnetic[2] == 0.0)
        named = (
            rf"^anchor must be a sample at q = 0, got anchor\.k_x = {x_value} rad/m "
            rf"and anchor\.k_y = {y_value} rad/m$"
        )
        with pytest.raises(CrystalError, match=named):
            _gauge(anchor_of_cut, relabelled)


def test_gauge_keeps_the_tables_frequency_and_wavevector() -> None:
    # SEP 8 section 6.3 parts 2-4 change signs only: the gauged table records the
    # omega and q of its own samples, not the anchor's, unchanged to the bit.
    branches, anchor = _grid(), _anchor()
    gauged = _gauge(branches, anchor)
    for name in ("omega", "k_x", "k_y"):
        kept, given = getattr(gauged, name), getattr(branches, name)
        assert kept.shape == given.shape == branches.k_z.shape[:-1]
        assert kept.tobytes() == given.tobytes()
        assert not kept.flags.writeable
    assert not np.all(gauged.omega == anchor.omega)  # the test can tell them apart


@pytest.mark.parametrize("value", [0.0, -_OMEGA_REF])
def test_a_table_with_a_non_positive_frequency_is_refused_by_name(
    value: float,
) -> None:
    # A table's omega is a frequency, positive (SEP 8 section 4.0); the sample named.
    branches, anchor = _grid(), _anchor()
    bad = _replace(branches, "omega", (1, 4), value)
    with pytest.raises(
        CrystalError,
        match=r"^branches\.omega must be positive, got .* at sample \(1, 4\)",
    ):
        _gauge(bad, anchor)
    with pytest.raises(CrystalError, match=r"^anchor\.omega must be positive"):
        _gauge(branches, _replace(anchor, "omega", (), value))


@pytest.mark.parametrize("field", ["omega", "k_x", "k_y"])
def test_a_table_whose_coordinates_have_the_wrong_shape_is_refused(field: str) -> None:
    branches, anchor = _grid(), _anchor()
    bad = replace(branches, **{field: getattr(branches, field)[:1]})
    with pytest.raises(
        CrystalError,
        match=rf"^branches\.{field} must have shape \(5, 7\), got \(1, 7\)",
    ):
        _gauge(bad, anchor)


def test_apply_gauge_refuses_malformed_tables() -> None:
    anchor, branches = _anchor(), _grid()
    with pytest.raises(CrystalError, match=r"anchor\.k_z must have shape \(2,\)"):
        _gauge(branches, branches)
    bad = replace(branches, electric=branches.electric[:1])
    with pytest.raises(CrystalError, match=r"branches\.electric must have shape"):
        _gauge(bad, anchor)
    bad = replace(branches, magnetic=branches.magnetic[:1])
    with pytest.raises(CrystalError, match=r"branches\.magnetic must have shape"):
        _gauge(bad, anchor)
    electric = branches.electric.copy()
    electric[3, 4, 0, 1] = np.inf
    bad = replace(branches, electric=electric)
    with pytest.raises(CrystalError, match=r"branches\.electric must be finite"):
        _gauge(bad, anchor)


def test_gauge_keeps_exact_zeros_byte_for_byte() -> None:
    # SEP 8 section 7, V-G1: with exactly zero components (e_z set to 0, which leaves
    # the flux e_x h_y - e_y h_x as it is), random solver signs still give the same
    # bytes: (sigma e) (sigma sign(d)) is e sign(d), the signs of zeros included.
    branches, anchor = _grid(), _anchor()
    electric = branches.electric.copy()
    electric[..., 2, :] = 0.0
    zeroed = replace(branches, electric=electric)
    resigned = _resign(zeroed, _random_signs(branches.k_z.shape[:-1], seed=3))
    assert np.any(np.signbit(resigned.electric[..., 2, :]))
    _assert_identical(_gauge(zeroed, anchor), _gauge(resigned, anchor))


def _replace(
    branches: ForwardBranches,
    field: str,
    index: tuple[int | slice, ...],
    value: float | np.ndarray,
) -> ForwardBranches:
    # A copy of `branches` with one entry (or slice) of one array replaced.
    original = getattr(branches, field)
    array = original.astype(np.result_type(original, value), copy=True)
    array[index] = value
    return replace(branches, **{field: array})


@pytest.mark.parametrize("size", [0.0, 1e-310])
def test_vanishing_field_is_refused_by_name(size: float) -> None:
    # SEP 8 section 6.3 part 4: a zero (or subnormal) field has no cosine; it is
    # refused before any division, so no RuntimeWarning (an error under -W error).
    branches, anchor = _grid(), _anchor()
    vanishing = _replace(branches, "electric", (1, 3, slice(None), 1), size)
    with pytest.raises(
        CrystalError, match=r"branches\.electric's branch 1 at sample \(1, 3\) must not"
    ):
        _gauge(vanishing, anchor)


@pytest.mark.parametrize("field", _FIELDS)
@pytest.mark.parametrize("table", ["branches", "anchor"])
def test_complex_tables_are_refused_by_name(field: str, table: str) -> None:
    # A complex field would compare its real part only and pick a sign silently.
    branches, anchor = _grid(), _anchor()
    given = branches if table == "branches" else anchor
    # Past the dataclass's annotation check, which the test hook enforces and a
    # production caller does not meet.
    complex_table = object.__new__(ForwardBranches)
    for name in _FIELDS:
        value = getattr(given, name) * (1j if name == field else 1.0)
        object.__setattr__(complex_table, name, value)
    pair = (complex_table, anchor) if table == "branches" else (branches, complex_table)
    with pytest.raises(CrystalError, match=rf"{table}\.{field} must be real"):
        _gauge(*pair)


@pytest.mark.parametrize("field", _FIELDS)
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_tables_are_refused_by_name(field: str, value: float) -> None:
    branches, anchor = _grid(), _anchor()
    trailing = {"k_z": (1,), "electric": (0, 1), "magnetic": (0, 1)}
    index = (2, 5, *trailing.get(field, ()))
    bad = _replace(branches, field, index, value)
    with pytest.raises(
        CrystalError,
        match=rf"branches\.{field} must be finite, got .* at index \(2, 5",
    ):
        _gauge(bad, anchor)
    bad_anchor = _replace(anchor, field, index[2:], value)
    with pytest.raises(CrystalError, match=rf"anchor\.{field} must be finite"):
        _gauge(branches, bad_anchor)


def test_fast_first_table_is_refused_by_name() -> None:
    # SEP 8 section 6.3 part 2: branch 0 is the slow one; a table with its roots
    # exchanged at one sample is refused there, and an anchor so too.
    branches, anchor = _grid(), _anchor()
    bad = _replace(branches, "k_z", (4, 0), branches.k_z[4, 0, ::-1])
    with pytest.raises(
        CrystalError, match=r"branches must be slow first.* at sample \(4, 0\)"
    ):
        _gauge(bad, anchor)
    bad_anchor = _replace(anchor, "k_z", (slice(None),), anchor.k_z[::-1])
    with pytest.raises(CrystalError, match=r"anchor must be slow first.* \(\)"):
        _gauge(branches, bad_anchor)


def test_inconsistent_field_pair_is_refused_by_name() -> None:
    # h_j reversed without e_j reverses the axial flux: refused rather than signed by
    # e_j alone, which would carry the backward h_j into the gauged table.
    branches, anchor = _grid(), _anchor()
    bad = _replace(
        branches, "magnetic", (3, 6, slice(None), 0), -branches.magnetic[3, 6, :, 0]
    )
    with pytest.raises(
        CrystalError,
        match=r"branches branch 0 at sample \(3, 6\) must carry a positive",
    ):
        _gauge(bad, anchor)
    bad_anchor = _replace(anchor, "magnetic", (slice(None), 1), -anchor.magnetic[:, 1])
    with pytest.raises(
        CrystalError, match=r"anchor branch 1 at sample \(\) must carry"
    ):
        _gauge(branches, bad_anchor)


def test_gauge_returns_read_only_arrays_for_a_hand_built_table() -> None:
    # A table built by hand from writeable arrays: every array of the result is
    # read-only and the caller's own arrays are neither frozen nor shared with it.
    anchor = _anchor()
    given = ForwardBranches(*(getattr(anchor, name).copy() for name in _FIELDS))
    gauged = _gauge(given, anchor)
    for name in _FIELDS:
        kept, mine = getattr(gauged, name), getattr(given, name)
        assert not kept.flags.writeable
        assert mine.flags.writeable
        assert not np.shares_memory(kept, mine)
    for name in ("k_z", "omega", "k_x", "k_y"):
        assert getattr(gauged, name).tobytes() == getattr(given, name).tobytes()


_CUTOFF_FRACTION = 1.2
"""Test value: SEP 8 Appendix E sets none. In units of omega / c; with ``n`` about 1.6
it puts the cutoff near ``|k_x| = 1.1 omega_ref / c``, inside the scan below."""


def _masked() -> MaskedBranches:
    # Two frequencies by nine k_x from -0.6 to 1.8 omega_ref / c: admitted up to 0.9
    # (1.2 at 800 nm), below the cutoff up to 1.5 and evanescent at 1.8. The scan
    # stops short of the optic axis near k_x = -1 omega_ref / c, where the branches'
    # fields turn and the sign bound would refuse an admitted sample.
    omega = 2.0 * np.pi * C / np.array([750e-9, 800e-9])
    k_x = np.linspace(-0.6, 1.8, 9) * _K0
    omega_grid, k_x_grid = np.meshgrid(omega, k_x, indexing="ij")
    return masked_branches(
        _MEDIUM.permittivity_lab(omega_grid, _ORIENTATION),
        omega_grid,
        k_x_grid,
        np.zeros_like(k_x_grid),
        separation_margin=_SEPARATION_MARGIN,
        cutoff_fraction=_CUTOFF_FRACTION,
    )


def _gauge_on(
    branches: ForwardBranches, anchor: ForwardBranches, admitted: np.ndarray | None
) -> ForwardBranches:
    return apply_gauge(
        branches,
        anchor,
        anchor_tolerance=_ANCHOR_TOLERANCE,
        sign_bound=_SIGN_BOUND,
        admitted=admitted,
    )


def test_gauge_skips_samples_off_the_mask() -> None:
    # SEP 8 section 6.3 part 4 on the sample mask of section 4.5: the samples off it
    # (zero fields) are neither checked nor signed, and the admitted ones are gauged
    # exactly as they would be alone.
    masked, anchor = _masked(), _anchor()
    table, admitted = masked.branches, masked.admitted
    assert set(masked.reason[~admitted].tolist()) == {
        BRANCH_EVANESCENT,
        BRANCH_BELOW_CUTOFF,
    }
    gauged = _gauge_on(table, anchor, admitted)
    alone = _gauge(
        ForwardBranches(*(getattr(table, name)[admitted] for name in _FIELDS)), anchor
    )
    for name in _FIELDS:
        result, given = getattr(gauged, name), getattr(table, name)
        assert result.shape == given.shape
        # Bit for bit on the mask, and off it unchanged, signed zeros included.
        assert result[admitted].tobytes() == getattr(alone, name).tobytes()
        assert result[~admitted].tobytes() == given[~admitted].tobytes()
        assert not result.flags.writeable
    for name in ("k_z", "electric", "magnetic"):
        assert np.all(getattr(gauged, name)[~admitted] == 0.0)
    # The rule did something on the mask: some column was reversed.
    assert not np.array_equal(gauged.electric, table.electric)
    # Without the mask the zero fields are refused, the first by name.
    with pytest.raises(
        CrystalError,
        match=r"^branches\.electric's branch 0 at sample \(0, 6\) must not vanish",
    ):
        _gauge(table, anchor)


def _off_at(shape: tuple[int, ...], index: tuple[int, ...]) -> np.ndarray:
    # A mask admitting every sample but one.
    admitted = np.ones(shape, dtype=bool)
    admitted[index] = False
    return admitted


def _assert_skipped(
    faulty: ForwardBranches, sound: ForwardBranches, admitted: np.ndarray
) -> None:
    # The sample off the mask comes back as given; the others as the sound table's.
    anchor = _anchor()
    gauged = _gauge_on(faulty, anchor, admitted)
    reference = _gauge(sound, anchor)
    for name in _FIELDS:
        result = getattr(gauged, name)
        assert result[~admitted].tobytes() == getattr(faulty, name)[~admitted].tobytes()
        assert (
            result[admitted].tobytes() == getattr(reference, name)[admitted].tobytes()
        )


def test_gauge_does_not_judge_the_sign_bound_off_the_mask() -> None:
    # SEP 8 section 6.3 part 4: the branches swapped at sample (1, 2), as where the
    # roots cross, are refused on the mask (test_ambiguous_sign_is_refused_by_name)
    # and returned unchanged off it.
    branches, anchor = _grid(), _anchor()
    electric, magnetic = branches.electric.copy(), branches.magnetic.copy()
    electric[1, 2], magnetic[1, 2] = _swapped(anchor)
    swapped = replace(branches, electric=electric, magnetic=magnetic)
    with pytest.raises(CrystalError, match=r"^branch 0 at sample \(1, 2\) must have"):
        _gauge_on(swapped, anchor, np.ones((5, 7), dtype=bool))
    _assert_skipped(swapped, branches, _off_at((5, 7), (1, 2)))


@pytest.mark.parametrize(
    ("field", "trailing", "fault", "refusal"),
    [
        ("omega", (), lambda value: 0.0, r"branches\.omega must be positive"),
        ("k_z", (), lambda value: value[::-1], "branches must be slow first"),
        ("electric", (slice(None), 1), lambda value: 0.0, "must not vanish"),
        ("magnetic", (slice(None), 0), lambda value: -value, "positive axial flux"),
    ],
    ids=["omega", "fast_first", "vanishing", "backward"],
)
def test_gauge_does_not_check_a_sample_off_the_mask(
    field: str,
    trailing: tuple[slice | int, ...],
    fault: Callable[[np.ndarray], np.ndarray | float],
    refusal: str,
) -> None:
    # SEP 8 section 4.5: a sample off the mask is exempt from every check of the
    # table after its shape, type and finiteness, which hold for the whole call.
    branches = _grid()
    index = (3, 1, *trailing)
    faulty = _replace(branches, field, index, fault(getattr(branches, field)[index]))
    with pytest.raises(
        CrystalError, match=rf"{refusal}.* \(3, 1\)|\(3, 1\).*{refusal}"
    ):
        _gauge(faulty, _anchor())
    _assert_skipped(faulty, branches, _off_at((5, 7), (3, 1)))


def test_gauge_off_the_mask_still_refuses_a_non_finite_table() -> None:
    # Never NaN or Inf: finiteness is checked on the whole table, the mask aside.
    branches = _grid()
    bad = _replace(branches, "electric", (3, 1, 0, 0), np.nan)
    with pytest.raises(CrystalError, match=r"^branches\.electric must be finite"):
        _gauge_on(bad, _anchor(), _off_at((5, 7), (3, 1)))


_NOT_BOOL = "^admitted must be a numpy array of dtype bool, got "


@pytest.mark.parametrize(
    ("admitted", "match"),
    [
        (
            np.ones((1, 7), dtype=bool),
            r"^admitted must have shape \(5, 7\), got \(1, 7\)$",
        ),
        (np.ones((5, 7), dtype=np.int64), f"{_NOT_BOOL}ndarray of dtype int64$"),
        (np.ones((5, 7)), f"{_NOT_BOOL}ndarray of dtype float64$"),
        ([[True] * 7] * 5, f"{_NOT_BOOL}list$"),
        (True, f"{_NOT_BOOL}bool$"),
    ],
    ids=["shape", "int", "float", "list", "scalar"],
)
def test_gauge_refuses_a_mask_of_the_wrong_shape_or_type(
    admitted: object, match: str
) -> None:
    # The mask selects samples of the table's leading shape, as masked_branches gives
    # it; anything else would select silently by broadcasting or truthiness.
    with pytest.raises(CrystalError, match=match):
        unchecked(apply_gauge)(
            _grid(),
            _anchor(),
            anchor_tolerance=_ANCHOR_TOLERANCE,
            sign_bound=_SIGN_BOUND,
            admitted=admitted,
        )


@pytest.mark.parametrize("shape", [(), (4,)], ids=["zero_dimensional", "batch"])
def test_gauge_with_no_admitted_sample_returns_the_table(
    shape: tuple[int, ...],
) -> None:
    # SEP 8 section 4.5 (off the mask there is no field) carried through the gauge:
    # every sample evanescent (|q| beyond every index), so no sample is checked or
    # signed and no warning is raised (warnings are errors here); the anchor is
    # still checked and signed.
    omega = np.full(shape, _OMEGA_REF)
    k_x = np.full(shape, 3.0 * _K0)
    masked = masked_branches(
        _MEDIUM.permittivity_lab(omega, _ORIENTATION),
        omega,
        k_x,
        np.zeros_like(k_x),
        separation_margin=_SEPARATION_MARGIN,
        cutoff_fraction=_CUTOFF_FRACTION,
    )
    assert not np.any(masked.admitted)
    gauged = _gauge_on(masked.branches, _anchor(), masked.admitted)
    _assert_identical(gauged, masked.branches)
    for name in _FIELDS:
        assert not getattr(gauged, name).flags.writeable
    off_q_zero = replace(_anchor(), k_x=np.array(_K0))
    with pytest.raises(CrystalError, match=r"^anchor must be a sample at q = 0"):
        _gauge_on(masked.branches, off_q_zero, masked.admitted)
