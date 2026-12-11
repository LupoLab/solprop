# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Branch labels that follow the polarisation (SEP 8 sections 5.4 and 6.3 part 2).

``label_rule`` names the direction against which the two forward branches are told
apart (a uniaxial crystal's optic axis, or the normal of a biaxial crystal's principal
plane), and ``root_of_label`` returns the root index of a labelled branch at every
sample. The tests check the labelled roots against the closed-form indices of each
polarisation, which do not pass through the labels: ``n_o`` and the extraordinary
``n(theta)`` of a uniaxial crystal, and the normal axis's index and the ellipse of the
two in-plane indices in a principal plane of a biaxial one.

Tolerances of class R (``docs/dev/testing.md`` section 3): a root is compared with its
closed form at ``_EIGEN_ROUNDING`` times the eigenproblem's condition number, the bound
the branch tests use (``test_crystal_branches.py``, module docstring). The labels
themselves are integers, compared exactly.
"""

import re
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from bounds import assert_within, gamma
from builders import biaxial_medium, constant_index, scaled_berreman, uniaxial_medium
from runtime_types import unchecked
from solprop.constants import C
from solprop.crystal import (
    CrystalMedium,
    CrystalOrientation,
    ForwardBranches,
    LabelRule,
    forward_branches,
    label_rule,
    masked_branches,
    root_of_label,
)
from solprop.exceptions import CrystalError

_OMEGA = 2.0 * np.pi * C / 800e-9
"""800 nm, inside every test model's range, rad/s."""
_K0 = _OMEGA / C

# A test value: SEP 8 Appendix E sets no separation margin. Every sample here is
# separated from its backward pair by more than 0.5 omega / c.
_SEPARATION_MARGIN = 1e-3

# As in test_crystal_branches.py: 64 eps covers LAPACK's backward error on a 4 x 4
# matrix with its p(n) of order ten and the solver's and a test's few tens of
# roundings; it multiplies the condition number of the scaled eigenproblem.
_EIGEN_ROUNDING = gamma(64)

# Principal indices of the biaxial tests, all three distinct by 0.1. With the normal
# axis's index between the two in-plane ones, the principal plane holds the optic
# axes, at sin^2(theta) = (1/n_a^2 - 1/n_normal^2) / (1/n_a^2 - 1/n_3^2) from axis 3
# (n_a the other in-plane index): theta = 0.832 rad for both triples below.
_NORMAL_AXIS_2 = (1.5, 1.6, 1.7)
_NORMAL_AXIS_1 = (1.6, 1.5, 1.7)


def _solve(medium: CrystalMedium, orientation, k_x=0.0, k_y=0.0) -> ForwardBranches:
    return forward_branches(
        medium.permittivity_lab(np.array(_OMEGA), orientation),
        np.array(_OMEGA),
        np.array(k_x),
        np.array(k_y),
        separation_margin=_SEPARATION_MARGIN,
    )


def _bound(medium: CrystalMedium, orientation, k_x=0.0, k_y=0.0) -> float:
    """Return the solver's rounding bound on its roots, relative to their norm."""
    permittivity = medium.permittivity_lab(np.array(_OMEGA), orientation)
    scaled, _ = scaled_berreman(permittivity, _OMEGA, k_x, k_y)
    _, vectors = np.linalg.eig(scaled)
    conditioning = np.linalg.cond(vectors) * np.linalg.norm(scaled, 2) / _K0
    return _EIGEN_ROUNDING * float(conditioning)


def _labelled_roots(rule, table, first, second) -> tuple[int, np.ndarray]:
    """Return the index of label `first` and the roots of `first` and `second`."""
    index = int(root_of_label(rule, table.electric, first))
    other = int(root_of_label(rule, table.electric, second))
    assert {index, other} == {0, 1}
    return index, np.array([table.k_z[index], table.k_z[other]])


def _assert_principal_direction(rule, medium, orientation, n: float) -> None:
    """Assert the rule's direction is the lab permittivity's eigenvector of n^2."""
    # Independent of how the rule reads the rotation: the principal axis of index n
    # is the eigenvector of the laboratory tensor with eigenvalue n^2. The eigenvalues
    # here are 0.1 or more apart, so the eigenvector is good to a few tens of eps.
    values, vectors = np.linalg.eigh(
        medium.permittivity_lab(np.array(_OMEGA), orientation)
    )
    axis = vectors[:, np.argmin(np.abs(values - n**2))]
    assert abs(float(rule.direction @ axis)) == pytest.approx(1.0, abs=gamma(64))


def _ellipse(n_a: float, n_3: float, theta: float) -> float:
    """Return the index of the wave whose D lies in the plane of axes a and 3."""
    # The wave normal is at theta from axis 3, so D (normal to it, in the plane) is
    # at theta from axis a: 1/n^2 = D . eps^-1 . D.
    return (np.cos(theta) ** 2 / n_a**2 + np.sin(theta) ** 2 / n_3**2) ** -0.5


@pytest.mark.parametrize(
    ("n_o", "n_e", "expected_index"),
    [(1.66, 1.55, 0), (1.55, 1.66, 1)],
    ids=["negative", "positive"],
)
def test_ordinary_root_is_the_ordinary_index_in_a_uniaxial_crystal(
    n_o, n_e, expected_index
):
    # SEP 8 section 5.4, Labels; section 6.3 part 2. At q = 0 the ordinary root is
    # n_o omega / c and the extraordinary n(theta) omega / c; the ordinary wave is
    # the slow one (index 0) in a negative crystal and the fast one in a positive.
    medium = uniaxial_medium(n_o, n_e)
    orientation = CrystalOrientation.from_wave_normal(0.6, 0.0)
    rule = label_rule(medium, orientation)
    assert rule.family == "uniaxial"
    _assert_principal_direction(rule, medium, orientation, n_e)
    assert rule.labels == ("ordinary", "extraordinary")
    table = _solve(medium, orientation)
    index, roots = _labelled_roots(rule, table, "ordinary", "extraordinary")
    assert index == expected_index
    expected = np.array([n_o, _ellipse(n_o, n_e, 0.6)]) * _K0
    assert_within(roots, expected, _bound(medium, orientation), what="labelled roots")


@pytest.mark.parametrize(
    ("angles", "q"),
    [((0.6, 0.4, 0.2), (0.3, -0.2)), ((1.1, 2.0, 4.0), (-0.1, 0.45))],
)
@pytest.mark.parametrize(("n_o", "n_e"), [(1.66, 1.55), (1.55, 1.66)])
def test_ordinary_root_at_oblique_incidence(angles, q, n_o, n_e):
    # SEP 8 section 5.4, Labels: the ordinary wave's index is n_o in every direction,
    # so at transverse wavevector q its root is sqrt(n_o^2 omega^2 / c^2 - |q|^2).
    medium = uniaxial_medium(n_o, n_e)
    orientation = CrystalOrientation.from_wave_normal(*angles)
    k_x, k_y = q[0] * _K0, q[1] * _K0
    table = _solve(medium, orientation, k_x, k_y)
    rule = label_rule(medium, orientation)
    index = int(root_of_label(rule, table.electric, "ordinary"))
    expected = np.sqrt(n_o**2 * _K0**2 - k_x**2 - k_y**2)
    assert_within(
        table.k_z[index],
        expected,
        _bound(medium, orientation, k_x, k_y),
        what="ordinary root",
    )


@pytest.mark.parametrize(
    ("indices", "phi", "normal_axis"),
    [(_NORMAL_AXIS_2, 0.0, 2), (_NORMAL_AXIS_1, np.pi / 2, 1)],
    ids=["phi=0", "phi=pi/2"],
)
def test_out_of_plane_root_is_the_normal_axis_index_in_a_principal_plane(
    indices, phi, normal_axis
):
    # SEP 8 section 5.4, Labels; finding F11. In a principal plane the out-of-plane
    # wave (E along the plane's normal axis) has that axis's index, and the in-plane
    # wave the ellipse of the other two. The optic axis is at theta = 0.832 rad; on
    # either side of it the two swap root order, and the labels follow the
    # polarisation across it. from_wave_normal at phi = pi/2 leaves axis 1 a lab z
    # component of 6e-17 sin(theta), which the rule takes as zero.
    n_normal = indices[normal_axis - 1]
    n_a = indices[2 - normal_axis]  # the other in-plane axis: 1 for 2, 2 for 1
    medium = biaxial_medium(*indices)
    out_of_plane_index = {}
    for theta in (0.5, 1.2):
        orientation = CrystalOrientation.from_wave_normal(theta, phi)
        rule = label_rule(medium, orientation)
        assert rule.family == "principal_plane"
        assert rule.labels == ("in_plane", "out_of_plane")
        _assert_principal_direction(rule, medium, orientation, n_normal)
        table = _solve(medium, orientation)
        index, roots = _labelled_roots(rule, table, "out_of_plane", "in_plane")
        out_of_plane_index[theta] = index
        expected = np.array([n_normal, _ellipse(n_a, indices[2], theta)]) * _K0
        assert_within(
            roots, expected, _bound(medium, orientation), what=f"theta = {theta}"
        )
    # Slow first: below the optic axis the normal axis's index is the larger.
    assert out_of_plane_index == {0.5: 0, 1.2: 1}


@pytest.mark.parametrize(
    ("indices", "phi", "normal_axis"),
    [(_NORMAL_AXIS_2, 0.0, 2), (_NORMAL_AXIS_1, np.pi / 2, 1)],
    ids=["phi=0", "phi=pi/2"],
)
@pytest.mark.parametrize("k_x", [0.3, -0.4])
def test_out_of_plane_root_at_oblique_incidence_in_the_plane(
    indices, phi, normal_axis, k_x
):
    # SEP 8 section 5.4, Labels. At psi = 0 the lab x axis lies in the principal
    # plane, so a wavevector (k_x, 0, k_z) stays in it and the out-of-plane wave keeps
    # the normal axis's index: k_z = sqrt(n^2 omega^2 / c^2 - k_x^2).
    medium = biaxial_medium(*indices)
    orientation = CrystalOrientation.from_wave_normal(0.5, phi)
    k_x *= _K0
    table = _solve(medium, orientation, k_x)
    rule = label_rule(medium, orientation)
    index = int(root_of_label(rule, table.electric, "out_of_plane"))
    expected = np.sqrt(indices[normal_axis - 1] ** 2 * _K0**2 - k_x**2)
    assert_within(
        table.k_z[index],
        expected,
        _bound(medium, orientation, k_x),
        what="out-of-plane root",
    )


@pytest.mark.parametrize(
    ("medium", "theta", "label", "n"),
    [
        (uniaxial_medium(1.66, 1.55), 0.6, "ordinary", 1.66),
        (uniaxial_medium(1.66, 1.55), 0.6, "extraordinary", _ellipse(1.66, 1.55, 0.6)),
        (biaxial_medium(*_NORMAL_AXIS_2), 1.2, "out_of_plane", 1.6),
        (biaxial_medium(*_NORMAL_AXIS_2), 1.2, "in_plane", _ellipse(1.5, 1.7, 1.2)),
    ],
)
def test_labels_do_not_depend_on_the_roll_angle(medium, theta, label, n):
    # SEP 8 section 5.4, Labels: the roll psi turns the lab x and y axes about the
    # wave normal, which changes the eigensolver's fields but not the polarisations,
    # so a label names the same root at every psi. At q = 0 that root is n omega / c.
    psi = np.linspace(0.0, 2.0 * np.pi, 13)
    roots = []
    bounds = []
    for angle in psi:
        orientation = CrystalOrientation.from_wave_normal(theta, 0.0, angle)
        table = _solve(medium, orientation)
        rule = label_rule(medium, orientation)
        roots.append(table.k_z[int(root_of_label(rule, table.electric, label))])
        bounds.append(_bound(medium, orientation))
    assert_within(np.array(roots), np.full(psi.size, n * _K0), max(bounds), what=label)


def test_root_of_label_follows_the_batch_shape():
    # SEP 8 section 5.4, Labels: the index is decided at each sample. A batch of
    # (2, 2) samples across the optic axis of the 1-3 plane, at q = 0 and in the
    # plane, gives the out-of-plane index of each sample's own side.
    medium = biaxial_medium(*_NORMAL_AXIS_2)
    orientation = CrystalOrientation.from_wave_normal(0.5, 0.0)
    rule = label_rule(medium, orientation)
    electric = np.stack(
        [
            _solve(medium, CrystalOrientation.from_wave_normal(theta, 0.0)).electric
            for theta in (0.5, 1.2, 0.3, 1.4)
        ]
    ).reshape(2, 2, 3, 2)
    index = root_of_label(rule, electric, "out_of_plane")
    assert index.shape == (2, 2)
    assert np.issubdtype(index.dtype, np.integer)
    np.testing.assert_array_equal(index, [[0, 1], [0, 1]])
    np.testing.assert_array_equal(root_of_label(rule, electric, "in_plane"), 1 - index)


def test_root_of_label_compares_unit_fields_and_ignores_their_signs():
    # SEP 8 section 5.4, Labels: the projection is of the unit field e_j / |e_j|, so a
    # long column nearly normal to the direction keeps the first label against a
    # short one at 63 degrees to it, whose raw projection is twenty times smaller; and
    # a column's sign (the eigensolver's or a gauge's) changes nothing.
    rule = LabelRule(
        family="uniaxial",
        direction=np.array([0.0, 0.0, 1.0]),
        labels=("ordinary", "extraordinary"),
    )
    long_column = np.array([10.0, 0.0, 1.0])  # |cos| = 0.0995, raw projection 1
    short_column = np.array([0.0, 0.1, 0.05])  # |cos| = 0.447, raw projection 0.05
    for signs in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
        electric = np.stack([signs[0] * long_column, signs[1] * short_column], axis=-1)
        assert int(root_of_label(rule, electric, "ordinary")) == 0
        swapped = electric[:, ::-1]
        assert int(root_of_label(rule, swapped, "ordinary")) == 1


def test_vanishing_columns_leave_the_first_label_on_branch_0():
    # The documented choice for a masked table: off the mask both columns are zero,
    # which decides nothing, so the first label takes index 0 and the second index
    # 1, without a division by zero.
    medium = uniaxial_medium(1.66, 1.55)
    orientation = CrystalOrientation.from_wave_normal(0.6, 0.0)
    masked = masked_branches(
        medium.permittivity_lab(np.full(2, _OMEGA), orientation),
        np.full(2, _OMEGA),
        np.array([0.0, 2.0 * _K0]),  # the second sample is evanescent
        np.zeros(2),
        separation_margin=_SEPARATION_MARGIN,
        cutoff_fraction=0.01,  # a test value; Appendix E sets none
    )
    np.testing.assert_array_equal(masked.admitted, [True, False])
    rule = label_rule(medium, orientation)
    electric = masked.branches.electric
    np.testing.assert_array_equal(root_of_label(rule, electric, "ordinary"), [0, 0])
    np.testing.assert_array_equal(
        root_of_label(rule, electric, "extraordinary"), [1, 1]
    )


def test_label_rule_is_frozen_with_a_read_only_unit_direction():
    rule = label_rule(
        uniaxial_medium(1.66, 1.55), CrystalOrientation.from_wave_normal(0.6, 0.3, 0.1)
    )
    assert not rule.direction.flags.writeable
    # Unit to the rounding of a 3-vector's norm: a few eps.
    assert float(np.linalg.norm(rule.direction)) == pytest.approx(1.0, abs=gamma(4))
    with pytest.raises(FrozenInstanceError):
        rule.family = "principal_plane"  # pyright: ignore[reportAttributeAccessIssue]


def test_wave_normal_along_a_principal_axis_takes_the_named_normal():
    # SEP 8 section 5.4, Labels. Along principal axis 3 two axes are normal to lab z
    # and either plane is principal; the caller names its normal. With normal axis 2
    # the out-of-plane wave has n_2 and the in-plane one n_1; with normal axis 1 the
    # other way round.
    indices = _NORMAL_AXIS_2
    medium = biaxial_medium(*indices)
    orientation = CrystalOrientation.from_wave_normal(0.0, 0.0)
    table = _solve(medium, orientation)
    for normal_axis, other_axis in ((2, 1), (1, 2)):
        rule = label_rule(medium, orientation, plane_normal_axis=normal_axis)
        _, roots = _labelled_roots(rule, table, "out_of_plane", "in_plane")
        expected = np.array([indices[normal_axis - 1], indices[other_axis - 1]]) * _K0
        assert_within(
            roots, expected, _bound(medium, orientation), what=f"normal {normal_axis}"
        )


_ONE_INDEX = constant_index(1.5)
"""One model object for all three axes makes an isotropic medium."""


@pytest.mark.parametrize(
    ("medium", "angles", "plane_normal_axis", "message"),
    [
        (
            CrystalMedium(
                permittivity=(_ONE_INDEX, _ONE_INDEX, _ONE_INDEX),
                chi2=np.zeros((3, 6)),
                form="d",
                source="a test tensor",
                symmetry_tolerance=0.0,
            ),
            (0.6, 0.0),
            None,
            "optic_class must be 'uniaxial' or 'biaxial', got 'isotropic'",
        ),
        (biaxial_medium(*_NORMAL_AXIS_2), (0.5, 0.3), None, "off a principal plane"),
        # The tolerance is 1e-12: phi = 1e-11 puts axis 2 at 5e-12 from normal to z.
        (biaxial_medium(*_NORMAL_AXIS_2), (0.5, 1e-11), None, "off a principal plane"),
        (
            biaxial_medium(*_NORMAL_AXIS_2),
            (0.0, 0.0),
            None,
            "principal axes 1 and 2 are both normal to the laboratory z axis",
        ),
        (
            biaxial_medium(*_NORMAL_AXIS_2),
            (0.5, 0.0),
            1,
            "plane_normal_axis 1 must be normal to the laboratory z axis",
        ),
        (
            biaxial_medium(*_NORMAL_AXIS_2),
            (0.0, 0.0),
            3,
            "plane_normal_axis 3 must be normal to the laboratory z axis",
        ),
        (
            uniaxial_medium(1.66, 1.55),
            (0.6, 0.0),
            2,
            "plane_normal_axis must be None for a uniaxial medium, got 2",
        ),
    ],
    ids=[
        "isotropic",
        "phi=0.3",
        "phi=1e-11",
        "along axis 3",
        "named axis oblique",
        "named axis along z",
        "uniaxial with axis",
    ],
)
def test_label_rule_refusals(medium, angles, plane_normal_axis, message):
    # SEP 8 section 5.4, Labels: polarisation-following labels exist for a uniaxial
    # crystal and for a principal plane of a biaxial one; everything else is refused
    # by name.
    orientation = CrystalOrientation.from_wave_normal(*angles)
    with pytest.raises(CrystalError, match=re.escape(message)):
        label_rule(medium, orientation, plane_normal_axis=plane_normal_axis)


def test_label_rule_accepts_a_plane_just_inside_the_tolerance():
    # phi = 1e-13 puts axis 2 at 5e-14 from normal to z, inside 1e-12.
    rule = label_rule(
        biaxial_medium(*_NORMAL_AXIS_2), CrystalOrientation.from_wave_normal(0.5, 1e-13)
    )
    assert rule.family == "principal_plane"


@pytest.mark.parametrize("plane_normal_axis", [0, 4, -1, True, 2.0, "2"])
def test_label_rule_refuses_a_plane_normal_axis_that_is_not_1_2_or_3(
    plane_normal_axis,
):
    orientation = CrystalOrientation.from_wave_normal(0.0, 0.0)
    with pytest.raises(CrystalError, match="plane_normal_axis must be 1, 2 or 3"):
        unchecked(label_rule)(
            biaxial_medium(*_NORMAL_AXIS_2),
            orientation,
            plane_normal_axis=plane_normal_axis,
        )


def test_label_rule_takes_a_numpy_integer_axis():
    # An axis number from NumPy (np.arange, an index array) names the axis as an int
    # does; the annotation check of the test session is bypassed as a user has none.
    medium = biaxial_medium(*_NORMAL_AXIS_2)
    orientation = CrystalOrientation.from_wave_normal(0.0, 0.0)
    rule = unchecked(label_rule)(medium, orientation, plane_normal_axis=np.int64(2))
    expected = label_rule(medium, orientation, plane_normal_axis=2)
    np.testing.assert_array_equal(rule.direction, expected.direction)


def _uniaxial_rule_and_fields() -> tuple[LabelRule, np.ndarray]:
    medium = uniaxial_medium(1.66, 1.55)
    orientation = CrystalOrientation.from_wave_normal(0.6, 0.0)
    return label_rule(medium, orientation), _solve(medium, orientation).electric


@pytest.mark.parametrize(
    ("label", "message"),
    [
        (
            "in_plane",
            "label must be 'ordinary' or 'extraordinary' for a uniaxial rule, got "
            "'in_plane'",
        ),
        ("fast", "label must be 'ordinary' or 'extraordinary' for a uniaxial rule"),
        (0, "label must be 'ordinary' or 'extraordinary' for a uniaxial rule, got 0"),
    ],
)
def test_root_of_label_refuses_a_label_outside_the_rule(label, message):
    # SEP 8 section 5.4: a label of the other family names no branch of this rule.
    rule, electric = _uniaxial_rule_and_fields()
    with pytest.raises(CrystalError, match=re.escape(message)):
        unchecked(root_of_label)(rule, electric, label)


def test_root_of_label_refuses_an_ordinary_label_in_a_principal_plane():
    medium = biaxial_medium(*_NORMAL_AXIS_2)
    orientation = CrystalOrientation.from_wave_normal(0.5, 0.0)
    rule = label_rule(medium, orientation)
    with pytest.raises(
        CrystalError, match="for a principal_plane rule, got 'ordinary'"
    ):
        root_of_label(rule, _solve(medium, orientation).electric, "ordinary")


@pytest.mark.parametrize(
    ("electric", "message"),
    [
        (np.zeros((3, 3)), "electric must have shape (..., 3, 2), got (3, 3)"),
        (np.zeros(3), "electric must have shape (..., 3, 2), got (3,)"),
        (np.full((3, 2), np.nan), "electric must be finite"),
        (np.zeros((3, 2), dtype=complex), "electric must be real"),
    ],
)
def test_root_of_label_refuses_a_malformed_field_map(electric, message):
    rule, _ = _uniaxial_rule_and_fields()
    with pytest.raises(CrystalError, match=re.escape(message)):
        unchecked(root_of_label)(rule, electric, "ordinary")


def test_label_rule_constructor_refuses_inconsistent_fields():
    # A rule built by hand is held to what label_rule returns: a known family, its
    # own pair of labels in order and a finite unit direction.
    direction = np.array([0.0, 0.0, 1.0])
    good = LabelRule(
        family="uniaxial", direction=direction, labels=("ordinary", "extraordinary")
    )
    assert good.direction is not direction
    # The test session's annotation check would refuse the family before the
    # constructor's own check runs; a user's session has none, so it is called past it.
    rule = object.__new__(LabelRule)
    with pytest.raises(CrystalError, match="family must be"):
        unchecked(LabelRule.__init__)(
            rule,
            family="biaxial",
            direction=direction,
            labels=("in_plane", "out_of_plane"),
        )
    with pytest.raises(
        CrystalError,
        match=re.escape(
            "labels must be ('in_plane', 'out_of_plane') for the principal_plane "
            "family, got ('ordinary', 'extraordinary')"
        ),
    ):
        LabelRule(
            family="principal_plane",
            direction=direction,
            labels=("ordinary", "extraordinary"),
        )
    with pytest.raises(CrystalError, match="direction must be a unit vector"):
        LabelRule(
            family="uniaxial",
            direction=2.0 * direction,
            labels=("ordinary", "extraordinary"),
        )
    with pytest.raises(CrystalError, match="direction must be finite"):
        LabelRule(
            family="uniaxial",
            direction=np.array([np.nan, 0.0, 1.0]),
            labels=("ordinary", "extraordinary"),
        )
