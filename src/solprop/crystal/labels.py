# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Branch labels that follow the polarisation (SEP 8 sections 5.4 and 6.3 part 2).

The forward branches are indexed by root order, slow first (section 6.3 part 2). In a
principal plane of a biaxial crystal the two swap polarisation at an optic axis, so one
index names different waves on either side. The labels here name a wave by its
polarisation instead, from the projection of its electric field ``e_j`` on one
direction:

- in a uniaxial crystal the direction is the optic axis, principal axis 3; the
  ``"ordinary"`` wave's ``e`` is normal to it and the ``"extraordinary"`` wave's is not;
- in a principal plane of a biaxial crystal (one containing the laboratory ``z`` axis,
  the wave normal at ``q = 0``) the direction is the plane's normal, the principal axis
  normal to ``z``; the ``"in_plane"`` wave's ``e`` is normal to it and the
  ``"out_of_plane"`` wave's lies along it.

:func:`label_rule` fixes the direction once for a medium and orientation, as a
:class:`LabelRule`; :func:`root_of_label` returns the root index of a labelled branch
at every sample of a branch table. Elsewhere in a biaxial crystal no polarisation is
fixed by the crystal's symmetry, and the labels are refused. A principal-plane label
at a wave vector out of the plane names the nearer polarisation, which means
something only away from an optic axis (:func:`root_of_label`, Notes).

The rotation ``R`` of :class:`~solprop.crystal.medium.CrystalOrientation` maps
principal components to laboratory ones, ``v_lab = R v_principal``, as
:meth:`~solprop.crystal.medium.CrystalMedium.permittivity_lab`'s ``R diag(eps) R^T``
shows: column ``a - 1`` of ``R`` is principal axis ``a`` in the laboratory frame, and
its ``z`` component is ``R[2, a - 1]``.
"""

import math
import numbers
from dataclasses import dataclass
from typing import Literal

import numpy as np
from jaxtyping import Float, Int

from solprop._validation import choice, first_non_finite, real_array, real_finite
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.exceptions import CrystalError, PlaneNormalRequiredError

__all__ = ["BranchLabel", "LabelRule", "label_rule", "root_of_label"]

type BranchLabel = Literal["ordinary", "extraordinary", "in_plane", "out_of_plane"]
"""The name of a forward branch by its polarisation (SEP 8 section 5.4).

``"ordinary"`` and ``"extraordinary"`` in a uniaxial crystal, ``"in_plane"`` and
``"out_of_plane"`` in a principal plane of a biaxial one.
"""

_FAMILY_LABELS: dict[str, tuple[BranchLabel, BranchLabel]] = {
    "uniaxial": ("ordinary", "extraordinary"),
    "principal_plane": ("in_plane", "out_of_plane"),
}
"""Each family's labels, first the one whose ``e`` is normal to the direction."""

_NORMAL_TOLERANCE = 1e-12
"""Largest ``|z component|`` of a unit principal axis taken as normal to lab ``z``.

A rounding constant, not a physical threshold: ``from_wave_normal`` at ``phi = pi/2``
leaves principal axis 1 a ``z`` component of ``cos(pi/2) sin(theta)``, about 6e-17,
and an orientation built from a few rotations carries a few tens of units of
rounding. A plane tilted by more than 1e-12 rad is a different plane.
"""

_UNIT_TOLERANCE = 1e-12
"""Largest ``| |direction| - 1 |`` accepted as a unit vector.

As a rotation's orthogonality tolerance in :mod:`~solprop.crystal.medium`: a column
of an accepted rotation has unit norm to it.
"""


@dataclass(frozen=True, eq=False)
class LabelRule:
    """The direction that tells the two forward branches apart by polarisation.

    Of the two branches at a sample, the one whose unit electric field
    ``e_j / |e_j|`` has the smaller ``|projection|`` on `direction` takes
    ``labels[0]``, and the other ``labels[1]`` (SEP 8 section 5.4). Build one with
    :func:`label_rule`. Two rules compare by identity, as the direction is an array.

    Attributes
    ----------
    family : {"uniaxial", "principal_plane"}
        Whether the rule names the branches of a uniaxial crystal or of a principal
        plane of a biaxial one.
    direction : numpy.ndarray
        A unit vector in the laboratory frame, dimensionless, shape (3,), read-only:
        the optic axis (uniaxial) or the normal of the principal plane. Its sign is
        immaterial.
    labels : tuple of str
        ``("ordinary", "extraordinary")`` for the uniaxial family and
        ``("in_plane", "out_of_plane")`` for the principal-plane family; first the
        label of the branch whose ``e`` is normal to `direction`.

    Raises
    ------
    CrystalError
        If `family` is neither "uniaxial" nor "principal_plane"; if `labels` is not
        that family's pair, in that order; or if `direction` is not a finite real
        vector of shape (3,) with unit norm to 1e-12.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import LabelRule
    >>> rule = LabelRule(
    ...     family="uniaxial", direction=np.array([0.0, 0.0, 1.0]),
    ...     labels=("ordinary", "extraordinary"))
    >>> rule.direction.flags.writeable
    False
    """

    family: Literal["uniaxial", "principal_plane"]
    direction: Float[np.ndarray, "3"]
    labels: tuple[BranchLabel, BranchLabel]

    def __post_init__(self) -> None:
        """Refuse an unknown family, another family's labels or a non-unit direction."""
        choice(self.family, "family", tuple(_FAMILY_LABELS), CrystalError)
        expected = _FAMILY_LABELS[self.family]
        if tuple(self.labels) != expected:
            msg = (
                f"labels must be {expected!r} for the {self.family} family, got "
                f"{self.labels!r}"
            )
            raise CrystalError(msg)
        direction = real_finite(
            self.direction, "direction", CrystalError, expected=(3,)
        )
        norm = float(np.linalg.norm(direction))
        if abs(norm - 1.0) > _UNIT_TOLERANCE:
            msg = (
                f"direction must be a unit vector to {_UNIT_TOLERANCE:g}, got a norm "
                f"of {norm!r}"
            )
            raise CrystalError(msg)
        frozen = np.array(direction, dtype=np.float64)
        frozen.setflags(write=False)
        object.__setattr__(self, "direction", frozen)
        object.__setattr__(self, "labels", expected)


def label_rule(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    *,
    plane_normal_axis: int | None = None,
) -> LabelRule:
    """Return the rule that labels a crystal's forward branches by polarisation.

    The rule depends on the medium and its orientation alone, not on a frequency or a
    transverse wavevector, so one rule labels every sample of a run (SEP 8 sections
    5.4 and 6.3 part 2).

    - A uniaxial medium (:attr:`~solprop.crystal.medium.CrystalMedium.optic_class`
      "uniaxial") gets the family "uniaxial", its direction the optic axis, principal
      axis 3, in the laboratory frame.
    - A biaxial medium gets the family "principal_plane" when the laboratory ``z``
      axis lies in a principal plane, that is when a principal axis is normal to
      ``z`` (its ``z`` component at most 1e-12, a rounding constant); the direction
      is that axis. Along a principal axis two axes are normal to ``z`` and either
      plane is principal: `plane_normal_axis` then names the plane's normal. At a
      wave vector out of the plane the labels name the nearer polarisation, and
      mean something only away from an optic axis (:func:`root_of_label`, Notes).

    Parameters
    ----------
    medium : CrystalMedium
        The crystal, uniaxial or biaxial.
    orientation : CrystalOrientation
        The rotation from the principal frame to the laboratory.
    plane_normal_axis : int or None, optional
        For a biaxial medium, the principal axis (1, 2 or 3) normal to the principal
        plane to label in; it must be normal to the laboratory ``z`` axis. Needed only
        when two axes are (a wave normal along a principal axis). None (the default)
        takes the one such axis; it must be None for a uniaxial medium.

    Returns
    -------
    LabelRule
        The family, the unit direction in the laboratory frame and the labels.

    Raises
    ------
    CrystalError
        If `medium` is isotropic, whose branches no direction tells apart; if
        `plane_normal_axis` is given for a uniaxial medium or is not 1, 2 or 3; for a
        biaxial medium, if no principal axis is normal to the laboratory ``z`` axis
        (``z`` is off a principal plane), if two are and `plane_normal_axis` is None
        (a :class:`~solprop.exceptions.PlaneNormalRequiredError`, carrying the two
        axes), or if the axis it names is not normal to ``z``.

    Examples
    --------
    A biaxial crystal with its wave normal in the plane of principal axes 1 and 3:
    the plane's normal, axis 2, is the laboratory ``y`` axis.

    >>> import numpy as np
    >>> from solprop.crystal import CrystalMedium, CrystalOrientation, label_rule
    >>> from solprop.physdata import SellmeierGlass
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium(
    ...     permittivity=(constant(1.5), constant(1.6), constant(1.7)),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> rule = label_rule(medium, CrystalOrientation.from_wave_normal(0.5, 0.0))
    >>> rule.family, rule.labels
    ('principal_plane', ('in_plane', 'out_of_plane'))
    >>> rule.direction
    array([0., 1., 0.])
    """
    optic_class = medium.optic_class
    if optic_class == "isotropic":
        msg = (
            "labels need a birefringent medium: optic_class must be 'uniaxial' or "
            f"'biaxial', got {optic_class!r}"
        )
        raise CrystalError(msg)
    if plane_normal_axis is not None:
        # An integer exactly: a float 2.0 equals 2 but is no axis number, and a bool
        # is an int to Python but no axis either.
        if isinstance(plane_normal_axis, bool) or not (
            isinstance(plane_normal_axis, numbers.Integral)
            and plane_normal_axis in (1, 2, 3)
        ):
            msg = f"plane_normal_axis must be 1, 2 or 3, got {plane_normal_axis!r}"
            raise CrystalError(msg)
        plane_normal_axis = int(plane_normal_axis)
    rotation = orientation.rotation
    if optic_class == "uniaxial":
        if plane_normal_axis is not None:
            msg = (
                "plane_normal_axis must be None for a uniaxial medium, got "
                f"{plane_normal_axis!r}: its labels are taken against the optic axis"
            )
            raise CrystalError(msg)
        return _rule("uniaxial", rotation[:, 2])
    z_components = rotation[2, :]
    normal = [
        axis for axis in (1, 2, 3) if abs(z_components[axis - 1]) <= _NORMAL_TOLERANCE
    ]
    if plane_normal_axis is not None:
        if plane_normal_axis not in normal:
            msg = (
                f"plane_normal_axis {plane_normal_axis} must be normal to the "
                f"laboratory z axis within {_NORMAL_TOLERANCE:g}, got a z component "
                f"of {float(z_components[plane_normal_axis - 1])!r}"
            )
            raise CrystalError(msg)
        axis = plane_normal_axis
    elif len(normal) == 1:
        axis = normal[0]
    elif not normal:
        smallest = float(np.min(np.abs(z_components)))
        msg = (
            "the laboratory z axis is off a principal plane of the biaxial medium, "
            "where no label follows the polarisation: no principal axis is normal to "
            f"it within {_NORMAL_TOLERANCE:g}, the smallest |z component| being "
            f"{smallest!r}"
        )
        raise CrystalError(msg)
    else:
        msg = (
            f"principal axes {normal[0]} and {normal[1]} are both normal to the "
            "laboratory z axis (the wave normal is along a principal axis), so "
            "either plane is principal: name its normal with plane_normal_axis"
        )
        raise PlaneNormalRequiredError(msg, axes=(normal[0], normal[1]))
    return _rule("principal_plane", rotation[:, axis - 1])


def _rule(
    family: Literal["uniaxial", "principal_plane"], axis: Float[np.ndarray, "3"]
) -> LabelRule:
    """Return the family's rule along a rotation column, normalised to unit length."""
    return LabelRule(
        family=family,
        direction=axis / math.sqrt(float(axis @ axis)),
        labels=_FAMILY_LABELS[family],
    )


def root_of_label(
    rule: LabelRule, electric: Float[np.ndarray, "... 3 2"], label: BranchLabel
) -> Int[np.ndarray, "..."]:
    """Return the root index (0 or 1) of the labelled branch at each sample.

    At each sample the branch whose unit field ``e_j / |e_j|`` has the smaller
    ``|projection|`` on ``rule.direction`` takes ``rule.labels[0]`` and the other
    ``rule.labels[1]`` (SEP 8 section 5.4). The index is decided at each sample, so
    it changes where the two branches swap root order, as at an optic axis. A field
    is compared with itself only, so the sign of each column (the eigensolver's or a
    gauge's) does not matter.

    Parameters
    ----------
    rule : LabelRule
        The rule, from :func:`label_rule` for the medium and orientation the table
        was solved for.
    electric : numpy.ndarray
        The field map ``F_E = [e_0 e_1]`` of a branch table
        (:attr:`~solprop.crystal.branches.ForwardBranches.electric`), dimensionless,
        shape (..., 3, 2), real and finite.
    label : {"ordinary", "extraordinary", "in_plane", "out_of_plane"}
        The branch to find; one of ``rule.labels``.

    Returns
    -------
    numpy.ndarray
        The index into the table's last axis of the branch named `label`, integer,
        shape (...): 0 or 1.

    Raises
    ------
    CrystalError
        If `label` is not one of ``rule.labels`` (another family's label included),
        or if `electric` is complex, not of shape (..., 3, 2), or not finite.

    Notes
    -----
    At a coincident forward pair (an optic axis, or a uniaxial crystal's wave normal
    along its axis) the basis of the two branches is arbitrary, so the returned
    index is arbitrary too; no tolerance decides it, and the two roots it chooses
    between are equal. Near one, the index follows the polarisation as the solver
    resolves it.

    For a principal-plane rule at a wave vector with a component ``q_out`` out of
    the plane (``k_y`` for ``phi = 0`` and ``psi = 0``), neither polarisation lies
    exactly in or normal to the plane, and the label names the branch with the
    nearer one. Near an optic axis the polarisations bisect the angles between the
    planes through the wave vector and the two optic axes, so they turn from the
    plane by about ``atan(|q_out| / (k |delta|)) / 2``, with ``delta`` the in-plane
    angle from the axis and ``k`` the branch's wavenumber ``n omega / c``. The
    label is therefore meaningful while the wave normal is further from an optic
    axis than about ``|q_out| / k``; within that distance the two polarisations
    approach 45 degrees from the plane (the conical point), the margin that decides
    the choice shrinks to zero at the axis, and the label carries no physical
    meaning. No continuous polarisation label exists around a conical point. A
    propagation run keeps every admitted wave normal away from the optic axes by its
    degeneracy check (:func:`~solprop.crystal.gauge.check_no_degeneracy`), which is
    what makes the labels usable over a grid of ``q``.

    A vanishing column decides nothing and divides nothing: where either column
    vanishes, branch 0 takes ``rule.labels[0]``, whatever the other column. The
    solvers never return a single vanishing column: off the mask of
    :func:`~solprop.crystal.branches.masked_branches` both vanish together, so such
    a sample gives index 0 for ``rule.labels[0]`` and 1 for ``rule.labels[1]``,
    and the index there names no branch. A caller holding a masked table combines
    the index with :attr:`~solprop.crystal.branches.MaskedBranches.admitted`.

    Examples
    --------
    A negative uniaxial crystal (``n_o = 1.66 > n_e = 1.55``), its wave normal at
    0.6 rad from the optic axis: the ordinary wave is the slow one, index 0.

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import (
    ...     CrystalMedium, CrystalOrientation, forward_branches, label_rule,
    ...     root_of_label)
    >>> from solprop.physdata import SellmeierGlass
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.66), extraordinary=constant(1.55),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> orientation = CrystalOrientation.from_wave_normal(0.6, 0.0)
    >>> omega = np.array(2 * np.pi * C / 1e-6)
    >>> table = forward_branches(
    ...     medium.permittivity_lab(omega, orientation), omega, np.array(0.0),
    ...     np.array(0.0), separation_margin=1e-3)
    >>> rule = label_rule(medium, orientation)
    >>> index = root_of_label(rule, table.electric, "ordinary")
    >>> int(index), round(float(table.k_z[index] / (omega / C)), 12)
    (0, 1.66)
    """
    if label not in rule.labels:
        msg = (
            f"label must be {rule.labels[0]!r} or {rule.labels[1]!r} for a "
            f"{rule.family} rule, got {label!r}"
        )
        raise CrystalError(msg)
    fields = real_array(electric, "electric", CrystalError)
    if fields.ndim < 2 or fields.shape[-2:] != (3, 2):
        msg = f"electric must have shape (..., 3, 2), got {fields.shape}"
        raise CrystalError(msg)
    bad = first_non_finite(fields)
    if bad is not None:
        msg = f"electric must be finite, got {float(fields[bad])!r} at index {bad}"
        raise CrystalError(msg)
    projection = np.abs(np.einsum("...ij,i->...j", fields, rule.direction))
    norm = np.linalg.norm(fields, axis=-2)
    # |e_1 . d| / |e_1| < |e_0 . d| / |e_0|, cross-multiplied so that a vanishing
    # column divides nothing: it makes both sides zero, and branch 0 keeps the first
    # label. A strict comparison gives an exact tie (a coincident pair) to branch 0.
    first_is_branch_1 = (
        projection[..., 1] * norm[..., 0] < projection[..., 0] * norm[..., 1]
    )
    # np.where keeps a single sample an array, where 1 - array would give a scalar.
    if label == rule.labels[0]:
        return np.where(first_is_branch_1, 1, 0).astype(np.intp)
    return np.where(first_is_branch_1, 0, 1).astype(np.intp)
