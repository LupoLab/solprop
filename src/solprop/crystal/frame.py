# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The moving frame of a crystal run (SEP 8 sections 4.8 and 5.2).

A crystal run subtracts ``beta1 omega`` from every axial root ``k_z``, with one group
delay per length ``beta1`` (s/m) for both branches and every frequency: a frame of this
form leaves every resonant frequency sum's phase mismatch unchanged (section 4.8).
:class:`CrystalFrame` states the reference of ``beta1``, either a named branch at a
wavelength or a group delay given directly, and :func:`frame_group_delay` evaluates it
for a medium and orientation.
"""

import math
import numbers
from dataclasses import dataclass
from typing import Final, Literal, get_args

import numpy as np

from solprop._validation import choice, positive
from solprop.constants import C
from solprop.crystal.branches import forward_branches
from solprop.crystal.labels import BranchLabel, LabelRule, label_rule, root_of_label
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.exceptions import CrystalError

__all__ = ["CrystalFrame", "frame_group_delay"]

_ROOT_ORDER: Final = {"slow": 0, "fast": 1}
"""The root index each order label names: the slow branch, larger ``k_z``, is 0."""

_LABELS: Final = (*get_args(BranchLabel.__value__), *_ROOT_ORDER)
"""Every label a branch frame admits: the polarisation labels and the root order."""

_OMEGA_STEP = 1e-5
"""The relative step ``h`` of the group delay's centred difference.

Truncation ``h^2 omega^2 |k'''| / (6 |k'|)`` is of order 1e-10 relative for a model
smooth on the scale of ``omega``; rounding of the two roots, a few ``eps k`` each,
divided by their separation ``2 h k``, is ``eps / h``, about 2e-11 relative, before the
solver's own rounding. The step of the phase-matching helper's group delays, by the
same balance.
"""


@dataclass(frozen=True, eq=False)
class CrystalFrame:
    """The reference of a crystal run's moving frame (SEP 8 sections 4.8 and 5.2).

    Either a branch at a wavelength, whose group delay per length at ``q = 0`` is the
    frame's (`label` and `wavelength` set, `group_delay` None), or a group delay per
    length given directly (`group_delay` set, the others None). Build one with
    :meth:`branch` or :meth:`direct`. Two frames compare by identity.

    Attributes
    ----------
    label : str or None
        The branch of a branch frame: a polarisation label
        (:data:`~solprop.crystal.labels.BranchLabel`, "ordinary", "extraordinary",
        "in_plane" or "out_of_plane"), followed at each frequency by
        :func:`~solprop.crystal.labels.root_of_label`, or a root order, "slow" (root
        0, the larger ``k_z``) or "fast" (root 1). None for a direct frame.
    wavelength : float or None
        The vacuum wavelength of a branch frame, in m, finite and positive. None for
        a direct frame.
    group_delay : float or None
        The group delay per length of a direct frame, the inverse group velocity
        along the laboratory ``z`` axis, in s/m, finite and positive. None for a
        branch frame.
    plane_normal_axis : int or None, optional
        For a polarisation label in a biaxial medium, the principal axis (1, 2 or 3)
        normal to the principal plane the label is taken in, passed to
        :func:`~solprop.crystal.labels.label_rule`: part of naming the branch when
        the wave normal lies along a principal axis, where either plane is principal.
        None (the default) lets the rule take the one plane there is. It must be None
        for a root-order or a direct frame, on which it has no effect.

    Raises
    ------
    CrystalError
        If the three fields are not one of the two combinations above; naming the
        field, if the label is none of the six, the wavelength or group delay is not
        finite and positive, or `plane_normal_axis` is not 1, 2 or 3 or is given for
        a root-order or direct frame.

    Examples
    --------
    >>> from solprop.crystal import CrystalFrame
    >>> frame = CrystalFrame.branch("ordinary", wavelength=8e-7)
    >>> frame.label, frame.wavelength, frame.group_delay
    ('ordinary', 8e-07, None)
    >>> CrystalFrame.direct(5.4e-9).group_delay
    5.4e-09
    >>> CrystalFrame.branch(
    ...     "in_plane", wavelength=8e-7, plane_normal_axis=2).plane_normal_axis
    2
    """

    label: BranchLabel | Literal["slow", "fast"] | None
    wavelength: float | None
    group_delay: float | None
    plane_normal_axis: int | None = None

    def __post_init__(self) -> None:
        """Refuse an inconsistent combination or a value outside its range."""
        is_branch = (
            self.label is not None
            and self.wavelength is not None
            and self.group_delay is None
        )
        is_direct = (
            self.label is None
            and self.wavelength is None
            and self.group_delay is not None
        )
        if not (is_branch or is_direct):
            msg = (
                "a frame is either a branch at a wavelength (label and wavelength set, "
                "group_delay None) or a group delay alone, got label="
                f"{self.label!r}, wavelength={self.wavelength!r}, "
                f"group_delay={self.group_delay!r}"
            )
            raise CrystalError(msg)
        if self.wavelength is not None:
            choice(self.label, "label", _LABELS, CrystalError)
            wavelength = positive(self.wavelength, "wavelength", CrystalError)
            object.__setattr__(self, "wavelength", wavelength)
        if self.group_delay is not None:
            delay = positive(self.group_delay, "group_delay", CrystalError)
            object.__setattr__(self, "group_delay", delay)
        axis = self.plane_normal_axis
        if axis is not None:
            _refuse_unusable_plane_normal(self.label, axis)
            # An integer exactly, as label_rule takes it: a float 2.0 equals 2 but is
            # no axis number, and a bool is an int to Python but no axis either.
            if isinstance(axis, bool) or not (
                isinstance(axis, numbers.Integral) and axis in (1, 2, 3)
            ):
                msg = f"plane_normal_axis must be 1, 2 or 3, got {axis!r}"
                raise CrystalError(msg)
            object.__setattr__(self, "plane_normal_axis", int(axis))

    @classmethod
    def branch(
        cls,
        label: BranchLabel | Literal["slow", "fast"],
        *,
        wavelength: float,
        plane_normal_axis: int | None = None,
    ) -> "CrystalFrame":
        """Return the frame of a named branch at a wavelength.

        Parameters
        ----------
        label : str
            The branch: a polarisation label ("ordinary", "extraordinary",
            "in_plane" or "out_of_plane"), followed at each frequency, or a root
            order ("slow" or "fast").
        wavelength : float
            The vacuum wavelength, in m, finite and positive.
        plane_normal_axis : int or None, optional
            For a polarisation label in a biaxial medium, the principal axis normal
            to the principal plane (1, 2 or 3); see the class's attribute. Default
            None.

        Returns
        -------
        CrystalFrame
            The branch frame.

        Raises
        ------
        CrystalError
            If `label` is none of the six, `wavelength` is not finite and positive,
            or `plane_normal_axis` is not 1, 2 or 3 or is given with a root order.

        Examples
        --------
        >>> from solprop.crystal import CrystalFrame
        >>> CrystalFrame.branch("slow", wavelength=1.03e-6).label
        'slow'
        """
        return cls(label, wavelength, None, plane_normal_axis)

    @classmethod
    def direct(cls, group_delay: float) -> "CrystalFrame":
        """Return the frame of a group delay per length given directly.

        Parameters
        ----------
        group_delay : float
            The group delay per length, in s/m, finite and positive.

        Returns
        -------
        CrystalFrame
            The direct frame.

        Raises
        ------
        CrystalError
            If `group_delay` is not finite and positive.

        Examples
        --------
        >>> from solprop.crystal import CrystalFrame
        >>> CrystalFrame.direct(5.4e-9).group_delay  # a group index of about 1.62
        5.4e-09
        """
        return cls(None, None, group_delay)


def frame_group_delay(
    frame: CrystalFrame,
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    *,
    separation_margin: float,
    plane_normal_axis: int | None = None,
) -> float:
    r"""Return a frame's group delay per length ``beta1``, in s/m (SEP 8 section 4.8).

    A direct frame returns its `group_delay`. A branch frame at
    ``omega_f = 2 pi c / wavelength`` returns the centred difference of its branch's
    axial root at ``q = 0``,

    .. math::

        \beta_1 = \frac{k_{z,j}(\omega_+) - k_{z,j}(\omega_-)}{\omega_+ - \omega_-},
        \qquad \omega_\pm = \omega_f (1 \pm h),\quad h = 10^{-5},

    the inverse group velocity along the laboratory ``z`` axis. The denominator is the
    difference of the two frequencies as stored, which is exact (they are within a
    factor of two of each other) and equals ``2 h omega_f`` to ``eps / h``. The
    branch ``j`` is chosen at each of the two frequencies: by
    :func:`~solprop.crystal.labels.root_of_label` for a polarisation label, so that
    it follows the polarisation, or fixed for a root order ("slow" 0, "fast" 1).

    The frame is defined where the named branch is not degenerate at ``q = 0``: at a
    coincident forward pair (a wave normal along an optic axis) the pair's basis,
    and with it the labelled root, is arbitrary, and the difference is meaningless.
    The degeneracy check (:func:`~solprop.crystal.gauge.check_no_degeneracy`)
    excludes that for a run.

    Parameters
    ----------
    frame : CrystalFrame
        The frame.
    medium : CrystalMedium
        The crystal, whose models must cover ``omega_f (1 +- h)`` for a branch
        frame.
    orientation : CrystalOrientation
        The rotation from the principal frame to the laboratory.
    separation_margin : float
        The separation margin of
        :func:`~solprop.crystal.branches.forward_branches`, in units of
        ``omega / c``; finite and positive. A threshold of SEP 8 Appendix E, with no
        default; checked for every frame, though only a branch frame solves.
    plane_normal_axis : int or None, optional
        For a polarisation label in a biaxial medium, the principal axis normal to
        the principal plane, passed to :func:`~solprop.crystal.labels.label_rule`;
        :attr:`CrystalFrame.plane_normal_axis` is the place to name it, and this
        keyword is kept for callers that name it here. None (the default) takes the
        frame's. It must be None for a root-order frame ("slow" or "fast") or a
        direct frame, on which it would have no effect, and must agree with the
        frame's when both are given.

    Returns
    -------
    float
        The group delay per length, in s/m.

    Raises
    ------
    CrystalError
        If `separation_margin` is not finite and positive; naming
        `plane_normal_axis`, its value and the frame's kind, if it is given for a
        root-order or direct frame, and naming both if it disagrees with the
        frame's; for a branch frame, as
        :meth:`~solprop.crystal.medium.CrystalMedium.permittivity_lab` (a frequency
        outside a model's range) and
        :func:`~solprop.crystal.branches.forward_branches`; and, for a polarisation
        label, as :func:`~solprop.crystal.labels.label_rule` (an isotropic medium, a
        biaxial one off a principal plane, a wrong `plane_normal_axis`, and a wave
        normal along a principal axis with no plane named, a refusal that then
        names the frame's field) and
        :func:`~solprop.crystal.labels.root_of_label` (a label of the other family).

    Examples
    --------
    A dispersionless uniaxial crystal (``n_o = 1.6``), its optic axis 0.4 rad from
    the laboratory ``z`` axis: the ordinary branch's group delay is ``n_o / c``.

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import (
    ...     CrystalFrame, CrystalMedium, CrystalOrientation, frame_group_delay)
    >>> from solprop.physdata import SellmeierGlass
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.6), extraordinary=constant(1.5),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> orientation = CrystalOrientation.from_wave_normal(0.4, 0.0)
    >>> frame = CrystalFrame.branch("ordinary", wavelength=8e-7)
    >>> delay = frame_group_delay(
    ...     frame, medium, orientation, separation_margin=1e-3)  # illustrative
    >>> round(delay * C, 9)
    1.6
    """
    margin = positive(separation_margin, "separation_margin", CrystalError)
    if plane_normal_axis is not None:
        _refuse_unusable_plane_normal(frame.label, plane_normal_axis)
    held = frame.plane_normal_axis
    if plane_normal_axis is not None and held is not None and plane_normal_axis != held:
        msg = (
            f"plane_normal_axis={plane_normal_axis!r} disagrees with the frame's "
            f"plane_normal_axis {held!r}; name the plane once, on the frame"
        )
        raise CrystalError(msg)
    axis = held if plane_normal_axis is None else plane_normal_axis
    if frame.group_delay is not None:
        return frame.group_delay
    label, wavelength = frame.label, frame.wavelength
    # A frame without a group delay is a branch frame, with both (__post_init__).
    assert label is not None and wavelength is not None
    omega_f = 2.0 * math.pi * C / wavelength
    omega = omega_f * np.array([1.0 - _OMEGA_STEP, 1.0 + _OMEGA_STEP])
    zero = np.zeros(2)
    table = forward_branches(
        medium.permittivity_lab(omega, orientation),
        omega,
        zero,
        zero,
        separation_margin=margin,
    )
    if label in ("slow", "fast"):
        root = np.full(2, _ROOT_ORDER[label])
    else:
        root = root_of_label(
            _rule(medium, orientation, label, axis), table.electric, label
        )
    k_z = table.k_z[np.arange(2), root]
    # Sterbenz: the two frequencies are within a factor of two, so their difference
    # is exact, and the quotient is the centred difference of the samples solved.
    return float((k_z[1] - k_z[0]) / (omega[1] - omega[0]))


def _refuse_unusable_plane_normal(
    label: BranchLabel | Literal["slow", "fast"] | None, axis: object
) -> None:
    """Refuse a plane normal on a frame that has no polarisation label to read it.

    An argument with no effect is refused, as label_rule refuses one for a uniaxial
    medium: the caller may have meant a polarisation label.
    """
    if label not in (None, "slow", "fast"):
        return
    kind = "a direct frame" if label is None else f"a root-order frame ({label!r})"
    msg = (
        f"plane_normal_axis must be None for {kind}, got {axis!r}: it applies only "
        "to a polarisation label"
    )
    raise CrystalError(msg)


def _rule(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    label: BranchLabel,
    axis: int | None,
) -> LabelRule:
    """Return the label rule, its refusal of an unnamed plane pointing to the frame.

    Only a biaxial wave normal along a principal axis needs the plane named, and the
    rule's refusal then says to name it with ``plane_normal_axis``; a frame user names
    it on the frame.
    """
    try:
        return label_rule(medium, orientation, plane_normal_axis=axis)
    except CrystalError as refusal:
        # The rule's one refusal with no axis given that mentions the keyword is the
        # principal-axis case (labels.label_rule); every other passes through as is.
        if axis is not None or "plane_normal_axis" not in str(refusal):
            raise
        msg = (
            f"{refusal}: on a frame, CrystalFrame.branch({label!r}, wavelength=..., "
            "plane_normal_axis=...)"
        )
        raise CrystalError(msg) from refusal
