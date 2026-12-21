# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""The degeneracy check and the order and sign rule of the branches (SEP 8 6.3).

The model labels its two forward branches by continuity, which fails where they
coincide (SEP 8 section 4.5). :func:`optic_axes` gives the directions of coincidence
at one frequency; :func:`check_no_degeneracy` refuses a run whose band and cone of
wave normals contain one, checking the continuous domain rather than grid samples.

**The optic axes.** With the principal values sorted, ``eps_a < eps_b < eps_c``, and
``eta = 1 / eps``, the inverse permittivity is

.. math::

    \eta = \eta_b I + (\eta_c - \eta_a)\,\tfrac12(\mathbf o_1\mathbf o_2^T
    + \mathbf o_2\mathbf o_1^T),
    \qquad \mathbf o_{1,2} = (\pm\sin V, 0, \cos V),
    \qquad \sin^2 V = \frac{\eta_a - \eta_b}{\eta_a - \eta_c},

in the frame of the sorted axes ``a``, ``b``, ``c``, as its diagonal confirms. The two
values of ``u = 1 / n^2`` for a wave normal ``s`` are the eigenvalues of ``eta``
restricted to the plane normal to ``s``. The isotropic part gives ``eta_b`` to both;
the other part, ``sym(p_1 p_2^T)`` with ``p_j`` the projections of ``o_j``, of
lengths ``sin(theta_j)``, has eigenvalues ``(p_1 . p_2 +- |p_1| |p_2|) / 2``. So

.. math::

    u_1 - u_2 = |\eta_a - \eta_c| \sin\theta_1 \sin\theta_2

exactly, with ``theta_j`` the angle between ``s`` and ``o_j``: the roots coincide on
the two lines ``o_j`` and nowhere else. The angle is the usual
``tan^2 V = (1/eps_a - 1/eps_b) / (1/eps_b - 1/eps_c)``. A uniaxial tensor has
``V = 0`` and one axis, along its distinct principal axis.

**The order and sign rule** (parts 2 to 4 of section 6.3, identifier
:data:`GAUGE_RULE`). Each equal-flux branch is fixed up to one sign per branch and
sample, shared by ``e_j`` and ``h_j`` (reversing one alone reverses the flux), and the
rule fixes it reproducibly:

- *Order.* Branch 0 is the slow one, the larger ``k_z``, as
  :func:`~solprop.crystal.branches.forward_branches` returns it. With no degeneracy in
  the domain (:func:`check_no_degeneracy` has passed) the order is continuous over it;
  where the two roots cross it would swap the branches' labels, which the check
  excludes.
- *Anchor.* :func:`anchor_signs` fixes the sign of the anchor's fields, a sample at
  ``q = 0``, from their laboratory components alone: in the order ``x``, ``y``,
  ``z``, the first whose magnitude is clearly above half the largest is made
  positive, and the components after it are not examined. Reversing a column
  reverses that component and leaves every magnitude, so the signed anchor
  ``e_j^a`` is the same whichever sign the eigensolver gave it.
- *Every sample.* :func:`apply_gauge` multiplies branch ``j`` of each sample by the
  sign of ``e_j . e_j^a``. Reversing ``e_j`` reverses the dot product exactly
  (rounding to nearest is symmetric about zero), so the result is the same, bit for
  bit, whichever signs the eigensolver gave, at the anchor included. Propagating the
  eigensolver's own anchor sign instead would reverse the whole table with it.

The rule is ambiguous where ``e_j . e_j^a`` is near zero. Near a degeneracy one
branch's field has the condition number ``||K|| / gap`` (gap the distance between the
forward roots), so its dot product with the anchor means something only where the gap
is far above rounding; ``sign_bound`` guards it, refusing a sample whose
``|e_j . e_j^a| / (|e_j| |e_j^a|)`` is below the bound.

On a table with a sample mask (:func:`~solprop.crystal.branches.masked_branches`),
:func:`apply_gauge` takes the mask as `admitted`: the samples off it carry no field
and are neither checked nor signed.
"""

import itertools
import math
import numbers
from collections.abc import Callable

import numpy as np
from jaxtyping import Bool, Float, Int
from scipy.optimize import brentq, minimize_scalar

from solprop._validation import finite, positive, real_finite, shape
from solprop.crystal.branches import ForwardBranches
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.exceptions import CrystalError, SignAmbiguityError

__all__ = [
    "GAUGE_RULE",
    "anchor_signs",
    "apply_gauge",
    "check_no_degeneracy",
    "optic_axes",
]

_EQUAL_TO_ROUNDING = 1e-14
"""Relative difference of two principal permittivities treated as equality.

A uniaxial model returns its two ordinary values from one model, equal exactly, or
from two equal ones, equal to a few roundings (about 1e-16); a physical birefringence
is above 1e-8. 1e-14 tells the two apart with room on both sides. It places the optic
axes at one frequency (:func:`optic_axes`) and decides whether a birefringence refusal
carries the hint to state a uniaxial crystal; it never exempts a pair from the
degeneracy check, which follows :attr:`CrystalMedium.optic_class
<solprop.crystal.medium.CrystalMedium.optic_class>`.
"""

_ROOT_RTOL = 4.0 * np.finfo(float).eps
"""brentq's relative stopping tolerance on a frequency: scipy's least."""

_ROOT_XTOL = 1.0
"""brentq's absolute stopping tolerance, rad/s.

Below ``_ROOT_RTOL omega`` (8.9e-16 omega) for wavelengths below about 1.7 um, where
the relative one decides; at longer wavelengths this one does, still within 1.1e-14
of omega up to 20 um."""

_PAIRS = ((0, 1, 2), (0, 2, 1), (1, 2, 0))
"""The three principal-index differences, ``(a, b, c)`` for ``n_a - n_b``, with ``c``
the axis that is an optic axis where they are equal."""


def optic_axes(
    principal_permittivity: Float[np.ndarray, "3"],
) -> Float[np.ndarray, "n_optic_axes 3"]:
    r"""Return the optic axes (wave-normal binormals) of a principal permittivity.

    An optic axis is a wave normal along which the two forward roots coincide. With
    the values sorted, ``eps_a < eps_b < eps_c``, the axes lie in the plane of
    principal axes ``a`` and ``c``, at the angle ``V`` either side of ``c`` with
    ``tan^2 V = (1/eps_a - 1/eps_b) / (1/eps_b - 1/eps_c)`` (the module docstring
    derives it). Two values equal to a relative 1e-14 count as equal: the tensor is
    then uniaxial, with one axis along the distinct principal axis.

    Parameters
    ----------
    principal_permittivity : numpy.ndarray
        The relative permittivities along principal axes 1, 2 and 3, shape (3,),
        dimensionless, finite and positive.

    Returns
    -------
    numpy.ndarray
        One unit vector per axis in the principal frame, shape (n_optic_axes, 3):
        one row for a uniaxial tensor, two for a biaxial one. Each stands for its
        line; the opposite direction is the same axis.

    Raises
    ------
    CrystalError
        If `principal_permittivity` is not real, of shape (3,), finite and positive, or
        is isotropic, all three values equal to a relative 1e-14, so that every
        direction is an optic axis.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import optic_axes
    >>> optic_axes(np.array([2.25, 2.25, 2.56]))  # uniaxial: along axis 3
    array([[0., 0., 1.]])
    >>> axes = optic_axes(np.array([2.25, 2.56, 2.89]))
    >>> np.round(np.degrees(np.arccos(axes[:, 2])), 3)  # V from axis 3, either side
    array([47.686, 47.686])
    """
    values = real_finite(
        principal_permittivity, "principal_permittivity", CrystalError, expected=(3,)
    )
    for value in values:
        positive(float(value), "principal_permittivity", CrystalError)
    axes = _axes(values)
    if axes is None:
        msg = (
            "every direction is an optic axis of an isotropic principal_permittivity, "
            f"got {values!r}"
        )
        raise CrystalError(msg)
    return axes


def _axes(values: np.ndarray) -> np.ndarray | None:
    """Return the optic axes of a valid principal permittivity, None if isotropic."""
    order = np.argsort(values)
    low, middle, high = values[order]
    lower_equal = middle - low <= _EQUAL_TO_ROUNDING * high
    upper_equal = high - middle <= _EQUAL_TO_ROUNDING * high
    unit = np.eye(3)
    if lower_equal and upper_equal:
        return None
    if lower_equal:
        return unit[[order[2]]]
    if upper_equal:
        return unit[[order[0]]]
    eta_a, eta_b, eta_c = 1.0 / low, 1.0 / middle, 1.0 / high
    # sin^2 V and cos^2 V each from their own differences, so that neither is a
    # difference of nearly equal numbers when V is near 0 or pi / 2.
    sin_v = math.sqrt((eta_a - eta_b) / (eta_a - eta_c))
    cos_v = math.sqrt((eta_b - eta_c) / (eta_a - eta_c))
    a_axis, c_axis = unit[order[0]], unit[order[2]]
    return np.stack([sin_v * a_axis + cos_v * c_axis, -sin_v * a_axis + cos_v * c_axis])


def _line_angle(direction: np.ndarray, line: np.ndarray) -> float:
    """Return the angle between two lines through unit vectors, in [0, pi / 2].

    By the arctangent, which keeps a small angle accurate where the arccosine of
    the dot product loses half its digits.
    """
    sine = float(np.linalg.norm(np.cross(direction, line)))
    return math.atan2(sine, abs(float(direction @ line)))


def check_no_degeneracy(
    medium: CrystalMedium,
    orientation: CrystalOrientation,
    *,
    omega_min: float,
    omega_max: float,
    cone_half_angle: float,
    angular_margin: float,
    birefringence_tolerance: float,
    n_band_samples: int,
) -> None:
    r"""Refuse a band and cone of wave normals that contain a degeneracy.

    The two forward branches coincide on an optic axis and wherever two principal
    indices are equal (SEP 8 section 4.5). The domain is the band
    ``[omega_min, omega_max]`` and every wave normal within `cone_half_angle` of the
    laboratory ``z`` axis, as a continuous set; the check is made on it, not on grid
    samples (section 6.3 part 1). It samples the band at `n_band_samples` equally
    spaced frequencies, edges included, and refuses when

    (a) an optic axis (:func:`optic_axes`) lies within
        ``cone_half_angle + angular_margin`` of the line of the laboratory ``z``
        axis, at a sample or at the minimum of its angle that scipy's bounded Brent
        minimiser finds in each sample interval; or
    (b) a principal-index difference ``n_a - n_b`` vanishes in the band. In each
        sample interval whose ends share a sign the bounded minimiser searches for
        the extremum that moves the difference towards zero; an interior one joins
        the samples, and every sign change between adjacent points is refined to
        its zero by :func:`scipy.optimize.brentq`. A sample or such an extremum
        with ``|n_a - n_b| <= birefringence_tolerance`` counts as a zero too. A
        crossing is named first, the lowest; otherwise the point of least
        ``|n_a - n_b|``. Only the pair of axes 1 and 2 of a medium whose
        :attr:`~solprop.crystal.medium.CrystalMedium.optic_class` is "uniaxial"
        (one model object for both, as
        :meth:`~solprop.crystal.medium.CrystalMedium.uniaxial` builds it) is
        exempt: that is the symmetry of a uniaxial crystal rather than a crossing,
        and its optic axis, principal axis 3, is what (a) checks. Two distinct
        models are searched however equal their values, and when they are equal
        to a relative 1e-14 at every band sample the refusal adds a hint to state
        the uniaxial case.

    **What the search cannot see.** Every sample interval is searched, but the
    bounded minimiser returns one local minimum per interval: of the axis angle in
    (a), and of the difference's magnitude in (b), where the interval's ends share
    a sign (an interval whose ends differ in sign holds a zero, which brentq
    finds). An excursion is therefore missed only when its interval holds another
    local minimum of the same quantity that captures the search: an end of the
    interval towards which the quantity falls, a deeper or wider dip, or a flat
    stretch, on which the minimiser settles wherever its first steps land, so that
    an excursion narrower than those steps is not seen. The uniaxial symmetry is
    stated, not inferred from values: no pair is skipped for being equal at the
    points the search compares, so a pair equal there but apart between them is
    searched like any other. The search is
    therefore not a proof for an arbitrary index model, and `n_band_samples` is to
    be chosen against the model's structure (SEP 8 Appendix E).

    Parameters
    ----------
    medium : CrystalMedium
        The crystal, whose models must cover the band.
    orientation : CrystalOrientation
        The rotation from the principal frame to the laboratory.
    omega_min : float
        The lower edge of the band in rad/s, finite and positive.
    omega_max : float
        The upper edge of the band in rad/s, finite and above `omega_min`.
    cone_half_angle : float
        The largest angle between a wave normal of the domain and the laboratory
        ``z`` axis, in rad, in ``[0, pi / 2)``; the caller supplies it.
    angular_margin : float
        The least admitted angle between an optic axis and the cone, in rad, finite
        and non-negative. A threshold of SEP 8 Appendix E, with no default.
    birefringence_tolerance : float
        The largest ``|n_a - n_b|`` at a critical point or band edge that counts as
        a zero, dimensionless, finite and non-negative. A threshold of SEP 8
        Appendix E, with no default.
    n_band_samples : int
        The number of frequencies at which the band is sampled to bracket zeros and
        minima, at least 2. A threshold of SEP 8 Appendix E, with no default.

    Raises
    ------
    CrystalError
        If an argument is outside its range, or the band outside a model's range
        (as :meth:`CrystalMedium.principal_permittivity
        <solprop.crystal.medium.CrystalMedium.principal_permittivity>`); naming the
        degenerate wave normal as a principal-frame unit vector and the frequency, if
        (a) or (b) holds; and, naming the laboratory ``z`` axis, if the crystal is
        isotropic at a frequency the check evaluates, so that every direction is an
        optic axis.

    Notes
    -----
    **How the thresholds bound the root separation.** Each forward branch's own
    field is determined only to about ``eps ||K|| / gap``, where ``gap`` is the
    separation of the two forward roots
    (:func:`~solprop.crystal.branches.forward_branches`; the pair's subspace and its
    flux are not affected); this check is what keeps the gap from closing. At
    ``q = 0``,
    ``k_z = n omega / c`` and the module docstring's exact Fresnel result gives

    .. math::

        \frac{\text{gap}}{\omega/c} = n_1 - n_2
        = \frac{n_1^2 n_2^2}{n_1 + n_2}\,|\eta_a - \eta_c|\,
          \sin\theta_1\sin\theta_2
        \approx \frac{n^3}{2}\,|\eta_a - \eta_c|\,\sin\theta_1\sin\theta_2 ,

    with ``theta_j`` the angles from the wave normal to the two axes. Away from
    ``q = 0`` the gap in ``k_z`` is, to leading order, the same expression at the
    mean of the two branches' wave normals, with relative corrections of two kinds,
    ``t`` being the larger angle of a branch's wave normal from the laboratory ``z``
    axis (at most about `cone_half_angle`): the obliquity, a factor of at most
    ``1 / cos(t)``, of order ``t^2 / 2``; and, as the two branches of one ``q``
    have wave normals about ``t gap / n`` apart, a term of at most about
    ``(n_max - n_min) t / (2 n_min)``, first order in the cone angle and the larger of
    the two when the birefringence exceeds about the angle. Both are relative to the
    gap itself, so at a nonzero transverse wave vector the gap still vanishes only
    where a wave normal lies on an optic axis, which (a) excludes, and the floor
    below holds to within a factor ``1 - (n_max - n_min) t / (2 n_min)``, the
    obliquity factor only raising it. Every wave normal of the cone lies at least
    ``angular_margin`` from an admitted axis (the triangle inequality on the
    sphere), so to leading order in the margin ``m``:

    - biaxial: ``gap / (omega / c) >= (n^3 / 2) |eta_a - eta_c| sin(2 V) m``, linear
      in ``m``, as ``theta_2`` is then about ``2 V``, the angle between the axes;
    - uniaxial: both angles are the angle to the one axis, and
      ``gap / (omega / c) >= (n^3 / 2) |eta_o - eta_e| m^2``, quadratic.

    The factor ``(n^3 / 2) |eta_a - eta_c|`` is, to leading order in the
    birefringence, ``n_max - n_min``, the largest principal-index difference; along
    the third principal axis of a pair ``a``, ``b`` the two roots are exactly
    ``n_a`` and ``n_b``, so there ``gap / (omega / c) = |n_a - n_b|``. Check (b)
    keeps every such difference above `birefringence_tolerance` ``tau`` wherever
    its sampling looks (critical points and band edges), so together the two
    checks admit no gap below about ``tau sin(2 V) m`` (biaxial) or ``tau m^2``
    (uniaxial), in units of ``omega / c``. The margin and the tolerance are to be
    chosen so that this stays far above the forward-root solver's rounding,
    ``eps ||K|| / (omega / c)``, and above the separation at which it treats two
    roots as coincident.

    Examples
    --------
    A uniaxial crystal cut at 30 degrees to its axis, with a cone of 10 mrad:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import (
    ...     CrystalMedium, CrystalOrientation, check_no_degeneracy)
    >>> from solprop.physdata import SellmeierGlass
    >>> def constant(n):
    ...     return SellmeierGlass(
    ...         name="test", source="constant", wavelength_range=(2e-7, 5e-6),
    ...         citation="a dispersionless index", poles=((n**2 - 1.0, 0.0),))
    >>> medium = CrystalMedium.uniaxial(
    ...     ordinary=constant(1.66), extraordinary=constant(1.55),
    ...     chi2=np.zeros((3, 6)), form="d", source="no tensor",
    ...     symmetry_tolerance=0.0)
    >>> thresholds = dict(  # illustrative values: SEP 8 sets none yet
    ...     cone_half_angle=1e-2, angular_margin=1e-3,
    ...     birefringence_tolerance=1e-6, n_band_samples=32)
    >>> band = dict(omega_min=2 * np.pi * C / 1e-6, omega_max=2 * np.pi * C / 6e-7)
    >>> check_no_degeneracy(
    ...     medium, CrystalOrientation.from_wave_normal(np.pi / 6, 0.0),
    ...     **band, **thresholds)
    >>> check_no_degeneracy(  # doctest: +ELLIPSIS
    ...     medium, CrystalOrientation.from_wave_normal(0.0, 0.0),
    ...     **band, **thresholds)
    Traceback (most recent call last):
    ...
    solprop.exceptions.CrystalError: an optic axis, direction (0.0, 0.0, 1.0), ...
    """
    band = _band(omega_min, omega_max, n_band_samples)
    limit = _angle_limit(cone_half_angle, angular_margin)
    tolerance = finite(birefringence_tolerance, "birefringence_tolerance", CrystalError)
    if tolerance < 0.0:
        msg = (
            "birefringence_tolerance must be finite and non-negative, got "
            f"{birefringence_tolerance!r}"
        )
        raise CrystalError(msg)
    principal = medium.principal_permittivity(band)
    _check_axes(medium, orientation.rotation[2], band, limit)
    _check_birefringence(medium, band, principal, tolerance)


def _band(omega_min: float, omega_max: float, n_band_samples: object) -> np.ndarray:
    """Return the band's sample frequencies, refusing malformed arguments by name."""
    low = positive(omega_min, "omega_min", CrystalError)
    high = positive(omega_max, "omega_max", CrystalError)
    if high <= low:
        msg = f"omega_max must exceed omega_min ({low!r} rad/s), got {omega_max!r}"
        raise CrystalError(msg)
    if (
        isinstance(n_band_samples, bool)
        or not isinstance(n_band_samples, numbers.Integral)
        or n_band_samples < 2
    ):
        msg = f"n_band_samples must be an integer of at least 2, got {n_band_samples!r}"
        raise CrystalError(msg)
    return np.linspace(low, high, int(n_band_samples))


def _angle_limit(cone_half_angle: object, angular_margin: object) -> float:
    """Return ``cone_half_angle + angular_margin``, each refused by name if invalid."""
    # A string or other non-number is refused below, as NaN is.
    cone = (
        float(cone_half_angle)
        if isinstance(cone_half_angle, numbers.Real)
        else math.nan
    )
    if not (math.isfinite(cone) and 0.0 <= cone < math.pi / 2.0):
        msg = (
            "cone_half_angle must be finite and in [0, pi / 2) rad, got "
            f"{cone_half_angle!r}"
        )
        raise CrystalError(msg)
    margin = (
        float(angular_margin) if isinstance(angular_margin, numbers.Real) else math.nan
    )
    if not (math.isfinite(margin) and margin >= 0.0):
        msg = f"angular_margin must be finite and non-negative, got {angular_margin!r}"
        raise CrystalError(msg)
    return cone + margin


def _check_axes(
    medium: CrystalMedium,
    lab_z: np.ndarray,
    band: np.ndarray,
    limit: float,
) -> None:
    """Refuse an optic axis within `limit` of the line of `lab_z` (principal frame)."""

    def _nearest(values: np.ndarray) -> tuple[float, np.ndarray] | None:
        """Return the smallest axis angle and its axis; None if isotropic."""
        axes = _axes(values)
        if axes is None:
            return None
        angles = [_line_angle(axis, lab_z) for axis in axes]
        index = int(np.argmin(angles))
        return angles[index], axes[index]

    def _angle_at(omega: float) -> float:
        nearest = _nearest(medium.principal_permittivity(np.asarray(omega)))
        return 0.0 if nearest is None else nearest[0]

    # Every interval, as a dip of the angle inside one is not announced by the
    # samples beside it; the minimiser returns one local minimum per interval.
    candidates = list(band)
    for lower, upper in itertools.pairwise(band):
        candidates.append(_minimise(_angle_at, float(lower), float(upper)))
    for omega in candidates:
        nearest = _nearest(medium.principal_permittivity(np.asarray(omega)))
        if nearest is None:
            msg = (
                "every direction is an optic axis where the crystal is isotropic: the "
                f"laboratory z axis, direction {_vector(lab_z)}, at omega = "
                f"{float(omega)!r} rad/s"
            )
            raise CrystalError(msg)
        angle, axis = nearest
        if angle <= limit:
            msg = (
                f"an optic axis, direction {_vector(axis)}, lies {angle!r} rad from "
                f"the laboratory z axis at omega = {float(omega)!r} rad/s, within "
                f"cone_half_angle + angular_margin = {limit!r} rad"
            )
            raise CrystalError(msg)


def _check_birefringence(
    medium: CrystalMedium, band: np.ndarray, principal: np.ndarray, tolerance: float
) -> None:
    """Refuse a principal-index difference that vanishes or nears zero in the band.

    A crossing of zero is refused before a point within `tolerance` of it: the
    lowest-frequency crossing, or, if none, the point of least ``|n_a - n_b|``. The
    ordinary pair of a uniaxial medium, stated by one model object for axes 1 and 2,
    is not searched; `principal` (the band samples' values) only words the refusal.
    """
    # (rank, |value|, omega, value, c): a crossing first, the lowest; then the
    # point of least |n_a - n_b|, which is the extremum rather than a point on its
    # flank that is also within the tolerance.
    zeros: list[tuple[int, float, float, float, int]] = []
    for a, b, c in _PAIRS:
        # The stated symmetry, by identity: values equal at the points a check
        # could compare need not be equal between them (SEP 8 section 6.3 part 1).
        if medium.optic_class == "uniaxial" and (a, b) == (0, 1):
            continue
        difference = _index_difference(medium, a, b)
        roots, near = _zeros(difference, band, tolerance)
        zeros.extend((0, 0.0, omega, value, c) for omega, value in roots)
        zeros.extend((1, abs(value), omega, value, c) for omega, value in near)
    if zeros:
        _, _, omega, value, c = min(zeros)
        a, b = (axis for axis in range(3) if axis != c)
        hint = _uniaxial_hint(principal, a, b)
        msg = (
            f"the birefringence n_{a + 1} - n_{b + 1} must not vanish in the band, got "
            f"{value!r} at omega = {omega!r} rad/s (birefringence_tolerance = "
            f"{tolerance!r}), where principal axis {c + 1}, direction "
            f"{_vector(np.eye(3)[c])}, is an optic axis{hint}"
        )
        raise CrystalError(msg)


def _uniaxial_hint(principal: np.ndarray, a: int, b: int) -> str:
    """Return the refusal's hint to state a uniaxial crystal, or "" if it does not fit.

    The hint fits a pair whose two models give equal permittivities, to a relative
    1e-14, at every band sample: most likely one ordinary index passed as two
    distinct objects. Where the pair is not axes 1 and 2, the stated uniaxial case
    needs the axes relabelled first, and the hint says so.
    """
    scale = _EQUAL_TO_ROUNDING * np.max(principal, axis=1)
    if np.any(np.abs(principal[:, a] - principal[:, b]) > scale):
        return ""
    hint = (
        "; if the crystal is uniaxial, pass one model object for principal axes 1 and "
        "2 (CrystalMedium.uniaxial): its optic axis is principal axis 3"
    )
    if (a, b) != (0, 1):
        unique = 3 - a - b
        hint += (
            ", so first relabel the principal axes (index models, chi2 and "
            "orientation together) so that the unique axis, here principal axis "
            f"{unique + 1}, is principal axis 3"
        )
    return hint


def _index_difference(
    medium: CrystalMedium, a: int, b: int
) -> Callable[[float], float]:
    """Return ``n_a - n_b`` as a function of one frequency in rad/s."""

    def _difference(omega: float) -> float:
        values = np.sqrt(medium.principal_permittivity(np.asarray(omega)))
        return float(values[a] - values[b])

    return _difference


def _critical_points(
    difference: Callable[[float], float], band: np.ndarray, sampled: np.ndarray
) -> list[tuple[float, float]]:
    """Return the interior extrema towards zero of `difference`, one per interval.

    Where an interval's ends share the sign ``s``, a zero inside it needs
    ``s (n_a - n_b)`` to reach zero, and its least ``|n_a - n_b|`` is the minimum of
    ``s (n_a - n_b)``; a maximum of it moves away from zero and cannot make either.
    So only that minimum is searched. Where the ends differ in sign, or one is zero,
    the interval holds a zero already. A point no lower than both ends is not an
    interior minimum (the interval is monotone towards one end) and is dropped, so
    that a flank is never named in place of the extremum.
    """
    found: list[tuple[float, float]] = []
    for index in np.flatnonzero(sampled[:-1] * sampled[1:] > 0.0):
        sign = 1.0 if sampled[index] > 0.0 else -1.0
        point = _minimise(
            lambda omega, sign=sign: sign * difference(omega),
            float(band[index]),
            float(band[index + 1]),
        )
        value = difference(point)
        ends = min(sign * sampled[index], sign * sampled[index + 1])
        if sign * value < ends:
            found.append((point, value))
    return found


def _zeros(
    difference: Callable[[float], float], band: np.ndarray, tolerance: float
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Return the crossings of `difference` and its points within `tolerance`.

    Every value comes from `difference` itself, the samples' included, so that a
    sign change seen here is one brentq sees at its bracket's ends. The interior
    extrema join the samples, so that a dip through zero and back inside one
    interval shows as two sign changes. Each pair is ``(omega, value)``.
    """
    sampled = np.array([difference(float(omega)) for omega in band])
    critical = _critical_points(difference, band, sampled)
    nodes = np.concatenate([band, [omega for omega, _ in critical]])
    values = np.concatenate([sampled, [value for _, value in critical]])
    order = np.argsort(nodes, kind="stable")
    nodes, values = nodes[order], values[order]
    roots: list[tuple[float, float]] = []
    for index in np.flatnonzero(values[:-1] * values[1:] <= 0.0):
        root = float(
            brentq(
                difference,
                nodes[index],
                nodes[index + 1],
                xtol=_ROOT_XTOL,
                rtol=_ROOT_RTOL,
            )
        )
        roots.append((root, difference(root)))
    near = [
        (float(omega), float(value))
        for omega, value in zip(nodes, values, strict=True)
        if abs(value) <= tolerance
    ]
    return roots, near


def _minimise(function: Callable[[float], float], lower: float, upper: float) -> float:
    """Return the minimiser's point of `function` on ``[lower, upper]``, rad/s.

    scipy's bounded Brent stops within ``2 (sqrt(eps) |omega| + 1e-5 rad/s)`` of a
    minimum; a minimum's location is no better determined than that anyway, as the
    function is flat to rounding over a width of order ``sqrt(eps)`` about it.
    """
    result = minimize_scalar(function, bounds=(lower, upper), method="bounded")
    if not result.success:
        msg = (
            "the degeneracy search did not converge on the interval "
            f"[{lower!r}, {upper!r}] rad/s: {result.message}"
        )
        raise CrystalError(msg)
    return float(result.x)


def _vector(vector: np.ndarray) -> str:
    """Return a unit vector as ``(x, y, z)`` with each component's repr."""
    return "(" + ", ".join(repr(float(component)) for component in vector) + ")"


GAUGE_RULE: str = "sep8-slow-first-anchor-xyz-1"
"""The identifier of the order and sign rule that output records (SEP 8 section 6.3).

Slow branch first; the anchor at ``q = 0`` signed by its first laboratory component
(``x``, ``y``, ``z``) clearly above half its largest; every sample by its dot product
with the anchor (the module docstring). A table built under another rule carries
another identifier.
"""

_AXES = ("x", "y", "z")


def anchor_signs(
    electric: Float[np.ndarray, "3 2"], *, tolerance: float
) -> Int[np.ndarray, "2"]:
    """Return the sign that fixes each anchor branch's field (SEP 8 6.3 part 3).

    For each column, take the components in the order ``x``, ``y``, ``z``. A
    component whose magnitude lies within `tolerance` (relative to the column's
    largest magnitude) of half the largest is refused, as rounding could put it on
    either side; the first component clearly above half the largest decides, and
    the components after it are not examined, so ``(1, 0.5, 0.5)`` is signed by
    ``x``. The sign is ``+1`` if the deciding component is positive, else ``-1``,
    and multiplying the column by it makes that component positive. The sign
    depends on the column only through the sign of that component, so a reversed
    column gets the reversed sign. Every admitted column gets the sign of its
    first component above half its largest.

    Parameters
    ----------
    electric : numpy.ndarray
        The anchor's field map ``F_E = [e_0 e_1]`` at ``q = 0``, as
        :attr:`ForwardBranches.electric
        <solprop.crystal.branches.ForwardBranches.electric>` holds it, shape (3, 2),
        real and finite; any common scale.
    tolerance : float
        Relative to the column's largest magnitude, the least admitted distance of a
        component's magnitude from half that largest; in ``(0, 1/2)``. SEP 8 gives it
        no value yet (its Appendix E, "Anchor sign tolerance"), so the caller states
        it.

    Returns
    -------
    numpy.ndarray
        The signs ``+1`` or ``-1``, integers, shape (2,).

    Raises
    ------
    CrystalError
        If `electric` is not of shape (3, 2), real and finite, or `tolerance` is not
        in ``(0, 1/2)``; naming the branch, if a column vanishes (its largest
        magnitude zero or subnormal); and, naming the branch, the component and its
        value, if a component before the deciding one has a magnitude within
        `tolerance` of the one-half threshold, where rounding could decide the sign.
        A ``z`` component is never refused: the largest component is clearly above
        the threshold, so the decider comes no later than ``z``.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal import anchor_signs
    >>> electric = np.array([[0.3, -0.6], [-0.9, 0.8], [0.2, 0.1]])
    >>> anchor_signs(electric, tolerance=1e-3)  # y decides column 0, x column 1
    array([-1, -1])
    """
    field = real_finite(electric, "electric", CrystalError, expected=(3, 2))
    tolerance = _fraction(tolerance, "tolerance", upper=0.5)
    magnitude = np.abs(field)
    largest = np.max(magnitude, axis=0)
    vanishing = largest < np.finfo(np.float64).tiny
    if np.any(vanishing):
        branch = int(np.flatnonzero(vanishing)[0])
        msg = (
            f"anchor branch {branch}'s field must not vanish, got a largest magnitude "
            f"of {float(largest[branch])!r}"
        )
        raise CrystalError(msg)
    # Half of a binary64 number is exact, so the threshold carries no rounding.
    distance = magnitude - 0.5 * largest
    near = np.abs(distance) <= tolerance * largest
    # The largest itself is clearly above half (by half, against a tolerance below
    # it), so every column has a decider.
    decider = np.argmax(distance > tolerance * largest, axis=0)
    for branch in range(2):
        before = near[: decider[branch], branch]
        if np.any(before):
            row = int(np.flatnonzero(before)[0])
            msg = (
                f"anchor branch {branch}'s {_AXES[row]} component must not lie within "
                f"tolerance={tolerance!r} (relative) of half the largest magnitude "
                f"{float(largest[branch])!r}, got {float(field[row, branch])!r}"
            )
            raise CrystalError(msg)
    deciding = field[decider, np.arange(2)]
    return np.where(deciding > 0.0, 1, -1)


def apply_gauge(
    branches: ForwardBranches,
    anchor: ForwardBranches,
    *,
    anchor_tolerance: float,
    sign_bound: float,
    admitted: Bool[np.ndarray, "..."] | None = None,
) -> ForwardBranches:
    r"""Return `branches` signed by the rule :data:`GAUGE_RULE` (SEP 8 6.3 parts 2-4).

    Each column of `electric` and `magnetic` is multiplied by ``+1`` or ``-1``, both
    by the same, so that ``e_j . e_j^a > 0``, where ``e_j^a`` is the anchor's column
    ``j`` signed by :func:`anchor_signs`. The roots and the order are kept: branch 0
    is the slow one, as :func:`~solprop.crystal.branches.forward_branches` returns it,
    which is continuous over the domain only where the degeneracy check
    (:func:`check_no_degeneracy`) has passed; where the roots cross, slow-first swaps
    the branches' labels, and this rule assumes that the check has excluded it.

    Only ``+-1`` multiplies the fields, which is exact, so two tables that differ by
    the eigensolver's signs alone, the anchor's included, give identical arrays. The
    result is idempotent, and the anchor's own sample, if it is in `branches`, takes
    the anchor's signed fields.

    On a table with a sample mask (SEP 8 section 4.5), as
    :func:`~solprop.crystal.branches.masked_branches` returns it, pass the mask as
    `admitted`: a sample off it carries no field, so it is neither checked (beyond
    the shape, type and finiteness of the whole table) nor judged against
    `sign_bound`, and it is returned unchanged.

    Parameters
    ----------
    branches : ForwardBranches
        The branches of every sample, as
        :func:`~solprop.crystal.branches.forward_branches` returns them, any leading
        shape: real and finite, slow first (``k_z[..., 0] >= k_z[..., 1]``), every
        electric column nonvanishing, every column pair carrying a positive axial
        flux, ``e_x h_y - e_y h_x > 0``, and ``omega`` positive.
    anchor : ForwardBranches
        The branches of the anchor, the single grid sample at ``q = 0`` (SEP 8
        section 6.3 part 3): ``k_z`` of shape (2,), ``electric`` and ``magnetic`` of
        shape (3, 2), ``omega``, ``k_x`` and ``k_y`` of shape (), with the conditions
        on `branches`. ``q = 0`` is checked on the coordinates the table records:
        ``k_x == 0`` and ``k_y == 0`` exactly, with no tolerance, as the anchor is
        the grid sample at ``q = 0``. It is the grid sample at the anchor's
        frequency bin (SEP 8 section 6.3 part 3).
    anchor_tolerance : float
        The `tolerance` of :func:`anchor_signs`, in ``(0, 1/2)``; SEP 8 gives it no
        value yet (Appendix E, "Anchor sign tolerance").
    sign_bound : float
        The least admitted ``|e_j . e_j^a| / (|e_j| |e_j^a|)``, in ``(0, 1)``; SEP 8
        gives it no value yet (Appendix E, "Sign ambiguity bound").
    admitted : numpy.ndarray or None
        The samples to check and sign, boolean, of the leading shape of `branches`
        (``k_z.shape[:-1]``), as :attr:`MaskedBranches.admitted
        <solprop.crystal.branches.MaskedBranches.admitted>` holds it. None, the
        default, admits every sample.

    Returns
    -------
    ForwardBranches
        `branches` with each admitted column's sign fixed, read-only arrays of the
        same shapes; ``k_z``, ``omega``, ``k_x`` and ``k_y`` are copies of
        `branches`' own, and a sample off `admitted` is returned unchanged.

    Raises
    ------
    CrystalError
        If a threshold is outside its range; if an array of `branches` or `anchor`
        has the wrong shape or is complex or not finite; if `admitted` is not a
        boolean array of the leading shape; naming the first offending admitted
        sample in C order (its index in the leading shape) and the branch where one
        applies, if the table is not slow first, an electric column vanishes, a
        column pair's axial flux is not positive or ``omega`` is not positive;
        naming ``k_x`` and ``k_y``, if the anchor is not at ``q = 0`` exactly; as
        :func:`anchor_signs`.
    SignAmbiguityError
        A :class:`~solprop.exceptions.CrystalError`, naming and carrying the branch,
        the sample and the cosine, if ``|e_j . e_j^a| / (|e_j| |e_j^a|)`` is below
        `sign_bound` at an admitted sample, where the sign would be ambiguous.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import (
    ...     ForwardBranches, apply_gauge, forward_branches)
    >>> omega = np.array(2 * np.pi * C / 8e-7)
    >>> rotation = np.array(  # a uniaxial crystal cut at 0.5 rad, illustrative
    ...     [[np.cos(0.5), 0.0, -np.sin(0.5)], [0.0, 1.0, 0.0],
    ...      [np.sin(0.5), 0.0, np.cos(0.5)]])
    >>> eps = rotation @ np.diag([2.72, 2.72, 2.55]) @ rotation.T
    >>> eps = 0.5 * (eps + eps.T)
    >>> def solve(k_x):
    ...     return forward_branches(eps, omega, k_x, np.zeros_like(k_x),
    ...                             separation_margin=1e-3)
    >>> anchor, table = solve(np.array(0.0)), solve(np.linspace(-1e6, 1e6, 5))
    >>> thresholds = dict(anchor_tolerance=1e-3, sign_bound=0.5)  # illustrative
    >>> gauged = apply_gauge(table, anchor, **thresholds)
    >>> reversed_table = ForwardBranches(
    ...     table.k_z, -table.electric, -table.magnetic,
    ...     table.omega, table.k_x, table.k_y)
    >>> again = apply_gauge(reversed_table, anchor, **thresholds)
    >>> bool(np.array_equal(gauged.electric, again.electric))
    True
    """
    sign_bound = _fraction(sign_bound, "sign_bound", upper=1.0)
    _check_arrays(anchor, "anchor", ())
    _check_samples(anchor, "anchor", np.ones((), dtype=bool))
    leading = np.shape(branches.k_z)[:-1]
    _check_arrays(branches, "branches", leading)
    judged = _admitted(admitted, leading)
    _check_samples(branches, "branches", judged)
    # Exactly: the table records the q it was solved at, and the anchor is the grid
    # sample at q = 0, so no tolerance is needed or wanted.
    if not (anchor.k_x == 0.0 and anchor.k_y == 0.0):
        msg = (
            "anchor must be a sample at q = 0, got anchor.k_x = "
            f"{float(anchor.k_x)!r} rad/m and anchor.k_y = {float(anchor.k_y)!r} rad/m"
        )
        raise CrystalError(msg)
    signed_anchor = anchor.electric * anchor_signs(
        anchor.electric, tolerance=anchor_tolerance
    )

    # Reversing e_j reverses each product and the sum exactly, so the sign below and
    # the cosine's magnitude do not depend on the eigensolver's sign. On the admitted
    # samples both norms are above the least normal number (_check_samples), so the
    # division is safe; off them it is not made, as their fields may be zero.
    on_mask = np.broadcast_to(judged[..., None], np.shape(branches.k_z))
    dot = np.einsum("...ij,ij->...j", branches.electric, signed_anchor)
    norms = np.linalg.norm(branches.electric, axis=-2) * np.linalg.norm(
        signed_anchor, axis=-2
    )
    # Off the mask the cosine stays 1, which the bound never refuses.
    cosine = np.ones_like(dot)
    np.divide(dot, norms, out=cosine, where=on_mask)
    ambiguous = np.abs(cosine) < sign_bound
    if np.any(ambiguous):
        index, branch = _first(ambiguous)
        value = float(cosine[*index, branch])
        msg = (
            f"branch {branch} at sample {index} must have |e_j . e_j^a| / "
            f"(|e_j| |e_j^a|) of at least sign_bound={sign_bound!r}, where its sign is "
            f"unambiguous, got {value!r}"
        )
        raise SignAmbiguityError(msg, sample=index, branch=branch, cosine=value)
    # Off the mask the sign is +1, which returns the sample unchanged in every bit.
    signs = np.where((dot > 0.0) | ~on_mask, 1.0, -1.0)[..., None, :]
    # Bit for bit, signed zeros included: an input (sigma e) with sigma = +-1 gets the
    # sign sigma sign(d), and (sigma e) (sigma sign(d)) is e sign(d) in every bit, as
    # the sign of a product of zeros is the product of the signs.
    electric = branches.electric * signs
    magnetic = branches.magnetic * signs
    # Copies, so that a table built by hand from writeable arrays cannot change the
    # result afterwards, nor the caller's arrays be frozen.
    kept = [np.array(array, dtype=np.float64) for array in _coordinates(branches)]
    for array in (electric, magnetic, *kept):
        array.setflags(write=False)
    k_z, omega, k_x, k_y = kept
    return ForwardBranches(
        k_z=k_z, electric=electric, magnetic=magnetic, omega=omega, k_x=k_x, k_y=k_y
    )


def _coordinates(table: ForwardBranches) -> tuple[np.ndarray, ...]:
    """Return a table's arrays other than the fields: k_z, omega, k_x and k_y."""
    return table.k_z, table.omega, table.k_x, table.k_y


def _admitted(admitted: object, leading: tuple[int, ...]) -> np.ndarray:
    """Return the samples to judge, of shape `leading`, refusing a malformed mask.

    A mask of another dtype or shape is refused rather than converted or broadcast,
    which would select samples silently.
    """
    if admitted is None:
        return np.ones(leading, dtype=bool)
    if not (isinstance(admitted, np.ndarray) and admitted.dtype == np.bool_):
        kind = type(admitted).__name__
        if isinstance(admitted, np.ndarray):
            kind += f" of dtype {admitted.dtype}"
        msg = f"admitted must be a numpy array of dtype bool, got {kind}"
        raise CrystalError(msg)
    shape(admitted.shape, leading, "admitted", CrystalError)
    return admitted


def _fraction(value: float, name: str, *, upper: float) -> float:
    """Return `value` as a float in ``(0, upper)``, or refuse it by name."""
    number = positive(value, name, CrystalError)
    if number >= upper:
        msg = f"{name} must be below {upper!r}, got {value!r}"
        raise CrystalError(msg)
    return number


def _check_arrays(table: ForwardBranches, name: str, leading: tuple[int, ...]) -> None:
    """Refuse a table whose arrays are not real, finite and of the expected shapes.

    The shapes are ``leading + (2,)``, ``leading + (3, 2)`` and ``leading``
    (``omega``, ``k_x``, ``k_y``). This holds for every sample, on a mask or off it,
    so that no NaN or Inf passes through.
    """
    for field, expected in (
        ("k_z", (*leading, 2)),
        ("electric", (*leading, 3, 2)),
        ("magnetic", (*leading, 3, 2)),
        ("omega", leading),
        ("k_x", leading),
        ("k_y", leading),
    ):
        real_finite(
            getattr(table, field), f"{name}.{field}", CrystalError, expected=expected
        )


def _check_samples(table: ForwardBranches, name: str, judged: np.ndarray) -> None:
    """Refuse a table's first offending sample among `judged`, by name and index.

    ``omega`` positive; slow first; every electric column above the least normal
    number in norm; every column pair with a positive axial flux
    ``e_x h_y - e_y h_x``, which an ``h`` reversed without its ``e`` would turn
    negative. `judged` is boolean, of the table's leading shape.
    """
    per_branch = judged[..., None]
    non_positive = judged & ~(table.omega > 0.0)
    if np.any(non_positive):
        index, _ = _first(non_positive[..., None])
        msg = (
            f"{name}.omega must be positive, got {float(table.omega[index])!r} rad/s "
            f"at sample {index}"
        )
        raise CrystalError(msg)
    fast_first = judged & (table.k_z[..., 0] < table.k_z[..., 1])
    if np.any(fast_first):
        index, _ = _first(fast_first[..., None])
        msg = (
            f"{name} must be slow first, k_z[..., 0] >= k_z[..., 1], got "
            f"{table.k_z[index]!r} rad/m at sample {index}"
        )
        raise CrystalError(msg)
    norm = np.linalg.norm(table.electric, axis=-2)
    vanishing = per_branch & (norm < np.finfo(np.float64).tiny)
    if np.any(vanishing):
        index, branch = _first(vanishing)
        msg = (
            f"{name}.electric's branch {branch} at sample {index} must not vanish, "
            f"got a norm of {float(norm[*index, branch])!r}"
        )
        raise CrystalError(msg)
    e, h = table.electric, table.magnetic
    flux = e[..., 0, :] * h[..., 1, :] - e[..., 1, :] * h[..., 0, :]
    backward = per_branch & ~(flux > 0.0)
    if np.any(backward):
        index, branch = _first(backward)
        msg = (
            f"{name} branch {branch} at sample {index} must carry a positive axial "
            f"flux e_x h_y - e_y h_x, got {float(flux[*index, branch])!r} S"
        )
        raise CrystalError(msg)


def _first(flagged: np.ndarray) -> tuple[tuple[int, ...], int]:
    """Return the first flagged sample's index and branch, `flagged` (..., 2)."""
    *sample, branch = np.unravel_index(int(np.flatnonzero(flagged)[0]), flagged.shape)
    return tuple(int(i) for i in sample), int(branch)
