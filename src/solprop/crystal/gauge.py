# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""The optic axes of a crystal and the degeneracy check (SEP 8 section 6.3 part 1).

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
"""

import math
import numbers
from collections.abc import Callable

import numpy as np
from jaxtyping import Float
from scipy.optimize import brentq, minimize_scalar

from solprop._validation import finite, positive, shape
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.exceptions import CrystalError

__all__ = ["check_no_degeneracy", "optic_axes"]

_EQUAL_TO_ROUNDING = 1e-14
"""Relative difference of two principal permittivities treated as equality.

A uniaxial model returns its two ordinary values from one model, equal exactly, or
from two equal ones, equal to a few roundings (about 1e-16); a physical birefringence
is above 1e-8. 1e-14 tells the two apart with room on both sides.
"""

_ROOT_RTOL = 4.0 * np.finfo(float).eps
"""brentq's relative stopping tolerance on a frequency: scipy's least."""

_ROOT_XTOL = 1.0
"""brentq's absolute stopping tolerance, rad/s: below ``_ROOT_RTOL omega`` for any
optical frequency, so the relative one decides."""

_PAIRS = ((0, 1, 2), (0, 2, 1), (1, 2, 0))
"""The three principal-index differences, ``(a, b, c)`` for ``n_a - n_b``, with ``c``
the axis that is an optic axis where they are equal."""


def optic_axes(
    principal_permittivity: Float[np.ndarray, "3"],
) -> Float[np.ndarray, "n_axes 3"]:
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
        One unit vector per axis in the principal frame, shape (n_axes, 3): one row
        for a uniaxial tensor, two for a biaxial one. Each stands for its line; the
        opposite direction is the same axis.

    Raises
    ------
    CrystalError
        If `principal_permittivity` is not of shape (3,), finite and positive, or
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
    values = np.asarray(principal_permittivity, dtype=np.float64)
    shape(values.shape, (3,), "principal_permittivity", CrystalError)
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
        axis, at a sample or at a minimum of its angle between samples: beside each
        sampled local minimum of the smallest axis angle, each of the two sample
        intervals is searched by scipy's bounded Brent minimiser; or
    (b) a principal-index difference ``n_a - n_b`` vanishes in the band. Its
        critical points are searched by the bounded minimiser on each interval
        beside a sample where the finite-difference slope changes sign (of the
        difference beside a minimum, of its negative beside a maximum), and on the
        two edge intervals (towards zero from the edge's sign). The refined points
        join the samples, and every sign change between adjacent points is refined
        to its zero by :func:`scipy.optimize.brentq`; a critical point or band edge
        with ``|n_a - n_b| <= birefringence_tolerance`` counts as a zero too. Two
        principal permittivities equal to a relative 1e-14 at every sample and
        every interval midpoint are the symmetry of a uniaxial crystal rather than
        a crossing: its optic axis is the third principal axis, which (a) checks.

    **What the search cannot see.** Each search uses the sampled values and the
    minimiser's result in the intervals named above, and nothing else. A zero of
    ``n_a - n_b``, or an axis's approach to the cone, inside an interior sample
    interval is therefore missed when the samples show no extremum beside that
    interval: in (b), when the finite-difference slopes of the interval and of both
    its neighbours share one sign, as they can around two zeros close together; in
    (a), when neither end of the interval is a sampled local minimum of the axis
    angle. It is also missed when a searched interval holds more than one local
    minimum and the minimiser, which returns one, settles in another. The search
    is therefore not a proof for an arbitrary index model, and `n_band_samples` is
    to be chosen against the model's structure (SEP 8 Appendix E).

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
        (as :meth:`CrystalMedium.principal_permittivity`); naming the degenerate
        wave normal as a principal-frame unit vector and the frequency, if (a) or
        (b) holds; and, naming the laboratory ``z`` axis, if the crystal is
        isotropic at a frequency the check evaluates, so that every direction is an
        optic axis.

    Notes
    -----
    **How the thresholds bound the root separation.** The forward pair is
    flux-orthogonal only to about ``eps ||K|| / gap``, where ``gap`` is the
    separation of the two forward roots (:func:`~solprop.crystal.forward_branches`);
    this check is what keeps the gap from closing. At ``q = 0``,
    ``k_z = n omega / c`` and the module docstring's exact Fresnel result gives

    .. math::

        \frac{\text{gap}}{\omega/c} = n_1 - n_2
        = \frac{n_1^2 n_2^2}{n_1 + n_2}\,|\eta_a - \eta_c|\,
          \sin\theta_1\sin\theta_2
        \approx \frac{n^3}{2}\,|\eta_a - \eta_c|\,\sin\theta_1\sin\theta_2 ,

    with ``theta_j`` the angles from the wave normal to the two axes; away from
    ``q = 0`` the leading order is the same, with corrections of the order of the
    squared cone angle. Every wave normal of the cone lies at least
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
    >>> medium = CrystalMedium(
    ...     permittivity=(constant(1.66), constant(1.66), constant(1.55)),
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


def _angle_limit(cone_half_angle: float, angular_margin: float) -> float:
    """Return ``cone_half_angle + angular_margin``, each refused by name if invalid."""
    cone = float(cone_half_angle)
    if not (math.isfinite(cone) and 0.0 <= cone < math.pi / 2.0):
        msg = (
            "cone_half_angle must be finite and in [0, pi / 2) rad, got "
            f"{cone_half_angle!r}"
        )
        raise CrystalError(msg)
    margin = float(angular_margin)
    if not (math.isfinite(margin) and margin >= 0.0):
        msg = f"angular_margin must be finite and non-negative, got {angular_margin!r}"
        raise CrystalError(msg)
    return cone + margin


def _local_minima(values: np.ndarray) -> np.ndarray:
    """Return the indices of sampled local minima, a plateau's interior excluded.

    A minimum is no higher than either neighbour and lower than one; a band edge
    has one neighbour. On a plateau, where no sample can say where a minimum is,
    only its ends qualify.
    """
    padded = np.concatenate([[np.inf], values, [np.inf]])
    left, right = padded[:-2], padded[2:]
    minimum = (
        (values <= left) & (values <= right) & ((values < left) | (values < right))
    )
    return np.flatnonzero(minimum)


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

    sampled = np.array([_angle_at(omega) for omega in band])
    candidates = list(band)
    for index in _local_minima(sampled):
        # One interval at a time: the minimiser returns one local minimum.
        for lower, upper in ((index - 1, index), (index, index + 1)):
            if lower >= 0 and upper < band.size:
                candidates.append(
                    _minimise(_angle_at, float(band[lower]), float(band[upper]))
                )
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
    """Refuse a zero of a principal-index difference in the band, the lowest first."""
    # The uniaxial symmetry is judged at the samples and the interval midpoints, so
    # that a pair equal at every sample but apart between them is not skipped.
    midpoints = 0.5 * (band[:-1] + band[1:])
    judged = np.concatenate([principal, medium.principal_permittivity(midpoints)])
    scale = _EQUAL_TO_ROUNDING * np.max(judged, axis=1)
    zeros: list[tuple[float, float, int]] = []
    for a, b, c in _PAIRS:
        if np.all(np.abs(judged[:, a] - judged[:, b]) <= scale):
            continue
        difference = _index_difference(medium, a, b)
        for omega, value in _zeros(difference, band, tolerance):
            zeros.append((omega, value, c))
    if zeros:
        omega, value, c = min(zeros)
        a, b = (axis for axis in range(3) if axis != c)
        msg = (
            f"the birefringence n_{a + 1} - n_{b + 1} must not vanish in the band, got "
            f"{value!r} at omega = {omega!r} rad/s (birefringence_tolerance = "
            f"{tolerance!r}), where principal axis {c + 1}, direction "
            f"{_vector(np.eye(3)[c])}, is an optic axis"
        )
        raise CrystalError(msg)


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
) -> list[float]:
    """Return the minimiser's extrema of `difference` in the intervals it searches.

    Beside each sample where the finite-difference slope changes sign, each of the
    two intervals separately, as the minimiser returns one local minimum; and the
    two edge intervals, whose extremum has a slope on one side only, towards zero
    from the edge's sign.
    """
    searches: list[tuple[float, int]] = []
    slope = np.diff(sampled) / np.diff(band)
    rising = (slope[:-1] < 0.0) & (slope[1:] >= 0.0)
    falling = (slope[:-1] > 0.0) & (slope[1:] <= 0.0)
    for index in np.flatnonzero(rising | falling):
        sign = 1.0 if rising[index] else -1.0
        searches.extend([(sign, int(index)), (sign, int(index) + 1)])
    for lower, edge in ((0, 0), (band.size - 2, band.size - 1)):
        searches.append((1.0 if sampled[edge] >= 0.0 else -1.0, lower))
    return [
        _minimise(
            lambda omega, sign=sign: sign * difference(omega),
            float(band[lower]),
            float(band[lower + 1]),
        )
        for sign, lower in searches
    ]


def _zeros(
    difference: Callable[[float], float], band: np.ndarray, tolerance: float
) -> list[tuple[float, float]]:
    """Return the zeros of `difference` the search finds, with its value there.

    Every value comes from `difference` itself, the samples' included, so that a
    sign change seen here is one brentq sees at its bracket's ends. The refined
    critical points join the samples, so that a dip through zero and back inside
    one interval shows as two sign changes.
    """
    sampled = np.array([difference(float(omega)) for omega in band])
    critical = _critical_points(difference, band, sampled)
    critical_values = [difference(omega) for omega in critical]
    nodes = np.concatenate([band, critical])
    values = np.concatenate([sampled, critical_values])
    order = np.argsort(nodes, kind="stable")
    nodes, values = nodes[order], values[order]
    found: list[tuple[float, float]] = []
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
        found.append((root, difference(root)))
    near = [
        *zip(critical, critical_values, strict=True),
        (float(band[0]), float(sampled[0])),
        (float(band[-1]), float(sampled[-1])),
    ]
    return found + [(omega, value) for omega, value in near if abs(value) <= tolerance]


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
