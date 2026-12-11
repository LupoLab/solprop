# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""The phase-matching helper (SEP 8 sections 4.7 and 5.4).

:func:`crystal_phase_matching` finds the polar angles at which a collinear three-wave
process, ``omega_3 = omega_1 + omega_2``, is phase matched in a crystal, with the
walk-off, group delay and angular sensitivity of each zero. It is what a user calls
before setting up a run, and it uses the same forward-branch solver as the run.

**The mismatch.** At ``q = 0`` and the orientation
:meth:`~solprop.crystal.medium.CrystalOrientation.from_wave_normal`
``(theta, phi)``, wave ``r`` travels on branch ``b_r`` (0 slow, 1 fast) with the
axial wavenumber ``k_z^(r)``, and

.. math::

    \Delta k(\theta) = k_z^{(3)} - k_z^{(1)} - k_z^{(2)}.

It is built from the roots alone, which are well conditioned at every gap. Branches
named by root order are continuous in ``theta`` (the slow root is the larger of two
continuous functions) even where the two cross at an optic axis; branches named by a
polarisation label (:mod:`~solprop.crystal.labels`) follow one wave through the
crossing. The fields of one branch are not well conditioned: near a degeneracy their
condition number is ``||K|| / gap`` (gap the distance between the two forward roots).
The walk-off uses them, and so does the choice of root of a labelled branch.

**Walk-off.** Section 4.7 shows that ``S_perp / S_z = -grad_q k_z``: the Poynting
vector ``S = Re(E x H^*) / 2`` is normal to the wavenumber surface. At ``q = 0`` the
wavevector lies along the laboratory ``z`` axis and the branch fields are real, so the
walk-off angle is ``rho = atan2(|S_perp|, S_z)`` with ``S = e x h / 2``. It is an
unsigned angle in ``[0, pi / 2)``; the direction of ``S_perp`` is not reported. In a
uniaxial crystal, ``tan rho = (n^2 / 2) sin(2 theta) (n_e^-2 - n_o^-2)`` for the
extraordinary wave and zero for the ordinary one.

**Derivatives.** The group delay ``d k_z / d omega`` at fixed ``theta`` and the slope
``d Delta k / d theta`` are centred differences, of relative step ``1e-5`` in
``omega`` and of ``1e-5`` rad in ``theta``. For a model smooth on the scale of the
frequency the truncation is of order ``1e-10`` relative; the rounding of the roots,
about ``1e-14`` of ``k``, adds of order ``1e-9`` relative after division by the step.
The curvature ``d^2 Delta k / d theta^2`` is a centred second difference of step
``1e-3`` rad; its rounding grows as the inverse square of the step, and in the tested
cases it is accurate to about ``1e-6`` relative (see ``_CURVATURE_STEP``).

**Tolerance.** The tangential tolerance is ``tangential_fraction * pi / length``. With
the coherence length ``pi / |Delta k|`` (SEP 8 section 6.8), ``pi / L`` is the residual
whose coherence length is the crystal's length ``L``. SEP 8 sets no fraction (Appendix
E), so the caller gives it.
"""

import math
import numbers
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from jaxtyping import Float
from scipy.optimize import brentq, minimize_scalar

from solprop._validation import finite, positive
from solprop.constants import C
from solprop.crystal.branches import ForwardBranches, forward_branches
from solprop.crystal.labels import BranchLabel, label_rule, root_of_label
from solprop.crystal.medium import CrystalMedium, CrystalOrientation
from solprop.exceptions import CrystalError

__all__ = ["PhaseMatch", "crystal_phase_matching"]

_PLANE_TOLERANCE = 1e-12
"""Largest ``|sin phi|`` or ``|cos phi|`` taken as a principal plane (biaxial medium).

A rounding constant, as in :mod:`~solprop.crystal.labels`: ``cos(pi / 2)`` is 6e-17.
The principal axis normal to the plane then has a laboratory ``z`` component of at
most ``sin theta`` times it, within the labels' own tolerance of the same value, so the
helper's test and the rule's agree.
"""

_LABELS: tuple[BranchLabel, ...] = (
    "ordinary",
    "extraordinary",
    "in_plane",
    "out_of_plane",
)
"""Every branch label, in the order of :data:`~solprop.crystal.labels.BranchLabel`."""

_LABEL_OF: dict[str, BranchLabel] = {label: label for label in _LABELS}
"""Each label by its name, to look a caller's string up as a label."""

_SEPARATION_MARGIN = 1e-3
"""The separation margin passed to the solver, in units of ``omega / c``.

At ``q = 0`` the forward and backward roots are ``+-n omega / c``, separated by at
least ``2 n_fast``, so the margin never binds for a crystal with an index above
5e-4; the solver's interface requires one. It is not the mask's margin of SEP 8
Appendix E, which concerns oblique ``q``.
"""

_ROOT_XTOL = 1e-12
"""brentq's absolute stopping tolerance on an angle, rad.

About the attainable floor: the rounding of ``Delta k`` (about 1e-14 of ``k``)
divided by a typical slope (1e-2 to 1e-1 of ``k`` per rad) moves a root by 1e-13 to
1e-12 rad.
"""

_ROOT_RTOL = 4.0 * np.finfo(float).eps
"""brentq's relative stopping tolerance on an angle: scipy's least."""

_MINIMISER_XATOL = 1e-12
"""The bounded Brent minimiser's absolute tolerance, rad.

It stops within ``2 (sqrt(eps) |theta| + xatol / 3)`` of a minimum, so its relative
term, about 1.5e-8 rad per rad, decides; a minimum is no better located than that,
as the mismatch is flat to rounding over a comparable width about it.
"""

_OMEGA_STEP = 1e-5
"""The relative step of the group delay's centred difference.

Truncation ``h^2 omega^2 |k'''| / 6`` is of order 1e-10 relative for a model smooth
on the scale of ``omega``; rounding ``sigma / (2 h omega k')`` with ``sigma`` about
1e-14 ``k`` is of order 1e-9 relative.
"""

_ROOT_ROUNDING = 64
"""Roundings of ``eps ||K||`` in one forward root, ``K`` the scaled Berreman matrix.

LAPACK's backward error on the 4 x 4 eigenproblem, the SVD of the forward subspace and
the 2 x 2 Cholesky and ``eigh`` steps is a modest ``p(n) eps ||K||`` each (``p`` of
order ten for ``n <= 4``), and forming ``(K - b_0)(K - b_1)`` and the Ritz projection
adds a few tens of roundings: 64 bounds their sum with a margin. It is the bound the
crystal tests use for the solver's roots; measured, ``Delta k`` rounds to about
1/30 of it.
"""

_THETA_STEP = 1e-5
"""The step of the slope's centred difference in ``theta``, rad.

Truncation ``h^2 |Delta k'''| / 6`` and rounding ``sigma / h`` (``sigma`` about 1e-14
``k``) balance near 1e-5 rad for ``|Delta k'''|`` of order ``k`` times the
birefringence; the rounding is then about 1e-9 of ``k`` per rad, the truncation less.
"""

_CURVATURE_STEP = 1e-3
"""The step of the curvature's centred second difference in ``theta``, rad.

The second difference ``(Delta k(theta + h) - 2 Delta k(theta) + Delta k(theta - h))
/ h^2`` has the rounding ``4 sigma / h^2`` (three values, each within ``sigma``, with
weights of total magnitude 4) and the truncation ``h^2 |Delta k''''| / 12``; they
balance at ``h^4 = 48 sigma / |Delta k''''|``. For SHG of 1 um light ``sigma`` (the
bound of ``_Process.rounding``) is about 1e-6 rad/m, and ``|Delta k''''|``, of order
``k`` times the birefringence, is 3.4e6 to 8.4e6 rad/m in the tested uniaxial cases.
The balance then lies at 1.5e-3 to 1.9e-3 rad, and at 0.7e-3 to 0.8e-3 rad for the
measured rounding of ``Delta k``, about 1/30 of ``sigma``. Between them, ``h = 1e-3``
rad bounds the rounding by about 4 rad/m and the truncation by 0.3 to 0.7 rad/m:
1e-6 to 3e-6 of the curvatures there (1.5e6 to 4.2e6 rad/m per rad^2). At the balance
step the error is of order ``sqrt(eps / B)`` relative for a birefringence ``B``; at this
fixed step it is that only where the balance lies near 1e-3 rad, as in the cases
above, and larger elsewhere. The error is absolute, so it is large relative to a
curvature that nearly vanishes.
"""


@dataclass(frozen=True)
class PhaseMatch:
    """One zero, or near zero, of the mismatch ``Delta k(theta)`` (SEP 8 section 5.4).

    Attributes
    ----------
    theta : float
        The polar angle of the wave normal from principal axis 3, rad.
    kind : {"crossing", "tangential", "endpoint", "near_miss"}
        "crossing", a sign change of ``Delta k`` refined to its zero; "tangential", a
        critical point of ``Delta k`` at which ``|Delta k|`` is at most the tolerance
        ``tangential_fraction * pi / length`` (non-critical phase matching, where
        ``Delta k`` touches zero); "endpoint", an end of the interval at which
        ``|Delta k|`` is at most the tolerance, with no crossing or tangential zero
        between it and the nearest scan sample beyond the tolerance on its side, or
        the far end of the interval if no sample lies beyond it (a zero just beyond
        the end, or one the scan does not resolve);
        "near_miss", a critical point at which ``Delta k`` approaches zero but stays
        beyond the tolerance, reported with its residual.
    mismatch : float
        ``Delta k`` at `theta`, rad/m: the residual of a zero, or the closest approach
        of a near miss.
    branches : tuple of int
        The root index of each wave at `theta`, 0 (slow) or 1 (fast): as requested
        for an integer triple, and the root each label selects at `theta` for a
        labelled one. Where a wave's two roots coincide (an optic axis of its
        frequency) its index is arbitrary.
    labels : tuple of str or None
        The polarisation label of each wave, as requested, or None for an integer
        triple.
    walk_off : tuple of float
        The angle between the Poynting vector and the wavevector of each wave, rad,
        unsigned, in ``[0, pi / 2)``.
    group_delay : tuple of float
        ``d k_z / d omega`` of each wave at fixed `theta`, s/m.
    mismatch_slope : float
        ``d Delta k / d theta`` at `theta`, rad/m per rad: the angular sensitivity.
    mismatch_curvature : float
        ``d^2 Delta k / d theta^2`` at `theta`, rad/m per rad^2, a centred second
        difference of step 1e-3 rad. It sets the angular acceptance at a tangential
        (noncritical) zero, where the slope vanishes. At a kink of root-order
        branches (an optic axis in a biaxial principal plane), or within a step of
        one, the value is meaningless: ``Delta k`` has no second derivative there.
    """

    theta: float
    kind: Literal["crossing", "tangential", "endpoint", "near_miss"]
    mismatch: float
    branches: tuple[int, int, int]
    labels: tuple[BranchLabel, BranchLabel, BranchLabel] | None
    walk_off: tuple[float, float, float]
    group_delay: tuple[float, float, float]
    mismatch_slope: float
    mismatch_curvature: float


def crystal_phase_matching(
    medium: CrystalMedium,
    *,
    omega_pair: tuple[float, float],
    branches: tuple[int, int, int] | tuple[BranchLabel, BranchLabel, BranchLabel],
    interval: tuple[float, float],
    phi: float = 0.0,
    length: float,
    tangential_fraction: float,
    n_scan: int,
) -> tuple[PhaseMatch, ...]:
    r"""Return the phase-matching angles of a collinear three-wave process.

    For ``omega_3 = omega_1 + omega_2`` and wave ``r`` on branch ``branches[r]``
    (a root index, or a polarisation label that selects one),
    the mismatch is ``Delta k(theta) = k_z^(3) - k_z^(1) - k_z^(2)`` at ``q = 0``
    in the orientation ``CrystalOrientation.from_wave_normal(theta, phi)`` (SEP 8
    section 4.7). Following section 5.4, the helper returns every zero of
    ``Delta k`` that it resolves. A value of ``Delta k`` has a sign only where it
    exceeds the rounding bound ``sigma`` (see `tangential_fraction`); below it,
    rounding could give either sign. The tangential tolerance,
    ``tangential_fraction * pi / length``, only classifies critical points and the
    ends of the interval: it never merges or hides a resolved sign change. The
    helper

    1. samples ``Delta k`` at `n_scan` equally spaced angles, ends included, and
       one step beyond each end, and refines each sign change between the
       interval's signed samples to a zero with :func:`scipy.optimize.brentq` (a
       "crossing");
    2. searches the two steps about every sample, the interval's ends included,
       for the extremum of ``Delta k`` towards zero with scipy's bounded Brent
       minimiser, unless the two ends of that bracket are signed and of opposite
       signs (a bracket with no signed end is searched both ways); an extremum
       counts only if ``Delta k`` there departs from both ends of its bracket by
       more than ``2 sigma``, so a ``Delta k`` independent of ``theta`` has none.
       An extremum beyond zero by more than ``sigma`` is not reported: it joins
       the samples of step 1, so that the zeros beside it, both or the one inside
       the interval, are crossings. An extremum within ``sigma`` of zero, whose
       zeros are not resolved, is one "tangential" zero; one on the near side of
       zero is "tangential" if ``|Delta k|`` is at most the tolerance and a
       "near_miss" otherwise. Through a merger of two crossings the kinds thus
       run: two crossings while the depth beyond zero exceeds ``sigma``, one
       tangential, tangential on the near side up to the tolerance, near miss;
    3. reports an end of the interval with ``|Delta k|`` at most the tolerance
       as an "endpoint" (a zero just beyond it, or one the scan does not
       resolve), unless a crossing or tangential zero lies between it and the
       nearest sample beyond the tolerance on its side (extrema beyond zero
       included), or the far end of the interval if no sample lies beyond the
       tolerance. The rule is the same whether or not a sample leaves the band:
       a ``Delta k`` within the tolerance over the whole interval, with no zero
       in it, gives two endpoints, whether it is monotonic, constant or falls
       towards zeros beyond both ends; with a zero in it, none.

    It never reports a sample of the scan as a zero, nor one zero twice. What it
    can miss: a zero at which ``|Delta k|`` stays within ``sigma`` over the scan
    is not resolved (a pair of them is one tangential zero); brentq returns one
    zero of a bracket holding three or more; an excursion beyond zero inside a
    bracket whose ends are signed and of opposite signs (three zeros where the
    scan sees one sign change) is not searched; a bounded search returns one
    local minimum per bracket, so an excursion of ``Delta k`` towards or beyond
    zero is missed when another local minimum, an end of the bracket or a flat
    stretch captures the search, a flat stretch being one over which ``Delta k``
    changes by no more than ``2 sigma`` (a plateau, or a minimum resolved by steps
    so fine that its curvature does not show); and of two extrema of one sign
    within half a step only the lower is kept, so the zeros beside the other are
    missed unless a sample lies between them. A flat stretch of ``Delta k``
    within the rounding bound of zero, with samples of one sign on both sides,
    returns nothing: neither a tangential zero (it holds no extremum) nor a
    refusal (``Delta k`` leaves the bound elsewhere). `n_scan` is to be chosen
    against the structure of ``Delta k``.

    Parameters
    ----------
    medium : CrystalMedium
        The crystal; its models must cover the three frequencies, and the
        frequencies ``1e-5`` either side of each for the group delay.
    omega_pair : tuple of float
        ``(omega_1, omega_2)``, the two lower frequencies of the process, rad/s,
        finite and positive; ``omega_3`` is their sum.
    branches : tuple of int or tuple of str
        The branch of waves 1, 2 and 3: three root indices, each 0 (slow) or 1
        (fast), or three labels that follow the polarisation, not a mix. A label
        selects its wave's root by polarisation
        (:func:`~solprop.crystal.labels.root_of_label`) at every angle and
        frequency the helper evaluates, those of the derivatives included:
        "ordinary" or "extraordinary" in a uniaxial medium, at any `phi`;
        "in_plane" or "out_of_plane" in a biaxial medium, whose scan plane must
        then be principal, ``|sin phi| <= 1e-12`` (the plane of axes 1 and 3) or
        ``|cos phi| <= 1e-12`` (axes 2 and 3). Type I SHG in a negative
        uniaxial crystal (o + o -> e) is ``(0, 0, 1)``, or
        ``("ordinary", "ordinary", "extraordinary")`` in any uniaxial crystal.
    interval : tuple of float
        ``(theta_min, theta_max)``, the polar angles of the wave normal from principal
        axis 3, rad, finite, ``theta_min < theta_max``.
    phi : float, optional
        The azimuth of the wave normal from principal axis 1 towards axis 2, rad,
        finite. Default 0.
    length : float
        The crystal length, m, finite and positive. With `tangential_fraction` it
        sets the tangential tolerance ``tangential_fraction * pi / length``.
    tangential_fraction : float
        The fraction of ``pi / length`` that is the tangential tolerance, finite
        and positive. The tolerance is the largest ``|Delta k|``, rad/m, at which a
        critical point or an end of the interval counts as a zero; it does not
        affect crossings. A threshold of SEP 8 Appendix E, with no default. The
        tolerance must be finite and exceed the rounding bound of ``Delta k``,
        ``sigma = 64 eps`` times ``sum_r max(1, eps_max(omega_r)) omega_r / c``,
        about 1e-6 rad/m for visible light.
    n_scan : int
        The number of scan angles, at least 3.

    Returns
    -------
    tuple of PhaseMatch
        The zeros and near misses, sorted by `theta`; empty if there are none.

    Raises
    ------
    CrystalError
        If an argument is malformed or outside its range, a mixed or unknown
        `branches` triple, labels of the other family than the medium's, labels in
        an isotropic medium or off a principal plane of a biaxial one, a tangential
        tolerance at or below the rounding bound, or one that overflows, included; as
        :meth:`CrystalMedium.principal_permittivity
        <solprop.crystal.medium.CrystalMedium.principal_permittivity>` if a
        frequency lies outside a model's range; if a principal index is below
        5e-4, where the solver cannot tell forward from backward roots; or if
        ``|Delta k|`` is within its rounding bound at every scan angle and has no
        extremum, indistinguishable from a process phase matched everywhere, so
        that no zero is isolated.

    Notes
    -----
    Every root is defined at ``q = 0`` in a transparent crystal, an optic axis
    included: there the two forward roots are equal, so ``Delta k`` is defined and
    the interval is not refused. The walk-off of a zero at or near a degeneracy is
    ill-conditioned (``||K|| / gap``), and undefined at one.

    Root indices are the order of the roots, not polarisations. Where the two
    roots of one frequency cross, as at an optic axis in a biaxial principal plane,
    the slow and fast roots swap physical polarisation, so one integer triple names
    different physical processes either side of it, and ``Delta k`` has a kink
    there. At a kink `mismatch_slope`, a centred difference, is the mean of the two
    one-sided slopes, and `mismatch_curvature` is meaningless. Labels follow one
    polarisation through the crossing (SEP 8 section 5.4), so a labelled ``Delta
    k`` has no kink there; the index they select changes instead, between zeros on
    either side of an axis and, for the group delay at an axis that moves with
    frequency, between ``omega (1 - h)`` and ``omega (1 + h)``.

    At a coincident pair (a uniaxial wave normal along the optic axis, ``theta =
    0``, or a biaxial optic axis of one frequency) a label selects either root, as
    :func:`~solprop.crystal.labels.root_of_label` decides, and the reported index
    of that wave is arbitrary. The two roots there are equal, so ``Delta k`` does
    not depend on the choice. The slope and curvature are taken at other angles,
    and the group delay at other frequencies, where the polarisations are
    resolved; in a uniaxial medium at ``theta = 0`` the shifted frequencies are on
    the axis too, but the two roots are equal at every frequency there, so the
    choice again does not matter. As for the walk-off, a label's choice near a
    coincidence is as good as the fields, whose error grows as ``||K|| / gap``; a
    wrong choice costs at most the gap.

    The brentq stopping tolerance is ``1e-12 rad + 4 eps |theta|``; the minimiser
    locates an extremum within ``2 (sqrt(eps) |theta| + 1e-12 / 3)`` rad (scipy's
    bounded method). The derivatives are centred differences (module docstring).

    Examples
    --------
    Type I second-harmonic generation of 1 um light in a negative uniaxial crystal
    with one-pole Sellmeier indices:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import CrystalMedium, crystal_phase_matching
    >>> from solprop.physdata import SellmeierGlass
    >>> def one_pole(strength):
    ...     return SellmeierGlass(
    ...         name="test", source="one pole", wavelength_range=(2e-7, 5e-6),
    ...         citation="an illustrative index", poles=((strength, 0.1),))
    >>> ordinary, extraordinary = one_pole(1.7), one_pole(1.4)
    >>> medium = CrystalMedium(
    ...     permittivity=(ordinary, ordinary, extraordinary), chi2=np.zeros((3, 6)),
    ...     form="d", source="no tensor", symmetry_tolerance=0.0)
    >>> omega = 2 * np.pi * C / 1e-6
    >>> (match,) = crystal_phase_matching(
    ...     medium, omega_pair=(omega, omega), branches=(0, 0, 1), interval=(0.2, 1.4),
    ...     length=1e-2, tangential_fraction=0.1,  # illustrative: SEP 8 sets none
    ...     n_scan=64)
    >>> match.kind, f"{np.degrees(match.theta):.3f} deg"
    ('crossing', '23.213 deg')
    >>> f"{match.mismatch_curvature:.4g} rad/m per rad^2"
    '-1.653e+06 rad/m per rad^2'
    >>> [f"{np.degrees(angle):.3f}" for angle in match.walk_off]  # o, o, e
    ['0.000', '0.000', '2.586']

    The same process named by polarisation, which reports the root index each label
    selects:

    >>> (labelled,) = crystal_phase_matching(
    ...     medium, omega_pair=(omega, omega),
    ...     branches=("ordinary", "ordinary", "extraordinary"), interval=(0.2, 1.4),
    ...     length=1e-2, tangential_fraction=0.1, n_scan=64)
    >>> labelled.branches, labelled.theta == match.theta
    ((0, 0, 1), True)
    """
    lower, upper = _interval(interval)
    angle = finite(phi, "phi", CrystalError)
    indices, labels = _branches(branches)
    process = _Process(
        medium=medium,
        frequencies=_frequencies(omega_pair),
        indices=indices,
        labels=labels,
        phi=angle,
        plane_normal_axis=_plane_normal_axis(medium, labels, angle, lower),
    )
    size = _scan_size(n_scan)
    rounding = process.rounding()
    tolerance = _tolerance(length, tangential_fraction, rounding)
    thetas = np.linspace(lower, upper, size)
    step = thetas[1] - thetas[0]
    # One ghost step beyond each end, so that every caller's sample, its ends
    # included, is the middle of a bracket of two steps.
    grid = np.concatenate([[lower - step], thetas, [upper + step]])
    values = process.mismatches(grid)
    sampled = values[1:-1]
    extrema = _extrema(process.mismatch, grid, values, rounding)
    if not extrema and np.all(np.abs(sampled) <= rounding):
        msg = (
            "Delta k must leave its rounding bound somewhere in the interval, got "
            f"|Delta k| within the rounding bound {rounding!r} rad/m at every scan "
            f"angle (largest {float(np.max(np.abs(sampled)))!r} rad/m) and no "
            "extremum: no zero is isolated"
        )
        raise CrystalError(msg)
    candidates: list[_Candidate] = []
    beyond: list[tuple[float, float]] = []
    for theta, value, sign in extrema:
        if abs(value) <= rounding:
            # Within the rounding bound of zero: the zeros beside it, if any, are
            # not resolved, so it stands for them.
            candidates.append((theta, "tangential", value))
        elif sign * value > 0.0:
            kind: _Kind = "tangential" if abs(value) <= tolerance else "near_miss"
            candidates.append((theta, kind, value))
        else:
            # Resolved beyond zero (or of either sign between unsigned samples): a
            # sample, so that the zeros beside it are found as crossings.
            beyond.append((theta, value))
    # (At an end an extremum beyond zero repeats that end's sample, which changes
    # no sign.)
    angles = np.concatenate([thetas, [theta for theta, _ in beyond]])
    samples = np.concatenate([sampled, [value for _, value in beyond]])
    order = np.argsort(angles, kind="stable")
    angles, samples = angles[order], samples[order]
    candidates += _crossings(process.mismatch, angles, samples, rounding)
    candidates += _ends(angles, samples, tolerance, candidates)
    return tuple(process.describe(*candidate) for candidate in sorted(candidates))


type _Kind = Literal["crossing", "tangential", "endpoint", "near_miss"]
type _Candidate = tuple[float, _Kind, float]
"""A candidate zero: its angle in rad, its kind and its ``Delta k`` in rad/m."""


def _frequencies(omega_pair: Sequence[float]) -> np.ndarray:
    """Return ``(omega_1, omega_2, omega_3)``, refusing a malformed pair by name."""
    values = tuple(omega_pair)
    if len(values) != 2 or not all(
        isinstance(value, numbers.Real) and math.isfinite(value) and value > 0.0
        for value in values
    ):
        msg = (
            "omega_pair must be two finite positive frequencies in rad/s, got "
            f"{omega_pair!r}"
        )
        raise CrystalError(msg)
    first, second = (float(value) for value in values)
    return np.array([first, second, first + second])


def _tolerance(length: float, fraction: float, rounding: float) -> float:
    """Return ``fraction * pi / length``, rad/m, refusing it at or below `rounding`.

    A tolerance that overflows, from a length near the floating-point minimum, is
    refused with it.
    """
    metres = positive(length, "length", CrystalError, reject_bool=True)
    share = positive(fraction, "tangential_fraction", CrystalError, reject_bool=True)
    tolerance = share * math.pi / metres
    if not rounding < tolerance < math.inf:
        msg = (
            "the tangential tolerance tangential_fraction * pi / length must be "
            f"finite and exceed the rounding bound of Delta k, {rounding!r} rad/m, "
            f"got {tolerance!r} rad/m from length={length!r} m and "
            f"tangential_fraction={fraction!r}"
        )
        raise CrystalError(msg)
    return tolerance


def _scan_size(n_scan: object) -> int:
    """Return the number of scan angles, refusing anything but an integer >= 3."""
    if (
        isinstance(n_scan, bool)
        or not isinstance(n_scan, numbers.Integral)
        or n_scan < 3
    ):
        msg = f"n_scan must be an integer of at least 3, got {n_scan!r}"
        raise CrystalError(msg)
    return int(n_scan)


type _Labels = tuple[BranchLabel, BranchLabel, BranchLabel]
"""Three polarisation labels, one per wave."""


def _branches(
    branches: Sequence[object],
) -> tuple[tuple[int, int, int], None] | tuple[None, _Labels]:
    """Return ``(indices, None)`` or ``(None, labels)``, refusing a mix or unknown."""
    values = tuple(branches)
    if len(values) != 3:
        msg = f"branches must be three root indices or three labels, got {branches!r}"
        raise CrystalError(msg)
    names = [value for value in values if isinstance(value, str)]
    if len(names) == 3:
        known: list[BranchLabel] = [_LABEL_OF[n] for n in names if n in _LABEL_OF]
        if len(known) != 3:
            unknown = next(name for name in names if name not in _LABEL_OF)
            msg = (
                f"branches labels must each be one of {_LABELS!r}, got "
                f"{unknown!r} in {branches!r}"
            )
            raise CrystalError(msg)
        first, second, third = known
        return None, (first, second, third)
    if names:
        msg = (
            "branches must be three root indices or three labels, not a mix, got "
            f"{branches!r}"
        )
        raise CrystalError(msg)
    indices = [
        int(value)
        for value in values
        if isinstance(value, numbers.Integral)
        and not isinstance(value, bool)
        and value in (0, 1)
    ]
    if len(indices) != 3:
        msg = (
            "branches must be three root indices, each 0 (slow) or 1 (fast), or "
            f"three labels, got {branches!r}"
        )
        raise CrystalError(msg)
    first, second, third = indices
    return (first, second, third), None


def _plane_normal_axis(
    medium: CrystalMedium, labels: _Labels | None, phi: float, theta: float
) -> int | None:
    """Return the principal axis normal to the scan plane of a labelled biaxial scan.

    None for an integer triple and for a uniaxial medium. A biaxial scan plane must be
    principal, and the axis returned is passed to every
    :func:`~solprop.crystal.labels.label_rule`, so that its check of the axis and
    this one of `phi` cannot disagree. The labels are checked against the medium's
    family here, once, by building the rule at `theta`, a scan angle.
    """
    if labels is None:
        return None
    axis = None
    if medium.optic_class == "biaxial":
        if abs(math.sin(phi)) <= _PLANE_TOLERANCE:
            axis = 2
        elif abs(math.cos(phi)) <= _PLANE_TOLERANCE:
            axis = 1
        else:
            msg = (
                "branches given as labels need a principal plane of the biaxial "
                f"medium, |sin phi| or |cos phi| at most {_PLANE_TOLERANCE:g}; got "
                f"phi={phi!r}, off a principal plane, where no label follows the "
                "polarisation"
            )
            raise CrystalError(msg)
    rule = label_rule(
        medium, CrystalOrientation.from_wave_normal(theta, phi), plane_normal_axis=axis
    )
    wrong = [label for label in labels if label not in rule.labels]
    if wrong:
        msg = (
            f"branches labels must be {rule.labels[0]!r} or {rule.labels[1]!r} for "
            f"a {medium.optic_class} medium, got {wrong[0]!r} in {labels!r}"
        )
        raise CrystalError(msg)
    return axis


def _interval(interval: Sequence[float]) -> tuple[float, float]:
    """Return ``(theta_min, theta_max)``, refusing a malformed interval by name."""
    values = tuple(interval)
    if (
        len(values) != 2
        or not all(isinstance(v, numbers.Real) and math.isfinite(v) for v in values)
        or not values[0] < values[1]
    ):
        msg = (
            "interval must be two finite angles in rad with theta_min < theta_max, "
            f"got {interval!r}"
        )
        raise CrystalError(msg)
    return float(values[0]), float(values[1])


@dataclass(frozen=True, kw_only=True, eq=False)
class _Process:
    """The validated process: medium, ``(omega_1, omega_2, omega_3)``, branches.

    Exactly one of `indices` and `labels` is given; `plane_normal_axis` is the
    labels' plane normal in a biaxial medium, None otherwise.
    """

    medium: CrystalMedium
    frequencies: Float[np.ndarray, "3"]
    indices: tuple[int, int, int] | None
    labels: _Labels | None
    phi: float
    plane_normal_axis: int | None

    def roots(
        self, frequencies: Float[np.ndarray, " n_omega"], thetas: np.ndarray
    ) -> tuple[ForwardBranches, np.ndarray]:
        """Return the forward branches and each wave's root index at ``q = 0``.

        Column ``j`` of `frequencies` belongs to wave ``j % 3``. The branches have
        shape ``(n_angles, n_omega)``, and so has the integer index of the root of
        that column's wave: its requested index, or the root its label selects
        there. One solver call for the whole batch; the loop over angles builds each
        orientation's laboratory permittivity and label rule.
        """
        orientations = [
            CrystalOrientation.from_wave_normal(float(theta), self.phi)
            for theta in thetas
        ]
        table = self._solve(frequencies, orientations)
        waves = np.arange(frequencies.size) % 3
        if self.labels is None:
            chosen = np.array(self.indices)[waves]
            return table, np.broadcast_to(chosen, table.k_z.shape[:-1])
        index = np.empty(table.k_z.shape[:-1], dtype=np.intp)
        for row, orientation in enumerate(orientations):
            rule = label_rule(
                self.medium, orientation, plane_normal_axis=self.plane_normal_axis
            )
            for wave, label in enumerate(self.labels):
                columns = waves == wave
                index[row, columns] = root_of_label(
                    rule, table.electric[row, columns], label
                )
        return table, index

    def _solve(
        self,
        frequencies: Float[np.ndarray, " n_omega"],
        orientations: Sequence[CrystalOrientation],
    ) -> ForwardBranches:
        """Return the forward branches at ``q = 0``, shape ``(n_angles, n_omega)``."""
        permittivity = np.stack(
            [
                self.medium.permittivity_lab(frequencies, orientation)
                for orientation in orientations
            ]
        )
        zero = np.zeros(permittivity.shape[:-2])
        try:
            return forward_branches(
                permittivity,
                np.broadcast_to(frequencies, zero.shape),
                zero,
                zero,
                separation_margin=_SEPARATION_MARGIN,
            )
        except CrystalError as error:
            # The solver names its margin only in the separation refusal; say that
            # one in the helper's terms, as the caller supplied no margin. Its
            # other refusals (an asymmetric or indefinite permittivity, an
            # evanescent root) cannot arise at q = 0 from a CrystalMedium, whose
            # laboratory permittivity is exactly symmetric with positive principal
            # values, and they pass through unchanged.
            # test_an_index_below_the_internal_margin_is_refused_in_the_helpers_terms
            # fails if the solver's message stops naming separation_margin.
            if "separation_margin" not in str(error):
                raise  # pragma: no cover - unreachable from a CrystalMedium, above
            msg = (
                "every principal index must exceed half the helper's internal "
                f"separation margin, {_SEPARATION_MARGIN / 2!r}, for the forward "
                f"roots at q = 0 to be told from the backward ones; the solver "
                f"reports: {error}"
            )
            raise CrystalError(msg) from error

    def rounding(self) -> float:
        """Return the rounding bound ``sigma`` of one ``Delta k``, rad/m.

        Each root is an eigenvalue of the impedance-scaled Berreman matrix, whose
        norm at ``q = 0`` is ``max(1, eps_max) omega_r / c``; the solver returns it
        within ``_ROOT_ROUNDING`` times ``eps`` times that norm. ``Delta k`` sums
        three such roots.
        """
        principal = self.medium.principal_permittivity(self.frequencies)
        norms = np.maximum(1.0, np.max(principal, axis=-1)) * self.frequencies / C
        return float(_ROOT_ROUNDING * np.finfo(float).eps * np.sum(norms))

    def chosen(
        self, frequencies: Float[np.ndarray, " n_omega"], thetas: np.ndarray
    ) -> np.ndarray:
        """Return each column's root on its wave's branch, shape (n_angles, n_omega)."""
        table, index = self.roots(frequencies, thetas)
        return np.take_along_axis(table.k_z, index[..., np.newaxis], axis=-1)[..., 0]

    def mismatches(self, thetas: np.ndarray) -> np.ndarray:
        """Return ``Delta k`` at each angle, rad/m."""
        chosen = self.chosen(self.frequencies, thetas)
        return chosen[:, 2] - chosen[:, 0] - chosen[:, 1]

    def mismatch(self, theta: float) -> float:
        """Return ``Delta k`` at one angle, rad/m."""
        return float(self.mismatches(np.array([theta]))[0])

    def describe(self, theta: float, kind: _Kind, value: float) -> PhaseMatch:
        """Return a candidate with its walk-off, group delays, slope and curvature."""
        fields, index = self.roots(self.frequencies, np.array([theta]))
        waves, here_index = np.arange(3), index[0]
        # Advanced indices on either side of the slice: shape (wave, component).
        electric = fields.electric[0, waves, :, here_index]
        magnetic = fields.magnetic[0, waves, :, here_index]
        poynting = 0.5 * np.cross(electric, magnetic)
        walk_off = np.arctan2(np.hypot(poynting[:, 0], poynting[:, 1]), poynting[:, 2])
        # Each wave at omega_r (1 - h) and omega_r (1 + h), in one solver call.
        shifted = np.concatenate(
            [
                self.frequencies * (1.0 - _OMEGA_STEP),
                self.frequencies * (1.0 + _OMEGA_STEP),
            ]
        )
        # Each shifted frequency's root is selected there: a label's index may
        # differ between the two, where an optic axis moves with frequency.
        roots = self.chosen(shifted, np.array([theta]))[0]
        below, above = roots[:3], roots[3:]
        group_delay = (above - below) / (2.0 * _OMEGA_STEP * self.frequencies)
        slope = (
            self.mismatch(theta + _THETA_STEP) - self.mismatch(theta - _THETA_STEP)
        ) / (2.0 * _THETA_STEP)
        behind, here, ahead = self.mismatches(
            theta + _CURVATURE_STEP * np.array([-1.0, 0.0, 1.0])
        )
        curvature = (ahead - 2.0 * here + behind) / _CURVATURE_STEP**2
        return PhaseMatch(
            theta=theta,
            kind=kind,
            mismatch=value,
            branches=_index_triple(here_index),
            labels=self.labels,
            walk_off=_triple(walk_off),
            group_delay=_triple(group_delay),
            mismatch_slope=float(slope),
            mismatch_curvature=float(curvature),
        )


def _index_triple(values: np.ndarray) -> tuple[int, int, int]:
    """Return three root indices as a tuple of ints."""
    first, second, third = (int(value) for value in values)
    return first, second, third


def _triple(values: np.ndarray) -> tuple[float, float, float]:
    """Return three array entries as a tuple of floats."""
    first, second, third = (float(value) for value in values)
    return first, second, third


def _root(mismatch: Callable[[float], float], lower: float, upper: float) -> float:
    """Return brentq's zero of `mismatch` in a bracket, rad."""
    return float(brentq(mismatch, lower, upper, xtol=_ROOT_XTOL, rtol=_ROOT_RTOL))


def _crossings(
    mismatch: Callable[[float], float],
    thetas: np.ndarray,
    sampled: np.ndarray,
    rounding: float,
) -> list[_Candidate]:
    """Return the zeros at sign changes between the samples beyond `rounding`.

    `thetas` is ascending. A sample within the rounding bound of zero carries no
    sign: rounding could give it either one. A sign change across it still
    brackets a zero.
    """
    signed = np.flatnonzero(np.abs(sampled) > rounding)
    changes = np.flatnonzero(
        np.sign(sampled[signed[:-1]]) != np.sign(sampled[signed[1:]])
    )
    candidates: list[_Candidate] = []
    for index in changes:
        lower, upper = float(thetas[signed[index]]), float(thetas[signed[index + 1]])
        root = _root(mismatch, lower, upper)
        candidates.append((root, "crossing", mismatch(root)))
    return candidates


def _extrema(
    mismatch: Callable[[float], float],
    grid: np.ndarray,
    values: np.ndarray,
    rounding: float,
) -> list[tuple[float, float, float]]:
    """Return the extrema of ``Delta k`` towards zero, as ``(theta, Delta k, sign)``.

    `grid` is the scan with one ghost step beyond each end. Every caller's sample is
    the middle of a bracket of two steps. An end within `rounding` of zero carries
    no sign, as in the crossings' search; the signed ends fix ``s``, and the bounded
    minimiser finds a local minimum of ``s Delta k`` in the bracket, the extremum
    towards zero (or beyond it). With no signed end both signs are searched;
    with signed ends of opposite signs the bracket holds a crossing, which the
    scan brackets, and is not searched.
    A result is an extremum only if
    ``s Delta k`` there lies more than ``2 sigma`` (two values, each within
    ``sigma``) below both ends of its bracket: a minimiser that merely ran into the
    end of its bracket, where ``Delta k`` is monotonic, or that searched a ``Delta
    k`` independent of ``theta`` fails this. An extremum beyond an end of the
    caller's interval counts as at that end if ``Delta k`` there is within
    ``2 sigma`` of its own, and is dropped otherwise. Adjacent brackets overlap, so
    an extremum may be found twice: two of one sign within half a step are one, the
    lower kept.
    """
    found: list[tuple[float, float, float]] = []
    signs = np.where(np.abs(values) > rounding, np.sign(values), 0.0)
    for middle in range(1, grid.size - 1):
        ends = (middle - 1, middle + 1)
        given = {float(signs[end]) for end in ends} - {0.0}
        if len(given) == 2:
            continue
        # With no signed end, an extremum beyond the rounding bound may lie
        # either way.
        for sign in sorted(given or {1.0, -1.0}):
            found.extend(
                _extremum(mismatch, grid, values, middle, sign=sign, rounding=rounding)
            )
    step = float(grid[1] - grid[0])
    kept: list[tuple[float, float, float]] = []
    for extremum in sorted(found, key=lambda item: item[2] * item[1]):
        if all(
            other[2] != extremum[2] or abs(other[0] - extremum[0]) > step / 2
            for other in kept
        ):
            kept.append(extremum)
    return kept


def _extremum(
    mismatch: Callable[[float], float],
    grid: np.ndarray,
    values: np.ndarray,
    middle: int,
    *,
    sign: float,
    rounding: float,
) -> list[tuple[float, float, float]]:
    """Return the minimum of ``sign Delta k`` about sample `middle`, if it is one."""
    lower, upper = float(grid[1]), float(grid[-2])
    result = minimize_scalar(
        lambda theta: sign * mismatch(theta),
        bounds=(float(grid[middle - 1]), float(grid[middle + 1])),
        method="bounded",
        options={"xatol": _MINIMISER_XATOL},
    )
    theta = float(result.x)
    value = mismatch(theta)
    ends = sign * values[[middle - 1, middle + 1]]
    if np.any(ends - sign * value <= 2.0 * rounding):
        return []
    if not lower <= theta <= upper:
        end = 1 if theta < lower else grid.size - 2
        if sign * (values[end] - value) > 2.0 * rounding:
            return []
        theta, value = float(grid[end]), float(values[end])
    return [(theta, value, sign)]


def _ends(
    angles: np.ndarray,
    samples: np.ndarray,
    tolerance: float,
    zeros: Sequence[_Candidate],
) -> list[_Candidate]:
    """Return the ends of the interval within `tolerance` that stand for a zero.

    `angles` and `samples` are the scan with the extrema beyond zero, ascending.
    From an end within the tolerance inwards to the nearest sample beyond it, or to
    the far end of the interval if no sample lies beyond it, the stretch is one
    zero: the end is an endpoint unless a crossing or tangential zero already found
    lies in it. One rule, whether or not a sample leaves the tolerance band, and
    from the samples of the interval alone. A near miss is not a zero and does not
    count (it can lie there only if the search about the end missed the end's
    lower values). An end never stands for a crossing: every sign change resolved
    above the rounding bound is already one.
    """
    signed = np.flatnonzero(np.abs(samples) > tolerance)
    found: list[_Candidate] = []
    for end in (0, samples.size - 1):
        if abs(samples[end]) > tolerance:
            continue
        if signed.size:
            inner = int(signed[0] if end == 0 else signed[-1])
        else:
            inner = samples.size - 1 - end
        span = sorted((float(angles[end]), float(angles[inner])))
        if not any(
            span[0] <= theta <= span[1]
            for theta, kind, _ in zeros
            if kind in ("crossing", "tangential")
        ):
            found.append((float(angles[end]), "endpoint", float(samples[end])))
    return found
