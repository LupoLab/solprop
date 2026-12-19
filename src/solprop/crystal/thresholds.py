# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The thresholds of a crystal run, as one object with no defaults (SEP 8 Appendix E).

SEP 8 uses a set of margins, tolerances and bounds whose values it does not yet set
(its Appendix E). Each function of :mod:`solprop.crystal` that uses one takes it as a
required keyword argument; :class:`CrystalThresholds` gathers the ones a run's
translation needs, so that they travel and are recorded together. Every field is
required: an object without values would decide nothing.

The keyword views hand them to the functions that use them:
:meth:`CrystalThresholds.masked_keywords` to
:func:`~solprop.crystal.branches.masked_branches`,
:meth:`CrystalThresholds.gauge_keywords` to :func:`~solprop.crystal.gauge.apply_gauge`
and :meth:`CrystalThresholds.degeneracy_keywords` to
:func:`~solprop.crystal.gauge.check_no_degeneracy`.
"""

import math
import numbers
from dataclasses import dataclass
from typing import Final, TypedDict

from solprop.exceptions import CrystalError

__all__ = [
    "CUBIC_PRODUCT_LIMIT",
    "PRODUCT_LIMIT",
    "CrystalThresholds",
    "DegeneracyKeywords",
    "GaugeKeywords",
    "MaskedKeywords",
]

PRODUCT_LIMIT = 2.0 / 3.0
"""The largest product margin, the two-thirds rule of a quadratic product (Appendix E).

Two fields within ``|k| <= f k_max`` make a product reaching ``2 f k_max``, which the
grid's period ``2 k_max`` aliases to ``2 f k_max - 2 k_max``; that reaches no further
into the band ``|k| <= f k_max`` than its edge exactly when ``f <= 2/3``. The float
nearest 2/3 (just below it) is admitted and the next one above refused. The limit on
the box is strict: :func:`~solprop.translate.crystal.product_box` also leaves out a
column whose integer DFT index ``j`` has ``3 |j| >= N`` on an axis of ``N`` samples,
the edge column whose product would fold onto the opposite edge.
"""

CUBIC_PRODUCT_LIMIT = 0.5
"""The product margin a Kerr term must stay below: the one-half rule (SEP 8 6.7).

Three fields within ``|k| <= f k_max`` make a cubic product reaching ``3 f k_max``,
which the grid's period ``2 k_max`` aliases to ``3 f k_max - 2 k_max``; that stays out
of the band ``|k| <= f k_max`` exactly when ``f < 1/2``. The limit is strict, unlike
:data:`PRODUCT_LIMIT`: the box includes its edge and 0.5 is exact, so at ``f = 0.5`` an
axis of an even number of samples puts the column at half the Nyquist index in the
box, and its cubic folds onto the opposite edge column, also in the box (on a
16-sample axis, the self-phase product there comes out 4/3 of its true value). It is
the transverse twin of the temporal rule's equality case. A run with a nonzero ``chi3``
is refused a margin of 0.5 or more; a run without keeps :data:`PRODUCT_LIMIT`.
"""

type _Range = tuple[float, float, bool, bool, str]
"""Lower and upper bounds, whether each is admitted, and the range as text."""

_RANGES: Final[dict[str, _Range]] = {
    "cutoff_fraction": (0.0, math.inf, True, False, "[0, inf)"),
    "separation_margin": (0.0, math.inf, False, False, "(0, inf)"),
    "angular_margin": (0.0, math.inf, True, False, "[0, inf)"),
    "birefringence_tolerance": (0.0, math.inf, True, False, "[0, inf)"),
    "anchor_tolerance": (0.0, 0.5, False, False, "(0, 1/2)"),
    "sign_bound": (0.0, 1.0, False, False, "(0, 1)"),
    "product_margin": (0.0, PRODUCT_LIMIT, False, True, "(0, 2/3]"),
}
"""The range of every float field (Appendix E and the functions each one feeds)."""


class MaskedKeywords(TypedDict):
    """The threshold keywords of :func:`~solprop.crystal.branches.masked_branches`.

    What :meth:`CrystalThresholds.masked_keywords` returns, typed so that a splatted
    call type-checks; at run time a plain dict.

    Attributes
    ----------
    separation_margin : float
        In units of ``omega / c``, finite and positive.
    cutoff_fraction : float
        Dimensionless, finite and non-negative.
    """

    separation_margin: float
    cutoff_fraction: float


class GaugeKeywords(TypedDict):
    """The threshold keywords of :func:`~solprop.crystal.gauge.apply_gauge`.

    What :meth:`CrystalThresholds.gauge_keywords` returns, typed so that a splatted
    call type-checks; at run time a plain dict.

    Attributes
    ----------
    anchor_tolerance : float
        In ``(0, 1/2)``.
    sign_bound : float
        In ``(0, 1)``.
    """

    anchor_tolerance: float
    sign_bound: float


class DegeneracyKeywords(TypedDict):
    """The threshold keywords of :func:`~solprop.crystal.gauge.check_no_degeneracy`.

    What :meth:`CrystalThresholds.degeneracy_keywords` returns, typed so that a
    splatted call type-checks; at run time a plain dict. The band edges and the cone
    are the run's, not thresholds, and are not included.

    Attributes
    ----------
    angular_margin : float
        In rad, finite and non-negative.
    birefringence_tolerance : float
        Dimensionless, finite and non-negative.
    n_band_samples : int
        At least 2.
    """

    angular_margin: float
    birefringence_tolerance: float
    n_band_samples: int


@dataclass(frozen=True, kw_only=True, eq=False)
class CrystalThresholds:
    """The Appendix E thresholds of a crystal run, every one stated by the caller.

    SEP 8 sets none of these values yet, so none has a default. The values are
    stored as plain Python numbers. Two instances compare by identity.

    Attributes
    ----------
    cutoff_fraction : float
        A sample whose smaller forward root is at most this fraction of
        ``omega / c`` is off the mask (SEP 8 section 4.5, condition 2);
        dimensionless, finite and non-negative. It also sets the degeneracy cone:
        once the transverse grid reaches evanescence at the lowest active
        frequency, as a fine grid does, ``cos(theta_c) = f_c / n_hi``
        (:func:`~solprop.translate.crystal.degeneracy_cone`), so it acts as the
        largest wave-normal angle admitted and is chosen with the orientation, the
        optic axes outside that cone; a small value such as 0.01 then has an
        anisotropic crystal refused. The gauge's sign rule (section 6.3 part 4)
        needs it above ``sqrt(n_lo^2 - n_t^2 (1 - b^2))``, with ``n_t`` the index of
        the branch whose field turns with the tilt and ``b`` the sign bound; in
        principal-plane geometry ``n_hi b`` is a sufficient value.
    separation_margin : float
        The least admitted separation between the smallest forward-flux root and the
        largest backward-flux root, in units of ``omega / c`` (section 4.5,
        condition 3); finite and positive.
    angular_margin : float
        The least admitted angle between an optic axis and the cone of wave normals
        of the domain, in rad (section 6.3 part 1); finite and non-negative.
    birefringence_tolerance : float
        The largest principal-index difference that counts as a zero of the
        birefringence (section 6.3 part 1); dimensionless, finite and non-negative.
    n_band_samples : int
        The number of frequencies at which the degeneracy check samples the band,
        at least 2; a ``bool`` is refused.
    anchor_tolerance : float
        Relative to a column's largest magnitude, the least admitted distance of an
        anchor component from half that largest (section 6.3 part 3); in
        ``(0, 1/2)``.
    sign_bound : float
        The least admitted ``|e_j . e_j^a| / (|e_j| |e_j^a|)`` in the domain
        (section 6.3 part 4); in ``(0, 1)``.
    product_margin : float
        The fraction ``f`` of the stored transverse grid's largest ``|k_x|`` and
        ``|k_y|`` within which the launch may put light, so that quadratic products
        are dealiased (sections 5.5 and 6.7); in ``(0, 2/3]``.

    Raises
    ------
    CrystalError
        Naming the field and its value, if a field is outside its range.
    TypeError
        If a field is missing.

    Examples
    --------
    >>> from solprop.crystal import CrystalThresholds
    >>> thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
    ...     cutoff_fraction=0.01, separation_margin=1e-3, angular_margin=1e-3,
    ...     birefringence_tolerance=1e-6, n_band_samples=32, anchor_tolerance=1e-3,
    ...     sign_bound=0.5, product_margin=0.5)
    >>> thresholds.gauge_keywords()
    {'anchor_tolerance': 0.001, 'sign_bound': 0.5}
    >>> CrystalThresholds(  # doctest: +ELLIPSIS
    ...     cutoff_fraction=0.01, separation_margin=1e-3, angular_margin=1e-3,
    ...     birefringence_tolerance=1e-6, n_band_samples=32, anchor_tolerance=1e-3,
    ...     sign_bound=0.5, product_margin=0.7)
    Traceback (most recent call last):
    ...
    solprop.exceptions.CrystalError: product_margin must be finite and in (0, 2/3], ...
    """

    cutoff_fraction: float
    separation_margin: float
    angular_margin: float
    birefringence_tolerance: float
    n_band_samples: int
    anchor_tolerance: float
    sign_bound: float
    product_margin: float

    def __post_init__(self) -> None:
        """Refuse each field outside its range, by name, and store plain numbers."""
        for name, bounds in _RANGES.items():
            object.__setattr__(self, name, _in_range(getattr(self, name), name, bounds))
        object.__setattr__(self, "n_band_samples", _band_samples(self.n_band_samples))

    def masked_keywords(self) -> MaskedKeywords:
        """Return the keywords of :func:`~solprop.crystal.branches.masked_branches`.

        Returns
        -------
        MaskedKeywords
            ``separation_margin`` and ``cutoff_fraction``.

        Examples
        --------
        >>> from solprop.crystal import CrystalThresholds
        >>> CrystalThresholds(  # illustrative values
        ...     cutoff_fraction=0.01, separation_margin=1e-3, angular_margin=1e-3,
        ...     birefringence_tolerance=1e-6, n_band_samples=32,
        ...     anchor_tolerance=1e-3, sign_bound=0.5, product_margin=0.5,
        ... ).masked_keywords()
        {'separation_margin': 0.001, 'cutoff_fraction': 0.01}
        """
        return {
            "separation_margin": self.separation_margin,
            "cutoff_fraction": self.cutoff_fraction,
        }

    def gauge_keywords(self) -> GaugeKeywords:
        """Return the threshold keywords of :func:`~solprop.crystal.gauge.apply_gauge`.

        Returns
        -------
        GaugeKeywords
            ``anchor_tolerance`` and ``sign_bound``.

        Examples
        --------
        >>> from solprop.crystal import CrystalThresholds
        >>> CrystalThresholds(  # illustrative values
        ...     cutoff_fraction=0.01, separation_margin=1e-3, angular_margin=1e-3,
        ...     birefringence_tolerance=1e-6, n_band_samples=32,
        ...     anchor_tolerance=1e-3, sign_bound=0.5, product_margin=0.5,
        ... ).gauge_keywords()
        {'anchor_tolerance': 0.001, 'sign_bound': 0.5}
        """
        return {
            "anchor_tolerance": self.anchor_tolerance,
            "sign_bound": self.sign_bound,
        }

    def degeneracy_keywords(self) -> DegeneracyKeywords:
        """Return the threshold keywords of :func:`~.gauge.check_no_degeneracy`.

        The band edges and the cone are the run's, not thresholds, and are not
        included.

        Returns
        -------
        DegeneracyKeywords
            ``angular_margin``, ``birefringence_tolerance`` and ``n_band_samples``.

        Examples
        --------
        >>> from solprop.crystal import CrystalThresholds
        >>> CrystalThresholds(  # illustrative values
        ...     cutoff_fraction=0.01, separation_margin=1e-3, angular_margin=1e-3,
        ...     birefringence_tolerance=1e-6, n_band_samples=32,
        ...     anchor_tolerance=1e-3, sign_bound=0.5, product_margin=0.5,
        ... ).degeneracy_keywords()  # doctest: +NORMALIZE_WHITESPACE
        {'angular_margin': 0.001, 'birefringence_tolerance': 1e-06,
         'n_band_samples': 32}
        """
        return {
            "angular_margin": self.angular_margin,
            "birefringence_tolerance": self.birefringence_tolerance,
            "n_band_samples": self.n_band_samples,
        }


def _in_range(value: object, name: str, bounds: _Range) -> float:
    """Return `value` as a finite float within `bounds`, or refuse it by name.

    Anything that is not a real number (a string, None) is refused as NaN is.
    """
    low, high, closed_low, closed_high, text = bounds
    number = float(value) if isinstance(value, numbers.Real) else math.nan
    above = number >= low if closed_low else number > low
    below = number <= high if closed_high else number < high
    if not (math.isfinite(number) and above and below):
        msg = f"{name} must be finite and in {text}, got {value!r}"
        raise CrystalError(msg)
    return number


def _band_samples(value: object) -> int:
    """Return `value` as an int of at least 2; a bool, float or string is refused."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 2:
        msg = f"n_band_samples must be an integer of at least 2, got {value!r}"
        raise CrystalError(msg)
    return int(value)
