# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""The carrier lattice of an envelope grid on the crystal route (SEP 8 4.9, 5.5).

On an envelope grid the crystal route evaluates its products through the carrier
factors ``exp(+/- i omega0 t)``, which are periodic on the time window only if the
carrier ``omega0`` is an integer multiple ``m`` of the bin spacing
``d_omega = 2 pi / T``, ``T = n_to dt_fine`` (section 4.9). This module holds what the
route needs to know and do about that:

- :func:`carrier_lattice`: where ``omega0`` and the active band sit on the lattice of
  absolute bins ``nu = omega / d_omega`` (:class:`CarrierLattice`).
- :func:`moved_grid`: the same grid with ``omega0`` moved to the nearest lattice bin,
  the construction step of section 5.5; nothing but the carrier and the frequency axes
  changes.
- :func:`carrier_samples`: the kernel's carrier ``exp(+i omega0 t_fine)`` on the fine
  time axis, built from integers on a lattice grid.
- :func:`collar_qualifies`: whether the grid's temporal collar is as wide as the case
  the move was measured on (section 4.9; Part II, Phase 0 report, measurement 3).
- :func:`envelope_support_refusal`: whether the fine window holds the products without
  aliasing them onto the band (sections 4.9, 4.10 and 6.7), and the transverse
  one-half rule of a Kerr term.
- :func:`kerr_harmonics_on_band` and :func:`skipped_terms`: whether the Kerr term's
  two groups at ``+/- 2 omega0`` can reach the band, and the terms the route skips
  when they cannot.

**Conventions.** Kernel convention: the arrays hold ``E_a = A exp(+i omega0 t)``, the
complex conjugate of the optics convention's carrier (``docs/dev/conventions.md``). The
fine time axis is centred, ``t_n = (n - n_to/2) dt_fine``, so on a lattice grid
``omega0 t_n = 2 pi m n / n_to - pi m``: the carrier is the integer tone
``exp(2 pi i m n / n_to)`` times ``(-1)^m``, and multiplying a fine signal by it
shifts the signal's raw forward DFT by ``m`` bins and multiplies it by ``(-1)^m``. The
sign is invisible at even ``m``.
"""

import dataclasses
import math
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from jaxtyping import Complex

from solprop import fourier
from solprop._ownership import hold
from solprop.constants import C
from solprop.crystal.thresholds import CUBIC_PRODUCT_LIMIT
from solprop.exceptions import GridError
from solprop.grid import WINDOW_FACTOR, EnvelopeGrid

__all__ = [
    "KERR_HARMONIC_GROUPS",
    "LATTICE_TOLERANCE",
    "QUALIFIED_COLLAR_FRACTION",
    "CarrierLattice",
    "carrier_lattice",
    "carrier_samples",
    "collar_qualifies",
    "envelope_support_refusal",
    "kerr_harmonics_on_band",
    "moved_grid",
    "skipped_terms",
]

LATTICE_TOLERANCE: Final = 1e-9
"""How far ``omega0 / d_omega`` may sit from an integer and count as on the lattice.

Absolute, in bins. A grid whose carrier was put on the lattice carries the rounding of
``2 pi c / (2 pi c / (m d_omega))``, a few units in the last place of ``m``, far below
this; a carrier a billionth of a bin off makes a phase jump at the window's wrap of at
most ``2 pi 1e-9`` of the product there, below any effect section 4.9 describes.

The tolerance is absolute while the rounding of a moved carrier grows like ``m`` times
a few ``EPS`` (about ``6e-11`` at ``m = 4e5``, a window of about a nanosecond at 1 um),
so it holds for carrier bins up to a few million: windows up to tens of nanoseconds at
1 um. A longer window's moved grid would not count as on the lattice."""

QUALIFIED_COLLAR_FRACTION: Final = 0.1
"""The least width of each temporal collar, as a fraction of the realised window.

The measured case of SEP 8 Part II, Phase 0 report, measurement 3: moving the carrier
onto the lattice was harmless with the grid's default collar and the route's default
absorber, where a requested window of 133.9 fs sat in a realised period of 167.4 fs, so
each collar was ``(167.4 - 133.9) / 2 / 167.4 = 0.1000`` of the period (section 4.9).
It is the measured value, deliberately not tied to
:data:`~solprop.grid.DEFAULT_COLLAR_FRACTION`, so that a change of the grid's default
cannot change what qualifies without a measurement."""

KERR_HARMONIC_GROUPS: Final = (
    "Kerr third-harmonic group",
    "Kerr doubly conjugated group",
)
"""The names of the Kerr term's two groups at ``+2 omega0`` and ``-2 omega0``.

The third-harmonic group ``(A.A) A c^2`` and the doubly conjugated group
``conj(G) conj(c)^2`` of the envelope's cubic (section 4.10, Appendix C.1), named
together by :func:`skipped_terms`."""

_COLLAR_RTOL: Final = 1e-12
"""Relative slack on the collar comparison.

The default grid's collar is ``T/2 - min(trange/2, 0.4 T)``, at least ``0.1 T`` in
real arithmetic and a few units in the last place below it in floating point."""


@dataclass(frozen=True)
class CarrierLattice:
    """Where an envelope grid's carrier and active band sit on the absolute lattice.

    Absolute bins are ``nu = omega / d_omega``. The active band is the grid's
    ``active_mask``; its bins are ``mu + j`` with ``j`` the signed integer offsets of
    the coarse axis from the carrier.

    Attributes
    ----------
    mu : float
        The carrier in bins, ``omega0 / d_omega``; positive.
    bin : int
        The nearest lattice bin, ``rint(mu)``.
    lowest : float
        ``l``: the lowest absolute bin of the active band, ``mu`` plus the least signed
        offset of the active bins. Positive on every grid
        :meth:`~solprop.grid.EnvelopeGrid.from_limits` builds.
    highest : float
        ``h``: the highest absolute bin of the active band, ``mu`` plus the greatest
        signed offset of the active bins.
    on_lattice : bool
        Whether ``abs(mu - bin) <= LATTICE_TOLERANCE``.
    """

    mu: float
    bin: int
    lowest: float
    highest: float
    on_lattice: bool


def carrier_lattice(grid: EnvelopeGrid) -> CarrierLattice:
    """Locate the carrier and the active band of an envelope grid on the lattice.

    Parameters
    ----------
    grid : EnvelopeGrid
        The grid, with at least one active bin.

    Returns
    -------
    CarrierLattice
        The carrier in bins, its nearest lattice bin, the lowest and highest absolute
        bins of the active band and whether the carrier is on the lattice.

    Examples
    --------
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.translate.crystal_envelope import carrier_lattice
    >>> grid = EnvelopeGrid.from_limits(1e-4, 1030e-9, (400e-9, 1e-6), 1e-13, thg=True)
    >>> lattice = carrier_lattice(grid)
    >>> lattice.bin, lattice.on_lattice
    (41, False)
    >>> round(lattice.lowest, 2), round(lattice.highest, 2)
    (21.63, 114.63)
    """
    return _axis_lattice(grid.omega, grid.omega0, grid.d_omega, grid.active_mask)


def _axis_lattice(
    omega: np.ndarray, omega0: float, d_omega: float, active_mask: np.ndarray
) -> CarrierLattice:
    """Locate the carrier and the active band from a grid's axis, as numbers.

    :func:`carrier_lattice` of a grid given by its coarse axis ``omega`` (FFT order
    about ``omega0``), its carrier, its bin spacing ``2 pi / (n_to dt_fine)`` and its
    active bins, at least one: what a problem's
    :class:`~solprop.translate.masks.Grids` carry, which hold no grid object.
    """
    mu = omega0 / d_omega
    nearest = int(np.rint(mu))
    offsets = np.rint((omega - omega0) / d_omega)[active_mask]
    return CarrierLattice(
        mu=mu,
        bin=nearest,
        lowest=mu + float(offsets.min()),
        highest=mu + float(offsets.max()),
        on_lattice=abs(mu - nearest) <= LATTICE_TOLERANCE,
    )


def moved_grid(grid: EnvelopeGrid) -> EnvelopeGrid:
    """Return the grid with its carrier moved to the nearest lattice bin (section 5.5).

    The time axes, the sizes, the collars and ``ffac`` are kept; the reference
    wavelength becomes ``2 pi c / (m d_omega)`` and the frequency axes are rebuilt about
    the new carrier, so the shift of ``omega0`` is at most half a bin. A grid already on
    the lattice is returned itself.

    Parameters
    ----------
    grid : EnvelopeGrid
        The requested grid.

    Returns
    -------
    EnvelopeGrid
        A validated grid whose carrier is on the lattice: ``grid`` itself if it already
        was.

    Raises
    ------
    GridError
        If the nearest lattice bin is zero: the window is shorter than half a carrier
        period, and no carrier bin exists to move to.

    Examples
    --------
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.translate.crystal_envelope import carrier_lattice, moved_grid
    >>> grid = EnvelopeGrid.from_limits(1e-4, 1030e-9, (400e-9, 1e-6), 1e-13, thg=True)
    >>> moved = moved_grid(grid)
    >>> carrier_lattice(moved).on_lattice, moved_grid(moved) is moved
    (True, True)
    >>> bool(abs(moved.omega0 - grid.omega0) <= 0.5 * grid.d_omega)
    True
    """
    lattice = carrier_lattice(grid)
    if lattice.on_lattice:
        return grid
    if lattice.bin < 1:
        msg = (
            f"the carrier sits at mu = {lattice.mu!r} bins of the window, nearest the "
            f"lattice bin 0: the realised window n_to dt_fine = "
            f"{grid.n_to * grid.dt_fine!r} s is shorter than half a carrier period, so "
            "the carrier cannot be put on the frequency lattice (SEP 8 section 5.5); "
            "build the grid with a longer time window"
        )
        raise GridError(msg)
    wavelength = 2.0 * math.pi * C / (lattice.bin * grid.d_omega)
    omega0 = 2.0 * math.pi * C / wavelength
    # The axes come from the class's own formula, offset times d_omega plus omega0,
    # with the offsets in FFT order as solprop.grid forms them (exact integers, the
    # upper half shifted down by n_to): integer bins times d_omega would differ from
    # it in the last place, and validate() compares with no absolute slack, which
    # fails where a bin sits at absolute zero.
    offsets = np.arange(grid.n_to, dtype=float)
    offsets[grid.n_to // 2 :] -= grid.n_to
    omega_fine = offsets * grid.d_omega + omega0
    moved = dataclasses.replace(
        grid,
        reference_wavelength=wavelength,
        omega_fine=omega_fine,
        omega=omega_fine[fourier.crop_index(grid.n_t, grid.n_to, kind="envelope")],
    )
    moved.validate()
    return moved


def carrier_samples(grid: EnvelopeGrid) -> Complex[np.ndarray, " n_to"]:
    """Return the kernel's carrier ``exp(+i omega0 t_fine)`` on the fine time axis.

    On a lattice grid it is built from integers,
    ``(-1)^m exp(2 pi i ((m n) mod n_to) / n_to)``, which is exactly periodic on the
    window and makes multiplication by it a shift of the fine spectrum by ``m`` bins
    with the sign ``(-1)^m`` (module docstring). Off the lattice it is
    ``exp(1j omega0 t_fine)``, which jumps at the window's wrap (section 4.9).

    Parameters
    ----------
    grid : EnvelopeGrid
        The grid.

    Returns
    -------
    numpy.ndarray
        Complex unit-modulus samples, shape ``(n_to,)``, read-only: a fresh array on
        every call, which :class:`~solprop.translate.crystal_tables.CrystalTables`
        takes as its ``carrier`` as it stands. The tables refuse a writeable array,
        so a caller who changes the samples works on a C-contiguous copy
        (``numpy.copy``) and makes it read-only (``copy.setflags(write=False)``)
        before building the tables.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.translate.crystal_envelope import carrier_samples, moved_grid
    >>> grid = moved_grid(
    ...     EnvelopeGrid.from_limits(1e-4, 1030e-9, (400e-9, 1e-6), 1e-13, thg=True)
    ... )
    >>> carrier = carrier_samples(grid)
    >>> bool(np.allclose(carrier, np.exp(1j * grid.omega0 * grid.t_fine), atol=1e-12))
    True
    """
    lattice = carrier_lattice(grid)
    if not lattice.on_lattice:
        return hold(np.exp(1j * grid.omega0 * grid.t_fine))
    return hold(_lattice_carrier(lattice.bin, grid.n_to))


def _lattice_carrier(m: int, n_to: int) -> Complex[np.ndarray, " n_to"]:
    """Return the carrier on lattice bin `m` of a centred fine axis of `n_to` samples.

    Reduced modulo ``n_to`` in integers, so the phase never carries the rounding of a
    large product: ``omega0 t_n = 2 pi m n / n_to - pi m`` on the centred axis.
    """
    turns = (m * np.arange(n_to)) % n_to
    sign = -1.0 if m % 2 else 1.0
    return sign * np.exp(2j * np.pi * turns / n_to)


def collar_qualifies(grid: EnvelopeGrid) -> bool:
    """Return whether the grid's temporal collar is as wide as the measured case.

    Each side of the temporal collar must be at least
    :data:`QUALIFIED_COLLAR_FRACTION` of the realised window ``T = n_to dt_fine``
    (section 4.9; Part II, Phase 0 report, measurement 3). A periodic window
    (``collar_fraction=0``, :attr:`~solprop.grid.EnvelopeGrid.periodic`) has no
    temporal collar and does not qualify. The other half of the qualification, a
    temporal absorber, is a property of the run, not of the grid.

    Parameters
    ----------
    grid : EnvelopeGrid
        The grid.

    Returns
    -------
    bool
        True if both collar widths reach ``QUALIFIED_COLLAR_FRACTION T``, to a relative
        ``1e-12``.

    Examples
    --------
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.translate.crystal_envelope import collar_qualifies
    >>> limits = (400e-9, 1e-6)
    >>> collar_qualifies(EnvelopeGrid.from_limits(1e-4, 800e-9, limits, 1e-13))
    True
    >>> narrow = EnvelopeGrid.from_limits(
    ...     1e-4, 800e-9, limits, 1e-13, collar_fraction=0.0
    ... )
    >>> collar_qualifies(narrow)
    False
    """
    if grid.periodic:
        # The collar's flat region then reaches past both ends of the axis: its
        # nominal widths lie outside the window and absorb nothing.
        return False
    least = QUALIFIED_COLLAR_FRACTION * grid.n_to * grid.dt_fine * (1.0 - _COLLAR_RTOL)
    collar = grid.t_collar
    return collar.width_low >= least and collar.width_high >= least


def kerr_harmonics_on_band(lattice: CarrierLattice) -> bool:
    """Return whether the Kerr term's ``+/- 2 omega0`` groups can reach the band.

    In absolute bins, with ``l`` and ``h`` the lowest and highest active bins, the
    third-harmonic group has the support ``[3 l, 3 h]`` and the doubly conjugated
    group ``[l - 2 h, h - 2 l]`` (section 4.10). Both lie wholly off the band
    ``[l, h]`` exactly when ``3 l > h``; then neither contributes to an active bin and
    not evaluating them is exact on a grid on the lattice, where ``l`` and ``h`` are
    taken as integers; off the lattice, where the products leak across all bins at
    the window's wrap, it drops their leakage onto the band, of the order of that
    leakage. They skip together: each is off the band under the same condition. At
    ``3 l = h`` both touch the band's edge.

    Parameters
    ----------
    lattice : CarrierLattice
        The grid's carrier lattice (:func:`carrier_lattice`).

    Returns
    -------
    bool
        False if ``3 l > h``: both groups lie off the band and may be skipped.

    Examples
    --------
    >>> from solprop.translate.crystal_envelope import (
    ...     CarrierLattice, kerr_harmonics_on_band,
    ... )
    >>> kerr_harmonics_on_band(CarrierLattice(80.0, 80, 40.0, 119.0, True))
    False
    >>> kerr_harmonics_on_band(CarrierLattice(80.0, 80, 40.0, 120.0, True))
    True
    """
    lowest, highest = _edges(lattice)
    return not 3.0 * lowest > highest


def skipped_terms(lattice: CarrierLattice, chi3: float | None) -> tuple[str, ...]:
    """Return the names of the product terms the route does not evaluate.

    Only the Kerr term's two groups at ``+/- 2 omega0`` are ever skipped, together,
    and only when their whole support is off the band (:func:`kerr_harmonics_on_band`).
    No quadratic term is skipped: both lie off the band only when ``2 l > h``, which
    no grid built by :meth:`~solprop.grid.EnvelopeGrid.from_limits` has (its active
    band always spans more than a factor 2.2).

    Parameters
    ----------
    lattice : CarrierLattice
        The grid's carrier lattice (:func:`carrier_lattice`).
    chi3 : float or None
        The medium's Kerr coefficient, m^2/V^2; zero or ``None`` is no Kerr term.

    Returns
    -------
    tuple of str
        Empty, or ``("Kerr third-harmonic group", "Kerr doubly conjugated group")``.

    Examples
    --------
    >>> from solprop.translate.crystal_envelope import CarrierLattice, skipped_terms
    >>> lattice = CarrierLattice(80.0, 80, 40.0, 119.0, True)
    >>> skipped_terms(lattice, 5e-22)
    ('Kerr third-harmonic group', 'Kerr doubly conjugated group')
    >>> skipped_terms(lattice, 0.0)
    ()
    """
    if chi3 is None or chi3 == 0.0 or kerr_harmonics_on_band(lattice):
        return ()
    return KERR_HARMONIC_GROUPS


def envelope_support_refusal(
    grid: EnvelopeGrid, chi3: float | None, product_margin: float
) -> str | None:
    """Return why the crystal route's products cannot run on an envelope grid, or None.

    The fine envelope grid holds absolute bins modulo ``n_to``: a product at bin ``s``
    lands on bin ``t`` of the band when ``s - t`` is a nonzero multiple of ``n_to``,
    whatever the carrier. With ``l`` and ``h`` the lowest and highest active bins
    (:func:`carrier_lattice`), the checks run in this order and the first that fails
    is returned:

    1. With a Kerr term (``chi3`` neither zero nor ``None``), the transverse
       one-half rule: the stated product margin must lie below
       :data:`~solprop.crystal.thresholds.CUBIC_PRODUCT_LIMIT` (section 6.7), in the
       words of :func:`~solprop.translate.crystal_assembly.kerr_support_refusal`.
    2. Always, whatever the crystal's ``d`` tensor, the quadratic rule
       ``n_to > 2 h - l``: the sum frequencies reach ``2 h`` and the difference
       frequencies ``-(h - l)``, each at most ``2 h - l`` from an active bin
       (sections 4.9 and 6.7). For a crystal with no quadratic term whose Kerr groups
       at ``+/- 2 omega0`` are skipped, the rule asks more than the products need
       (``n_to > 2 (h - l)``, below); the route applies it all the same, as the field
       grid's quadratic rule is applied whatever ``d``.
    3. With a Kerr term whose ``+/- 2 omega0`` groups can reach the band
       (:func:`kerr_harmonics_on_band`), the cubic rule ``n_to > 3 h - l``: the third
       harmonic reaches ``3 h`` and the doubly conjugated group ``l - 2 h``
       (section 4.10). With those groups skipped, the Kerr term's remaining group
       reaches ``2 l - h`` to ``2 h - l`` and asks only ``n_to > 2 (h - l)``, which
       rule 2 implies since ``l > 0``.

    The rules are strict: at equality the alias lands on the band's edge with a
    weight of order one. On a grid on the lattice ``l`` and ``h`` are integers and the
    rules are necessary and sufficient. Off the lattice they are real, the carrier is
    not a bin shift and the products leak across all bins at the window's wrap, so
    the rules are necessary, not sufficient.

    The text of a temporal rule names an ``ffac`` that suffices for the grid
    :meth:`~solprop.grid.EnvelopeGrid.from_limits` builds with it and the same other
    arguments, without a requested ``dt``. Without ``dt`` the fine spacing is
    ``2 pi / (ffac span)``, ``span`` the relative frequency span the limits ask for,
    the larger of ``omega_max - omega0`` (``1.1 omega_max - omega0`` without ``thg``)
    and ``omega0 - omega_min / 2``; so ``n_to d_omega = ffac span``, and ``span`` does
    not depend on ``ffac``. In bins of this grid, ``s = n_to / ffac``, and a grid
    rebuilt with ``ffac'`` has a window of ``ffac' s`` of them. The rules compare
    absolute frequencies, ``n_to d_omega > order omega_h - omega_l``, and the rebuilt
    grid's active band lies strictly between ``omega_min / 2`` and ``1.1 omega_max``,
    which are bounded from this grid alone: ``1.1 omega_max <= 1.1 (mu + 1/2 + s)``
    and ``omega_min / 2 >= mu - 1/2 - s`` in bins, since ``span`` reaches both from
    the requested carrier, within half a bin of ``mu`` (:func:`moved_grid` moves it
    at most that far); and, where the
    band ends inside the coarse axis, below its last bin and above its first, by the
    inactive bins next to it, ``h + 1`` and ``l - 1``. With ``u`` and ``v`` the least
    upper and the greatest lower of those bounds,
    ``ffac' >= (order u - v) / s`` suffices, rounded up to a tenth, on the lattice or
    off it; ``order`` is 3 when a Kerr term's groups at ``+/- 2 omega0`` can reach a
    band within the bounds, ``3 v <= u``, and 2 otherwise, so that the factor named
    for the quadratic rule passes the cubic rule as well. The factor always exceeds
    ``ffac``. A grid built with a requested ``dt`` finer than the limits ask for has
    a wider window than ``ffac`` gives, and the factor named does not apply to it.

    Parameters
    ----------
    grid : EnvelopeGrid
        The envelope grid, with at least one active bin.
    chi3 : float or None
        The medium's Kerr coefficient, m^2/V^2; zero or ``None`` is no Kerr term, as
        for :func:`~solprop.translate.crystal_assembly.kerr_support_refusal`.
    product_margin : float
        The stated product margin, the transverse box's half-width over ``k_max``.

    Returns
    -------
    str or None
        The refusal's text, naming ``n_to``, the bound it fails and both bins, with
        :meth:`EnvelopeGrid.from_limits(..., ffac=...)
        <solprop.grid.EnvelopeGrid.from_limits>` as the control and the ``ffac`` that
        suffices, or why none is named (starting "insufficient temporal product
        support"), or the margin and the one-half rule; ``None`` when every rule holds.

    Examples
    --------
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.translate.crystal_envelope import (
    ...     envelope_support_refusal, moved_grid,
    ... )
    >>> grid = moved_grid(
    ...     EnvelopeGrid.from_limits(1e-4, 800e-9, (4e-7, 1e-6), 1e-13, thg=True)
    ... )
    >>> envelope_support_refusal(grid, 0.0, 0.6) is None
    True
    >>> text = envelope_support_refusal(grid, 5e-22, 0.45)
    >>> print(text.split(";")[0])
    insufficient temporal product support for the Kerr term (chi3 = 5e-22 m^2/V^2) \
on an envelope grid: the fine window's n_to = 288 samples are not more than \
3 x 105 - 20 = 295 bins
    >>> print(text.split("; ")[-1])
    the grid has ffac = 6.0: build it with ffac of about 6.3 or more, \
EnvelopeGrid.from_limits(..., ffac=...) with no dt requested
    >>> rebuilt = moved_grid(
    ...     EnvelopeGrid.from_limits(
    ...         1e-4, 800e-9, (4e-7, 1e-6), 1e-13, thg=True, ffac=6.3
    ...     )
    ... )
    >>> envelope_support_refusal(rebuilt, 5e-22, 0.45) is None
    True
    """
    window = _Window(grid.n_t, grid.n_to, grid.ffac)
    if chi3 is None or chi3 == 0.0:
        return _temporal_rules_refusal(
            window, carrier_lattice(grid), 0.0, harmonics=False
        )
    if product_margin >= CUBIC_PRODUCT_LIMIT:
        return _margin_refusal(chi3, product_margin)
    lattice = carrier_lattice(grid)
    harmonics = kerr_harmonics_on_band(lattice)
    return _temporal_rules_refusal(window, lattice, chi3, harmonics=harmonics)


@dataclass(frozen=True)
class _Window:
    """The sizes of an envelope grid the temporal rules and their text read.

    ``n_t`` coarse and ``n_to`` fine samples and the oversampling factor ``ffac``: what
    a grid and a problem's :class:`~solprop.translate.masks.Grids` both carry.
    """

    n_t: int
    n_to: int
    ffac: float


def _temporal_rules_refusal(
    window: _Window, lattice: CarrierLattice, chi3: float, *, harmonics: bool
) -> str | None:
    """Return the first temporal rule of :func:`envelope_support_refusal` that fails.

    Rules 2 and 3 on the fine window of ``window.n_to`` samples and the band of
    ``lattice``: the quadratic rule always, the cubic rule when ``harmonics``, the
    Kerr term's ``+/- 2 omega0`` groups being evaluated. One rule for the assembly and
    for a problem's own check, which knows whether the groups are evaluated from its
    tables.
    """
    n_to = window.n_to
    lowest, highest = _edges(lattice)
    order: Literal[2, 3] | None = None
    if not _rule_holds(n_to, lowest, highest, 2):
        order = 2
    elif harmonics and not _rule_holds(n_to, lowest, highest, 3):
        order = 3
    if order is None:
        return None
    text = _temporal_refusal(n_to, lowest, highest, order, chi3, harmonics)
    return text + _ffac_hint(window, lattice, chi3)


def _ffac_hint(window: _Window, lattice: CarrierLattice, chi3: float) -> str:
    """Write the control closing a temporal rule's refusal: an ``ffac`` that suffices.

    The bound of :func:`envelope_support_refusal`, rounded up to a tenth.
    """
    lowest, highest = _edges(lattice)
    span = window.n_to / window.ffac  # in bins: n_to d_omega = ffac span
    # The requested carrier, which span is measured from, is within half a bin of mu:
    # moved_grid moves it at most that far. 1.1 omega_max <= 1.1 (omega0 + span) and
    # omega_min / 2 >= omega0 - span.
    upper = WINDOW_FACTOR * (lattice.mu + 0.5 + span)
    lower = lattice.mu - 0.5 - span
    half = window.n_t // 2
    if round(lattice.highest - lattice.mu) < window.n_t - half - 1:
        upper = min(upper, highest + 1.0)  # an inactive bin above the band
    if round(lattice.lowest - lattice.mu) > -half:
        lower = max(lower, lowest - 1.0)  # an inactive bin below the band
    order = 3.0 if chi3 != 0.0 and 3.0 * lower <= upper else 2.0
    suffices = math.ceil(10.0 * (order * upper - lower) / span) / 10.0
    return (
        f"; the grid has ffac = {window.ffac!r}: build it with ffac of about "
        f"{suffices:g} or more, EnvelopeGrid.from_limits(..., ffac=...) with no dt "
        "requested"
    )


def _edges(lattice: CarrierLattice) -> tuple[float, float]:
    """Return the band's edges ``l`` and ``h``, as integers on the lattice.

    On the lattice the edges are ``m`` plus integer offsets and carry only the rounding
    of ``mu``, which would decide a comparison at equality (``3 l = h``, ``n_to = 2 h
    - l``) by its sign; off the lattice they are real.
    """
    if lattice.on_lattice:
        return float(round(lattice.lowest)), float(round(lattice.highest))
    return lattice.lowest, lattice.highest


def _rule_holds(n_to: int, lowest: float, highest: float, order: Literal[2, 3]) -> bool:
    """Return whether ``n_to > order * highest - lowest``: strict, absolute bins."""
    return n_to > order * highest - lowest


def _bins(value: float) -> str:
    """Write a bin count: an integer as such, a real one to three decimals."""
    return f"{value:.0f}" if value == round(value) else f"{value:.3f}"


def _temporal_refusal(  # noqa: PLR0917 - the rule's inputs, in order
    n_to: int,
    lowest: float,
    highest: float,
    order: Literal[2, 3],
    chi3: float,
    harmonics: bool,
) -> str:
    """Write the text of a failed temporal rule of :func:`envelope_support_refusal`.

    Up to the control, which :func:`_ffac_hint` writes.
    """
    bound = order * highest - lowest
    if order == 2:
        what = (
            "on an envelope grid under the quadratic rule, which the crystal route "
            "applies whatever the crystal's d tensor"
        )
        reach = (
            f"a quadratic product's sum frequencies reach bin 2 x {_bins(highest)} and "
            f"its difference frequencies bin -({_bins(highest)} - {_bins(lowest)})"
        )
    else:
        what = f"for the Kerr term (chi3 = {chi3!r} m^2/V^2) on an envelope grid"
        reach = (
            f"its third-harmonic group reaches bin 3 x {_bins(highest)} and its "
            f"doubly conjugated group bin {_bins(lowest)} - 2 x {_bins(highest)}, "
            f"and both can reach the band since 3 x {_bins(lowest)} is not above "
            f"{_bins(highest)}"
        )
    also = (
        f"; the Kerr term needs n_to above 3 x {_bins(highest)} - {_bins(lowest)} = "
        f"{_bins(3 * highest - lowest)} as well"
        if order == 2 and harmonics
        else ""
    )
    return (
        f"insufficient temporal product support {what}: "
        f"the fine window's n_to = {n_to} samples are not more than {order} x "
        f"{_bins(highest)} - {_bins(lowest)} = {_bins(bound)} bins; with the active "
        f"band on absolute bins {_bins(lowest)} to {_bins(highest)} (omega / "
        f"d_omega), {reach}; the window stores bins modulo n_to, so a product "
        f"{_bins(bound)} or fewer bins from the band aliases onto it (SEP 8 sections "
        f"4.9, 4.10 and 6.7){also}"
    )


def _margin_refusal(chi3: float, product_margin: float) -> str:
    """Write the one-half rule's refusal, word for word the field grid's.

    The same sentence as
    :func:`~solprop.translate.crystal_assembly.kerr_support_refusal`'s, written here
    because that module builds on this one.
    """
    return (
        f"chi3 is {chi3!r} m^2/V^2 with product_margin = {product_margin!r}: "
        "with a Kerr term the stated product margin must lie below one half, "
        "on every kind, the plane wave included (the one-half rule, SEP 8 "
        "section 6.7; on a transverse axis a cubic Kerr product of three fields "
        "in the product box reaches three times its half-width, which the "
        "grid's period folds back into the box unless the box lies within less "
        "than one half of the axis, and at exactly one half the edge column's "
        "cube folds onto the opposite edge); state product_margin < "
        f"{CUBIC_PRODUCT_LIMIT:g}"
    )
