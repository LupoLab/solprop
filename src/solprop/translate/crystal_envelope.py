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
from typing import Final

import numpy as np
from jaxtyping import Complex

from solprop import fourier
from solprop.constants import C
from solprop.grid import EnvelopeGrid, _fft_order

__all__ = [
    "LATTICE_TOLERANCE",
    "QUALIFIED_COLLAR_FRACTION",
    "CarrierLattice",
    "carrier_lattice",
    "carrier_samples",
    "collar_qualifies",
    "moved_grid",
]

LATTICE_TOLERANCE: Final = 1e-9
"""How far ``omega0 / d_omega`` may sit from an integer and count as on the lattice.

Absolute, in bins. A grid whose carrier was put on the lattice carries the rounding of
``2 pi c / (2 pi c / (m d_omega))``, a few units in the last place of ``m``, far below
this; a carrier a billionth of a bin off makes a phase jump at the window's wrap of at
most ``2 pi 1e-9`` of the product there, below any effect section 4.9 describes."""

QUALIFIED_COLLAR_FRACTION: Final = 0.1
"""The least width of each temporal collar, as a fraction of the realised window.

The measured case of SEP 8 Part II, Phase 0 report, measurement 3: moving the carrier
onto the lattice was harmless with the grid's default collar and the route's default
absorber, where a requested window of 133.9 fs sat in a realised period of 167.4 fs, so
each collar was ``(167.4 - 133.9) / 2 / 167.4 = 0.1000`` of the period (section 4.9).
It is the measured value, deliberately not tied to
:data:`~solprop.grid.DEFAULT_COLLAR_FRACTION`, so that a change of the grid's default
cannot change what qualifies without a measurement."""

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
    mu = grid.omega0 / grid.d_omega
    nearest = int(np.rint(mu))
    offsets = np.rint((grid.omega - grid.omega0) / grid.d_omega)[grid.active_mask]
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
    wavelength = 2.0 * math.pi * C / (lattice.bin * grid.d_omega)
    omega0 = 2.0 * math.pi * C / wavelength
    # The axes come from the class's own formula, offset times d_omega plus omega0:
    # integer bins times d_omega would differ from it in the last place, and validate()
    # compares with no absolute slack, which fails where a bin sits at absolute zero.
    omega_fine = _fft_order(grid.n_to) * grid.d_omega + omega0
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
        Complex unit-modulus samples, shape ``(n_to,)``.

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
        return np.exp(1j * grid.omega0 * grid.t_fine)
    m = lattice.bin
    n_to = grid.n_to
    # Reduced modulo n_to in integers, so the phase never carries the rounding of a
    # large product: omega0 t_n = 2 pi m n / n_to - pi m on the centred axis.
    turns = (m * np.arange(n_to)) % n_to
    sign = -1.0 if m % 2 else 1.0
    return sign * np.exp(2j * np.pi * turns / n_to)


def collar_qualifies(grid: EnvelopeGrid) -> bool:
    """Return whether the grid's temporal collar is as wide as the measured case.

    Each side of the temporal collar must be at least
    :data:`QUALIFIED_COLLAR_FRACTION` of the realised window ``T = n_to dt_fine``
    (section 4.9; Part II, Phase 0 report, measurement 3). The other half of the
    qualification, a temporal absorber, is a property of the run, not of the grid.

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
    least = QUALIFIED_COLLAR_FRACTION * grid.n_to * grid.dt_fine * (1.0 - _COLLAR_RTOL)
    collar = grid.t_collar
    return collar.width_low >= least and collar.width_high >= least
