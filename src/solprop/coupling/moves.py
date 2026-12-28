# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""Count the light that an element moves out of a plane's time window.

A plane's record is periodic in its time window, so light that an element delays past
the end of the window reappears at its start, at a wrong time and without a sign in the
spectrum. :func:`energy_outside` moves records along one periodic axis in a longer
window, which holds the result, and sums what lies outside the first.
:func:`share_outside_window` runs it over the columns of a plane
(``docs/guide/workflows/coupling.md``). A delay common to every frequency needs none of
that: :func:`delayed_shares` counts the samples it carries out.

What is counted is what one element moves out of the window, given its input as the
window shows it: the duration, the chirp and the place of the light in the window all
count, and so does the dispersion of each part's own delay. Light that wrapped before
the element is taken where the window shows it.
"""

from collections.abc import Callable, Sequence

import numpy as np
from jaxtyping import Complex, Float
from scipy import fft

from solprop.exceptions import CouplingError
from solprop.grid import TimeGrid

__all__ = ["DelayedParts", "delayed_shares", "energy_outside", "share_outside_window"]

_LONGER = 4
"""Length of the window that holds the moved records, in windows."""
_HELD = 1.25
"""Largest move applied, in windows: beyond one window all of a record is outside."""
_EMPTY = 1e-9
"""Share of the energy, in the emptiest parts, that the count leaves out."""
_STEP_ROUNDING = 1e-6
"""Share of a time step by which a sample's own step gives way to rounding."""
_TILE = 2**20
"""Complex elements of one tile's longer record (16 MiB)."""

DelayedParts = Callable[
    [slice],
    tuple[
        Complex[np.ndarray, "n_chunk n_part n_band"],
        Float[np.ndarray, "n_chunk n_part n_band"],
    ],
]
"""The amplitudes and delays (s) of a slice of whole columns.

``n_part`` counts what is delayed on its own within a column: the polarisation
components of a gap. A birefringent plate turns its modes with the wave, and has its own
count in :mod:`solprop.coupling.plate_wrap`.
"""


def delayed_shares(
    power: Float[np.ndarray, " n_t"], grid: TimeGrid, delay: float
) -> tuple[float, float, float]:
    """Return the shares of a pulse's energy that one delay carries out of the window.

    Each sample moves by `delay`, unwrapped, and with it the step of time it stands for,
    half on each side: the counterpart in time of
    :func:`~solprop.coupling.position.crossing_shares`, for a delay common to every
    frequency, where a sample's own time says whether it leaves. The inner window is the
    time window less its collar, which is the window the grid was asked for.

    Compare the first share with the second, so that a pulse that already reaches into
    the collar may move, and the third with a fixed budget, since the light in the
    collar before need not be the light that wraps. The delay is periodic in the record,
    and what it then puts in the collar is no more than the first share, to half a step
    of the delay.

    Parameters
    ----------
    power : numpy.ndarray
        The power at each time sample ``grid.t``, any unit, shape ``(n_t,)``.
    grid : solprop.grid.TimeGrid
        The temporal grid.
    delay : float
        How much later the pulse arrives, s; negative for earlier.

    Returns
    -------
    tuple of float
        The share outside the inner window after the delay, the share there before it,
        and the share past the record's ends, which wraps. Zero for no power.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.moves import delayed_shares
    >>> from solprop.grid import FieldGrid
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 2e-6), 200e-15)
    >>> pulse = np.exp(-((grid.t / 10e-15) ** 2))
    >>> [round(share, 6) for share in delayed_shares(pulse, grid, 5 * grid.t[-1])]
    [1.0, 0.0, 1.0]
    """
    total = float(np.sum(power))
    if total == 0.0:
        return 0.0, 0.0, 0.0
    t = np.asarray(grid.t)
    collar = grid.t_collar
    inner = t[(t >= collar.one_low) & (t <= collar.one_high)]
    # Half a step past the end samples, as in space: the record is one period long, so a
    # delay far below a step does not count a whole sample of continuous light as lost.
    half = (0.5 + _STEP_ROUNDING) * grid.dt

    def _outside(moved: np.ndarray, held: np.ndarray) -> float:
        """Return the share of the power at times beyond those of `held`."""
        within = (moved >= held[0] - half) & (moved <= held[-1] + half)
        return float(np.sum(power[~within])) / total

    return _outside(t + delay, inner), _outside(t, inner), _outside(t + delay, t)


def energy_outside(
    amplitudes: Complex[np.ndarray, "n_record n_band"],
    moves: Float[np.ndarray, "n_record n_band"],
) -> float:
    r"""Return the energy that moves carry out of the window their records lie in.

    A record is periodic in a window along one axis, and its band is ``n_band``
    neighbouring bins of the conjugate variable. The record is set in a window four
    times as long, empty elsewhere, where the band is known on a four times finer grid.
    There it takes the phase of the move, integrated over the band with the move linear
    between bins, so that a move that differs between bins also spreads the record. A
    move is held to 1.25 windows, which puts the whole record outside and keeps it from
    coming round the longer window.

    An amplitude must be continuous over the band. A sign or phase that jumps between
    bins, as an arbitrary choice of a mode's sign can, is read as a record that fills
    the window: a flip in mid-band made a move of 100 fs read 2.8 % outside where the
    truth is none.

    Parameters
    ----------
    amplitudes : numpy.ndarray
        Amplitude :math:`A_k` of each bin in ascending order, scaled so that
        ``abs(amplitudes)**2`` is energy, shape ``(n_record, n_band)``. The record is
        :math:`\sum_kA_ke^{-2\pi iks}` at the fraction :math:`s` of the window from its
        start.
    moves : numpy.ndarray
        Move of each bin towards larger :math:`s`, in windows, same shape.

    Returns
    -------
    float
        The energy outside the window, in the unit of ``abs(amplitudes)**2``.

    Examples
    --------
    A record at the middle of its window, moved by a quarter and by a whole window:

    >>> import numpy as np
    >>> from solprop.coupling.moves import energy_outside
    >>> bins = np.arange(33)
    >>> middle = (-1.0) ** bins * np.exp(-(((bins - 16) / 5) ** 2)) + 0j
    >>> total = np.sum(np.abs(middle) ** 2)
    >>> for move in (0.25, 1.0):
    ...     moved = energy_outside(middle[None], np.full((1, 33), move))
    ...     print(f"{moved / total:.3f}")
    0.000
    1.000
    """
    n_band = amplitudes.shape[1]
    n_short = int(fft.next_fast_len(n_band))
    n_long = _LONGER * n_short
    # Sampled at the middle of its n_short cells, which then fill the window exactly.
    middle = np.exp(-1j * np.pi * np.arange(n_band) / n_short)
    record = fft.fft(amplitudes * middle, n=n_short, axis=1)
    # The finer grid runs from below the band to above it, half of the padding on each
    # side; taking its bins in this order only turns the phase of the moved record.
    below = (_LONGER * (n_short - n_band) + _LONGER - 1) // 2
    position = np.arange(n_long) - below
    lower = np.clip(position // _LONGER, 0, n_band - 1)
    upper = np.minimum(lower + 1, n_band - 1)
    fraction = np.clip(position / _LONGER - lower, 0.0, 1.0)
    held = np.clip(moves, -_HELD, _HELD)
    move = held[:, lower] * (1 - fraction) + held[:, upper] * fraction
    turns = np.zeros(move.shape)
    np.cumsum((move[:, 1:] + move[:, :-1]) / (2 * _LONGER), axis=1, out=turns[:, 1:])
    finer = fft.ifft(record, n=n_long, axis=1)[:, position % n_long]
    moved = fft.fft(finer * np.exp(2j * np.pi * turns), axis=1)
    return float(np.sum(np.abs(moved[:, n_short:]) ** 2)) / n_short


def share_outside_window(
    parts: DelayedParts, columns: Sequence[slice], removed: float, window: float
) -> float:
    r"""Return the share of a plane's energy that delays move out of its time window.

    Each part of each column is moved on its own by its delay less `removed`
    (:func:`energy_outside`). A slice of columns is held at a time and moved in tiles of
    16 MiB, and the emptiest parts, together below 1e-9 of the energy, are left out.

    Parameters
    ----------
    parts : callable
        For a slice of whole columns, the pair ``(amplitudes, delays)``, each of shape
        ``(n_chunk, n_part, n_band)`` with the band in ascending frequency. The
        amplitudes are in the optics convention, their phase counted from the window's
        first sample, and scaled so that ``abs(amplitudes)**2`` summed over parts and
        bins is energy. **Each part's amplitude must be continuous in frequency**: the
        sign of a mode is to be followed through the band, not chosen bin by bin
        (:func:`energy_outside`). The delays are in s. Called twice for each slice.
    columns : sequence of slice
        Slices that cover the plane's columns.
    removed : float
        Delay removed from the whole field, s.
    window : float
        Length of the time window, s: :math:`2\pi` over the spacing of the bins.

    Returns
    -------
    float
        Share in [0, 1]; zero for a dark plane.

    Raises
    ------
    CouplingError
        If an amplitude, or a delay in a part that is counted, is not finite.
    """
    energies = [np.sum(np.abs(parts(one)[0]) ** 2, axis=2).ravel() for one in columns]
    ranked = np.sort(np.concatenate(energies))
    total = float(np.sum(ranked))
    if not np.isfinite(total):
        msg = (
            "the amplitudes hold values that are not finite, so the light that leaves "
            "the time window cannot be counted. The likely cause is a field that was "
            "not finite before the element"
        )
        raise CouplingError(msg)
    if total == 0:
        return 0.0
    kept = np.searchsorted(np.cumsum(ranked), _EMPTY * total, side="right")
    floor = ranked[kept]
    outside = 0.0
    for one, energy in zip(columns, energies, strict=True):
        live = np.flatnonzero(energy >= floor)
        if not live.size:
            continue
        amplitudes, delays = parts(one)
        n_band = amplitudes.shape[2]
        records = amplitudes.reshape(-1, n_band)[live]
        moves = (delays.reshape(-1, n_band)[live] - removed) / window
        if not np.all(np.isfinite(moves)):
            msg = (
                "the delays hold values that are not finite, so the light that leaves "
                "the time window cannot be counted. The likely cause is a wave that "
                "does not propagate, evanescent in the element: give it any finite "
                "delay and a zero amplitude"
            )
            raise CouplingError(msg)
        tile = max(1, _TILE // (_LONGER * n_band))
        for first in range(0, live.size, tile):
            some = slice(first, first + tile)
            outside += energy_outside(records[some], moves[some])
    return min(outside / total, 1.0)
