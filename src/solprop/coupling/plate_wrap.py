# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""Count the light that a birefringent plate moves out of a plane's window (SEP 62).

A plate gives each plane wave two modes, each with its own delay and sideways shift
(SEP 62 section 4.7). A plane is periodic in time and in space, so light moved past an
end comes back in at the other, at a wrong time or place and with nothing to show it.
:func:`late_share` counts what leaves in time and :func:`shifted_shares` what leaves
along x and along y.

The count runs along records: one column's spectrum in time; in space, the columns along
one transverse axis at one frequency. A record is set in a window several times as long,
empty elsewhere, where its spectrum is known on a finer grid. There the plate acts on it
and what lies outside the first window is summed, as
:func:`solprop.coupling.moves.energy_outside` does for one delay. The plate's action is

.. math::

    e^{i\bar\varphi}\left[\cos\tfrac\delta2+i\sin\tfrac\delta2
    \begin{pmatrix}\cos2\vartheta&\sin2\vartheta\\
    \sin2\vartheta&-\cos2\vartheta\end{pmatrix}\right],

with :math:`\bar\varphi` the mean of the modes' phases, whose slope is the mean of
their moves, :math:`\delta` the slow mode's phase less the fast one's and
:math:`\vartheta` the direction of the slow one. A mode by itself is no smooth function
of the wave: its sign is arbitrary, two modes that cross change places, and round an
optic axis their directions turn through every angle. The vector
:math:`\delta\,(\cos2\vartheta,\sin2\vartheta)` is smooth through all of these, and it
is what is interpolated on the finer grid.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from jaxtyping import Bool, Complex, Float
from scipy import fft

from solprop.exceptions import CouplingError
from solprop.grid import FreeGrid

__all__ = ["ModeMoves", "late_share", "mode_parts", "shifted_shares"]

_LENGTHS = (4, 5, 7, 9, 11, 16)
"""Lengths, in windows, of the longer window that a record may take."""
_CLEAR = 1.25
"""Moves, in windows, that must not come round to a longer window's start.

Light moved by one window has left the first whatever its place there, and the rest is
room for what the move spreads.
"""
_EMPTY = 1e-9
"""Share of the energy that the count may leave out or misplace."""
_SLICE = 2**19
"""Samples held at a time in double precision (16 MiB of field)."""
_TILE = 2**18
"""Samples of one tile's longer records (8 MiB of field)."""


@dataclass(frozen=True, eq=False)
class ModeMoves:
    """What a plate does to each plane wave's place in time and space.

    From a solution of the plate for each wave, slow mode first, `retardance` is the
    difference of the two phases, and `delay` and `shift` are the means of the two
    modes' values. A bin without light may hold any finite value in all but `field`: it
    is not read. Single precision is enough, but for `retardance`, which a thick plate
    makes thousands of radians: 40 bytes a sample.

    Attributes
    ----------
    field : numpy.ndarray
        The field's two components on the plate's transverse axes, in the optics
        convention, their phase counted from the window's first sample and first node
        (the conjugate of the stored spectrum), and scaled so that
        ``abs(field)**2`` is the energy that leaves the plate's bulk; shape
        ``(n_modes, 2, n_bin)``. Exactly zero where the plate has no solution, as for an
        evanescent wave. The columns are in the grid's order, x fastest; the bins are
        neighbours, in ascending frequency, with zeros in any gap.
    direction : numpy.ndarray
        Angle of the slow mode's polarisation from the first of those axes, rad, modulo
        pi, shape ``(n_modes, n_bin)``; the fast mode is at right angles to it.
    retardance : numpy.ndarray
        Phase of the slow mode less that of the fast one from face to face, rad, in
        full and not modulo a turn, shape ``(n_modes, n_bin)``. Zero for an isotropic
        plate. With the modes exchanged it changes sign.
    delay : numpy.ndarray
        Mean of the two modes' group delays, s, shape ``(n_modes, n_bin)``.
    shift : numpy.ndarray
        Mean of the two modes' sideways shifts along x and y, m, shape
        ``(n_modes, 2, n_bin)``.

    Raises
    ------
    CouplingError
        If a value is not finite.
    """

    field: Complex[np.ndarray, "n_modes 2 n_bin"]
    direction: Float[np.ndarray, "n_modes n_bin"]
    retardance: Float[np.ndarray, "n_modes n_bin"]
    delay: Float[np.ndarray, "n_modes n_bin"]
    shift: Float[np.ndarray, "n_modes 2 n_bin"]

    def __post_init__(self) -> None:
        """Refuse values that would make a share undefined, which no level catches."""
        for name in ("field", "direction", "retardance", "delay", "shift"):
            values = getattr(self, name)
            bad = values.size - np.count_nonzero(np.isfinite(values))
            if bad:
                msg = (
                    f"ModeMoves.{name} holds {bad} values that are not finite, so the "
                    "light that the plate moves out of the window cannot be counted. "
                    "The likely cause is a wave for which the plate has no solution, "
                    "evanescent outside or inside it: give it a zero field and any "
                    "finite phase and moves"
                )
                raise CouplingError(msg)


def mode_parts(
    direction: Float[np.ndarray, "..."],
    x: Complex[np.ndarray, "..."],
    y: Complex[np.ndarray, "..."],
) -> tuple[Complex[np.ndarray, "..."], Complex[np.ndarray, "..."]]:
    """Return a field's parts along a plate's two modes.

    Parameters
    ----------
    direction : numpy.ndarray
        Angle of the slow mode's polarisation from the plate's x axis, rad.
    x, y : numpy.ndarray
        The equal-flux field on the plate's transverse axes, of the same shape.

    Returns
    -------
    slow : numpy.ndarray
        The part along `direction`, of that shape.
    fast : numpy.ndarray
        The part at right angles to it, of that shape.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.plate_wrap import mode_parts
    >>> along_y = np.zeros(1) + 0j, np.ones(1) + 0j
    >>> slow, fast = mode_parts(np.array([np.pi / 6]), *along_y)
    >>> f"{slow[0].real:.3f} {fast[0].real:.3f}"
    '0.500 0.866'
    """
    cosine, sine = np.cos(direction), np.sin(direction)
    return cosine * x + sine * y, cosine * y - sine * x


def late_share(moves: ModeMoves, removed: float, window: float) -> float:
    """Return the share of the energy that a plate's delays move out of the time window.

    Light that moves by more than 1.25 windows is counted however far it goes. Where a
    plate spreads light over tens of windows, a share near one can still read low: by
    0.066 at worst, 0.824 for 0.890, in some 4000 random plates and pulses, and by more
    than 0.005 only for shares above 0.88.

    Parameters
    ----------
    moves : ModeMoves
        The field, and the phases and delays of the plate's modes.
    removed : float
        Delay removed from the whole field, s.
    window : float
        Length of the time window, s: the period of the record, ``n_t * dt``.

    Returns
    -------
    float
        Share in [0, 1]; zero for a dark plane.

    Examples
    --------
    A pulse at the middle of its window, half of it in a mode delayed by a window:

    >>> import numpy as np
    >>> from solprop.coupling.plate_wrap import ModeMoves, late_share
    >>> window, bins = 1e-12, np.arange(33)
    >>> pulse = (-1.0) ** bins * np.exp(-(((bins - 16) / 5) ** 2))
    >>> field = np.stack([pulse, pulse])[None] + 0j
    >>> retardance = 2 * np.pi * bins[None]  # rad: one turn a bin is one window
    >>> mean = np.full((1, 33), window / 2)
    >>> still = np.zeros((1, 2, 33))
    >>> plate = ModeMoves(field, np.zeros((1, 33)), retardance, mean, still)
    >>> f"{late_share(plate, 0.0, window):.3f}"
    '0.500'
    """
    n_modes, _, n_bin = moves.field.shape
    slices = _slices(n_modes, n_bin)
    return _share(moves, moves.delay, (removed, window), slices, _columns)


def shifted_shares(
    moves: ModeMoves, removed: tuple[float, float], space: FreeGrid
) -> tuple[float, float]:
    """Return the shares that a plate's shifts move out of the window in x and in y.

    Light that leaves past a corner is in both shares.

    A field cut sharply at the scale of the grid, as by an aperture's hard edge, rings
    between its nodes over the whole window, and some of that reads as outside after any
    move that is not of whole cells. The reading falls as the square of the spacing. For
    a flat beam or slit at least a tenth of the window wide it was up to 9e-4 with 64
    nodes across the window, 2e-4 with 128 and 6e-5 with 256, and three times as much
    for a width of a thirtieth.

    Parameters
    ----------
    moves : ModeMoves
        The field, and the phases and shifts of the plate's modes, on the columns of
        `space`.
    removed : tuple of float
        Shift along x and y removed from the whole field, m.
    space : solprop.grid.FreeGrid
        The Cartesian or line grid of the columns.

    Returns
    -------
    tuple of float
        Shares in [0, 1] of the energy past the window's ends in x and in y, half a
        period either side of its middle; the second is zero on a line grid, uniform in
        y. Both are zero for a dark plane.

    Raises
    ------
    CouplingError
        If `space` has another number of columns than the field.

    Examples
    --------
    A beam on the axis, half of it in a mode moved by a window along x:

    >>> import numpy as np
    >>> from solprop.coupling.plate_wrap import ModeMoves, shifted_shares
    >>> from solprop.grid import LineGrid
    >>> line = LineGrid(1e-4, 32)
    >>> beam = np.conj(np.fft.fft(np.exp(-((line.x / 2e-5) ** 2))))
    >>> field = np.stack([beam, beam], axis=1)[:, :, None]
    >>> none = np.zeros((32, 1))
    >>> shift = np.zeros((32, 2, 1))
    >>> shift[:, 0] = 1e-4
    >>> plate = ModeMoves(field, none, line.k_x[:, None] * 2e-4, none, shift)
    >>> x, y = shifted_shares(plate, (0.0, 0.0), line)
    >>> f"{x:.3f}", y
    ('0.500', 0.0)
    """
    n_modes, _, n_bin = moves.field.shape
    if n_modes != space.n_columns:
        msg = (
            f"the field has {n_modes} columns and {space!r} has {space.n_columns}: "
            "give the grid that the plate's waves were taken from"
        )
        raise CouplingError(msg)
    columns = np.arange(n_modes).reshape(space.n_y, space.n_x)
    # The optics field is a sum of exp(-i k r) over the stored axis k, so that records
    # in ascending k have their positive moves towards +x and +y.
    along_x = columns[:, np.argsort(space.k_x)]
    along_y = columns[np.argsort(space.k_y)].T
    shares = [0.0, 0.0]
    for axis, (order, k) in enumerate(((along_x, space.k_x), (along_y, space.k_y))):
        n_rows, n_along = order.shape
        if n_along == 1:
            continue
        shares[axis] = _share(
            moves,
            moves.shift[:, axis],
            (removed[axis], 2 * np.pi / float(k[1])),
            _slices(n_rows, n_along * n_bin),
            partial(_rows, order),
        )
    return shares[0], shares[1]


def _slices(n_rows: int, n_each: int) -> list[slice]:
    """Return slices over `n_rows` rows of `n_each` samples, `_SLICE` samples each."""
    step = max(1, _SLICE // n_each)
    return [slice(a, min(a + step, n_rows)) for a in range(0, n_rows, step)]


def _columns(values: np.ndarray, rows: slice) -> np.ndarray:
    """Return some columns, each a record over its bins."""
    return values[rows]


def _rows(order: np.ndarray, values: np.ndarray, rows: slice) -> np.ndarray:
    """Return some rows of columns, a record along the row for each row and bin."""
    records = np.moveaxis(values[order[rows]], 1, -1)
    records = np.moveaxis(records, -2, 1)
    return records.reshape(-1, *records.shape[2:])


def _share(
    moves: ModeMoves,
    mean: Float[np.ndarray, "n_modes n_bin"],
    along: tuple[float, float],
    slices: list[slice],
    arrange: Callable[[np.ndarray, slice], np.ndarray],
) -> float:
    """Return the share of the energy that leaves the window along one axis.

    - ``mean``: the mean of the modes' moves along the axis, s or m.
    - ``along``: the move removed from the whole field and the window's length.
    - ``arrange``: a slice of an array's records, the record's own axis last.
    """
    energies = [
        np.sum(np.abs(arrange(moves.field, rows)) ** 2, axis=(1, 2), dtype=float)
        for rows in slices
    ]
    ranked = np.sort(np.concatenate(energies))
    total = float(np.sum(ranked))
    if total == 0:
        return 0.0
    # The emptiest records, together below `_EMPTY` of the energy, are left out.
    floor = ranked[np.searchsorted(np.cumsum(ranked), _EMPTY * total, side="right")]
    removed, window = along
    outside = 0.0
    for rows, energy in zip(slices, energies, strict=True):
        live = np.flatnonzero(energy >= floor)
        if not live.size:
            continue
        field = arrange(moves.field, rows)[live].astype(np.complex128)
        twice = 2 * arrange(moves.direction, rows)[live].astype(np.float64)
        moved = (arrange(mean, rows)[live].astype(np.float64) - removed) / window
        # The vector of the module's docstring, and the mean move after it.
        action = arrange(moves.retardance, rows)[live, None] * np.stack(
            [np.cos(twice), np.sin(twice), np.zeros(twice.shape)], axis=1
        )
        action[:, 2] = moved
        action = _across_dark(action, np.any(field, axis=1))
        lengths, far = _longer(field, twice, action)
        counted = np.zeros(live.size)
        for longer in np.unique(lengths):
            some = np.flatnonzero(lengths == longer)
            tile = max(1, _TILE // (int(longer) * field.shape[2]))
            for first in range(0, some.size, tile):
                part = some[first : first + tile]
                counted[part] = _energy_outside(field[part], action[part], int(longer))
        # Light that moves far is outside even where the longer window brings it back.
        outside += float(np.sum(np.maximum(counted, far)))
    return min(outside / total, 1.0)


def _across_dark(
    values: Float[np.ndarray, "n_record 3 n_band"],
    lit: Bool[np.ndarray, "n_record n_band"],
) -> Float[np.ndarray, "n_record 3 n_band"]:
    """Return `values` carried in a straight line over samples without light.

    What a dark sample holds would otherwise bend the interpolation next to it. Past the
    last lit sample the value there is kept.
    """
    if np.all(lit):
        return values
    n_band = lit.shape[1]
    at = np.arange(n_band)
    before = np.maximum.accumulate(np.where(lit, at, -1), axis=1)
    after = np.where(lit, at, n_band)[:, ::-1]
    after = np.minimum.accumulate(after, axis=1)[:, ::-1]
    before, after = (
        np.where(before < 0, after, before),
        np.where(after == n_band, before, after),
    )
    part = ((at - before) / np.maximum(after - before, 1))[:, None]
    low = np.take_along_axis(values, before[:, None], axis=2)
    return low + part * (np.take_along_axis(values, after[:, None], axis=2) - low)


def _longer(
    field: Complex[np.ndarray, "n_record 2 n_band"],
    twice: Float[np.ndarray, "n_record n_band"],
    action: Float[np.ndarray, "n_record 3 n_band"],
) -> tuple[np.ndarray, Float[np.ndarray, " n_record"]]:
    """Return each record's longer window, in windows, and its energy that moves far.

    The longer window is periodic too. It is the shortest whose length brings no light
    from far outside back round to its start, or the one that brings the least. A move
    of more than `_CLEAR` is far.

    - ``twice``: twice the slow mode's direction, rad.
    """
    cosine, sine = np.cos(twice / 2), np.sin(twice / 2)
    slow = np.abs(cosine * field[:, 0] + sine * field[:, 1]) ** 2
    fast = np.abs(cosine * field[:, 1] - sine * field[:, 0]) ** 2
    ends = np.pad(
        action[:, :2], ((0, 0), (0, 0), (1, 1)), "reflect", reflect_type="odd"
    )
    slope = (ends[..., 2:] - ends[..., :-2]) / 2
    # Half of what the modes part by: a phase of one turn a bin is a move of a window.
    half = (np.cos(twice) * slope[:, 0] + np.sin(twice) * slope[:, 1]) / (4 * np.pi)
    modes = ((slow, action[:, 2] + half), (fast, action[:, 2] - half))
    far = np.zeros(len(field))
    for energy, move in modes:
        far += np.sum(energy * (np.abs(move) > _CLEAR), axis=1)
    back = []
    for length in _LENGTHS:
        light = np.zeros(len(field))
        for energy, move in modes:
            rounds = np.round(move / length)
            near = (rounds != 0) & (np.abs(move - length * rounds) < _CLEAR)
            light += np.sum(energy * near, axis=1)
        back.append(light)
    # Light below the count's own allowance is as good as none.
    allowed = _EMPTY * np.sum(slow + fast, axis=1)
    least = np.argmin(np.where(np.array(back) <= allowed, 0.0, back), axis=0)
    return np.array(_LENGTHS)[least], far


def _energy_outside(
    field: Complex[np.ndarray, "n_record 2 n_band"],
    action: Float[np.ndarray, "n_record 3 n_band"],
    longer: int,
) -> Float[np.ndarray, " n_record"]:
    """Return the energy that the plate puts outside the window of each record.

    :func:`solprop.coupling.moves.energy_outside` for two components that a plate mixes.

    - ``action``: the vector of the retardance, rad, and the mean move, in windows.
    - ``longer``: length of the longer window, in windows.
    """
    n_band = field.shape[2]
    n_short = int(fft.next_fast_len(n_band))
    n_long = longer * n_short
    # Sampled at the middle of its n_short cells, which then fill the window exactly.
    middle = np.exp(-1j * np.pi * np.arange(n_band) / n_short)
    record = fft.fft(field * middle, n=n_short, axis=2)
    # The finer grid runs from below the band to above it, half of the padding on each
    # side; taking its bins in this order only turns the phase of the moved record.
    below = (longer * (n_short - n_band) + longer - 1) // 2
    position = np.arange(n_long) - below
    finer = fft.ifft(record, n=n_long, axis=2)[:, :, position % n_long]
    along, across, move = np.moveaxis(_interpolate(action, position / longer), 1, 0)
    turns = np.zeros(move.shape)
    np.cumsum((move[:, 1:] + move[:, :-1]) / (2 * longer), axis=1, out=turns[:, 1:])
    mean = np.exp(2j * np.pi * turns)
    size = np.hypot(along, across)
    still = np.cos(size / 2)
    # sin(size / 2) / size, which is 1/2 where the modes meet.
    mixing = 0.5j * np.sinc(size / (2 * np.pi))
    along, across = mixing * along, mixing * across
    moved = np.stack(
        [
            mean * ((still + along) * finer[:, 0] + across * finer[:, 1]),
            mean * (across * finer[:, 0] + (still - along) * finer[:, 1]),
        ]
    )
    moved = fft.fft(moved, axis=2, overwrite_x=True)
    return np.sum(np.abs(moved[:, :, n_short:]) ** 2, axis=(0, 2)) / n_short


def _interpolate(
    values: Float[np.ndarray, "n_record 3 n_band"], position: Float[np.ndarray, " n"]
) -> Float[np.ndarray, "n_record 3 n"]:
    """Return samples between those of `values`, by the cubic through four neighbours.

    A retardance of thousands of radians whose axes turn along the record needs more
    than a straight line. Past the ends the values go on as they came.

    - ``position``: in samples of the band, within a few of its ends.
    """
    room = 3 + math.ceil(max(-position[0], position[-1] - values.shape[2] + 1))
    padded = np.pad(
        values, ((0, 0), (0, 0), (room, room)), "reflect", reflect_type="odd"
    )
    base = np.floor(position).astype(int)
    f = position - base
    weights = (
        -f * (1 - f) * (2 - f) / 6,
        (1 + f) * (1 - f) * (2 - f) / 2,
        (1 + f) * f * (2 - f) / 2,
        -(1 + f) * f * (1 - f) / 6,
    )
    out = np.zeros((*values.shape[:2], position.size))
    for offset, weight in enumerate(weights):
        out += weight * padded[:, :, base + room - 1 + offset]
    return out
