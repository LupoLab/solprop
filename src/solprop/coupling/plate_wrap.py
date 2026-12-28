# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""Count the light that a birefringent plate moves out of a plane's window (SEP 62).

A plate gives each plane wave two modes, each with its own delay and sideways shift
(SEP 62 section 4.7). A plane is periodic in time and in space, so light moved past an
end comes back in at the other, at a wrong time or place and with nothing to show it.
:func:`late_share` counts what leaves in time and :func:`shifted_shares` what leaves
along x and along y, by :func:`solprop.coupling.moves.share_outside_window`.

That count runs along records: one column's spectrum in time; in space, the columns
along one transverse axis at one frequency. It needs an amplitude continuous along the
record. A mode's amplitude is not: its sign is arbitrary, near an optic axis its
polarisation turns by any angle from one column to the next, and where two modes cross,
slow and fast change places. :func:`fixed_axes` therefore splits a record along two
polarisations that stay the same over all of it, those of the modes where the record is
strongest, and moves each part by the mean of the modes' moves, weighted by the energy
it puts into each. Where the modes do not turn the parts are the modes. Where they turn
fast, near an optic axis, their moves agree.
"""

from dataclasses import dataclass

import numpy as np
from jaxtyping import Complex, Float

from solprop.coupling.moves import share_outside_window
from solprop.grid import FreeGrid

__all__ = ["ModeMoves", "fixed_axes", "late_share", "shifted_shares"]

_SLICE = 2**19
"""Samples held at a time in double precision (16 MiB of field)."""


@dataclass(frozen=True, eq=False)
class ModeMoves:
    """What a plate does to each plane wave's place in time and space.

    Single precision is enough, 44 bytes a sample. Every value is finite, on dark
    samples too.

    Attributes
    ----------
    field : numpy.ndarray
        The field's two components on the plate's transverse axes, in the optics
        convention, their phase counted from the window's first sample and first node
        (the conjugate of the stored spectrum), and scaled so that
        ``abs(field)**2`` is the energy that leaves the plate's bulk; shape
        ``(n_modes, 2, n_bin)``. The columns are in the grid's order, x fastest; the
        bins are neighbours, in ascending frequency, with zeros in any gap.
    direction : numpy.ndarray
        Angle of the slow mode's polarisation from the first of those axes, rad, modulo
        pi, shape ``(n_modes, n_bin)``; the fast mode is at right angles to it.
    delay : numpy.ndarray
        Delay of the slow and the fast mode, s, shape ``(n_modes, 2, n_bin)``.
    shift : numpy.ndarray
        Sideways shift of the slow and the fast mode, m, along x and y, shape
        ``(n_modes, 2, 2, n_bin)``, the mode before the axis.
    """

    field: Complex[np.ndarray, "n_modes 2 n_bin"]
    direction: Float[np.ndarray, "n_modes n_bin"]
    delay: Float[np.ndarray, "n_modes 2 n_bin"]
    shift: Float[np.ndarray, "n_modes 2 2 n_bin"]


def fixed_axes(
    field: Complex[np.ndarray, "n_record 2 n_bin"],
    direction: Float[np.ndarray, "n_record n_bin"],
    moves: Float[np.ndarray, "n_record 2 n_bin"],
) -> tuple[
    Complex[np.ndarray, "n_record 2 n_bin"], Float[np.ndarray, "n_record 2 n_bin"]
]:
    r"""Split records along two polarisations that stay the same over each record.

    They are the modes' polarisations at the record's strongest bin. A part at the angle
    :math:`\vartheta` from a mode has the share :math:`\cos^2\vartheta` of its energy
    in it, and moves by the mean of the two modes' moves with those weights. The sign
    and the order of the modes do not matter.

    Parameters
    ----------
    field : numpy.ndarray
        Two transverse components along each record, shape ``(n_record, 2, n_bin)``.
    direction : numpy.ndarray
        Angle of the first mode's polarisation, rad, shape ``(n_record, n_bin)``; the
        second is at right angles to it.
    moves : numpy.ndarray
        Move of each mode, in any unit, shape ``(n_record, 2, n_bin)``.

    Returns
    -------
    parts : numpy.ndarray
        Amplitude of each part, shape ``(n_record, 2, n_bin)``. The parts have the
        field's energy at every bin.
    part_moves : numpy.ndarray
        Move of each part in the unit of `moves`, same shape.

    Examples
    --------
    Two modes that change places in mid-record, as at a crossing. Each part keeps its
    polarisation, and its move:

    >>> import numpy as np
    >>> from solprop.coupling.plate_wrap import fixed_axes
    >>> field = np.array([[[2.0, 1.0], [0.0, 1.0]]]) + 0j
    >>> direction = np.array([[0.0, np.pi / 2]])
    >>> moves = np.array([[[3.0, 5.0], [5.0, 3.0]]])
    >>> parts, part_moves = fixed_axes(field, direction, moves)
    >>> np.abs(parts[0]).tolist()
    [[2.0, 1.0], [0.0, 1.0]]
    >>> part_moves[0].tolist()
    [[3.0, 3.0], [5.0, 5.0]]
    """
    strongest = np.argmax(np.sum(np.abs(field) ** 2, axis=1), axis=1)
    fixed = np.take_along_axis(direction, strongest[:, None], axis=1)
    cosine, sine = np.cos(fixed), np.sin(fixed)
    first = cosine * field[:, 0] + sine * field[:, 1]
    second = cosine * field[:, 1] - sine * field[:, 0]
    own = np.cos(direction - fixed) ** 2
    apart = moves[:, 0] - moves[:, 1]
    return (
        np.stack([first, second], axis=1),
        np.stack([moves[:, 1] + own * apart, moves[:, 0] - own * apart], axis=1),
    )


def late_share(moves: ModeMoves, removed: float, window: float) -> float:
    """Return the share of the energy that a plate's delays move out of the time window.

    Parameters
    ----------
    moves : ModeMoves
        The field and its modes' delays.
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
    >>> bins = np.arange(33)
    >>> pulse = (-1.0) ** bins * np.exp(-(((bins - 16) / 5) ** 2))
    >>> field = np.stack([pulse, pulse])[None] + 0j
    >>> delay = np.array([1e-12, 0.0])[None, :, None] * np.ones(33)
    >>> plate = ModeMoves(field, np.zeros((1, 33)), delay, np.zeros((1, 2, 2, 33)))
    >>> f"{late_share(plate, 0.0, 1e-12):.3f}"
    '0.500'
    """
    n_modes, _, n_bin = moves.field.shape

    def _parts(rows: slice) -> tuple[np.ndarray, np.ndarray]:
        """Return the two parts of some columns."""
        return _split(moves.field[rows], moves.direction[rows], moves.delay[rows])

    return share_outside_window(_parts, _slices(n_modes, n_bin), removed, window)


def shifted_shares(
    moves: ModeMoves, removed: tuple[float, float], space: FreeGrid
) -> tuple[float, float]:
    """Return the shares that a plate's shifts move out of the window in x and in y.

    Light that leaves past a corner is in both shares.

    Two things limit the count. A field cut sharply at the scale of the grid, as by an
    aperture's hard edge, rings between its nodes over the whole window, and reads some
    1e-6 to 1e-4 outside after any move that is not of whole cells: less on a finer
    grid, as the square of the spacing. And where the modes turn along a record, a steep
    beam through a plate cut across its optic axis, the mean move of a part hides the
    farther mode, and a small share can read several times too low.

    Parameters
    ----------
    moves : ModeMoves
        The field and its modes' shifts, on the columns of `space`.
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

    Examples
    --------
    A beam on the axis, half of it in a mode moved by a window along x:

    >>> import numpy as np
    >>> from solprop.coupling.plate_wrap import ModeMoves, shifted_shares
    >>> from solprop.grid import LineGrid
    >>> line = LineGrid(1e-4, 32)
    >>> beam = np.conj(np.fft.fft(np.exp(-((line.x / 2e-5) ** 2))))
    >>> field = np.stack([beam, beam], axis=1)[:, :, None]
    >>> shift = np.zeros((32, 2, 2, 1))
    >>> shift[:, 0, 0] = 2e-4
    >>> plate = ModeMoves(field, np.zeros((32, 1)), np.zeros((32, 2, 1)), shift)
    >>> x, y = shifted_shares(plate, (0.0, 0.0), line)
    >>> f"{x:.3f}", y
    ('0.500', 0.0)
    """
    grid = np.arange(space.n_columns).reshape(space.n_y, space.n_x)
    # The optics field is a sum of exp(-i k r) over the stored axis k, so that records
    # in ascending k have their positive moves towards +x and +y.
    along_x = grid[:, np.argsort(space.k_x)]
    along_y = grid[np.argsort(space.k_y)].T
    x = _shifted_share(moves, along_x, 0, removed[0], space.k_x)
    if space.n_y == 1:
        return x, 0.0
    return x, _shifted_share(moves, along_y, 1, removed[1], space.k_y)


def _shifted_share(
    moves: ModeMoves,
    order: np.ndarray,
    axis: int,
    removed: float,
    frequencies: Float[np.ndarray, " n"],
) -> float:
    """Return the share that leaves the window along one axis.

    - ``order``: the columns of each record, one record a row, in ascending ``k``.
    - ``removed``: m.
    - ``frequencies``: the axis's stored angular frequencies, rad/m, whose first step
      gives the window's length.
    """

    def _parts(rows: slice) -> tuple[np.ndarray, np.ndarray]:
        """Return the two parts of some rows of columns, a record a row and bin."""
        some = order[rows]
        n_along = some.shape[1]
        field = np.moveaxis(moves.field[some], 1, -1)
        direction = np.moveaxis(moves.direction[some], 1, -1)
        shift = np.moveaxis(moves.shift[some, :, axis], 1, -1)
        return _split(
            np.moveaxis(field, 1, 2).reshape(-1, 2, n_along),
            direction.reshape(-1, n_along),
            np.moveaxis(shift, 1, 2).reshape(-1, 2, n_along),
        )

    window = 2 * np.pi / float(frequencies[1])
    n_rows, n_along = order.shape
    slices = _slices(n_rows, n_along * moves.field.shape[2])
    return share_outside_window(_parts, slices, removed, window)


def _split(
    field: np.ndarray, direction: np.ndarray, moves: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return :func:`fixed_axes` in double precision, which the moves' phases need.

    Their sum over a band runs to thousands of turns.
    """
    return fixed_axes(
        field.astype(np.complex128),
        direction.astype(np.float64),
        moves.astype(np.float64),
    )


def _slices(n_rows: int, n_each: int) -> list[slice]:
    """Return slices over `n_rows` rows of `n_each` samples, `_SLICE` samples each."""
    step = max(1, _SLICE // n_each)
    return [slice(a, min(a + step, n_rows)) for a in range(0, n_rows, step)]
