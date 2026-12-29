# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""Where a beam sits on its transverse grid, and what a move carries off it (SEP 62).

:func:`flux_content` gives the energy flux at each node, which sums to the plane's
energy (SEP 62 section 4.2), :func:`centroid` the position it puts the beam at and
:func:`rms_widths` how far the light lies from a point.
:func:`translation_factor` moves a stored spectrum. The grid is periodic, so light moved
past an edge comes back in at the other side, where no test of the result can see it:
:func:`crossing_shares` counts it from unwrapped positions (SEP 62 section 4.8).
:func:`judge_crossing` says whether they are small enough.
:func:`edge_nodes` gives the window's outer band.

These are functions of arrays on a Cartesian or a line grid, and :func:`edge_nodes` on a
radial one too. Positions are in the grid's own window, in metres, with nodes and
columns flattened x fastest. On a line grid, uniform in y, energies are per metre of y
and only x counts.
"""

import math

import numpy as np
from jaxtyping import Bool, Complex, Float

from solprop._process import parallel_rows
from solprop.constants import C
from solprop.grid import FreeGrid, RadialGrid

__all__ = [
    "WRAPPED_SHARE",
    "centroid",
    "crossing_shares",
    "edge_nodes",
    "flux_content",
    "judge_crossing",
    "rms_widths",
    "translation_factor",
]

WRAPPED_SHARE = 1e-4
"""Energy share a move may carry past the window's edge or end, where it wraps."""

_CELL_ROUNDING = 1e-6
"""Share of the node spacing by which a cell's edges give way to rounding."""


def translation_factor(
    space: FreeGrid, shift: tuple[float, float]
) -> Complex[np.ndarray, " n_modes"]:
    r"""Return the factor per column that moves a stored field by `shift`.

    The optics-convention translation :math:`e^{-i\mathbf q\cdot\Delta\mathbf r}` is
    :math:`e^{-i\mathbf k\cdot\Delta\mathbf r}` on the stored spectrum, its conjugate,
    whose axis is :math:`\mathbf k=-\mathbf q`. It is exact and periodic: light moved
    past an edge comes back in at the other side (:func:`crossing_shares`).

    Parameters
    ----------
    space : solprop.grid.FreeGrid
        The Cartesian or line grid of the columns.
    shift : tuple of float
        How far the field moves along x and y, m. A line grid, uniform in y, ignores
        the second.

    Returns
    -------
    numpy.ndarray
        Factors of modulus one, shape ``(n_modes,)``, x fastest.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.position import translation_factor
    >>> from solprop.grid import LineGrid
    >>> line = LineGrid(4e-6, 8)
    >>> field = np.zeros(8)
    >>> field[4] = 1.0  # at x = 0, on a spacing of 1 um
    >>> moved = np.fft.fft(field) * translation_factor(line, (2e-6, 0.0))
    >>> float(line.x[np.argmax(np.abs(np.fft.ifft(moved)))])
    2e-06
    """
    phase = space.k_y[:, None] * shift[1] + space.k_x[None, :] * shift[0]
    return np.exp(-1j * phase).ravel()


def flux_content(
    spectrum: Complex[np.ndarray, "n_modes n_pol n_omega"],
    admittance: Complex[np.ndarray, "n_modes n_omega"],
    omega: Float[np.ndarray, " n_omega"],
    weights: Float[np.ndarray, " n_omega"],
    space: FreeGrid,
) -> Float[np.ndarray, " n_nodes"]:
    r"""Return the axial energy flux at each node, summed over frequency.

    :math:`\operatorname{Re}(\mathbf E\times\mathbf H^*)_z`, whose sum over the nodes is
    the plane's energy, the axial field component's share included. Faraday's law gives
    each column's magnetic field from its electric one,

    .. math::

        \mu_0c\,(H_y,-H_x)=Y\mathbf E_\perp
        +\frac{c^2}{\omega^2Y}\,\mathbf q\,(\mathbf q\cdot\mathbf E_\perp),
        \qquad Y=ck_z/\omega .

    Where waves interfere the flux at a node may be slightly negative.

    Parameters
    ----------
    spectrum : numpy.ndarray
        Stored (internal-convention) spectrum in V/m, as a
        :class:`~solprop.coupling.elements.SpatialState` holds it, shape
        ``(n_modes, n_pol, n_omega)``; one component is polarised along x.
    admittance : numpy.ndarray
        Dimensionless :math:`Y` of each column in the optics convention, as
        :meth:`solprop.spatial.SpatialFlux.admittance` gives it, shape
        ``(n_modes, n_omega)``. Light where it is zero carries no energy and is left
        out.
    omega : numpy.ndarray
        Absolute angular frequency of each bin, rad/s, shape ``(n_omega,)``.
    weights : numpy.ndarray
        Weight of each bin's squared field, shape ``(n_omega,)``:
        :func:`solprop.fourier.energy_weights` times
        :attr:`solprop.spatial.SpatialFlux.energy_scale` for energies in joules.
    space : solprop.grid.FreeGrid
        The Cartesian or line grid of the columns.

    Returns
    -------
    numpy.ndarray
        Energy through each node's cell, J (J/m on a line grid) with the weights above,
        shape ``(n_nodes,)``, x fastest.

    Examples
    --------
    An axial plane wave in vacuum spreads its energy evenly:

    >>> import numpy as np
    >>> from solprop.coupling.position import flux_content
    >>> from solprop.grid import LineGrid
    >>> line = LineGrid(1e-6, 4)
    >>> wave = np.zeros((4, 1, 1), dtype=complex)
    >>> wave[0] = 4.0  # 1 V/m at every node
    >>> one = np.ones(1)
    >>> content = flux_content(wave, np.ones((4, 1)) + 0j, 2e15 * one, one, line)
    >>> bool(np.allclose(content, line.spatial_weights))
    True
    """
    # Quadratic in q below, so the stored axis k = -q serves.
    axes = np.stack([np.tile(space.k_x, space.n_y), np.repeat(space.k_y, space.n_x)])
    q = axes.T[:, : spectrum.shape[1], None]
    lit = np.flatnonzero(np.any(spectrum, axis=(0, 1)))

    def _to_nodes(columns: np.ndarray) -> np.ndarray:
        """Return a block's samples at the nodes."""
        square = columns.reshape(space.n_y, space.n_x, *columns.shape[1:])
        return np.fft.ifft2(square, axes=(0, 1)).reshape(columns.shape)

    def _block(rows: slice) -> np.ndarray:
        """Return the flux of one block of the lit bins, per unit of area."""
        bins = lit[rows]
        # The stored field is the conjugate of the optics one, so its admittance is too.
        y = np.conj(admittance[:, bins])[:, None]
        electric = np.where(y != 0, spectrum[:, :, bins], 0)
        scaled = y * (omega[bins] / C) ** 2
        inverse = np.divide(1.0, scaled, out=np.zeros_like(scaled), where=scaled != 0)
        along = np.sum(q * electric, axis=1, keepdims=True)
        magnetic = y * electric + inverse * along * q
        flux = np.real(np.conj(_to_nodes(electric)) * _to_nodes(magnetic))
        return np.sum(flux, axis=1) @ weights[bins]

    nbytes = spectrum[:, :, :1].nbytes * lit.size
    return space.spatial_weights * sum(parallel_rows(lit.size, nbytes, _block))


def centroid(
    content: Float[np.ndarray, " n_nodes"], space: FreeGrid
) -> tuple[float, float]:
    """Return the mean position of node content in the window.

    A beam that lies across the window's edge is read as its two pieces: the mean falls
    between them.

    Parameters
    ----------
    content : numpy.ndarray
        Energy at each node (:func:`flux_content`), shape ``(n_nodes,)``, x fastest.
    space : solprop.grid.FreeGrid
        The Cartesian or line grid of the nodes.

    Returns
    -------
    tuple of float
        ``(x, y)`` in m; y is 0 on a line grid, and both are 0 without net energy.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.position import centroid
    >>> from solprop.grid import LineGrid
    >>> line = LineGrid(4e-6, 8)
    >>> x, y = centroid(np.array([0, 0, 0, 0, 3.0, 0, 1.0, 0]), line)
    >>> f"{x:.2e}", y
    ('5.00e-07', 0.0)
    """
    total = float(np.sum(content))
    if total <= 0:
        return 0.0, 0.0
    plane = content.reshape(space.n_y, space.n_x)
    x, y = np.sum(plane, axis=0) @ space.x, np.sum(plane, axis=1) @ space.y
    return float(x) / total, float(y) / total


def rms_widths(
    content: Float[np.ndarray, " n_nodes"],
    space: FreeGrid,
    about: tuple[float, float],
) -> tuple[float, float]:
    """Return the root-mean-square distances of node content from a point, per axis.

    Their hypotenuse is the rms radius. Take a content that is nowhere negative, such
    as the squared field: the variance of an energy flux can be negative where waves
    interfere.

    Parameters
    ----------
    content : numpy.ndarray
        Nonnegative weight of each node, shape ``(n_nodes,)``, x fastest.
    space : solprop.grid.FreeGrid
        The Cartesian or line grid of the nodes.
    about : tuple of float
        The point ``(x, y)`` of the window, m; a line grid ignores y.

    Returns
    -------
    tuple of float
        ``(x, y)`` in m; y is 0 on a line grid, and both are 0 without content.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.position import rms_widths
    >>> from solprop.grid import LineGrid
    >>> line = LineGrid(4e-6, 8)
    >>> x, y = rms_widths(np.array([0, 0, 0, 1.0, 0, 1.0, 0, 0]), line, (0.0, 0.0))
    >>> f"{x:.2e}", y
    ('1.00e-06', 0.0)
    """
    total = float(np.sum(content))
    if total <= 0:
        return 0.0, 0.0
    plane = content.reshape(space.n_y, space.n_x)
    x = float(np.sum(plane, axis=0) @ (space.x - about[0]) ** 2)
    if space.n_y == 1:
        return math.sqrt(x / total), 0.0
    y = float(np.sum(plane, axis=1) @ (space.y - about[1]) ** 2)
    return math.sqrt(x / total), math.sqrt(y / total)


def crossing_shares(
    contents: Float[np.ndarray, "n_part n_nodes"],
    space: FreeGrid,
    moves: Float[np.ndarray, "n_part 2"],
) -> tuple[float, float, float]:
    """Return the shares of the energy that moves carry out of the window.

    Each part's nodes move by the part's own move, unwrapped, and each node with its
    cell. The inner window is the window less its outer band (:func:`edge_nodes`).
    Light past two edges at once, in a corner, counts once.

    Compare the first share with the second, so that a beam that already reaches into
    the outer band may move, and the third with a fixed budget: the light in the band
    before a move need not be the light that wraps.

    Parameters
    ----------
    contents : numpy.ndarray
        Energy of each part of the field at each node, nonnegative up to the small
        negative values of :func:`flux_content`, shape ``(n_part, n_nodes)``, x fastest.
    space : solprop.grid.FreeGrid
        The Cartesian or line grid of the nodes.
    moves : numpy.ndarray
        How far each part moves along x and y, m, shape ``(n_part, 2)``. A line grid
        ignores y; a move that is not a number counts as leaving.

    Returns
    -------
    tuple of float
        The share beyond the inner window after the moves, the share there before them,
        and the share past the window's own edge, which wraps. All are relative to the
        sum of `contents`, and zero where that is zero.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.position import crossing_shares
    >>> from solprop.grid import LineGrid
    >>> line = LineGrid(4e-6, 8)
    >>> content = np.array([[0, 0, 0, 0, 3.0, 0, 1.0, 0]])  # at 0 and 2 um
    >>> crossing_shares(content, line, np.array([[2.5e-6, 0.0]]))
    (0.25, 0.0, 0.25)
    """
    total = float(np.sum(contents))
    if total == 0:
        return 0.0, 0.0, 0.0
    inner = _inner_nodes(space)
    whole = np.ones(space.n_x, dtype=bool), np.ones(space.n_y, dtype=bool)
    after = past = 0.0
    for content, move in zip(contents, moves, strict=True):
        after += _outside(content, space, move, inner)
        past += _outside(content, space, move, whole)
    before = _outside(np.sum(contents, axis=0), space, np.zeros(2), inner)
    return after / total, before / total, past / total


def judge_crossing(
    shares: tuple[float, float, float], level: float = WRAPPED_SHARE
) -> tuple[bool, float]:
    """Judge the shares of a move by the two rules of SEP 62 section 4.8.

    At most `level` may pass the window's edge, and at most the larger of `level` and
    what lay there before may lie beyond the inner window.

    Parameters
    ----------
    shares : tuple of float
        The share beyond the inner window after the move, the share there before it, and
        the share past the edge, as :func:`crossing_shares` gives them across the beam
        and :func:`~solprop.coupling.moves.delayed_shares` in time. A share after
        the move or past the edge that is not a number is not admitted, and one before
        it raises no allowance.
    level : float, optional
        The share that may always leave. Default :data:`WRAPPED_SHARE`.

    Returns
    -------
    admitted : bool
        Whether both rules hold.
    allowed : float
        The largest share that the first rule admits.

    Examples
    --------
    >>> from solprop.coupling.position import judge_crossing
    >>> judge_crossing((2e-3, 3e-3, 0.0)), judge_crossing((2e-3, 0.0, 0.0))
    ((True, 0.003), (False, 0.0001))
    """
    after, before, past = shares
    allowed = max(level, before)
    return bool(after <= allowed and past <= level), allowed


def edge_nodes(space: RadialGrid | FreeGrid) -> Bool[np.ndarray, " n_nodes"]:
    """Return the nodes of the window's outer band.

    The room round the requested size, or on a grid without that room the outer tenth of
    each half-width.

    Parameters
    ----------
    space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
        The radial, Cartesian or line grid of the nodes.

    Returns
    -------
    numpy.ndarray
        True in the band, shape ``(n_nodes,)``, x fastest.

    Examples
    --------
    >>> from solprop.coupling.position import edge_nodes
    >>> from solprop.grid import LineGrid
    >>> edge_nodes(LineGrid(4e-6, 8)).tolist()  # nodes from -4 to 3 um
    [True, False, False, False, False, False, False, False]
    """
    if isinstance(space, RadialGrid):
        if space.collar_fraction > 0:
            return np.asarray(space.window < 1)
        return np.asarray(space.r > 0.9 * space.outer_radius)
    x, y = _inner_nodes(space)
    return ~(y[:, None] & x[None, :]).ravel()


def _inner_nodes(
    space: FreeGrid,
) -> tuple[Bool[np.ndarray, " n_x"], Bool[np.ndarray, " n_y"]]:
    """Return which x and y nodes lie inside the window's outer band."""
    if space.collar_fraction > 0:
        # The window is a product of one collar per axis, 1 only where both are.
        inside = (space.window >= 1).reshape(space.n_y, space.n_x)
        return np.any(inside, axis=0), np.any(inside, axis=1)
    x, y = np.abs(space.x), np.abs(space.y)
    return x <= 0.9 * np.max(x), y <= 0.9 * np.max(y)


def _outside(
    content: Float[np.ndarray, " n_nodes"],
    space: FreeGrid,
    move: Float[np.ndarray, " 2"],
    kept: tuple[Bool[np.ndarray, " n_x"], Bool[np.ndarray, " n_y"]],
) -> float:
    """Return the content that `move` (m) puts beyond the kept nodes on any axis."""
    x = _within(space.x, move[0], kept[0])
    y = _within(space.y, move[1], kept[1])
    return float(np.sum(content[~(y[:, None] & x[None, :]).ravel()]))


def _within(
    axis: Float[np.ndarray, " n"], move: float, kept: Bool[np.ndarray, " n"]
) -> Bool[np.ndarray, " n"]:
    """Return which nodes `move` leaves within the kept nodes' cells.

    A line's single y node stands for a uniform field, which no move takes away.
    """
    if axis.size == 1:
        return np.ones(1, dtype=bool)
    # Half a cell past the end nodes: one period for the whole axis, and no node lands
    # on a boundary by a move of whole cells, where rounding would decide its side. A
    # move of half a cell, which centres a field that fills the window, does land there:
    # the allowance keeps that node in.
    half = (0.5 + _CELL_ROUNDING) * (axis[1] - axis[0])
    low = np.min(axis[kept], initial=math.inf) - half
    high = np.max(axis[kept], initial=-math.inf) + half
    moved = axis + move
    return (moved >= low) & (moved <= high)
