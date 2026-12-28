# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""A crystal run's faces on its grid: entrance and exit maps per column and bin.

The physics is :mod:`solprop.crystal.face`; this module lays it on a run's temporal
and transverse grids and on its branch tables
(:class:`~solprop.translate.crystal.BranchTables`).

**Layout and conventions.** Arrays are ``(n_modes, 2, n_omega)`` as the kernel state
is: column ``c = i_x + n_x i_y``, then the pair (branches 0 and 1 inside; ``s`` and
``p``, or the stored ``x`` and ``y`` components, outside), then the bin. Amplitudes
are in the kernel (internal) convention, as the state is; the face maps are real on
propagating samples, so they apply unchanged (:mod:`solprop.crystal.face`). Column
``c`` holds the physical ``q_c = -k^(s)_c``
(:func:`~solprop.translate.crystal.crystal_columns`), and each column's s/p frame
is built at that physical ``q``. Outside, the equal-flux amplitudes ``b`` carry
``S_z = (eps0 c / 2) |b|^2`` per sample; the stored transverse field of a plane is
``E_perp = E_s s_hat + E_p cos(theta) q_hat`` with ``E = b / sqrt(eta)`` (SEP 62
sections 4.2 and 4.6).

**Energy.** ``(eps0 c / 2) sum_c w_c sum_b w_b |.|^2`` with the raw-DFT column
weights and the grid's energy weights by kind, as
:func:`~solprop.translate.crystal_launch.crystal_launch_state` measures a launch:
J on a Cartesian grid, J/m on a line, J/m^2 on the plane wave. Inside it is the
crystal's energy; outside, on equal-flux amplitudes, the vector flux of SEP 62
section 4.2, exact for s and p alike.

**Memory.** Only the active bins hold light, and only they are computed, a tile of
whole columns at a time (:func:`column_tiles`), so that the 4-vectors and maps of a
large grid are never held together.
"""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
from jaxtyping import Bool, Complex, Float, Int

from solprop import fourier
from solprop.constants import EPS0, C
from solprop.coupling.flux import CUTOFF_COSINE
from solprop.crystal.face import (
    Face,
    FaceMaps,
    branch_vectors,
    face_maps,
    inhomogeneity,
    outside_vectors,
)
from solprop.exceptions import TranslationError
from solprop.grid import FreeGrid, PlaneWaveGrid, TimeGrid
from solprop.spatial import SpatialMedium
from solprop.translate.crystal import TILE_SAMPLES, BranchTables, crystal_columns

__all__ = [
    "LIT_BIN",
    "ExitFluxes",
    "active_bins",
    "apply_exit",
    "column_tiles",
    "complex_outside_index",
    "crystal_branch_vectors",
    "crystal_face_maps",
    "equal_flux_energy",
    "oblique_energy",
    "outside_index",
    "refuse_absorption",
    "sp_to_transverse",
    "transverse_to_sp",
]

_LARGEST_LOSS = 1e-4
"""The largest loss of a face's outside medium, averaged over the light (SEP 62 4.4)."""

LIT_BIN = 1e-6
"""The share of the strongest bin above which a bin counts as holding light."""

_LARGEST_UNMAPPED = 1e-12
"""The largest share of a state's energy off the crystal's mask, where no map exists."""

_GRAZING_COSINE = 0.1
"""The cosine of the outside angle below which light counts as grazing (SEP 62 4.3)."""

_LARGEST_GRAZING = 1e-4
"""The largest share of grazing light a reflectionless exit admits (SEP 62 4.3)."""


def active_bins(grid: TimeGrid) -> Int[np.ndarray, " n_active"]:
    """Return the indices of the bins that may hold light, in storage order.

    Parameters
    ----------
    grid : TimeGrid
        The run's temporal grid.

    Returns
    -------
    numpy.ndarray
        The bins of ``grid.active_mask``, shape (n_active,); all have ``omega > 0``.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.translate.crystal_face import active_bins
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
    >>> bool(grid.active_mask[active_bins(grid)].all())
    True
    """
    return np.flatnonzero(grid.active_mask)


def column_tiles(grid: TimeGrid, n_columns: int) -> Iterator[slice]:
    """Yield the tiles of whole columns that hold a run's samples, in order.

    Parameters
    ----------
    grid : TimeGrid
        The run's temporal grid, whose active bins count as samples.
    n_columns : int
        The transverse columns.

    Yields
    ------
    slice
        Consecutive columns, at most :data:`~solprop.translate.crystal.TILE_SAMPLES`
        samples of them and at least one column.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.translate.crystal_face import column_tiles
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
    >>> list(column_tiles(grid, 10))
    [slice(0, 10, None)]
    """
    step = max(1, TILE_SAMPLES // active_bins(grid).size)
    for start in range(0, n_columns, step):
        yield slice(start, min(start + step, n_columns))


def complex_outside_index(
    medium: SpatialMedium,
    grid: TimeGrid,
    *,
    lit: Bool[np.ndarray, " n_omega"] | None = None,
) -> Complex[np.ndarray, " n_omega"]:
    """Return a homogeneous medium's complex index at every active bin; 1 elsewhere.

    The medium is evaluated once, on the active band alone: a real air or glass model
    need not cover the bins beyond it, which hold no light. The faces use the real part;
    :func:`refuse_absorption` judges the imaginary one.

    Parameters
    ----------
    medium : SpatialMedium
        The medium outside a face, homogeneous.
    grid : TimeGrid
        The run's temporal grid.
    lit : numpy.ndarray or None, optional
        The bins that hold light, shape (n_omega,), the only ones that must have a
        positive real index. An active bin without one that holds none takes the real
        index interpolated between its neighbours. None (the default) is every active
        bin.

    Returns
    -------
    numpy.ndarray
        The index, shape (n_omega,), the sign of its imaginary part the medium's; 1
        off the active band.

    Raises
    ------
    TranslationError
        If the medium varies along z or across the beam, or if its real index is not
        positive in a bin that holds light.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.spatial import SpatialMedium
    >>> from solprop.translate.crystal_face import complex_outside_index
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
    >>> index = complex_outside_index(SpatialMedium(material=1.5 + 1e-5j), grid)
    >>> index[grid.active_mask][0].item(), index[0].item()
    ((1.5+1e-05j), (1+0j))
    """
    varies = inhomogeneity(medium)
    if varies is not None:
        msg = f"a face's outside medium must be homogeneous, but {varies}"
        raise TranslationError(msg)
    active = active_bins(grid)
    omega = np.asarray(grid.omega, dtype=np.float64)[active]
    order = np.argsort(omega)
    active, omega = active[order], omega[order]
    values = np.asarray(medium.index(omega), dtype=np.complex128)
    unusable = np.real(values) <= 0.0
    wrong = unusable if lit is None else unusable & lit[active]
    if np.any(wrong):
        first = int(np.argmax(wrong))
        msg = (
            "a face's outside medium must have a positive real index wherever the "
            f"light lies, got an index of {complex(values[first])!r} at "
            f"{2e9 * np.pi * C / omega[first]:.4g} nm"
        )
        raise TranslationError(msg)
    if np.any(unusable):
        usable = ~unusable
        values[unusable] = (
            np.interp(omega[unusable], omega[usable], np.real(values[usable]))
            if np.any(usable)
            else 1.0
        )
    index = np.ones(grid.n_omega, dtype=np.complex128)
    index[active] = values
    return index


def outside_index(
    medium: SpatialMedium, grid: TimeGrid
) -> Float[np.ndarray, " n_omega"]:
    """Return the real part of :func:`complex_outside_index`, every active bin judged.

    Parameters
    ----------
    medium : SpatialMedium
        The medium outside a face, homogeneous.
    grid : TimeGrid
        The run's temporal grid.

    Returns
    -------
    numpy.ndarray
        The index, shape (n_omega,); 1.0 off the active band.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.spatial import SpatialMedium
    >>> from solprop.translate.crystal_face import outside_index
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
    >>> index = outside_index(SpatialMedium(material=1.5 + 0j), grid)
    >>> index[grid.active_mask].max().item(), index[0].item()
    (1.5, 1.0)
    """
    return np.real(complex_outside_index(medium, grid))


def oblique_energy(
    amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"],
    index: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
) -> Float[np.ndarray, " n_omega"]:
    """Return the energy per bin of equal-flux waves, each over its ``cos^2(theta)``.

    ``theta`` is the angle in the outside medium; a wave that does not propagate there
    is left out. A medium's small loss changes a wave's ``k_z`` by ``|Im n| / (Re n
    cos^2(theta))`` of it, which :func:`refuse_absorption` averages.

    Parameters
    ----------
    amplitudes : numpy.ndarray
        ``(b_s, b_p)``, V/m equal-flux, shape (n_modes, 2, n_omega).
    index : numpy.ndarray
        The medium's real index per bin (:func:`outside_index`), shape (n_omega,).
    grid : TimeGrid
        The temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The transverse grid.

    Returns
    -------
    numpy.ndarray
        J, J/m or J/m^2 by grid, shape (n_omega,); zero off the active band.

    Examples
    --------
    At normal incidence it is the energy:

    >>> import numpy as np
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.translate.crystal_face import equal_flux_energy, oblique_energy
    >>> grid, space = (
    ...     FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15),
    ...     PlaneWaveGrid())
    >>> b = np.where(grid.active_mask, 1.0 + 0j, 0.0) * np.ones((1, 2, 1))
    >>> oblique = oblique_energy(b, np.ones(grid.n_omega), grid, space)
    >>> bool(np.allclose(oblique, equal_flux_energy(b, grid, space).sum(axis=0)))
    True
    """
    size = np.hypot(*crystal_columns(space))
    slanted = _weighted_energy(
        amplitudes, grid, space, lambda tile: _slant(index, grid, size[tile])
    )
    return np.sum(slanted, axis=0)


def _slant(
    index: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
    size: Float[np.ndarray, " n_tile"],
) -> Float[np.ndarray, "n_tile n_omega"]:
    """Return ``1 / cos^2(theta)`` outside; 0 where the wave does not propagate."""
    squared = _squared_cosine(index, grid, size)
    propagating = squared > 0.0
    return propagating / np.where(propagating, squared, 1.0)


def _squared_cosine(
    index: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
    size: Float[np.ndarray, " n_tile"],
) -> Float[np.ndarray, "n_tile n_omega"]:
    """Return ``cos^2(theta)`` outside for columns of ``|q|`` `size`, rad/m.

    Negative if evanescent, and minus infinity off the active band.
    """
    active = active_bins(grid)
    omega = np.asarray(grid.omega, dtype=np.float64)[active]
    squared = np.full((size.size, grid.n_omega), -np.inf)
    squared[:, active] = 1.0 - (size[:, None] / (index[active] * omega / C)) ** 2
    return squared


def refuse_absorption(
    index: Complex[np.ndarray, " n_omega"],
    oblique: Float[np.ndarray, " n_omega"],
    energy: float,
    grid: TimeGrid,
    *,
    face: Literal["entrance", "exit"] = "entrance",
) -> None:
    """Refuse an outside medium that absorbs where the light is (SEP 62 section 4.4).

    The faces use the real index. That is right to ``|Im n| / (Re n cos^2(theta))``,
    which averaged over the light's energy may be at most 1e-4.

    Parameters
    ----------
    index : numpy.ndarray
        The medium's index per bin (:func:`complex_outside_index`), shape (n_omega,).
    oblique : numpy.ndarray
        The :func:`oblique_energy` of all the light outside, shape (n_omega,).
    energy : float
        Its energy, in the same unit.
    grid : TimeGrid
        The temporal grid.
    face : {'entrance', 'exit'}, optional
        The face the light crosses, which the refusal names.

    Raises
    ------
    TranslationError
        If the average exceeds 1e-4.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.grid import FieldGrid
    >>> from solprop.translate.crystal_face import refuse_absorption
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
    >>> light = np.where(np.arange(grid.n_omega) == 50, 1.0, 0.0)
    >>> refuse_absorption(np.full(grid.n_omega, 1.5 + 1e-3j), light, 1.0, grid)
    Traceback (most recent call last):
        ...
    solprop.exceptions.TranslationError: the medium outside the entrance face ...
    """
    loss = np.abs(np.imag(index)) / np.real(index)
    shares = loss * oblique / energy
    average = float(np.sum(shares))
    if average <= _LARGEST_LOSS:
        return
    worst = int(np.argmax(shares))
    crossing, light = {
        "entrance": ("launched", "of every beam from outside"),
        "exit": ("that leaves", "that leaves"),
    }[face]
    msg = (
        f"the medium outside the {face} face absorbs the light {crossing} through it: "
        f"|Im n| / (Re n cos^2(theta)), averaged over the energy {light}, is "
        f"{average:.3e}, above {_LARGEST_LOSS:g}, most of it from the "
        f"light at {2e9 * np.pi * C / grid.omega[worst]:.4g} nm, where |Im n| / Re n "
        f"is {loss[worst]:.3e}. Keep the light clear of that wavelength, or state a "
        "medium with a real index if its absorption is to be neglected"
    )
    raise TranslationError(msg)


def crystal_branch_vectors(
    tables: BranchTables,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    *,
    columns: slice,
) -> Float[np.ndarray, "n_columns n_active 4 2"]:
    """Return a crystal run's forward branches as 4-vectors on a tile's active bins.

    :func:`~solprop.crystal.face.branch_vectors` of the run's own gauged tables at each
    column's physical ``q``.

    Parameters
    ----------
    tables : BranchTables
        The run's branch tables on `grid` and `space`.
    grid : TimeGrid
        The run's temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The run's transverse grid.
    columns : slice
        The columns, one of :func:`column_tiles`.

    Returns
    -------
    numpy.ndarray
        ``(e_x, e_y, h_x, h_y)`` of the two branches, V/m and A/m per V/m of
        equal-flux amplitude, shape (n_columns, n_active, 4, 2) over
        :func:`active_bins`; zero off the crystal's mask.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.translate.crystal import BranchTables
    >>> from solprop.translate.crystal_face import (
    ...     active_bins, crystal_branch_vectors)
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
    >>> field = np.zeros((1, 3, 2, grid.n_omega))
    >>> field[0, 0, 0] = field[0, 1, 1] = 1.5**-0.5  # equal flux at index 1.5
    >>> tables = BranchTables(field, grid.active_mask[None, :],
    ...     np.tile(1.5 * grid.omega / C, (1, 2, 1)), 0)
    >>> vectors = crystal_branch_vectors(
    ...     tables, grid, PlaneWaveGrid(), columns=slice(0, 1))
    >>> vectors.shape == (1, active_bins(grid).size, 4, 2)
    True
    """
    active = active_bins(grid)
    q_x, q_y = (q[:, None] for q in crystal_columns(space, columns))
    return branch_vectors(
        np.moveaxis(tables.field_map[columns][..., active], -1, 1),
        np.moveaxis(tables.k_z[columns][..., active], -1, 1),
        np.asarray(grid.omega, dtype=np.float64)[active],
        q_x,
        q_y,
    )


def crystal_face_maps(
    face: Face,
    tables: BranchTables,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    *,
    index: Float[np.ndarray, " n_omega"],
    columns: slice,
    inside: Float[np.ndarray, "n_columns n_active 4 2"] | None = None,
) -> FaceMaps:
    """Return the maps between a face's outside medium and a crystal run's branches.

    On a tile of columns, from the run's own gauged tables. A sample is live where the
    outside medium propagates it and the crystal's mask admits it; elsewhere every map
    is zero. The maps are real and apply to amplitudes in either convention.

    Parameters
    ----------
    face : Face
        The face, whose model the maps follow.
    tables : BranchTables
        The run's branch tables on `grid` and `space`.
    grid : TimeGrid
        The run's temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The run's transverse grid.
    index : numpy.ndarray
        The real index of the face's outside medium per bin, shape (n_omega,): its
        :func:`outside_index`, read once for all the tiles.
    columns : slice
        The columns, one of :func:`column_tiles`: the maps take about 100 B per column
        and bin, and several times that while they are formed.
    inside : numpy.ndarray or None, optional
        The tile's :func:`crystal_branch_vectors`, from a caller that has them. None
        (the default) forms them.

    Returns
    -------
    FaceMaps
        On the :func:`active_bins` alone: arrays of shape (n_columns, n_active, 2, 2)
        and (n_columns, n_active).

    Examples
    --------
    Hand-built tables of an isotropic medium at normal incidence, branch 0 along
    ``x`` and branch 1 along ``y``: the s wave crosses onto branch 1, p onto 0.

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal.face import Face
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.spatial import SpatialMedium
    >>> from solprop.translate.crystal import BranchTables
    >>> from solprop.translate.crystal_face import crystal_face_maps, outside_index
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
    >>> field = np.zeros((1, 3, 2, grid.n_omega))
    >>> field[0, 0, 0] = field[0, 1, 1] = 1.5**-0.5  # equal flux at index 1.5
    >>> tables = BranchTables(field, grid.active_mask[None, :],
    ...     np.tile(1.5 * grid.omega / C, (1, 2, 1)), 0)
    >>> face = Face(SpatialMedium(), "reflectionless")
    >>> maps = crystal_face_maps(face, tables, grid, PlaneWaveGrid(),
    ...     index=outside_index(face.outside, grid), columns=slice(0, 1))
    >>> maps.entrance[0, 0].round(12).tolist()
    [[0.0, 1.0], [1.0, 0.0]]
    """
    active = active_bins(grid)
    omega = np.asarray(grid.omega, dtype=np.float64)[active]
    q_x, q_y = (q[:, None] for q in crystal_columns(space, columns))
    vectors, _, propagating = outside_vectors(index[active], omega, q_x, q_y)
    if inside is None:
        inside = crystal_branch_vectors(tables, grid, space, columns=columns)
    live = propagating & tables.admitted[columns][:, active]
    return face_maps(vectors, inside, live, face.model)


def sp_to_transverse(
    amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"],
    index: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
    """Return the stored transverse field of equal-flux ``(s, p)`` amplitudes.

    ``E_perp = (b_s s_hat + b_p cos(theta) q_hat) / sqrt(eta)`` (SEP 62 section 4.6),
    in the convention of `amplitudes`, since the map is real; zero on samples that are
    not propagating and off the active band.

    Parameters
    ----------
    amplitudes : numpy.ndarray
        ``(b_s, b_p)``, V/m equal-flux, shape (n_modes, 2, n_omega), either
        convention, on the grid's stored columns.
    index : numpy.ndarray
        The medium's real index per bin (:func:`outside_index`), shape (n_omega,).
    grid : TimeGrid
        The temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The transverse grid.

    Returns
    -------
    numpy.ndarray
        ``(E_x, E_y)`` in V/m, shape (n_modes, 2, n_omega).

    Examples
    --------
    At ``q = 0`` the s wave lies along ``y`` and the p wave along ``x``:

    >>> import numpy as np
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.translate.crystal_face import sp_to_transverse
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
    >>> b = np.zeros((1, 2, grid.n_omega), dtype=complex)
    >>> b[0, :, 50] = 2.0, 3.0j
    >>> field = sp_to_transverse(b, np.full(grid.n_omega, 4.0), grid, PlaneWaveGrid())
    >>> field[0, :, 50].tolist()  # over sqrt(n)
    [1.5j, (1+0j)]
    """
    active = active_bins(grid)
    omega = np.asarray(grid.omega, dtype=np.float64)[active]
    q_x, q_y = crystal_columns(space)
    field = np.zeros(amplitudes.shape, dtype=np.complex128)
    for tile in column_tiles(grid, q_x.size):
        vectors, _, _ = outside_vectors(
            index[active], omega, q_x[tile, None], q_y[tile, None]
        )
        # The electric rows of the unit waves are E_perp per unit amplitude.
        field[tile][..., active] = np.einsum(
            "cwij,cjw->ciw", vectors[..., :2, :], amplitudes[tile][..., active]
        )
    return field


def transverse_to_sp(
    field: Complex[np.ndarray, "n_modes 2 n_omega"],
    index: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
) -> tuple[
    Complex[np.ndarray, "n_modes 2 n_omega"], Float[np.ndarray, "n_modes n_omega"]
]:
    """Return the equal-flux ``(s, p)`` amplitudes of a stored transverse field.

    The inverse of :func:`sp_to_transverse`: ``b_s = sqrt(eta) s_hat . E_perp`` and
    ``b_p = sqrt(eta) q_hat . E_perp / cos(theta)`` with ``eta = n cos(theta)``, whose
    squares are the axial flux, the axial field's share included (SEP 62 section 4.2). A
    column within 1e-6 of grazing in ``cos(theta)`` carries no flux, as in
    :func:`~solprop.coupling.flux.column_flux`.

    Parameters
    ----------
    field : numpy.ndarray
        ``(E_x, E_y)`` in V/m on the grid's stored columns, shape (n_modes, 2,
        n_omega), either convention.
    index : numpy.ndarray
        The medium's real index per bin (:func:`outside_index`), shape (n_omega,).
    grid : TimeGrid
        The temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The transverse grid.

    Returns
    -------
    amplitudes : numpy.ndarray
        ``(b_s, b_p)`` in V/m equal-flux, shape (n_modes, 2, n_omega), in the
        convention of `field`; zero where `eta` is.
    eta : numpy.ndarray
        ``n cos(theta)`` of each sample, shape (n_modes, n_omega): zero off the active
        band and where the wave carries no flux.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.translate.crystal_face import transverse_to_sp
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
    >>> field = np.zeros((1, 2, grid.n_omega), dtype=complex)
    >>> field[0, :, 50] = 1.5j, 1.0
    >>> b, eta = transverse_to_sp(
    ...     field, np.full(grid.n_omega, 4.0), grid, PlaneWaveGrid())
    >>> b[0, :, 50].tolist(), eta[0, 50].item()  # s along y, p along x
    ([(2+0j), 3j], 4.0)
    """
    active = active_bins(grid)
    omega = np.asarray(grid.omega, dtype=np.float64)[active]
    q_x, q_y = crystal_columns(space)
    amplitudes = np.zeros(field.shape, dtype=np.complex128)
    eta = np.zeros((q_x.size, grid.n_omega))
    for tile in column_tiles(grid, q_x.size):
        vectors, forward, _ = outside_vectors(
            index[active], omega, q_x[tile, None], q_y[tile, None]
        )
        live = forward > CUTOFF_COSINE * index[active]
        # The electric rows are orthogonal, s_hat / sqrt(eta) and
        # cos(theta) q_hat / sqrt(eta): each amplitude is a projection on its own.
        electric = np.where(live[..., None, None], vectors[..., :2, :], 0.0)
        square = np.sum(electric**2, axis=-2, keepdims=True)
        inverse = np.divide(
            electric, square, out=np.zeros_like(electric), where=square > 0.0
        )
        amplitudes[tile][..., active] = np.einsum(
            "cwij,ciw->cjw", inverse, field[tile][..., active]
        )
        eta[tile][..., active] = np.where(live, forward, 0.0)
    return amplitudes, eta


def equal_flux_energy(
    amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
) -> Float[np.ndarray, "2 n_omega"]:
    """Return the energy of equal-flux amplitudes per component and bin.

    ``(eps0 c / 2) w_b sum_c w_c |.|^2`` (module docstring), the same in either
    convention.

    The launch of a member inside the crystal is scaled by the total alone,
    ``crystal_launch._equal_flux_energy``: the same sum, with its products in the order
    of the backend's statistic, to which it agrees to the bit. This one keeps the
    components and bins apart, and agrees with it to rounding.

    Parameters
    ----------
    amplitudes : numpy.ndarray
        Equal-flux amplitudes, branch or ``(s, p)``, V/m, shape (n_modes, 2, n_omega).
    grid : TimeGrid
        The temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The transverse grid.

    Returns
    -------
    numpy.ndarray
        J, J/m or J/m^2 by grid, shape (2, n_omega); the sum is the energy.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.translate.crystal_face import equal_flux_energy
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
    >>> b = np.zeros((1, 2, grid.n_omega), dtype=complex)
    >>> b[0, 1, 50] = 1.0
    >>> np.argwhere(equal_flux_energy(b, grid, PlaneWaveGrid())).tolist()
    [[1, 50]]
    """
    return _weighted_energy(amplitudes, grid, space)


def _weighted_energy(
    amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    weight: Callable[[slice], np.ndarray] | None = None,
) -> Float[np.ndarray, "2 n_omega"]:
    """Return :func:`equal_flux_energy`, each sample's energy times a weight.

    - ``weight``: a tile of columns to its samples' weights, shape (n_tile, n_omega),
      numbers or a mask; None for one. Taken tile by tile, so that no copy of the
      amplitudes is made to be summed.
    """
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    column = np.asarray(space.spectral_weights, dtype=np.float64)
    density = np.zeros((2, grid.n_omega))
    for tile in column_tiles(grid, column.size):
        power = np.abs(amplitudes[tile]) ** 2
        if weight is not None:
            power *= weight(tile)[:, None, :]
        density += np.einsum("c,cjw->jw", column[tile], power)
    return 0.5 * EPS0 * C * weights * density


@dataclass(frozen=True, eq=False)
class ExitFluxes:
    """The energies of a crystal state at its exit face, per bin (SEP 62 section 4.6).

    ``inside = transmitted + reflected + totally_reflected`` in every bin. In J on a
    Cartesian grid, J/m on a line and J/m^2 on the plane wave.

    Attributes
    ----------
    inside : numpy.ndarray
        The crystal's energy at the face, shape (n_omega,).
    transmitted : numpy.ndarray
        The energy that leaves, the outside waves' axial flux, shape (n_omega,).
    reflected : numpy.ndarray
        ``|a|^2 - |b|^2`` of the waves that propagate outside, shape (n_omega,): a
        Fresnel face's reflection, and zero to rounding, of either sign, for a
        reflectionless one.
    totally_reflected : numpy.ndarray
        The energy of the waves that are evanescent outside, shape (n_omega,).
    grazing_share : float
        The share of the transmitted energy at ``cos(theta) < 0.1`` outside, within 5.7
        degrees of grazing; 0 if nothing leaves.
    index : numpy.ndarray
        The outside medium's real index the face used, shape (n_omega,); 1 off the
        active band.
    """

    inside: Float[np.ndarray, " n_omega"]
    transmitted: Float[np.ndarray, " n_omega"]
    reflected: Float[np.ndarray, " n_omega"]
    totally_reflected: Float[np.ndarray, " n_omega"]
    grazing_share: float
    index: Float[np.ndarray, " n_omega"]


def apply_exit(
    face: Face,
    tables: BranchTables,
    state: Complex[np.ndarray, "n_modes 2 n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
) -> tuple[Complex[np.ndarray, "n_modes 2 n_omega"], ExitFluxes]:
    """Carry a crystal state out through a face, and account for its energy.

    ``b = T_out a`` per column and bin (SEP 62 section 4.6). A wave that is evanescent
    outside is totally reflected: it transmits nothing under either model.

    Parameters
    ----------
    face : Face
        The exit face.
    tables : BranchTables
        The run's branch tables on `grid` and `space`.
    state : numpy.ndarray
        The branch amplitudes at the face, V/m equal-flux, shape (n_modes, 2,
        n_omega), either convention.
    grid : TimeGrid
        The run's temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The run's transverse grid.

    Returns
    -------
    amplitudes : numpy.ndarray
        ``(b_s, b_p)`` outside, V/m equal-flux, shape (n_modes, 2, n_omega), in the
        convention of `state`.
    fluxes : ExitFluxes
        The energies per bin and the grazing share.

    Raises
    ------
    TranslationError
        If the state's energy is not finite, or more than 1e-12 of it lies off the
        crystal's mask; if the outside medium is not homogeneous, has no positive real
        index where the light is (:func:`complex_outside_index`) or absorbs the light
        that leaves (:func:`refuse_absorption`); or if a reflectionless face transmits
        more than 1e-4 of the energy at grazing angles (SEP 62 section 4.3).

    Examples
    --------
    An isotropic medium of index 1.5 into vacuum transmits 4 n / (1 + n)^2:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal.face import Face
    >>> from solprop.grid import FieldGrid, PlaneWaveGrid
    >>> from solprop.spatial import SpatialMedium
    >>> from solprop.translate.crystal import BranchTables
    >>> from solprop.translate.crystal_face import apply_exit
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
    >>> field = np.zeros((1, 3, 2, grid.n_omega))
    >>> field[0, 0, 0] = field[0, 1, 1] = 1.5**-0.5  # equal flux at index 1.5
    >>> tables = BranchTables(field, grid.active_mask[None, :],
    ...     np.tile(1.5 * grid.omega / C, (1, 2, 1)), 0)
    >>> state = np.where(grid.active_mask, 1.0 + 0j, 0.0) * np.ones((1, 2, 1))
    >>> _, fluxes = apply_exit(
    ...     Face(SpatialMedium(), "fresnel"), tables, state, grid, PlaneWaveGrid())
    >>> round(float(fluxes.transmitted.sum() / fluxes.inside.sum()), 6)
    0.96
    """
    inside = np.sum(equal_flux_energy(state, grid, space), axis=0)
    _refuse_unmapped(state, tables, float(np.sum(inside)), grid, space)
    lit = inside > LIT_BIN * np.max(inside)
    medium_index = complex_outside_index(face.outside, grid, lit=lit)
    index = np.real(medium_index)
    active = active_bins(grid)
    amplitudes = np.zeros(state.shape, dtype=np.complex128)
    beyond = np.zeros(tables.admitted.shape, dtype=bool)
    for tile in column_tiles(grid, state.shape[0]):
        maps = crystal_face_maps(face, tables, grid, space, index=index, columns=tile)
        arriving = state[tile][..., active]
        # The pair last, as a column vector per sample.
        crossing = maps.exit @ np.moveaxis(arriving, 1, 2)[..., None]
        amplitudes[tile][..., active] = np.moveaxis(crossing[..., 0], 2, 1)
        beyond[tile][:, active] = tables.admitted[tile][:, active] & ~maps.propagating
    transmitted = np.sum(equal_flux_energy(amplitudes, grid, space), axis=0)
    totally_reflected = np.sum(
        _weighted_energy(state, grid, space, lambda tile: beyond[tile]), axis=0
    )
    leaving = float(np.sum(transmitted))
    grazing = 0.0
    if leaving > 0.0:
        grazing = _grazing_energy(amplitudes, index, grid, space) / leaving
        _refuse_grazing(face, grazing)
        oblique = oblique_energy(amplitudes, index, grid, space)
        refuse_absorption(medium_index, oblique, leaving, grid, face="exit")
    fluxes = ExitFluxes(
        inside=inside,
        transmitted=transmitted,
        reflected=inside - totally_reflected - transmitted,
        totally_reflected=totally_reflected,
        grazing_share=grazing,
        index=index,
    )
    return amplitudes, fluxes


def _refuse_unmapped(
    state: Complex[np.ndarray, "n_modes 2 n_omega"],
    tables: BranchTables,
    total: float,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
) -> None:
    """Refuse a state with light where the branch tables hold no field to map."""
    if not math.isfinite(total):
        msg = (
            f"the energy of the crystal's state at the exit face is {total}: the state "
            "holds a value that is not finite or whose square overflows"
        )
        raise TranslationError(msg)
    lost = float(
        np.sum(
            _weighted_energy(state, grid, space, lambda tile: ~tables.admitted[tile])
        )
    )
    if lost > _LARGEST_UNMAPPED * total:
        msg = (
            f"the state at the exit face holds {lost / total:.3e} of its energy on "
            "samples off the crystal's mask, where the run has no branches and the "
            f"exit no map (at most {_LARGEST_UNMAPPED:g} is admitted). A run keeps "
            "them at zero: this state is not one of the run whose tables were given"
        )
        raise TranslationError(msg)


def _grazing_energy(
    amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"],
    index: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
) -> float:
    """Return the energy of the outside waves at ``cos(theta) < 0.1``."""
    size = np.hypot(*crystal_columns(space))

    def steep(tile: slice) -> Bool[np.ndarray, "n_tile n_omega"]:
        return _squared_cosine(index, grid, size[tile]) < _GRAZING_COSINE**2

    return float(np.sum(_weighted_energy(amplitudes, grid, space, steep)))


def _refuse_grazing(face: Face, share: float) -> None:
    """Refuse a reflectionless exit whose light leaves too close to grazing."""
    if face.model == "reflectionless" and share > _LARGEST_GRAZING:
        msg = (
            f"a reflectionless exit would transmit {share:.3e} of the light that "
            f"leaves within 5.7 degrees of grazing (cos(theta) < {_GRAZING_COSINE:g} "
            f"outside), above {_LARGEST_GRAZING:g}: a real face reflects most of that "
            'light, and this model none of it. Use the model "fresnel", which '
            "reflects it"
        )
        raise TranslationError(msg)
