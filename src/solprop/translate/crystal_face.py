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

from collections.abc import Iterator

import numpy as np
from jaxtyping import Complex, Float, Int

from solprop import fourier
from solprop.constants import EPS0, C
from solprop.crystal.face import (
    Face,
    FaceMaps,
    branch_vectors,
    face_maps,
    outside_vectors,
)
from solprop.exceptions import TranslationError
from solprop.grid import FreeGrid, PlaneWaveGrid, TimeGrid
from solprop.spatial import SpatialMedium
from solprop.translate.crystal import TILE_SAMPLES, BranchTables, crystal_columns

__all__ = [
    "active_bins",
    "column_tiles",
    "crystal_branch_vectors",
    "crystal_face_maps",
    "equal_flux_energy",
    "outside_index",
    "sp_to_transverse",
]

_LOSSLESS_TOLERANCE = 1e-12
"""Largest ``|Im n| / Re n`` read as lossless: a face's outside medium must be."""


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


def outside_index(
    medium: SpatialMedium, grid: TimeGrid
) -> Float[np.ndarray, " n_omega"]:
    """Return a lossless medium's real index at every active bin; 1 elsewhere.

    The medium is evaluated on the active band alone: a real air or glass model need
    not cover the bins beyond it, which hold no light.

    Parameters
    ----------
    medium : SpatialMedium
        The medium outside a face: homogeneous, and lossless in the active band.
    grid : TimeGrid
        The run's temporal grid.

    Returns
    -------
    numpy.ndarray
        The index, shape (n_omega,); 1.0 off the active band.

    Raises
    ------
    TranslationError
        If the medium varies along z or across the beam, or if its index in the
        active band has an imaginary part beyond 1e-12 of the real one or is not
        positive.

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
    varying = [
        name for name, path in medium.parameter_paths.items() if not path.is_constant
    ]
    if varying:
        msg = (
            "a face's outside medium must be homogeneous, but its "
            f"{', '.join(varying)} varies along z: give a constant one"
        )
        raise TranslationError(msg)
    if medium.profile is not None:
        msg = (
            "a face's outside medium must be homogeneous, but its index varies across "
            f"the beam: got profile={medium.profile!r}"
        )
        raise TranslationError(msg)
    active = active_bins(grid)
    values = medium.index(np.asarray(grid.omega, dtype=np.float64)[active])
    real, imaginary = np.real(values), np.imag(values)
    for wrong, needed in (
        (real <= 0.0, "have a positive real index"),
        (np.abs(imaginary) > _LOSSLESS_TOLERANCE * np.abs(real), "be lossless"),
    ):
        if np.any(wrong):
            first = int(np.argmax(wrong))
            wavelength = 2.0 * np.pi * C / grid.omega[active[first]]
            msg = (
                f"a face's outside medium must {needed} across the active band, got "
                f"an index of {complex(values[first])!r} at {wavelength * 1e9:.4g} nm"
            )
            raise TranslationError(msg)
    index = np.ones(grid.n_omega)
    index[active] = real
    return index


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
    q_x, q_y = (q[columns, None] for q in crystal_columns(space))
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
    outside medium propagates it and the crystal's mask admits it; elsewhere, and off
    the active band, every map is zero. The maps are real and apply to amplitudes in
    either convention.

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
        Arrays of shape (n_columns, n_omega, 2, 2) and (n_columns, n_omega).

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
    >>> maps.entrance[0, np.flatnonzero(grid.active_mask)[0]].round(12).tolist()
    [[0.0, 1.0], [1.0, 0.0]]
    """
    active = active_bins(grid)
    omega = np.asarray(grid.omega, dtype=np.float64)[active]
    q_x, q_y = (q[columns, None] for q in crystal_columns(space))
    vectors, _, propagating = outside_vectors(index[active], omega, q_x, q_y)
    if inside is None:
        inside = crystal_branch_vectors(tables, grid, space, columns=columns)
    live = propagating & tables.admitted[columns][:, active]
    maps = face_maps(vectors, inside, live, face.model)

    def _on_every_bin(values: np.ndarray) -> np.ndarray:
        """Place the active bins' values among zeros."""
        shape = (values.shape[0], grid.n_omega, *values.shape[2:])
        full = np.zeros(shape, dtype=values.dtype)
        full[:, active] = values
        return full

    return FaceMaps(
        entrance=_on_every_bin(maps.entrance),
        exit=_on_every_bin(maps.exit),
        overlap=_on_every_bin(maps.overlap),
        propagating=_on_every_bin(maps.propagating),
        model=maps.model,
    )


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
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    column = np.asarray(space.spectral_weights, dtype=np.float64)
    density = np.zeros((2, grid.n_omega))
    for tile in column_tiles(grid, column.size):
        power = np.abs(amplitudes[tile]) ** 2
        density += np.einsum("c,cjw->jw", column[tile], power)
    return 0.5 * EPS0 * C * weights * density
