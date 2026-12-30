# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""The exact axial Poynting flux of a spatial plane's columns (SEP 62, section 4.2).

A stored column holds the transverse part :math:`\mathbf E_\perp` of a plane wave whose
electric field is transverse to its wave vector, so its axial component is
:math:`E_z=-\mathbf q\cdot\mathbf E_\perp/k_z`, and its axial flux is

.. math::

    S_z=\tfrac12\varepsilon_0c\,\operatorname{Re}(Y)
    \left(|\mathbf E_\perp|^2+|E_z|^2\right),\qquad Y=ck_z/\omega .

:func:`column_flux` gives it without the factor :math:`\varepsilon_0c/2`, and
:func:`per_component_flux` the reading that leaves :math:`E_z` out: SEP 34's measure of
the scalar forward equation, which a run's statistics keep. The two agree for an s wave;
for a p wave the second is low by :math:`\cos^2\theta`. The manual page is
``docs/guide/free-space/flux.md``.

:func:`polarised_weights` and :func:`polarised_density` give the same flux as its s and
p parts, which a thin screen's certificate compares with the reference measure one by
one, and :func:`equal_flux_frame` turns a field into the amplitudes whose squares are
its flux, on which a uniform Jones map acts.
"""

import numpy as np
from jaxtyping import Complex, Float, Inexact

from solprop.constants import C
from solprop.grid import FreeGrid, RadialGrid

__all__ = [
    "CUTOFF_COSINE",
    "column_flux",
    "equal_flux_frame",
    "flux_amplitudes",
    "per_component_flux",
    "polarised_density",
    "polarised_weights",
    "transverse_squares",
]


CUTOFF_COSINE = 1e-6
"""Cosine to the axis below which a column lies at cutoff and carries no flux."""


def transverse_squares(space: RadialGrid | FreeGrid) -> Float[np.ndarray, " n_modes"]:
    """Return the squared transverse wave number of each stored column.

    Parameters
    ----------
    space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
        The transverse grid.

    Returns
    -------
    numpy.ndarray
        ``k_r**2``, or ``kperp_sq`` on a Cartesian or line grid, in m^-2, shape
        ``(n_modes,)``.

    Examples
    --------
    >>> from solprop.coupling.flux import transverse_squares
    >>> from solprop.grid import LineGrid
    >>> line = LineGrid(20e-6, 16)
    >>> bool(transverse_squares(line)[1] == line.k_x[1] ** 2)
    True
    """
    return space.k_r**2 if isinstance(space, RadialGrid) else space.kperp_sq


def _forward(
    admittance: Complex[np.ndarray, "n_modes n_omega"],
    omega: Float[np.ndarray, " n_omega"],
    space: RadialGrid | FreeGrid,
    columns: slice,
) -> tuple[Float[np.ndarray, "n_modes n_omega"], Float[np.ndarray, "n_modes n_omega"]]:
    r"""Return ``Re(Y)`` and ``1 / |k_z|^2``, both zero in a column without flux.

    A column whose cosine to the axis is below `CUTOFF_COSINE` counts as evanescent. On
    a window of a whole number of half wavelengths a column lies on :math:`q=k` itself,
    where :math:`k_z=0` and rounding leaves a cosine of some 1e-8: a p wave there would
    weigh 1e8 times its content. The limit is far above that rounding and far below the
    smallest cosine a column off cutoff has, 3e-3 on windows of some hundred
    wavelengths. The admittance itself is left alone, since a run's statistics use it.
    """
    size = (np.abs(admittance) * omega / C) ** 2
    # At cutoff q = |k|, so |k_z| / q is the cosine.
    live = size > CUTOFF_COSINE**2 * transverse_squares(space)[columns, None]
    inverse = np.divide(1.0, size, out=np.zeros_like(size), where=live)
    return np.where(live, np.real(admittance), 0.0), inverse


def _projected(
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
    space: RadialGrid | FreeGrid,
    columns: slice,
) -> Float[np.ndarray, "n_modes n_omega"]:
    """Return ``|q . E_perp|^2`` of each column; its azimuthal mean on a radial grid."""
    if isinstance(space, RadialGrid):
        density = np.sum(np.abs(samples) ** 2, axis=1)
        return 0.5 * transverse_squares(space)[columns, None] * density
    k_x = np.tile(space.k_x, space.n_y)[columns, None]
    projected = k_x * samples[:, 0]
    if samples.shape[1] == 2:
        k_y = np.repeat(space.k_y, space.n_x)[columns, None]
        projected = projected + k_y * samples[:, 1]
    return np.abs(projected) ** 2


def per_component_flux(
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
    admittance: Inexact[np.ndarray, "n_modes n_omega"],
) -> Float[np.ndarray, "n_modes n_omega"]:
    r"""Return the flux of each column's transverse components alone.

    :math:`\operatorname{Re}(Y)|\mathbf E_\perp|^2`, SEP 34's measure: a diagnostic
    beside :func:`column_flux`, without the axial component's share.

    Parameters
    ----------
    samples : numpy.ndarray
        Stored spectrum, V m on a radial grid or V/m on a Cartesian or line one, in
        either temporal convention, shape ``(n_modes, n_pol, n_omega)``.
    admittance : numpy.ndarray
        Dimensionless :math:`Y=ck_z/\omega` of each column, shape
        ``(n_modes, n_omega)``. Any real weight of the columns may be folded in.

    Returns
    -------
    numpy.ndarray
        The flux in units of ``eps0 c / 2``, in the samples' units squared, shape
        ``(n_modes, n_omega)``; no Parseval or bin weight is applied.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.flux import per_component_flux
    >>> field = np.array([[[3.0 + 4.0j]]])
    >>> per_component_flux(field, np.array([[0.5 + 0.1j]])).tolist()
    [[12.5]]
    """
    return np.real(admittance) * np.sum(np.abs(samples) ** 2, axis=1)


def column_flux(
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
    admittance: Complex[np.ndarray, "n_modes n_omega"],
    omega: Float[np.ndarray, " n_omega"],
    space: RadialGrid | FreeGrid,
    *,
    columns: slice = slice(None),
) -> Float[np.ndarray, "n_modes n_omega"]:
    r"""Return each column's axial Poynting flux, its axial field component included.

    :math:`\operatorname{Re}(Y)(|\mathbf E_\perp|^2+|E_z|^2)` with
    :math:`|E_z|^2=|\mathbf q\cdot\mathbf E_\perp|^2/|k_z|^2` and the complex
    :math:`k_z=Y\omega/c`, which holds in an absorbing medium too. On a radial grid it
    is the azimuthal mean, :math:`\operatorname{Re}(Y)|\mathbf E_\perp|^2
    (1+q^2/2|k_z|^2)`. In a lossless medium an s wave carries :math:`n\cos\theta` and a
    p wave :math:`n/\cos\theta` per :math:`|\mathbf E_\perp|^2`.

    Parameters
    ----------
    samples : numpy.ndarray
        Stored spectrum of the columns, V m on a radial grid or V/m on a Cartesian or
        line one, shape ``(n_modes, n_pol, n_omega)``; one component is polarised along
        x. The flux is quadratic in the field and in its wave vector, so either
        temporal convention gives the same value.
    admittance : numpy.ndarray
        Dimensionless :math:`Y=ck_z/\omega` of each column, shape
        ``(n_modes, n_omega)``. A column with :math:`Y=0`, or with an imaginary one
        (evanescent in a lossless medium), carries no flux, and neither does one within
        1e-6 of grazing in :math:`\cos\theta`: there :math:`k_z` is the rounding of
        zero, and :math:`1/\cos\theta` of it would swamp the plane's energy.
    omega : numpy.ndarray
        Absolute angular frequency of each bin, rad/s, shape ``(n_omega,)``.
    space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
        The transverse grid the columns belong to.
    columns : slice, optional
        Which of the grid's columns `samples` and `admittance` hold, for a caller that
        works through a large plane in blocks; all by default.

    Returns
    -------
    numpy.ndarray
        The flux in units of ``eps0 c / 2``, in the samples' units squared, shape
        ``(n_modes, n_omega)``; no Parseval or bin weight is applied.

    Examples
    --------
    An s and a p wave at 30 degrees in vacuum, of equal transverse field:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.coupling.flux import column_flux
    >>> from solprop.grid import LineGrid
    >>> line = LineGrid(20e-6, 16)
    >>> omega = np.array([2 * C * line.k_x[1]])
    >>> cosine = np.full((1, 1), np.sqrt(0.75) + 0j)
    >>> for name, field in (("s", [0.0, 1.0]), ("p", [1.0, 0.0])):
    ...     wave = np.array(field, dtype=complex).reshape(1, 2, 1)
    ...     flux = column_flux(wave, cosine, omega, line, columns=slice(1, 2))
    ...     print(name, round(float(flux[0, 0]), 6))
    s 0.866025
    p 1.154701
    """
    across, inverse = _forward(admittance, omega, space, columns)
    axial = _projected(samples, space, columns) * inverse
    return per_component_flux(samples, across) + across * axial


def polarised_weights(
    admittance: Complex[np.ndarray, "n_modes n_omega"],
    omega: Float[np.ndarray, " n_omega"],
    space: RadialGrid | FreeGrid,
    *,
    columns: slice = slice(None),
) -> tuple[Float[np.ndarray, "n_modes n_omega"], Float[np.ndarray, "n_modes n_omega"]]:
    r"""Return the axial flux per :math:`|\mathbf E_\perp|^2` of an s and of a p wave.

    :math:`Y_s=\operatorname{Re}Y` for the part of the field across :math:`\mathbf q`,
    and :math:`Y_p=\operatorname{Re}(Y)(1+q^2/|k_z|^2)` for the part along it, whose
    wave holds :math:`E_z` too. They are :math:`n\cos\theta` and
    :math:`n/\cos\theta` in a lossless medium, but not in an absorbing one.

    Parameters
    ----------
    admittance : numpy.ndarray
        Dimensionless :math:`Y=ck_z/\omega` of each column, shape
        ``(n_modes, n_omega)``.
    omega : numpy.ndarray
        Absolute angular frequency of each bin, rad/s, shape ``(n_omega,)``.
    space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
        The transverse grid the columns belong to.
    columns : slice, optional
        Which of the grid's columns `admittance` holds; all by default.

    Returns
    -------
    across : numpy.ndarray
        :math:`Y_s`, shape ``(n_modes, n_omega)``; zero in a column without flux,
        as :func:`column_flux` counts them.
    along : numpy.ndarray
        :math:`Y_p`, the same shape and zeros.

    Examples
    --------
    A column at 30 degrees in vacuum:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.coupling.flux import polarised_weights
    >>> from solprop.grid import LineGrid
    >>> line = LineGrid(20e-6, 16)
    >>> omega = np.array([2 * C * line.k_x[1]])
    >>> cosine = np.full((1, 1), np.sqrt(0.75) + 0j)
    >>> across, along = polarised_weights(cosine, omega, line, columns=slice(1, 2))
    >>> round(float(across[0, 0]), 6), round(float(along[0, 0]), 6)
    (0.866025, 1.154701)
    """
    across, inverse = _forward(admittance, omega, space, columns)
    square = transverse_squares(space)[columns, None]
    return across, across * (1.0 + square * inverse)


def polarised_density(
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
    space: RadialGrid | FreeGrid,
    *,
    columns: slice = slice(None),
) -> tuple[Float[np.ndarray, "n_modes n_omega"], Float[np.ndarray, "n_modes n_omega"]]:
    r"""Split each column's :math:`|\mathbf E_\perp|^2` into its s and p parts.

    The parts across and along the column's own :math:`\mathbf q`; the whole is across
    at :math:`\mathbf q=0`, where the two are the same. On a radial grid each is half,
    the azimuthal mean.

    Parameters
    ----------
    samples : numpy.ndarray
        Stored spectrum of the columns, as :func:`column_flux` takes it, shape
        ``(n_modes, n_pol, n_omega)``.
    space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
        The transverse grid the columns belong to.
    columns : slice, optional
        Which of the grid's columns `samples` holds; all by default.

    Returns
    -------
    across : numpy.ndarray
        The s part, in the samples' units squared, shape ``(n_modes, n_omega)``.
    along : numpy.ndarray
        The p part, likewise. Weighed with :func:`polarised_weights` the two sum to
        :func:`column_flux`.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.flux import polarised_density
    >>> from solprop.grid import LineGrid
    >>> field = np.array([[[3.0 + 0j], [4.0 + 0j]]])
    >>> across, along = polarised_density(
    ...     field, LineGrid(20e-6, 16), columns=slice(1, 2)
    ... )
    >>> round(float(across[0, 0]), 9), round(float(along[0, 0]), 9)
    (16.0, 9.0)
    """
    density = np.sum(np.abs(samples) ** 2, axis=1)
    square = transverse_squares(space)[columns, None]
    along = _projected(samples, space, columns) / np.where(square > 0, square, 1.0)
    # Rounding may leave a pure p wave a negative remainder.
    return np.maximum(density - along, 0.0), along


def equal_flux_frame(
    samples: Complex[np.ndarray, "n_modes 2 n_omega"],
    weights: tuple[
        Float[np.ndarray, "n_modes n_omega"], Float[np.ndarray, "n_modes n_omega"]
    ],
    space: FreeGrid,
    *,
    columns: slice = slice(None),
    inverse: bool = False,
) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
    r"""Turn columns into the amplitudes whose squares are their flux, or back.

    Applies :math:`S(\mathbf q)=\sqrt{Y_p}\,\hat{\mathbf q}\hat{\mathbf q}^T+
    \sqrt{Y_s}\,\hat{\mathbf s}\hat{\mathbf s}^T`, with :math:`\hat{\mathbf q}` and
    :math:`\hat{\mathbf s}` the transverse unit vectors along and across
    :math:`\mathbf q`, so that :math:`|S\mathbf E_\perp|^2` is :func:`column_flux`; or
    :math:`S^{-1}`. A column that carries no flux has no such amplitudes and is left as
    it is, by :math:`S=1`.

    Parameters
    ----------
    samples : numpy.ndarray
        Two-component spectrum of the columns, or their amplitudes with `inverse`,
        shape ``(n_modes, 2, n_omega)``, in either temporal convention.
    weights : tuple of numpy.ndarray
        :math:`Y_s` and :math:`Y_p` of the columns (:func:`polarised_weights`), each of
        shape ``(n_modes, n_omega)``; a positive factor per bin common to both scales
        the amplitudes.
    space : solprop.grid.FreeGrid
        The Cartesian or line grid the columns belong to.
    columns : slice, optional
        Which of the grid's columns `samples` holds; all by default.
    inverse : bool, optional
        Apply :math:`S^{-1}` instead. Default False.

    Returns
    -------
    numpy.ndarray
        The amplitudes, or the spectrum, shape ``(n_modes, 2, n_omega)``.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.flux import equal_flux_frame
    >>> from solprop.grid import LineGrid
    >>> field = np.array([[[2.0 + 0j], [3.0 + 0j]]])
    >>> weights = np.array([[0.25]]), np.array([[4.0]])
    >>> line = LineGrid(20e-6, 16)
    >>> amplitudes = equal_flux_frame(field, weights, line, columns=slice(1, 2))
    >>> amplitudes[0, :, 0].real.tolist()
    [4.0, 1.5]
    """
    live = weights[0] > 0
    across, along = (
        np.sqrt(np.where(live, weight, 1.0))[:, None] for weight in weights
    )
    if inverse:
        across, along = 1.0 / across, 1.0 / along
    k_x = np.tile(space.k_x, space.n_y)[columns]
    k_y = np.repeat(space.k_y, space.n_x)[columns]
    size = np.hypot(k_x, k_y)
    # Its sign does not matter; zero on the axis, where s and p have one weight.
    unit = np.stack([k_x, k_y], axis=1) / np.where(size > 0, size, 1.0)[:, None]
    unit = unit[:, :, None]
    radial = np.sum(unit * samples, axis=1, keepdims=True)
    return across * samples + (along - across) * radial * unit


def flux_amplitudes(
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
    admittance: Complex[np.ndarray, "n_modes n_omega"],
    omega: Float[np.ndarray, " n_omega"],
    space: RadialGrid | FreeGrid,
    *,
    columns: slice = slice(None),
) -> Complex[np.ndarray, "n_modes n_amplitudes n_omega"]:
    r"""Return amplitudes of each column whose squares sum to its axial flux.

    For a reading of a column's flux in time or in space, which a weight per bin cannot
    give: an s and a p wave of one column may arrive at different times. The amplitudes
    are those of :func:`equal_flux_frame`, or on a radial grid, whose flux is the
    azimuthal mean, the components times the root of the mean weight. Their phase over
    the bins of a column is the field's own, as
    :func:`~solprop.coupling.moves.energy_outside` needs it.

    Parameters
    ----------
    samples : numpy.ndarray
        Stored spectrum of the columns, as :func:`column_flux` takes it, shape
        ``(n_modes, n_pol, n_omega)``.
    admittance : numpy.ndarray
        Dimensionless :math:`Y=ck_z/\omega` of each column, shape
        ``(n_modes, n_omega)``.
    omega : numpy.ndarray
        Absolute angular frequency of each bin, rad/s, shape ``(n_omega,)``.
    space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
        The transverse grid the columns belong to.
    columns : slice, optional
        Which of the grid's columns `samples` and `admittance` hold; all by default.

    Returns
    -------
    numpy.ndarray
        The amplitudes, shape ``(n_modes, n_pol, n_omega)`` on a radial grid and
        ``(n_modes, 2, n_omega)`` otherwise; zero in a column without flux.

    Examples
    --------
    A p wave at 30 degrees in vacuum, which carries 1 / cos(30 degrees):

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.coupling.flux import flux_amplitudes
    >>> from solprop.grid import LineGrid
    >>> line = LineGrid(20e-6, 16)
    >>> omega = np.array([2 * C * line.k_x[1]])
    >>> cosine = np.full((1, 1), np.sqrt(0.75) + 0j)
    >>> wave = np.array([[[1.0 + 0j], [0.0 + 0j]]])
    >>> amplitudes = flux_amplitudes(wave, cosine, omega, line, columns=slice(1, 2))
    >>> round(float(np.sum(np.abs(amplitudes) ** 2)), 6)
    1.154701
    """
    weights = polarised_weights(admittance, omega, space, columns=columns)
    if isinstance(space, RadialGrid):
        return np.sqrt(0.5 * (weights[0] + weights[1]))[:, None] * samples
    if samples.shape[1] == 1:  # polarised along x
        samples = np.concatenate([samples, np.zeros_like(samples)], axis=1)
    amplitudes = equal_flux_frame(samples, weights, space, columns=columns)
    return amplitudes * (weights[0] > 0)[:, None]
