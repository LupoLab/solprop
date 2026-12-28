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
"""

import numpy as np
from jaxtyping import Complex, Float, Inexact

from solprop.constants import C
from solprop.grid import FreeGrid, RadialGrid

__all__ = ["column_flux", "per_component_flux"]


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
        (evanescent in a lossless medium), carries no flux.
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
    if isinstance(space, RadialGrid):
        # The azimuthal mean of |q . E|^2 is half of q^2 |E|^2.
        square = np.asarray(space.k_r)[columns, None] ** 2
        along = 0.5 * square * np.sum(np.abs(samples) ** 2, axis=1)
    else:
        k_x = np.tile(space.k_x, space.n_y)[columns, None]
        projected = k_x * samples[:, 0]
        if samples.shape[1] == 2:
            k_y = np.repeat(space.k_y, space.n_x)[columns, None]
            projected = projected + k_y * samples[:, 1]
        along = np.abs(projected) ** 2
    size = (np.abs(admittance) * omega / C) ** 2
    axial = np.divide(along, size, out=np.zeros_like(along), where=size > 0)
    return per_component_flux(samples, admittance) + np.real(admittance) * axial
