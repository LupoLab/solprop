# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""The forward branches of a uniaxial crystal in closed form (SEP 62 section 6.8).

With the optic axis ``c`` (a unit vector), the ordinary and extraordinary principal
permittivities ``eps_o`` and ``eps_e`` and ``k_0 = omega / c_0``, the two wavevector
surfaces at a tangential ``q`` are::

    |k|^2 = eps_o k_0^2 ,
    eps_o |k|^2 + (eps_e - eps_o) (k . c)^2 = eps_o eps_e k_0^2 ,

a square root and a quadratic in ``k_z``. The positive root of each discriminant is
the forward one: the axial flux has the sign of the slope of the surface's equation in
``k_z``, which is that root's. The fields are::

    e_o ~ k_o x c ,      e_e ~ (k_e . c) k_e - eps_o k_0^2 c ,

both real, scaled to the equal flux of SEP 8, ``(e x (k x e))_z = k_0``.

Both vectors vanish where the wave runs along ``c``, and their directions lose a
factor ``1 / sin(theta)`` of precision near it, so samples within :data:`AXIS_ANGLE`
of the axis go to the general solver
(:func:`~solprop.crystal.branches.masked_branches`), which is exact there.
"""

from typing import Final, NamedTuple

import numpy as np
from jaxtyping import Bool, Float

from solprop.constants import C
from solprop.crystal.branches import masked_branches

__all__ = ["AXIS_ANGLE", "UniaxialBranches", "uniaxial_branches"]

AXIS_ANGLE: Final = 1e-3
"""The sine of the angle to the optic axis below which the general solver is used."""


class UniaxialBranches(NamedTuple):
    """The forward branches on SEP 8's mask, slow first; zero off it.

    Attributes
    ----------
    admitted : numpy.ndarray
        Whether each sample is on the mask, bool, shape (...).
    evanescent : numpy.ndarray
        Whether neither wave propagates, so that a face reflects all the light, bool,
        shape (...). A sample off the mask where one does is False here.
    k_z : numpy.ndarray
        The forward roots, rad/m, shape (..., 2).
    electric : numpy.ndarray
        The equal-flux electric vectors, dimensionless, real, shape (..., 3, 2).

    Examples
    --------
    An extraordinary wave that propagates where the ordinary one does not:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal.uniaxial import uniaxial_branches
    >>> omega = np.array(2 * np.pi * C / 1e-6)
    >>> table = uniaxial_branches(1.5**2, 1.7**2, np.array([0.0, 1.0, 0.0]), omega,
    ...     1.6 * omega / C, 0.0, separation_margin=1e-3, cutoff_fraction=0.05)
    >>> bool(table.admitted), bool(table.evanescent)
    (False, False)
    """

    admitted: Bool[np.ndarray, "..."]
    evanescent: Bool[np.ndarray, "..."]
    k_z: Float[np.ndarray, "... 2"]
    electric: Float[np.ndarray, "... 3 2"]


def uniaxial_branches(  # noqa: PLR0917 - the samples, as masked_branches
    ordinary: Float[np.ndarray, "..."] | float,
    extraordinary: Float[np.ndarray, "..."] | float,
    axis: Float[np.ndarray, "3"],
    omega: Float[np.ndarray, "..."],
    k_x: Float[np.ndarray, "..."] | float,
    k_y: Float[np.ndarray, "..."] | float,
    *,
    separation_margin: float,
    cutoff_fraction: float,
) -> UniaxialBranches:
    """Return a uniaxial crystal's forward branches per sample (module docstring).

    The mask is that of :func:`~solprop.crystal.branches.masked_branches`: both
    forward roots real, the smaller above the cutoff and the forward and backward
    pairs apart by the margin. The sign of each electric vector is the formula's,
    not the general solver's.

    Parameters
    ----------
    ordinary, extraordinary : numpy.ndarray
        The principal relative permittivities, positive, shape (...).
    axis : numpy.ndarray
        The optic axis, a unit vector in the frame of ``k``, shape (3,).
    omega : numpy.ndarray
        Angular frequency, rad/s, positive, shape (...).
    k_x, k_y : numpy.ndarray
        The tangential wavevector, rad/m, shape (...).
    separation_margin, cutoff_fraction : float
        The mask's thresholds, in units of ``omega / c``.

    Returns
    -------
    UniaxialBranches
        The mask, roots and electric vectors, on the arguments' broadcast shape.

    Examples
    --------
    The axis in the face along x, at normal incidence: the indices themselves.

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal.uniaxial import uniaxial_branches
    >>> omega = np.array(2 * np.pi * C / 1e-6)
    >>> table = uniaxial_branches(1.5**2, 1.6**2, np.array([1.0, 0.0, 0.0]), omega,
    ...     0.0, 0.0, separation_margin=1e-3, cutoff_fraction=0.05)
    >>> [f"{root:.6f}" for root in table.k_z / (omega / C)]
    ['1.600000', '1.500000']
    """
    eps_o, eps_e, omega, k_x, k_y = np.broadcast_arrays(
        *(
            np.asarray(v, dtype=np.float64)
            for v in (ordinary, extraordinary, omega, k_x, k_y)
        )
    )
    shape = omega.shape
    # Flat, so that one scalar sample can be assigned to like any other.
    eps_o, eps_e, omega, k_x, k_y = (
        v.reshape(-1) for v in (eps_o, eps_e, omega, k_x, k_y)
    )
    k_0 = omega / C
    # In units of k_0, so that every term is of order one.
    p, q = k_x / k_0, k_y / k_0
    tangential = p * p + q * q
    along = p * axis[0] + q * axis[1]
    split = eps_e - eps_o
    square = eps_o - tangential
    lead = eps_o + split * axis[2] ** 2
    half = split * along * axis[2]
    rest = eps_o * tangential + split * along**2 - eps_o * eps_e
    discriminant = half * half - lead * rest
    real = (square > 0.0) & (discriminant > 0.0)
    root_o = np.sqrt(np.where(real, square, 1.0))
    root_d = np.sqrt(np.where(real, discriminant, 1.0))
    forward_e = (root_d - half) / lead
    backward_e = (-root_d - half) / lead
    slowest = np.minimum(root_o, forward_e)
    admitted = (
        real
        & (slowest > cutoff_fraction)
        & (slowest - np.maximum(-root_o, backward_e) >= separation_margin)
    )

    # k x c, and its size against |k|: the sine of the angle to the optic axis.
    e_o = np.stack(
        [
            q * axis[2] - root_o * axis[1],
            root_o * axis[0] - p * axis[2],
            p * axis[1] - q * axis[0],
        ],
        axis=-1,
    )
    near = np.sum(e_o**2, axis=-1) < AXIS_ANGLE**2 * eps_o
    projection = along + forward_e * axis[2]
    e_e = (
        projection[..., None] * np.stack([p, q, forward_e], axis=-1)
        - eps_o[..., None] * axis
    )
    solved = admitted & ~near
    roots = np.stack([root_o, forward_e], axis=-1)
    electric = np.stack([e_o, e_e], axis=-1)
    # (e x (k x e))_z = k_z (e_x^2 + e_y^2) - e_z (p e_x + q e_y), with k in k_0.
    flux = roots * (electric[..., 0, :] ** 2 + electric[..., 1, :] ** 2) - electric[
        ..., 2, :
    ] * (p[..., None] * electric[..., 0, :] + q[..., None] * electric[..., 1, :])
    scale = 1.0 / np.sqrt(np.where(solved[..., None], flux, 1.0))
    electric = electric * scale[..., None, :]
    # The slow branch, the larger root, first.
    swap = root_o < forward_e
    roots = np.where(swap[..., None], roots[..., ::-1], roots)
    electric = np.where(swap[..., None, None], electric[..., ::-1], electric)
    k_z = np.where(solved[..., None], roots * k_0[..., None], 0.0)
    electric = np.where(solved[..., None, None], electric, 0.0)

    if np.any(near):
        eps = eps_o[near][:, None, None] * np.eye(3) + split[near][
            :, None, None
        ] * np.outer(axis, axis)
        table = masked_branches(
            eps,
            omega[near],
            k_x[near],
            k_y[near],
            separation_margin=separation_margin,
            cutoff_fraction=cutoff_fraction,
        )
        admitted[near] = table.admitted
        k_z[near] = table.branches.k_z
        electric[near] = table.branches.electric
    return UniaxialBranches(
        admitted=admitted.reshape(shape),
        evanescent=((square <= 0.0) & (discriminant <= 0.0)).reshape(shape),
        k_z=k_z.reshape(*shape, 2),
        electric=electric.reshape(*shape, 3, 2),
    )
