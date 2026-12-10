# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The instantaneous quadratic and isotropic Kerr polarisations of a real field.

SEP 8 sections 4.1 and 4.10, evaluated on the three-component physical field ``E(t)``
in V/m, sample by sample:

- :func:`quadratic_polarisation`, ``P_i = 2 eps0 d_ijk E_j E_k``, from the contracted
  tensor of :mod:`solprop.crystal.tensor`;
- :func:`kerr_polarisation`, ``P = eps0 chi3 (E.E) E``, the isotropic approximation to
  a crystal's third-order response.

Both are the gradients of an energy density when the response conserves energy:
``V3 = (2/3) eps0 d_ijk E_i E_j E_k`` for a fully symmetric ``d`` and
``V4 = (1/4) eps0 chi3 (E.E)^2`` always. The tensor and the field must be in the same
frame; :func:`solprop.crystal.tensor.rotate_tensor` carries a tensor between frames.
"""

import numpy as np
from jaxtyping import Float

from solprop._validation import finite, shape
from solprop.constants import EPS0
from solprop.exceptions import CrystalError

__all__ = ["kerr_polarisation", "quadratic_polarisation"]


def _checked_field(field: np.ndarray) -> np.ndarray:
    """Refuse a field without three Cartesian components or with a non-finite sample."""
    field = np.asarray(field, dtype=np.float64)
    if field.ndim == 0 or field.shape[-1] != 3:
        msg = f"field must have 3 components on its last axis, got shape {field.shape}"
        raise CrystalError(msg)
    if not np.all(np.isfinite(field)):
        msg = "field must be finite, got a non-finite sample"
        raise CrystalError(msg)
    return field


def quadratic_polarisation(
    d: Float[np.ndarray, "3 6"], field: Float[np.ndarray, "... 3"]
) -> Float[np.ndarray, "... 3"]:
    """Return the second-order polarisation ``2 eps0 d_ijk E_j E_k`` of a real field.

    In contracted form, ``P = 2 eps0 d (Ex^2, Ey^2, Ez^2, 2EyEz, 2ExEz, 2ExEy)^T``: the
    factor of two on a mixed product counts the two orderings of its pair, and is
    separate from the factor ``chi2 = 2 d`` (SEP 8 section 4.1). For a field of two
    tones ``E = (A1 e^{-i w1 t} + A2 e^{-i w2 t} + c.c.) / 2`` the phasor of ``P`` is
    ``2 eps0 d_ijk A1_j A2_k`` at ``w1 + w2`` and ``eps0 d_ijk A1_j A1_k`` at ``2 w1``.

    Parameters
    ----------
    d : numpy.ndarray
        The contracted tensor in m/V (a published value in pm/V times 1e-12), shape
        (3, 6), columns in the order (xx, yy, zz, yz, xz, xy), finite, in the frame of
        `field`.
    field : numpy.ndarray
        The real electric field in V/m, shape (..., 3): any leading axes, the
        Cartesian components (x, y, z) last; finite.

    Returns
    -------
    numpy.ndarray
        The polarisation in C/m^2, shape (..., 3), in the frame of `field`.

    Raises
    ------
    CrystalError
        If `d` is not of shape (3, 6), `field` has no last axis of length 3, or either
        has a non-finite entry.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.nonlinear.quadratic import quadratic_polarisation
    >>> d = np.zeros((3, 6))
    >>> d[2, 5] = 1e-12  # d_zxy = d36, as in KDP
    >>> p = quadratic_polarisation(d, np.array([1e9, 1e9, 0.0]))
    >>> f"{p[2]:.4e}"  # 2 eps0 d36 (2 Ex Ey)
    '3.5417e-05'
    """
    d = np.asarray(d, dtype=np.float64)
    shape(d.shape, (3, 6), "d", CrystalError)
    if not np.all(np.isfinite(d)):
        msg = f"d must be finite, got {d!r}"
        raise CrystalError(msg)
    field = _checked_field(field)
    x, y, z = field[..., 0], field[..., 1], field[..., 2]
    products = np.stack(
        [x * x, y * y, z * z, 2.0 * y * z, 2.0 * x * z, 2.0 * x * y], axis=-1
    )
    return 2.0 * EPS0 * (products @ d.T)


def kerr_polarisation(
    chi3: float, field: Float[np.ndarray, "... 3"]
) -> Float[np.ndarray, "... 3"]:
    """Return the isotropic third-order polarisation ``P = eps0 chi3 (E.E) E``.

    The instantaneous isotropic response of SEP 8 section 4.10, evaluated on the full
    three-component field, never on two transverse components alone. It is the gradient
    of ``V4 = (1/4) eps0 chi3 (E.E)^2``, so it conserves energy.

    Parameters
    ----------
    chi3 : float
        The third-order susceptibility in m^2/V^2, finite (any sign).
    field : numpy.ndarray
        The real electric field in V/m, shape (..., 3): any leading axes, the
        Cartesian components (x, y, z) last; finite.

    Returns
    -------
    numpy.ndarray
        The polarisation in C/m^2, shape (..., 3).

    Raises
    ------
    CrystalError
        If `chi3` is not finite, `field` has no last axis of length 3, or a sample is
        not finite.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.nonlinear.quadratic import kerr_polarisation
    >>> p = kerr_polarisation(1e-22, np.array([0.0, 0.0, 1e10]))
    >>> f"{p[2]:.4e}"  # eps0 chi3 E^3
    '8.8542e-04'
    """
    chi3 = finite(chi3, "chi3", CrystalError)
    field = _checked_field(field)
    squared_norm = np.sum(field * field, axis=-1, keepdims=True)
    return EPS0 * chi3 * squared_norm * field
