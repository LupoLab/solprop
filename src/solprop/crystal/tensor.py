# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The algebra of the second-order nonlinear tensor ``d`` (SEP 8 section 4.1).

A crystal's ``d`` is given contracted, as a 3 x 6 matrix whose columns are the field
products in the order (xx, yy, zz, yz, xz, xy) (the Voigt order of the published
tables); ``d_ijk = chi2_ijk / 2`` in m/V. Its full form ``d_ijk`` is symmetric in its
last two indices, which multiply the same field.

- :func:`expand_contracted` and :func:`contract` convert between the two forms.
- :func:`rotate_tensor` carries the tensor into another frame on all three indices,
  ``d'_ijk = R_ia R_jb R_kc d_abc``.
- :func:`symmetric_part` and :func:`kleinman_defect` measure the departure from full
  (Kleinman) symmetry, which the conservative model of SEP 8 needs: only a fully
  symmetric tensor has the energy density ``V3 = (2/3) eps0 d_ijk E_i E_j E_k`` whose
  gradient is the polarisation.

The polarisation that the tensor drives is
:func:`solprop.nonlinear.quadratic.quadratic_polarisation`.
"""

import itertools

import numpy as np
from jaxtyping import Float

from solprop._validation import shape
from solprop.exceptions import CrystalError

__all__ = [
    "contract",
    "expand_contracted",
    "kleinman_defect",
    "rotate_tensor",
    "symmetric_part",
]

_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
"""The index pair ``(j, k)`` of each contracted column: xx, yy, zz, yz, xz, xy."""

_SYMMETRY_RTOL = 1e-13
"""Departure from ``d_ijk = d_ikj``, relative to the Frobenius norm, that is rounding.

A rotated entry is a sum of 27 products of four factors, within ``gamma_30(u) sum
|R_ia R_jb R_kc d_abc| <= gamma_30(u) 3^(3/2) max|d|`` of exact, about
``1.7e-14 ||d||_F`` (the norm is rotation-invariant); the two entries of a pair then
differ by at most twice that. The threshold leaves a factor of three for a few composed
rotations. A tensor asymmetric beyond it was not built from a contracted one.
"""


def _checked(array: np.ndarray, expected: tuple[int, ...], name: str) -> np.ndarray:
    """Refuse an array of the wrong shape or with a non-finite entry."""
    array = np.asarray(array, dtype=np.float64)
    shape(array.shape, expected, name, CrystalError)
    if not np.all(np.isfinite(array)):
        msg = f"{name} must be finite, got {array!r}"
        raise CrystalError(msg)
    return array


def expand_contracted(d: Float[np.ndarray, "3 6"]) -> Float[np.ndarray, "3 3 3"]:
    """Return the full tensor ``d_ijk`` of a contracted ``d``.

    Parameters
    ----------
    d : numpy.ndarray
        The contracted tensor in m/V, shape (3, 6), columns in the order
        (xx, yy, zz, yz, xz, xy), finite.

    Returns
    -------
    numpy.ndarray
        ``d_ijk`` in m/V, shape (3, 3, 3), symmetric in ``j`` and ``k``.

    Raises
    ------
    CrystalError
        If `d` is not of shape (3, 6) or has a non-finite entry.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal.tensor import expand_contracted
    >>> d = np.zeros((3, 6))
    >>> d[2, 3] = 1e-12  # d_zyz
    >>> d3 = expand_contracted(d)
    >>> float(d3[2, 1, 2]), float(d3[2, 2, 1])
    (1e-12, 1e-12)
    """
    d = _checked(d, (3, 6), "d")
    d3 = np.zeros((3, 3, 3))
    for column, (j, k) in enumerate(_PAIRS):
        d3[:, j, k] = d[:, column]
        d3[:, k, j] = d[:, column]
    return d3


def contract(d3: Float[np.ndarray, "3 3 3"]) -> Float[np.ndarray, "3 6"]:
    """Return the contracted form of a tensor symmetric in its last two indices.

    The inverse of :func:`expand_contracted`. The two entries ``d_ijk`` and ``d_ikj``
    of a mixed column are averaged, which removes the rounding asymmetry a rotation
    leaves.

    Parameters
    ----------
    d3 : numpy.ndarray
        ``d_ijk`` in m/V, shape (3, 3, 3), finite, symmetric in ``j`` and ``k`` to
        rounding (``1e-13`` of its Frobenius norm).

    Returns
    -------
    numpy.ndarray
        The contracted tensor in m/V, shape (3, 6), columns in the order
        (xx, yy, zz, yz, xz, xy).

    Raises
    ------
    CrystalError
        If `d3` is not of shape (3, 3, 3), has a non-finite entry, or is not symmetric
        in its last two indices.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal.tensor import contract, expand_contracted
    >>> d = np.arange(18.0).reshape(3, 6) * 1e-12
    >>> bool(np.array_equal(contract(expand_contracted(d)), d))
    True
    """
    d3 = _checked(d3, (3, 3, 3), "d3")
    asymmetry = float(np.max(np.abs(d3 - np.swapaxes(d3, 1, 2))))
    if asymmetry > _SYMMETRY_RTOL * float(np.linalg.norm(d3)):
        msg = (
            "d3 must be symmetric in its last two indices, got a largest "
            f"|d_ijk - d_ikj| of {asymmetry!r} m/V"
        )
        raise CrystalError(msg)
    return np.stack([0.5 * (d3[:, j, k] + d3[:, k, j]) for j, k in _PAIRS], axis=1)


def rotate_tensor(
    d3: Float[np.ndarray, "3 3 3"], rotation: Float[np.ndarray, "3 3"]
) -> Float[np.ndarray, "3 3 3"]:
    """Return the tensor in a rotated frame, ``R_ia R_jb R_kc d_abc``.

    With the columns of `rotation` the old frame's axes expressed in the new frame,
    a field transforms as ``E' = R E`` and the polarisation as ``P' = R P``, so the
    tensor transforms on all three indices (SEP 8 section 4.1).

    Parameters
    ----------
    d3 : numpy.ndarray
        ``d_ijk`` in m/V, shape (3, 3, 3), finite.
    rotation : numpy.ndarray
        An orthogonal matrix, shape (3, 3), finite; proper or improper (a mirror or
        the inversion). Its orthogonality is the caller's to validate.

    Returns
    -------
    numpy.ndarray
        The rotated ``d_ijk`` in m/V, shape (3, 3, 3).

    Raises
    ------
    CrystalError
        If an argument has the wrong shape or a non-finite entry.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal.tensor import rotate_tensor
    >>> d3 = np.zeros((3, 3, 3))
    >>> d3[2, 2, 2] = 1e-12  # d_zzz
    >>> mirror = np.diag([1.0, 1.0, -1.0])  # z -> -z flips a third-rank zzz entry
    >>> float(rotate_tensor(d3, mirror)[2, 2, 2])
    -1e-12
    """
    d3 = _checked(d3, (3, 3, 3), "d3")
    rotation = _checked(rotation, (3, 3), "rotation")
    return np.einsum("ia,jb,kc,abc->ijk", rotation, rotation, rotation, d3)


def symmetric_part(d3: Float[np.ndarray, "3 3 3"]) -> Float[np.ndarray, "3 3 3"]:
    """Return the fully symmetric part of a tensor, its mean over index permutations.

    Parameters
    ----------
    d3 : numpy.ndarray
        ``d_ijk`` in m/V, shape (3, 3, 3), finite.

    Returns
    -------
    numpy.ndarray
        ``(1/6) sum_pi d_pi(ijk)`` in m/V, shape (3, 3, 3), invariant under every
        permutation of its indices (Kleinman symmetry).

    Raises
    ------
    CrystalError
        If `d3` is not of shape (3, 3, 3) or has a non-finite entry.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal.tensor import symmetric_part
    >>> d3 = np.zeros((3, 3, 3))
    >>> d3[0, 1, 1] = 3e-12  # d_xyy only: the symmetric part shares it with d_yxy
    >>> s = symmetric_part(d3)
    >>> f"{s[0, 1, 1]:.1e} {s[1, 0, 1]:.1e} {s[1, 1, 0]:.1e}"
    '1.0e-12 1.0e-12 1.0e-12'
    """
    d3 = _checked(d3, (3, 3, 3), "d3")
    return (
        sum(
            (np.transpose(d3, order) for order in itertools.permutations(range(3))),
            start=np.zeros((3, 3, 3)),
        )
        / 6.0
    )


def kleinman_defect(d3: Float[np.ndarray, "3 3 3"]) -> float:
    """Return how far a tensor is from full symmetry, relative to its largest entry.

    ``max|d_ijk - sym(d)_ijk| / max|d_ijk|`` with ``sym`` the :func:`symmetric_part`:
    zero (to rounding) for a Kleinman-symmetric tensor. The zero tensor has defect 0.

    Parameters
    ----------
    d3 : numpy.ndarray
        ``d_ijk`` in m/V, shape (3, 3, 3), finite.

    Returns
    -------
    float
        The dimensionless defect, non-negative.

    Raises
    ------
    CrystalError
        If `d3` is not of shape (3, 3, 3) or has a non-finite entry.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal.tensor import kleinman_defect
    >>> d3 = np.zeros((3, 3, 3))
    >>> d3[0, 1, 1] = 3e-12
    >>> f"{kleinman_defect(d3):.4f}"
    '0.6667'
    """
    d3 = _checked(d3, (3, 3, 3), "d3")
    largest = float(np.max(np.abs(d3)))
    if largest == 0.0:
        return 0.0
    return float(np.max(np.abs(d3 - symmetric_part(d3)))) / largest
