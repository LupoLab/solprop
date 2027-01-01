# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A plane face between an isotropic medium and a crystal, per plane wave (SEP 62).

A face at ``z = 0`` conserves the frequency ``omega`` and the transverse wavevector
``q = (q_x, q_y)`` of every plane wave, so it acts on each sample ``(omega, q)``
alone (SEP 62 section 4.1). This module gives its 2 x 2 maps between equal-flux
amplitudes on the two sides, on arrays of samples with no grid.

**Conventions.** Everything here is in the optics convention, plane waves
``exp(i (q . r_perp + k_z z - omega t))``, with ``q`` the physical transverse
wavevector (SEP 8 section 4.0). On a propagating sample every vector and every map is
real, so a map applies unchanged to amplitudes in the kernel's (conjugate) convention:
``a^int = T b^int`` whenever ``a = T b``. The physical ``q`` of a stored column is
``-k^(s)``, the negative of its stored wavevector; the caller passes the physical one.

**The outside basis** (SEP 62 section 4.2). For a forward wave of index ``n`` with
``q != 0``, ``s = z x q_hat``, ``k_hat = (q, k_z) / (n omega / c)`` and
``p = s x k_hat = cos(theta) q_hat - sin(theta) z``. At ``q = 0`` the code takes
``s = y`` (so ``q_hat = x``, and ``p = x`` forwards). The equal-flux amplitudes are
``b = sqrt(eta) E`` with ``eta = n cos(theta) = c k_z / omega``, so that
``S_z = (eps0 c / 2) |b|^2``, the measure of SEP 8's branch amplitudes. As 4-vectors
``psi = (E_x, E_y, H_x, H_y)`` (:func:`outside_vectors`) they carry
``psi^H G psi / 4 = +-eps0 c / 2`` with ``G``
:data:`~solprop.crystal.branches.FLUX_FORM`. A backward wave's ``p`` follows from the
same rule with ``-k_z``. The vectors exist only on propagating samples,
``|q| < n omega / c``: elsewhere this module returns zeros, and a mask that says so.

**The inside basis.** SEP 8's equal-flux forward branches ``V_+ = [v_0 v_1]``,
``v_j = (e_x, e_y, h_x, h_y)`` with ``h_j = k_j x e_j / (omega mu0)``
(:func:`branch_vectors`), in whatever sign gauge the field map carries. Every map
here is covariant under that gauge: replacing ``V_+`` by ``V_+ D`` with ``D``
unitary replaces each entrance map ``T`` by ``D^H T`` and each exit map by ``T D``,
so a field ``V_+ a`` does not depend on it.

**The maps** (SEP 62 sections 4.3, 4.4 and 6.3). The overlap of the outside forward pair
with the inside one is ``C = Psi_+^H G V_+ / (2 eps0 c)`` (:func:`overlap`). Then,
with ``b`` the outside equal-flux ``(s, p)`` amplitudes and ``a`` the inside ones:

- Fresnel: entrance ``a = C^-1 b``; exit ``b = C^-H a``.
- reflectionless: with ``U_C`` the unitary polar factor of ``C``, entrance
  ``a = U_C^H b``; exit ``b = U_C a``. The two are inverse unitaries, so
  ``|a|^2 = |b|^2`` on every propagating sample. Fresnel's maps are these times a
  Hermitian positive loss.

The reflected outside amplitudes at a Fresnel entrance are ``rho = L_-^a V_+ a``
(:func:`entrance_reflection`); at a Fresnel exit ``|a|^2 - |b|^2`` is reflected. An
isotropic medium on the inside is given by its own :func:`outside_vectors` in place of
``V_+``.
"""

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from jaxtyping import Bool, Float, Inexact

from solprop._validation import real_finite
from solprop.constants import EPS0, C
from solprop.crystal.branches import FLUX_FORM
from solprop.crystal.poynting import magnetic_map
from solprop.exceptions import CrystalError
from solprop.spatial import CUTOFF_COSINE, SpatialMedium

__all__ = [
    "GRAZING_COSINE",
    "LARGEST_GRAZING",
    "LARGEST_LOSS",
    "LIT_BIN",
    "Face",
    "FaceMaps",
    "FaceModel",
    "branch_vectors",
    "entrance_reflection",
    "face_maps",
    "inhomogeneity",
    "outside_vectors",
    "overlap",
    "sp_frame",
]

type FaceModel = Literal["reflectionless", "fresnel"]
"""The model of a face: flux-preserving without reflection, or Fresnel's."""

_MODELS: tuple[str, ...] = get_args(FaceModel.__value__)

LARGEST_LOSS = 1e-4
"""The largest loss of a medium beside a face or an interface, averaged over the light.

SEP 62 section 4.4. A wave's is ``|Im n| / (Re n cos^2(theta))``.
"""

LIT_BIN = 1e-6
"""The share of the strongest bin above which a bin counts as holding light."""

GRAZING_COSINE = 0.1
"""The cosine of the angle to the normal below which a wave grazes (SEP 62 4.3).

There a reflectionless face passes light that a real one mostly reflects.
"""

LARGEST_GRAZING = 1e-4
"""The largest share of grazing light the reflectionless model admits (SEP 62 4.3)."""


@dataclass(frozen=True)
class Face:
    """A plane face: the homogeneous medium outside it, and its model.

    A face is a record (SEP 62 section 5.1): it evaluates nothing, so whether the
    outside medium is homogeneous is checked where the face is applied, on the
    frequencies in use. The face uses the medium's real index, and is refused there for
    a medium that absorbs the light (SEP 62 section 4.4).

    Attributes
    ----------
    outside : SpatialMedium
        The isotropic medium on the far side of the face.
    model : str
        "reflectionless" (equal flux on both sides, no reflection) or "fresnel".

    Raises
    ------
    CrystalError
        If `outside` is not a :class:`~solprop.spatial.SpatialMedium`, or `model` is
        neither.

    Examples
    --------
    >>> from solprop.crystal.face import Face
    >>> from solprop.spatial import SpatialMedium
    >>> Face(SpatialMedium(material=1.0 + 0j), "reflectionless").model
    'reflectionless'
    """

    outside: SpatialMedium
    model: FaceModel

    def __post_init__(self) -> None:
        """Refuse a medium or a model that is not one."""
        if not isinstance(self.outside, SpatialMedium):
            msg = (
                "outside must be a SpatialMedium, got "
                f"{self.outside!r}: SpatialMedium('Air', pressure=1.0) is air at 1 bar"
            )
            raise CrystalError(msg)
        if self.model not in _MODELS:
            msg = f"model must be one of {_MODELS!r}, got {self.model!r}"
            raise CrystalError(msg)


_ADMITTANCE = EPS0 * C
"""``Y = eps0 c`` in S: ``H = n Y k_hat x E`` in a medium of index ``n``."""


def sp_frame(
    q_x: Float[np.ndarray, "..."], q_y: Float[np.ndarray, "..."]
) -> tuple[Float[np.ndarray, "... 2"], Float[np.ndarray, "... 2"]]:
    """Return the transverse unit vectors ``s_hat`` and ``q_hat`` of each sample.

    ``s = z x q_hat`` is transverse; ``q_hat`` is the plane of incidence's direction,
    along which the transverse part of ``p`` lies. At ``q = 0`` (both components
    exactly zero) ``q_hat = x`` and ``s = y`` (SEP 62 section 4.2).

    Parameters
    ----------
    q_x, q_y : numpy.ndarray
        The physical transverse wavevector, rad/m, broadcastable shapes (...).

    Returns
    -------
    s_hat : numpy.ndarray
        Shape (..., 2): ``(-sin(phi), cos(phi))``.
    q_hat : numpy.ndarray
        Shape (..., 2): ``(cos(phi), sin(phi))``.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal.face import sp_frame
    >>> s, q = sp_frame(np.array([0.0, 0.0, 2.0]), np.array([0.0, 3.0, 0.0]))
    >>> s.tolist(), q.tolist()
    ([[0.0, 1.0], [-1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    """
    q_x, q_y = np.broadcast_arrays(np.asarray(q_x, float), np.asarray(q_y, float))
    size = np.hypot(q_x, q_y)
    zero = size == 0.0
    safe = np.where(zero, 1.0, size)
    cos_phi = np.where(zero, 1.0, q_x / safe)
    sin_phi = np.where(zero, 0.0, q_y / safe)
    q_hat = np.stack([cos_phi, sin_phi], axis=-1)
    s_hat = np.stack([0.0 - sin_phi, cos_phi], axis=-1)
    return s_hat, q_hat


def inhomogeneity(medium: SpatialMedium) -> str | None:
    """Say what keeps a medium from being homogeneous, for a refusal's message.

    Parameters
    ----------
    medium : SpatialMedium
        The medium outside a face, or a plate's own.

    Returns
    -------
    str or None
        The parameters that vary along z, or else the profile across the beam, with the
        remedy, as a clause; None for a homogeneous medium.

    Examples
    --------
    >>> from solprop.crystal.face import inhomogeneity
    >>> from solprop.profiles import Linear
    >>> from solprop.spatial import SpatialMedium
    >>> inhomogeneity(SpatialMedium("Ar", pressure=Linear(0.0, 1.0, 0.1)))
    'its density varies along z: give a constant pressure or density'
    >>> inhomogeneity(SpatialMedium("Ar", pressure=1.0)) is None
    True
    """
    varying = [
        name for name, path in medium.parameter_paths.items() if not path.is_constant
    ]
    if varying:
        return (
            f"its {', '.join(varying)} varies along z: give a constant pressure or "
            "density"
        )
    if medium.profile is not None:
        return (
            f"its index varies across the beam, profile={medium.profile!r}: give a "
            "medium without a profile"
        )
    return None


def outside_vectors(
    index: Float[np.ndarray, "..."],
    omega: Float[np.ndarray, "..."],
    q_x: Float[np.ndarray, "..."],
    q_y: Float[np.ndarray, "..."],
    *,
    direction: Literal[1, -1] = 1,
) -> tuple[
    Float[np.ndarray, "... 4 2"], Float[np.ndarray, "..."], Bool[np.ndarray, "..."]
]:
    """Return the equal-flux s and p waves of an isotropic medium as 4-vectors.

    ``Psi = [psi_s psi_p]`` with ``psi = (E_x, E_y, H_x, H_y)`` of unit equal-flux
    amplitude (module docstring): ``psi^H G psi / 4 = direction eps0 c / 2``.
    Zero on a sample that does not propagate, ``|q| >= n omega / c``, or is at cutoff
    (:data:`~solprop.spatial.CUTOFF_COSINE`): ``k_z`` is then the rounding of zero, and
    the field of a wave of unit flux, which grows as ``k_z^(-1/2)``, has no meaning.

    Parameters
    ----------
    index : numpy.ndarray
        The real refractive index, shape (...), finite and not negative; nothing
        propagates where it is 0.
    omega : numpy.ndarray
        The angular frequency, rad/s, positive, shape (...), finite.
    q_x, q_y : numpy.ndarray
        The physical transverse wavevector, rad/m, shape (...), finite.
    direction : {1, -1}, optional
        1 for the forward waves (default), -1 for the backward ones.

    Returns
    -------
    vectors : numpy.ndarray
        Shape (..., 4, 2), real, columns s and p; E in V/m and H in A/m per V/m of
        equal-flux amplitude.
    eta : numpy.ndarray
        ``c k_z / omega = n cos(theta)``, shape (...); zero off the mask.
    propagating : numpy.ndarray
        Whether the sample propagates and is not at cutoff, shape (...).

    Raises
    ------
    CrystalError
        If an argument is complex or has a non-finite entry, an index is negative or a
        frequency is not positive.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import EPS0, C
    >>> from solprop.crystal.branches import FLUX_FORM
    >>> from solprop.crystal.face import outside_vectors
    >>> omega = 2 * np.pi * C / 1e-6
    >>> psi, eta, ok = outside_vectors(
    ...     np.array(1.5), np.array(omega), np.array(3e6), np.array(1e6))
    >>> flux = np.einsum("ia,ij,jb->ab", psi, FLUX_FORM, psi) / 4 / (EPS0 * C / 2)
    >>> np.round(flux, 12).tolist(), bool(ok)
    ([[1.0, 0.0], [0.0, 1.0]], True)
    """
    # A NaN would compare false with any |q|, and so pass for an evanescent sample.
    index, omega, q_x, q_y = np.broadcast_arrays(
        real_finite(index, "index", CrystalError),
        real_finite(omega, "omega", CrystalError),
        real_finite(q_x, "q_x", CrystalError),
        real_finite(q_y, "q_y", CrystalError),
    )
    if np.any(index < 0.0):
        msg = f"index must not be negative, got {float(np.min(index))!r}"
        raise CrystalError(msg)
    if np.any(omega <= 0.0):
        msg = f"omega must be positive, got {float(np.min(omega))!r} rad/s"
        raise CrystalError(msg)
    wavenumber = index * omega / C
    q_squared = q_x**2 + q_y**2
    k_z_squared = wavenumber**2 - q_squared
    propagating = np.asarray(k_z_squared > (CUTOFF_COSINE * wavenumber) ** 2)
    k_z = np.sqrt(np.where(propagating, k_z_squared, 1.0))
    eta = np.where(propagating, C * k_z / omega, 0.0)
    # An index of 0 propagates nothing, and is not divided by.
    cos_theta = np.where(propagating, k_z, 0.0) / np.where(propagating, wavenumber, 1.0)
    s_hat, q_hat = sp_frame(q_x, q_y)
    root = np.sqrt(np.where(propagating, eta, 1.0))
    sign = float(direction)
    y = _ADMITTANCE
    psi_s = np.stack(
        [
            s_hat[..., 0],
            s_hat[..., 1],
            -sign * y * eta * q_hat[..., 0],
            -sign * y * eta * q_hat[..., 1],
        ],
        axis=-1,
    )
    psi_p = np.stack(
        [
            sign * cos_theta * q_hat[..., 0],
            sign * cos_theta * q_hat[..., 1],
            y * index * s_hat[..., 0],
            y * index * s_hat[..., 1],
        ],
        axis=-1,
    )
    vectors = np.stack([psi_s, psi_p], axis=-1) / root[..., None, None]
    vectors = np.where(propagating[..., None, None], vectors, 0.0)
    return vectors, eta, propagating


def branch_vectors(
    electric: Float[np.ndarray, "... 3 2"],
    k_z: Float[np.ndarray, "... 2"],
    omega: Float[np.ndarray, "..."],
    q_x: Float[np.ndarray, "..."],
    q_y: Float[np.ndarray, "..."],
) -> Float[np.ndarray, "... 4 2"]:
    """Return SEP 8's forward branches as 4-vectors ``V_+ = [v_0 v_1]``.

    ``v_j = (e_x, e_y, h_x, h_y)`` from the field map ``F_E`` and
    :func:`~solprop.crystal.poynting.magnetic_map`. The gauge is the field map's.

    Parameters
    ----------
    electric : numpy.ndarray
        ``F_E``, shape (..., 3, 2), real, equal-flux.
    k_z : numpy.ndarray
        The forward roots, rad/m, shape (..., 2).
    omega : numpy.ndarray
        The angular frequency, rad/s, shape (...).
    q_x, q_y : numpy.ndarray
        The physical transverse wavevector, rad/m, shape (...).

    Returns
    -------
    numpy.ndarray
        Shape (..., 4, 2), real.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import forward_branches
    >>> from solprop.crystal.face import branch_vectors
    >>> omega = np.array(2 * np.pi * C / 1e-6)
    >>> table = forward_branches(np.diag([2.4, 2.25, 2.25]), omega,
    ...     np.array(0.0), np.array(0.0), separation_margin=1e-3)
    >>> branch_vectors(table.electric, table.k_z, omega, table.k_x, table.k_y).shape
    (4, 2)
    """
    magnetic = magnetic_map(electric, k_z, omega, q_x, q_y)
    return np.concatenate([electric[..., :2, :], magnetic[..., :2, :]], axis=-2)


def overlap(
    outside: Float[np.ndarray, "... 4 2"], inside: Float[np.ndarray, "... 4 2"]
) -> Float[np.ndarray, "... 2 2"]:
    """Return the overlap ``C = Psi_+^H G V_+ / (2 eps0 c)`` of two forward pairs.

    ``b = C a`` relates the outside equal-flux amplitudes to the inside ones across
    the face (SEP 62 section 4.4).

    Parameters
    ----------
    outside : numpy.ndarray
        ``Psi_+`` of :func:`outside_vectors`, real, shape (..., 4, 2).
    inside : numpy.ndarray
        ``V_+``, real: :func:`branch_vectors`, or :func:`outside_vectors` of an
        isotropic inside medium, shape (..., 4, 2).

    Returns
    -------
    numpy.ndarray
        Shape (..., 2, 2), rows the outside (s, p), columns the inside pair.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal.face import outside_vectors, overlap
    >>> omega = np.array(2 * np.pi * C / 1e-6)
    >>> one, _, _ = outside_vectors(np.array(1.0), omega, np.array(0.0), np.array(0.0))
    >>> two, _, _ = outside_vectors(np.array(1.5), omega, np.array(0.0), np.array(0.0))
    >>> np.round(overlap(one, two), 6).tolist()  # (1 + n) / (2 sqrt n) on the diagonal
    [[1.020621, 0.0], [0.0, 1.020621]]
    """
    return np.swapaxes(outside, -1, -2) @ (FLUX_FORM / (2.0 * _ADMITTANCE)) @ inside


@dataclass(frozen=True)
class FaceMaps:
    """The entrance and exit maps of a face, per sample, between equal-flux pairs.

    Attributes
    ----------
    entrance : numpy.ndarray
        Outside ``(s, p)`` to inside amplitudes, ``a = entrance @ b``, shape
        (..., 2, 2), real; zero off `propagating`.
    exit : numpy.ndarray
        Inside amplitudes to outside ``(s, p)``, ``b = exit @ a``, shape (..., 2, 2),
        real; zero off `propagating`, as in total internal reflection at an exit.
    overlap : numpy.ndarray
        ``C``, shape (..., 2, 2); zero off `propagating`.
    propagating : numpy.ndarray
        The joint mask the maps were formed on, shape (...): where the outside medium
        propagates the sample and the inside pair exists.
    model : str
        "reflectionless" or "fresnel".

    Examples
    --------
    At a glass exit beyond the critical angle nothing is transmitted:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal.face import face_maps, outside_vectors
    >>> omega = np.array(2 * np.pi * C / 1e-6)
    >>> args = (omega, np.array(1.2 * omega / C), np.array(0.0))
    >>> air, _, propagating = outside_vectors(np.array(1.0), *args)
    >>> glass, _, _ = outside_vectors(np.array(1.5), *args)
    >>> maps = face_maps(air, glass, propagating, "fresnel")
    >>> bool(maps.propagating), maps.exit.tolist()
    (False, [[0.0, 0.0], [0.0, 0.0]])
    """

    entrance: Float[np.ndarray, "... 2 2"]
    exit: Float[np.ndarray, "... 2 2"]
    overlap: Float[np.ndarray, "... 2 2"]
    propagating: Bool[np.ndarray, "..."]
    model: FaceModel


def _polar_factor(matrix: Float[np.ndarray, "... 2 2"]) -> Float[np.ndarray, "... 2 2"]:
    """Return the orthogonal polar factor of real 2x2 matrices, in closed form.

    ``A + sign(det A) cof A`` is the factor times the sum of the singular values, so
    the sum loses no precision however close to singular ``A`` is: ``U V^T`` of the
    singular-value decomposition, without one per sample. The matrix must not be
    zero: that has no unique factor.
    """
    a, b = matrix[..., 0, 0], matrix[..., 0, 1]
    c, d = matrix[..., 1, 0], matrix[..., 1, 1]
    sign = np.where(a * d < b * c, -1.0, 1.0)
    along, across = a + sign * d, b - sign * c
    size = np.hypot(along, across)
    along, across = along / size, across / size
    factor = np.empty_like(matrix)
    factor[..., 0, 0], factor[..., 0, 1] = along, across
    factor[..., 1, 0], factor[..., 1, 1] = -sign * across, sign * along
    return factor + 0.0  # turns -0.0 into 0.0, so that equal factors have equal bytes


def face_maps(
    outside: Float[np.ndarray, "... 4 2"],
    inside: Float[np.ndarray, "... 4 2"],
    propagating: Bool[np.ndarray, "..."],
    model: FaceModel,
) -> FaceMaps:
    """Return a face's entrance and exit maps from the two forward pairs.

    Fresnel: ``C^-1`` and ``C^-H``. Reflectionless: ``U_C^H`` and ``U_C``, with
    ``U_C`` the polar factor of ``C`` (module docstring).

    Parameters
    ----------
    outside : numpy.ndarray
        ``Psi_+`` of the outside medium, shape (..., 4, 2).
    inside : numpy.ndarray
        ``V_+`` of the inside medium, shape (..., 4, 2).
    propagating : numpy.ndarray
        The joint mask, shape (...): where the outside medium propagates the sample
        and the inside pair exists (a crystal's sample is on its mask, an isotropic
        inside medium propagates it). Elsewhere every map is zero.
    model : str
        "reflectionless" or "fresnel".

    Returns
    -------
    FaceMaps
        The maps, with the overlap.

    Raises
    ------
    CrystalError
        If `model` is neither, or, naming the first such sample, if the overlap is
        singular at a sample of `propagating`.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal.face import face_maps, outside_vectors
    >>> omega = np.array(2 * np.pi * C / 1e-6)
    >>> args = (omega, np.array(0.0), np.array(0.0))
    >>> one, _, ok = outside_vectors(np.array(1.0), *args)
    >>> two, _, _ = outside_vectors(np.array(1.5), *args)
    >>> maps = face_maps(one, two, ok, "fresnel")
    >>> round(float(maps.entrance[0, 0]) ** 2, 6)  # transmittance 4 n / (1 + n)^2
    0.96
    >>> face_maps(one, two, ok, "reflectionless").entrance.tolist()
    [[1.0, 0.0], [0.0, 1.0]]
    """
    if model not in _MODELS:
        msg = f"model must be one of {_MODELS!r}, got {model!r}"
        raise CrystalError(msg)
    matrix = overlap(outside, inside)
    # The singular values of C are at least 1 between two equal-flux forward pairs
    # (SEP 62 section 4.4), so |det C| >= 1: half of that is far from rounding, and
    # only a missing or degenerate pair falls below it. A NaN fails it too.
    determinant = matrix[..., 0, 0] * matrix[..., 1, 1]
    determinant = determinant - matrix[..., 0, 1] * matrix[..., 1, 0]
    singular = propagating & ~(np.abs(determinant) >= 0.5)
    if np.any(singular):
        sample = tuple(int(i) for i in np.argwhere(singular)[0])
        msg = (
            "the overlap of the outside and inside pairs is singular where propagating "
            f"is true, at sample {sample}: propagating must leave out every sample "
            "without a forward pair on each side"
        )
        raise CrystalError(msg)
    eye = np.broadcast_to(np.eye(2), matrix.shape)
    live = propagating[..., None, None]
    safe = np.where(live, matrix, eye)
    if model == "fresnel":
        entrance = np.linalg.inv(safe)
        exit_ = np.swapaxes(entrance, -1, -2)  # real: the adjoint is the transpose
    else:
        exit_ = _polar_factor(safe)
        entrance = np.swapaxes(exit_, -1, -2)
    return FaceMaps(
        entrance=np.where(live, entrance, 0.0),
        exit=np.where(live, exit_, 0.0),
        overlap=np.where(live, matrix, 0.0),
        propagating=propagating,
        model=model,
    )


def entrance_reflection(
    backward: Float[np.ndarray, "... 4 2"],
    inside: Float[np.ndarray, "... 4 2"],
    amplitudes: Inexact[np.ndarray, "... 2"],
) -> Inexact[np.ndarray, "... 2"]:
    """Return the reflected outside ``(s, p)`` amplitudes of a Fresnel entrance.

    ``rho = L_-^a V_+ a`` with ``L_-^a = -Psi_-^H G / (2 eps0 c)`` (SEP 62 section
    4.4). The map is real, so `amplitudes` may be in either convention, and ``rho``
    is in the same one.

    Parameters
    ----------
    backward : numpy.ndarray
        ``Psi_-`` of the outside medium (:func:`outside_vectors` with
        ``direction=-1``), shape (..., 4, 2).
    inside : numpy.ndarray
        ``V_+``, shape (..., 4, 2).
    amplitudes : numpy.ndarray
        The transmitted inside amplitudes ``a``, shape (..., 2), complex or real.

    Returns
    -------
    numpy.ndarray
        ``rho``, shape (..., 2); zero where the outside medium does not propagate.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal.face import (
    ...     entrance_reflection, face_maps, outside_vectors)
    >>> args = (np.array(2 * np.pi * C / 1e-6), np.array(0.0), np.array(0.0))
    >>> one, _, ok = outside_vectors(np.array(1.0), *args)
    >>> back, _, _ = outside_vectors(np.array(1.0), *args, direction=-1)
    >>> two, _, _ = outside_vectors(np.array(1.5), *args)
    >>> a = face_maps(one, two, ok, "fresnel").entrance @ np.array([1.0, 0.0])
    >>> np.round(entrance_reflection(back, two, a), 6).tolist()  # r_s = -0.2
    [-0.2, 0.0]
    """
    # From 0.0, not negated: a zero amplitude is 0.0 and not -0.0.
    return 0.0 - (overlap(backward, inside) @ amplitudes[..., None])[..., 0]
