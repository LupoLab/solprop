# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Berreman system of a crystal sample and its flux form (SEP 8 section 4.2).

At one frequency ``omega`` and one transverse wavevector ``q = (k_x, k_y)`` (optics
convention, fields varying as ``exp(i (k_x x + k_y y - omega t))``), Maxwell's curl
equations ``curl E = i omega mu0 H`` and ``curl H = -i omega (eps0 eps E + P)``
reduce to a first-order system in ``z`` for ``psi = (E_x, E_y, H_x, H_y)``, with
``H`` in A/m:

    d psi / dz = i K psi + i C P.

- :func:`berreman_matrices` gives ``K`` (4 x 4) and ``C`` (4 x 3) in SI units.
- :data:`FLUX_FORM` is ``G``, with ``psi^H G psi = 4 S_z`` the axial Poynting flux.

Derivation, re-done from Maxwell's equations and checked entry by entry against SEP 8
section 4.2 (they agree). The ``z`` components of the two curl equations hold no ``z``
derivative and fix the longitudinal fields,

    H_z = (k_x E_y - k_y E_x) / (omega mu0),
    E_z = -(eps_zx E_x + eps_zy E_y) / eps_zz
          - (k_x H_y - k_y H_x) / (omega eps0 eps_zz) - P_z / (eps0 eps_zz),

and their ``x`` and ``y`` components give the derivatives,

    dE_x/dz = i (k_x E_z + omega mu0 H_y),    dE_y/dz = i (k_y E_z - omega mu0 H_x),
    dH_x/dz = i (k_x H_z - omega D_y),        dH_y/dz = i (k_y H_z + omega D_x),

with ``D_i = eps0 (eps_ix E_x + eps_iy E_y + eps_iz E_z) + P_i``. The code builds the
rows of ``K`` and ``C`` from these lines with ``E_z`` and ``H_z`` substituted, so a row
reads as the equation it comes from. For a real symmetric ``eps`` and real ``q``,
``G K`` is real and symmetric.
"""

import numpy as np
from jaxtyping import Float

from solprop.constants import EPS0, C
from solprop.exceptions import CrystalError

__all__ = ["FLUX_FORM", "berreman_matrices"]

_VACUUM_PERMEABILITY = 1.0 / (EPS0 * C**2)
"""``mu0`` in H/m, derived from ``EPS0`` and ``C`` rather than taken as ``MU0``.

The rounded CODATA values in :mod:`solprop.constants` give ``MU0 EPS0 C^2 - 1`` of
about 1.2e-12, thousands of machine epsilons. The crystal physics uses one consistent
set, so that identities such as ``mu0 eps0 c^2 = 1`` (the isotropic dispersion
relation, the vacuum impedance ``1 / (eps0 c)``) hold to rounding.
"""

FLUX_FORM: Float[np.ndarray, "4 4"] = np.array(
    [
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]
)
"""The flux form ``G``: ``psi^H G psi = 2 Re(E_x H_y^* - E_y H_x^*) = 4 S_z``.

``S_z`` is the cycle-averaged axial Poynting flux in W/m^2 of ``psi = (E_x, E_y, H_x,
H_y)`` with ``E`` in V/m and ``H`` in A/m (SEP 8 section 4.2). Read-only.
"""
FLUX_FORM.setflags(write=False)


def _real_finite(value: np.ndarray, name: str) -> np.ndarray:
    """Return `value` as float64, refusing a complex or non-finite entry by name."""
    array = np.asarray(value)
    if np.iscomplexobj(array):
        msg = f"{name} must be real, got {array!r}"
        raise CrystalError(msg)
    array = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(array)):
        msg = f"{name} must be finite, got {array!r}"
        raise CrystalError(msg)
    return array


def berreman_matrices(
    permittivity: Float[np.ndarray, "... 3 3"],
    omega: Float[np.ndarray, "..."],
    k_x: Float[np.ndarray, "..."],
    k_y: Float[np.ndarray, "..."],
) -> tuple[Float[np.ndarray, "... 4 4"], Float[np.ndarray, "... 4 3"]]:
    """Return the Berreman matrices ``K`` and ``C`` of ``d psi/dz = i (K psi + C P)``.

    ``psi = (E_x, E_y, H_x, H_y)`` with ``E`` in V/m and ``H`` in A/m (not scaled by
    the vacuum impedance), and ``P`` the nonlinear polarisation in C/m^2, at angular
    frequency `omega` and transverse wavevector ``q = (k_x, k_y)`` in the optics
    convention (SEP 8 sections 4.0 and 4.2). The eigenvalues of ``K`` are the four
    axial wavenumbers of the sample. All arguments broadcast over their leading axes.

    Parameters
    ----------
    permittivity : numpy.ndarray
        The relative permittivity tensor in the laboratory frame, dimensionless, shape
        (..., 3, 3), real and finite with ``permittivity[..., 2, 2] > 0``. For a
        transparent crystal it is symmetric positive definite; the matrices follow
        Maxwell's equations for any such tensor, and ``FLUX_FORM @ K`` is symmetric
        when the tensor is.
    omega : numpy.ndarray
        The angular frequency in rad/s, shape (...), finite and positive.
    k_x : numpy.ndarray
        The ``x`` component of ``q`` in 1/m, shape (...), real and finite.
    k_y : numpy.ndarray
        The ``y`` component of ``q`` in 1/m, shape (...), real and finite.

    Returns
    -------
    K : numpy.ndarray
        Shape (..., 4, 4), real, the leading shape that of all four arguments
        broadcast together. Its rows are in 1/m (``E`` from ``E``, ``H`` from ``H``),
        ohm/m (``E`` from ``H``) and S/m (``H`` from ``E``).
    C : numpy.ndarray
        Shape (..., 4, 3), real: the ``E`` rows in m/F, the ``H`` rows in rad/s.

    Raises
    ------
    CrystalError
        If `permittivity` is not of shape (..., 3, 3) or has ``eps_zz <= 0``, if an
        argument is complex or has a non-finite entry, if `omega` is not positive, or
        if the leading shapes do not broadcast together.

    Examples
    --------
    In an isotropic medium at normal incidence the eigenvalues of ``K`` are
    ``+-n omega / c``, each twice (one per polarisation).

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import berreman_matrices
    >>> omega = np.array(2 * np.pi * C / 1e-6)
    >>> k_matrix, c_matrix = berreman_matrices(
    ...     1.5**2 * np.eye(3), omega, np.array(0.0), np.array(0.0)
    ... )
    >>> k_matrix.shape, c_matrix.shape
    ((4, 4), (4, 3))
    >>> roots = np.sort(np.linalg.eigvals(k_matrix).real) / (omega / C)
    >>> [f"{root:.6f}" for root in roots]
    ['-1.500000', '-1.500000', '1.500000', '1.500000']
    """
    permittivity = _real_finite(permittivity, "permittivity")
    if permittivity.ndim < 2 or permittivity.shape[-2:] != (3, 3):
        msg = f"permittivity must have shape (..., 3, 3), got {permittivity.shape}"
        raise CrystalError(msg)
    omega = _real_finite(omega, "omega")
    if not np.all(omega > 0.0):
        msg = f"omega must be positive, got {omega!r}"
        raise CrystalError(msg)
    k_x = _real_finite(k_x, "k_x")
    k_y = _real_finite(k_y, "k_y")
    if not np.all(permittivity[..., 2, 2] > 0.0):
        msg = (
            f"permittivity[..., 2, 2] must be positive, got {permittivity[..., 2, 2]!r}"
        )
        raise CrystalError(msg)
    try:
        batch = np.broadcast_shapes(
            permittivity.shape[:-2], omega.shape, k_x.shape, k_y.shape
        )
    except ValueError:
        msg = (
            "the leading axes of permittivity, omega, k_x and k_y must broadcast "
            f"together, got shapes {permittivity.shape[:-2]}, {omega.shape}, "
            f"{k_x.shape} and {k_y.shape}"
        )
        raise CrystalError(msg) from None

    eps = np.broadcast_to(permittivity, (*batch, 3, 3))
    # Trailing axis of one, so that each scalar multiplies a whole row.
    omega, k_x, k_y = (np.broadcast_to(a, batch)[..., None] for a in (omega, k_x, k_y))
    eps_zz = eps[..., 2, 2, None]
    unit_psi = np.eye(4)
    unit_p = np.eye(3)

    # E_z and H_z as rows acting on psi, and E_z's coefficient of P_z.
    e_z_row = np.concatenate(
        [
            -eps[..., 2, :2] / eps_zz,
            np.concatenate([k_y, -k_x], axis=-1) / (omega * EPS0 * eps_zz),
        ],
        axis=-1,
    )
    e_z_from_p_z = -1.0 / (EPS0 * eps_zz)
    h_z_row = (k_x * unit_psi[1] - k_y * unit_psi[0]) / (omega * _VACUUM_PERMEABILITY)

    def _displacement_row(i: int) -> np.ndarray:
        # D_i / psi without P: eps0 (eps_ix E_x + eps_iy E_y + eps_iz E_z).
        return EPS0 * (
            eps[..., i, 0, None] * unit_psi[0]
            + eps[..., i, 1, None] * unit_psi[1]
            + eps[..., i, 2, None] * e_z_row
        )

    def _displacement_from_p(i: int) -> np.ndarray:
        # D_i / P: the direct P_i and the part through E_z's P_z term.
        return unit_p[i] + EPS0 * eps[..., i, 2, None] * e_z_from_p_z * unit_p[2]

    mu_omega = omega * _VACUUM_PERMEABILITY
    k_matrix = np.stack(
        [
            k_x * e_z_row + mu_omega * unit_psi[3],
            k_y * e_z_row - mu_omega * unit_psi[2],
            k_x * h_z_row - omega * _displacement_row(1),
            k_y * h_z_row + omega * _displacement_row(0),
        ],
        axis=-2,
    )
    c_matrix = np.stack(
        [
            k_x * e_z_from_p_z * unit_p[2],
            k_y * e_z_from_p_z * unit_p[2],
            -omega * _displacement_from_p(1),
            omega * _displacement_from_p(0),
        ],
        axis=-2,
    )
    return k_matrix, c_matrix
