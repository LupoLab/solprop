# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Berreman system of a crystal sample and its forward branches (SEP 8 4.2-4.4).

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
derivative and fix the longitudinal fields::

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

- :func:`forward_branches` solves the eigenproblem of ``K`` and returns the two
  forward roots with their equal-flux fields, :class:`ForwardBranches`, which also
  records the ``omega`` and ``q`` of each sample.
- :func:`masked_branches` decides the sample mask of SEP 8 section 4.5 (conditions 2
  and 3) per sample instead of refusing, and returns, as :class:`MaskedBranches`, the
  branches on the mask, zeros off it, and the reason of each sample
  (:data:`BRANCH_ADMITTED`, :data:`BRANCH_EVANESCENT`, :data:`BRANCH_BELOW_CUTOFF`,
  :data:`BRANCH_CROWDED`). Both functions run one core, and the Ritz step below runs
  on the admitted samples only.
- :func:`source_map` is ``omega / (2 eps0 c) F_E^T``, which turns a polarisation
  into the drive of each branch (SEP 8 sections 4.3 and 4.4), at the ``omega`` the
  table records.

The branches and their maps, re-derived from the definitions of SEP 8 sections 4.2 to
4.4 (they agree with the spec):

- *Flux.* The cycle-averaged ``S_z = Re(E_x H_y^* - E_y H_x^*) / 2`` of an
  eigenvector ``v`` is ``w = v^H G v / 4``. ``G K`` is Hermitian, so
  ``(k_m - k_l^*) v_l^H G v_m = 0``: distinct real roots carry no cross flux and a
  complex root no flux at all. ``G`` has two positive and two negative eigenvalues,
  so by Sylvester's law of inertia exactly two real roots carry ``w > 0`` when all
  four are real and distinct, and one when two are complex.
- *Left vectors.* ``(v_j^H G) K = k_j v_j^H G`` for a real root, so the normalised
  left vector of branch ``j`` is ``v_j^H G / (4 w_j)``.
- *Source.* ``G C`` has the rows ``(omega, 0, -omega eps_xz / eps_zz)``,
  ``(0, omega, -omega eps_yz / eps_zz)``, ``(0, 0, k_y / (eps0 eps_zz))`` and
  ``(0, 0, -k_x / (eps0 eps_zz))``. The third entry of ``v_j^H G C`` is ``omega``
  times the conjugate of the ``E_z`` relation with ``P = 0``, so
  ``v_j^H G C = omega e_j^H`` with ``e_j`` the three-component branch field. With
  ``w_j = eps0 c / 2`` (equal flux) and a real ``e_j``, the forward rows of
  ``L_+ C`` are ``omega / (2 eps0 c) e_j^T``.
- *Normalisation in the scaled basis.* With ``psi' = (E_x, E_y, Z0 H_x, Z0 H_y)``,
  ``psi'^T G psi' = 4 Z0 w``, and ``w = eps0 c / 2 = 1 / (2 Z0)`` is
  ``psi'^T G psi' = 2``.
- *Scalar limit.* In an isotropic medium of index ``n`` at ``q = 0`` the flux of a
  field ``e`` is ``n eps0 c |e|^2 / 2``, so ``|e|^2 = 1 / n``, and a polarisation
  ``P`` along ``e`` drives ``E = e a`` at ``omega P / (2 eps0 c n)``: the scalar
  equation of SEP 8 section 4.3.

How the branches are computed. The eigensolver classifies the four roots: the forward
pair by positive flux, and the refusals (evanescence, separation) read its roots. The
branch vectors and roots themselves come from a Rayleigh-Ritz step in the forward
invariant subspace, so that nothing depends on how close the two forward roots are:

1. *The forward subspace.* With ``b_0`` and ``b_1`` the backward roots,
   ``M = (K - b_0) (K - b_1)`` annihilates the backward eigenvectors and maps a forward
   one ``v_j`` to ``(k_j - b_0)(k_j - b_1) v_j``, so the range of ``M`` is the forward
   invariant subspace. It is real, as ``M`` is, and its orthonormal basis ``U`` is
   the two leading left singular vectors of ``M``, which uses neither forward
   eigenvector. Conditioning: rounding perturbs ``M`` by a few ``eps ||K||^2``
   (with the backward roots' own errors of that order), and the two nonzero singular
   values are of order ``|k_j - b_0| |k_j - b_1|``, bounded below through the
   separation rule; the subspace moves by the ratio (Wedin's theorem), whatever the
   distance between the forward roots.
2. *Flux-orthonormal basis.* ``G`` is positive definite on the forward subspace (two
   forward waves of one ``q`` carry no cross flux, and at a double root every
   combination is a forward wave), so the 2 x 2 Gram matrix ``U^T G U`` has a
   Cholesky factor ``L L^T``, and ``Q = U L^-T`` has ``Q^T G Q = 1``.
3. *Ritz pairs.* ``G K`` is symmetric, and so is ``H = Q^T G K Q``. ``K Q = Q H``
   on an invariant subspace, so the eigenpairs ``(k, z)`` of ``H`` (``eigh``) give
   ``K (Q z) = k (Q z)``: the Ritz values are the two forward roots and the Ritz
   vectors ``Q z`` the branches, flux-orthonormal (``z`` orthogonal) at every gap,
   zero included, where they are one basis of the common subspace.
"""

from dataclasses import dataclass
from typing import Final, NamedTuple

import numpy as np
from jaxtyping import Bool, Float, UInt8

from solprop._validation import finite, positive, real_finite
from solprop.constants import EPS0, C
from solprop.exceptions import CrystalError

__all__ = [
    "BRANCH_ADMITTED",
    "BRANCH_BELOW_CUTOFF",
    "BRANCH_CROWDED",
    "BRANCH_EVANESCENT",
    "FLUX_FORM",
    "REAL_ROOT_TOLERANCE",
    "ForwardBranches",
    "MaskedBranches",
    "berreman_matrices",
    "forward_branches",
    "masked_branches",
    "source_map",
]

_VACUUM_PERMEABILITY = 1.0 / (EPS0 * C**2)
"""``mu0`` in H/m, derived from ``EPS0`` and ``C`` rather than taken as ``MU0``.

The rounded CODATA values in :mod:`solprop.constants` give ``MU0 EPS0 C^2 - 1`` of
about 1.2e-12, thousands of machine epsilons. The crystal physics uses one consistent
set, so that identities such as ``mu0 eps0 c^2 = 1`` (the isotropic dispersion
relation, the vacuum impedance ``1 / (eps0 c)``) hold to rounding.
"""

_VACUUM_IMPEDANCE = 1.0 / (EPS0 * C)
"""``Z0`` in ohm, from the same ``EPS0`` and ``C`` as ``_VACUUM_PERMEABILITY``."""

_IMPEDANCE_SCALE = np.array([1.0, 1.0, _VACUUM_IMPEDANCE, _VACUUM_IMPEDANCE])
"""Turns ``psi`` into ``(E_x, E_y, Z0 H_x, Z0 H_y)``, every entry in V/m."""

REAL_ROOT_TOLERANCE = 1e-9
"""Relative to ``omega / c``: a root whose imaginary part is below it counts as real.

SEP 8 does not state this value; it is the implementation's own. After the
impedance scaling the entries of ``K`` are of order ``omega / c``, and away from cutoff
its computed roots are within a few ``eps`` of that scale. Near cutoff, where a forward
and a backward root meet, they are not: two equal roots came back 1.1e-10 ``omega / c``
apart at 1e-13 below an isotropic cutoff. Such samples are refused by the separation
margin, which is what guards this tolerance.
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
        The ``x`` component of ``q`` in rad/m, shape (...), real and finite.
    k_y : numpy.ndarray
        The ``y`` component of ``q`` in rad/m, shape (...), real and finite.

    Returns
    -------
    K : numpy.ndarray
        Shape (..., 4, 4), real, the leading shape that of all four arguments
        broadcast together. Its blocks are in 1/m (``E`` from ``E``, ``H`` from
        ``H``), ohm/m (``E`` from ``H``) and S/m (``H`` from ``E``).
    C : numpy.ndarray
        Shape (..., 4, 3), real: the ``E`` rows in 1/F, the ``H`` rows in rad/s.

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
    permittivity = real_finite(permittivity, "permittivity", CrystalError)
    if permittivity.ndim < 2 or permittivity.shape[-2:] != (3, 3):
        msg = f"permittivity must have shape (..., 3, 3), got {permittivity.shape}"
        raise CrystalError(msg)
    omega = real_finite(omega, "omega", CrystalError)
    if not np.all(omega > 0.0):
        msg = f"omega must be positive, got {omega!r}"
        raise CrystalError(msg)
    k_x = real_finite(k_x, "k_x", CrystalError)
    k_y = real_finite(k_y, "k_y", CrystalError)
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


@dataclass(frozen=True, eq=False)
class ForwardBranches:
    """The two forward branches of each sample, with their equal-flux fields.

    Column ``j`` of `electric` is the field map's ``e_j`` and of `magnetic` its
    ``h_j``: a forward wave of amplitude ``a_j`` (V/m) on branch ``j`` has the fields
    ``E = e_j a_j`` and ``H = h_j a_j`` and carries the axial flux
    ``eps0 c |a_j|^2 / 2``, as a vacuum plane wave of field ``a_j`` would (SEP 8
    section 4.4). Branch 0 is the slow one, ``k_z[..., 0] >= k_z[..., 1]``. The
    sign of each column is the eigensolver's; no gauge is applied. The table records
    the frequency and transverse wavevector of each sample, so that its maps are
    read where they were solved. The arrays are read-only. Two tables compare by
    identity and hash by it, as arrays have no single truth value to compare by.

    Attributes
    ----------
    k_z : numpy.ndarray
        The forward roots ``k_{z,j}`` in rad/m, shape (..., 2), real.
    electric : numpy.ndarray
        The field map ``F_E = [e_0 e_1]``, dimensionless, shape (..., 3, 2), real,
        with ``(e_j x h_j)_z / 2 = eps0 c / 2``.
    magnetic : numpy.ndarray
        ``h_j = k_j x e_j / (omega mu0)`` with ``k_j = (k_x, k_y, k_{z,j})``, in S,
        shape (..., 3, 2), real.
    omega : numpy.ndarray
        The angular frequency each sample was solved at, in rad/s, shape (...),
        real, finite and positive.
    k_x : numpy.ndarray
        The ``x`` component of each sample's ``q`` in rad/m (optics convention), shape
        (...), real and finite.
    k_y : numpy.ndarray
        The ``y`` component of each sample's ``q`` in rad/m, shape (...), real and
        finite.

    Examples
    --------
    A table is what :func:`forward_branches` returns; here two samples of a
    uniaxial crystal at normal incidence, its axis along the laboratory ``x``:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import forward_branches
    >>> omega = np.full(2, 2 * np.pi * C / 1e-6)
    >>> table = forward_branches(
    ...     np.diag([1.6**2, 1.5**2, 1.5**2]), omega, np.zeros(2), np.zeros(2),
    ...     separation_margin=1e-3,
    ... )
    >>> table.k_z.shape, table.electric.shape, table.magnetic.shape
    ((2, 2), (2, 3, 2), (2, 3, 2))
    >>> table.omega.shape, table.k_x.shape, table.k_y.shape
    ((2,), (2,), (2,))
    >>> np.round(table.k_z[0] / (omega[0] / C), 6)  # slow (n = 1.6) first
    array([1.6, 1.5])
    >>> table == table, hash(table) == hash(table)
    (True, True)
    """

    k_z: Float[np.ndarray, "... 2"]
    electric: Float[np.ndarray, "... 3 2"]
    magnetic: Float[np.ndarray, "... 3 2"]
    omega: Float[np.ndarray, "..."]
    k_x: Float[np.ndarray, "..."]
    k_y: Float[np.ndarray, "..."]


def forward_branches(
    permittivity: Float[np.ndarray, "... 3 3"],
    omega: Float[np.ndarray, "..."],
    k_x: Float[np.ndarray, "..."],
    k_y: Float[np.ndarray, "..."],
    *,
    separation_margin: float,
) -> ForwardBranches:
    """Return the two forward branches of each sample, equal-flux normalised.

    At each sample the four eigenvalues of the Berreman matrix ``K`` are the axial
    wavenumbers. The two forward ones are those whose eigenvectors carry positive
    axial flux, never chosen by the sign of ``k_z`` (SEP 8 sections 4.2 and 6.1).
    The branches are the Ritz pairs of ``K`` in its forward invariant subspace (the
    module docstring): real, orthogonal in the flux form and scaled to the flux
    ``eps0 c / 2``; ``e_z`` and ``h_z`` follow from the longitudinal relations.
    Where the two forward roots coincide (an isotropic medium, a wave normal along an
    optic axis) the pair is one such basis of their common subspace. All arguments
    broadcast over their leading axes.

    Parameters
    ----------
    permittivity : numpy.ndarray
        The relative permittivity tensor in the laboratory frame, dimensionless,
        shape (..., 3, 3): real, finite, exactly symmetric (as
        :meth:`~solprop.crystal.medium.CrystalMedium.permittivity_lab` returns it) and
        positive definite.
    omega : numpy.ndarray
        The angular frequency in rad/s, shape (...), finite and positive.
    k_x : numpy.ndarray
        The ``x`` component of ``q`` in rad/m (optics convention), shape (...), real
        and finite.
    k_y : numpy.ndarray
        The ``y`` component of ``q`` in rad/m, shape (...), real and finite.
    separation_margin : float
        The least admitted distance, in units of ``omega / c``, between the smaller
        forward root and the larger backward root; finite and positive. SEP 8 gives
        it no value yet (its Appendix E), so the caller states it.

    Returns
    -------
    ForwardBranches
        The roots and fields, with the leading shape of all four arguments
        broadcast together, and `omega`, `k_x` and `k_y` broadcast to it.

    Raises
    ------
    CrystalError
        As :func:`berreman_matrices`; if `permittivity` is not exactly symmetric or
        not positive definite, or `separation_margin` is not finite and positive;
        and, naming the first such sample's ``omega``, ``k_x`` and ``k_y``, if a
        forward root is evanescent or the forward and backward roots are closer than
        `separation_margin` times ``omega / c``.

    Examples
    --------
    In an isotropic medium of index 1.5 at normal incidence both forward roots are
    ``1.5 omega / c``, and equal flux gives every branch field ``|e|^2 = 1 / n``.

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import forward_branches
    >>> omega = np.array(2 * np.pi * C / 1e-6)
    >>> branches = forward_branches(
    ...     1.5**2 * np.eye(3), omega, np.array(0.0), np.array(0.0),
    ...     separation_margin=1e-3,
    ... )
    >>> [f"{root:.6f}" for root in branches.k_z / (omega / C)]
    ['1.500000', '1.500000']
    >>> [f"{size:.6f}" for size in np.sum(branches.electric**2, axis=0)]
    ['0.666667', '0.666667']
    """
    margin = positive(separation_margin, "separation_margin", CrystalError)
    roots = _classified_roots(permittivity, omega, k_x, k_y)
    if np.any(roots.evanescent):
        _, sample = _first_sample(roots.evanescent, roots.omega, roots.k_x, roots.k_y)
        msg = f"a forward root must be propagating, got an evanescent one {sample}"
        raise CrystalError(msg)
    crowded = roots.separation < margin
    if np.any(crowded):
        first, sample = _first_sample(crowded, roots.omega, roots.k_x, roots.k_y)
        msg = (
            "the forward and backward roots must be separated by at least "
            f"separation_margin = {margin!r} times omega / c, got "
            f"{float(roots.separation[first])!r} times omega / c {sample}"
        )
        raise CrystalError(msg)
    k_z, electric, magnetic = _ritz_branches(roots, np.ones_like(crowded))
    return _read_only_table(roots.batch, k_z, electric, magnetic, roots.solved_at)


BRANCH_ADMITTED: Final = 0
"""Reason code of a sample on the mask (SEP 8 section 4.5)."""

BRANCH_EVANESCENT: Final = 1
"""Reason code of a sample with an evanescent forward root (section 4.5, condition 2).

The two leading roots by flux are not both real with positive flux (section 6.1,
rule 1).
"""

BRANCH_BELOW_CUTOFF: Final = 2
"""Reason code of a sample with a forward root at or below the cutoff fraction.

Condition 2 of SEP 8 section 4.5: the smaller forward root is at most the cutoff
fraction times ``omega / c``. The roots compared are the eigenvalues of ``K`` from the
general eigensolver, not the Ritz values returned as ``k_z``, which differ from them by
rounding. A forward-flux root whose eigenvalue is at most zero is below every cutoff
fraction.
"""

BRANCH_CROWDED: Final = 3
"""Reason code of a sample whose forward and backward roots are not separated.

Condition 3 of SEP 8 section 4.5: the signed separation, the smallest forward-flux
root minus the largest backward-flux root in units of ``omega / c``, is below the
separation margin.
"""


@dataclass(frozen=True, eq=False)
class MaskedBranches:
    """The forward branches on the sample mask, and why each other sample is off it.

    The mask ``M`` of SEP 8 section 4.5, conditions 2 and 3: a sample is on it when
    both forward roots are propagating, the smaller (as an eigenvalue of ``K``) is
    above the cutoff fraction and the forward and backward pairs are separated by the
    margin. Off the mask the table's roots and fields are exactly zero (``F_E = 0``:
    no field is synthesised and no source is projected there), while its ``omega``,
    ``k_x`` and ``k_y`` are the inputs at every sample. The arrays are read-only. Two
    instances compare and hash by identity, as :class:`ForwardBranches` does.

    Attributes
    ----------
    admitted : numpy.ndarray
        Whether each sample is on the mask, bool, shape (...).
    reason : numpy.ndarray
        The first condition each sample fails, as ``uint8``, shape (...): one of
        :data:`BRANCH_ADMITTED`, :data:`BRANCH_EVANESCENT`,
        :data:`BRANCH_BELOW_CUTOFF` and :data:`BRANCH_CROWDED`, in that order of
        precedence.
    branches : ForwardBranches
        The branches of the admitted samples, as :func:`forward_branches` returns
        them, and zero roots and fields at every other sample.

    Examples
    --------
    An isotropic medium of index 1.5 at normal incidence and beyond its cutoff:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import masked_branches
    >>> omega = np.full(2, 2 * np.pi * C / 1e-6)
    >>> masked = masked_branches(
    ...     1.5**2 * np.eye(3), omega, np.array([0.0, 1.6]) * omega / C, np.zeros(2),
    ...     separation_margin=1e-3, cutoff_fraction=0.01,
    ... )
    >>> masked.admitted, masked.reason
    (array([ True, False]), array([0, 1], dtype=uint8))
    >>> masked.branches.k_z[1], masked.branches.electric[1].any()
    (array([0., 0.]), np.False_)
    """

    admitted: Bool[np.ndarray, "..."]
    reason: UInt8[np.ndarray, "..."]
    branches: ForwardBranches


def masked_branches(
    permittivity: Float[np.ndarray, "... 3 3"],
    omega: Float[np.ndarray, "..."],
    k_x: Float[np.ndarray, "..."],
    k_y: Float[np.ndarray, "..."],
    *,
    separation_margin: float,
    cutoff_fraction: float,
) -> MaskedBranches:
    """Return the forward branches on the sample mask, and a reason for every sample.

    The mask conditions 2 and 3 of SEP 8 section 4.5, decided per sample. In order of
    precedence a sample is :data:`BRANCH_EVANESCENT` if its two leading roots by flux
    are not both real with positive flux (section 6.1, rule 1);
    :data:`BRANCH_BELOW_CUTOFF` if its smaller forward root is at most
    `cutoff_fraction` times ``omega / c``; :data:`BRANCH_CROWDED` if its signed
    separation (the smallest forward-flux root minus the largest backward-flux root,
    in units of ``omega / c``) is below `separation_margin`; and admitted otherwise.
    The roots these conditions compare are the eigenvalues of ``K`` from the general
    eigensolver, not the Ritz values returned as ``k_z``; the two differ by rounding,
    so an admitted sample can return a ``k_z`` at or just below `cutoff_fraction`
    times ``omega / c``. A forward-flux root whose eigenvalue is at most zero is
    therefore off the mask at every cutoff fraction, though :func:`forward_branches`,
    which has no cutoff, admits it.
    An admitted sample's branches are those :func:`forward_branches` returns for it;
    the other samples' are zero. No sample raises. All arguments broadcast over their
    leading axes.

    Parameters
    ----------
    permittivity : numpy.ndarray
        The relative permittivity tensor in the laboratory frame, dimensionless,
        shape (..., 3, 3): real, finite, exactly symmetric and positive definite, as
        for :func:`forward_branches`.
    omega : numpy.ndarray
        The angular frequency in rad/s, shape (...), finite and positive.
    k_x : numpy.ndarray
        The ``x`` component of ``q`` in rad/m (optics convention), shape (...), real
        and finite.
    k_y : numpy.ndarray
        The ``y`` component of ``q`` in rad/m, shape (...), real and finite.
    separation_margin : float
        The least admitted signed separation, in units of ``omega / c``; finite and
        positive. SEP 8 gives it no value yet (its Appendix E), so the caller states
        it.
    cutoff_fraction : float
        A sample whose smaller forward root (the eigenvalue of ``K``, not the
        returned Ritz value) is at most this fraction of ``omega / c`` is off the
        mask; finite and non-negative. SEP 8 gives it no value yet (its Appendix E),
        so the caller states it.

    Returns
    -------
    MaskedBranches
        The mask, the reasons and the branches, with the leading shape of all four
        arguments broadcast together.

    Raises
    ------
    CrystalError
        For the whole call, never for one sample: as :func:`forward_branches` for
        malformed arguments, an asymmetric or indefinite permittivity or a separation
        margin that is not finite and positive, and if `cutoff_fraction` is not finite
        and non-negative.

    Examples
    --------
    An isotropic medium of index 1.5, its roots ``+-0.05 omega / c`` near cutoff: off
    the mask below a cutoff fraction of 0.1, and crowded at a margin of 0.2.

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import BRANCH_BELOW_CUTOFF, masked_branches
    >>> omega = np.array(2 * np.pi * C / 1e-6)
    >>> k_x = np.asarray(np.sqrt(1.5**2 - 0.05**2) * omega / C)
    >>> def reason(cutoff, margin):
    ...     return masked_branches(
    ...         1.5**2 * np.eye(3), omega, k_x, np.array(0.0),
    ...         separation_margin=margin, cutoff_fraction=cutoff,
    ...     ).reason
    >>> int(reason(0.1, 0.05)) == BRANCH_BELOW_CUTOFF
    True
    >>> [int(reason(0.01, margin)) for margin in (0.2, 0.05)]
    [3, 0]
    """
    margin = positive(separation_margin, "separation_margin", CrystalError)
    cutoff = finite(cutoff_fraction, "cutoff_fraction", CrystalError)
    if cutoff < 0.0:
        msg = (
            f"cutoff_fraction must be finite and non-negative, got {cutoff_fraction!r}"
        )
        raise CrystalError(msg)
    roots = _classified_roots(permittivity, omega, k_x, k_y)
    smaller = np.min(roots.forward_roots, axis=-1) / (roots.omega / C)
    # Assigned from the last condition to the first, so that the first one a sample
    # fails is the one it keeps.
    reason = np.full(roots.separation.shape, BRANCH_ADMITTED, dtype=np.uint8)
    reason[roots.separation < margin] = BRANCH_CROWDED
    reason[smaller <= cutoff] = BRANCH_BELOW_CUTOFF
    reason[roots.evanescent] = BRANCH_EVANESCENT
    admitted = reason == BRANCH_ADMITTED

    count = reason.shape[0]
    k_z = np.zeros((count, 2))
    electric, magnetic = np.zeros((count, 3, 2)), np.zeros((count, 3, 2))
    k_z[admitted], electric[admitted], magnetic[admitted] = _ritz_branches(
        roots, admitted
    )
    table = _read_only_table(roots.batch, k_z, electric, magnetic, roots.solved_at)
    # Read-only before the reshape, so that the views and their bases both are.
    for array in (admitted, reason):
        array.setflags(write=False)
    return MaskedBranches(
        admitted=admitted.reshape(roots.batch),
        reason=reason.reshape(roots.batch),
        branches=table,
    )


def source_map(branches: ForwardBranches) -> Float[np.ndarray, "... 2 3"]:
    """Return the source map ``omega / (2 eps0 c) F_E^T`` of each sample.

    With the equal-flux branches the forward amplitudes obey
    ``d a / dz = i k_z a + i S P`` in the optics convention, where ``S`` is this
    matrix and ``P`` the nonlinear polarisation spectrum (SEP 8 section 4.4). It
    equals the forward rows of ``L_+ C``, the Berreman source projected on the
    forward branches. ``omega`` is the one each sample was solved at, as the table
    records it, so the map cannot be read at another frequency.

    Parameters
    ----------
    branches : ForwardBranches
        The forward branches, as :func:`forward_branches` returns them.

    Returns
    -------
    numpy.ndarray
        ``S``, shape (..., 2, 3), real, in 1/F (rad/s over ``eps0 c`` in F/s), so
        that ``S P`` with ``P`` in C/m^2 is in V/m^2.

    Raises
    ------
    CrystalError
        If the table's ``omega`` is complex, not finite, not positive or not of its
        leading shape, as a table built by hand can be.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.crystal import forward_branches, source_map
    >>> omega = np.array(2 * np.pi * C / 1e-6)
    >>> branches = forward_branches(
    ...     1.5**2 * np.eye(3), omega, np.array(0.0), np.array(0.0),
    ...     separation_margin=1e-3,
    ... )
    >>> source_map(branches).shape
    (2, 3)
    """
    omega = real_finite(
        branches.omega,
        "branches.omega",
        CrystalError,
        expected=np.shape(branches.k_z)[:-1],
    )
    non_positive = ~(omega > 0.0)
    if np.any(non_positive):
        flat = int(np.flatnonzero(non_positive)[0])
        index = tuple(int(i) for i in np.unravel_index(flat, omega.shape))
        msg = (
            f"branches.omega must be positive, got {float(omega.flat[flat])!r} rad/s "
            f"at sample {index}"
        )
        raise CrystalError(msg)
    prefactor = omega / (2.0 * EPS0 * C)
    return prefactor[..., None, None] * np.swapaxes(branches.electric, -1, -2)


class _ClassifiedRoots(NamedTuple):
    """The eigenproblem of every sample, flat, with its forward and backward roots.

    ``solved_at`` holds ``omega``, ``k_x`` and ``k_y`` broadcast to ``batch``;
    ``omega``, ``k_x`` and ``k_y`` are their flat views, shape (n,).
    """

    batch: tuple[int, ...]
    solved_at: tuple[np.ndarray, np.ndarray, np.ndarray]
    omega: np.ndarray
    k_x: np.ndarray
    k_y: np.ndarray
    eps: np.ndarray
    """The permittivity, (n, 3, 3)."""
    scaled: np.ndarray
    """``K`` with ``Z0 H`` in place of ``H``, (n, 4, 4)."""
    evanescent: np.ndarray
    """Whether a forward root is evanescent, (n,)."""
    forward_roots: np.ndarray
    """The real parts of the two leading roots by flux, (n, 2), in rad/m."""
    backward_roots: np.ndarray
    """The real parts of the other two, (n, 2), in rad/m."""
    separation: np.ndarray
    """Smallest forward minus largest backward root over ``omega / c``, (n,)."""


def _classified_roots(
    permittivity: np.ndarray, omega: np.ndarray, k_x: np.ndarray, k_y: np.ndarray
) -> _ClassifiedRoots:
    """Validate the arguments, solve every sample's eigenproblem and rank its roots.

    The whole-call refusals of :func:`forward_branches` other than the margin's; no
    sample is refused here. Rule 1 of SEP 8 section 6.1: the roots are ranked by
    flux, the real ones first, and the two leading are the forward pair.
    """
    k_matrix, _ = berreman_matrices(permittivity, omega, k_x, k_y)
    # The flux arguments rest on G K being Hermitian, which needs eps symmetric.
    eps_input = np.asarray(permittivity, dtype=np.float64)
    asymmetry = float(
        np.max(np.abs(eps_input - np.swapaxes(eps_input, -1, -2)), initial=0.0)
    )
    if asymmetry != 0.0:
        msg = (
            "permittivity must be exactly symmetric (as CrystalMedium.permittivity_lab "
            f"returns it), got a largest |eps - eps^T| of {asymmetry!r}"
        )
        raise CrystalError(msg)
    # A transparent crystal; otherwise the flux arguments fail and a sample would be
    # misreported as evanescent.
    smallest = float(np.min(np.linalg.eigvalsh(eps_input), initial=np.inf))
    if smallest <= 0.0:
        msg = (
            "permittivity must be positive definite, got a smallest eigenvalue of "
            f"{smallest!r}"
        )
        raise CrystalError(msg)

    batch = k_matrix.shape[:-2]
    eps = np.broadcast_to(eps_input, (*batch, 3, 3)).reshape(-1, 3, 3)
    # The table records the samples' coordinates as given, broadcast, in copies of
    # their own so that the caller's arrays can change without changing the table.
    # Nothing below writes to them or to their flat views.
    omega_at, k_x_at, k_y_at = (
        np.array(np.broadcast_to(np.asarray(value, dtype=np.float64), batch))
        for value in (omega, k_x, k_y)
    )
    omega, k_x, k_y = (value.reshape(-1) for value in (omega_at, k_x_at, k_y_at))
    k_0 = omega / C
    # Rule 2 of SEP 8 section 6.1: with Z0 H in place of H every entry of K is of
    # order omega / c, so the eigensolver's balancing and error are on one scale.
    scaled = (
        k_matrix.reshape(-1, 4, 4)
        * _IMPEDANCE_SCALE[:, None]
        / _IMPEDANCE_SCALE[None, :]
    )
    roots, vectors = np.linalg.eig(scaled)

    # Rule 1: rank by flux, the real roots first; the two leading must both be real
    # with positive flux, otherwise a forward root is evanescent.
    flux = _flux_products(np.conj(vectors), vectors)
    real = np.abs(roots.imag) <= REAL_ROOT_TOLERANCE * k_0[:, None]
    ranking = np.argsort(np.where(real, -flux, np.inf), axis=-1)
    forward, backward = ranking[:, :2], ranking[:, 2:]
    propagating = np.take_along_axis(real & (flux > 0.0), forward, axis=-1)
    forward_roots = np.take_along_axis(roots.real, forward, axis=-1)
    backward_roots = np.take_along_axis(roots.real, backward, axis=-1)
    separation = (
        np.min(forward_roots, axis=-1) - np.max(backward_roots, axis=-1)
    ) / k_0
    return _ClassifiedRoots(
        batch=batch,
        solved_at=(omega_at, k_x_at, k_y_at),
        omega=omega,
        k_x=k_x,
        k_y=k_y,
        eps=eps,
        scaled=scaled,
        evanescent=~np.all(propagating, axis=-1),
        forward_roots=forward_roots,
        backward_roots=backward_roots,
        separation=separation,
    )


def _ritz_branches(
    roots: _ClassifiedRoots, selected: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``k_z`` (m, 2), ``e`` and ``h`` (m, 3, 2) of the `selected` samples.

    `selected` is a flat boolean mask of the samples, each with propagating and
    separated roots; the Ritz step of the module docstring runs on them alone.
    """
    scaled = roots.scaled[selected]
    omega, k_x, k_y = roots.omega[selected], roots.k_x[selected], roots.k_y[selected]
    subspace = _forward_subspace(scaled, roots.backward_roots[selected])
    try:
        k_z, branch_vectors = _ritz_pairs(scaled, subspace)
    except np.linalg.LinAlgError as error:
        # The forward subspace of separated, propagating roots carries positive flux,
        # so its flux Gram matrix is positive definite and the Cholesky step cannot
        # fail on a sample that passed the checks; if it does, the sample is named
        # here rather than left to NumPy's error. The least definite is named.
        gram = np.swapaxes(subspace, -1, -2) @ FLUX_FORM @ subspace
        smallest = np.linalg.eigvalsh(0.5 * (gram + np.swapaxes(gram, -1, -2)))[:, 0]
        first, sample = _first_sample(smallest == np.min(smallest), omega, k_x, k_y)
        msg = (
            "the flux Gram matrix of the forward subspace must be positive definite, "
            f"got a smallest eigenvalue of {float(smallest[first])!r} {sample}"
        )
        raise CrystalError(msg) from error
    electric, magnetic = _branch_fields(
        branch_vectors, roots.eps[selected], omega, k_x, k_y
    )
    return k_z, electric, magnetic


def _read_only_table(
    batch: tuple[int, ...],
    k_z: np.ndarray,
    electric: np.ndarray,
    magnetic: np.ndarray,
    solved_at: tuple[np.ndarray, ...],
) -> ForwardBranches:
    """Return the flat solver results, shaped to `batch`, as a read-only table.

    `solved_at` holds ``omega``, ``k_x`` and ``k_y``, already of shape `batch`.
    """
    k_z = k_z.reshape(*batch, 2)
    electric = electric.reshape(*batch, 3, 2)
    magnetic = magnetic.reshape(*batch, 3, 2)
    for array in (k_z, electric, magnetic, *solved_at):
        array.setflags(write=False)
    omega, k_x, k_y = solved_at
    return ForwardBranches(
        k_z=k_z, electric=electric, magnetic=magnetic, omega=omega, k_x=k_x, k_y=k_y
    )


def _flux_products(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return ``left_m^T G right_m`` for each column ``m``, real part."""
    return np.einsum("...im,ij,...jm->...m", left, FLUX_FORM, right).real


def _branch_fields(
    vectors: np.ndarray,
    eps: np.ndarray,
    omega: np.ndarray,
    k_x: np.ndarray,
    k_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``e`` and ``h`` (shape (n, 3, 2), ``h`` in S) of scaled branch vectors.

    `vectors` holds ``(E_x, E_y, Z0 H_x, Z0 H_y)`` per column, shape (n, 4, 2); the
    other arguments are flat, shape (n,). The longitudinal components come from the
    linear ``E_z`` and ``H_z`` relations of SEP 8 section 4.2, with ``P = 0``.
    """
    e_x, e_y = vectors[:, 0], vectors[:, 1]
    h_x = vectors[:, 2] / _VACUUM_IMPEDANCE
    h_y = vectors[:, 3] / _VACUUM_IMPEDANCE
    omega, k_x, k_y = omega[:, None], k_x[:, None], k_y[:, None]
    eps_zz = eps[:, 2, 2, None]
    e_z = -(eps[:, 2, 0, None] * e_x + eps[:, 2, 1, None] * e_y) / eps_zz - (
        k_x * h_y - k_y * h_x
    ) / (omega * EPS0 * eps_zz)
    h_z = (k_x * e_y - k_y * e_x) / (omega * _VACUUM_PERMEABILITY)
    return np.stack([e_x, e_y, e_z], axis=-2), np.stack([h_x, h_y, h_z], axis=-2)


def _forward_subspace(scaled: np.ndarray, backward_roots: np.ndarray) -> np.ndarray:
    """Return an orthonormal real basis (n, 4, 2) of the forward invariant subspace.

    The range of ``(K - b_0)(K - b_1)``, with ``b`` the backward roots (module
    docstring, step 1).
    """
    identity = np.eye(4)
    annihilator = (scaled - backward_roots[:, 0, None, None] * identity) @ (
        scaled - backward_roots[:, 1, None, None] * identity
    )
    left, _, _ = np.linalg.svd(annihilator)
    return left[:, :, :2]


def _ritz_pairs(scaled: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the Ritz values (n, 2) and equal-flux vectors (n, 4, 2), slow first.

    Steps 2 and 3 of the module docstring, in the scaled basis, where ``G K`` is
    symmetric too and equal flux is ``psi'^T G psi' = 2``.
    """
    transpose = np.swapaxes(basis, -1, -2)
    gram = transpose @ FLUX_FORM @ basis
    lower = np.linalg.cholesky(0.5 * (gram + np.swapaxes(gram, -1, -2)))
    orthonormal = np.swapaxes(np.linalg.solve(lower, transpose), -1, -2)
    projected = np.swapaxes(orthonormal, -1, -2) @ FLUX_FORM @ scaled @ orthonormal
    values, rotation = np.linalg.eigh(
        0.5 * (projected + np.swapaxes(projected, -1, -2))
    )
    # eigh sorts ascending; the slow branch (larger k_z) goes first.
    return values[:, ::-1], np.sqrt(2.0) * (orthonormal @ rotation)[:, :, ::-1]


def _first_sample(
    flagged: np.ndarray, omega: np.ndarray, k_x: np.ndarray, k_y: np.ndarray
) -> tuple[int, str]:
    """Return the first flagged sample's flat index and words naming it."""
    first = int(np.flatnonzero(flagged)[0])
    return first, (
        f"at omega={float(omega[first])!r} rad/s, k_x={float(k_x[first])!r} rad/m "
        f"and k_y={float(k_y[first])!r} rad/m"
    )
