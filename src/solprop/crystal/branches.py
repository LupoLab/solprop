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

- :func:`forward_branches` solves the eigenproblem of ``K`` and returns the two
  forward roots with their equal-flux fields, :class:`ForwardBranches`.
- :func:`source_map` is ``omega / (2 eps0 c) F_E^T``, which turns a polarisation
  into the drive of each branch (SEP 8 sections 4.3 and 4.4).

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
"""

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float

from solprop._validation import positive
from solprop.constants import EPS0, C
from solprop.exceptions import CrystalError

__all__ = [
    "FLUX_FORM",
    "ForwardBranches",
    "berreman_matrices",
    "forward_branches",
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

_ROOT_TOLERANCE = 1e-9
"""Relative to ``omega / c``: below it a root's imaginary part, or the difference of
two forward roots, counts as rounding.

After the impedance scaling the entries of ``K`` are of order ``omega / c``, and its
computed roots are within a few ``eps`` of that scale times the eigenvector matrix's
condition number, which stays of order one for a transparent crystal. 1e-9 lies far
above that and far below any birefringence or distance from cutoff the model admits.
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


@dataclass(frozen=True)
class ForwardBranches:
    """The two forward branches of each sample, with their equal-flux fields.

    Column ``j`` of `electric` is the field map's ``e_j`` and of `magnetic` its
    ``h_j``: a forward wave of amplitude ``a_j`` (V/m) on branch ``j`` has the fields
    ``E = e_j a_j`` and ``H = h_j a_j`` and carries the axial flux
    ``eps0 c |a_j|^2 / 2``, as a vacuum plane wave of field ``a_j`` would (SEP 8
    section 4.4). Branch 0 is the slow one, ``k_z[..., 0] >= k_z[..., 1]``. The
    sign of each column is the eigensolver's; no gauge is applied. The arrays are
    read-only.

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
    """

    k_z: Float[np.ndarray, "... 2"]
    electric: Float[np.ndarray, "... 3 2"]
    magnetic: Float[np.ndarray, "... 3 2"]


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
    Each eigenvector is made real and scaled to the flux ``eps0 c / 2``; ``e_z`` and
    ``h_z`` follow from the longitudinal relations. Where the two forward roots
    coincide (an isotropic medium, a wave normal along an optic axis) the returned
    pair is a real basis of their common subspace, orthogonal in the flux form.
    All arguments broadcast over their leading axes.

    Parameters
    ----------
    permittivity : numpy.ndarray
        The relative permittivity tensor in the laboratory frame, dimensionless,
        shape (..., 3, 3): real, finite, exactly symmetric (as
        :meth:`~solprop.crystal.CrystalMedium.permittivity_lab` returns it) and
        positive definite.
    omega : numpy.ndarray
        The angular frequency in rad/s, shape (...), finite and positive.
    k_x : numpy.ndarray
        The ``x`` component of ``q`` in 1/m (optics convention), shape (...), real
        and finite.
    k_y : numpy.ndarray
        The ``y`` component of ``q`` in 1/m, shape (...), real and finite.
    separation_margin : float
        The least admitted distance, in units of ``omega / c``, between the smaller
        forward root and the larger backward root; finite and positive. SEP 8 gives
        it no value yet (its Appendix E), so the caller states it.

    Returns
    -------
    ForwardBranches
        The roots and fields, with the leading shape of all four arguments
        broadcast together.

    Raises
    ------
    CrystalError
        As :func:`berreman_matrices`; if `permittivity` is not exactly symmetric or
        `separation_margin` is not finite and positive; and, naming the first such
        sample's ``omega``, ``k_x`` and ``k_y``, if a forward root is evanescent or
        the forward and backward roots are closer than `separation_margin` times
        ``omega / c``.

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
    k_matrix, _ = berreman_matrices(permittivity, omega, k_x, k_y)
    # The flux arguments rest on G K being Hermitian, which needs eps symmetric.
    eps_input = np.asarray(permittivity, dtype=np.float64)
    asymmetry = float(np.max(np.abs(eps_input - np.swapaxes(eps_input, -1, -2))))
    if asymmetry != 0.0:
        msg = (
            "permittivity must be exactly symmetric (as CrystalMedium.permittivity_lab "
            f"returns it), got a largest |eps - eps^T| of {asymmetry!r}"
        )
        raise CrystalError(msg)

    batch = k_matrix.shape[:-2]
    eps = np.broadcast_to(eps_input, (*batch, 3, 3)).reshape(-1, 3, 3)
    omega, k_x, k_y = (
        np.broadcast_to(np.asarray(value, dtype=np.float64), batch).reshape(-1)
        for value in (omega, k_x, k_y)
    )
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
    real = np.abs(roots.imag) <= _ROOT_TOLERANCE * k_0[:, None]
    ranking = np.argsort(np.where(real, -flux, np.inf), axis=-1)
    forward, backward = ranking[:, :2], ranking[:, 2:]
    propagating = np.take_along_axis(real & (flux > 0.0), forward, axis=-1)
    evanescent = ~np.all(propagating, axis=-1)
    if np.any(evanescent):
        _, sample = _first_sample(evanescent, omega, k_x, k_y)
        msg = f"a forward root must be propagating, got an evanescent one {sample}"
        raise CrystalError(msg)
    forward_roots = np.take_along_axis(roots.real, forward, axis=-1)
    backward_roots = np.take_along_axis(roots.real, backward, axis=-1)
    separation = (
        np.min(forward_roots, axis=-1) - np.max(backward_roots, axis=-1)
    ) / k_0
    crowded = separation < margin
    if np.any(crowded):
        first, sample = _first_sample(crowded, omega, k_x, k_y)
        msg = (
            "the forward and backward roots must be separated by at least "
            f"separation_margin = {margin!r} times omega / c, got "
            f"{float(separation[first])!r} times omega / c {sample}"
        )
        raise CrystalError(msg)

    # The slow branch first.
    slow_first = np.argsort(-forward_roots, axis=-1)
    forward = np.take_along_axis(forward, slow_first, axis=-1)
    k_z = np.take_along_axis(forward_roots, slow_first, axis=-1)
    branch_vectors = _real_vectors(np.take_along_axis(vectors, forward[:, None], -1))
    coincident = np.abs(k_z[:, 0] - k_z[:, 1]) <= _ROOT_TOLERANCE * k_0
    if np.any(coincident):
        branch_vectors[coincident] = _flux_orthogonal_pair(
            scaled[coincident], np.mean(k_z[coincident], axis=-1)
        )
    # Equal flux, w_j = eps0 c / 2: psi'^T G psi' = 2 in the scaled basis.
    branch_vectors = (
        branch_vectors
        * np.sqrt(2.0 / _flux_products(branch_vectors, branch_vectors))[:, None, :]
    )

    electric, magnetic = _branch_fields(branch_vectors, eps, omega, k_x, k_y)
    electric = electric.reshape(*batch, 3, 2)
    magnetic = magnetic.reshape(*batch, 3, 2)
    k_z = k_z.reshape(*batch, 2)
    for array in (k_z, electric, magnetic):
        array.setflags(write=False)
    return ForwardBranches(k_z=k_z, electric=electric, magnetic=magnetic)


def source_map(
    branches: ForwardBranches, omega: Float[np.ndarray, "..."]
) -> Float[np.ndarray, "... 2 3"]:
    """Return the source map ``omega / (2 eps0 c) F_E^T`` of each sample.

    With the equal-flux branches the forward amplitudes obey
    ``d a / dz = i k_z a + i S P`` in the optics convention, where ``S`` is this
    matrix and ``P`` the nonlinear polarisation spectrum (SEP 8 section 4.4). It
    equals the forward rows of ``L_+ C``, the Berreman source projected on the
    forward branches.

    Parameters
    ----------
    branches : ForwardBranches
        The forward branches, as :func:`forward_branches` returns them.
    omega : numpy.ndarray
        The angular frequency in rad/s at which they were solved, finite and
        positive, broadcasting against the leading shape of `branches`.

    Returns
    -------
    numpy.ndarray
        ``S``, shape (..., 2, 3), real, in 1/F (rad/s over ``eps0 c`` in F/s), so
        that ``S P`` with ``P`` in C/m^2 is in V/m^2.

    Raises
    ------
    CrystalError
        If `omega` is complex, not finite or not positive, or does not broadcast
        against the leading shape of `branches`.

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
    >>> source_map(branches, omega).shape
    (2, 3)
    """
    omega = _real_finite(omega, "omega")
    if not np.all(omega > 0.0):
        msg = f"omega must be positive, got {omega!r}"
        raise CrystalError(msg)
    try:
        np.broadcast_shapes(omega.shape, branches.k_z.shape[:-1])
    except ValueError:
        msg = (
            f"omega must broadcast against the branches' leading shape "
            f"{branches.k_z.shape[:-1]}, got shape {omega.shape}"
        )
        raise CrystalError(msg) from None
    prefactor = omega / (2.0 * EPS0 * C)
    return prefactor[..., None, None] * np.swapaxes(branches.electric, -1, -2)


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


def _real_vectors(vectors: np.ndarray) -> np.ndarray:
    """Return eigenvectors of real roots as real columns, one overall phase removed.

    The phase is that of each column's largest entry, whose modulus is at least
    half the column's norm, so the division is well conditioned.
    """
    largest = np.argmax(np.abs(vectors), axis=-2)[:, None]
    pivot = np.take_along_axis(vectors, largest, axis=-2)
    return np.real(vectors * (np.abs(pivot) / pivot))


def _flux_orthogonal_pair(scaled: np.ndarray, root: np.ndarray) -> np.ndarray:
    """Return a real, flux-orthogonal basis of the forward subspace at a double root.

    The eigensolver's two vectors for coincident roots are any pair in the subspace,
    possibly a complex-conjugate pair whose real parts are parallel. The subspace is
    taken instead as the null space of ``K - k 1`` from the SVD: its two smallest
    singular values are within the coincidence tolerance and the other two of order
    ``omega / c``, so it is well determined. Gram-Schmidt in the flux form then
    makes the pair ``G``-orthogonal; ``G`` is positive definite on the forward
    subspace of a separated sample (the backward pair holds the two negative
    directions of its inertia), so the first vector's flux is positive.
    """
    shifted = scaled - root[:, None, None] * np.eye(4)
    _, _, right = np.linalg.svd(shifted)
    first, second = right[:, 2], right[:, 3]
    overlap = np.einsum("ni,ij,nj->n", first, FLUX_FORM, second) / np.einsum(
        "ni,ij,nj->n", first, FLUX_FORM, first
    )
    second = second - overlap[:, None] * first
    return np.stack([first, second], axis=-1)


def _first_sample(
    flagged: np.ndarray, omega: np.ndarray, k_x: np.ndarray, k_y: np.ndarray
) -> tuple[int, str]:
    """Return the first flagged sample's flat index and words naming it."""
    first = int(np.flatnonzero(flagged)[0])
    return first, (
        f"at omega={float(omega[first])!r} rad/s, k_x={float(k_x[first])!r} 1/m "
        f"and k_y={float(k_y[first])!r} 1/m"
    )
