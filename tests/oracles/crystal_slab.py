# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Solve a weakly nonlinear chi(2) slab from Maxwell's equations in one dimension.

The reference of SEP 8 section 7 (*The slab reference*) against which the forward
route is bounded (Q3). A slab of length L sits between half-spaces of the same linear
crystal, so there is no linear reflection. Fields vary as ``exp(i n q . r_perp)`` in
the transverse plane at harmonic n, and harmonic balance keeps the fundamental and the
second harmonic,

    E(z, t) = 1/2 sum_{n=1,2} [E_n(z) exp(i n q . r_perp - i n omega t) + c.c.],

in the optics convention, SI units, with harmonic n at transverse wavevector n q.

**What it keeps that the route drops.** All four roots at each harmonic are kept,
forward and backward; nothing is projected away. The polarisation is evaluated on
the full field, including the nonlinear part ``-P_z / (eps0 eps_zz)`` of ``E_z``: the
longitudinal feedback of SEP 8 section 4.6. That algebraic relation is implicit in E
and is solved at each z by fixed-point iteration to a relative change below 1e-14.

**The rectified field.** Not included by default. With ``static_permittivity_zz``
given (and q = 0 only), the zero-frequency field ``E_z(0) = -P_z(0) / (eps0
eps_zz(0))`` is added, together with its mixing into the polarisation at every
harmonic. It assumes: an open circuit, ``D_z(0) = 0`` for a plane wave with no
electrodes; no static E_x or E_y (curl E = 0 and nothing static is incident); and
the same d at zero frequency as at optical ones, an idealisation, since a real
crystal's static response has an ionic part. In the section 4.6 case it adds a
phase ``2 eps_zz(2w) / eps_zz(0)`` times that of the 2w route.

**Construction.** Independent of ``solprop.crystal`` and ``solprop.nonlinear``. The
curl equations ``curl E = i omega mu0 H`` and ``curl H = -i omega (eps0 eps E + P)``
are written as ``Z dz u = N u + S P`` for ``u = (E, H)``. The two z rows have no z
derivative; ``np.linalg.solve`` eliminates ``E_z`` and ``H_z`` from them, leaving
``dz psi = i K psi + i C P`` for ``psi = (E_x, E_y, H_x, H_y)``; neither K nor C is
written out by hand. The left vectors are rows of ``inv`` of the full eigenvector
matrix, and the tensor is contracted with an explicit ``einsum`` over a 3x3x3 array.
The unknowns are the four mode amplitudes per harmonic in the interaction picture,
``psi_n = sum_m v_m c_m exp(i k_m z)``. Boundary conditions: the forward amplitudes
at z = 0 (the incident fundamental; no harmonic), and no backward amplitude at z = L.
``scipy.integrate.solve_bvp`` solves the resulting two-point problem.

**Polarisation.** With coefficients ``e_0 = E_0`` (static), ``e_{+-n} = E_n / 2``,
``E_n^* / 2``, the field is ``sum_m e_m exp(-i m omega t)``; products are truncated
to ``|m| <= 2``, and the phasor at harmonic n > 0 is twice the coefficient. Without
a static field this gives ``P_2 = eps0 d E_1 E_1`` and ``P_1 = 2 eps0 d E_1^* E_2``
(``d_ijk`` contracted on its last pair), and ``P_0 = eps0 d E_1 E_1^*`` with the
harmonic's own term. The optional isotropic Kerr term ``eps0 chi3 (E . E) E`` is
balanced the same way.

**Modes.** At each harmonic the roots must be real (no evanescent wave) and the two
forward and the two backward roots distinct; forward and backward are told apart by
the sign of the axial flux, not of k_z. Each mode is ordered slow first (larger
``|k_z|``) and scaled to the flux ``eps0 c / 2`` at unit amplitude (the flux of a
1 V/m plane wave in vacuum), so an amplitude compares with the route's. Its overall
phase makes its largest transverse electric component real and positive.

**The section 4.6 closed forms, re-derived.** q = 0, diagonal eps, x pump
``E_x = A exp(i k_1 z)``, only ``chi_zxx = chi_xzx = chi_xxz = gamma``. At q = 0 the
z component of ``curl H`` vanishes, so ``D_z = 0``. ``P_z(t) = eps0 gamma E_x(t)^2``
has the phasor ``eps0 gamma A^2 / 2`` at 2 omega and the constant
``eps0 gamma |A|^2 / 2``, so ``E_z(2w) = -gamma A^2 / (2 eps_zz(2w))`` and (with the
rectified field) ``E_z(0) = -gamma |A|^2 / (2 eps_zz(0))``. ``P_x(t) = 2 eps0 gamma
E_x E_z`` has the phasor ``eps0 gamma A^* E_z(2w) + 2 eps0 gamma A E_z(0)`` at omega,
that is ``-eps0 gamma^2 |A|^2 A [1 / (2 eps_zz(2w)) + 1 / eps_zz(0)]``. The scalar
equation of SEP 8 section 4.3 turns ``P = eps0 chi |A|^2 A`` into the phase
``omega chi |A|^2 L / (2 c n_x)``, hence
``-omega L gamma^2 |A|^2 / (4 c n_x) [1 / eps_zz(2w) + 2 / eps_zz(0)]``, the
second term only with the rectified field. P_x(2w), P_y and P_z(w) vanish to all
orders here, so no harmonic wave is excited.
"""

import itertools
from dataclasses import dataclass

import numpy as np
from jaxtyping import Complex, Float
from scipy.integrate import solve_bvp

from solprop.constants import EPS0, C

_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
"""The contracted column of each index pair, in the order (xx, yy, zz, yz, xz, xy)."""

_FIXED_POINT_CHANGE = 1e-14
_FIXED_POINT_ITERATIONS = 60
_UNIT_FLUX = 0.5 * EPS0 * C
_MU0 = 1.0 / (EPS0 * C**2)
"""mu0 in H/m, derived from EPS0 and C so that mu0 eps0 c^2 = 1: the tabulated
constants meet it only to about 1.2e-12."""


@dataclass(frozen=True)
class SlabResult:
    """The slab's fields and mode amplitudes on a uniform grid.

    Attributes
    ----------
    z : ndarray
        Positions in m, ``n_z`` from 0 to L.
    electric : ndarray
        Full electric phasors of the two harmonics, V/m, shape ``(2, n_z, 3)``,
        including the nonlinear ``E_z``. Lab frame, transverse phase factored out.
    magnetic : ndarray
        Transverse magnetic phasors ``(H_x, H_y)``, A/m, shape ``(2, n_z, 2)``.
    forward, backward : ndarray
        Interaction-picture mode amplitudes, shape ``(2, n_z, 2)``, slow first: the
        field of mode m is ``c_m v_m exp(i k_m z)``, with flux ``|c_m|^2 eps0 c / 2``.
    forward_flux, backward_flux : ndarray
        Axial flux carried forward and backward by each harmonic, W/m^2, ``(2, n_z)``.
    """

    z: Float[np.ndarray, " n_z"]
    electric: Complex[np.ndarray, "2 n_z 3"]
    magnetic: Complex[np.ndarray, "2 n_z 2"]
    forward: Complex[np.ndarray, "2 n_z 2"]
    backward: Complex[np.ndarray, "2 n_z 2"]
    forward_flux: Float[np.ndarray, "2 n_z"]
    backward_flux: Float[np.ndarray, "2 n_z"]


def _cross_matrix(vector):
    """Return the matrix of ``vector x``."""
    a, b, c = vector
    return np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]], dtype=complex)


@dataclass(frozen=True)
class _Harmonic:
    """The linear algebra of one harmonic: modes, left vectors and elimination."""

    roots: np.ndarray  # (4,) forward slow, forward fast, backward slow, backward fast
    vectors: np.ndarray  # (4, 4) columns v_m
    source: np.ndarray  # (4, 3) inv(V) i C: dc/dz = exp(-i k z) source P
    longitudinal: np.ndarray  # (2, 4) (E_z, H_z) from psi at P = 0
    longitudinal_source: np.ndarray  # (2, 3) (E_z, H_z) from P


def _harmonic(permittivity, omega, k_x, k_y):
    """Build one harmonic's system from the six component equations."""
    # curl -> T + z_hat x dz with T the cross matrix of (i k_x, i k_y, 0), so
    #   z_hat x dz E = i omega mu0 H - T E,
    #   z_hat x dz H = -i omega (eps0 eps E + P) - T H.
    t = _cross_matrix((1j * k_x, 1j * k_y, 0.0))
    z_cross = _cross_matrix((0.0, 0.0, 1.0))
    eye = np.eye(3)
    left = np.block([[z_cross, np.zeros((3, 3))], [np.zeros((3, 3)), z_cross]])
    n_matrix = np.block(
        [[-t, 1j * omega * _MU0 * eye], [-1j * omega * EPS0 * permittivity, -t]]
    )
    s_matrix = np.vstack([np.zeros((3, 3)), -1j * omega * eye])
    transverse, longitudinal = [0, 1, 3, 4], [2, 5]
    # The z rows: 0 = N_lt psi + N_ll l + S_l P, solved for l = (E_z, H_z).
    n_ll = n_matrix[np.ix_(longitudinal, longitudinal)]
    from_psi = -np.linalg.solve(n_ll, n_matrix[np.ix_(longitudinal, transverse)])
    from_p = -np.linalg.solve(n_ll, s_matrix[longitudinal])
    # The transverse rows: Z_tt dz psi = N_tt psi + N_tl l + S_t P.
    z_tt = left[np.ix_(transverse, transverse)]
    n_tl = n_matrix[np.ix_(transverse, longitudinal)]
    i_k = np.linalg.solve(
        z_tt, n_matrix[np.ix_(transverse, transverse)] + n_tl @ from_psi
    )
    i_c = np.linalg.solve(z_tt, s_matrix[transverse] + n_tl @ from_p)
    roots, vectors = np.linalg.eig(i_k / 1j)
    scale = np.max(np.abs(roots))
    # eig's rounding leaves imaginary parts near 1e-13 of the roots; 1e-10 is a real
    # evanescent part. Below 1e-9 separation the eigenvectors of a pair are no longer
    # reliably G-orthogonal, and the slow-first order is meaningless.
    if np.max(np.abs(roots.imag)) > 1e-10 * scale:
        raise ValueError(f"evanescent roots are outside the slab model: {roots}")
    roots = roots.real
    gram = np.array([[0, 0, 0, 1], [0, 0, -1, 0], [0, -1, 0, 0], [1, 0, 0, 0]])
    flux = 0.25 * np.real(np.einsum("im,ij,jm->m", vectors.conj(), gram, vectors))
    forward = np.flatnonzero(flux > 0)
    backward = np.flatnonzero(flux < 0)
    if forward.size != 2 or backward.size != 2:
        raise ValueError(f"expected two forward and two backward roots: {roots}")
    order = [*forward[np.argsort(-np.abs(roots[forward]))]]
    order += [*backward[np.argsort(-np.abs(roots[backward]))]]
    roots, vectors, flux = roots[order], vectors[:, order], flux[order]
    for pair in ((0, 1), (2, 3)):
        if abs(roots[pair[0]] - roots[pair[1]]) <= 1e-9 * scale:
            raise ValueError(f"degenerate roots leave the modes undefined: {roots}")
    vectors = vectors * np.sqrt(_UNIT_FLUX / np.abs(flux))
    for m in range(4):
        largest = vectors[np.argmax(np.abs(vectors[:2, m])), m]
        vectors[:, m] *= abs(largest) / largest
    return _Harmonic(
        roots=roots,
        vectors=vectors,
        source=np.linalg.inv(vectors) @ i_c,
        longitudinal=from_psi,
        longitudinal_source=from_p,
    )


def _tensor(d):
    """Return d_ijk as a 3x3x3 array symmetric in its last pair."""
    tensor = np.zeros((3, 3, 3))
    for column, (j, k) in enumerate(_PAIRS):
        tensor[:, j, k] = d[:, column]
        tensor[:, k, j] = d[:, column]
    return tensor


def _polarisation(coefficients, tensor, chi3):
    """Return the polarisation coefficients p_n, n = 0, 1, 2, of e_m, m = -2..2."""
    # coefficients[m + 2] has shape (3, n_points); the result (n, 3, n_points).
    result = np.zeros_like(coefficients[:3])
    for n in range(3):
        # The products e_j e_k of every pair m1 + m2 = n, summed before the tensor
        # contracts them once.
        outer = np.zeros((3, 3, coefficients.shape[2]), dtype=complex)
        for m1 in range(n - 2, 3):
            outer += coefficients[m1 + 2][:, None] * coefficients[n - m1 + 2][None]
        result[n] = 2 * EPS0 * np.einsum("ijk,jkp->ip", tensor, outer, optimize=True)
        if chi3:
            for m1, m2 in itertools.product(range(-2, 3), repeat=2):
                m3 = n - m1 - m2
                if abs(m3) <= 2:
                    dot = np.sum(coefficients[m1 + 2] * coefficients[m2 + 2], axis=0)
                    result[n] += EPS0 * chi3 * dot * coefficients[m3 + 2]
    return result


def _fields(harmonics, psi, tensor, chi3, static_permittivity_zz):
    """Return the full E of harmonics 1, 2 and their phasors P, by fixed point.

    psi has shape (2, 4, n_points); the results (2, 3, n_points).
    """
    linear_z = np.stack(
        [h.longitudinal[0] @ p for h, p in zip(harmonics, psi, strict=True)]
    )
    electric = np.concatenate([psi[:, :2], linear_z[:, None]], axis=1)
    static = np.zeros(psi.shape[2])
    scale = np.max(np.abs(electric))
    if scale == 0.0:
        return electric, np.zeros_like(electric)
    for _ in range(_FIXED_POINT_ITERATIONS):
        coefficients = np.zeros((5, 3, psi.shape[2]), dtype=complex)
        coefficients[2, 2] = static
        coefficients[3], coefficients[4] = electric[0] / 2, electric[1] / 2
        coefficients[1], coefficients[0] = (
            coefficients[3].conj(),
            coefficients[4].conj(),
        )
        p = _polarisation(coefficients, tensor, chi3)
        phasors = 2 * p[1:]
        new_z = linear_z + np.stack(
            [
                h.longitudinal_source[0] @ q
                for h, q in zip(harmonics, phasors, strict=True)
            ]
        )
        new_static = static
        if static_permittivity_zz is not None:
            new_static = -p[0, 2].real / (EPS0 * static_permittivity_zz)
        change = max(
            np.max(np.abs(new_z - electric[:, 2])), np.max(np.abs(new_static - static))
        )
        electric[:, 2] = new_z
        static = new_static
        if change <= _FIXED_POINT_CHANGE * scale:
            return electric, phasors
    raise RuntimeError("the longitudinal fixed point did not converge")


def solve_slab(
    *,
    permittivity_1: Float[np.ndarray, "3 3"],
    permittivity_2: Float[np.ndarray, "3 3"],
    d: Float[np.ndarray, "3 6"],
    omega: float,
    k_x: float,
    k_y: float,
    length: float,
    incident: Complex[np.ndarray, "2"],
    chi3: float = 0.0,
    static_permittivity_zz: float | None = None,
    tolerance: float = 1e-10,
    n_z: int = 2001,
) -> SlabResult:
    """Solve the slab and return its fields and amplitudes on ``n_z`` points.

    Parameters
    ----------
    permittivity_1, permittivity_2 : ndarray
        Real symmetric relative permittivities at omega and 2 omega, lab frame.
    d : ndarray
        The 3x6 contracted tensor in m/V, ``P_i = 2 eps0 d_ijk E_j E_k``.
    omega : float
        Fundamental angular frequency, rad/s.
    k_x, k_y : float
        Transverse wavevector of the fundamental, rad/m (2 q at the harmonic).
    length : float
        Slab length, m.
    incident : ndarray
        Forward fundamental amplitudes at z = 0, slow first, in the unit-flux
        normalisation (flux ``|a|^2 eps0 c / 2``).
    chi3 : float
        Isotropic Kerr susceptibility, m^2/V^2; zero leaves it out.
    static_permittivity_zz : float, optional
        ``eps_zz(0)``; given, the rectified field is included (q = 0 only, with the
        assumptions of the module docstring).
    tolerance : float
        ``solve_bvp``'s residual tolerance, relative to the largest incident
        amplitude over the slab length. The backward waves' fast oscillation sets
        the mesh it needs, so cost grows steeply below 1e-8, which is usually
        enough: the node values are far more accurate than the residual.
    n_z : int
        Initial mesh and output points. The mesh may grow to ``50 n_z`` nodes;
        raise n_z to lift that cap for a long slab or a tight tolerance.

    Returns
    -------
    SlabResult
        The solution on a uniform grid.
    """
    if static_permittivity_zz is not None and (k_x != 0.0 or k_y != 0.0):
        raise ValueError(
            "static_permittivity_zz needs q = 0: the rectified field is an open-circuit"
            f" plane-wave field, got k_x={k_x!r}, k_y={k_y!r}"
        )
    harmonics = (
        _harmonic(np.asarray(permittivity_1, float), omega, k_x, k_y),
        _harmonic(np.asarray(permittivity_2, float), 2 * omega, 2 * k_x, 2 * k_y),
    )
    tensor = _tensor(np.asarray(d, float))
    incident = np.asarray(incident, complex)
    # Scaled unknowns: amplitudes over the largest incident one, z over the length,
    # so solve_bvp's tolerance is relative to the pump over the slab.
    amplitude = float(np.max(np.abs(incident))) or 1.0
    roots = np.stack([h.roots for h in harmonics])

    def _complex(y):
        return amplitude * (y[:8] + 1j * y[8:]).reshape(2, 4, -1)

    def _state(zeta, y):
        z = zeta * length
        amplitudes = _complex(y)
        phases = np.exp(1j * roots[:, :, None] * z)
        psi = np.stack(
            [
                h.vectors @ (a * p)
                for h, a, p in zip(harmonics, amplitudes, phases, strict=True)
            ]
        )
        electric, phasors = _fields(
            harmonics, psi, tensor, chi3, static_permittivity_zz
        )
        return amplitudes, phases, psi, electric, phasors

    def _rhs(zeta, y):
        _, phases, _, _, phasors = _state(zeta, y)
        rate = (
            np.stack([h.source @ q for h, q in zip(harmonics, phasors, strict=True)])
            / phases
        )
        scaled = (length / amplitude) * rate.reshape(8, -1)
        return np.concatenate([scaled.real, scaled.imag])

    def _boundary(start, end):
        first, last = _complex(start[:, None])[..., 0], _complex(end[:, None])[..., 0]
        residual = (
            np.concatenate(
                [first[0, :2] - incident, first[1, :2], last[0, 2:], last[1, 2:]]
            )
            / amplitude
        )
        return np.concatenate([residual.real, residual.imag])

    zeta = np.linspace(0.0, 1.0, n_z)
    guess = np.zeros((16, n_z))
    guess[:2] = (incident.real / amplitude)[:, None]
    guess[8:10] = (incident.imag / amplitude)[:, None]
    solution = solve_bvp(
        _rhs,
        _boundary,
        zeta,
        guess,
        tol=tolerance,
        bc_tol=tolerance,
        max_nodes=50 * n_z,
    )
    if not solution.success:
        raise RuntimeError(f"solve_bvp failed: {solution.message}")
    amplitudes, _, psi, electric, _ = _state(zeta, solution.sol(zeta))
    # Distinct real roots are G-orthogonal (SEP 8 section 4.2): no cross flux.
    flux = np.abs(amplitudes) ** 2 * _UNIT_FLUX
    return SlabResult(
        z=zeta * length,
        electric=np.moveaxis(electric, 2, 1),
        magnetic=np.moveaxis(psi[:, 2:], 2, 1),
        forward=np.moveaxis(amplitudes[:, :2], 2, 1),
        backward=np.moveaxis(amplitudes[:, 2:], 2, 1),
        forward_flux=flux[:, :2].sum(axis=1),
        backward_flux=flux[:, 2:].sum(axis=1),
    )
