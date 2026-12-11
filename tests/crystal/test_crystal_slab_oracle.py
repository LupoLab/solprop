# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Qualify the Maxwell slab reference of SEP 8 (``tests/oracles/crystal_slab.py``).

The reference is the oracle against which the forward route is bounded (SEP 8 section
7, *The slab reference*; Q3), so it is checked here against what is known without it:
independent linear roots, the first-order sinc-squared law, flux conservation for a
Kleinman tensor, the scaling of the backward wave, and the closed forms of section 4.6
for the longitudinal feedback, re-derived from Maxwell's equations in the oracle's
module docstring. Every closed form is written out here, not imported.
"""

import itertools
import math

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from bounds import EPS, assert_within
from oracles.crystal_slab import solve_slab
from solprop.constants import EPS0, MU0, C

WAVELENGTH = 1e-6
OMEGA = 2 * math.pi * C / WAVELENGTH
K0 = OMEGA / C
LENGTH = 5.25e-6
"""A few wavelengths: the laws checked here do not depend on the length, and the
backward waves' oscillation at about 4 k_1 sets the solver's mesh, so cost grows with
it. Not 5 um: with n = 1.5 that makes 4 k_1 L a multiple of 2 pi, where the backward
harmonic of the phase-matched case cancels over the slab; 5.25 um makes it an odd
multiple of pi, where it is largest."""
TOLERANCE = 1e-10
"""The oracle's default solver tolerance, stated so the bounds below can use it."""

# A rotated biaxial crystal: distinct principal values at both harmonics, a rotation
# with no special axis, and an oblique transverse wavevector, so every off-diagonal
# element of the permittivity and every column of the source map is exercised.
ROTATION = Rotation.from_euler("zyz", [0.3, 0.7, -0.4]).as_matrix()
BIAXIAL_1 = ROTATION @ np.diag([2.20, 2.40, 2.70]) @ ROTATION.T
BIAXIAL_2 = ROTATION @ np.diag([2.23, 2.44, 2.73]) @ ROTATION.T
OBLIQUE = (0.10 * K0, 0.05 * K0)

# q = 0 crystals with distinct diagonal permittivities; x is the slow axis at omega.
DIAGONAL_1 = np.diag([2.25, 2.10, 2.40])
DIAGONAL_2 = np.diag([2.30, 2.15, 2.50])


def _contracted(tensor):
    """Return the 3x6 contracted form of a 3x3x3 tensor symmetric in its last pair."""
    pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    return np.array([[tensor[i, j, k] for j, k in pairs] for i in range(3)])


def _only(entries):
    """Return a 3x6 d with the given ``{(row, column): value}`` entries."""
    d = np.zeros((3, 6))
    for index, value in entries.items():
        d[index] = value
    return d


def _independent_roots(permittivity, omega, k_x, k_y):
    """Return the forward roots, slow first, from the wave-normal problem Q eps^-1 Q.

    For a trial k_z the wave normal is ``k / |k|``; the index n of each solution is
    the inverse square root of an eigenvalue of ``Q eps^-1 Q`` on the plane normal to
    it, and the root is where ``n omega / c = |k|`` (SEP 8 section 4.2, *An independent
    check*). Bracketing replaces the 4x4 eigenproblem entirely.
    """
    inverse = np.linalg.inv(permittivity)
    # The vacuum wavenumber of the oracle's Maxwell equations, omega sqrt(mu0 eps0):
    # the CODATA values of solprop.constants meet mu0 eps0 c^2 = 1 only to about
    # 1.2e-12, which would shift k_z by 2700 eps against omega / c.
    k_0 = omega * math.sqrt(MU0 * EPS0)

    def index(k_z, branch):
        normal = np.array([k_x, k_y, k_z]) / math.hypot(k_x, k_y, k_z)
        projector = np.eye(3) - np.outer(normal, normal)
        values = np.linalg.eigvalsh(projector @ inverse @ projector)
        # values[0] is the zero along the normal; the smaller of the other two is the
        # slow solution (larger n).
        return 1.0 / math.sqrt(values[1 + branch])

    k_max = 2.0 * math.sqrt(np.linalg.eigvalsh(permittivity)[-1]) * k_0
    roots = []
    for branch in (0, 1):
        roots.append(
            brentq(
                lambda k_z, b=branch: index(k_z, b) * k_0 - math.hypot(k_x, k_y, k_z),
                0.0,
                k_max,
                xtol=1e-300,
                rtol=4 * EPS,
            )
        )
    return roots


def test_linear_slab_transmits_each_mode_with_its_own_phase():
    # SEP 8 section 7, the slab reference: with d = 0 the reference is the linear
    # crystal, each forward wave advancing by its own exp(i k_z L).
    k_x, k_y = OBLIQUE
    length = LENGTH
    incident = np.array([1.0 + 0.5j, 0.3 - 0.2j])
    result = solve_slab(
        permittivity_1=BIAXIAL_1,
        permittivity_2=BIAXIAL_2,
        d=np.zeros((3, 6)),
        omega=OMEGA,
        k_x=k_x,
        k_y=k_y,
        length=length,
        incident=incident,
    )
    # With d = 0 the oracle's right-hand side is identically zero, so its mode
    # amplitudes keep their boundary values by construction (forward = incident,
    # backward and harmonic = 0): asserting them cannot fail. What can fail is how
    # the amplitudes become fields. The Poynting flux of the returned E and H, with
    # both forward modes present, must be the unit-flux sum at every z: that ties the
    # oracle's flux form and mode normalisation to the Poynting vector, and requires
    # the cross term of the two modes, which oscillates at (k_slow - k_fast) z, to
    # vanish (their G-orthogonality, SEP 8 section 4.2). It also fails if a backward
    # mode is taken for a forward one, as its flux is negative.
    roots = _independent_roots(BIAXIAL_1, OMEGA, k_x, k_y)
    electric, magnetic = result.electric[0], result.magnetic[0]
    poynting = 0.5 * np.real(
        electric[:, 0] * np.conj(magnetic[:, 1])
        - electric[:, 1] * np.conj(magnetic[:, 0])
    )
    total = 0.5 * EPS0 * C * np.sum(np.abs(incident) ** 2)
    # The cross flux is the overlap of two computed eigenvectors, each off by about
    # EPS ||K|| / gap (the eigenvector perturbation bound); here ||K|| / gap ~ 40
    # (roots 1.557 k_0 and 1.518 k_0). That bound, with the normalisation's and the
    # flux's few roundings, is a few EPS ||K|| / gap; the factor 100 is a safety
    # margin over it, not part of it. Checked at every z, relative to the total
    # flux. Measured: 20 EPS at worst, 0.5 % of the bound; mixing 1e-9 of the slow
    # mode into the fast one exceeds it 250-fold.
    conditioning = max(roots) / abs(roots[0] - roots[1])
    assert_within(
        poynting,
        np.full(poynting.shape, total),
        np.full(poynting.shape, 100 * EPS * conditioning * total),
        what="Poynting flux of the linear slab at each z",
        elementwise=True,
    )

    for branch, k_z in enumerate(roots):
        single = np.zeros(2, dtype=complex)
        single[branch] = 1.0
        one = solve_slab(
            permittivity_1=BIAXIAL_1,
            permittivity_2=BIAXIAL_2,
            d=np.zeros((3, 6)),
            omega=OMEGA,
            k_x=k_x,
            k_y=k_y,
            length=length,
            incident=single,
        )
        # The two roots agree to ~100 eps relative (eigensolver against bracketing)
        # and the phase k_z L ~ 50 rad multiplies that; a margin of ten.
        assert_within(
            one.electric[0, -1],
            one.electric[0, 0] * np.exp(1j * k_z * length),
            10 * 100 * EPS * k_z * length,
            what=f"branch {branch} phase",
        )
        # Its electric field is parallel to eps^-1 D for the wave normal of that root.
        normal = np.array([k_x, k_y, k_z]) / math.hypot(k_x, k_y, k_z)
        projector = np.eye(3) - np.outer(normal, normal)
        inverse = np.linalg.inv(BIAXIAL_1)
        _, vectors = np.linalg.eigh(projector @ inverse @ projector)
        direction = inverse @ vectors[:, 1 + branch]
        field = one.electric[0, 0]
        cross = np.cross(field, direction) / (
            np.linalg.norm(field) * np.linalg.norm(direction)
        )
        # Two eigenvector computations of well-separated eigenvalues: ~100 eps each.
        assert np.linalg.norm(cross) <= 1e-12


def _shg_set_up(mismatch_length):
    """Return the q = 0 SHG case whose x-polarised Delta k L is ``mismatch_length``.

    Only d_xxx is nonzero, so an x-polarised pump drives only the x harmonic, and the
    harmonic x index is set to give ``Delta k L = 2 k_1 L - k_2 L``.
    """
    n_1 = math.sqrt(DIAGONAL_1[0, 0])
    n_2 = n_1 - mismatch_length / LENGTH / (2 * K0)
    permittivity_2 = DIAGONAL_2.copy()
    permittivity_2[0, 0] = n_2**2
    return n_1, n_2, permittivity_2


D_XXX = 2e-12


def _shg_flux(*, conversion, mismatch_length):
    """Run the q = 0 SHG case at a phase-matched conversion; return the result and A."""
    n_1, n_2, permittivity_2 = _shg_set_up(mismatch_length)
    # The first-order law, written out: P_2x = eps0 d A^2 drives
    # dE_2/dz = i k_2 E_2 + i (2 omega) P_2 / (2 eps0 c n_2) (SEP 8 section 4.3), so
    # |E_2(L)| = omega d |A|^2 L / (c n_2) |sinc(Delta k L / 2)| and the conversion at
    # Delta k = 0 is (omega d L / c)^2 |A|^2 / (n_1 n_2).
    amplitude_squared = conversion * n_1 * n_2 / (OMEGA * D_XXX * LENGTH / C) ** 2
    # Unit-flux normalisation: |a|^2 eps0 c / 2 = eps0 c n_1 |A|^2 / 2.
    incident = np.array([math.sqrt(amplitude_squared * n_1), 0.0])
    result = solve_slab(
        permittivity_1=DIAGONAL_1,
        permittivity_2=permittivity_2,
        d=_only({(0, 0): D_XXX}),
        omega=OMEGA,
        k_x=0.0,
        k_y=0.0,
        length=LENGTH,
        incident=incident,
    )
    return result, amplitude_squared, n_1, n_2


def _depletion(mismatch_length):
    """Return c in ``|b|^2 = |b_1|^2 (1 + c eta)``, the leading pump-depletion term.

    For unit-flux amplitudes the plane-wave equations are ``b' = i kappa a^2 e^(i dk
    z)`` and ``a' = i kappa a^* b e^(-i dk z)`` (they conserve ``|a|^2 + |b|^2``).
    Iterating from a = a_0: ``b_1 = i kappa a_0^2 F(L)`` with ``F(z) = (e^(i dk z) -
    1) / (i dk)``, then ``a_1 = -kappa^2 |a_0|^2 a_0 H(z)`` with ``H = int_0^z F(s)
    e^(-i dk s) ds``, then ``b_3 = -2 i kappa^3 |a_0|^4 a_0^2 J`` with ``J = int_0^L
    H(s) e^(i dk s) ds``. So ``c = -4 Re(F^* J) / |F|^4`` with ``eta = |b_1|^2 /
    |a_0|^2``; -2/3 at dk = 0, the expansion of the tanh^2 law. In units of L.
    """
    if mismatch_length == 0.0:
        return -2.0 / 3.0
    x = mismatch_length
    phase = np.exp(1j * x)
    f = (phase - 1) / (1j * x)
    # int_0^1 s e^(i x s) ds and int_0^1 (e^(i x s) - 1) ds, from H = s/(i x) + (1 -
    # e^(-i x s)) / x^2.
    j = (phase / (1j * x) + (phase - 1) / x**2) / (1j * x) + (f - 1) / x**2
    return -4 * np.real(np.conj(f) * j) / abs(f) ** 4


@pytest.mark.parametrize("mismatch_length", [0.0, 3.2, -3.2])
def test_weak_shg_matches_the_sinc_squared_law(mismatch_length):
    # SEP 8 section 7, the slab reference: the plane-wave limit, with its leading
    # depletion term.
    conversion = 1e-6
    result, amplitude_squared, _, n_2 = _shg_flux(
        conversion=conversion, mismatch_length=mismatch_length
    )
    field = OMEGA * D_XXX * amplitude_squared * LENGTH / (C * n_2)
    field *= abs(np.sinc(mismatch_length / 2 / math.pi))
    first_order = 0.5 * EPS0 * C * n_2 * field**2
    eta = first_order / result.forward_flux[0, 0]
    expected = first_order * (1 + _depletion(mismatch_length) * eta)
    # What remains: the next depletion order (eta^2, 1e-12) and a residual that is
    # observed, not derived. Measured: -0.0169 eta at dk L = 3.2, +0.0169 eta at
    # -3.2 and 1e-4 eta at 0, odd in dk; its cause is not established (it is of
    # the size eta / (k_1 L) ~ 2e-2 eta, k_1 L ~ 51, but no term was shown to give
    # it). A bound of eta / 10 keeps a margin of about six over it. The solver's
    # share at this mesh is far smaller (measured: the fluxes agree to 1e-15 between
    # meshes of 16001 and 72001 nodes, in
    # test_total_flux_is_conserved_for_a_kleinman_tensor).
    assert result.forward_flux[1, -1] == pytest.approx(expected, rel=eta / 10)


def _spec_k_and_c(permittivity, omega, k_x, k_y):
    """Return K and C of SEP 8 section 4.2, typed from the displayed matrices.

    The oracle builds its system numerically and must not use these; the test may,
    and so checks the oracle against the specification's own algebra.
    """
    e = permittivity
    a = omega * EPS0 * e[2, 2]
    b = omega * MU0
    k = np.array(
        [
            [-e[0, 2] * k_x / e[2, 2], -e[1, 2] * k_x / e[2, 2], k_x * k_y / a,
             b - k_x**2 / a],
            [-e[0, 2] * k_y / e[2, 2], -e[1, 2] * k_y / e[2, 2], -b + k_y**2 / a,
             -k_x * k_y / a],
            [-omega * EPS0 * (e[0, 1] - e[0, 2] * e[1, 2] / e[2, 2]) - k_x * k_y / b,
             -omega * EPS0 * (e[1, 1] - e[1, 2] ** 2 / e[2, 2]) + k_x**2 / b,
             -e[1, 2] * k_y / e[2, 2], e[1, 2] * k_x / e[2, 2]],
            [omega * EPS0 * (e[0, 0] - e[0, 2] ** 2 / e[2, 2]) - k_y**2 / b,
             omega * EPS0 * (e[0, 1] - e[0, 2] * e[1, 2] / e[2, 2]) + k_x * k_y / b,
             e[0, 2] * k_y / e[2, 2], -e[0, 2] * k_x / e[2, 2]],
        ]
    )  # fmt: skip
    c = np.array(
        [
            [0, 0, -k_x / (EPS0 * e[2, 2])],
            [0, 0, -k_y / (EPS0 * e[2, 2])],
            [0, -omega, omega * e[1, 2] / e[2, 2]],
            [omega, 0, -omega * e[0, 2] / e[2, 2]],
        ]
    )
    return k, c


def _spec_modes(permittivity, omega, k_x, k_y):
    """Return roots, unit-flux mode vectors and C under the oracle's documented rules.

    Forward by positive flux, slow (larger |k_z|) first in each pair, flux eps0 c / 2
    at unit amplitude, largest transverse electric component real and positive.
    """
    k, c = _spec_k_and_c(permittivity, omega, k_x, k_y)
    roots, vectors = np.linalg.eig(k)
    roots = np.real(roots)  # real here: the oblique angle is far from cutoff
    gram = np.array([[0, 0, 0, 1], [0, 0, -1, 0], [0, -1, 0, 0], [1, 0, 0, 0]])
    flux = 0.25 * np.real(np.einsum("im,ij,jm->m", vectors.conj(), gram, vectors))
    order = [m for m in np.argsort(-np.abs(roots)) if flux[m] > 0]
    order += [m for m in np.argsort(-np.abs(roots)) if flux[m] < 0]
    roots, vectors, flux = roots[order], vectors[:, order], flux[order]
    vectors = vectors * np.sqrt(0.5 * EPS0 * C / np.abs(flux))
    for m in range(4):
        largest = vectors[np.argmax(np.abs(vectors[:2, m])), m]
        vectors[:, m] *= abs(largest) / largest
    return roots, vectors, c


def test_first_order_harmonic_matches_the_specification_at_oblique_incidence():
    # SEP 8 section 7, the slab reference; sections 4.1 to 4.3: the absolute scale of
    # the source in a rotated crystal at oblique q, which flux conservation cannot
    # see (it is blind to a common factor on d) and the q = 0 sinc test does not
    # reach (P_x only). Undepleted, each harmonic mode n gathers
    #   c_n = sum_{m, m'} [L^-1 i C P_{m m'}]_n a_m a_m' int exp(i dk z) dz,
    # dk = k_m + k_m' - k_n, over [0, L] forward and minus over [0, L] backward
    # (zero at L), with P_{m m'} = eps0 d e_m e_m' from the full branch fields.
    rng = np.random.default_rng(3)
    raw = rng.standard_normal((3, 3, 3))
    symmetric = sum(
        np.transpose(raw, order) for order in itertools.permutations(range(3))
    )
    tensor = symmetric / 6 * 2e-12
    k_x, k_y = OBLIQUE
    incident = np.array([2.0e6 * (1 + 0.3j), 1.5e6 * (0.4 - 1j)])
    tolerance = 1e-9
    result = solve_slab(
        permittivity_1=BIAXIAL_1,
        permittivity_2=BIAXIAL_2,
        d=_contracted(tensor),
        omega=OMEGA,
        k_x=k_x,
        k_y=k_y,
        length=LENGTH,
        incident=incident,
        tolerance=tolerance,
    )
    roots_1, vectors_1, _ = _spec_modes(BIAXIAL_1, OMEGA, k_x, k_y)
    roots_2, vectors_2, source_2 = _spec_modes(BIAXIAL_2, 2 * OMEGA, 2 * k_x, 2 * k_y)
    e = BIAXIAL_1
    fields = []
    for m in range(2):
        v = vectors_1[:, m]
        # E_z of the linear branch, the section 4.2 relation with P = 0.
        e_z = -(e[2, 0] * v[0] + e[2, 1] * v[1]) / e[2, 2] - (
            k_x * v[3] - k_y * v[2]
        ) / (OMEGA * EPS0 * e[2, 2])
        fields.append(np.array([v[0], v[1], e_z]))
    left = np.linalg.inv(vectors_2)
    expected = np.zeros(4, dtype=complex)
    for m, m_prime in itertools.product(range(2), repeat=2):
        polarisation = EPS0 * np.einsum(
            "ijk,j,k->i", tensor, fields[m], fields[m_prime]
        )
        drive = left @ (1j * source_2 @ polarisation) * incident[m] * incident[m_prime]
        mismatch = roots_1[m] + roots_1[m_prime] - roots_2
        integral = (np.exp(1j * mismatch * LENGTH) - 1) / (1j * mismatch)
        expected += drive * integral * np.array([1, 1, -1, -1])
    actual = np.concatenate([result.forward[1, -1], result.backward[1, 0]])
    eta = result.forward_flux[1, -1] / result.forward_flux[0, 0]
    # Depletion and the higher orders are relative corrections of order eta
    # (1.2e-8), with coefficients of order one (two at Delta k L ~ 3, as in
    # _depletion); 100 eta covers them. The spec's K, C and eig against the
    # oracle's numerical elimination differ by rounding only, far below that.
    # Measured: 6e-9 to 3e-8 relative, on the 2001-node initial mesh.
    assert_within(
        actual,
        expected,
        100 * eta * np.abs(expected),
        elementwise=True,
        what="first-order harmonic amplitudes",
    )


@pytest.mark.medium  # a 16001-node collocation mesh, about 2 s
def test_total_flux_is_conserved_for_a_kleinman_tensor():
    # SEP 8 section 4.1, the conservative model: with a fully symmetric tensor the
    # harmonic-balance exchange conserves the net axial flux in z.
    rng = np.random.default_rng(8)
    raw = rng.standard_normal((3, 3, 3))
    symmetric = sum(
        np.transpose(raw, order)
        for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    )
    d = _contracted(symmetric / 6) * 2e-12
    k_x, k_y = OBLIQUE
    # Found by trial to give about 1 % conversion over LENGTH; asserted below.
    incident = np.array([2.1e9, 1.2e9])
    # The default tolerance of 1e-10 needs a 72001-node mesh here (30 s); 1e-8 needs
    # 16001 (2 s) and gives the same fluxes to 1e-15.
    tolerance = 1e-8
    result = solve_slab(
        permittivity_1=BIAXIAL_1,
        permittivity_2=BIAXIAL_2,
        d=d,
        omega=OMEGA,
        k_x=k_x,
        k_y=k_y,
        length=LENGTH,
        incident=incident,
        tolerance=tolerance,
    )
    net = (result.forward_flux - result.backward_flux).sum(axis=0)
    total = 0.5 * EPS0 * C * np.sum(np.abs(incident) ** 2)
    conversion = result.forward_flux[1, -1] / total
    assert 0.005 < conversion < 0.02
    # The amplitudes are accurate to about the residual tolerance relative to the
    # pump, so the flux to twice that; a factor of ten covers the conditioning.
    assert np.max(np.abs(net - net[0])) <= 20 * tolerance * total
    # The flux of the modes is the Poynting flux of the fields they make.
    electric, magnetic = result.electric, result.magnetic
    poynting = 0.5 * np.real(
        electric[..., 0] * np.conj(magnetic[..., 1])
        - electric[..., 1] * np.conj(magnetic[..., 0])
    ).sum(axis=0)
    # Two quadratic forms of the same field: rounding, conditioned by the mode basis.
    assert_within(poynting, net, 1e-12, what="Poynting flux")


@pytest.mark.medium  # two solves, about 3 s
def test_backward_flux_is_second_order_small():
    # SEP 8 section 4.6, backward waves: the backward harmonic is driven by
    # P_2 ~ A^2, so its flux grows as the square of the pump intensity.
    low = 1e-4
    high = 4e-4
    weak, strong = (
        _shg_flux(conversion=conversion, mismatch_length=0.0)[0]
        for conversion in (low, high)
    )
    backward = [result.backward_flux[:, 0].sum() for result in (weak, strong)]
    factor = backward[0] / low**2
    # Pump depletion and the backward fundamental (driven by A* E_2) are relative
    # corrections of order the conversion; ten times the higher one bounds them.
    assert backward[1] == pytest.approx(factor * high**2, rel=10 * high)
    # Its size, to first order: the same source drives the forward and the backward
    # harmonic through left vectors of equal size, the forward one phase-matched and
    # the backward one mismatched by 2 k_1 + k_2 = 4 k_1, so their amplitudes are in
    # the ratio |exp(4 i k_1 L) - 1| / (4 k_1 L) and their fluxes in its square.
    k_1 = math.sqrt(DIAGONAL_1[0, 0]) * K0
    ratio = abs(np.exp(4j * k_1 * LENGTH) - 1) / (4 * k_1 * LENGTH)
    assert weak.backward_flux[1, 0] == pytest.approx(
        weak.forward_flux[1, -1] * ratio**2, rel=10 * low
    )


def _zxx(gamma):
    """Return the d of the section 4.6 case: chi_zxx = gamma and its permutations."""
    # d = chi / 2, and d_xzx = d_xxz sit in the contracted column xz.
    return _only({(2, 0): gamma / 2, (0, 4): gamma / 2})


ZXX_GAMMA = 4e-12
TARGET_PHASE = 1e-4


def _zxx_run(static_permittivity_zz):
    """Run the section 4.6 case at the target phase; return the result and |A|^2."""
    n_x = math.sqrt(DIAGONAL_1[0, 0])
    epsilon_zz_2 = DIAGONAL_2[2, 2]
    amplitude_squared = (
        TARGET_PHASE * 4 * C * n_x * epsilon_zz_2 / (OMEGA * LENGTH * ZXX_GAMMA**2)
    )
    incident = np.array([math.sqrt(amplitude_squared * n_x), 0.0])
    result = solve_slab(
        permittivity_1=DIAGONAL_1,
        permittivity_2=DIAGONAL_2,
        d=_zxx(ZXX_GAMMA),
        omega=OMEGA,
        k_x=0.0,
        k_y=0.0,
        length=LENGTH,
        incident=incident,
        static_permittivity_zz=static_permittivity_zz,
    )
    return result, incident, amplitude_squared, n_x


# The closed forms drop relative corrections of order gamma^2 |A|^2 / eps, that is
# phase / (k L) ~ 2e-6 (the expansion of the nonlinear root, the coupling to the
# backward pump); the solver's tolerance puts ~1e-10 rad on a phase of 1e-4. 1e-3
# leaves a wide margin.
PHASE_RTOL = 1e-3


def test_zxx_only_case_gives_the_local_phase_the_forward_model_omits():
    # SEP 8 section 4.6 and section 7 (V-N9's reference): the longitudinal feedback.
    result, incident, amplitude_squared, n_x = _zxx_run(None)
    epsilon_zz_2 = DIAGONAL_2[2, 2]
    expected = -(OMEGA * LENGTH * ZXX_GAMMA**2 * amplitude_squared) / (
        4 * C * n_x * epsilon_zz_2
    )
    phase = np.angle(result.forward[0, -1, 0] / incident[0])
    assert phase == pytest.approx(expected, rel=PHASE_RTOL)
    # No harmonic wave is excited beyond the solver's tolerance: the driven E_z(2w)
    # is not a propagating wave.
    scale = TOLERANCE * abs(incident[0])
    assert np.max(np.abs(result.forward[1])) <= scale
    assert np.max(np.abs(result.backward[1])) <= scale
    # The driven field is E_z(2w) = -P_z / (eps0 eps_zz) with P_z = eps0 gamma A^2 / 2.
    pump = result.electric[0, :, 0]
    # The fixed point stops at a relative change of 1e-14; a few roundings on top.
    assert_within(
        result.electric[1, :, 2],
        -ZXX_GAMMA * pump**2 / (2 * epsilon_zz_2),
        1e-13,
        what="driven E_z(2w)",
    )


def test_rectified_field_adds_its_own_route_when_requested():
    # SEP 8 section 4.6 and Q3: the rectified field, included only on request. Its
    # phase is 2 eps_zz(2w) / eps_zz(0) times that of the 2w route: twice it only
    # when the two permittivities are equal (here 2.5 and 4, a ratio of 1.25).
    static = 4.0
    result, incident, amplitude_squared, n_x = _zxx_run(static)
    epsilon_zz_2 = DIAGONAL_2[2, 2]
    expected = -(OMEGA * LENGTH * ZXX_GAMMA**2 * amplitude_squared) / (4 * C * n_x)
    expected *= 1 / epsilon_zz_2 + 2 / static
    phase = np.angle(result.forward[0, -1, 0] / incident[0])
    assert phase == pytest.approx(expected, rel=PHASE_RTOL)


def test_kerr_term_gives_the_scalar_self_phase():
    # The optional Kerr phasor: P_1 = (3/4) eps0 chi3 |A|^2 A for a linearly polarised
    # field, so the scalar equation of SEP 8 section 4.3 gives the phase
    # omega L (3/4) chi3 |A|^2 / (2 c n).
    chi3 = 2e-22
    n_x = math.sqrt(DIAGONAL_1[0, 0])
    amplitude_squared = 1e16
    result = solve_slab(
        permittivity_1=DIAGONAL_1,
        permittivity_2=DIAGONAL_2,
        d=np.zeros((3, 6)),
        omega=OMEGA,
        k_x=0.0,
        k_y=0.0,
        length=LENGTH,
        incident=np.array([math.sqrt(amplitude_squared * n_x), 0.0]),
        chi3=chi3,
    )
    expected = OMEGA * LENGTH * 0.75 * chi3 * amplitude_squared / (2 * C * n_x)
    phase = np.angle(result.forward[0, -1, 0])
    # As for the section 4.6 phase: higher orders of a few 1e-6 relative.
    assert phase == pytest.approx(expected, rel=PHASE_RTOL)


def test_static_route_at_oblique_incidence_is_refused():
    # SEP 8 section 7 and Q3: the slab reference states what it includes; its
    # rectified field is the open-circuit plane-wave field of q = 0 and nothing else.
    with pytest.raises(ValueError, match="static_permittivity_zz"):
        solve_slab(
            permittivity_1=BIAXIAL_1,
            permittivity_2=BIAXIAL_2,
            d=np.zeros((3, 6)),
            omega=OMEGA,
            k_x=OBLIQUE[0],
            k_y=0.0,
            length=LENGTH,
            incident=np.array([1.0, 0.0]),
            static_permittivity_zz=4.0,
        )
