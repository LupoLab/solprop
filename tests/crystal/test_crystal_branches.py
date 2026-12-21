# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The forward branches of a crystal sample and their maps (SEP 8 sections 4.2-4.4).

``forward_branches`` solves the Berreman eigenproblem at each sample and returns the
two forward roots with their equal-flux electric and magnetic fields; ``source_map``
is ``omega / (2 eps0 c) F_E^T``. The tests compare them with constructions that do not
pass through the solver: the wave-normal eigenproblem ``Q eps^-1 Q``, the plane-wave
Maxwell equations, the analytic uniaxial and isotropic roots, the inverse of the full
eigenvector matrix, and the scalar equation of section 4.3.

Tolerances of class R (``docs/dev/testing.md`` section 3). The common one,
``_EIGEN_ROUNDING``, is the backward error of LAPACK's QR iteration on a 4 x 4 matrix
(a modest multiple ``p(n)`` of ``eps ||K||``), together with the tens of roundings the
solver and each test add to it. It multiplies the eigenproblem's condition number,
``cond(V) ||K|| / (omega / c)`` of the scaled eigenvector matrix (SEP 8 section 7,
"Backward error times condition number"). The solver's branches are Ritz pairs in the
forward invariant subspace, so no bound depends on the gap between the forward roots.
"""

import re
from dataclasses import FrozenInstanceError
from typing import NamedTuple

import numpy as np
import pytest
from hypothesis import assume, event, example, given
from hypothesis import strategies as st

import solprop.crystal.branches as branches_module
from bounds import assert_within, gamma
from builders import biaxial_medium, scaled_berreman, uniaxial_medium
from runtime_types import unchecked
from solprop.constants import EPS0, C
from solprop.crystal import (
    BRANCH_ADMITTED,
    BRANCH_BELOW_CUTOFF,
    BRANCH_CROWDED,
    BRANCH_EVANESCENT,
    FLUX_FORM,
    CrystalOrientation,
    ForwardBranches,
    MaskedBranches,
    berreman_matrices,
    forward_branches,
    masked_branches,
    optic_axes,
    source_map,
)
from solprop.exceptions import CrystalError

# The vacuum constants consistent with EPS0 and C, as the module derives them: the
# CODATA values in solprop.constants give MU0 EPS0 C^2 - 1 of about 1e-12.
_MU0 = 1.0 / (EPS0 * C**2)
_Z0 = 1.0 / (EPS0 * C)
_UNIT_FLUX = EPS0 * C / 2.0
"""The axial flux of a unit-amplitude vacuum plane wave, W/m^2 per (V/m)^2."""

_OMEGA = 2.0 * np.pi * C / 800e-9
"""800 nm, inside every test model's range, rad/s."""
_K0 = _OMEGA / C

# A test value: SEP 8 Appendix E sets no separation margin. Every sample of these
# tests is separated by more than 0.5 omega / c unless a test says otherwise.
_SEPARATION_MARGIN = 1e-3

# See the module docstring: 64 eps covers LAPACK's backward error on a 4 x 4 matrix
# with its p(n) of order ten and the solver's and a test's few tens of roundings.
_EIGEN_ROUNDING = gamma(64)

_SCALE = np.array([1.0, 1.0, _Z0, _Z0])
"""Multiplies the magnetic rows by the vacuum impedance (SEP 8 section 6.1, rule 2)."""


class _Sample(NamedTuple):
    indices: tuple[float, float, float]
    angles: tuple[float, float, float]
    k_x: float
    k_y: float

    @property
    def orientation(self) -> CrystalOrientation:
        return CrystalOrientation.from_wave_normal(*self.angles)

    @property
    def permittivity(self) -> np.ndarray:
        return biaxial_medium(*self.indices).permittivity_lab(
            np.array(_OMEGA), self.orientation
        )


@st.composite
def _biaxial_samples(draw) -> _Sample:
    # A random proper rotation (the three angles of from_wave_normal cover SO(3)),
    # three distinct principal indices in [1.3, 2.5], and an oblique q with
    # |q| <= 0.5 omega / c: every root is propagating and the pairs well separated.
    # The medium is built outside the strategy, whose draws must not reach the
    # runtime type checker's sampling.
    n1, n2, n3 = (draw(st.floats(1.3, 2.5)) for _ in range(3))
    assume(min(abs(n1 - n2), abs(n2 - n3), abs(n1 - n3)) >= 0.01)
    angles = (
        draw(st.floats(0.0, np.pi)),
        draw(st.floats(0.0, 2.0 * np.pi)),
        draw(st.floats(0.0, 2.0 * np.pi)),
    )
    radius = draw(st.floats(0.05, 0.5)) * _K0
    azimuth = draw(st.floats(0.0, 2.0 * np.pi))
    return _Sample(
        (n1, n2, n3), angles, radius * np.cos(azimuth), radius * np.sin(azimuth)
    )


def _solve(permittivity, k_x, k_y, omega: object = _OMEGA) -> ForwardBranches:
    return forward_branches(
        permittivity,
        np.asarray(omega),
        np.asarray(k_x),
        np.asarray(k_y),
        separation_margin=_SEPARATION_MARGIN,
    )


def _psi(branches: ForwardBranches) -> np.ndarray:
    """Return the branch vectors (e_x, e_y, h_x, h_y) as columns, SI units."""
    return np.concatenate(
        [branches.electric[..., :2, :], branches.magnetic[..., :2, :]], axis=-2
    )


def _wavevectors(branches: ForwardBranches, k_x, k_y) -> np.ndarray:
    ones = np.ones_like(branches.k_z)
    return np.stack([k_x * ones, k_y * ones, branches.k_z], axis=-2)


def _flux_of_columns(vectors: np.ndarray) -> np.ndarray:
    """Return Re(v^H G v) of each column, 4 S_z in the vectors' own units."""
    return np.einsum("...im,ij,...jm->...m", np.conj(vectors), FLUX_FORM, vectors).real


def _conditioning(permittivity, k_x, k_y) -> float:
    """Return cond(V) ||K|| / (omega / c) of the scaled Berreman eigenproblem."""
    scaled, _ = scaled_berreman(permittivity, _OMEGA, k_x, k_y)
    _, vectors = np.linalg.eig(scaled)
    return float(np.linalg.cond(vectors) * np.linalg.norm(scaled, 2) / _K0)


def _assert_plane_wave_modes(branches: ForwardBranches, permittivity, k_x, k_y):
    """Assert k x e = omega mu0 h and k x h = -omega eps0 eps e for both branches."""
    # SEP 8 section 7, V-M1, "Maxwell nullspace" (fields exp(i (k . r - omega t))).
    bound = _EIGEN_ROUNDING * _conditioning(permittivity, k_x, k_y)
    wavevectors = _wavevectors(branches, k_x, k_y)
    cross = {"axisa": -2, "axisb": -2, "axisc": -2}
    faraday = assert_within(
        np.cross(wavevectors, branches.electric, **cross),
        _OMEGA * _MU0 * branches.magnetic,
        bound,
        what="k x e = omega mu0 h",
    )
    ampere = assert_within(
        np.cross(wavevectors, branches.magnetic, **cross),
        -_OMEGA * EPS0 * permittivity @ branches.electric,
        bound,
        what="k x h = -omega eps0 eps e",
    )
    return max(faraday, ampere)


def _assert_flux_orthonormal(branches: ForwardBranches, permittivity, k_x, k_y):
    """Assert unit flux eps0 c / 2 per branch and no cross flux, at rounding cond."""
    bound = _EIGEN_ROUNDING * _conditioning(permittivity, k_x, k_y)
    psi = _psi(branches)
    gram = psi.T @ FLUX_FORM @ psi / (4.0 * _UNIT_FLUX)
    return assert_within(gram, np.eye(2), bound, what="flux Gram matrix")


def _backward_vectors(permittivity, k_x, k_y) -> np.ndarray:
    """Return the two backward eigenvectors of K, by the test's own flux, SI units."""
    k_matrix, _ = berreman_matrices(
        permittivity, np.asarray(_OMEGA), np.asarray(k_x), np.asarray(k_y)
    )
    _, vectors = np.linalg.eig(k_matrix)
    backward = vectors[:, _flux_of_columns(vectors) < 0.0]
    assert backward.shape == (4, 2)
    return backward


def _rotation_about_z(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


@given(sample=_biaxial_samples())
def test_roots_match_the_wave_normal_eigenproblem(sample):
    # SEP 8 section 7, V-M1: for each branch, k_hat = k / |k| and n = |k| c / omega;
    # n^-2 is an eigenvalue of Q eps^-1 Q with eigenvector parallel to D = eps e.
    branches = _solve(sample.permittivity, sample.k_x, sample.k_y)
    bound = _EIGEN_ROUNDING * _conditioning(sample.permittivity, sample.k_x, sample.k_y)
    inverse = np.linalg.inv(sample.permittivity)
    wavevectors = _wavevectors(branches, sample.k_x, sample.k_y)
    for j in range(2):
        wavevector = wavevectors[:, j]
        n = np.linalg.norm(wavevector) / _K0
        k_hat = wavevector / np.linalg.norm(wavevector)
        projector = np.eye(3) - np.outer(k_hat, k_hat)
        wave_normal = projector @ inverse @ projector
        displacement = sample.permittivity @ branches.electric[:, j]
        eigenvalues = np.linalg.eigvalsh(wave_normal)
        closest = eigenvalues[np.argmin(np.abs(eigenvalues - n**-2))]
        assert_within(closest, n**-2, bound, what=f"n^-2 of branch {j}")
        # A small residual makes D an eigenvector, so parallel to the solution's.
        assert_within(
            wave_normal @ displacement,
            n**-2 * displacement,
            bound,
            what=f"Q eps^-1 Q D of branch {j}",
        )


@given(sample=_biaxial_samples())
def test_branch_fields_satisfy_the_plane_wave_maxwell_equations(sample):
    # SEP 8 section 7, V-M1, "Maxwell nullspace": k x e = omega mu0 h and
    # k x h = -omega eps0 eps e for each branch (fields exp(i (k . r - omega t))).
    branches = _solve(sample.permittivity, sample.k_x, sample.k_y)
    _assert_plane_wave_modes(branches, sample.permittivity, sample.k_x, sample.k_y)


def _extraordinary_index(n_o: float, n_e: float, theta: float) -> float:
    return (np.cos(theta) ** 2 / n_o**2 + np.sin(theta) ** 2 / n_e**2) ** -0.5


@pytest.mark.parametrize("theta", [0.0, np.pi / 2, 0.6])
def test_uniaxial_limits_n_o_along_the_axis_and_n_e_normal_to_it(theta):
    # SEP 8 section 7, V-M1 (mandatory, section 4.2): at q = 0 the wave normal is
    # lab z, at theta from the optic axis; the roots are n_o omega / c and
    # n(theta) omega / c with 1/n^2 = cos^2/n_o^2 + sin^2/n_e^2, so n_o twice along
    # the axis and n_e and n_o normal to it. n_e > n_o, so the extraordinary branch
    # is the slow one.
    n_o, n_e = 1.6, 1.75
    orientation = CrystalOrientation.from_wave_normal(theta, 0.0)
    permittivity = uniaxial_medium(n_o, n_e).permittivity_lab(
        np.array(_OMEGA), orientation
    )
    branches = _solve(permittivity, 0.0, 0.0)
    expected = np.array([_extraordinary_index(n_o, n_e, theta), n_o]) * _K0
    assert_within(
        branches.k_z,
        expected,
        _EIGEN_ROUNDING * _conditioning(permittivity, 0.0, 0.0),
        what=f"roots at theta = {theta}",
    )


@pytest.mark.parametrize(("k_x", "k_y"), [(0.0, 0.0), (0.3, -0.2), (-0.45, 0.1)])
def test_isotropic_medium_returns_a_finite_flux_orthogonal_forward_pair(k_x, k_y):
    # SEP 8 section 7, V-M1 "the forward subspace where roots coincide": the two
    # forward roots coincide; the two branches are plane-wave modes of the medium,
    # flux-orthogonal, each with the unit flux.
    n = 1.5
    k_x, k_y = k_x * _K0, k_y * _K0
    permittivity = n**2 * np.eye(3)
    branches = _solve(permittivity, k_x, k_y)
    for array in (branches.k_z, branches.electric, branches.magnetic):
        assert np.all(np.isfinite(array))
    k_z = np.sqrt(n**2 * _K0**2 - k_x**2 - k_y**2)
    assert_within(
        branches.k_z,
        np.array([k_z, k_z]),
        _EIGEN_ROUNDING * _conditioning(permittivity, k_x, k_y),
    )
    _assert_plane_wave_modes(branches, permittivity, k_x, k_y)
    _assert_flux_orthonormal(branches, permittivity, k_x, k_y)


def _orientation_with_axis(axis: np.ndarray) -> CrystalOrientation:
    """Return an orientation with principal axis 3 along the lab vector `axis`."""
    axis = axis / np.linalg.norm(axis)
    first = np.cross(axis, [0.0, 1.0, 0.0])
    first /= np.linalg.norm(first)
    # Columns are the principal axes in the lab: (first, axis x first, axis), det +1.
    return CrystalOrientation(np.stack([first, np.cross(axis, first), axis], axis=-1))


_GAPS = [0.0, 1e-12, 1e-10, 1e-9, 1e-8, 1e-6, 1e-3]
"""Forward gaps of the sweep in units of omega / c, exactly zero first."""


@pytest.mark.parametrize("oblique", [False, True])
@pytest.mark.parametrize("gap", _GAPS)
def test_branches_are_flux_orthonormal_modes_at_every_forward_gap(gap, oblique):
    # SEP 8 section 7, V-M1 "the forward subspace where roots coincide", and section
    # 6.1: a uniaxial crystal (n_o = 1.5, n_e = 1.6) whose optic axis is tilted by
    # theta off the ordinary wave normal, theta chosen for the forward gap
    # n(theta) - n_o. At q = 0 the wave normal is lab z for both branches and the
    # gap is exact; the oblique case tilts the axis off the ordinary wave normal at
    # q = (0.2, -0.1) omega / c, where it is close to that value. The modes, their
    # flux and their flux orthogonality hold at rounding times cond at every gap,
    # including exactly zero: the solver has no switch between regimes.
    n_o, n_e = 1.5, 1.6
    sin_squared = (n_o**-2 - (n_o + gap) ** -2) / (n_o**-2 - n_e**-2)
    theta = np.arcsin(np.sqrt(sin_squared))
    k_x, k_y = (0.2 * _K0, -0.1 * _K0) if oblique else (0.0, 0.0)
    normal = np.array([k_x, k_y, np.sqrt(n_o**2 * _K0**2 - k_x**2 - k_y**2)])
    normal /= np.linalg.norm(normal)
    side = np.cross(normal, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side)
    axis = np.cos(theta) * normal + np.sin(theta) * side
    permittivity = uniaxial_medium(n_o, n_e).permittivity_lab(
        np.array(_OMEGA), _orientation_with_axis(axis)
    )
    branches = _solve(permittivity, k_x, k_y)
    for array in (branches.k_z, branches.electric, branches.magnetic):
        assert np.all(np.isfinite(array))
    if not oblique:
        assert_within(
            branches.k_z,
            np.array([n_o + gap, n_o]) * _K0,
            _EIGEN_ROUNDING * _conditioning(permittivity, k_x, k_y),
            what="roots",
        )
    _assert_plane_wave_modes(branches, permittivity, k_x, k_y)
    _assert_flux_orthonormal(branches, permittivity, k_x, k_y)


def test_forward_branches_are_selected_by_flux_where_both_roots_share_a_sign():
    # SEP 8 section 4.2 and 6.1, rule 1: a negative uniaxial crystal (BBO-like
    # indices) with its optic axis at 45 degrees in the xz plane. Just below the
    # extraordinary cutoff at k_x = sqrt(eps_zz) omega / c, both extraordinary roots
    # are positive and only one carries its flux forwards; the ordinary roots stay
    # propagating up to k_x = n_o omega / c, beyond the scan.
    n_o, n_e = 2.0, 1.5
    orientation = CrystalOrientation.from_wave_normal(np.pi / 4, 0.0)
    permittivity = uniaxial_medium(n_o, n_e).permittivity_lab(
        np.array(_OMEGA), orientation
    )
    k_x = np.linspace(1.5, 1.77, 271) * _K0
    k_y = np.zeros_like(k_x)
    k_matrix, _ = berreman_matrices(permittivity, np.full_like(k_x, _OMEGA), k_x, k_y)
    roots, vectors = np.linalg.eig(k_matrix)
    flux = _flux_of_columns(vectors)
    ordinary = np.sqrt(n_o**2 * _K0**2 - k_x**2)
    is_ordinary = (
        np.minimum(np.abs(roots - ordinary[:, None]), np.abs(roots + ordinary[:, None]))
        <= 1e-6 * _K0
    )  # the ordinary roots are exact to rounding; e-roots stay away
    real = np.all(np.abs(np.imag(roots)) <= 1e-9 * _K0, axis=-1)
    # Exactly two extraordinary roots per sample, same sign, and separated well
    # beyond the margin: the samples at which the sign of k_z would pick wrongly.
    extraordinary = np.where(is_ordinary, np.nan, np.real(roots))
    assert np.all(np.sum(~is_ordinary, axis=-1) == 2)
    low = np.nanmin(extraordinary, axis=-1)
    high = np.nanmax(extraordinary, axis=-1)
    chosen = real & (low * high > 0.0) & (high - low > 10 * _SEPARATION_MARGIN * _K0)
    assert np.any(chosen), "no sample has two extraordinary roots of one sign"
    # The test's own flux names the forward extraordinary root.
    extraordinary_flux = np.where(is_ordinary, np.nan, flux)[chosen]
    candidates = extraordinary[chosen]
    forward_extraordinary = candidates[extraordinary_flux > 0.0]
    backward_extraordinary = candidates[extraordinary_flux < 0.0]
    assert (
        forward_extraordinary.shape == backward_extraordinary.shape == (np.sum(chosen),)
    )
    assert np.all(forward_extraordinary * backward_extraordinary > 0.0)

    branches = _solve(permittivity, k_x[chosen], k_y[chosen], _OMEGA)
    returned = np.sort(branches.k_z, axis=-1)
    expected = np.sort(
        np.stack([forward_extraordinary, ordinary[chosen]], axis=-1), axis=-1
    )
    conditioning = np.array([_conditioning(permittivity, k, 0.0) for k in k_x[chosen]])
    assert_within(
        returned,
        expected,
        # A root's error is absolute, eps cond ||K||, with ||K|| / (omega / c) in
        # the conditioning: scaled by omega / c, not by the root.
        _EIGEN_ROUNDING * conditioning[:, None] * _K0 * np.ones_like(expected),
        elementwise=True,
        what="forward roots",
    )
    poynting_z = 0.5 * (
        branches.electric[..., 0, :] * branches.magnetic[..., 1, :]
        - branches.electric[..., 1, :] * branches.magnetic[..., 0, :]
    )
    assert np.all(poynting_z > 0.0)


@given(sample=_biaxial_samples())
def test_every_branch_carries_the_vacuum_unit_flux(sample):
    # SEP 8 section 4.4, equal-flux normalisation: (1/2)(e_j x h_j)_z = eps0 c / 2.
    branches = _solve(sample.permittivity, sample.k_x, sample.k_y)
    e, h = branches.electric, branches.magnetic
    flux = 0.5 * (e[0] * h[1] - e[1] * h[0])
    # The normalisation, its square root and the product here: about twenty
    # roundings of terms no larger than the result times |e||h| / S_z, of order one.
    assert_within(flux, np.full(2, _UNIT_FLUX), gamma(32), what="branch flux")


@given(sample=_biaxial_samples())
def test_slow_branch_is_first(sample):
    # SEP 8 section 6.3, order: branch 0 is the slow branch, the larger k_z.
    branches = _solve(sample.permittivity, sample.k_x, sample.k_y)
    # Structural: the order is a sort, exact by construction.
    assert branches.k_z[0] >= branches.k_z[1]


def test_slow_branch_is_first_for_a_positive_uniaxial_crystal():
    # SEP 8 section 6.3, order. Normal to the axis of a positive crystal the
    # extraordinary wave (n_e > n_o) is
    # the slow one and its field lies along the axis, lab x here.
    orientation = CrystalOrientation.from_wave_normal(np.pi / 2, 0.0)
    permittivity = uniaxial_medium(1.6, 1.75).permittivity_lab(
        np.array(_OMEGA), orientation
    )
    branches = _solve(permittivity, 0.0, 0.0)
    assert branches.k_z[0] > branches.k_z[1]
    assert abs(branches.electric[0, 0]) > abs(branches.electric[1, 0])


@given(sample=_biaxial_samples())
def test_maps_are_real_eigenvectors_of_k(sample):
    # SEP 8 section 7, V-M4: the maps are real arrays, and each branch's real vector
    # psi_j = (e_x, e_y, Z0 h_x, Z0 h_y) is itself an eigenvector of the scaled K with
    # its own root, K psi_j = k_z,j psi_j: a real field that is the real part of a
    # complex eigenvector, or a real basis of the subspace not turned onto its
    # eigenvectors, is not.
    branches = _solve(sample.permittivity, sample.k_x, sample.k_y)
    for array in (branches.k_z, branches.electric, branches.magnetic):
        assert array.dtype == np.float64
    assert source_map(branches).dtype == np.float64
    _assert_ritz_residual(branches, sample.permittivity, sample.k_x, sample.k_y)


def _assert_ritz_residual(branches: ForwardBranches, permittivity, k_x, k_y) -> float:
    """Assert K psi_j = k_z,j psi_j per branch, at rounding times ||K||; the margin."""
    scaled, _ = scaled_berreman(permittivity, _OMEGA, k_x, k_y)
    psi = _psi(branches) * _SCALE[:, None]
    residual = scaled @ psi - psi * branches.k_z
    # The residual of a Ritz pair in a computed invariant subspace is the subspace's
    # error times ||K||, and Wedin's theorem bounds that error by the rounding of
    # (K - b_0)(K - b_1), a few eps ||K||^2, over its smaller nonzero singular value;
    # with the forward roots well above the backward ones (more than 2.4 omega / c in
    # the drawn samples, 2.26 omega / c on the axes below), the ratio is of order one
    # (measured at most 3.9 and 3.0 over 20 000 and 200 draws), so the residual is
    # rounding times ||K||: no cond(V) and no gap between the forward roots, which
    # test_branches_on_an_optic_axis_are_eigenvectors_of_k shows at a double root.
    # Per column, relative to |psi_j|.
    bound = _EIGEN_ROUNDING * np.linalg.norm(scaled, 2) * np.linalg.norm(psi, axis=0)
    error = np.linalg.norm(residual, axis=0)
    assert np.all(error <= bound)
    return float(np.max(error / bound))


def _on_axis_sample(seed: int) -> tuple[np.ndarray, float, float, float]:
    """Return a rotated biaxial crystal and the q of a wave vector on an optic axis.

    On an optic axis both forward indices equal the middle principal one exactly
    (``u_1 - u_2 = |eta_a - eta_c| sin(theta_1) sin(theta_2)`` vanishes), so with
    ``a`` the axis in the laboratory frame (``a_z > 0``) the wave vector
    ``n_mid (omega / c) a`` is a double forward root: ``q = n_mid (omega / c)
    (a_x, a_y)``. Returns the permittivity, ``k_x``, ``k_y`` and ``n_mid``.
    """
    rng = np.random.default_rng(seed)
    while True:
        indices = np.sort(rng.uniform(1.3, 2.5, 3))
        angles = (rng.uniform(0.0, np.pi), *rng.uniform(0.0, 2.0 * np.pi, 2))
        orientation = CrystalOrientation.from_wave_normal(*angles)
        medium = biaxial_medium(*rng.permutation(indices))
        principal = medium.principal_permittivity(np.asarray(_OMEGA))
        lab_axis = orientation.rotation @ optic_axes(principal)[0]
        lab_axis *= np.sign(lab_axis[2])
        # Within 37 degrees of lab z, so the root stays well above the backward ones.
        if min(np.diff(indices)) >= 0.05 and lab_axis[2] >= 0.8:
            break
    middle = float(indices[1])
    permittivity = medium.permittivity_lab(np.asarray(_OMEGA), orientation)
    k_x, k_y = middle * _K0 * lab_axis[:2]
    return permittivity, float(k_x), float(k_y), middle


@pytest.mark.parametrize("seed", range(8))
def test_branches_on_an_optic_axis_are_eigenvectors_of_k(seed):
    # SEP 8 section 7, V-M4 at the degeneracy: at an oblique q whose wave vector lies
    # on an optic axis the two forward roots coincide (n_mid each), so no single
    # eigenvector is determined (its condition number ||K|| / gap is unbounded); each
    # returned real vector is still an eigenvector of K at rounding times ||K||.
    # Measured over 200 seeds: the gap at most 0.039 and the residual 0.049 of their
    # bounds.
    permittivity, k_x, k_y, middle = _on_axis_sample(seed)
    branches = _solve(permittivity, k_x, k_y)
    # The roots: n_mid times the axis's a_z each, rounding apart (see _roots of
    # test_crystal_degeneracy: Ritz values, rounding times ||K||); the axis itself
    # and q carry a few roundings more.
    scaled, _ = scaled_berreman(permittivity, _OMEGA, k_x, k_y)
    rounding = _EIGEN_ROUNDING * np.linalg.norm(scaled, 2)
    assert abs(branches.k_z[0] - branches.k_z[1]) <= rounding
    expected = np.sqrt((middle * _K0) ** 2 - k_x**2 - k_y**2)
    assert_within(branches.k_z, np.full(2, expected), rounding, scale=1.0)
    _assert_ritz_residual(branches, permittivity, k_x, k_y)


@given(sample=_biaxial_samples())
def test_source_map_equals_the_projected_berreman_source(sample):
    # SEP 8 section 7, V-M5 (physics part): with the solver's forward vectors as the
    # first two columns of the eigenvector matrix and the backward ones as the rest,
    # the forward rows of its inverse times C are omega / (2 eps0 c) F_E^T.
    branches = _solve(sample.permittivity, sample.k_x, sample.k_y)
    _, c_matrix = scaled_berreman(sample.permittivity, _OMEGA, sample.k_x, sample.k_y)
    backward = _backward_vectors(sample.permittivity, sample.k_x, sample.k_y)
    full = np.concatenate([_psi(branches), backward], axis=-1)
    # Inverted in the scaled basis, where the columns are balanced: inv(W V) W.
    balanced = _SCALE[:, None] * full
    left = np.linalg.inv(balanced) * _SCALE[None, :]
    projected = (left @ c_matrix)[:2]
    expected = source_map(branches)
    bound = _EIGEN_ROUNDING * np.linalg.cond(balanced)
    assert_within(np.real(projected), expected, bound, what="L+ C")
    assert np.all(np.abs(np.imag(projected)) <= bound * np.linalg.norm(expected))


def test_left_vectors_from_the_flux_form_match_the_matrix_inverse_near_degeneracy():
    # SEP 8 section 7, V-M2 (physics part) and section 4.4: the left vectors
    # v_j^T G / (4 w_j) against the rows of the inverted eigenvector matrix, for a
    # weakly birefringent uniaxial crystal (n_e - n_o = 1e-6) at 45 degrees from
    # its axis, where the forward roots are about 1e-6 omega / c apart.
    n_o = 1.5
    orientation = CrystalOrientation.from_wave_normal(np.pi / 4, 0.6, 0.3)
    permittivity = uniaxial_medium(n_o, n_o + 1e-6).permittivity_lab(
        np.array(_OMEGA), orientation
    )
    branches = _solve(permittivity, 0.0, 0.0)
    psi = _psi(branches)
    full = np.concatenate([psi, _backward_vectors(permittivity, 0.0, 0.0)], axis=-1)
    balanced = _SCALE[:, None] * full
    inverse_rows = (np.linalg.inv(balanced) * _SCALE[None, :])[:2]
    flux_rows = psi.T @ FLUX_FORM / (4.0 * _UNIT_FLUX)
    gap = abs(branches.k_z[0] - branches.k_z[1])
    assert 1e-7 * _K0 < gap < 1e-6 * _K0  # near, not at, degeneracy
    bound = _EIGEN_ROUNDING * np.linalg.cond(balanced)
    assert_within(flux_rows, np.real(inverse_rows), bound, what="left vectors")


def test_scalar_limit_has_e_squared_one_over_n_and_the_scalar_prefactor():
    # SEP 8 section 7, V-M3 (physics set-up, section 4.4): isotropic, q = 0.
    # |e_j|^2 = 1/n, and a polarisation P along e_j drives branch j with
    # omega P / (2 eps0 c n) as the field E = e_j a_j sees it.
    n = 1.5
    branches = _solve(n**2 * np.eye(3), 0.0, 0.0)
    sources = source_map(branches)
    amplitude = 2.0e-3  # C/m^2, any value
    for j in range(2):
        e = branches.electric[:, j]
        size = np.linalg.norm(e)
        # The eigenvector, its normalisation and the norm here: a few tens of
        # roundings on quantities of order one ("exact to rounding").
        assert size**2 == pytest.approx(1.0 / n, rel=gamma(32), abs=0.0)
        drive = sources @ (amplitude * e / size)
        assert drive[j] * size == pytest.approx(
            _OMEGA * amplitude / (2.0 * EPS0 * C * n), rel=gamma(32), abs=0.0
        )


@given(sample=_biaxial_samples(), angle=st.floats(0.0, 2.0 * np.pi))
def test_observables_are_invariant_under_a_common_rotation_about_z(sample, angle):
    # SEP 8 section 7, V-A2: turning the crystal and q together about the lab z
    # axis leaves the roots unchanged and turns the fields as vectors. Compared: the
    # roots; the plane the two branch fields span, as its projector
    # F (F^T F)^-1 F^T; and each branch's electric and magnetic field, up to the
    # sign the solver leaves free.
    rotation = _rotation_about_z(angle)
    turned = CrystalOrientation(rotation @ sample.orientation.rotation)
    permittivity = biaxial_medium(*sample.indices).permittivity_lab(
        np.array(_OMEGA), turned
    )
    q = rotation[:2, :2] @ np.array([sample.k_x, sample.k_y])
    before = _solve(sample.permittivity, sample.k_x, sample.k_y)
    after = _solve(permittivity, q[0], q[1])
    # A single branch's field is an individual eigenvector of a possibly nearly
    # degenerate pair: its condition number is ||K|| / gap times that of the
    # subspace, and the rotation's own rounding (a few eps on eps and q, inside the
    # eigensolver's backward error) turns it by that much within the plane
    # (Davis-Kahan). V-M5 and V-M2 need no such factor: they use one solve's Ritz
    # pair, flux-orthonormal by construction. The factor is capped at
    # _GAP_FACTOR_CAP, a test value, by excluding samples within about 6e-4
    # omega / c of an optic axis's degeneracy, so the bound stays near 1e-9.
    scaled, _ = scaled_berreman(sample.permittivity, _OMEGA, sample.k_x, sample.k_y)
    gap = abs(before.k_z[0] - before.k_z[1])
    gap_factor = max(1.0, float(np.linalg.norm(scaled, 2)) / gap)
    assume(gap_factor <= _GAP_FACTOR_CAP)
    conditioning = _conditioning(sample.permittivity, sample.k_x, sample.k_y)
    rounding = _EIGEN_ROUNDING * conditioning
    assert_within(after.k_z, before.k_z, rounding, what="k_z")
    assert_within(
        _field_plane(after.electric),
        rotation @ _field_plane(before.electric) @ rotation.T,
        rounding,
        what="plane of the branch fields",
    )
    _assert_branch_fields_turned(before, after, rotation, rounding * gap_factor)


_GAP_FACTOR_CAP = 1e4
"""Largest ||K|| / gap admitted in the rotation test (a test value)."""


def _assert_branch_fields_turned(
    before: ForwardBranches, after: ForwardBranches, rotation: np.ndarray, bound
) -> float:
    """Assert each branch's e and h turn with `rotation`, up to one sign per branch."""
    worst = 0.0
    for j in range(2):
        expected_e = rotation @ before.electric[:, j]
        expected_h = rotation @ before.magnetic[:, j]
        sign = np.sign(expected_e @ after.electric[:, j])
        for actual, expected, name in (
            (after.electric[:, j], expected_e, "electric"),
            (after.magnetic[:, j], expected_h, "magnetic"),
        ):
            worst = max(
                worst,
                assert_within(
                    actual,
                    sign * expected,
                    bound,
                    what=f"{name} field of branch {j}",
                ),
            )
    return worst


def _field_plane(electric: np.ndarray) -> np.ndarray:
    """Return the orthogonal projector onto the span of the two branch fields."""
    return electric @ np.linalg.inv(electric.T @ electric) @ electric.T


def test_forward_branches_broadcast_over_leading_axes():
    # SEP 8 section 6.1, the mode solver, on a grid of samples at once.
    permittivity = np.stack(
        [np.diag([2.25, 2.4, 2.6]), np.diag([2.6, 2.25, 2.4])]
    ).reshape(2, 1, 3, 3)
    k_x = np.array([0.0, 0.2, -0.3]) * _K0
    branches = _solve(permittivity, k_x, 0.1 * _K0)
    assert branches.k_z.shape == (2, 3, 2)
    assert branches.electric.shape == (2, 3, 3, 2)
    assert branches.magnetic.shape == (2, 3, 3, 2)
    assert source_map(branches).shape == (2, 3, 2, 3)
    for i in range(2):
        for j in range(3):
            single = _solve(permittivity[i, 0], k_x[j], 0.1 * _K0)
            # Exact: the batched eigensolver calls LAPACK on each matrix as the
            # single call does, so every operation is the same.
            assert np.array_equal(branches.k_z[i, j], single.k_z)
            assert np.array_equal(branches.electric[i, j], single.electric)
            assert np.array_equal(branches.magnetic[i, j], single.magnetic)


def test_a_failed_cholesky_step_is_refused_naming_the_sample(monkeypatch):
    # Not a statement of SEP 8: the Cholesky step of the Ritz projection needs the
    # forward subspace's flux Gram matrix positive definite, which separated,
    # propagating roots guarantee. A subspace of negative flux, put in place of the
    # solver's, makes it fail: the failure is a CrystalError naming the sample, not
    # NumPy's LinAlgError.
    negative = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [-1.0, 0.0]])

    def _negative_subspace(scaled, backward_roots):
        return np.broadcast_to(negative, (scaled.shape[0], 4, 2))

    monkeypatch.setattr(branches_module, "_forward_subspace", _negative_subspace)
    with pytest.raises(
        CrystalError,
        match=r"flux Gram matrix of the forward subspace must be positive definite, "
        r"got a smallest eigenvalue of -2\.0 at omega=",
    ):
        _solve(2.25 * np.eye(3), 0.0, 0.0)


def test_forward_branches_compare_and_hash_by_identity():
    # Not a statement of SEP 8: a table holds arrays, whose == has no single truth
    # value, so two tables compare by identity, as CrystalMedium does, and can be
    # held in sets and as dictionary keys.
    first = _solve(2.25 * np.eye(3), 0.0, 0.0)
    second = _solve(2.25 * np.eye(3), 0.0, 0.0)
    alias = first
    assert first == alias
    assert first != second
    assert hash(first) == hash(alias)
    assert len({first, second}) == 2


def test_forward_branches_are_read_only():
    # Not a statement of SEP 8: the solver's results are immutable, so that a
    # consumer cannot change another's tables in place.
    branches = _solve(2.25 * np.eye(3), 0.0, 0.0)
    for array in (branches.k_z, branches.electric, branches.magnetic):
        assert not array.flags.writeable
    with pytest.raises(FrozenInstanceError):
        branches.k_z = np.zeros(2)  # pyright: ignore[reportAttributeAccessIssue]


def _names_the_sample(omega: float, k_x: float, k_y: float) -> str:
    return (
        rf".*omega={re.escape(repr(omega))}.*k_x={re.escape(repr(k_x))}"
        rf".*k_y={re.escape(repr(k_y))}"
    )


def test_evanescent_sample_is_refused_by_name():
    # SEP 8 sections 4.5 (mask condition 2) and 6.1, rule 1. Beyond |q| = n omega / c
    # both forward roots of an isotropic medium are
    # evanescent; the first sample is fine, so the message must name the second.
    k_x = np.array([0.0, 1.6 * _K0])
    k_y = np.array([0.0, 0.25 * _K0])
    with pytest.raises(
        CrystalError,
        match="evanescent" + _names_the_sample(_OMEGA, float(k_x[1]), float(k_y[1])),
    ):
        _solve(2.25 * np.eye(3), k_x, k_y, np.full(2, _OMEGA))


def test_unseparated_forward_and_backward_pairs_are_refused_by_name():
    # SEP 8 sections 4.5 (mask condition 3) and 6.1, rule 1. Just below cutoff in an
    # isotropic medium the roots are +-0.0055 omega / c:
    # separated by 0.011 omega / c, below this test's margin of 0.1 omega / c.
    k_x = np.array([0.0, 1.49999 * _K0])
    k_y = np.zeros(2)
    with pytest.raises(
        CrystalError,
        match="separated" + _names_the_sample(_OMEGA, float(k_x[1]), 0.0),
    ):
        forward_branches(
            2.25 * np.eye(3),
            np.full(2, _OMEGA),
            k_x,
            k_y,
            separation_margin=0.1,
        )


def _wave_equation_roots_and_flux_signs(permittivity, k_x, k_y):
    """Return the real roots k_z (units of omega / c) and the signs of their S_z.

    Independent of the Berreman system: a plane wave exp(i k . r) obeys
    (k k^T - |k|^2 1 + (omega / c)^2 eps) e = 0, whose determinant is a quartic in
    k_z, fitted exactly through five points; e is the null vector at each root and
    S_z is (e x h)_z with h proportional to k x e by a positive factor.
    """
    unit = np.array([k_x, k_y, 0.0]) / _K0

    def wave_matrix(k_z):
        k = unit + np.array([0.0, 0.0, k_z])
        return np.outer(k, k) - (k @ k) * np.eye(3) + permittivity

    points = np.linspace(-3.0, 3.0, 5)
    quartic = np.polyfit(points, [np.linalg.det(wave_matrix(x)) for x in points], 4)
    roots = np.sort(np.roots(quartic).real)[::-1]
    signs = []
    for k_z in roots:
        e = np.linalg.svd(wave_matrix(k_z))[2][-1]
        h = np.cross(unit + np.array([0.0, 0.0, k_z]), e)
        signs.append(np.sign(e[0] * h[1] - e[1] * h[0]))
    return roots, np.array(signs)


def _section_4_5_example() -> tuple[np.ndarray, float]:
    """Return the permittivity and k_x (rad/m) of the signed-separation example of 4.5.

    Principal indices (1.3, 1.9, 2.5), principal axis 2 along lab y, and an optic axis
    (at angle V from principal axis 3 in the 1-3 plane) turned to 0.2 rad past lab x
    in the xz plane, at k_x = 1.8811 omega / c.
    """
    n1, n2, n3 = 1.3, 1.9, 2.5
    optic_axis = np.arctan((n3 / n1) * np.sqrt((n2**2 - n1**2) / (n3**2 - n2**2)))
    turn = np.pi / 2 - optic_axis + 0.2
    about_y = np.array(
        [
            [np.cos(turn), 0.0, np.sin(turn)],
            [0.0, 1.0, 0.0],
            [-np.sin(turn), 0.0, np.cos(turn)],
        ]
    )
    permittivity = biaxial_medium(n1, n2, n3).permittivity_lab(
        np.array(_OMEGA), CrystalOrientation(about_y)
    )
    return permittivity, 1.8811 * _K0


def test_a_forward_root_below_a_backward_one_is_refused_by_name():
    # SEP 8 sections 4.2 and 6.1, rule 1: in a biaxial crystal the forward roots need
    # not be the two largest. In the example of section 4.5 the four real roots are,
    # from the top, +0.2673 (forward), -0.2673 (backward), -0.4227 (forward),
    # -1.6421 (backward): taking the two largest would pair a forward with a
    # backward root. By flux the separation is -0.4227 - (-0.2673) < 0, so the
    # sample is refused.
    permittivity, k_x = _section_4_5_example()
    roots, signs = _wave_equation_roots_and_flux_signs(permittivity, k_x, 0.0)
    # The quoted roots are rounded to four decimals.
    assert roots == pytest.approx([0.2673, -0.2673, -0.4227, -1.6421], abs=1e-4)
    assert list(signs) == [1.0, -1.0, 1.0, -1.0]
    with pytest.raises(
        CrystalError, match="separated" + _names_the_sample(_OMEGA, k_x, 0.0)
    ):
        _solve(permittivity, k_x, 0.0)


def test_an_empty_batch_returns_empty_branches():
    # SEP 8 section 6.1, the mode solver, on a grid with no samples.
    branches = _solve(np.zeros((0, 3, 3)), np.zeros(0), np.zeros(0), np.zeros(0))
    assert branches.k_z.shape == (0, 2)
    assert branches.electric.shape == branches.magnetic.shape == (0, 3, 2)
    assert branches.omega.shape == branches.k_x.shape == branches.k_y.shape == (0,)
    assert source_map(branches).shape == (0, 2, 3)


_NOT_SYMMETRIC = np.diag([2.25, 2.4, 2.6]) + np.array(
    [[0.0, 1e-12, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
)


@pytest.mark.parametrize(
    ("permittivity", "margin", "message"),
    [
        (_NOT_SYMMETRIC, 1e-3, "permittivity must be exactly symmetric"),
        (np.full((3, 3), np.nan), 1e-3, "permittivity must be finite"),
        (np.diag([2.25, -1.0, 2.25]), 1e-3, "permittivity must be positive definite"),
        (2.25 * np.eye(3), 0.0, "separation_margin must be finite and positive"),
        (2.25 * np.eye(3), -1.0, "separation_margin must be finite and positive"),
        (2.25 * np.eye(3), np.nan, "separation_margin must be finite and positive"),
    ],
)
def test_forward_branches_refuse_malformed_arguments(permittivity, margin, message):
    # SEP 8 section 4.2 (a real symmetric, positive definite eps) and Appendix E (the
    # separation margin is the caller's). Called past the test session's annotation
    # checks, as production calls it.
    with pytest.raises(CrystalError, match=message):
        unchecked(forward_branches)(
            permittivity,
            np.asarray(_OMEGA),
            np.asarray(0.0),
            np.asarray(0.0),
            separation_margin=margin,
        )


@pytest.mark.parametrize(
    ("omega", "k_x", "k_y"),
    [
        (_OMEGA, 0.1 * _K0, -0.2 * _K0),
        (
            _OMEGA * np.array([[0.9], [1.0], [1.1]]),
            np.array([0.0, 0.2, -0.3]) * _K0,
            0.1 * _K0,
        ),
    ],
    ids=["scalar", "broadcast"],
)
def test_branch_table_records_where_it_was_solved(omega, k_x, k_y):
    # SEP 8 sections 4.4 and 6.1: a table carries the omega and q = (k_x, k_y) it was
    # solved at, so that its maps cannot be read at another frequency. Exact: the
    # recorded arrays are the inputs broadcast, with no arithmetic on them.
    permittivity = np.diag([2.25, 2.4, 2.6])
    # The caller's own arrays, which it changes after the solve below.
    inputs = {
        "omega": np.array(omega, dtype=np.float64),
        "k_x": np.array(k_x, dtype=np.float64),
        "k_y": np.array(k_y, dtype=np.float64),
    }
    branches = _solve(permittivity, inputs["k_x"], inputs["k_y"], inputs["omega"])
    leading = np.broadcast_shapes(np.shape(omega), np.shape(k_x), np.shape(k_y))
    assert branches.k_z.shape == (*leading, 2)
    for name, value in (("omega", omega), ("k_x", k_x), ("k_y", k_y)):
        recorded = getattr(branches, name)
        assert recorded.shape == leading, name
        assert recorded.dtype == np.float64, name
        assert np.array_equal(recorded, np.broadcast_to(value, leading)), name
        assert not recorded.flags.writeable, name
    # The table holds copies: changing the caller's arrays leaves it as solved.
    for array in inputs.values():
        array[...] = 2.0 * array + 1.0
    for name, value in (("omega", omega), ("k_x", k_x), ("k_y", k_y)):
        assert np.array_equal(getattr(branches, name), np.broadcast_to(value, leading))


def test_source_map_takes_its_frequency_from_the_table():
    # SEP 8 section 4.4: S = omega / (2 eps0 c) F_E^T with the omega of each sample's
    # own table. Every sample has its own frequency here, so a map read at any one
    # frequency differs. Exact: the same one division and one product per entry.
    rng = np.random.default_rng(7)
    n_samples = 6
    permittivity = np.diag([2.25, 2.4, 2.6])
    omega = _OMEGA * rng.uniform(0.8, 1.2, size=n_samples)
    k_x, k_y = rng.uniform(-0.3, 0.3, size=(2, n_samples)) * _K0
    branches = _solve(permittivity, k_x, k_y, omega)
    expected = (
        omega[..., None, None]
        / (2.0 * EPS0 * C)
        * np.swapaxes(branches.electric, -1, -2)
    )
    assert np.array_equal(source_map(branches), expected)


@pytest.mark.parametrize(
    ("omega", "message"),
    [
        (
            np.array([_OMEGA, 0.0]),
            r"branches.omega must be positive, got 0\.0 rad/s at sample \(1,\)$",
        ),
        (
            np.full(2, -_OMEGA),
            "branches.omega must be positive, got "
            + re.escape(repr(-_OMEGA))
            + r" rad/s at sample \(0,\)$",
        ),
        (np.array([_OMEGA, np.nan]), "branches.omega must be finite"),
        (np.full(3, _OMEGA), r"branches.omega must have shape \(2,\), got \(3,\)"),
    ],
    ids=["zero", "negative", "nan", "shape"],
)
def test_source_map_refuses_a_hand_built_table_with_a_bad_frequency(omega, message):
    # SEP 8 section 4.4: the map is evaluated at the table's own frequency, which must
    # be a real, finite, positive omega per sample of the table.
    solved = _solve(2.25 * np.eye(3), np.zeros(2), np.zeros(2), np.full(2, _OMEGA))
    branches = ForwardBranches(
        k_z=solved.k_z,
        electric=solved.electric,
        magnetic=solved.magnetic,
        omega=omega,
        k_x=solved.k_x,
        k_y=solved.k_y,
    )
    with pytest.raises(CrystalError, match=message):
        source_map(branches)


# The sample mask (SEP 8 section 4.5, conditions 2 and 3; section 6.1, rule 1).

_NEAR_CUTOFF_ROOT = 0.05
"""k_z / (omega / c) of the near-cutoff isotropic sample of the mask tests."""


def _isotropic_mask_samples() -> tuple[np.ndarray, np.ndarray]:
    """Return eps and k_x (rad/m) of three samples of an isotropic medium, n = 1.5.

    At k_x = 0 both forward roots are 1.5 omega / c; at the second k_x the roots are
    +-0.05 omega / c (signed separation 0.1); at k_x = 1.6 omega / c, beyond
    n omega / c, every root is evanescent.
    """
    near = np.sqrt(1.5**2 - _NEAR_CUTOFF_ROOT**2)
    return 1.5**2 * np.eye(3), np.array([0.0, near, 1.6]) * _K0


def _mask(permittivity, k_x, k_y, *, margin: float, cutoff: float) -> MaskedBranches:
    k_x = np.asarray(k_x)
    return masked_branches(
        permittivity,
        np.full(k_x.shape, _OMEGA),
        k_x,
        np.broadcast_to(np.asarray(k_y), k_x.shape),
        separation_margin=margin,
        cutoff_fraction=cutoff,
    )


def _assert_same_table(actual: ForwardBranches, expected: ForwardBranches) -> None:
    for name in ("k_z", "electric", "magnetic", "omega", "k_x", "k_y"):
        assert np.array_equal(getattr(actual, name), getattr(expected, name)), name


def test_masked_branches_equal_forward_branches_where_admitted():
    # SEP 8 section 4.5: on the mask the field map is the mode solver's (section 6.1).
    # Exact: both run one core, and the batched LAPACK calls treat each matrix as a
    # single call does, so every operation on an admitted sample is the same.
    permittivity = np.diag([2.25, 2.4, 2.6])
    k_x = np.array([0.0, 0.2, -0.3, 0.45]) * _K0
    # Every forward root here is above 1.2 omega / c, so a cutoff fraction of zero
    # removes none.
    masked = _mask(permittivity, k_x, 0.1 * _K0, margin=_SEPARATION_MARGIN, cutoff=0.0)
    assert np.all(masked.admitted)
    assert np.all(masked.reason == BRANCH_ADMITTED)
    _assert_same_table(masked.branches, _solve(permittivity, k_x, 0.1 * _K0))

    # A mixed batch: each admitted sample equals the solver called on it alone.
    isotropic, mixed = _isotropic_mask_samples()
    mixed = np.concatenate([mixed, [0.3 * _K0]])
    # Test values: a margin of 0.2 omega / c puts the near-cutoff sample off the mask.
    masked = _mask(isotropic, mixed, 0.0, margin=0.2, cutoff=0.01)
    assert list(masked.admitted) == [True, False, False, True]
    for index in np.flatnonzero(masked.admitted):
        alone = forward_branches(
            isotropic,
            np.asarray(_OMEGA),
            np.asarray(mixed[index]),
            np.asarray(0.0),
            separation_margin=0.2,
        )
        for name in ("k_z", "electric", "magnetic"):
            assert np.array_equal(
                getattr(masked.branches, name)[index], getattr(alone, name)
            ), name


@pytest.mark.parametrize(
    ("cutoff", "margin", "near_cutoff"),
    [
        # Test values. The near-cutoff roots are +-0.05 omega / c, signed separation
        # 0.1 omega / c; the rounding of those roots is some 1e-16 omega / c, far
        # from every threshold here.
        (0.1, 0.05, BRANCH_BELOW_CUTOFF),
        (0.1, 0.2, BRANCH_BELOW_CUTOFF),  # below both: the cutoff comes first
        (0.01, 0.2, BRANCH_CROWDED),
        (0.01, 0.05, BRANCH_ADMITTED),
    ],
)
def test_masked_branches_report_each_reason_in_order(cutoff, margin, near_cutoff):
    # SEP 8 section 4.5, conditions 2 and 3, and section 6.1, rule 1: an evanescent
    # forward root first, then a forward root at or below the cutoff fraction, then
    # a separation below the margin.
    permittivity, k_x = _isotropic_mask_samples()
    masked = _mask(permittivity, k_x, 0.0, margin=margin, cutoff=cutoff)
    expected = [BRANCH_ADMITTED, near_cutoff, BRANCH_EVANESCENT]
    assert list(masked.reason) == expected
    assert list(masked.admitted) == [reason == BRANCH_ADMITTED for reason in expected]


def test_masked_branches_put_a_forward_root_below_zero_off_the_mask():
    # SEP 8 section 4.5, condition 2, with the cutoff fraction defined as a bound on
    # each forward root k_z,j: a forward-flux root with negative k_z is off the mask
    # at every cutoff fraction f >= 0, while forward_branches, which has no cutoff,
    # admits it where it is separated.
    #
    # The example of section 4.5: its forward roots are +0.2673 and -0.4227
    # omega / c, so it is below the cutoff (and forward_branches refuses it for its
    # negative separation, which the mask reports second).
    permittivity, k_x = _section_4_5_example()
    for cutoff in (0.0, 0.5):  # test values
        masked = _mask(permittivity, k_x, 0.0, margin=_SEPARATION_MARGIN, cutoff=cutoff)
        assert masked.reason == BRANCH_BELOW_CUTOFF
    with pytest.raises(CrystalError, match="separated"):
        _solve(permittivity, k_x, 0.0)

    # A tilted uniaxial crystal near cutoff: n_o = 2, n_e = 1.5, the optic axis at
    # 45 degrees in the xz plane, so eps_xx = eps_zz = 3.125, eps_xz = 0.875 and
    # eps_xx eps_zz - eps_xz^2 = n_o^2 n_e^2 = 9. In units of omega / c the
    # extraordinary waves obey eps_xx k_x^2 + 2 eps_xz k_x k_z + eps_zz k_z^2 = 9;
    # at k_x = 1.75 that is 3.125 k_z^2 + 3.0625 k_z + 0.5703125 = 0, with the
    # roots -0.25 and -0.73. The axial group velocity is the k_z derivative of the
    # left side, 6.25 k_z + 3.0625: +1.5625 at -0.25, so that root carries its flux
    # forwards with a negative k_z. The ordinary roots are +-sqrt(4 - 1.75^2).
    orientation = CrystalOrientation.from_wave_normal(np.pi / 4, 0.0)
    tilted = uniaxial_medium(2.0, 1.5).permittivity_lab(np.array(_OMEGA), orientation)
    k_x = 1.75 * _K0
    admitted = _solve(tilted, k_x, 0.0)
    expected = np.array([np.sqrt(4.0 - 1.75**2), -0.25]) * _K0
    assert_within(
        admitted.k_z,
        expected,
        _EIGEN_ROUNDING * _conditioning(tilted, k_x, 0.0),
        what="forward roots of the tilted uniaxial sample",
    )
    for cutoff in (0.0, 0.5):  # test values
        masked = _mask(tilted, k_x, 0.0, margin=_SEPARATION_MARGIN, cutoff=cutoff)
        assert masked.reason == BRANCH_BELOW_CUTOFF
        assert not masked.admitted


def test_masked_branches_leave_no_field_and_no_nan_off_the_mask():
    # SEP 8 section 4.5: off M, F_E = 0, and the table still records where each
    # sample was solved. Every array is finite and read-only.
    permittivity, k_x = _isotropic_mask_samples()
    k_x = np.concatenate([k_x, [3.0 * _K0, -0.2 * _K0]])
    # Test values: the near-cutoff sample is below the cutoff here.
    masked = _mask(permittivity, k_x, 0.1 * _K0, margin=_SEPARATION_MARGIN, cutoff=0.1)
    assert list(masked.admitted) == [True, False, False, False, True]
    assert masked.admitted.dtype == np.bool_
    assert masked.reason.dtype == np.uint8
    table = masked.branches
    for name in ("k_z", "electric", "magnetic"):
        array = getattr(table, name)
        assert np.all(np.isfinite(array)), name
        assert np.all(array[~masked.admitted] == 0.0), name
    assert np.all(table.k_z[masked.admitted] > 0.0)
    assert np.array_equal(table.omega, np.full(5, _OMEGA))
    assert np.array_equal(table.k_x, k_x)
    assert np.array_equal(table.k_y, np.full(5, 0.1 * _K0))
    for array in (masked.admitted, masked.reason, *(vars(table).values())):
        assert not array.flags.writeable
    for array in (masked.admitted, masked.reason):
        assert array.base is None or not array.base.flags.writeable
    with pytest.raises(FrozenInstanceError):
        masked.admitted = np.ones(5, dtype=bool)  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize(
    "k_x",
    [np.array([1.6, 2.0, 3.0]) * _K0, np.array(1.6 * _K0)],
    ids=["batch", "zero-dimensional"],
)
def test_masked_branches_with_no_admitted_sample_return_zeros(k_x):
    # SEP 8 section 4.5: a batch wholly off the mask, every forward root evanescent,
    # comes back as zeros and reasons, with no linear-algebra error on an empty set of
    # admitted samples and no NaN; zero-dimensional inputs give zero-dimensional
    # arrays.
    masked = _mask(2.25 * np.eye(3), k_x, 0.0, margin=_SEPARATION_MARGIN, cutoff=0.0)
    shape = k_x.shape
    assert masked.admitted.shape == masked.reason.shape == shape
    assert not np.any(masked.admitted)
    assert np.all(masked.reason == BRANCH_EVANESCENT)
    table = masked.branches
    assert table.k_z.shape == (*shape, 2)
    assert table.electric.shape == table.magnetic.shape == (*shape, 3, 2)
    for name in ("k_z", "electric", "magnetic"):
        assert np.all(getattr(table, name) == 0.0), name
    assert np.array_equal(table.k_x, k_x)
    assert source_map(table).shape == (*shape, 2, 3)


@pytest.mark.parametrize(
    ("permittivity", "margin", "cutoff", "message"),
    [
        (_NOT_SYMMETRIC, 1e-3, 0.0, "permittivity must be exactly symmetric"),
        (2.25 * np.eye(3), 0.0, 0.0, "separation_margin must be finite and positive"),
        (
            2.25 * np.eye(3),
            1e-3,
            -1e-3,
            r"cutoff_fraction must be finite and non-negative, got -0\.001",
        ),
        (2.25 * np.eye(3), 1e-3, np.nan, "cutoff_fraction must be finite"),
        (2.25 * np.eye(3), 1e-3, np.inf, "cutoff_fraction must be finite"),
    ],
    ids=["asymmetric", "margin", "negative", "nan", "infinite"],
)
def test_masked_branches_refuse_malformed_arguments_for_the_whole_call(
    permittivity, margin, cutoff, message
):
    # SEP 8 section 4.2 (a real symmetric, positive definite eps) and Appendix E (the
    # cutoff fraction and margin are the caller's, in units of omega / c): refused for
    # the whole call, never per sample. Called past the annotation checks.
    with pytest.raises(CrystalError, match=message):
        unchecked(masked_branches)(
            permittivity,
            np.asarray(_OMEGA),
            np.asarray(0.0),
            np.asarray(0.0),
            separation_margin=margin,
            cutoff_fraction=cutoff,
        )


def test_masked_branches_name_a_failed_cholesky_step_on_an_admitted_sample(
    monkeypatch,
):
    # Not a statement of SEP 8: as forward_branches does, an unreachable failure of
    # the Ritz step on an admitted sample is a CrystalError naming it, not NumPy's
    # LinAlgError. The evanescent first sample is not part of the Ritz step, so the
    # second is named.
    negative = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [-1.0, 0.0]])

    def _negative_subspace(scaled, backward_roots):
        return np.broadcast_to(negative, (scaled.shape[0], 4, 2))

    monkeypatch.setattr(branches_module, "_forward_subspace", _negative_subspace)
    k_x = np.array([1.6, 0.2]) * _K0
    with pytest.raises(
        CrystalError,
        match=r"flux Gram matrix of the forward subspace must be positive definite"
        + _names_the_sample(_OMEGA, float(k_x[1]), 0.0),
    ):
        _mask(2.25 * np.eye(3), k_x, 0.0, margin=_SEPARATION_MARGIN, cutoff=0.0)


class _TiltedUniaxial(NamedTuple):
    """A negative uniaxial crystal, optic axis at theta from lab z in the xz plane."""

    n_o: float
    n_e: float
    theta: float
    k_x: float
    k_y: float

    @property
    def permittivity(self) -> np.ndarray:
        return uniaxial_medium(self.n_o, self.n_e).permittivity_lab(
            np.array(_OMEGA), CrystalOrientation.from_wave_normal(self.theta, 0.0)
        )


@st.composite
def _mask_samples(draw) -> tuple[_Sample | _TiltedUniaxial, float, float]:
    # Three kinds of sample, so that every reason and both signs of the smaller
    # forward root occur (the counts are reported through hypothesis.event):
    # - "wide": a rotated biaxial sample with |q| up to 3 omega / c, beyond every
    #   index: admitted, evanescent and below-cutoff samples.
    # - "near index": |q| = n_i (1 - delta) omega / c for a principal index n_i and
    #   a small delta, near where some pairs of roots meet.
    # - "tilted": a negative uniaxial crystal (n_e < n_o) with its optic axis at
    #   theta in the xz plane. Its extraordinary waves obey
    #   eps_xx k_x^2 + 2 eps_xz k_x k_z + eps_zz k_z^2 = n_o^2 n_e^2, real up to the
    #   turning point k_x^2 = eps_zz (omega / c)^2, where both roots are
    #   -eps_xz k_x / eps_zz: just below it the pair is crowded, with both roots of
    #   one sign, negative for one sign of k_x (a forward root with k_z < 0, which
    #   forward_branches admits when the pair is separated) and positive for the
    #   other. sqrt(eps_zz) < n_o keeps the ordinary pair propagating.
    # The cutoff fraction is a test value: zero for half the draws, so that a pair of
    # small positive roots reaches the separation test, else up to 2, above many of
    # the roots (at most 2.5 omega / c), so that the cutoff decides often. The
    # separation margin is a test value up to 0.3 omega / c, so that crowded pairs
    # are common near every turning point.
    cutoff = draw(st.one_of(st.just(0.0), st.floats(0.0, 2.0)))
    margin = draw(st.floats(_SEPARATION_MARGIN, 0.3))
    # Tilted samples are three in five draws: they alone give crowded pairs and
    # forward roots below zero often.
    kind = draw(st.sampled_from(["wide", "near index", "tilted", "tilted", "tilted"]))
    # Log-uniform delta reaches the meeting points; the uniform part keeps pairs well
    # separated, where forward_branches admits a forward root below zero.
    delta = draw(
        st.one_of(st.floats(-8.0, -1.0).map(lambda x: 10.0**x), st.floats(0.01, 0.1))
    )
    azimuth = draw(st.floats(0.0, 2.0 * np.pi))
    if kind == "tilted":
        n_o = draw(st.floats(1.6, 2.5))
        n_e = n_o - draw(st.floats(0.1, 0.5))
        theta = draw(st.floats(0.2, 1.4))
        eps_zz = n_o**2 * np.sin(theta) ** 2 + n_e**2 * np.cos(theta) ** 2
        side = draw(st.sampled_from([1.0, -1.0]))
        k_x = side * np.sqrt(eps_zz) * (1.0 - delta) * _K0
        return _TiltedUniaxial(n_o, n_e, theta, k_x, 0.0), cutoff, margin
    sample = draw(_biaxial_samples())
    if kind == "wide":
        radius = draw(st.floats(0.0, 3.0)) * _K0
    else:
        radius = draw(st.sampled_from(sample.indices)) * (1.0 - delta) * _K0
    k_x, k_y = radius * np.cos(azimuth), radius * np.sin(azimuth)
    return sample._replace(k_x=k_x, k_y=k_y), cutoff, margin


_TURNING_POINT = np.sqrt(3.125) * (1.0 - 1e-6) * _K0
"""Just below the extraordinary turning point k_x = sqrt(eps_zz) omega / c, in rad/m, of
the tilted crystal n_o = 2, n_e = 1.5, theta = pi / 4 (eps_zz = 3.125)."""


# Every case, pinned so that each run has it whatever the random draws give (cutoff
# fractions and margins are test values): admitted; evanescent; a crowded pair of
# positive roots; a crowded pair of negative roots (refused for separation, below
# the cutoff); a forward root k_z = -0.25 omega / c that forward_branches admits.
@example(drawn=(_Sample((1.5, 1.6, 1.7), (0.0, 0.0, 0.0), 0.2 * _K0, 0.0), 0.0, 1e-3))
@example(drawn=(_Sample((1.5, 1.6, 1.7), (0.0, 0.0, 0.0), 3.0 * _K0, 0.0), 0.0, 1e-3))
@example(drawn=(_TiltedUniaxial(2.0, 1.5, np.pi / 4, -_TURNING_POINT, 0.0), 0.0, 0.1))
@example(drawn=(_TiltedUniaxial(2.0, 1.5, np.pi / 4, _TURNING_POINT, 0.0), 0.0, 0.1))
@example(drawn=(_TiltedUniaxial(2.0, 1.5, np.pi / 4, 1.75 * _K0, 0.0), 0.0, 1e-3))
@given(drawn=_mask_samples())
def test_masked_branches_admit_exactly_what_the_solver_admits_above_the_cutoff(drawn):
    # SEP 8 section 4.5, conditions 2 and 3, and section 6.1, rule 1: a sample is on
    # the mask exactly when forward_branches accepts it alone and its smaller forward
    # root is above the cutoff fraction times omega / c, and each sample off the mask
    # carries the reason the solver's refusal or its root gives.
    sample, cutoff, margin = drawn
    masked = _mask(
        sample.permittivity, sample.k_x, sample.k_y, margin=margin, cutoff=cutoff
    )
    event(f"reason {int(masked.reason)}")
    try:
        alone = forward_branches(
            sample.permittivity,
            np.asarray(_OMEGA),
            np.asarray(sample.k_x),
            np.asarray(sample.k_y),
            separation_margin=margin,
        )
    except CrystalError as error:
        assert not masked.admitted
        if "evanescent" in str(error):
            assert masked.reason == BRANCH_EVANESCENT
        else:
            assert "separated" in str(error)
            # The root the mask compares, from the core both functions share: the
            # same arithmetic as the mask's, so the comparison is exact.
            roots = branches_module._classified_roots(
                sample.permittivity,
                np.asarray(_OMEGA),
                np.asarray(sample.k_x),
                np.asarray(sample.k_y),
            )
            smaller = np.min(roots.forward_roots, axis=-1) / (roots.omega / C)
            below = bool(smaller[0] <= cutoff)
            event("refused for separation, " + ("below cutoff" if below else "crowded"))
            assert masked.reason == (BRANCH_BELOW_CUTOFF if below else BRANCH_CROWDED)
    else:
        smallest = float(np.min(alone.k_z))
        if smallest <= 0.0:
            event("admitted by forward_branches with a forward k_z <= 0")
        # The mask compares the eigensolver's root and the solver returns the Ritz
        # value; they differ by at most the eigenproblem's rounding times its
        # condition number, so a draw that close to the cutoff is not decided here.
        window = _EIGEN_ROUNDING * _conditioning(
            sample.permittivity, sample.k_x, sample.k_y
        )
        assume(abs(smallest - cutoff * _K0) > window * _K0)
        above = smallest > cutoff * _K0
        assert bool(masked.admitted) == above
        assert masked.reason == (BRANCH_ADMITTED if above else BRANCH_BELOW_CUTOFF)


def test_masked_branches_cutoff_is_inclusive_at_the_computed_root():
    # SEP 8 section 4.5, condition 2 (a root must lie above the cutoff, so one at it
    # is off the mask):
    # a cutoff fraction equal to the computed smaller forward root, over omega / c,
    # puts the sample off the mask, and the next float below it admits it. The root
    # is taken from the private core in the mask's own arithmetic, not as a literal:
    # isotropic n = 1.5 at q = 0 computes it as 1.4999999999999998, not 1.5.
    permittivity = 1.5**2 * np.eye(3)
    roots = branches_module._classified_roots(
        permittivity, np.asarray(_OMEGA), np.asarray(0.0), np.asarray(0.0)
    )
    root = float(np.min(roots.forward_roots, axis=-1)[0] / (roots.omega[0] / C))
    assert abs(root - 1.5) <= gamma(64) * 1.5  # the root it should be, to rounding
    at = _mask(permittivity, 0.0, 0.0, margin=_SEPARATION_MARGIN, cutoff=root)
    below = _mask(
        permittivity,
        0.0,
        0.0,
        margin=_SEPARATION_MARGIN,
        cutoff=float(np.nextafter(root, 0.0)),
    )
    assert at.reason == BRANCH_BELOW_CUTOFF
    assert below.reason == BRANCH_ADMITTED
