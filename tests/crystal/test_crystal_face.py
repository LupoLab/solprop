# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The face maps per plane wave against closed forms and a 4 x 4 solve (SEP 62).

The checks of SEP 62 section 7: V1 (reflectionless isotropic face), V2 (Snell per
branch, uniaxial and biaxial), V3 (Fresnel isotropic limit against Byrnes' Convention
A), V4 (flux balance, uniaxial and biaxial, off the principal planes) and V5 (the
continuity of the tangential field, and the 2 x 2 overlap against the 4 x 4 Berreman
systems, built here from the eigensolver's full basis, backward pair included).
Everything is in the optics convention with the physical ``q``.
"""

import math
from functools import partial

import numpy as np
import pytest
from optmat.solid.models.registry import default_model
from scipy.optimize import brentq

from builders import biaxial_medium, random_rotation
from runtime_types import unchecked
from solprop.constants import EPS0, C
from solprop.crystal import CrystalMedium, CrystalOrientation, forward_branches
from solprop.crystal.branches import FLUX_FORM, berreman_matrices
from solprop.crystal.face import (
    Face,
    _polar_factor,
    branch_vectors,
    entrance_reflection,
    face_maps,
    outside_vectors,
    overlap,
    sp_frame,
)
from solprop.exceptions import CrystalError
from solprop.physdata import OptmatGlass
from solprop.spatial import CUTOFF_COSINE, SpatialMedium

OMEGA = 2.0 * math.pi * C / 800e-9
"""The test frequency, rad/s."""

UNIT = EPS0 * C / 2.0
"""The equal-flux unit ``eps0 c / 2``, W/m^2 per (V/m)^2."""

ROUNDING = 1e-12
"""Relative tolerance for 2 x 2 and 4 x 4 algebra on O(1) entries: about
4500 rounding units, far above the measured 1e-15 and far below any model difference."""


def _bbo() -> CrystalMedium:
    ordinary, extraordinary = (
        OptmatGlass.from_model(default_model("BBO", axis=axis)) for axis in "oe"
    )
    return CrystalMedium.uniaxial(
        ordinary=ordinary,
        extraordinary=extraordinary,
        chi2=np.zeros((3, 6)),
        form="d",
        source="no tensor",
        symmetry_tolerance=1e-12,
    )


def _crystals() -> dict[str, np.ndarray]:
    """BBO cut for type I at 800 nm, azimuth 30 deg (off the principal planes), and
    an LBO-like biaxial crystal (constant indices) under a fixed random rotation."""
    bbo = _bbo().permittivity_lab(
        np.array([OMEGA]),
        CrystalOrientation.from_wave_normal(math.radians(29.2), math.radians(30.0)),
    )[0]
    rotation = random_rotation(np.random.default_rng(62))
    biaxial = biaxial_medium(1.5656, 1.5905, 1.6055).permittivity_lab(
        np.array([OMEGA]), CrystalOrientation(rotation)
    )[0]
    return {"uniaxial": bbo, "biaxial": biaxial}


CRYSTALS = _crystals()


def _columns(n_a: float) -> tuple[np.ndarray, np.ndarray]:
    """External angles 0 to 75 deg at azimuths 0, 37, 90 and 200 deg: physical q."""
    angles = np.radians([0.0, 1.0, 10.0, 30.0, 55.0, 75.0])
    azimuths = np.radians([0.0, 37.0, 90.0, 200.0])
    theta, phi = np.meshgrid(angles, azimuths, indexing="ij")
    size = n_a * OMEGA / C * np.sin(theta)
    return (size * np.cos(phi)).ravel(), (size * np.sin(phi)).ravel()


def _full_basis(permittivity, q_x, q_y, omega=OMEGA):
    """The eigensolver's forward and backward pairs, each flux-normalised to +-unit.

    Independent of the package's Ritz step: numpy's eig on K, classified by the sign
    of the flux and scaled to ``psi^H G psi / 4 = +-eps0 c / 2``.
    """
    k, _ = berreman_matrices(permittivity, np.full(q_x.shape, omega), q_x, q_y)
    _, vectors = np.linalg.eig(k)
    flux = (
        np.einsum("...ia,ij,...ja->...a", vectors.conj(), FLUX_FORM, vectors).real / 4
    )
    vectors = vectors / np.sqrt(np.abs(flux) / UNIT)[..., None, :]
    order = np.argsort(-np.sign(flux), axis=-1, kind="stable")
    vectors = np.take_along_axis(vectors, order[..., None, :], axis=-1)
    flux = np.take_along_axis(flux, order, axis=-1)
    assert np.all(flux[..., :2] > 0) and np.all(flux[..., 2:] < 0)
    return vectors[..., :2], vectors[..., 2:]


def _inside(permittivity, q_x, q_y):
    """The package's forward branches as 4-vectors, and their table."""
    table = forward_branches(
        np.broadcast_to(permittivity, (*q_x.shape, 3, 3)),
        np.full(q_x.shape, OMEGA),
        q_x,
        q_y,
        separation_margin=1e-3,
    )
    return branch_vectors(table.electric, table.k_z, table.omega, q_x, q_y), table


def test_outside_vectors_are_eigenvectors_with_unit_flux():
    # SEP 62 section 4.2: psi_{s,p,+-} are eigenvectors of K with roots +-k_z and
    # carry +-eps0 c / 2 with no cross flux.
    n_a = 1.5
    q_x, q_y = _columns(n_a)
    k, _ = berreman_matrices(n_a**2 * np.eye(3), np.full(q_x.shape, OMEGA), q_x, q_y)
    for direction in (1, -1):
        psi, eta, live = outside_vectors(
            np.full(q_x.shape, n_a),
            np.full(q_x.shape, OMEGA),
            q_x,
            q_y,
            direction=direction,
        )
        assert np.all(live)
        k_z = eta * OMEGA / C
        residual = k @ psi - direction * k_z[:, None, None] * psi
        assert np.max(np.abs(residual)) <= ROUNDING * np.max(np.abs(k @ psi))
        flux = np.einsum("cia,ij,cjb->cab", psi, FLUX_FORM, psi) / 4 / UNIT
        np.testing.assert_allclose(
            flux,
            np.broadcast_to(direction * np.eye(2), flux.shape),
            rtol=0,
            atol=ROUNDING,
        )


@pytest.mark.parametrize("direction", [1, -1])
def test_outside_vectors_have_the_signs_of_the_s_and_p_convention(direction):
    # Section 4.2, the signs included: s = z x q_hat, p = s x k_hat, and
    # H = n eps0 c k_hat x E, from cross products of 3-vectors. The flux and the
    # eigenvalues leave each column's sign free, but a field is projected on s and p
    # by them. The first column is q = 0, where s = y and p = +-x.
    n_a = 1.5
    q = n_a * OMEGA / C * np.array([[0.0, 0.0], [0.3, 0.5], [-0.6, 0.2], [0.4, -0.8]])
    q_x, q_y = q.T
    omega = np.full(4, OMEGA)
    psi, eta, _ = outside_vectors(np.full(4, n_a), omega, q_x, q_y, direction=direction)
    z = np.array([0.0, 0.0, 1.0])
    wavenumber = n_a * OMEGA / C
    size = np.hypot(q_x, q_y)
    q_hat = np.stack([q_x, q_y, np.zeros(4)], axis=-1)
    q_hat[1:] /= size[1:, None]
    q_hat[0] = [1.0, 0.0, 0.0]
    k_z = direction * np.sqrt(wavenumber**2 - size**2)
    k_hat = (size[:, None] * q_hat + k_z[:, None] * z) / wavenumber
    s = np.cross(z, q_hat)
    p = np.cross(s, k_hat)
    np.testing.assert_array_equal(s[0], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(p[0], [direction, 0.0, 0.0])
    root = np.sqrt(n_a * np.abs(k_z) / wavenumber)[:, None]
    np.testing.assert_allclose(np.sqrt(eta), root[:, 0], rtol=ROUNDING)
    for column, field in enumerate((s, p)):
        electric = field / root
        magnetic = n_a * np.cross(k_hat, field) / root  # over eps0 c, so O(1)
        np.testing.assert_allclose(
            psi[:, :2, column], electric[:, :2], rtol=0, atol=ROUNDING
        )
        np.testing.assert_allclose(
            psi[:, 2:, column] / (EPS0 * C), magnetic[:, :2], rtol=0, atol=ROUNDING
        )
    s_frame, q_frame = sp_frame(q_x, q_y)
    np.testing.assert_allclose(s_frame, s[:, :2], rtol=0, atol=ROUNDING)
    np.testing.assert_allclose(q_frame, q_hat[:, :2], rtol=0, atol=ROUNDING)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("name", ["index", "omega", "q_x", "q_y"])
def test_outside_vectors_refuse_a_non_finite_argument(name, bad):
    # Never taken for an evanescent sample: a NaN index compares false with any |q|.
    arguments = {
        "index": np.ones(2),
        "omega": np.full(2, OMEGA),
        "q_x": np.zeros(2),
        "q_y": np.zeros(2),
    }
    arguments[name][1] = bad
    with pytest.raises(CrystalError, match=rf"^{name} must be finite, got {bad}"):
        outside_vectors(**arguments)


@pytest.mark.parametrize("model", ["fresnel", "reflectionless"])
def test_face_maps_refuse_a_live_sample_without_a_forward_pair(model):
    # The mask is the joint one: a sample off the crystal's mask has a zero inside
    # pair, and one outside column repeated has a singular overlap.
    omega, zero = np.full(2, OMEGA), np.zeros(2)
    outside, _, live = outside_vectors(np.ones(2), omega, zero, zero)
    inside, _, _ = outside_vectors(np.full(2, 1.5), omega, zero, zero)
    repeated = inside.copy()
    repeated[1, :, 1] = repeated[1, :, 0]
    missing = inside.copy()
    missing[1] = 0.0
    for pair in (repeated, missing):
        with pytest.raises(CrystalError, match=r"singular.* at sample \(1,\)"):
            face_maps(outside, pair, live, model)
        # Off the joint mask the same sample is an exact zero.
        maps = face_maps(outside, pair, live & np.array([True, False]), model)
        assert not np.any(maps.entrance[1]) and not np.any(maps.exit[1])


@pytest.mark.parametrize("cosine", [2e-8, 0.9e-6, 1.1e-6, 1e-3])
def test_a_wave_at_cutoff_carries_no_flux(cosine):
    # One limit, 1e-6 in cos(theta), for the vectors here and the flux of a plane.
    q = np.array([OMEGA / C * math.sqrt(1 - cosine**2)])
    zero, omega = np.zeros(1), np.array([OMEGA])
    psi, eta, live = outside_vectors(np.ones(1), omega, q, zero)
    assert live[0] == (cosine > CUTOFF_COSINE)
    assert bool(eta[0]) == np.any(psi) == live[0]


@pytest.mark.parametrize(("name", "bad"), [("index", -1.5), ("omega", -1.0)])
def test_outside_vectors_refuse_a_negative_index_or_frequency(name, bad):
    # Each gave a "propagating" wave: a p wave of the wrong sign, or NaN.
    given = {"index": 1.0, "omega": OMEGA, name: bad}
    index, omega = (np.array([given[key]]) for key in ("index", "omega"))
    with pytest.raises(CrystalError, match=f"^{name} must "):
        outside_vectors(index, omega, np.zeros(1), np.zeros(1))


def test_nothing_propagates_where_the_index_is_zero():
    index, omega = np.array([0.0, 1.5]), np.full(2, OMEGA)
    for q in (0.0, 1e5):
        psi, eta, live = outside_vectors(index, omega, np.full(2, q), np.zeros(2))
        assert live.tolist() == [False, True]
        assert eta[0] == 0.0 and not np.any(psi[0])
        assert np.all(np.isfinite(psi)) and np.any(psi[1])


def test_vectors_and_maps_vanish_where_the_outside_is_evanescent():
    # Section 4.2: an evanescent column has no equal-flux outside basis. Its vectors
    # and maps are exact zeros, never NaN, while the medium inside (n = 2) propagates.
    omega = np.full(3, OMEGA)
    q_x, q_y = np.array([0.5, 1.0, 1.5]) * OMEGA / C, np.zeros(3)
    psi, eta, live = outside_vectors(np.ones(3), omega, q_x, q_y)
    assert live.tolist() == [True, False, False]
    assert not np.any(eta[1:]) and not np.any(psi[1:])
    inside, _, _ = outside_vectors(np.full(3, 2.0), omega, q_x, q_y)
    for model in ("fresnel", "reflectionless"):
        maps = face_maps(psi, inside, live, model)
        assert maps.model == model and maps.propagating.tolist() == live.tolist()
        for one in (maps.entrance, maps.exit, maps.overlap):
            assert np.all(np.linalg.det(one[:1]) > 0.0) and not np.any(one[1:])


@pytest.mark.parametrize("outside", ["air", 1.0, None])
def test_face_refuses_an_outside_that_is_no_medium(outside):
    # A number passed construction, and failed as an AttributeError at the launch.
    face = object.__new__(Face)
    with pytest.raises(CrystalError, match=r"^outside must be a SpatialMedium, got"):
        unchecked(Face.__init__)(face, outside=outside, model="fresnel")


def test_face_refuses_an_unknown_model():
    # Called past the test session's annotation checks, as production calls it.
    outside = SpatialMedium(material=1.0 + 0j)
    assert Face(outside, "fresnel").model == "fresnel"
    face = object.__new__(Face)
    with pytest.raises(CrystalError, match=r"^model must be one of .*'matched'"):
        unchecked(Face.__init__)(face, outside=outside, model="matched")
    pair = np.zeros((4, 2))
    with pytest.raises(CrystalError, match=r"^model must be one of .*'matched'"):
        unchecked(face_maps)(pair, pair, np.array(True), "matched")


@pytest.mark.parametrize("angle", np.radians([0.0, 20.0, 45.0, 70.0, 89.0]))
def test_reflectionless_isotropic_face_keeps_equal_flux_amplitudes(angle):
    # V1: between isotropic media the reflectionless entrance is the identity on the
    # equal-flux (s, p), so the vector flux per column is equal on both sides; at
    # normal incidence the transverse field's factor is sqrt(n / n').
    n_1, n_2 = 1.0, 1.5
    q_x = np.array([n_1 * OMEGA / C * math.sin(angle)])
    q_y = np.zeros(1)
    one, _, live = outside_vectors(np.array([n_1]), np.array([OMEGA]), q_x, q_y)
    two, _, _ = outside_vectors(np.array([n_2]), np.array([OMEGA]), q_x, q_y)
    maps = face_maps(one, two, live, "reflectionless")
    np.testing.assert_allclose(maps.entrance[0], np.eye(2), rtol=0, atol=ROUNDING)
    b = np.array([0.3 - 0.2j, -0.7 + 0.1j])
    a = maps.entrance[0] @ b
    assert abs(np.vdot(a, a).real - np.vdot(b, b).real) <= ROUNDING
    if angle == 0.0:
        np.testing.assert_allclose(
            two[0, :2] @ a, math.sqrt(n_1 / n_2) * (one[0, :2] @ b), rtol=ROUNDING
        )


def _byrnes(n_1, n_2, theta_1):
    """Byrnes' (arXiv:1603.02720) eq. (6), Convention A, full-field coefficients."""
    theta_2 = np.arcsin(n_1 * np.sin(theta_1) / n_2)
    c_1, c_2 = np.cos(theta_1), np.cos(theta_2)
    r_s = (n_1 * c_1 - n_2 * c_2) / (n_1 * c_1 + n_2 * c_2)
    t_s = 2 * n_1 * c_1 / (n_1 * c_1 + n_2 * c_2)
    r_p = (n_2 * c_1 - n_1 * c_2) / (n_2 * c_1 + n_1 * c_2)
    t_p = 2 * n_1 * c_1 / (n_2 * c_1 + n_1 * c_2)
    return r_s, t_s, r_p, t_p, n_1 * c_1, n_2 * c_2


@pytest.mark.parametrize(("n_1", "n_2"), [(1.0, 1.5), (1.5, 1.0), (1.0, 2.2)])
def test_fresnel_isotropic_limit_against_byrnes(n_1, n_2):
    # V3: on equal-flux amplitudes the transmission is sqrt(eta_2 / eta_1) t and the
    # reflection r; R + T = 1; r_p = 0 at Brewster's angle. Angles towards grazing
    # (89.55 deg) or to just below the critical angle.
    limit = math.pi / 2 if n_1 <= n_2 else math.asin(n_2 / n_1)
    theta = np.linspace(0.0, limit, 200)[:-1]
    theta = np.append(theta, math.atan(n_2 / n_1) if n_1 < n_2 else theta[0])
    q_x = n_1 * OMEGA / C * np.sin(theta)
    q_y = np.zeros_like(q_x)
    omega = np.full(q_x.shape, OMEGA)
    one, _, live = outside_vectors(np.full(q_x.shape, n_1), omega, q_x, q_y)
    back, _, _ = outside_vectors(np.full(q_x.shape, n_1), omega, q_x, q_y, direction=-1)
    two, _, live_2 = outside_vectors(np.full(q_x.shape, n_2), omega, q_x, q_y)
    maps = face_maps(one, two, live & live_2, "fresnel")
    r_s, t_s, r_p, t_p, eta_1, eta_2 = _byrnes(n_1, n_2, theta)
    ratio = np.sqrt(eta_2 / eta_1)
    np.testing.assert_allclose(maps.entrance[:, 0, 0], ratio * t_s, rtol=ROUNDING)
    np.testing.assert_allclose(maps.entrance[:, 1, 1], ratio * t_p, rtol=ROUNDING)
    np.testing.assert_allclose(maps.entrance[:, 0, 1], 0.0, rtol=0, atol=ROUNDING)
    for column, r in enumerate((r_s, r_p)):
        b = np.zeros((q_x.size, 2))
        b[:, column] = 1.0
        a = np.einsum("cij,cj->ci", maps.entrance, b)
        rho = entrance_reflection(back, two, a)
        np.testing.assert_allclose(rho[:, column], r, rtol=0, atol=ROUNDING)
        total = np.sum(a**2, -1) + np.sum(rho**2, -1)
        np.testing.assert_allclose(total, 1.0, rtol=0, atol=ROUNDING)
        if n_1 < n_2 and column == 1:
            # The last sample is Brewster's angle; a few tens of rounding units of the
            # O(1) terms that cancel there.
            assert abs(rho[-1, 1]) < 1e-14


@pytest.mark.parametrize("crystal", ["uniaxial", "biaxial"])
@pytest.mark.parametrize("n_a", [1.0, 1.33])
def test_face_against_the_four_by_four_solve(crystal, n_a):
    # V4 and V5: the 2 x 2 maps against the 4 x 4 Berreman systems of section 4.4,
    # with the eigensolver's own forward and backward pairs (independent of the Ritz
    # step and of the gauge); flux balance per column; T_out = T_in^H; the
    # reflectionless maps unitary and inverse to each other.
    permittivity = CRYSTALS[crystal]
    q_x, q_y = _columns(n_a)
    omega = np.full(q_x.shape, OMEGA)
    index = np.full(q_x.shape, n_a)
    outside, _, live = outside_vectors(index, omega, q_x, q_y)
    backward, _, _ = outside_vectors(index, omega, q_x, q_y, direction=-1)
    inside, _ = _inside(permittivity, q_x, q_y)
    forward_ref, backward_ref = _full_basis(permittivity, q_x, q_y)
    fresnel = face_maps(outside, inside, live, "fresnel")
    rng = np.random.default_rng(8)
    b = rng.normal(size=(q_x.size, 2)) + 1j * rng.normal(size=(q_x.size, 2))
    # Entrance: [V_+ , -Psi_-] (a, rho) = Psi_+ b, with the package's V_+ (so that a
    # is in its gauge) and the backward outside pair.
    system = np.concatenate([inside, -backward], axis=-1)
    solved = np.linalg.solve(system, np.einsum("cij,cj->ci", outside, b)[..., None])[
        ..., 0
    ]
    a = np.einsum("cij,cj->ci", fresnel.entrance, b)
    rho = entrance_reflection(backward, inside, a)
    scale = np.max(np.abs(b))
    condition = np.max(np.linalg.cond(system))
    tolerance = ROUNDING * condition
    np.testing.assert_allclose(a, solved[:, :2], rtol=0, atol=tolerance * scale)
    np.testing.assert_allclose(rho, solved[:, 2:], rtol=0, atol=tolerance * scale)
    np.testing.assert_allclose(
        np.sum(np.abs(b) ** 2, -1),
        np.sum(np.abs(a) ** 2, -1) + np.sum(np.abs(rho) ** 2, -1),
        rtol=ROUNDING,
    )
    # Exit: [Psi_+ , -V_-] (tau, a_-) = V_+ a, with the eigensolver's backward pair.
    a = rng.normal(size=(q_x.size, 2)) + 1j * rng.normal(size=(q_x.size, 2))
    system = np.concatenate([outside, -backward_ref], axis=-1)
    solved = np.linalg.solve(system, np.einsum("cij,cj->ci", inside, a)[..., None])[
        ..., 0
    ]
    tau = np.einsum("cij,cj->ci", fresnel.exit, a)
    tolerance = ROUNDING * np.max(np.linalg.cond(system))
    np.testing.assert_allclose(
        tau, solved[:, :2], rtol=0, atol=tolerance * np.max(np.abs(a))
    )
    # The reported reflection |a|^2 - |tau|^2 against the reference's |a_-|^2: the
    # backward pair of a non-degenerate crystal sample is flux-orthogonal.
    reflected = np.sum(np.abs(a) ** 2, -1) - np.sum(np.abs(tau) ** 2, -1)
    np.testing.assert_allclose(
        reflected, np.sum(np.abs(solved[:, 2:]) ** 2, -1), rtol=0, atol=tolerance * 4
    )
    assert np.all(reflected >= -ROUNDING)
    np.testing.assert_allclose(
        fresnel.exit,
        np.linalg.inv(np.conj(np.swapaxes(fresnel.overlap, -1, -2))),
        rtol=0,
        atol=ROUNDING,
    )
    np.testing.assert_allclose(
        fresnel.exit, np.swapaxes(fresnel.entrance, -1, -2), rtol=0, atol=ROUNDING
    )
    # Singular values of C are at least 1 (section 4.4).
    assert np.all(np.linalg.svd(fresnel.overlap, compute_uv=False) >= 1.0 - ROUNDING)
    # The 4 x 4 forward pair spans the package's one: C from either differs by a
    # unitary on the right (the gauge), so the singular values agree.
    assert not np.any(np.imag(forward_ref))
    reference = overlap(outside, np.real(forward_ref))
    np.testing.assert_allclose(
        np.linalg.svd(reference, compute_uv=False),
        np.linalg.svd(fresnel.overlap, compute_uv=False),
        rtol=ROUNDING,
    )
    plain = face_maps(outside, inside, live, "reflectionless")
    product = plain.exit @ plain.entrance
    np.testing.assert_allclose(
        product, np.broadcast_to(np.eye(2), product.shape), rtol=0, atol=ROUNDING
    )
    unitary = np.swapaxes(plain.exit, -1, -2) @ plain.exit
    np.testing.assert_allclose(
        unitary, np.broadcast_to(np.eye(2), unitary.shape), rtol=0, atol=ROUNDING
    )
    # Fresnel = reflectionless x a Hermitian positive loss: U^H T_in is symmetric
    # positive definite.
    loss = np.swapaxes(plain.entrance, -1, -2) @ fresnel.entrance
    np.testing.assert_allclose(loss, np.swapaxes(loss, -1, -2), rtol=0, atol=ROUNDING)
    assert np.all(np.linalg.eigvalsh(loss) > 0.0)


@pytest.mark.parametrize("crystal", ["uniaxial", "biaxial"])
def test_the_solution_is_continuous_across_the_face(crystal):
    # V5: Psi_+ b + Psi_- rho = V_+ a in E_x, E_y, H_x and H_y under the Fresnel
    # model, each component against its own largest value (E and H differ in scale by
    # the vacuum impedance).
    q_x, q_y = _columns(1.0)
    omega = np.full(q_x.shape, OMEGA)
    outside, _, live = outside_vectors(np.ones(q_x.shape), omega, q_x, q_y)
    backward, _, _ = outside_vectors(np.ones(q_x.shape), omega, q_x, q_y, direction=-1)
    inside, _ = _inside(CRYSTALS[crystal], q_x, q_y)
    rng = np.random.default_rng(5)
    b = rng.normal(size=(q_x.size, 2)) + 1j * rng.normal(size=(q_x.size, 2))
    maps = face_maps(outside, inside, live, "fresnel")
    a = np.einsum("cij,cj->ci", maps.entrance, b)
    rho = entrance_reflection(backward, inside, a)
    transmitted = np.einsum("cij,cj->ci", inside, a)
    incoming = np.einsum("cij,cj->ci", outside, b)
    incoming += np.einsum("cij,cj->ci", backward, rho)
    scale = np.max(np.abs(transmitted), axis=0)
    np.testing.assert_allclose(
        incoming / scale, transmitted / scale, rtol=0, atol=ROUNDING
    )


def test_maps_are_covariant_under_the_branch_gauge():
    # Section 4.3: V_+ -> V_+ D (a sign flip and a rotation) turns each entrance map
    # by D^H and leaves the launched field V_+ a unchanged, under both models.
    permittivity = CRYSTALS["biaxial"]
    q_x, q_y = _columns(1.0)
    omega = np.full(q_x.shape, OMEGA)
    outside, _, live = outside_vectors(np.ones(q_x.shape), omega, q_x, q_y)
    inside, _ = _inside(permittivity, q_x, q_y)
    angle = 0.7
    rotation = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    )
    for gauge in (np.diag([1.0, -1.0]), rotation):
        turned = inside @ gauge
        for model in ("fresnel", "reflectionless"):
            first = face_maps(outside, inside, live, model)
            second = face_maps(outside, turned, live, model)
            b = np.array([0.4, -0.9])
            field_1 = np.einsum("cij,cjk,k->ci", inside, first.entrance, b)
            field_2 = np.einsum("cij,cjk,k->ci", turned, second.entrance, b)
            np.testing.assert_allclose(
                field_1, field_2, rtol=0, atol=ROUNDING * np.max(np.abs(field_1))
            )


def _internal_angle(index, theta_a, plane):
    """Solve Snell's law from air, ``sin(theta_a) = index(s) sin(t)``, for ``t``.

    ``s = sin(t) plane + cos(t) z`` is the wave normal and ``index`` its refractive
    index; the angle is below 1 rad for every crystal here.
    """

    def _mismatch(t):
        normal = math.sin(t) * plane + math.cos(t) * np.array([0.0, 0.0, 1.0])
        return index(normal) * math.sin(t) - math.sin(theta_a)

    return brentq(_mismatch, 0.0, 1.0, xtol=1e-14)


@pytest.mark.parametrize("azimuth", np.radians([0.0, 30.0, 90.0]))
@pytest.mark.parametrize("theta_a", np.radians([5.0, 40.0, 70.0]))
def test_snell_per_branch_in_bbo(theta_a, azimuth):
    # V2: the branch solver's wave normals against an independent root-finding of
    # n_a sin(theta_a) = n_j(theta_j) sin(theta_j) for o and e.
    medium = _bbo()
    orientation = CrystalOrientation.from_wave_normal(
        math.radians(29.2), math.radians(30.0)
    )
    n_o, n_e = np.sqrt(medium.principal_permittivity(np.array([OMEGA]))[0][[0, 2]])
    axis = orientation.rotation[:, 2]
    plane = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
    q = OMEGA / C * math.sin(theta_a)
    q_x, q_y = np.array([q * plane[0]]), np.array([q * plane[1]])
    _, table = _inside(CRYSTALS["uniaxial"], q_x, q_y)
    angles = np.arctan2(q, table.k_z[0])

    def _extraordinary(normal):
        # Yariv and Yeh, Optical Waves in Crystals, eq. (2.3.8), as cited by SEP 62.
        cos_squared = float(normal @ axis) ** 2
        return 1.0 / math.sqrt(cos_squared / n_o**2 + (1.0 - cos_squared) / n_e**2)

    t_e = _internal_angle(_extraordinary, theta_a, plane)
    t_o = math.asin(math.sin(theta_a) / n_o)
    # BBO is negative: the o wave is the slow branch (root 0). The tolerance is far
    # above the root-finder's 1e-14 rad and the branch solver's rounding.
    np.testing.assert_allclose(angles, [t_o, t_e], rtol=1e-10)


def _wave_normal_index(permittivity, branch, normal):
    """The index of a branch (0 slow, 1 fast) along a unit wave normal.

    ``Q eps^-1 Q D = n^-2 D`` with ``Q = 1 - s s^T`` (SEP 8 section 4.2); the zero
    eigenvalue, along the normal, sorts first.
    """
    q = np.eye(3) - np.outer(normal, normal)
    values = np.linalg.eigvalsh(q @ np.linalg.inv(permittivity) @ q)
    return 1.0 / math.sqrt(values[1 + branch])


@pytest.mark.parametrize("azimuth", np.radians([0.0, 37.0, 200.0]))
@pytest.mark.parametrize("theta_a", np.radians([5.0, 40.0, 70.0]))
def test_snell_per_branch_in_a_biaxial_crystal(theta_a, azimuth):
    # V2: k_z of each branch against the internal direction found independently from
    # n_a sin(theta_a) = n_j(theta_j) sin(theta_j), with n_j from Fresnel's
    # wave-normal relation.
    permittivity = CRYSTALS["biaxial"]
    plane = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
    q = OMEGA / C * math.sin(theta_a) * plane
    _, table = _inside(permittivity, q[:1], q[1:2])
    expected = []
    for branch in (0, 1):
        index = partial(_wave_normal_index, permittivity, branch)
        t = _internal_angle(index, theta_a, plane)
        normal = math.sin(t) * plane + math.cos(t) * np.array([0.0, 0.0, 1.0])
        expected.append(index(normal) * OMEGA / C * math.cos(t))
    # Far above the root-finder's 1e-14 rad and the rounding of the two eigensolvers,
    # far below the 2 % between the branches.
    np.testing.assert_allclose(table.k_z[0], expected, rtol=1e-10)


def test_the_closed_polar_factor_is_the_singular_value_one():
    # Either sign of the determinant, singular-value ratios down to 1e-12. The two
    # tolerances are about ten rounding units of the O(1) entries.
    rng = np.random.default_rng(5)
    left, _, right = np.linalg.svd(rng.normal(size=(5000, 2, 2)))
    small = np.logspace(-12, 0, 5000)
    values = np.stack([np.ones(5000), small], axis=-1)
    factor = _polar_factor((left * values[:, None, :]) @ right)
    gram = np.swapaxes(factor, -1, -2) @ factor
    np.testing.assert_allclose(
        gram, np.broadcast_to(np.eye(2), gram.shape), rtol=0, atol=3e-15
    )
    expected = left @ right
    assert np.any(np.linalg.det(expected) < 0) and np.any(np.linalg.det(expected) > 0)
    # Conditioned by the sum of the singular values, not by the smaller; its sign is
    # lost to rounding only below 1e-15.
    np.testing.assert_allclose(factor, expected, rtol=0, atol=3e-15)
    # No -0.0 on a diagonal overlap, whose bytes would differ from the identity's.
    for corner in (0.0, -0.0):
        diagonal = _polar_factor(np.array([[1.25, corner], [corner, 1.5]]))
        assert diagonal.tobytes() == np.eye(2).tobytes()
