# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Berreman matrices of a crystal sample and the flux form (SEP 8 section 4.2).

``berreman_matrices`` gives ``K`` and ``C`` of ``d psi / dz = i (K psi + C P)`` for
``psi = (E_x, E_y, H_x, H_y)``; ``FLUX_FORM`` is ``G`` with ``psi^H G psi = 4 S_z``.
The curl equations are checked component by component here, independently of the
matrices' entries, together with the symmetry of ``G K`` that the branch labelling
needs, the isotropic limit and the refusals.
"""

import numpy as np
import pytest

from bounds import assert_within, gamma
from runtime_types import unchecked
from solprop.constants import EPS0, C
from solprop.crystal import FLUX_FORM, berreman_matrices
from solprop.exceptions import CrystalError

# The vacuum permeability consistent with EPS0 and C, as the module derives it: the
# CODATA values in solprop.constants give MU0 EPS0 C^2 - 1 of about 1e-12.
_MU0 = 1.0 / (EPS0 * C**2)
_Z0 = 1.0 / (EPS0 * C)

_OMEGA_800 = 2.0 * np.pi * C / 800e-9
"""The angular frequency of 800 nm light, rad/s."""


def _random_permittivities(rng: np.random.Generator, count: int) -> np.ndarray:
    # Symmetric positive definite with eigenvalues between about 2 and 6: a rotated
    # biaxial crystal, written exactly symmetric.
    a = rng.standard_normal((count, 3, 3))
    gram = 2.0 * np.eye(3) + 0.5 * a @ np.swapaxes(a, -1, -2)
    return 0.5 * (gram + np.swapaxes(gram, -1, -2))


def _random_sample(rng: np.random.Generator, count: int):
    permittivity = _random_permittivities(rng, count)
    omega = _OMEGA_800 * rng.uniform(0.5, 2.0, count)
    # Up to twice the vacuum wavenumber: propagating and evanescent samples alike,
    # as the matrices are defined for every real q.
    k_x = rng.uniform(-2.0, 2.0, count) * omega / C
    k_y = rng.uniform(-2.0, 2.0, count) * omega / C
    return permittivity, omega, k_x, k_y


def _complex_normal(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def test_berreman_system_reproduces_maxwells_curl_equations():
    # SEP 8 section 4.2, the Berreman system behind V-M1: with E_z and H_z from the
    # z components of the curl equations and d psi/dz from K and C, the x and y
    # components of curl E = i omega mu0 H and curl H = -i omega (eps0 eps E + P)
    # hold, for any psi and P. Fields vary as exp(i (k_x x + k_y y)).
    rng = np.random.default_rng(31)
    count = 256
    permittivity, omega, k_x, k_y = _random_sample(rng, count)
    e_x, e_y = _complex_normal(rng, (2, count))
    h_x, h_y = _complex_normal(rng, (2, count)) / _Z0
    p_x, p_y, p_z = EPS0 * _complex_normal(rng, (3, count))
    psi = np.stack([e_x, e_y, h_x, h_y], axis=-1)
    polarisation = np.stack([p_x, p_y, p_z], axis=-1)

    k_matrix, c_matrix = berreman_matrices(permittivity, omega, k_x, k_y)
    derivative = 1j * (
        (k_matrix @ psi[..., None])[..., 0]
        + (c_matrix @ polarisation[..., None])[..., 0]
    )
    de_x, de_y, dh_x, dh_y = np.moveaxis(derivative, -1, 0)

    eps = {
        f"{row}{column}": permittivity[:, i, j]
        for i, row in enumerate("xyz")
        for j, column in enumerate("xyz")
    }
    # z of curl E:  i (k_x E_y - k_y E_x) = i omega mu0 H_z.
    h_z = (k_x * e_y - k_y * e_x) / (omega * _MU0)
    # z of curl H:  i (k_x H_y - k_y H_x) = -i omega (eps0 (eps_z . E) + P_z).
    e_z = -(
        (k_x * h_y - k_y * h_x) / omega
        + p_z
        + EPS0 * (eps["zx"] * e_x + eps["zy"] * e_y)
    ) / (EPS0 * eps["zz"])
    d_x = EPS0 * (eps["xx"] * e_x + eps["xy"] * e_y + eps["xz"] * e_z) + p_x
    d_y = EPS0 * (eps["yx"] * e_x + eps["yy"] * e_y + eps["yz"] * e_z) + p_y

    # (curl F)_x = d_y F_z - d_z F_y and (curl F)_y = d_z F_x - d_x F_z.
    curl_e = np.stack([1j * k_y * e_z - de_y, de_x - 1j * k_x * e_z])
    curl_h = np.stack([1j * k_y * h_z - dh_y, dh_x - 1j * k_x * h_z])

    # Rounding: every quantity here, in the matrices and in this test, is a sum of
    # products of the inputs whose magnitudes are the terms below, with E_z and H_z
    # replaced by the sums of their own terms' magnitudes. An entry of K is at most
    # five operations deep, the product with psi and P adds seven terms, E_z here
    # another six operations and the curl two: about 25 u per real part, 35 u for a
    # complex modulus. gamma(32) is 64 u, a margin of about two.
    e_z_terms = (
        (np.abs(k_x * h_y) + np.abs(k_y * h_x)) / omega
        + np.abs(p_z)
        + EPS0 * (np.abs(eps["zx"] * e_x) + np.abs(eps["zy"] * e_y))
    ) / (EPS0 * eps["zz"])
    h_z_terms = (np.abs(k_x * e_y) + np.abs(k_y * e_x)) / (omega * _MU0)
    d_x_terms = EPS0 * (
        np.abs(eps["xx"] * e_x)
        + np.abs(eps["xy"] * e_y)
        + np.abs(eps["xz"]) * e_z_terms
    ) + np.abs(p_x)
    d_y_terms = EPS0 * (
        np.abs(eps["yx"] * e_x)
        + np.abs(eps["yy"] * e_y)
        + np.abs(eps["yz"]) * e_z_terms
    ) + np.abs(p_y)
    rounding = gamma(32)
    faraday = assert_within(
        curl_e,
        np.stack([1j * omega * _MU0 * h_x, 1j * omega * _MU0 * h_y]),
        rounding
        * np.stack(
            [
                np.abs(k_y) * e_z_terms + omega * _MU0 * np.abs(h_x),
                np.abs(k_x) * e_z_terms + omega * _MU0 * np.abs(h_y),
            ]
        ),
        elementwise=True,
        what="curl E = i omega mu0 H",
    )
    ampere = assert_within(
        curl_h,
        np.stack([-1j * omega * d_x, -1j * omega * d_y]),
        rounding
        * np.stack(
            [
                np.abs(k_y) * h_z_terms + omega * d_x_terms,
                np.abs(k_x) * h_z_terms + omega * d_y_terms,
            ]
        ),
        elementwise=True,
        what="curl H = -i omega D",
    )
    assert faraday <= 1.0
    assert ampere <= 1.0


def test_flux_form_times_k_is_real_symmetric():
    # SEP 8 section 4.2, "The flux form": for a real symmetric eps and real q, G K is
    # real and symmetric, so the branches' flux orthogonality holds.
    rng = np.random.default_rng(32)
    permittivity, omega, k_x, k_y = _random_sample(rng, 64)
    k_matrix, _ = berreman_matrices(permittivity, omega, k_x, k_y)
    product = FLUX_FORM @ k_matrix
    assert np.isrealobj(product)
    # The congruence with diag(sqrt Z0, sqrt Z0, 1/sqrt Z0, 1/sqrt Z0), which keeps
    # symmetry, puts every entry in 1/m, so one normwise comparison sees all four
    # blocks. The two members of a symmetric pair are computed by different products
    # of the same inputs, each within about 8 u of its terms' magnitudes, which for
    # |q| <= 2 omega / c are no larger than the entries of the matrix themselves:
    # gamma(16) is 32 u, a margin of about two.
    weights = np.array([1.0, 1.0, 1.0 / _Z0, 1.0 / _Z0]) * np.sqrt(_Z0)
    scaled = weights[:, None] * product * weights[None, :]
    for sample in scaled:
        assert_within(sample, sample.T, gamma(16), what="W G K W symmetric")


def test_flux_form_is_the_axial_poynting_flux():
    # SEP 8 section 4.2: psi^H G psi = 2 Re(E_x H_y^* - E_y H_x^*) = 4 S_z.
    rng = np.random.default_rng(33)
    psi = _complex_normal(rng, (16, 4))
    e_x, e_y, h_x, h_y = psi.T
    s_z = 0.5 * np.real(e_x * np.conj(h_y) - e_y * np.conj(h_x))
    quadratic = np.einsum("ni,ij,nj->n", np.conj(psi), FLUX_FORM, psi)
    # Four products and three sums on each side, of unit-scale terms: gamma(8).
    assert_within(
        quadratic,
        4.0 * s_z + 0j,
        gamma(8) * 4.0 * np.sum(np.abs(psi) ** 2, axis=-1),
        elementwise=True,
    )
    assert FLUX_FORM.shape == (4, 4)
    assert not FLUX_FORM.flags.writeable


def test_k_is_real():
    # SEP 8 section 4.2: every element of K is real (and of C, for real omega).
    rng = np.random.default_rng(34)
    k_matrix, c_matrix = berreman_matrices(*_random_sample(rng, 8))
    assert k_matrix.dtype == np.float64
    assert c_matrix.dtype == np.float64
    assert k_matrix.shape == (8, 4, 4)
    assert c_matrix.shape == (8, 4, 3)
    assert np.all(np.isfinite(k_matrix))
    assert np.all(np.isfinite(c_matrix))


def test_k_squared_is_the_isotropic_axial_wavenumber():
    # SEP 8 section 4.2, the isotropic limit of V-M1: for eps = n^2 1 the two
    # polarisations share k_z^2 = n^2 omega^2 / c^2 - q^2, and K^2 = k_z^2 1.
    n = 1.5
    omega = np.full(5, _OMEGA_800)
    k_0 = _OMEGA_800 / C
    k_x = np.array([0.0, 0.3, -0.7, 1.0, 0.2]) * k_0
    k_y = np.array([0.0, 0.4, 0.1, -0.9, -1.3]) * k_0
    permittivity = np.broadcast_to(n**2 * np.eye(3), (5, 3, 3)).copy()
    k_matrix, _ = berreman_matrices(permittivity, omega, k_x, k_y)
    k_z_squared = n**2 * omega**2 / C**2 - k_x**2 - k_y**2
    # An entry of K is within about 5 u of its terms, each of order n^2 omega^2/c^2
    # + q^2 over the impedance scale; an entry of K^2 adds two products and a sum,
    # and the reference about five operations: about 17 u of that scale. gamma(16)
    # is 32 u.
    scale = n**2 * k_0**2 + k_x**2 + k_y**2
    for sample in range(5):
        assert_within(
            k_matrix[sample] @ k_matrix[sample],
            k_z_squared[sample] * np.eye(4),
            gamma(16) * scale[sample] * np.ones((4, 4)),
            elementwise=True,
        )


def test_matrices_broadcast_over_leading_axes():
    rng = np.random.default_rng(35)
    permittivity = _random_permittivities(rng, 2).reshape(2, 1, 3, 3)
    omega = _OMEGA_800 * np.array([0.5, 1.0, 1.5])
    k_x = np.array(0.3 * _OMEGA_800 / C)
    k_y = (np.array([-0.2, 0.0, 0.4]) * _OMEGA_800 / C).reshape(1, 3)
    k_matrix, c_matrix = berreman_matrices(permittivity, omega, k_x, k_y)
    assert k_matrix.shape == (2, 3, 4, 4)
    assert c_matrix.shape == (2, 3, 4, 3)
    for i in range(2):
        for j in range(3):
            k_one, c_one = berreman_matrices(
                permittivity[i, 0], omega[j : j + 1], k_x, k_y[0, j : j + 1]
            )
            # Exact: every entry is the same sequence of correctly rounded IEEE
            # operations on the same inputs, broadcast or not.
            assert np.array_equal(k_matrix[i, j], k_one[0])
            assert np.array_equal(c_matrix[i, j], c_one[0])


_EPS = np.eye(3) * 2.0
_ONE = np.array([_OMEGA_800])
_ZERO = np.array([0.0])


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (
            (np.eye(2), _ONE, _ZERO, _ZERO),
            r"permittivity must have shape \(\.\.\., 3, 3\)",
        ),
        (
            (np.ones(3), _ONE, _ZERO, _ZERO),
            r"permittivity must have shape \(\.\.\., 3, 3\)",
        ),
        ((np.full((3, 3), np.nan), _ONE, _ZERO, _ZERO), "permittivity must be finite"),
        ((_EPS + 0.1j, _ONE, _ZERO, _ZERO), "permittivity must be real"),
        (
            (np.diag([2.0, 2.0, 0.0]), _ONE, _ZERO, _ZERO),
            r"permittivity\[\.\.\., 2, 2\]",
        ),
        ((_EPS, np.array([0.0]), _ZERO, _ZERO), "omega must be positive"),
        ((_EPS, np.array([-1.0]), _ZERO, _ZERO), "omega must be positive"),
        ((_EPS, np.array([np.inf]), _ZERO, _ZERO), "omega must be finite"),
        ((_EPS, _ONE, np.array([np.nan]), _ZERO), "k_x must be finite"),
        ((_EPS, _ONE, _ZERO, np.array([-np.inf])), "k_y must be finite"),
        ((_EPS, _ONE, _ZERO + 1j, _ZERO), "k_x must be real"),
        ((_EPS, np.ones(2), np.zeros(3), _ZERO), "must broadcast"),
    ],
)
def test_berreman_matrices_refuse_malformed_arguments(arguments, message):
    # Called past the test session's annotation checks, as production calls it.
    with pytest.raises(CrystalError, match=message):
        unchecked(berreman_matrices)(*arguments)
