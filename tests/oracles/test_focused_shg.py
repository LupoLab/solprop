# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The focused second-harmonic references of SEP 8 Appendix A, against their limits.

``oracles/focused_shg.py`` is the reference of the rows V-N2 and V-N3 (SEP 8 section
7). Each function is held here against a construction that does not share its
integral: the plane-wave sinc^2 law with its first focusing correction, the deep-focus
contour integral, Boyd and Kleinman's optimum as SEP 8 Appendix A quotes it, the
large-walk-off expansion re-derived to its third term, the walk-off average written as
a Gauss-Hermite sum over a Gauss-Legendre ``J``, and the crystal package's own
extraordinary roots.
"""

import math

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar

from builders import uniaxial_medium
from oracles.focused_shg import (
    FocusedPulse,
    boyd_kleinman_h,
    extraordinary_coupling_slope,
    extraordinary_paraxial,
    focused_j,
    pulsed_on_axis,
    pulsed_overlap,
)
from solprop.constants import C
from solprop.crystal import CrystalOrientation, forward_branches

GEOMETRIES = [("cartesian", 1.0), ("line", 0.5)]
"""Each geometry and its focusing exponent ``p``, ``f = (1 + i tau)^-p``."""

OMEGA_1 = 2.0 * math.pi * C / 1030e-9
"""A fundamental at 1030 nm, rad/s."""


def _sinc_terms(phase: float, xi: float, power: float) -> tuple[float, float]:
    """``|J / L|^2`` to first order in ``xi`` at fixed ``phase = sigma xi``.

    ``(1 + i tau)^-p = 1 - i p tau + O(tau^2)``; with ``<.>`` the mean over
    ``tau in [-xi, xi]`` weighed by ``exp(i sigma tau)``, ``<1> = sinc(phase)`` and
    ``<tau> = i xi m_1``, ``m_1 = (sin phase - phase cos phase) / phase^2``, so
    ``|J / L|^2 = sinc^2 + 2 p xi sinc m_1 + O(xi^2)``. Returns both terms.
    """
    sinc = math.sin(phase) / phase
    m_1 = (math.sin(phase) - phase * math.cos(phase)) / phase**2
    return sinc**2, 2.0 * power * xi * sinc * m_1


@pytest.mark.parametrize(("geometry", "power"), GEOMETRIES)
@pytest.mark.parametrize("phase", [1.6, -0.5, -1.6])
@pytest.mark.parametrize("xi", [1e-2, 1e-3])
def test_focused_j_tends_to_the_sinc_law(geometry, power, phase, xi):
    # SEP 8 Appendix A.1, plane-wave limit: at fixed dk L = -2 phase, J / L tends to
    # sinc(dk L / 2) as xi -> 0. The first correction, linear in xi, is the Gouy
    # phase's: it makes the law asymmetric in dk. The remainder is bounded by the
    # second-order Taylor terms, |m_1| <= 1/2 and |<tau^2>| <= xi^2 / 3:
    # (p^2 / 4 + p (p + 1) / 3) xi^2, plus the cubic term's p (p+1) (p+2) xi^3 / 6 and
    # the quadrature's 1e-10 (twice, in a square). Measured: at most 0.57 xi^2
    # (Cartesian, phase -0.5) against 0.92 xi^2.
    value = abs(focused_j(xi, phase / xi, geometry=geometry)) ** 2
    law, first = _sinc_terms(phase, xi, power)
    bound = (
        (power**2 / 4.0 + power * (power + 1.0) / 3.0) * xi**2
        + power * (power + 1.0) * (power + 2.0) * xi**3 / 6.0
        + 4e-10
    )
    assert abs(value - law - first) <= bound
    # The correction is resolved: without it the residual exceeds the bound.
    assert abs(value - law) > bound


@pytest.mark.parametrize("sigma", [1.0, 2.0, -1.0, -2.0])
def test_focused_j_deep_focus_favours_negative_mismatch(sigma):
    # SEP 8 Appendix A.1: for a focus deep inside the crystal, J -> pi b exp(-sigma)
    # for dk < 0 (sigma > 0) and J -> 0 for dk > 0, the contour integral around the
    # pole at tau = i. In units of b, J / b = xi (J / L). Each tail beyond |tau| = xi
    # is at most (1 / |sigma|) (1 / sqrt(1 + xi^2) + pi / 2 - atan(xi)) (by parts),
    # and J / b holds half of their sum. Measured at xi = 100: 0.0086 against 0.020
    # (sigma = 1). A sign error between diffraction and mismatch swaps the two cases.
    xi = 100.0
    value = xi * focused_j(xi, sigma, geometry="cartesian")
    limit = math.pi * math.exp(-sigma) if sigma > 0 else 0.0
    bound = (1.0 / math.sqrt(1.0 + xi**2) + math.pi / 2.0 - math.atan(xi)) / abs(sigma)
    assert abs(value - limit) <= bound


@pytest.mark.parametrize(("geometry", "power"), GEOMETRIES)
@pytest.mark.parametrize(
    ("sigma", "xi"), [(0.57, 2.84), (-0.57, 2.84), (16.0, 0.1), (0.27, 6.0)]
)
def test_boyd_kleinman_h_at_no_walk_off_is_the_focusing_integral(
    geometry, power, sigma, xi
):
    # SEP 8 Appendix A.3: at B = 0, h = |J|^2 / (b L) = xi |J / L|^2 (the
    # normalisation: <|J|^2> = b L h with a centred waist). The double integral and
    # the single one share no code. Each is good to its 1e-10 tolerance of its
    # natural scale; 1e-9 relative holds both (measured at most 4e-15).
    assert boyd_kleinman_h(sigma, 0.0, xi, geometry=geometry) == pytest.approx(
        xi * abs(focused_j(xi, sigma, geometry=geometry)) ** 2, rel=1e-9, abs=0.0
    )


def test_boyd_kleinman_h_has_the_quoted_optimum():
    # SEP 8 Appendix A.1 and A.3 quote Boyd and Kleinman's optimum (their eq. 2.32):
    # h = 1.068 at xi = 2.84 for a centred waist, at negative mismatch in this sign
    # convention. Found here: 1.067725 at xi = 2.8375 and sigma = 0.5736 (so
    # dk L = -2 sigma xi = -3.26; the SEP's |dk| L = 3.2 is that to two figures,
    # rounded down). Held to the quoted digits: 5e-4 in h, 5e-3 in xi; sigma > 0.
    best = minimize(
        lambda point: -point[0] * abs(focused_j(*point, geometry="cartesian")) ** 2,
        x0=[2.8, 0.6],
        method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-13, "maxiter": 2000},
    )
    xi, sigma = best.x
    assert -best.fun == pytest.approx(1.068, abs=5e-4)
    assert xi == pytest.approx(2.84, abs=5e-3)
    assert sigma > 0.5
    # The double integral agrees, at the quoted xi, over sigma.
    at_xi = minimize_scalar(
        lambda s: -boyd_kleinman_h(s, 0.0, 2.84, geometry="cartesian"),
        bounds=(0.3, 0.9),
        method="bounded",
        options={"xatol": 1e-7},
    )
    assert -at_xi.fun == pytest.approx(1.068, abs=5e-4)
    assert at_xi.x > 0.5


def _edge(xi: float, power: float) -> float:
    """``|f(xi)|^2 = (1 + xi^2)^-p``, the focusing factor's square at the faces."""
    return (1.0 + xi * xi) ** (-power)


def _third_order(xi: float, power: float) -> float:
    """The coefficient ``c_3`` of ``B^-3`` in ``h(0, B, xi)``, re-derived.

    With ``a = B^2 / xi`` and ``tau = T +- u / 2``, ``4 xi h`` is the integral of
    ``exp(-a u^2) g_T(u)``, ``g_T(u) = f(T + u/2) conj(f(T - u/2))``, over
    ``|T| + |u| / 2 <= xi``. The strip ``|T| <= xi``, all ``u``, gives
    ``sqrt(pi / a) int |f|^2 + (sqrt(pi) / (4 a^1.5)) int g_T''(0) dT``, with
    ``g'' = Re(f'' conj f) / 2 - |f'|^2 / 2``; the two corners of the strip outside the
    square take ``|f(xi)|^2 / a`` (the ``B^-2`` term) and, from the slope of ``|f|^2``
    at the faces, ``-G'(xi) sqrt(pi) / (8 a^1.5)``, ``G = |f|^2``. Hence
    ``c_3 = (xi^0.5 sqrt(pi) / 16) (int g'' dT + G'(xi) / 2)``.
    """
    from scipy.integrate import quad  # noqa: PLC0415

    def second(t: float) -> float:
        f = (1.0 + 1j * t) ** (-power)
        f_1 = -1j * power * (1.0 + 1j * t) ** (-power - 1.0)
        f_2 = -power * (power + 1.0) * (1.0 + 1j * t) ** (-power - 2.0)
        return 0.5 * (f_2 * np.conj(f)).real - 0.5 * abs(f_1) ** 2

    integral, _ = quad(second, -xi, xi, epsabs=1e-13, epsrel=1e-12)
    slope = -2.0 * power * xi * (1.0 + xi * xi) ** (-power - 1.0)
    return math.sqrt(xi) * math.sqrt(math.pi) / 16.0 * (integral + slope / 2.0)


@pytest.mark.parametrize(
    ("geometry", "power", "focusing"),
    [("cartesian", 1.0, math.atan), ("line", 0.5, math.asinh)],
)
@pytest.mark.parametrize("xi", [1.0, 2.84])
@pytest.mark.parametrize("b", [20.0, 40.0])
def test_boyd_kleinman_h_large_walk_off_forms(geometry, power, focusing, xi, b):
    # SEP 8 Appendix A.3: for large B, h(0, B, xi) tends to
    # sqrt(pi) F(xi) / (2 B sqrt(xi)), F = atan (Cartesian) or asinh (line), for
    # 4 B^2 > xi > 6 / B^2. The appendix states no remainder; re-derived here
    # (_third_order): h = form - |f(xi)|^2 / (4 B^2) + c_3 / B^3 + O(B^-4), the
    # B^-2 term from the square's edges. (At sigma = 0; the optimum over sigma
    # differs from it at B^-3.) Held: the B^-2 term to its own size, and the
    # remainder after three terms to |c_3| / B^4, the next order with coefficient 1.
    # Measured (B = 20, 40): that remainder is at most 0.075 |c_3| / B^4 (Cartesian,
    # xi = 1, B = 20) and falls with B except where it changes sign (line, xi = 2.84).
    value = boyd_kleinman_h(0.0, b, xi, geometry=geometry)
    form = math.sqrt(math.pi) * focusing(xi) / (2.0 * b * math.sqrt(xi))
    edge = _edge(xi, power) / (4.0 * b * b)
    third = _third_order(xi, power)
    assert abs(value - form + edge) <= abs(third) / b**3 * (1.0 + 1.0 / b)
    assert abs(value - form + edge - third / b**3) <= abs(third) / b**4


def _legendre_j(sigma: np.ndarray, xi: float, power: float) -> np.ndarray:
    """``J / L`` by a composite 40 x 30-point Gauss-Legendre rule, vectorised."""
    nodes, weights = np.polynomial.legendre.leggauss(30)
    edges = np.linspace(-xi, xi, 41)
    half = 0.5 * np.diff(edges)
    tau = (0.5 * (edges[1:] + edges[:-1])[:, None] + half[:, None] * nodes).ravel()
    w = (half[:, None] * weights).ravel()
    phase = np.exp(1j * np.multiply.outer(sigma, tau))
    return phase @ (w * (1.0 + 1j * tau) ** (-power)) / (2.0 * xi)


@pytest.mark.parametrize(("geometry", "power"), GEOMETRIES)
@pytest.mark.parametrize("b", [0.5, 1.0, 2.0, 4.0])
@pytest.mark.parametrize(("sigma", "xi"), [(-1.0, 0.5), (0.5, 2.84), (1.5, 2.0)])
def test_boyd_kleinman_h_is_the_walk_off_average(geometry, power, b, sigma, xi):
    # SEP 8 Appendix A.3: h is the average of |J|^2 over the mismatch spread of the
    # walk-off, <|J|^2> = (2 / sqrt(pi)) int exp(-4 s^2) |J(dk + 4 rho s / w_0)|^2 ds,
    # that is h = <xi |J / L(sigma - 4 B s / sqrt(xi))|^2> over the same weight. Here
    # by another method: a 400-point Gauss-Legendre rule in u = 2 s on [-8, 8] (the
    # weight exp(-u^2) is below 1e-27 beyond) and a Gauss-Legendre J, against the
    # oracle's adaptive double integral in tau. (Gauss-Hermite nodes are too sparse
    # for |J|^2's oscillation in u, period pi / (2 B sqrt(xi)).) Measured agreement:
    # at most 3e-14 relative; 1e-8 holds the oracle's two nested 1e-10 tolerances.
    nodes, weights = np.polynomial.legendre.leggauss(400)
    u = 8.0 * nodes
    weights = 8.0 * weights * np.exp(-(u**2)) / math.sqrt(math.pi)
    detuned = sigma - 4.0 * b * (u / 2.0) / math.sqrt(xi)
    average = float(np.sum(weights * xi * np.abs(_legendre_j(detuned, xi, power)) ** 2))
    assert boyd_kleinman_h(sigma, b, xi, geometry=geometry) == pytest.approx(
        average, rel=1e-8, abs=0.0
    )


def _wide(geometry: str, xi: float, sigma: float, *, rho: float = 0.0, fwhm=math.inf):
    """A centred 1 mm waist at 1030 nm, index 1.5: ``dk / k_1 = sigma delta^2 / 2``."""
    n_1, waist = 1.5, 1e-3
    k_1 = n_1 * OMEGA_1 / C
    confocal = k_1 * waist**2
    mismatch = -2.0 * sigma / confocal
    n_2 = n_1 + mismatch * C / (2.0 * OMEGA_1)
    length = xi * confocal
    pulse = FocusedPulse(
        geometry, OMEGA_1, n_1, n_2, waist, length, length / 2.0, fwhm, rho
    )
    return pulse, confocal, mismatch, k_1


@pytest.mark.parametrize(("geometry", "power"), GEOMETRIES)
@pytest.mark.parametrize(("sigma", "xi", "b"), [(0.57, 2.84, 0.0), (-1.0, 1.0, 1.5)])
def test_pulsed_overlap_continuous_wave_limit(geometry, power, sigma, xi, b):
    # The pulsed, anisotropic reference reduces for a continuous wave in an isotropic
    # medium to b L h(sigma, B, xi): its q integral is done in closed form, h's not.
    # Its harmonic diffracts with k_2 = n_2 omega_2 / c, A.1's with 2 k_1: a relative
    # error dk / (2 k_1) in the diffraction, a phase of at most that times xi over the
    # crystal. On a 1 mm waist dk / k_1 = sigma (2 / k_1 w_0)^2 / 2 is about 1e-8.
    # Bound: (dk / k_1)(1 + xi) + 1e-9 (h's tolerance); measured at most 1.8e-9.
    pulse, confocal, mismatch, k_1 = _wide(geometry, xi, sigma)
    rho = 2.0 * b / math.sqrt(pulse.length * k_1)  # B = rho sqrt(L k_1) / 2
    pulse = FocusedPulse(
        geometry, OMEGA_1, pulse.n_1, pulse.n_2, pulse.waist, pulse.length,
        pulse.focus, math.inf, rho,
    )  # fmt: skip
    expected = (
        confocal * pulse.length * boyd_kleinman_h(sigma, b, xi, geometry=geometry)
    )
    bound = abs(mismatch) / k_1 * (1.0 + xi) + 1e-9
    assert pulsed_overlap(pulse) == pytest.approx(expected, rel=bound, abs=0.0)


@pytest.mark.parametrize(("geometry", "power"), GEOMETRIES)
@pytest.mark.parametrize(("sigma", "xi"), [(0.57, 2.84), (-1.6, 1.0)])
def test_pulsed_on_axis_continuous_wave_limit(geometry, power, sigma, xi):
    # The on-axis ratio A_2 / (i kappa A_1^2) at the exit of a centred focus is
    # exp(i dk L / 2) (1 + i xi)^p J (module docstring of the oracle: the harmonic
    # leaves with the frame phase exp(i dk L) and the source's phase is referred to
    # the waist, L / 2 in; the harmonic's Gouy factor (1 + i xi)^-p against the
    # fundamental's squared, (1 + i xi)^-2p). Bound as above; measured at most 2.6e-8
    # (Cartesian, sigma = -1.6, against 7.7e-8).
    pulse, _, mismatch, k_1 = _wide(geometry, xi, sigma)
    length = pulse.length
    expected = (
        np.exp(0.5j * mismatch * length)
        * (1.0 + 1j * xi) ** power
        * length
        * focused_j(xi, sigma, geometry=geometry)
    )
    bound = abs(mismatch) / k_1 * (1.0 + xi) + 1e-9
    assert abs(pulsed_on_axis(pulse) / expected - 1.0) <= bound


@pytest.mark.parametrize("geometry", ["cartesian", "line"])
@pytest.mark.parametrize("phase", [1.6, -1.6])
def test_pulsed_overlap_plane_wave_limit(geometry, phase):
    # On a 1 m waist (xi about 1e-6) the pulsed reference is the plane-wave pulse:
    # the harmonic at Omega = omega_3 - 2 omega_1 is weighed by |FT s^2|^2 =
    # exp(-T^2 Omega^2 / 2) (T^2 = fwhm^2 / (4 ln 2)), carries kappa's omega_3^2 and
    # the mismatch dk (omega_3 / 2 omega_1) of constant indices: the average of
    # (omega_3 / 2 omega_1)^2 L^2 sinc^2(dk(Omega) L / 2), written here with 60
    # Gauss-Hermite nodes. 90 fs at 1030 nm, dk L = -2 phase over 1 mm. The beam's
    # remaining paraxial and focusing terms are of order xi and (2 / k_1 w_0)^2,
    # below 1e-8; measured agreement 1.4e-10.
    fwhm, length, n_1 = 90e-15, 1e-3, 1.5
    mismatch = -2.0 * phase / length
    n_2 = n_1 + mismatch * C / (2.0 * OMEGA_1)
    pulse = FocusedPulse(geometry, OMEGA_1, n_1, n_2, 1.0, length, length / 2, fwhm)
    spread = fwhm / (2.0 * math.sqrt(math.log(2.0)))
    nodes, weights = np.polynomial.hermite.hermgauss(60)
    shift = math.sqrt(2.0) * nodes / spread
    scale = 1.0 + shift / (2.0 * OMEGA_1)
    sinc = np.sinc(mismatch * scale * length / (2.0 * math.pi))
    expected = float(
        np.sum(weights * scale**2 * (length * sinc) ** 2) / np.sum(weights)
    )
    assert pulsed_overlap(pulse) == pytest.approx(expected, rel=1e-8, abs=0.0)
    # The pulse's factor is resolved: about 1e-4 at 90 fs.
    assert abs(expected / (length * math.sin(phase) / phase) ** 2 - 1.0) > 1e-5


@pytest.mark.parametrize("theta", [0.3, math.pi / 4, 1.2, math.pi / 2])
@pytest.mark.parametrize(("n_o", "n_e"), [(1.66, 1.55), (1.5, 1.52)])
def test_extraordinary_paraxial_matches_the_branch_roots(theta, n_o, n_e):
    # The harmonic's paraxial branch (the oracle's extraordinary_paraxial, from the
    # index ellipsoid) against the crystal package's forward roots, the eigenvalues
    # of the Berreman matrix, at q = +-h along x and y: rho from the centred first
    # difference, m from the second. h = 3e-4 omega / c: the truncation is
    # (h / k)^2 of the next derivative, about 1e-7; rounding of k_z (about 1e-15
    # relative, 1e7 rad/m) gives 4 eps k_z / h^2 in the second difference, a few
    # 1e-8 of m. 1e-6 holds both; measured at most 3.8e-8.
    medium = uniaxial_medium(n_o, n_e)
    orientation = CrystalOrientation.from_wave_normal(theta, 0.0)
    omega = 2.0 * OMEGA_1
    permittivity = medium.permittivity_lab(np.asarray(omega), orientation)
    k = omega / C
    h = 3e-4 * k
    steps = np.array([0.0, h, -h, 0.0, 0.0])
    k_x, k_y = steps, np.array([0.0, 0.0, 0.0, h, -h])
    roots = forward_branches(
        np.broadcast_to(permittivity, (5, 3, 3)),
        np.full(5, omega),
        k_x,
        k_y,
        separation_margin=1e-3,
    ).k_z
    n_theta, rho, m_x, m_y = extraordinary_paraxial(n_o, n_e, theta)
    # The extraordinary root is the one whose index at q = 0 is n(theta).
    branch = int(np.argmin(np.abs(roots[0] / k - n_theta)))
    k_z = roots[:, branch]
    k_2 = n_theta * k
    assert k_z[0] == pytest.approx(k_2, rel=1e-13, abs=0.0)
    measured_rho = -(k_z[1] - k_z[2]) / (2.0 * h)
    measured_x = -k_2 * (k_z[1] - 2.0 * k_z[0] + k_z[2]) / h**2
    measured_y = -k_2 * (k_z[3] - 2.0 * k_z[0] + k_z[4]) / h**2
    assert measured_rho == pytest.approx(rho, abs=1e-6)
    assert measured_x == pytest.approx(m_x, abs=1e-6)
    assert measured_y == pytest.approx(m_y, abs=1e-6)


@pytest.mark.parametrize("theta", [0.3, math.pi / 4, 1.2, 3.0 * math.pi / 4])
@pytest.mark.parametrize(("n_o", "n_e"), [(1.5065, 1.4935), (1.66, 1.55)])
def test_extraordinary_coupling_slope_matches_the_branch_fields(theta, n_o, n_e):
    # The coupling's first-order dependence on the harmonic's direction (the oracle's
    # extraordinary_coupling_slope, from D normal to the wave normal and the flux of
    # E x H) against the crystal package's equal-flux branch fields: the component
    # along the optic axis of the extraordinary field at q_x = +-h, h = 1e-4 omega / c.
    # The centred difference's truncation is (h / k)^2 of the next derivative, about
    # 1e-8 relative; the fields' rounding, about 1e-15, over 2 h / k gives 1e-11.
    # Bound 1e-6 of the slope's scale 1 / k; measured at most 1.3e-9. (The oracle's
    # value is (cot theta - tan rho) / k to 1e-9.)
    medium = uniaxial_medium(n_o, n_e)
    orientation = CrystalOrientation.from_wave_normal(theta, 0.0)
    omega = 2.0 * OMEGA_1
    permittivity = medium.permittivity_lab(np.asarray(omega), orientation)
    k = omega / C
    h = 1e-4 * k
    branches = forward_branches(
        np.broadcast_to(permittivity, (3, 3, 3)),
        np.full(3, omega),
        np.array([0.0, h, -h]),
        np.zeros(3),
        separation_margin=1e-3,
    )
    n_theta = extraordinary_paraxial(n_o, n_e, theta)[0]
    branch = int(np.argmin(np.abs(branches.k_z[0] / k - n_theta)))
    axis = np.asarray(orientation.rotation)[:, 2]  # principal axis 3, the optic axis
    along = np.abs(branches.electric[:, :, branch] @ axis)
    measured = (along[1] - along[2]) / (2.0 * h * along[0])
    k_2 = n_theta * k
    expected = extraordinary_coupling_slope(n_o, n_e, theta, k_2)
    assert measured == pytest.approx(expected, abs=1e-6 / k_2)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: focused_j(0.0, 1.0, geometry="line"), "xi must be"),
        (lambda: focused_j(1.0, 1.0, geometry="line", rtol=0.1), "rtol must be"),
        (lambda: focused_j(1.0, math.nan, geometry="line"), "sigma must be"),
        (lambda: focused_j(1.0, 1.0, 2.0, geometry="line"), "sigma must be"),
        (lambda: boyd_kleinman_h(1.0, -1.0, 1.0, geometry="line"), "B non-negative"),
        (lambda: focused_j(1.0, 1.0, geometry="radial"), "geometry"),  # pyright: ignore[reportArgumentType]
    ],
)
def test_focused_j_refuses_bad_input(call, message):
    # The oracle's own guards: a reference that silently integrated a meaningless
    # input would pass for a value.
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize("geometry", ["cartesian", "line"])
@pytest.mark.parametrize("phase", [1.6, -1.6])
def test_pulsed_on_axis_plane_wave_limit(geometry, phase):
    # On a 1 m waist the on-axis reference is the plane-wave pulse's analytic signal at
    # its peak: the harmonic at Omega weighed by FT s^2 ~ exp(-T^2 Omega^2 / 4) once,
    # times kappa's omega_3 / (2 omega_1) and the slice sum
    # int_0^L exp(i dk(Omega) (L - z)) dz = L exp(i dk L / 2) sinc(dk L / 2), with
    # dk(Omega) = dk (omega_3 / 2 omega_1) for constant indices; the fundamental's
    # signal at its peak is 1. Written with 60 Gauss-Hermite nodes. The beam's own
    # terms are of order xi and (2 / k_1 w_0)^2, below 1e-8; held to 1e-8 relative;
    # measured 1.3e-10. The pulse's own factor is 1.3e-4.
    fwhm, length, n_1 = 90e-15, 1e-3, 1.5
    mismatch = -2.0 * phase / length
    n_2 = n_1 + mismatch * C / (2.0 * OMEGA_1)
    pulse = FocusedPulse(geometry, OMEGA_1, n_1, n_2, 1.0, length, length / 2, fwhm)
    spread = fwhm / (2.0 * math.sqrt(math.log(2.0)))
    nodes, weights = np.polynomial.hermite.hermgauss(60)
    scale = 1.0 + (2.0 * nodes / spread) / (2.0 * OMEGA_1)
    dk = mismatch * scale
    slices = length * np.exp(0.5j * dk * length) * np.sinc(dk * length / (2 * math.pi))
    expected = complex(np.sum(weights * scale * slices) / np.sum(weights))
    assert abs(pulsed_on_axis(pulse) / expected - 1.0) <= 1e-8
    # The pulse's factor is resolved against the continuous wave's.
    continuous = length * np.exp(0.5j * mismatch * length) * math.sin(phase) / phase
    assert abs(expected / continuous - 1.0) > 1e-5
