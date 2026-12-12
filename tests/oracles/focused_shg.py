# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Second-harmonic generation by a focused Gaussian beam, by quadrature.

The references of SEP 8 Appendix A for the rows V-N2 (*Focused SHG*) and V-N3
(*Focused SHG with walk-off*) of section 7. They are written from the undepleted
paraxial equations, re-derived here, and are independent of ``solprop``.

**Conventions.** Optics convention, ``E = Re[A exp(i(k z - omega t))]``; wave 1 the
fundamental and wave 2 the harmonic, ``omega_2 = 2 omega_1``, ``dk = k_2 - 2 k_1``;
``w_0`` the waist (1/e radius of the field), ``b = k_1 w_0^2`` the confocal parameter,
``tau = 2 z / b`` with ``z`` measured from the waist.

**The equation.** The harmonic's paraxial equation with its quadratic source is
``dA_2/dz - (i / 2 k_2) lap A_2 = i kappa A_1^2 exp(-i dk z)``; in the equal-flux form
of SEP 8 section 4.11, ``kappa = omega_1 C / c`` with ``C`` the branch coupling. The
fundamental is the free Gaussian beam ``A_1 = a_1 (1 + i tau)^-p exp(-r^2 / (w_0^2
(1 + i tau)))``, with ``p = 1`` on the Cartesian geometry (two transverse axes) and
``p = 1/2`` on the line (one). Its square is ``a_1^2 (1 + i tau)^-p u`` with
``u = (1 + i tau)^-p exp(-2 r^2 / (w_0^2 (1 + i tau)))``, a free Gaussian beam of
waist ``w_0 / sqrt(2)`` at the wavenumber ``2 k_1``, whose confocal parameter is ``b``
again. Taking ``k_2 = 2 k_1`` in the harmonic's diffraction (an error of relative order
``dk / k_1``), ``A_2 = a_2(z) u`` solves the equation with
``a_2' = i kappa a_1^2 exp(-i dk z) (1 + i tau)^-p``, so

    a_2(z) = i kappa a_1^2 J,    J = int exp(-i dk z') (1 + 2 i z' / b)^-p dz'

over the crystal. With the waist a distance ``f`` inside the entrance face and
``mu = (L - 2 f) / L`` (0 for a centred waist), ``tau`` runs from ``-xi (1 - mu)`` to
``xi (1 + mu)``, ``xi = L / b``, and with ``sigma = -b dk / 2``

    J / L = (1 / (2 xi)) int exp(i sigma tau) (1 + i tau)^-p dtau.

The phase of ``J`` is referred to the waist; a field whose carriers are referred to
another plane ``z_r`` (measured from the waist) carries a further ``exp(-i dk z_r)``.

**Powers.** On the Cartesian geometry the fundamental's power is
``(1/2) eps0 c |a_1|^2 pi w_0^2 / 2`` and the harmonic's ``(1/2) eps0 c |a_2|^2
pi w_0^2 / 4`` (equal-flux amplitudes; the areas are the integrals of
``exp(-2 r^2 / w_0^2)`` and ``exp(-4 r^2 / w_0^2)``), so
``P_2 = 2 omega_1^2 C^2 P_1^2 |J|^2 / (pi w_0^2 eps0 c^3)``. On the line, per unit
width, the widths are ``w_0 sqrt(pi / 2)`` and ``w_0 sqrt(pi) / 2`` and
``P_2' = 2 omega_1^2 C^2 P_1'^2 |J|^2 / (sqrt(pi) w_0 eps0 c^3)``.

**Walk-off.** A harmonic plane-wave component at transverse wavevector ``q`` sees the
mismatch ``dk - rho q_x`` when the harmonic walks off at the angle ``rho`` along
``x``, and the source's transverse spectrum is ``exp(-q^2 w_0^2 / 8)``. The power is
then ``|J|^2`` averaged over ``q_x`` with the weight ``exp(-q_x^2 w_0^2 / 4)``: with
``q_x = -4 s / w_0``, ``<|J|^2> = (2 / sqrt(pi)) int exp(-4 s^2) |J(dk + 4 rho s /
w_0)|^2 ds``. Written as a double integral over ``tau`` and ``tau'``, the average over
``s`` is the Gaussian ``exp(-(B^2 / xi) (tau - tau')^2)`` with
``B = rho sqrt(L k_1) / 2``. For a centred waist ``<|J|^2> = b L h`` with

    h(sigma, B, xi) = (1 / (4 xi)) int int exp(i sigma (tau - tau')
                      - (B^2 / xi) (tau - tau')^2) f(tau) conj(f(tau')) dtau dtau',

``f = (1 + i tau)^-p``, both integrals over ``[-xi, xi]`` (SEP 8 Appendix A.3, which
gives the Cartesian form and its line counterpart). At ``B = 0``,
``h = |J|^2 / (b L) = xi |J / L|^2``.

The functions take ``sigma``, ``B`` and ``xi``, dimensionless, and integrate with
:func:`scipy.integrate.quad` to the stated tolerance, relative to each integral's
natural scale (the integrands are at most 1 in magnitude).
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.integrate import quad

__all__ = [
    "FocusedPulse",
    "boyd_kleinman_h",
    "extraordinary_coupling_slope",
    "extraordinary_paraxial",
    "focused_j",
    "pulsed_on_axis",
    "pulsed_overlap",
]

Geometry = Literal["cartesian", "line"]

_LIMIT = 400
"""The subdivision limit of every adaptive quadrature."""


def _power(geometry: Geometry) -> float:
    """The exponent ``p`` of the focusing factor ``(1 + i tau)^-p``."""
    if geometry == "cartesian":
        return 1.0
    if geometry == "line":
        return 0.5
    raise ValueError(f"geometry must be 'cartesian' or 'line', got {geometry!r}")


def _check(xi: float, rtol: float) -> None:
    if not (math.isfinite(xi) and xi > 0.0):
        raise ValueError(f"xi must be finite and positive, got {xi!r}")
    if not (math.isfinite(rtol) and 0.0 < rtol < 1e-2):
        raise ValueError(f"rtol must be in (0, 1e-2), got {rtol!r}")


def focused_j(
    xi: float,
    sigma: float,
    mu: float = 0.0,
    *,
    geometry: Geometry,
    rtol: float = 1e-10,
) -> complex:
    """Return ``J / L``: the focusing integral over the crystal divided by its length.

    ``J / L = (1 / (2 xi)) int exp(i sigma tau) (1 + i tau)^-p dtau`` from
    ``-xi (1 - mu)`` to ``xi (1 + mu)``, with ``p = 1`` (Cartesian) or ``1/2`` (line),
    ``xi = L / b``, ``sigma = -b dk / 2`` and ``mu = (L - 2 f) / L`` for a waist a
    distance ``f`` inside the entrance face. The phase is referred to the waist. In
    the plane-wave limit (``xi -> 0`` at fixed ``dk L``) it tends to
    ``sinc(dk L / 2)``, ``sinc x = sin x / x``, times the phase of the waist's offset
    from the crystal's centre.

    Parameters
    ----------
    xi : float
        ``L / b``, finite and positive.
    sigma : float
        ``-b dk / 2``, finite.
    mu : float
        The waist's offset, in ``[-1, 1]``: 0 at the centre, -1 at the entrance
        face, 1 at the exit face.
    geometry : {"cartesian", "line"}
        Two transverse axes or one.
    rtol : float
        The quadrature's relative tolerance, in ``(0, 1e-2)``.
    """
    _check(xi, rtol)
    if not (math.isfinite(sigma) and -1.0 <= mu <= 1.0):
        raise ValueError(
            f"sigma must be finite and mu in [-1, 1], got {sigma!r}, {mu!r}"
        )
    power = _power(geometry)

    def integrand(tau: float) -> complex:
        return complex(math.cos(sigma * tau), math.sin(sigma * tau)) * (
            1.0 + 1j * tau
        ) ** (-power)

    low, high = -xi * (1.0 - mu), xi * (1.0 + mu)
    # The integrand is at most 1 in magnitude, so ``rtol (high - low)`` is `rtol` of
    # the integral's natural scale: an absolute error of `rtol` in J / L.
    value, _ = quad(
        integrand,
        low,
        high,
        epsabs=rtol * (high - low),
        epsrel=rtol,
        limit=_LIMIT,
        complex_func=True,
    )
    return complex(value) / (2.0 * xi)


def boyd_kleinman_h(
    sigma: float,
    b: float,
    xi: float,
    *,
    geometry: Geometry,
    rtol: float = 1e-10,
) -> float:
    """Return Boyd and Kleinman's focusing function ``h(sigma, B, xi)``, centred waist.

    The double integral of the module docstring, written as an outer integral over
    ``tau`` and an inner one over ``u = tau - tau'``, whose Gaussian
    ``exp(-(B^2 / xi) u^2)`` peaks at ``u = 0`` inside every inner interval (a
    breakpoint there). Only the real part is integrated: the integrand is Hermitian
    under ``tau <-> tau'``, so its imaginary part integrates to zero.

    Parameters
    ----------
    sigma : float
        ``-b dk / 2``, finite.
    b : float
        The walk-off parameter ``B = rho sqrt(L k_1) / 2``, finite and non-negative.
    xi : float
        ``L / b`` with ``b`` the confocal parameter, finite and positive.
    geometry : {"cartesian", "line"}
        Two transverse axes or one.
    rtol : float
        The relative tolerance of each quadrature, in ``(0, 1e-2)``.
    """
    _check(xi, rtol)
    if not (math.isfinite(sigma) and math.isfinite(b) and b >= 0.0):
        raise ValueError(
            f"sigma must be finite and B non-negative, got {sigma!r}, {b!r}"
        )
    power = _power(geometry)
    rate = b * b / xi
    # The inner integral is at most int exp(-rate u^2) du over the window: the lesser
    # of 2 xi and sqrt(pi / rate); its absolute tolerance is `rtol` of that, and the
    # outer one's `rtol` of 2 xi times it.
    scale = 2.0 * xi if b == 0.0 else min(2.0 * xi, math.sqrt(math.pi / rate))

    def focus(tau: float) -> complex:
        return (1.0 + 1j * tau) ** (-power)

    def inner(tau: float) -> float:
        # int over u in [tau - xi, tau + xi] of exp(i sigma u - rate u^2) conj(f(tau -
        # u)), times f(tau); the real part.
        f_tau = focus(tau)

        def integrand(u: float) -> float:
            phase = complex(math.cos(sigma * u), math.sin(sigma * u))
            return (
                phase * math.exp(-rate * u * u) * f_tau * np.conj(focus(tau - u))
            ).real

        value, _ = quad(
            integrand,
            tau - xi,
            tau + xi,
            epsabs=rtol * scale,
            epsrel=rtol,
            limit=_LIMIT,
            points=[0.0],
        )
        return value

    value, _ = quad(
        inner, -xi, xi, epsabs=rtol * 2.0 * xi * scale, epsrel=rtol, limit=_LIMIT
    )
    return value / (4.0 * xi)


# --- The pulsed, anisotropic generalisation ---------------------------------------


@dataclass(frozen=True)
class FocusedPulse:
    """A Gaussian pulse in a Gaussian beam, and the harmonic's paraxial branch.

    The fundamental: carrier ``omega_1`` (rad/s), constant index ``n_1``, waist
    ``waist`` (m, the 1/e radius of the field, the same at every frequency), a distance
    ``focus`` (m) inside the entrance face of a crystal of length ``length`` (m), and
    an unchirped Gaussian pulse of intensity FWHM ``fwhm`` (s; ``math.inf`` for a
    continuous wave). The harmonic: index ``n_2`` along ``z`` at ``q = 0``, so
    ``k_2 = n_2 omega / c``, and the paraxial branch
    ``k_z = k_2 - rho q_x - m_x q_x^2 / (2 k_2) - m_y q_y^2 / (2 k_2)``: ``walk_off``
    is ``rho`` (rad; the beam moves towards ``+x`` for ``rho > 0``) and ``curvature``
    is ``(m_x, m_y)`` (1 for an isotropic medium). Both indices are constant over
    their bands, so ``rho`` and ``m`` do not depend on frequency. ``coupling_slope``
    (m) is ``s`` of the coupling's dependence on the harmonic's direction,
    ``C(q) = C(0) (1 + s q_x)`` (:func:`extraordinary_coupling_slope`); Appendix A
    takes it as zero.
    """

    geometry: Geometry
    omega_1: float
    n_1: float
    n_2: float
    waist: float
    length: float
    focus: float
    fwhm: float
    walk_off: float = 0.0
    curvature: tuple[float, float] = (1.0, 1.0)
    coupling_slope: float = 0.0


_SPEED = 299792458.0
"""The speed of light in vacuum, m/s (exact). The oracle keeps its own constant rather
than ``solprop.constants.C``, so that it shares nothing with the package it checks."""


def _hermite(count: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite nodes and weights for ``exp(-x^2)``, weights summing to one."""
    nodes, weights = np.polynomial.hermite.hermgauss(count)
    return nodes, weights / np.sum(weights)


def _legendre(length: float, panels: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre nodes and weights on ``[0, length]``."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(0.0, length, panels + 1)
    half = 0.5 * np.diff(edges)
    middle = 0.5 * (edges[1:] + edges[:-1])
    z = (middle[:, None] + half[:, None] * nodes[None, :]).ravel()
    w = (half[:, None] * weights[None, :]).ravel()
    return z, w


def _pair(
    pulse: FocusedPulse, omega_a: np.ndarray, omega_b: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The product of two beams at ``z``, per transverse axis, in ``q`` space.

    The beams at angular frequencies ``omega_a`` and ``omega_b`` (arrays of one
    shape ``S``) are ``(1 + i tau_j)^-1/2 exp(-x^2 / (w_0^2 (1 + i tau_j)))`` per axis,
    ``tau_j = 2 (z - focus) / (k_j w_0^2)``. Their product is
    ``c exp(-beta x^2)``; its transform ``int exp(-i q x) dx`` is
    ``c sqrt(pi / beta) exp(-q^2 / (4 beta))``. Returns ``c sqrt(pi / beta)`` and
    ``1 / (4 beta)``, shape ``S + z.shape``.
    """
    w2 = pulse.waist**2
    shift = (z - pulse.focus)[None, :]
    tau_a = 2.0 * shift / (pulse.n_1 * omega_a.ravel()[:, None] / _SPEED * w2)
    tau_b = 2.0 * shift / (pulse.n_1 * omega_b.ravel()[:, None] / _SPEED * w2)
    beta = (1.0 / (1.0 + 1j * tau_a) + 1.0 / (1.0 + 1j * tau_b)) / w2
    factor = np.sqrt(np.pi / beta) / (
        np.sqrt(1.0 + 1j * tau_a) * np.sqrt(1.0 + 1j * tau_b)
    )
    shape = (*np.shape(omega_a), z.size)
    return factor.reshape(shape), (0.25 / beta).reshape(shape)


def _axes(pulse: FocusedPulse) -> tuple[tuple[float, float, float], ...]:
    """``(m, rho, s)`` per transverse axis: x, and y on the Cartesian geometry."""
    _power(pulse.geometry)
    m_x, m_y = pulse.curvature
    x = (m_x, pulse.walk_off, pulse.coupling_slope)
    return (x,) if pulse.geometry == "line" else (x, (m_y, 0.0, 0.0))


def pulsed_overlap(
    pulse: FocusedPulse,
    *,
    spectral_nodes: tuple[int, int] = (10, 8),
    z_panels: int = 8,
    z_order: int = 16,
) -> float:
    """Return the effective ``<|J|^2>`` of a pulse, m^2.

    The harmonic's energy is ``U_2 = K int P_1(t)^2 dt <|J|^2>``, with ``K`` the
    continuous-wave prefactor at ``omega_1`` of the module docstring
    (``2 omega_1^2 C^2 / (pi w_0^2 eps0 c^3)``, or ``/ (sqrt(pi) w_0 ...)`` on the
    line). For a continuous wave in an isotropic medium (``m = 1``) this is ``|J|^2``,
    or ``b L h(sigma, B, xi)`` with walk-off, up to terms of order ``dk / k_1``.

    **Derivation.** The harmonic component at ``(q, omega_3)`` in the frame of its own
    propagation is ``i kappa(omega_3) int dz exp(i D z) S(q, z)`` with
    ``D = k_a + k_b - k_2(omega_3)`` and ``S`` the transform of the product of the two
    fundamental beams at ``omega_a + omega_b = omega_3`` times
    ``exp(i (m q^2 / (2 k_2) + rho q_x) z)``. Its energy is ``int dq |.|^2``; per axis
    the ``q`` integral of ``S(q, z) conj(S(q, z'))`` is Gaussian:
    ``c(z) conj(c'(z')) sqrt(pi / g) exp(-rho^2 (z - z')^2 / (4 g))`` with
    ``g = 1 / (4 beta) + 1 / (4 conj(beta')) - i m (z - z') / (2 k_2)``. Divided by
    ``pi^(3/2) w_0`` per axis, it is ``f(tau) conj(f(tau'))`` for equal frequencies in
    an isotropic medium (the module docstring's ``h`` integrand). The pulse enters
    through the frequencies: with ``s(t)`` the field's envelope (peak 1) and
    ``s~`` its spectrum, the harmonic's energy at ``Omega = omega_3 - 2 omega_1``
    weighs the pair ``(omega_a, omega_b) = (omega_1 + Omega / 2 +- nu)`` with
    ``s~(Omega / 2 + nu) s~(Omega / 2 - nu)`` in each of the two factors (``nu`` and
    ``nu'``). A coupling ``C(0) (1 + s q_x)`` multiplies the ``q_x`` integrand by
    ``(1 + s q_x)^2``; with ``a = rho (z - z')`` the integrand is
    ``exp(-g q^2 + i a q)``, whose moments give the factor
    ``1 + i s a / g + s^2 (1 / (2 g) - a^2 / (4 g^2))``. For a Gaussian,
    ``s~ ~ exp(-T^2 nu^2 / 2)`` with ``T^2 = fwhm^2 / (4 ln 2)``, one factor is
    ``exp(-T^2 (Omega^2 / 4 + nu^2))`` and the weight of the two is
    ``exp(-T^2 Omega^2 / 2) exp(-T^2 nu^2) exp(-T^2 nu'^2)``: Gauss-Hermite nodes
    in ``Omega``, ``nu`` and ``nu'``. ``kappa`` carries ``omega_3``, so each node is
    weighed by ``(omega_3 / (2 omega_1))^2``. The weights' sum is ``int s^4 dt``, times
    ``int P_1^2 dt / P_1(0)^2``'s constant, so the normalised average is the factor of
    ``K int P_1^2 dt``. Group-velocity mismatch enters through ``D(Omega)``, the
    harmonic's bandwidth through ``kappa`` and every confocal parameter through
    ``k_a``, ``k_b``, ``k_2``.

    The ``z`` integrals use composite Gauss-Legendre rules (`z_panels` panels of
    `z_order` nodes); `spectral_nodes` are the Gauss-Hermite counts in ``Omega`` and
    in each of ``nu``, ``nu'`` (one node each for a continuous wave).
    """
    axes = _axes(pulse)
    omega_1 = pulse.omega_1
    if math.isinf(pulse.fwhm):
        big = small = np.zeros(1)
        big_w = small_w = np.ones(1)
    else:
        spread = pulse.fwhm / (2.0 * math.sqrt(math.log(2.0)))  # T
        x, big_w = _hermite(spectral_nodes[0])
        big = math.sqrt(2.0) * x / spread  # exp(-T^2 Omega^2 / 2) = exp(-x^2)
        x, small_w = _hermite(spectral_nodes[1])
        small = x / spread  # exp(-T^2 nu^2) = exp(-x^2)
    z, z_w = _legendre(pulse.length, z_panels, z_order)
    dz = z[:, None] - z[None, :]
    weight = z_w[:, None] * z_w[None, :]
    total = 0.0
    for omega_shift, w_big in zip(big, big_w, strict=True):
        omega_3 = 2.0 * omega_1 + omega_shift
        k_2 = pulse.n_2 * omega_3 / _SPEED
        mismatch = (2.0 * pulse.n_1 - 2.0 * pulse.n_2) * omega_3 / (2.0 * _SPEED)
        factor, inverse = _pair(
            pulse, omega_3 / 2.0 + small, omega_3 / 2.0 - small, z
        )  # (n_nu, n_z)
        kernel = np.exp(1j * mismatch * dz)[None, None] * np.ones(
            (small.size, small.size, 1, 1)
        )
        for m, rho, slope in axes:
            g = (
                inverse[:, None, :, None]
                + np.conj(inverse)[None, :, None, :]
                - 1j * m * dz[None, None] / (2.0 * k_2)
            )
            kernel = kernel * (
                factor[:, None, :, None]
                * np.conj(factor)[None, :, None, :]
                * np.sqrt(np.pi / g)
                * np.exp(-(rho**2) * dz[None, None] ** 2 / (4.0 * g))
                * (
                    1.0
                    + 1j * slope * rho * dz[None, None] / g
                    + slope**2 * (0.5 / g - (rho * dz[None, None]) ** 2 / (4.0 * g**2))
                )
                / (np.pi**1.5 * pulse.waist)
            )
        overlap = np.einsum("ijab,ab->ij", kernel, weight)
        average = np.einsum("i,j,ij->", small_w, small_w, overlap)
        total += w_big * (omega_3 / (2.0 * omega_1)) ** 2 * average
    return float(np.real(total))


def pulsed_on_axis(
    pulse: FocusedPulse,
    *,
    spectral_nodes: tuple[int, int] = (10, 8),
    z_panels: int = 8,
    z_order: int = 16,
) -> complex:
    """Return ``A_2 / (i kappa A_1^2)`` on the axis at the exit and the pulse's peak, m.

    Both amplitudes are read at ``x = 0`` (and ``y = 0``), ``z = L`` and ``t = 0``, in
    the frame of the fundamental's group delay, with carriers referred to the
    entrance face, as the optics-convention analytic signals of the two waves;
    ``kappa = omega_1 C / c``. For a continuous wave in an isotropic medium with the
    waist at the centre it is ``exp(i dk L / 2) (1 + i xi)^p J``, ``J`` referred to the
    waist (:func:`focused_j` times ``L``), the harmonic's Gouy phase against the
    fundamental's squared.

    **Derivation.** The harmonic component at ``(q, omega_3)`` leaves with
    ``exp(i (k_z - beta_1 omega_3) (L - z))`` from the slice at ``z``, ``beta_1 =
    n_1 / c``: per axis the inverse transform at ``x = 0`` of the beam product's
    transform times that phase is
    ``c(z) sqrt(pi / eta) exp(-rho^2 (L - z)^2 / (4 eta)) / (2 pi)`` with
    ``eta = 1 / (4 beta) + i m (L - z) / (2 k_2)``, and the phase at ``q = 0`` is
    ``exp(i dk(omega_3) (L - z))``, ``dk(omega_3) = (n_2 - n_1) omega_3 / c``. At
    ``t = 0`` the analytic signal is the average over the spectrum with the weights
    of :func:`pulsed_overlap` (one factor ``s~ s~``, and ``kappa`` to the first power);
    the fundamental's is the average of ``prod (1 + i tau(L))^-1/2`` with weight
    ``s~(nu) ~ exp(-T^2 nu^2 / 2)``, squared. A coupling ``C(0) (1 + s q_x)``
    adds the factor ``1 - i s rho (L - z) / (2 eta)`` (the phase is
    ``exp(-i rho q_x (L - z))``), with ``kappa`` that of ``q = 0``.
    """
    axes = _axes(pulse)
    omega_1 = pulse.omega_1
    if math.isinf(pulse.fwhm):
        big = small = single = np.zeros(1)
        big_w = small_w = single_w = np.ones(1)
    else:
        spread = pulse.fwhm / (2.0 * math.sqrt(math.log(2.0)))
        x, big_w = _hermite(spectral_nodes[0])
        big = 2.0 * x / spread
        x, small_w = _hermite(spectral_nodes[1])
        small = x / spread
        x, single_w = _hermite(spectral_nodes[0])
        single = math.sqrt(2.0) * x / spread  # exp(-T^2 nu^2 / 2) = exp(-x^2)
    z, z_w = _legendre(pulse.length, z_panels, z_order)
    rest = pulse.length - z
    harmonic = 0.0j
    for omega_shift, w_big in zip(big, big_w, strict=True):
        omega_3 = 2.0 * omega_1 + omega_shift
        k_2 = pulse.n_2 * omega_3 / _SPEED
        mismatch = (pulse.n_2 - pulse.n_1) * omega_3 / _SPEED
        factor, inverse = _pair(pulse, omega_3 / 2.0 + small, omega_3 / 2.0 - small, z)
        value = np.exp(1j * mismatch * rest)[None, :] * np.ones((small.size, 1))
        for m, rho, slope in axes:
            eta = inverse + 1j * m * rest[None, :] / (2.0 * k_2)
            value = value * (
                factor
                * np.sqrt(np.pi / eta)
                * np.exp(-(rho**2) * rest[None, :] ** 2 / (4.0 * eta))
                * (1.0 - 1j * slope * rho * rest[None, :] / (2.0 * eta))
                / (2.0 * np.pi)
            )
        harmonic += (
            w_big * (omega_3 / (2.0 * omega_1)) * np.sum(small_w * (value @ z_w))
        )
    tau = (
        2.0
        * (pulse.length - pulse.focus)
        / (pulse.n_1 * (omega_1 + single) / _SPEED * pulse.waist**2)
    )
    fundamental = np.sum(single_w * (1.0 + 1j * tau) ** (-0.5 * len(axes)))
    return complex(harmonic / fundamental**2)


def extraordinary_paraxial(
    n_o: float, n_e: float, theta: float
) -> tuple[float, float, float, float]:
    """Return ``(n(theta), rho, m_x, m_y)`` of a uniaxial crystal's extraordinary wave.

    The optic axis lies in the ``xz`` plane at `theta` (rad) from ``z``, in the
    laboratory direction ``(-sin theta, 0, cos theta)`` (``x`` along increasing
    `theta`). The extraordinary surface ``k_par^2 / n_o^2 + k_perp^2 / n_e^2 =
    (omega / c)^2`` (``k_par`` along the axis) is
    ``alpha (k . c)^2 + beta |k|^2 = K^2`` with ``alpha = 1 / n_o^2 - 1 / n_e^2``,
    ``beta = 1 / n_e^2``, ``K = omega / c``. Its root in ``k_z`` at
    ``q = (q_x, q_y)``, with ``A = alpha cos^2 theta + beta``, expands as
    ``k_z = K / sqrt(A) + alpha sin cos q_x / A
    + (alpha^2 sin^2 cos^2 - A alpha sin^2 - A beta) q_x^2 / (2 K A^(3/2))
    - beta q_y^2 / (2 K sqrt(A))``. With ``k_2 = n(theta) K``, ``n(theta) = A^-1/2``
    and ``k_z = k_2 - rho q_x - m_x q_x^2 / (2 k_2) - m_y q_y^2 / (2 k_2)``:
    ``rho = -alpha sin cos / A``,
    ``m_x = -(alpha^2 sin^2 cos^2 - A alpha sin^2 - A beta) / A^2`` and
    ``m_y = beta / A``. At ``theta = pi / 2``: no walk-off, ``m_x = n_e^2 / n_o^2``
    (along the axis) and ``m_y = 1``.
    """
    alpha = 1.0 / n_o**2 - 1.0 / n_e**2
    beta = 1.0 / n_e**2
    s, c = math.sin(theta), math.cos(theta)
    a = alpha * c * c + beta
    rho = -alpha * s * c / a
    m_x = -(alpha**2 * s * s * c * c - a * alpha * s * s - a * beta) / a**2
    return 1.0 / math.sqrt(a), rho, m_x, beta / a


def _extraordinary_coupling(n_o: float, n_e: float, theta: float, tilt: float) -> float:
    """``c . E / sqrt(S_z)`` of an extraordinary plane wave tilted by `tilt` in ``xz``.

    The wave normal is ``(sin tilt, 0, cos tilt)`` and the optic axis
    ``c = (-sin theta, 0, cos theta)``. ``D`` lies along the part of ``c`` normal to
    the wave normal, ``E = eps^-1 D`` with ``eps = n_o^2 + (n_e^2 - n_o^2) c c^T``,
    ``H ~ n k^ x E`` and ``S_z ~ n (k^_z |E|^2 - E_z (k^ . E))``, ``n`` the wave
    normal's index. Constant factors are dropped: only ratios are used.
    """
    axis = np.array([-math.sin(theta), 0.0, math.cos(theta)])
    normal = np.array([math.sin(tilt), 0.0, math.cos(tilt)])
    d = axis - (axis @ normal) * normal
    d = d / np.linalg.norm(d)
    eps = n_o**2 * np.eye(3) + (n_e**2 - n_o**2) * np.outer(axis, axis)
    e = np.linalg.solve(eps, d)
    cosine = float(axis @ normal)
    index = 1.0 / math.sqrt(cosine**2 / n_o**2 + (1.0 - cosine**2) / n_e**2)
    flux = index * (normal[2] * float(e @ e) - e[2] * float(normal @ e))
    return float(axis @ e) / math.sqrt(flux)


def extraordinary_coupling_slope(
    n_o: float, n_e: float, theta: float, wavenumber: float
) -> float:
    """Return ``s`` of ``C(q) = C(0) (1 + s q_x)``, m, for a coupling along the axis.

    For a tensor that drives the polarisation along the optic axis from an ordinary
    pair polarised along ``y`` (``d31 = d32``, the ordinary fields unchanged by
    ``q_x``), the equal-flux coupling to the extraordinary harmonic is proportional to
    ``c . E`` of its unit-flux field, which turns with the wave normal: a tilt
    ``q_x / k`` (`wavenumber` ``k``, rad/m) changes it at first order, by
    ``cot(theta)`` and the walk-off's ``-tan(rho)``: ``s = (cot theta - tan rho) /
    k``. Appendix A neglects it. By centred differences of
    :func:`_extraordinary_coupling` over a tilt of ``1e-4`` rad: truncation ``1e-8``,
    rounding ``1e-12``. Axes as :func:`extraordinary_paraxial`.
    """
    step = 1e-4
    ahead = _extraordinary_coupling(n_o, n_e, theta, step)
    behind = _extraordinary_coupling(n_o, n_e, theta, -step)
    centre = _extraordinary_coupling(n_o, n_e, theta, 0.0)
    return (ahead - behind) / (2.0 * step * centre * wavenumber)
