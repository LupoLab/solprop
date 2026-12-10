# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Dense one-frequency witnesses for a transverse index profile on a grid (SEP 57).

At one angular frequency the scalar one-way problem on a transverse grid is a set of
dense matrices over the grid's points. This module builds them independently of the
production code, which never forms a dense operator across the points:

- the one-way generator ``M^(1/2)``, ``M = K_z^2 + V``, whose bound eigenvalues are the
  propagation constants (SEP 57 section 4.1, equation (1));
- the analytic ladders of the unbounded parabola, ``beta_g = k sqrt(1 - eps g)`` for the
  order-zero radial modes (``g = 2m - 1``) and ``k sqrt(1 - eps (g + 1/2))`` for a slab;
- the model of section 4.4, ``K_z + A U`` with ``U = k (sqrt(eps/eps_ref) - 1)`` the
  local wavenumber difference and ``A = 1 + W (k/K_z - 1)``, ``W`` the window;
- one unit of the lattice, algorithm 4A of Chin and Chen, doi:10.1063/1.1485725:
  ``exp(-i d/3 U) Phi(d) exp(-i 4d/3 U~) Phi(d) exp(-i d/3 U)`` with
  ``U~ = U + (d^2/12) |grad U|^2 / k`` and ``Phi`` the exact flow of ``K_z + R``,
  ``R = (A - 1) U``, over one interval ``d``;
- the closed form of a constant offset, ``f = 1`` (V2).

The radial basis is the symmetric order-zero quasi-discrete Hankel matrix of
Guizar-Sicairos and Gutierrez-Vega, doi:10.1364/JOSAA.21.000053, built here from
the Bessel zeros (not from :mod:`solprop.hankel`); it is close to orthogonal, and the
operators are symmetrised before an eigendecomposition. The line basis is the unitary
DFT. Internal convention: a forward wave ``exp(-i k_z z)``.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import linalg
from scipy.special import j0, j1, jn_zeros


def window(k_perp, k, *, aperture, multiple=2.0, rolloff=0.3):
    """The remainder's window over transverse wavenumbers at one frequency.

    ``aperture`` is the guide's ``NA/n = sqrt(2 Delta)``. The window is one below
    ``(1 - rolloff)`` of the squared edge ``(multiple * aperture)^2`` in
    ``(k_perp/k)^2``, zero above the edge, and a squared cosine between.
    """
    edge = (multiple * aperture) ** 2
    ratio = (np.asarray(k_perp) / k) ** 2
    t = np.clip((ratio - (1 - rolloff) * edge) / (rolloff * edge), 0.0, 1.0)
    return np.where(t < 1, np.cos(0.5 * np.pi * t) ** 2, 0.0)


@dataclass(frozen=True)
class Guide:
    """A power-law guide sampled at one frequency on a radial or line grid.

    Attributes
    ----------
    kind : str
        ``"radial"`` (order-zero Hankel basis) or ``"line"`` (DFT basis).
    wavenumber : float
        The medium's (axis) wavenumber k in rad/m.
    radius : float
        Core radius a in m.
    contrast : float
        Delta, so that ``eps = eps_ref (1 - 2 Delta f)``.
    n_points : int
        Grid points.
    extent : float
        Outer radius (radial) or half-width (line) in units of a.
    exponent : float
        p in ``f = min((rho/a)^p, 1)``.
    """

    kind: str
    wavenumber: float
    radius: float
    contrast: float
    n_points: int = 200
    extent: float = 3.0
    exponent: float = 2.0
    evanescent_rate: float | None = None
    points: np.ndarray = field(init=False, repr=False)
    k_perp: np.ndarray = field(init=False, repr=False)
    basis: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        outer = self.extent * self.radius
        if self.kind == "radial":
            zeros = jn_zeros(0, self.n_points + 1)
            edge, zeros = zeros[-1], zeros[:-1]
            scale = np.abs(j1(zeros))
            basis = (
                2 * j0(np.outer(zeros, zeros) / edge) / (edge * np.outer(scale, scale))
            )
            points = outer * zeros / edge
            k_perp = zeros / outer
        elif self.kind == "line":
            n = self.n_points
            spacing = 2 * outer / n
            points = (np.arange(n) - n // 2) * spacing
            k_perp = np.abs(2 * np.pi * np.fft.fftfreq(n, spacing))
            # Unitary DFT: spectral = basis @ samples.
            basis = np.fft.fft(np.eye(n), axis=0, norm="ortho")
        else:
            raise ValueError(self.kind)
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "k_perp", k_perp)
        object.__setattr__(self, "basis", basis)

    # ---- the profile -------------------------------------------------------------

    @property
    def aperture(self):
        return math.sqrt(2 * self.contrast)

    @property
    def shape(self):
        rho = np.abs(self.points) / self.radius
        return np.minimum(rho**self.exponent, 1.0)

    @property
    def shape_gradient(self):
        """``df/drho`` in 1/m: zero outside the core."""
        rho = np.abs(self.points) / self.radius
        inside = rho < 1
        return np.where(
            inside, self.exponent * rho ** (self.exponent - 1) / self.radius, 0.0
        )

    @property
    def potential(self):
        """``V = k^2 (eps/eps_ref - 1) = -2 Delta k^2 f`` in m^-2."""
        return -2 * self.contrast * self.wavenumber**2 * self.shape

    @property
    def local(self):
        """``U = k (sqrt(1 - 2 Delta f) - 1)`` in rad/m."""
        return self.wavenumber * (np.sqrt(1 - 2 * self.contrast * self.shape) - 1)

    @property
    def gradient_term(self):
        """``|grad U|^2 / k = k Delta^2 |grad f|^2 / (1 - 2 Delta f)`` in rad/m^3."""
        f = self.shape
        return (
            self.wavenumber
            * self.contrast**2
            * self.shape_gradient**2
            / (1 - 2 * self.contrast * f)
        )

    # ---- operators in real space ----------------------------------------------------

    def spectral(self, values):
        """A function of the transverse wavenumber as a real-space matrix."""
        b = self.basis
        if self.kind == "radial":
            return _sym(b @ np.diag(values) @ b)
        return b.conj().T @ np.diag(values) @ b

    @property
    def longitudinal(self):
        """``K_z`` per column, ``sqrt(k^2 - k_perp^2)``; ``Im <= 0`` if evanescent.

        With ``evanescent_rate`` an evanescent column decays at most at that rate, in
        1/m, and advances no phase: the routes' declared model of the nonpropagating
        band (``solprop.spatial.EVANESCENT_RATE``).
        """
        kz = np.conj(np.sqrt((self.wavenumber**2 - self.k_perp**2).astype(complex)))
        if self.evanescent_rate is None:
            return kz
        evanescent = self.k_perp > self.wavenumber
        capped = -1j * np.minimum(np.abs(kz.imag), self.evanescent_rate)
        return np.where(evanescent, capped, kz)

    def one_way(self):
        """``M^(1/2)`` restricted to its propagating part, a real-space matrix."""
        laplacian = self.spectral(self.k_perp**2)
        m = (
            self.wavenumber**2 * np.eye(self.n_points)
            - laplacian
            + np.diag(self.potential)
        )
        values, vectors = linalg.eigh(_sym(m))
        return values, vectors

    def bound(self, count):
        """The ``count`` largest one-way propagation constants and their vectors."""
        values, vectors = self.one_way()
        order = np.argsort(values)[::-1][:count]
        return np.sqrt(values[order]), vectors[:, order]

    def ladder(self, count):
        """Equation (2) for order-zero radial modes, or its slab form."""
        k = self.wavenumber
        eps = 2 * self.aperture / (k * self.radius)
        if self.kind == "radial":
            g = 2 * np.arange(1, count + 1) - 1.0
        else:
            g = np.arange(count) + 0.5
        return k * np.sqrt(1 - eps * g)

    def obliquity(self, weights):
        """``A - 1 = W (k/K_z - 1)`` per column, zero where ``W = 0``."""
        out = np.zeros(self.n_points, dtype=complex)
        live = weights > 0
        kz = self.longitudinal[live]
        out[live] = weights[live] * (self.wavenumber / kz - 1)
        return out

    def model(self, weights):
        """The generator ``K_z + A U`` of section 4.4, a real-space matrix."""
        kz = self.spectral(self.longitudinal)
        a = np.eye(self.n_points) + self.spectral(self.obliquity(weights))
        return kz + a @ np.diag(self.local)

    def interval_flow(self, delta, weights):
        """``Phi(delta) = exp(-i delta (K_z + R))``, R integrated exactly."""
        kz = self.spectral(self.longitudinal)
        r = self.spectral(self.obliquity(weights)) @ np.diag(self.local)
        return linalg.expm(-1j * delta * (kz + r))

    def unit(self, delta, weights, *, gradient=True):
        """One unit of algorithm 4A over ``2 delta``."""
        u = self.local
        tilde = u + (delta**2 / 12) * self.gradient_term * (1.0 if gradient else 0.0)
        end = np.exp(-1j * delta / 3 * u)
        middle = np.exp(-1j * 4 * delta / 3 * tilde)
        flow = self.interval_flow(delta, weights)
        return (end[:, None] * flow) @ (middle[:, None] * flow) * end[None, :]

    def strang(self, delta, weights):
        """Plain symmetric splitting over one interval ``delta``."""
        half = np.exp(-0.5j * delta * self.local)
        return half[:, None] * self.interval_flow(delta, weights) * half[None, :]

    def paraxial_unit(self, delta, *, gradient=True):
        """4A on the paraxial flow ``k - K/2k + U``: fourth order in delta."""
        k = self.wavenumber
        kin = self.spectral(np.exp(-1j * delta * (k - self.k_perp**2 / (2 * k))))
        u = self.local
        tilde = u + (delta**2 / 12) * self.gradient_term * (1.0 if gradient else 0.0)
        end = np.exp(-1j * delta / 3 * u)
        middle = np.exp(-1j * 4 * delta / 3 * tilde)
        return (end[:, None] * kin) @ (middle[:, None] * kin) * end[None, :]

    def paraxial(self):
        """The paraxial generator ``k - K/2k + U`` as a real-space matrix."""
        k = self.wavenumber
        return self.spectral(k - self.k_perp**2 / (2 * k)) + np.diag(self.local)


def effective(unit_map, length, references, targets):
    """Propagation constants of a map over ``length``, matched to reference vectors.

    Each reference column is matched to the eigenvector of the map it overlaps most,
    and the phase ``-angle(lambda)/length`` is unwrapped to the nearest target.
    """
    values, vectors = linalg.eig(unit_map)
    vectors /= np.linalg.norm(vectors, axis=0)
    out = np.empty(references.shape[1])
    for j in range(references.shape[1]):
        i = int(np.argmax(np.abs(vectors.conj().T @ references[:, j])))
        beta = -np.angle(values[i]) / length
        beta += (
            np.round((targets[j] - beta) * length / (2 * np.pi)) * 2 * np.pi / length
        )
        out[j] = beta
    return out


def spectrum(generator, references):
    """Real eigenvalues of a generator matched to reference vectors."""
    values, vectors = linalg.eig(generator)
    vectors /= np.linalg.norm(vectors, axis=0)
    out = np.empty(references.shape[1])
    for j in range(references.shape[1]):
        i = int(np.argmax(np.abs(vectors.conj().T @ references[:, j])))
        out[j] = values[i].real
    return out


def constant_offset(k, k_perp, contrast, weights):
    """V2's closed form per column for ``f = 1``.

    Returns the model's rate ``K_z + A u0`` and the exact ``sqrt(K_z^2 + V)``, both
    in rad/m, with ``u0 = k (sqrt(1 - 2 Delta) - 1)`` and ``V = -2 Delta k^2``.
    """
    k, k_perp, weights = np.broadcast_arrays(
        np.asarray(k, dtype=float), np.asarray(k_perp, dtype=float), weights
    )
    kz = np.sqrt(k**2 - k_perp**2 + 0j)
    u0 = k * (math.sqrt(1 - 2 * contrast) - 1)
    a = np.ones_like(kz)
    live = weights > 0
    a[live] = 1 + weights[live] * (k[live] / kz[live] - 1)
    exact = np.sqrt(kz**2 - 2 * contrast * k**2 + 0j)
    return kz + a * u0, exact


def _sym(matrix):
    return 0.5 * (matrix + matrix.T)
