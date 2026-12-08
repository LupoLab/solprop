# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compare radial variational and layer-matched GRIN eigenproblems.

The TE0/TM0 sectors are full vector Maxwell sectors, not a qualification of
hybrid GRIN families. The LP sector of azimuthal order l is the scalar
weak-guidance equation ``u'' + u'/r + (eps k^2 - beta^2 - l^2/r^2) u = 0``; its
layered roots and its cut-offs ``beta = k n2`` are found independently of the
provider's finite elements. LP group spacing is a separate weak-guidance witness.
"""

from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
from scipy import linalg, optimize, special

FAMILIES = ("TE", "TM", "LP")


@dataclass(frozen=True)
class Grin:
    radius: float = 25e-6
    wavelength: float = 1.03e-6
    centre: float = 1.45
    contrast: float = 0.005
    quartic: float = 0.0

    @property
    def wave_number(self):
        return 2 * np.pi * self.radius / self.wavelength

    def permittivity(self, x):
        shape = (1 - self.quartic) * np.minimum(x, 1) ** 2 + self.quartic * np.minimum(
            x, 1
        ) ** 4
        return self.centre**2 * (1 - 2 * self.contrast * shape)


def variational(profile, count, family, *, extent=2.0, order=1):
    nodes = np.linspace(0, extent, count + 1)
    mass = np.zeros((count + 1, count + 1))
    operator = np.zeros_like(mass)
    roots, weights = special.roots_legendre(8)
    shape = np.array([(1 - roots) / 2, (1 + roots) / 2])
    for panel, (left, right) in enumerate(pairwise(nodes)):
        x = left + (right - left) * (roots + 1) / 2
        measure = weights * (right - left) / 2
        eps = profile.permittivity(x)
        derivative = np.repeat(
            np.array([[-1.0], [1.0]]) / (right - left), x.size, axis=1
        )
        if family in ("TE", "TM"):
            gradient = derivative + shape / x
            inverse = 1 / eps if family == "TM" else np.ones_like(x)
            local_mass = (shape * (measure * x * inverse)) @ shape.T
            local_operator = (
                -(gradient * (measure * x * inverse)) @ gradient.T
                + (shape * (measure * x * inverse * eps * profile.wave_number**2))
                @ shape.T
            )
        else:
            local_mass = (shape * (measure * x)) @ shape.T
            local_operator = (
                -(derivative * (measure * x)) @ derivative.T
                + (
                    shape
                    * (measure * (x * eps * profile.wave_number**2 - order**2 / x))
                )
                @ shape.T
            )
        mass[panel : panel + 2, panel : panel + 2] += local_mass
        operator[panel : panel + 2, panel : panel + 2] += local_operator
    start = 0 if family == "LP" and order == 0 else 1
    values, vectors = linalg.eigh(
        operator[start:-1, start:-1],
        mass[start:-1, start:-1],
        subset_by_index=(count - start - 4, count - start - 1),
    )
    values, vectors = values[::-1], vectors[:, ::-1]
    return np.sqrt(values), vectors, nodes[start:-1], mass[start:-1, start:-1]


def _check_sector(family, order):
    """Refuse a sector the layer frames do not describe, rather than solve another.

    ``order`` is the provider's azimuthal order: zero for the TE0/TM0 sectors (whose
    field is the order-one Bessel solution), and l >= 0 for LP.
    """
    if family not in FAMILIES:
        raise ValueError(f"the layer oracle solves {FAMILIES}, not {family!r}")
    if family != "LP" and order != 0:
        raise ValueError(f"{family} is an azimuthal-order-zero sector")
    if order < 0:
        raise ValueError("azimuthal order must be non-negative")


def _scalar_frame(profile, beta, eps, radius, order, *, decaying):
    """Return ``(u, du/dr)`` of the order-l scalar radial solutions at `radius`.

    Columns are the axis-regular and the axis-singular solution of one uniform
    layer; with `decaying` only the exterior ``K_l`` column, as a vector. In a
    uniform layer the equation is Bessel's of order l in ``q r``, ``q^2 = eps k^2 -
    beta^2``. A scalar LP field and its radial derivative are both continuous at a
    step of eps (no 1/eps factor, unlike the TM sector), so matching ``(u, u')``
    at each interface is the whole boundary condition.
    """
    q2 = eps * profile.wave_number**2 - beta**2
    if decaying:
        decay = np.sqrt(-q2)
        return np.array(
            [
                special.kv(order, decay * radius),
                decay * special.kvp(order, decay * radius),
            ]
        )
    if q2 < 0:
        # As in the vector frame: modified Bessel functions keep the growing and
        # decaying solutions independent where J and Y would be nearly parallel.
        decay = np.sqrt(-q2)
        argument = decay * radius
        return np.array(
            [
                [special.iv(order, argument), special.kv(order, argument)],
                [
                    decay * special.ivp(order, argument),
                    decay * special.kvp(order, argument),
                ],
            ]
        )
    q = np.sqrt(q2)
    argument = q * radius
    return np.array(
        [
            [special.jv(order, argument), special.yv(order, argument)],
            [q * special.jvp(order, argument), q * special.yvp(order, argument)],
        ]
    )


def layer_frame(profile, beta, eps, radius, family, *, order=0, decaying=False):
    _check_sector(family, order)
    if family == "LP":
        return _scalar_frame(profile, beta, eps, radius, order, decaying=decaying)
    q2 = eps * profile.wave_number**2 - beta**2
    q = np.sqrt(q2 + 0j)
    inverse = 1 / eps if family == "TM" else 1.0
    if decaying:
        decay = np.sqrt(-q2)
        return np.array(
            [
                radius * special.kv(1, decay * radius),
                -inverse * decay * special.kv(0, decay * radius),
            ]
        )
    if q2 < 0:
        decay = np.sqrt(-q2)
        # J and Y at imaginary argument become nearly parallel. I/K keep the
        # independent growing/decaying solutions; column scaling limits overflow.
        return np.array(
            [
                [
                    radius * special.iv(1, decay * radius),
                    radius * special.kv(1, decay * radius),
                ],
                [
                    inverse * decay * special.iv(0, decay * radius),
                    -inverse * decay * special.kv(0, decay * radius),
                ],
            ]
        )
    return np.array(
        [
            [radius * special.jv(1, q * radius), radius * special.yv(1, q * radius)],
            [
                inverse * q * special.jv(0, q * radius),
                inverse * q * special.yv(0, q * radius),
            ],
        ]
    )


def _midpoint_layers(profile, layers):
    """Return the layer edges on [0, 1] and each layer's midpoint permittivity.

    The midpoint rule makes the layered eigenvalues converge at second order.
    """
    edges = np.linspace(0, 1, layers + 1)
    return edges, profile.permittivity((edges[:-1] + edges[1:]) / 2)


def _edge_field(profile, beta, layers, family, order):
    """Carry the axis-regular solution through the layers to r = 1, unit-normalised."""
    edges, eps = _midpoint_layers(profile, layers)
    field = layer_frame(profile, beta, eps[0], edges[1], family, order=order)[:, 0]
    for index in range(1, layers):
        previous = layer_frame(
            profile, beta, eps[index], edges[index], family, order=order
        )
        following = layer_frame(
            profile, beta, eps[index], edges[index + 1], family, order=order
        )
        scale = np.linalg.norm(previous, axis=0)
        previous, following = previous / scale, following / scale
        field = following @ linalg.solve(previous, field)
        field /= linalg.norm(field)
    return field


def layer_residual(profile, beta, layers, family, *, order=0):
    field = _edge_field(profile, beta, layers, family, order)
    exterior = layer_frame(
        profile,
        beta,
        profile.permittivity(1.0),
        1.0,
        family,
        order=order,
        decaying=True,
    )
    # J/Y columns share a constant real or imaginary phase within each region.
    result = field[0] * exterior[1] - field[1] * exterior[0]
    return float(result.real)


def layer_root(profile, seed, layers, family, *, order=0):
    lower = profile.wave_number * np.sqrt(profile.permittivity(1.0))
    upper = profile.wave_number * profile.centre
    samples = np.linspace(
        max(lower + 1e-8, seed - 0.15), min(upper - 1e-8, seed + 0.15), 61
    )
    values = [
        layer_residual(profile, beta, layers, family, order=order) for beta in samples
    ]
    intervals = [
        (left, right)
        for left, right, a, b in zip(
            samples[:-1], samples[1:], values[:-1], values[1:], strict=True
        )
        if a * b < 0
    ]
    if not intervals:
        raise RuntimeError(f"no layered root near {seed}")
    left, right = min(intervals, key=lambda pair: abs(sum(pair) / 2 - seed))
    return optimize.brentq(
        lambda beta: layer_residual(profile, beta, layers, family, order=order),
        left,
        right,
        xtol=5e-13,
    )


def normalised_frequency(profile):
    """Return ``V = k a sqrt(eps(0) - eps(1))``, which is ``k a n1 sqrt(2 Delta)``."""
    return profile.wave_number * np.sqrt(
        profile.permittivity(0.0) - profile.permittivity(1.0)
    )


def _cutoff_residual(profile, v, layers, order):
    """Return the exterior matching condition at ``beta = k n2`` and frequency `v`.

    At cut-off ``q^2 = k^2 (eps(r) - eps(1))`` is positive in every midpoint layer,
    so the core is all J/Y. The exterior is not: its decay rate gamma is zero and
    ``K_l(gamma r)`` has no finite limit, so the matching is taken in the limit
    gamma -> 0 analytically. The exterior equation becomes
    ``u'' + u'/r - l^2 u / r^2 = 0``, with solutions ``r^(+-l)`` (1 and ln r for
    l = 0), and ``K_l(gamma r)`` tends to the bounded one: ``r^(-l)`` for l >= 1,
    a constant for l = 0 (its logarithmic derivative ``-1/ln(2/gamma)`` vanishes,
    if only logarithmically). Matching ``u'/u`` to ``-l`` at r = 1 gives
    ``u'(1) + l u(1) = 0`` for every l, which for l = 0 is ``u'(1) = 0``.
    """
    wave_number = v / np.sqrt(profile.permittivity(0.0) - profile.permittivity(1.0))
    at = replace(profile, wavelength=2 * np.pi * profile.radius / wave_number)
    beta = wave_number * np.sqrt(profile.permittivity(1.0))
    u, derivative = _edge_field(at, beta, layers, "LP", order)
    return float(derivative + order * u)


def layer_cutoffs(profile, count, layers, *, order=0, step=0.25):
    """Return the cut-off V of the first `count` LP channels of azimuthal order `order`.

    The cut-off of a channel is the frequency at which its beta reaches ``k n2``.
    There ``q^2 a^2 = V^2 (eps(r) - eps(1)) / (eps(0) - eps(1))``, so for a fixed
    profile shape the cut-off is a value of V alone (see `normalised_frequency`)
    and its frequency is ``V c / (a sqrt(eps(0) - eps(1)))`` for any n1 and a.
    The roots are bracketed by marching V in `step`, well under the spacing of
    successive cut-offs (about pi for a step profile, about 4 for a parabola).
    """
    _check_sector("LP", order)
    # The l = 0 condition u'(1) = 0 holds trivially at V = 0 (u = J0(0) = 1): the
    # first LP0 channel has no cut-off, and the m-th has the (m - 1)-th positive root.
    roots = [0.0] if order == 0 else []
    left = step
    value = _cutoff_residual(profile, left, layers, order)
    # A parabola's m-th cut-off is near 2(2m + l - 1); four times that is ample.
    ceiling = 8 * (2 * count + order + 1)
    while len(roots) < count:
        if left > ceiling:
            raise RuntimeError(f"fewer than {count} LP{order} cut-offs below V={left}")
        right = left + step
        following = _cutoff_residual(profile, right, layers, order)
        if value * following < 0:
            roots.append(
                optimize.brentq(
                    lambda v: _cutoff_residual(profile, v, layers, order),
                    left,
                    right,
                    xtol=1e-13,
                )
            )
        left, value = right, following
    return np.array(roots[:count])


def layer_profile(profile, beta, layers, family, points, *, order=0):
    """Reconstruct matched layers without borrowing the variational eigenvector."""
    edges, eps = _midpoint_layers(profile, layers)
    # The vector frames carry r times the field, the scalar frame the field itself.
    weight = (lambda r: 1.0) if family == "LP" else (lambda r: r)
    result = np.zeros(points.size, complex)
    first = points <= edges[1]
    for position in np.flatnonzero(first):
        result[position] = layer_frame(
            profile, beta, eps[0], points[position], family, order=order
        )[0, 0] / weight(points[position])
    field = layer_frame(profile, beta, eps[0], edges[1], family, order=order)[:, 0]
    for index in range(1, layers):
        frame = layer_frame(
            profile, beta, eps[index], edges[index], family, order=order
        )
        scale = np.linalg.norm(frame, axis=0)
        coefficients = linalg.solve(frame / scale, field) / scale
        selected = (points > edges[index]) & (points <= edges[index + 1])
        for position in np.flatnonzero(selected):
            result[position] = (
                layer_frame(
                    profile, beta, eps[index], points[position], family, order=order
                )
                @ coefficients
            )[0] / weight(points[position])
        field = (
            layer_frame(
                profile, beta, eps[index], edges[index + 1], family, order=order
            )
            @ coefficients
        )
    outer = points > 1
    exterior = profile.permittivity(1.0)
    for position in np.flatnonzero(outer):
        shape = (
            layer_frame(
                profile,
                beta,
                exterior,
                points[position],
                family,
                order=order,
                decaying=True,
            )[0]
            / layer_frame(
                profile, beta, exterior, 1.0, family, order=order, decaying=True
            )[0]
        )
        result[position] = field[0] * shape / weight(points[position])
    return result
