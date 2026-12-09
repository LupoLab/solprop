# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Describe a weak, continuous transverse index profile on a free-space grid.

A profile makes the permittivity of a :class:`~solprop.spatial.SpatialMedium` vary
across the beam,

    eps(r, omega) = eps_ref(omega) [1 - 2 Delta f(r)],    0 <= Delta f <= 0.01,

with ``eps_ref`` the medium's own permittivity, the value on the axis of a fibre. The
free-space routes then carry a graded-index guide: every mode the grid resolves,
bound or not (SEP 57). Two forms are admitted, and no other:

- :class:`PowerLawProfile`, ``f = min((rho/a)^p, 1)`` about a centre, the graded-index
  fibre (on a :class:`~solprop.grid.LineGrid`, a graded slab with ``rho = |x - x0|``);
- :class:`SeparableProfile`, ``Delta f = sum_j Delta_j f_j(r)``: a few shapes, each a
  continuous function of the transverse position with its gradient.

The routes need the gradient of ``Delta f`` as well as its value: the composition of
phase planes that carries the profile cancels its leading error with a term in
``|grad U|^2`` (SEP 57 section 4.4). A profile with a jump is therefore not admitted.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float
from scipy.special import gamma

from solprop.exceptions import MaterialError

__all__ = [
    "MAX_CONTRAST",
    "PowerLawProfile",
    "ProfileShape",
    "SeparableProfile",
    "TransverseProfile",
    "ray_period_bound",
]

MAX_CONTRAST = 0.01
"""The largest index contrast ``Delta f`` a profile may reach, dimensionless.

The model neglects the vector term of a guide, as the ``LP`` family of
:class:`~solprop.modes.GradedIndexProvider` does; the limit is taken from there
(SEP 57 section 2).
"""

Coordinates = Float[np.ndarray, " n_points"]


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"{name} must be a real number, got {value!r}"
        raise MaterialError(msg, parameter=name)
    number = float(value)
    if not math.isfinite(number):
        msg = f"{name} must be finite, got {value!r}"
        raise MaterialError(msg, parameter=name)
    return number


def _contrast(name: str, value: object) -> float:
    number = _finite(name, value)
    if not 0 <= number <= MAX_CONTRAST:
        msg = (
            f"{name} must lie in [0, {MAX_CONTRAST}], got {number!r}: the model is "
            "scalar and neglects the vector term of a guide, which bounds the contrast"
        )
        raise MaterialError(msg, parameter=name)
    return number


@dataclass(frozen=True)
class PowerLawProfile:
    """Describe a power-law graded-index core with a uniform cladding.

    ``eps = eps_ref [1 - 2 Delta min((rho/a)^p, 1)]`` with ``rho`` the distance from
    ``centre``. On a :class:`~solprop.grid.LineGrid` ``rho = |x - x0|`` and the guide is
    a graded slab. The cladding index is ``n_ref sqrt(1 - 2 Delta)``.

    Attributes
    ----------
    contrast : float
        ``Delta``, dimensionless, in ``[0, 0.01]``. Zero is admitted and gives the run
        without a profile.
    radius : float
        Core radius ``a`` in m, finite and positive.
    exponent : float, optional
        ``p``, finite and at least 2, so that ``f`` has a continuous gradient on the
        axis. Default 2, the parabola.
    centre : tuple of float, optional
        ``(x0, y0)`` in m, finite. Default the axis. A
        :class:`~solprop.grid.RadialGrid` takes the axis only.

    Raises
    ------
    MaterialError
        If a field is out of its range.

    Examples
    --------
    >>> from solprop.transverse_profile import PowerLawProfile
    >>> fibre = PowerLawProfile(contrast=0.0088, radius=26e-6)
    >>> round(fibre.numerical_aperture, 4)
    0.1327
    >>> round(fibre.shortest_ray_period * 1e3, 3)  # twice the self-imaging period, mm
    1.231
    """

    contrast: float
    radius: float
    exponent: float = 2.0
    centre: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        """Check the fields once, at the public boundary."""
        object.__setattr__(self, "contrast", _contrast("contrast", self.contrast))
        radius = _finite("radius", self.radius)
        if radius <= 0:
            raise MaterialError("radius must be positive", parameter="radius")
        object.__setattr__(self, "radius", radius)
        exponent = _finite("exponent", self.exponent)
        if exponent < 2:
            msg = (
                f"exponent must be at least 2, got {exponent!r}: below it the shape's "
                "gradient is not continuous on the axis"
            )
            raise MaterialError(msg, parameter="exponent")
        object.__setattr__(self, "exponent", exponent)
        centre = tuple(self.centre)
        if len(centre) != 2:
            raise MaterialError(
                "centre must be a pair (x0, y0) in m", parameter="centre"
            )
        object.__setattr__(
            self, "centre", (_finite("centre", centre[0]), _finite("centre", centre[1]))
        )

    @property
    def max_contrast(self) -> float:  # numpydoc ignore=RT01
        """The largest ``Delta f``, dimensionless: the contrast itself."""
        return self.contrast

    @property
    def vanishes(self) -> bool:  # numpydoc ignore=RT01
        """Whether the profile is identically zero: the run without a profile."""
        return self.contrast == 0

    @classmethod
    def from_provider(
        cls,
        provider: object,
        omega: Float[np.ndarray, " n_omega"],
        *,
        rtol: float = 1e-9,
    ) -> "PowerLawProfile":
        """Return the profile of a graded-index provider's fibre (SEP 57 section 5).

        A run on a grid and a run on the general modal route then declare one fibre,
        provided the grid's medium is the provider's axis material. The provider must
        be a :class:`~solprop.modes.GradedIndexProvider` of a
        :class:`~solprop.modes.graded_index.PowerLawPermittivity`, whose exterior law
        is its axis law times ``1 - 2 Delta``: the fibre this profile describes.

        Parameters
        ----------
        provider : solprop.modes.GradedIndexProvider
            The provider; a radius path is phase 5's of SEP 57.
        omega : numpy.ndarray
            Angular frequencies in rad/s, positive, over which the exterior is checked.
        rtol : float, optional
            The relative agreement required of the exterior law.

        Returns
        -------
        PowerLawProfile
            The profile, centred on the axis.

        Raises
        ------
        MaterialError
            If the provider is not of that form, or its exterior is not the axis law
            times ``1 - 2 Delta`` over `omega`.
        """
        from solprop.modes.graded_index import (  # noqa: PLC0415 - modes import P
            GradedIndexProvider,
            PowerLawPermittivity,
        )

        if not isinstance(provider, GradedIndexProvider) or not isinstance(
            provider.permittivity, PowerLawPermittivity
        ):
            msg = "from_provider takes a GradedIndexProvider of a PowerLawPermittivity"
            raise MaterialError(msg, parameter="provider")
        law = provider.permittivity
        radius = provider.radius
        if not isinstance(radius, int | float):
            msg = "a provider whose radius varies along z is phase 5's of SEP 57"
            raise MaterialError(msg, parameter="provider")
        frequencies = np.asarray(omega, dtype=np.float64)
        axis = np.asarray(law.centre.permittivity(frequencies))
        exterior = np.asarray(provider.exterior.permittivity(frequencies))
        expected = axis * (1 - 2 * law.contrast)
        if not np.allclose(exterior, expected, rtol=rtol, atol=0.0):
            worst = float(np.max(np.abs(exterior / expected - 1)))
            msg = (
                "the provider's exterior is not its axis law times 1 - 2 Delta over "
                f"the band (it departs by {worst:.3g}): not the fibre a "
                "PowerLawProfile describes"
            )
            raise MaterialError(msg, parameter="provider")
        return cls(law.contrast, float(radius), law.exponent)

    @property
    def numerical_aperture(self) -> float:  # numpydoc ignore=RT01
        """``NA / n_ref = sqrt(2 Delta)``, the guide's largest ray angle in rad."""
        return math.sqrt(2 * self.contrast)

    @property
    def shortest_ray_period(self) -> float:  # numpydoc ignore=RT01
        """The period in m of the guide's fastest paraxial ray; infinite without one.

        A ray whose turning point is ``rho_t`` has the period
        ``4 a (rho_t/a)^(1-p/2) I_p / sqrt(2 Delta)``, with
        ``I_p = sqrt(pi) Gamma(1 + 1/p) / Gamma(1/2 + 1/p)``; for ``p >= 2`` the
        shortest is at the core's edge. For the parabola, ``I_2 = pi/2`` and it is
        ``2 pi a / sqrt(2 Delta)``: twice the self-imaging period.
        """
        if self.contrast == 0:
            return math.inf
        p = self.exponent
        integral = math.sqrt(math.pi) * gamma(1 + 1 / p) / gamma(0.5 + 1 / p)
        return 4 * self.radius * float(integral) / self.numerical_aperture

    def contrast_shape(self, x: Coordinates, y: Coordinates) -> Coordinates:
        """Evaluate ``Delta f`` at transverse points.

        Parameters
        ----------
        x, y : numpy.ndarray
            Coordinates in m, shape ``(n_points,)``. A radial grid passes its radii as
            ``x`` and zeros as ``y``; a line grid passes zeros as ``y``.

        Returns
        -------
        numpy.ndarray
            ``Delta f``, dimensionless, shape ``(n_points,)``.
        """
        rho = np.hypot(x - self.centre[0], y - self.centre[1]) / self.radius
        return self.contrast * np.minimum(rho**self.exponent, 1.0)

    def contrast_gradient(
        self, x: Coordinates, y: Coordinates
    ) -> tuple[Coordinates, Coordinates]:
        """Evaluate the gradient of ``Delta f`` at transverse points.

        Parameters
        ----------
        x, y : numpy.ndarray
            Coordinates in m, shape ``(n_points,)``.

        Returns
        -------
        tuple of numpy.ndarray
            ``(d/dx, d/dy)`` of ``Delta f`` in 1/m, each shape ``(n_points,)``; zero in
            the cladding, and on the axis.
        """
        dx = x - self.centre[0]
        dy = y - self.centre[1]
        rho = np.hypot(dx, dy)
        scaled = rho / self.radius
        # d f / d rho = p rho^(p-1) / a^p inside the core; times the unit vector,
        # d f / dx = p rho^(p-2) dx / a^p, which is finite on the axis for p >= 2.
        radial = np.where(
            scaled < 1,
            self.exponent * scaled ** (self.exponent - 2) / self.radius**2,
            0.0,
        )
        return self.contrast * radial * dx, self.contrast * radial * dy


@dataclass(frozen=True)
class ProfileShape:
    """Hold a continuous shape ``f_j(x, y)`` of a :class:`SeparableProfile`.

    Attributes
    ----------
    value : callable
        ``value(x, y)`` returns ``f_j`` at points ``(n_points,)`` in m,
        dimensionless. It must be continuous; the routes check on the grid that the
        declared gradient accounts for the change between neighbouring points.
    gradient : callable
        ``gradient(x, y)`` returns ``(df/dx, df/dy)`` in 1/m, each ``(n_points,)``.
    label : str
        A name for the record.
    """

    value: Callable[[Coordinates, Coordinates], Coordinates]
    gradient: Callable[[Coordinates, Coordinates], tuple[Coordinates, Coordinates]]
    label: str


@dataclass(frozen=True)
class SeparableProfile:
    """Describe a profile as a sum of products, ``Delta f = sum_j Delta_j f_j(x, y)``.

    The contrast and the numerical aperture of such a profile are the largest values
    of ``Delta f`` on the grid's points (SEP 57 section 4.5), which the routes evaluate;
    ``Delta f`` must lie in ``[0, 0.01]`` at every point.

    Attributes
    ----------
    shapes : tuple of ProfileShape
        One to eight shapes.
    contrasts : tuple of float
        ``Delta_j``, dimensionless and finite, one per shape; they may be negative
        provided the sum stays in range.

    Raises
    ------
    MaterialError
        If the shapes and contrasts do not pair up.
    """

    shapes: tuple[ProfileShape, ...]
    contrasts: tuple[float, ...]

    def __post_init__(self) -> None:
        """Check the pairing once, at the public boundary."""
        shapes = tuple(self.shapes)
        contrasts = tuple(_finite("contrasts", value) for value in self.contrasts)
        if not 1 <= len(shapes) <= 8 or len(shapes) != len(contrasts):
            msg = (
                "a separable profile takes one to eight shapes and one contrast per "
                f"shape, got {len(shapes)} shapes and {len(contrasts)} contrasts"
            )
            raise MaterialError(msg, parameter="shapes")
        if any(not isinstance(shape, ProfileShape) for shape in shapes):
            raise MaterialError("shapes must be ProfileShape", parameter="shapes")
        object.__setattr__(self, "shapes", shapes)
        object.__setattr__(self, "contrasts", contrasts)

    @property
    def vanishes(self) -> bool:  # numpydoc ignore=RT01
        """Whether every contrast is zero: the run without a profile."""
        return all(contrast == 0 for contrast in self.contrasts)

    def contrast_shape(self, x: Coordinates, y: Coordinates) -> Coordinates:
        """Evaluate ``Delta f`` at transverse points.

        Parameters
        ----------
        x, y : numpy.ndarray
            Coordinates in m, shape ``(n_points,)``.

        Returns
        -------
        numpy.ndarray
            ``Delta f``, dimensionless, shape ``(n_points,)``.
        """
        total = np.zeros(np.shape(x))
        for shape, contrast in zip(self.shapes, self.contrasts, strict=True):
            total = total + contrast * np.asarray(shape.value(x, y), dtype=float)
        return total

    def contrast_gradient(
        self, x: Coordinates, y: Coordinates
    ) -> tuple[Coordinates, Coordinates]:
        """Evaluate the gradient of ``Delta f`` at transverse points.

        Parameters
        ----------
        x, y : numpy.ndarray
            Coordinates in m, shape ``(n_points,)``.

        Returns
        -------
        tuple of numpy.ndarray
            ``(d/dx, d/dy)`` of ``Delta f`` in 1/m, each shape ``(n_points,)``.
        """
        gx = np.zeros(np.shape(x))
        gy = np.zeros(np.shape(x))
        for shape, contrast in zip(self.shapes, self.contrasts, strict=True):
            sx, sy = shape.gradient(x, y)
            gx = gx + contrast * np.asarray(sx, dtype=float)
            gy = gy + contrast * np.asarray(sy, dtype=float)
        return gx, gy


TransverseProfile = PowerLawProfile | SeparableProfile
"""The two admitted forms of a profile (SEP 57 section 4.5)."""


def ray_period_bound(
    profile: TransverseProfile, x: Coordinates, y: Coordinates
) -> float:
    """Bound a profile's shortest paraxial ray period from its sampled gradient.

    A paraxial ray obeys ``rho'' = -grad(Delta f)`` (SEP 57 section 4.1, to first order
    in the contrast). About the guide's axis, the point of least ``Delta f``, a ray at
    distance ``d`` feels a restoring force ``|grad(Delta f)|``; the largest
    ``|grad(Delta f)| / d`` over the points is the square of a frequency no ray
    exceeds, and ``2 pi`` over it a period no ray undercuts. For the parabola it is
    exact, ``2 pi a / sqrt(2 Delta)``; for a steeper power law it is shorter than the
    true shortest period. A secant and not a curvature, so the kink at a core's edge
    does not shorten it.

    Parameters
    ----------
    profile : PowerLawProfile or SeparableProfile
        The profile.
    x, y : numpy.ndarray
        Points in m, shape ``(n_points,)``, which include the guide's axis (a radial
        grid's caller adds the origin, which is not one of its samples).

    Returns
    -------
    float
        The period in m; infinite where ``Delta f`` has no gradient on the points.
    """
    values = profile.contrast_shape(x, y)
    axis = int(np.argmin(values))
    distance = np.hypot(x - x[axis], y - y[axis])
    gx, gy = profile.contrast_gradient(x, y)
    force = np.hypot(gx, gy)
    live = distance > 0
    if not np.any(live):
        return math.inf
    squared = float(np.max(force[live] / distance[live]))
    return math.inf if squared == 0 else 2 * math.pi / math.sqrt(squared)
