# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lower a transverse index profile for the kernels, and lay out its planes (SEP 57).

The model (SEP 57 section 4) splits the profile's term of the one-way generator,
``K_z + K_z^-1 k U``, into the local wavenumber difference

    U(r, omega) = k(omega) u(r),    u = sqrt(1 - 2 Delta f) - 1,

applied as phase multiplications in real space on a lattice of planes, and the
windowed obliquity remainder ``R = W (k/K_z - 1) U``, carried in the stages. The
lowered record, :class:`IndexProfile`, holds the profile in one of its two forms
(section 4.5), the wavenumber on the active bins and the window's two numbers; the
backends form ``u``, the gradient term and the remainder's column factor from it with
the functions here, so both read the same arithmetic.

The internal convention is the routes' (``docs/dev/conventions.md`` section 2): a
column of the uniform medium advances as ``exp(-i kappa z)`` with
``kappa = conj(sqrt(k^2))``, whose imaginary part is negative in a lossy medium, so the
wavenumber of the record is that ``kappa``.
"""

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from jaxtyping import Bool, Complex, Float

from solprop.exceptions import TranslationError
from solprop.grid import FreeGrid, LineGrid, RadialGrid, TimeGrid
from solprop.spatial import SpatialMedium
from solprop.stepper.lattice import PlaneLattice, layout_lattice
from solprop.transverse_profile import (
    PowerLawProfile,
    SeparableProfile,
    TransverseProfile,
    ray_period_bound,
)

__all__ = [
    "DEFAULT_PLANES_PER_PERIOD",
    "LARGEST_PLANES_PER_PERIOD",
    "REMAINDER_STEP_LIMIT",
    "WINDOW_MULTIPLE",
    "WINDOW_ROLLOFF",
    "IndexProfile",
    "check_remainder_step",
    "default_plane_spacing",
    "gradient_term",
    "largest_plane_spacing",
    "local_shape",
    "lower_profile",
    "obliquity",
    "profile_lattice",
    "remainder_rate_bound",
]

WINDOW_MULTIPLE = 2.0
"""The remainder window's edge in units of the guide's aperture ``sqrt(2 Delta)``.

The window is one up to ``(1 - WINDOW_ROLLOFF)`` of the squared edge in
``(k_perp / k)^2`` and zero beyond the edge: no guided light lies beyond twice the
aperture, and the obliquity factor grows without bound towards grazing columns (SEP 57
section 4.4, Q2).
"""

WINDOW_ROLLOFF = 0.3
"""The fraction of the squared edge over which the window falls, as a squared cosine."""

DEFAULT_PLANES_PER_PERIOD = 40
"""Intervals in the guide's shortest ray period at the default spacing.

Forty is ``z_p / 20`` for a parabola, whose ray period is twice the self-imaging
period ``z_p`` (SEP 57 section 4.4, Q1).
"""

LARGEST_PLANES_PER_PERIOD = 20
"""The fewest intervals a ray period admits: a spacing above ``z_p / 10`` is refused."""


@dataclass(frozen=True, eq=False)
class IndexProfile:
    """A transverse index profile as the kernels read it (SEP 57 section 4.5).

    Exactly one of the two forms is filled: ``"power_law"`` carries the centre, the
    exponent, the radius and the contrast, from which a kernel forms the shape and its
    gradient at the coordinates of the points; ``"separable"`` carries ``Delta f`` and
    its gradient as arrays over the points.

    Attributes
    ----------
    form : {'power_law', 'separable'}
        Which form.
    centre : tuple of float
        A power law's ``(x0, y0)`` in m; ``(0, 0)`` otherwise.
    exponent : float
        A power law's ``p``; 2 otherwise.
    radius : float
        A power law's core radius in m; 1 otherwise.
    contrast : float
        A power law's ``Delta``; for a separable profile the largest ``Delta f``.
    shape : numpy.ndarray
        A separable profile's ``Delta f`` at the nodes, shape ``(n_nodes,)``;
        empty for a power law.
    gradient : numpy.ndarray
        A separable profile's gradient of ``Delta f`` in 1/m, shape ``(2, n_nodes)``;
        empty for a power law.
    wavenumber : numpy.ndarray
        ``kappa = conj(sqrt(k^2))`` of the medium in rad/m on the active bins and
        exactly zero elsewhere, complex, shape ``(n_omega,)``.
    aperture : float
        The guide's ``sqrt(2 max Delta f)``, dimensionless.
    window_multiple, window_rolloff : float
        The remainder window's edge in apertures and its roll-off fraction.

    Raises
    ------
    TranslationError
        If the form and its fields disagree.
    """

    form: Literal["power_law", "separable"]
    centre: tuple[float, float]
    exponent: float
    radius: float
    contrast: float
    shape: Float[np.ndarray, " n_profile_nodes"]
    gradient: Float[np.ndarray, "n_axes n_profile_nodes"]
    wavenumber: Complex[np.ndarray, " n_omega"]
    aperture: float
    window_multiple: float = WINDOW_MULTIPLE
    window_rolloff: float = WINDOW_ROLLOFF
    active: Bool[np.ndarray, " n_omega"] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Own read-only arrays and check the form's fields."""
        shape = np.array(self.shape, dtype=np.float64)
        gradient = np.array(self.gradient, dtype=np.float64)
        wavenumber = np.array(self.wavenumber, dtype=np.complex128)
        if self.form == "power_law":
            if shape.size or gradient.size:
                msg = "a power-law profile carries its shape as parameters, not arrays"
                raise TranslationError(msg)
        elif self.form == "separable":
            if gradient.shape != (2, shape.size) or shape.ndim != 1:
                msg = "a separable profile carries Delta f (n,) and its gradient (2, n)"
                raise TranslationError(msg)
        else:
            raise TranslationError(f"unknown profile form {self.form!r}")
        if wavenumber.ndim != 1 or not np.all(np.isfinite(wavenumber)):
            raise TranslationError("the profile's wavenumber must be a finite vector")
        if not (self.aperture > 0 and math.isfinite(self.aperture)):
            raise TranslationError("the profile's aperture must be positive")
        for name, values in (
            ("shape", shape),
            ("gradient", gradient),
            ("wavenumber", wavenumber),
        ):
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        active = wavenumber != 0
        active.setflags(write=False)
        object.__setattr__(self, "active", active)

    def contrast_fields(
        self, coordinates: Float[np.ndarray, "n_nodes 2"]
    ) -> tuple[Float[np.ndarray, " n_nodes"], Float[np.ndarray, " n_nodes"]]:
        """Return ``Delta f`` and ``|grad(Delta f)|^2`` at the nodes.

        Parameters
        ----------
        coordinates : numpy.ndarray
            ``(x, y)`` of each node in m, shape ``(n_nodes, 2)``; ``(r, 0)`` radially.

        Returns
        -------
        tuple of numpy.ndarray
            ``Delta f`` (dimensionless) and the squared gradient (m^-2), each
            ``(n_nodes,)``.
        """
        if self.form == "separable":
            return self.shape, np.sum(self.gradient**2, axis=0)
        law = PowerLawProfile(self.contrast, self.radius, self.exponent, self.centre)
        x, y = coordinates[:, 0], coordinates[:, 1]
        gx, gy = law.contrast_gradient(x, y)
        return law.contrast_shape(x, y), gx * gx + gy * gy


REMAINDER_STEP_LIMIT = 1.0
"""The largest ``h max|R|`` admitted for the remainder in the stages, dimensionless.

The remainder is a phase rate, an imaginary eigenvalue of the stage operator, which an
explicit march integrates stably to ``h |R|`` of about 2.8 (classical RK4) or 3.3
(DOPRI5); one keeps it well inside both, where its error is small too.
"""


def remainder_rate_bound(profile: IndexProfile) -> float:
    """Bound the remainder's rate ``max |W (k/K_z - 1) k u|`` over columns and bins.

    The obliquity factor is largest at the window's edge, ``k_perp = s A k`` with ``s``
    the window multiple and ``A`` the aperture, where it is ``q / (sqrt(1 - q)
    (sqrt(1 - q) + 1))`` with ``q = (s A)^2``; ``|u|`` is largest where ``Delta f`` is.

    Parameters
    ----------
    profile : IndexProfile
        The lowered profile.

    Returns
    -------
    float
        The bound in rad/m.
    """
    q = min((profile.window_multiple * profile.aperture) ** 2, 1.0 - 1e-12)
    root = math.sqrt(1 - q)
    factor = q / (root * (root + 1))
    u = float(abs(local_shape(np.array([profile.contrast]))[0]))
    return factor * float(np.max(np.abs(profile.wavenumber))) * u


def check_remainder_step(profile: IndexProfile, longest: float) -> None:
    """Refuse a step at which the remainder would be integrated near its stability edge.

    Parameters
    ----------
    profile : IndexProfile
        The lowered profile.
    longest : float
        The longest step the run may take, m: the lattice's interval at most.

    Raises
    ------
    TranslationError
        If ``longest * remainder_rate_bound(profile)`` exceeds
        :data:`REMAINDER_STEP_LIMIT`.
    """
    rate = remainder_rate_bound(profile)
    if longest * rate > REMAINDER_STEP_LIMIT:
        msg = (
            f"the profile's remainder reaches {rate:.4g} rad/m, and a step of "
            f"{longest:.4g} m integrates it near the march's stability limit: set "
            f"index_planes (or dz_max) to at most {REMAINDER_STEP_LIMIT / rate:.4g} m"
        )
        raise TranslationError(msg)


def local_shape(contrast: Float[np.ndarray, " n"]) -> Float[np.ndarray, " n"]:
    """Return ``u = sqrt(1 - 2 Delta f) - 1``, without cancellation.

    Parameters
    ----------
    contrast : numpy.ndarray
        ``Delta f``, dimensionless, in ``[0, 0.01]``.

    Returns
    -------
    numpy.ndarray
        ``u = -2 Delta f / (1 + sqrt(1 - 2 Delta f))``, dimensionless and nonpositive.
    """
    return -2 * contrast / (1 + np.sqrt(1 - 2 * contrast))


def gradient_term(
    contrast: Float[np.ndarray, " n"], squared_gradient: Float[np.ndarray, " n"]
) -> Float[np.ndarray, " n"]:
    """Return ``|grad u|^2 = |grad(Delta f)|^2 / (1 - 2 Delta f)``, in m^-2.

    The middle phase of a unit is ``U + (delta^2/12) |grad U|^2 / k`` (SEP 57 section
    4.4), and ``|grad U|^2 / k = k |grad u|^2`` where the contrast does not depend on
    frequency.

    Parameters
    ----------
    contrast : numpy.ndarray
        ``Delta f``, dimensionless.
    squared_gradient : numpy.ndarray
        ``|grad(Delta f)|^2`` in m^-2.

    Returns
    -------
    numpy.ndarray
        The term in m^-2.
    """
    return squared_gradient / (1 - 2 * contrast)


def obliquity(
    profile: IndexProfile, kperp_sq: Float[np.ndarray, " n_columns"]
) -> Float[np.ndarray, "n_columns n_omega"]:
    """Return the remainder's column factor ``W (k/K_z - 1)`` on the active bins.

    Written ``W k_perp^2 / (K_z (K_z + k))``, which has no cancellation, with the
    real parts of ``k`` and ``K_z = sqrt(k^2 - k_perp^2)``. It is formed only where
    the window is not zero, which lies inside the propagating columns, so the factor's
    growth towards grazing columns is never multiplied by zero (SEP 57 section 4.4);
    it is exactly zero there and off the active band.

    Parameters
    ----------
    profile : IndexProfile
        The lowered profile.
    kperp_sq : numpy.ndarray
        ``k_perp^2`` of each column in m^-2.

    Returns
    -------
    numpy.ndarray
        The dimensionless factor, shape ``(n_columns, n_omega)``.
    """
    k = np.real(profile.wavenumber)
    out = np.zeros((kperp_sq.size, k.size))
    live = profile.active
    edge = (profile.window_multiple * profile.aperture) ** 2
    ratio = kperp_sq[:, None] / (k[live] ** 2)[None, :]
    ramp = np.clip(
        (ratio - (1 - profile.window_rolloff) * edge) / (profile.window_rolloff * edge),
        0.0,
        1.0,
    )
    # cos(pi/2) is 6e-17, not zero: beyond the edge the window is set to zero exactly,
    # so the factor is never formed on a grazing or evanescent column.
    window = np.where(ramp < 1, np.cos(0.5 * np.pi * ramp) ** 2, 0.0)
    inside = window > 0
    kz = np.sqrt(np.maximum(k[live] ** 2 - kperp_sq[:, None], 0.0))
    factor = np.zeros_like(window)
    np.divide(
        window * kperp_sq[:, None],
        kz * (kz + k[live][None, :]),
        out=factor,
        where=inside,
    )
    out[:, live] = factor
    return out


def lower_profile(
    medium: SpatialMedium,
    space: RadialGrid | FreeGrid,
    grid: TimeGrid,
    square: Complex[np.ndarray, " n_omega"],
) -> IndexProfile | None:
    """Lower a medium's profile for the kernels, refusing a grid that cannot hold it.

    A profile of zero contrast lowers to ``None``: the run without a profile, the same
    problem and the same code path (SEP 57 section 5).

    Parameters
    ----------
    medium : solprop.spatial.SpatialMedium
        The medium; its own index is the reference.
    space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
        The transverse grid (a :class:`~solprop.grid.LineGrid` is a ``FreeGrid``).
    grid : solprop.grid.TimeGrid
        The time grid; its active band is where the profile acts.
    square : numpy.ndarray
        The medium's ``k^2`` on the bins in m^-2, zero off the active band.

    Returns
    -------
    IndexProfile or None
        The lowered profile.

    Raises
    ------
    TranslationError
        If the grid does not resolve the guide's aperture at the top of the band, its
        outer edge lies inside the core, a radial grid is given a profile that is not
        round, or a separable shape is not continuous on the grid.
    """
    profile = medium.profile
    if profile is None:
        return None
    coordinates = _coordinates(space)
    x, y = coordinates[:, 0], coordinates[:, 1]
    if isinstance(profile, PowerLawProfile):
        if profile.contrast == 0:
            return None
        _check_power_law(profile, space)
        largest = profile.contrast
        shape = np.empty(0)
        gradient = np.empty((2, 0))
    else:
        values = profile.contrast_shape(x, y)
        gx, gy = profile.contrast_gradient(x, y)
        _check_separable(profile, space, values, gx, gy)
        largest = float(np.max(values))
        if largest == 0:
            return None
        shape = values
        gradient = np.stack((gx, gy))
    active = grid.active_mask
    wavenumber = np.zeros(grid.n_omega, dtype=np.complex128)
    wavenumber[active] = np.conj(np.sqrt(square[active]))
    aperture = math.sqrt(2 * largest)
    _check_aperture(space, float(np.max(np.real(wavenumber))), aperture)
    return IndexProfile(
        form="power_law" if isinstance(profile, PowerLawProfile) else "separable",
        centre=profile.centre if isinstance(profile, PowerLawProfile) else (0.0, 0.0),
        exponent=profile.exponent if isinstance(profile, PowerLawProfile) else 2.0,
        radius=profile.radius if isinstance(profile, PowerLawProfile) else 1.0,
        contrast=largest,
        shape=shape,
        gradient=gradient,
        wavenumber=wavenumber,
        aperture=aperture,
        window_multiple=WINDOW_MULTIPLE,
        window_rolloff=WINDOW_ROLLOFF,
    )


def _coordinates(space: RadialGrid | FreeGrid) -> Float[np.ndarray, "n_nodes 2"]:
    if isinstance(space, RadialGrid):
        return np.column_stack((space.r, np.zeros(space.n_r)))
    return np.column_stack(
        (np.tile(space.x, space.y.size), np.repeat(space.y, space.x.size))
    )


def _largest_kperp(space: RadialGrid | FreeGrid) -> float:
    """Return the largest transverse wavenumber every direction reaches, rad/m."""
    if isinstance(space, RadialGrid):
        return float(space.k_r[-1])
    if isinstance(space, LineGrid):
        return float(np.max(np.abs(space.k_x)))
    return float(min(np.max(np.abs(space.k_x)), np.max(np.abs(space.k_y))))


def _check_aperture(
    space: RadialGrid | FreeGrid, k_top: float, aperture: float
) -> None:
    """Refuse a guide whose aperture exceeds half the grid's band (the one-half rule).

    Guided light lies within ``k_perp <= k aperture``; the remainder's window reaches
    twice that. The grid must hold the window at the top of the active band.
    """
    largest = _largest_kperp(space)
    guided = k_top * aperture
    if guided > 0.5 * largest:
        msg = (
            f"the grid does not resolve the guide: its numerical aperture reaches "
            f"k_perp = {guided:.4g} rad/m at the top of the active band, beyond half "
            f"the grid's largest transverse wavenumber, {largest:.4g} rad/m. Refine "
            "the grid (more points over the same width), or narrow the band"
        )
        raise TranslationError(msg)


def _check_power_law(profile: PowerLawProfile, space: RadialGrid | FreeGrid) -> None:
    if isinstance(space, RadialGrid):
        if profile.centre != (0.0, 0.0):
            msg = (
                "a RadialGrid holds a field round about its axis only (issue #205): "
                f"a profile centred at {profile.centre} belongs on a FreeGrid"
            )
            raise TranslationError(msg)
        outer = float(space.outer_radius)
        if outer <= profile.radius:
            msg = (
                f"the grid's outer radius, {outer:.4g} m, lies inside the core of "
                f"radius {profile.radius:.4g} m: the cladding must be on the grid"
            )
            raise TranslationError(msg)
        return
    reach = [
        float(np.max(np.abs(space.x - profile.centre[0]))),
    ]
    if not isinstance(space, LineGrid):
        reach.append(float(np.max(np.abs(space.y - profile.centre[1]))))
    if min(reach) <= profile.radius:
        msg = (
            f"the grid's half-width about the profile's centre, {min(reach):.4g} m, "
            f"lies inside the core of radius {profile.radius:.4g} m: the cladding must "
            "be on the grid"
        )
        raise TranslationError(msg)


def _check_separable(
    profile: SeparableProfile,
    space: RadialGrid | FreeGrid,
    values: Float[np.ndarray, " n_nodes"],
    gx: Float[np.ndarray, " n_nodes"],
    gy: Float[np.ndarray, " n_nodes"],
) -> None:
    from solprop.transverse_profile import MAX_CONTRAST  # noqa: PLC0415

    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(gx))):
        raise TranslationError("a separable profile must be finite on the grid")
    if np.min(values) < 0 or np.max(values) > MAX_CONTRAST:
        msg = (
            f"a separable profile's Delta f must lie in [0, {MAX_CONTRAST}] at every "
            f"point, and spans [{np.min(values):.3g}, {np.max(values):.3g}] on the grid"
        )
        raise TranslationError(msg)
    if isinstance(space, RadialGrid):
        _check_round(profile, space.r)
        lines = [(space.r, values, gx)]
    else:
        nx, ny = space.x.size, space.y.size
        grid_values = values.reshape(ny, nx)
        lines = [
            (space.x, row, g)
            for row, g in zip(grid_values, gx.reshape(ny, nx), strict=True)
        ]
        if ny > 1:
            lines += [
                (space.y, column, g)
                for column, g in zip(grid_values.T, gy.reshape(ny, nx).T, strict=True)
            ]
    for axis, line, slope in lines:
        # Continuity on the grid: the change between neighbours must be what the
        # declared gradient accounts for, within a factor two for its curvature. A jump
        # with a smooth gradient fails it, as a step-index profile does.
        step = np.diff(axis)
        change = np.abs(np.diff(line))
        bound = 2 * np.maximum(np.abs(slope[:-1]), np.abs(slope[1:])) * step
        if np.any(change > bound + 1e-3 * MAX_CONTRAST):
            msg = (
                "a separable profile's shape must be continuous, with the gradient it "
                "declares: between neighbouring points of the grid it changes by more "
                "than its gradient allows (a profile with a jump is not admitted)"
            )
            raise TranslationError(msg)


def _check_round(profile: SeparableProfile, radii: Float[np.ndarray, " n_r"]) -> None:
    """Refuse a profile on a radial grid that depends on the azimuth."""
    reference = profile.contrast_shape(radii, np.zeros_like(radii))
    for angle in (0.7, 1.9, 3.1, 4.4):
        rotated = profile.contrast_shape(
            radii * math.cos(angle), radii * math.sin(angle)
        )
        if np.max(np.abs(rotated - reference)) > 64 * np.finfo(float).eps * max(
            float(np.max(np.abs(reference))), 1e-300
        ):
            msg = (
                "a RadialGrid holds a field round about its axis only (issue #205): "
                "this profile depends on the azimuth and belongs on a FreeGrid"
            )
            raise TranslationError(msg)


def _ray_period(profile: TransverseProfile, space: RadialGrid | FreeGrid) -> float:
    if isinstance(profile, PowerLawProfile):
        return profile.shortest_ray_period
    coordinates = _coordinates(space)
    x, y = coordinates[:, 0], coordinates[:, 1]
    if isinstance(space, RadialGrid):
        # The origin is the axis of a round profile, and not one of the samples.
        x, y = np.concatenate(([0.0], x)), np.concatenate(([0.0], y))
    return ray_period_bound(profile, x, y)


def default_plane_spacing(
    profile: TransverseProfile, space: RadialGrid | FreeGrid
) -> float:
    """Return the default interval between planes, a fortieth of the ray period.

    Parameters
    ----------
    profile : solprop.transverse_profile.PowerLawProfile or SeparableProfile
        The profile.
    space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
        The transverse grid, on which a separable profile's period is bounded.

    Returns
    -------
    float
        The spacing in m; ``z_p / 20`` for a parabola.
    """
    return _ray_period(profile, space) / DEFAULT_PLANES_PER_PERIOD


def largest_plane_spacing(
    profile: TransverseProfile, space: RadialGrid | FreeGrid
) -> float:
    """Return the largest admitted interval between planes, ``z_p / 10`` for a parabola.

    Parameters
    ----------
    profile : solprop.transverse_profile.PowerLawProfile or SeparableProfile
        The profile.
    space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
        The transverse grid.

    Returns
    -------
    float
        The spacing in m.
    """
    return _ray_period(profile, space) / LARGEST_PLANES_PER_PERIOD


def profile_lattice(
    profile: TransverseProfile,
    space: RadialGrid | FreeGrid,
    *,
    z_start: float,
    save_planes: Float[np.ndarray, " n_z"],
    spacing: float | None,
) -> PlaneLattice:
    """Lay out a run's planes from its profile, its saved planes and a spacing.

    Parameters
    ----------
    profile : solprop.transverse_profile.PowerLawProfile or SeparableProfile
        The profile.
    space : solprop.grid.RadialGrid or solprop.grid.FreeGrid
        The transverse grid.
    z_start : float
        Where the run starts, m.
    save_planes : numpy.ndarray
        The saved planes, m; the last is the end of the run.
    spacing : float or None
        The interval asked for, m; ``None`` takes :func:`default_plane_spacing`.

    Returns
    -------
    solprop.stepper.lattice.PlaneLattice
        The lattice.

    Raises
    ------
    TranslationError
        If the spacing is above :func:`largest_plane_spacing`.
    """
    largest = largest_plane_spacing(profile, space)
    chosen = default_plane_spacing(profile, space) if spacing is None else spacing
    if not math.isfinite(chosen):
        # A profile with no gradient guides nothing and has no ray period: its planes
        # commute with the flow, and one unit between saved planes is exact.
        chosen = float(np.max(save_planes)) - z_start
    # The bound itself is admitted, to the rounding of the period's closed form.
    if chosen > largest * (1 + 1e-12):
        msg = (
            f"index_planes={chosen:.4g} m is above the largest spacing the guide "
            f"admits, {largest:.4g} m (a twentieth of its shortest ray period): the "
            "lattice's error grows steeply beyond it (SEP 57 section 4.4)"
        )
        raise TranslationError(msg)
    return layout_lattice(
        z_start,
        float(np.max(save_planes)),
        spacing=chosen,
        save_planes=save_planes,
    )
