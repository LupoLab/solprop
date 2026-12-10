# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The design check of a requested collar: what it sends back (SEP 40, 4.4).

:func:`design_check` propagates the launch linearly through the designed collar, one
frequency node at a time, and compares it over the requested aperture with the same
launch on a bare grid too large to return it; the largest returned share along the run,
weighted over equal-energy frequency nodes, is the estimate. Radially the generator is
exponentiated by eigendecomposition; the Cartesian, line and planar grids take a
one-frequency Strang march. Above :data:`BUDGET` the design is refused, an estimate
near it is refined once and must meet :data:`REFINED_BUDGET`, and an inconclusive check
is not a pass; :class:`CheckResult` is the verdict and its record.

The formula and the reasoning are ``docs/dev/algorithms.md`` section 8, "The transverse
collar's design check"; the contract is SEP 40 section 4.4.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from jaxtyping import Complex, Float
from scipy.special import j0

from solprop.constants import C
from solprop.grid import FreeGrid, LineGrid, RadialGrid
from solprop.hankel import QDHT
from solprop.modes.slab import PlanarGrid
from solprop.spatial import SpatialDispersion
from solprop.translate.index_profile import local_shape
from solprop.transverse_profile import PowerLawProfile, SeparableProfile

__all__ = [
    "BUDGET",
    "REFINED_BUDGET",
    "WARNING_SHARE",
    "CheckResult",
    "design_check",
]

BUDGET = 4e-8
"""The reflection budget in energy, ``(2e-4)^2`` (SEP 40 sections 4.8 and 7.1)."""

REFINED_BUDGET = 3e-8
"""What a refined estimate must meet: the budget less the 25 % by which the check
read low against full runs (Part II)."""

WARNING_SHARE = 1e-6
"""The monitor's warning share of the launch energy, which sets the launch's extent and
reach (SEP 40 sections 4.4 and 5.3)."""

_NODES = 5
_PLANES = 64
_TAPER_STEPS = 40
"""Strang steps a shortest ray period in a taper's march (SEP 57 section 4.7)."""
_LARGEST = 8.0
"""The bare grid may hold at most this many times the design's samples per axis."""

Status = Literal["passed", "refused", "inconclusive", "pending"]

_Shape = Callable[[np.ndarray, np.ndarray, float], np.ndarray]
"""A transverse index profile's ``u(x, y; z) = sqrt(1 - 2 Delta f) - 1`` at points.

It has an attribute ``varies``, true for a taper, whose check marches along z.
"""


@dataclass(frozen=True)
class CheckResult:
    """The design check's verdict and its record (SEP 40 section 4.4).

    Attributes
    ----------
    status : {'passed', 'refused', 'inconclusive', 'pending'}
        The verdict; ``"pending"`` when there is no launch to check yet.
    returned : float
        ``U_ret``, an energy share of the launch.
    bare_wall : float
        The same launch's return from a bare wall at the same outer size.
    refined : bool
        Whether the estimate was refined.
    nodes : tuple of float
        The frequency nodes, rad/s.
    planes : int
        The planes compared.
    wall_time : float
        The check's own wall time, s.
    reason : str
        Why a check did not pass or converge; empty otherwise.
    """

    status: Status
    returned: float = math.nan
    bare_wall: float = math.nan
    refined: bool = False
    nodes: tuple[float, ...] = ()
    planes: int = 0
    wall_time: float = 0.0
    reason: str = ""

    def record(self) -> dict[str, object]:
        """Return the check's record for the design.

        Returns
        -------
        dict
            JSON-ready values.
        """
        return {
            "status": self.status,
            "returned": None if math.isnan(self.returned) else self.returned,
            "bare_wall": None if math.isnan(self.bare_wall) else self.bare_wall,
            "refined": self.refined,
            "nodes": list(self.nodes),
            "planes": self.planes,
            "wall_time": self.wall_time,
            "reason": self.reason,
        }


def _frequency_nodes(
    power: Float[np.ndarray, " n_band"], count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the band bins at equal-energy quantiles of the launch, and their shares.

    - Returns: indices into the band, unique, and the share each stands for.
    """
    total = float(np.sum(power))
    # A launch with nothing in the band is stood for by the band's first bin, which
    # carries nothing either.
    cumulative = np.cumsum(power) / total if total > 0.0 else np.ones(power.size)
    targets = (np.arange(count) + 0.5) / count
    indices = np.unique(np.searchsorted(cumulative, targets))
    indices = np.minimum(indices, power.size - 1)
    edges = np.concatenate(
        ([0.0], 0.5 * (cumulative[indices[:-1]] + cumulative[indices[1:]]), [1.0])
    )
    return indices, np.diff(edges)


def _reach(
    kappa: Float[np.ndarray, " n_columns"],
    power: Float[np.ndarray, " n_columns"],
    k: float,
) -> float:
    """Return the launch's reach: the group angle of its warning-share wavenumber.

    ``kappa_q / max(k_z(kappa_q), 0.44 k)``, with ``kappa_q`` the wavenumber above which
    the launch holds no more than :data:`WARNING_SHARE` of its energy (section 5.3).

    - ``kappa``: each column's ``|kappa|``, rad/m.
    - ``k``: the medium's wavenumber, rad/m.
    """
    order = np.argsort(kappa)
    tail = np.cumsum(power[order][::-1])[::-1] / max(float(np.sum(power)), 1e-300)
    above = np.nonzero(tail > WARNING_SHARE)[0]
    kappa_q = float(kappa[order][above[-1]]) if above.size else 0.0
    k_z = math.sqrt(max(k * k - kappa_q * kappa_q, 0.0))
    return kappa_q / max(k_z, 0.44 * k)


def _extent(
    position: Float[np.ndarray, " n_nodes"], density: Float[np.ndarray, " n_nodes"]
) -> float:
    """Return the launch's extent: the radius holding all but the warning share.

    - ``position``: each node's distance from the axis or centre, m.
    - Returns: the extent, m.
    """
    order = np.argsort(position)
    tail = np.cumsum(density[order][::-1])[::-1] / max(float(np.sum(density)), 1e-300)
    above = np.nonzero(tail > WARNING_SHARE)[0]
    return float(position[order][above[-1]]) if above.size else 0.0


def _radial_return(  # noqa: PLR0917 - called positionally
    space: RadialGrid,
    rate: Float[np.ndarray, " n_r"],
    launch: Complex[np.ndarray, " n_r"],
    k: float,
    planes: np.ndarray,
    half_size: float,
    shape: _Shape | None = None,
) -> tuple[np.ndarray, float]:
    """Return one frequency's aperture difference energy at each plane, radially.

    - ``rate``: the collar's power rate on its nodes, 1/m; zeros for a bare wall.
    - ``k``: the medium's wavenumber, rad/m.
    - ``planes``: positions, m.
    - ``half_size``: the bare grid's outer radius, m.
    - ``shape``: a transverse index profile's ``u(x, y)`` (SEP 57), whose phase ``k u``
      joins both grids' generators, so that a guided launch stays guided; ``None``
      for none. Its remainder, second order in the contrast, is left out.
    - Returns: the difference energy per plane, and the launch energy, in one unit.
    """
    hankel = space.hankel
    diagonal = hankel.j1[:, None] / hankel.j1[None, :]
    forward = hankel.forward_scale * diagonal * hankel.matrix
    inverse = hankel.inverse_scale * diagonal * hankel.matrix
    k_r = np.asarray(space.k_r)
    phase = np.sqrt(k * k - k_r * k_r + 0j) - k
    generator = np.diag(1j * phase) + forward @ np.diag(-0.5 * rate) @ inverse
    if shape is not None and getattr(shape, "varies", False):
        return _radial_march(space, rate, launch, k, planes, half_size, shape)
    if shape is not None:
        # The profile's local wavenumber difference, a multiplication in real space.
        # The pair is inverted exactly, so a guide's phase is not the round trip's.
        exact = np.linalg.inv(forward)
        local = shape(np.asarray(space.r), np.zeros(space.n_r), 0.0)
        generator = generator + forward @ np.diag(1j * k * local) @ exact
    values, vectors = np.linalg.eig(generator)
    start = np.linalg.solve(vectors, launch)
    r = np.asarray(space.r)
    aperture = r <= space.radius
    weights = np.asarray(space.radial_weights)[aperture]
    initial = inverse @ launch
    energy = float(np.sum(np.asarray(space.radial_weights) * np.abs(initial) ** 2))
    # The bare grid: the launch's own field beyond the design grid is zero.
    spacing = float(space.outer_radius) / space.n_r
    count = max(space.n_r, round(half_size / spacing))
    large = QDHT(count * spacing, count)
    outside = large.r > space.outer_radius
    series = j0(np.outer(large.r, k_r)) * (
        np.asarray(space.spectral_weights) / (2 * np.pi)
    )
    field_large = series @ launch
    field_large[outside] = 0.0
    large_diagonal = large.j1[:, None] / large.j1[None, :]
    columns = (large.forward_scale * large_diagonal * large.matrix) @ field_large
    k_large = np.asarray(large.k_r)
    large_phase = np.sqrt(k * k - k_large * k_large + 0j) - k
    evaluate = j0(np.outer(r[aperture], k_large)) * (
        np.asarray(large.spectral_weights) / (2 * np.pi)
    )
    carry = (
        (lambda z: np.exp(1j * large_phase * z) * columns)
        if shape is None
        else _guided_carry(large, large_phase, shape, k, columns)
    )
    differences = np.empty(planes.size)
    for index, z in enumerate(planes):
        collar = (inverse @ (vectors @ (np.exp(values * z) * start)))[aperture]
        bare = evaluate @ carry(z)
        differences[index] = float(np.sum(weights * np.abs(collar - bare) ** 2))
    return differences, energy


def _guided_carry(
    large: QDHT,
    phase: np.ndarray,
    shape: _Shape,
    k: float,
    columns: np.ndarray,
) -> Callable[[float], np.ndarray]:
    """Return ``z -> columns at z`` on the bare radial grid carrying the same guide."""
    diagonal = large.j1[:, None] / large.j1[None, :]
    forward = large.forward_scale * diagonal * large.matrix
    local = shape(np.asarray(large.r), np.zeros(large.n_r), 0.0)
    generator = np.diag(1j * phase) + forward @ np.diag(1j * k * local) @ np.linalg.inv(
        forward
    )
    values, vectors = np.linalg.eig(generator)
    start = np.linalg.solve(vectors, columns)
    return lambda z: vectors @ (np.exp(values * z) * start)


def _periodic_return(  # noqa: PLR0917 - one frequency's comparison
    axes: tuple[np.ndarray, ...],
    sizes: tuple[float, ...],
    rate: Float[np.ndarray, " n_nodes"],
    launch: Complex[np.ndarray, " n_nodes"],
    k: float,
    planes: np.ndarray,
    step: float,
    half_sizes: tuple[float, ...],
    profile: _Shape | None = None,
) -> tuple[np.ndarray, float]:
    """Return one frequency's aperture difference energy at each plane, periodically.

    A Strang march on the design's own periodic grid, one or two axes, x fastest;
    the bare grid is the same spacing over `half_sizes`, exact in the wavenumber.

    - ``axes``: the design's centred axes, m, x first.
    - ``sizes``: the requested half-sizes, m.
    - ``rate``: the collar's power rate on the nodes, 1/m.
    - ``launch``: the launch's spectral columns (unshifted FFT order, x fastest).
    - ``k``: the wavenumber, rad/m (``beta_p`` for a slab mode).
    - ``planes``: positions, m.
    - ``step``: the march's longest step, m.
    - ``half_sizes``: the bare grid's half-sizes, m.
    - ``profile``: a transverse index profile's ``u(x, y)`` (SEP 57); its phase ``k u``
      joins both grids' marches as a multiplication in real space, and the bare grid
      is then marched as the design's is, rather than exactly; ``None`` for none.
    - Returns: the difference energy per plane, and the launch energy, in one unit.
    """
    shape = tuple(axis.size for axis in reversed(axes))
    spacing = tuple(float(axis[1] - axis[0]) for axis in axes)
    kappa = np.meshgrid(
        *[
            np.fft.fftfreq(axis.size) * (2 * np.pi / d)
            for axis, d in zip(reversed(axes), reversed(spacing), strict=True)
        ],
        indexing="ij",
    )
    k_perp2 = sum(part * part for part in kappa)
    phase = np.sqrt(k * k - k_perp2 + 0j) - k
    field = np.fft.ifftn(launch.reshape(shape))
    loss = rate.reshape(shape)
    grids = np.meshgrid(*reversed(axes), indexing="ij")
    aperture = np.ones(shape, dtype=bool)
    for grid, size in zip(grids, reversed(sizes), strict=True):
        aperture &= np.abs(grid) <= size
    energy = float(np.sum(np.abs(field) ** 2))
    # The bare grid, centred on the same samples.
    counts = tuple(
        max(axis.size, 2 * round(half / d))
        for axis, half, d in zip(axes, half_sizes, spacing, strict=True)
    )
    big_shape = tuple(reversed(counts))
    big = np.zeros(big_shape, dtype=np.complex128)
    offsets = tuple((b - s) // 2 for b, s in zip(big_shape, shape, strict=True))
    window = tuple(slice(o, o + s) for o, s in zip(offsets, shape, strict=True))
    big[window] = field
    big_kappa = np.meshgrid(
        *[
            np.fft.fftfreq(n) * (2 * np.pi / d)
            for n, d in zip(big_shape, reversed(spacing), strict=True)
        ],
        indexing="ij",
    )
    big_phase = np.sqrt(k * k - sum(part * part for part in big_kappa) + 0j) - k
    big_spectrum = np.fft.fftn(big)
    guides = _periodic_guides(profile, k, grids, big_shape, shape, spacing, axes)
    differences = np.empty(planes.size)
    position = 0.0
    state = field
    marched = big
    guide = big_guide = None
    for index, z in enumerate(planes):
        while position < z - 1e-15 * max(z, 1.0):
            h = min(step, z - position)
            half = np.exp(0.5j * phase * h)
            state = np.fft.ifftn(half * np.fft.fftn(state))
            if guides is not None:
                # A taper's profile is read at the step's middle (section 4.7).
                guide, big_guide = guides(position + 0.5 * h)
            if guide is None:
                state = state * np.exp(-0.5 * loss * h)
            else:
                state = state * np.exp((guide - 0.5 * loss) * h)
                big_half = np.exp(0.5j * big_phase * h)
                marched = np.fft.ifftn(big_half * np.fft.fftn(marched))
                assert big_guide is not None
                marched = marched * np.exp(big_guide * h)
                marched = np.fft.ifftn(big_half * np.fft.fftn(marched))
            state = np.fft.ifftn(half * np.fft.fftn(state))
            position += h
        if guides is None:
            bare = np.fft.ifftn(np.exp(1j * big_phase * z) * big_spectrum)[window]
        else:
            bare = marched[window]
        differences[index] = float(np.sum(np.abs(state - bare)[aperture] ** 2))
    return differences, energy


def _profile_shape(
    dispersion: SpatialDispersion, space: RadialGrid | FreeGrid | PlanarGrid
) -> _Shape | None:
    """Return the medium's transverse profile as ``u(x, y)``, or ``None`` (SEP 57)."""
    profile = dispersion.medium.profile
    if profile is None or profile.vanishes or isinstance(space, PlanarGrid):
        return None
    return _shape_of(profile)


def _shape_of(profile: PowerLawProfile | SeparableProfile) -> _Shape:
    """Return a profile as ``u(x, y, z)``, marked with whether it varies along z."""

    def _shape(x: np.ndarray, y: np.ndarray, z: float = 0.0) -> np.ndarray:
        return local_shape(profile.contrast_shape(x, y, z))

    _shape.varies = isinstance(profile, PowerLawProfile) and profile.varies  # pyright: ignore[reportFunctionMemberAccess] - the check's own marker
    return _shape


def _periodic_guides(  # noqa: PLR0917 - the periodic return's own geometry
    profile: _Shape | None,
    k: float,
    grids: list[np.ndarray] | tuple[np.ndarray, ...],
    big_shape: tuple[int, ...],
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    axes: tuple[np.ndarray, ...],
) -> Callable[[float], tuple[np.ndarray, np.ndarray]] | None:
    """Return ``z -> (i k u)`` on the design's and the bare grid, or ``None``."""
    if profile is None:
        return None
    big_axes = [
        (np.arange(n) - (n - s) // 2) * d + axis[0]
        for n, s, d, axis in zip(
            big_shape, shape, reversed(spacing), reversed(axes), strict=True
        )
    ]
    big_grids = np.meshgrid(*big_axes, indexing="ij")

    def _at(z: float) -> tuple[np.ndarray, np.ndarray]:
        return (
            1j * k * _sampled(profile, grids, z),
            1j * k * _sampled(profile, big_grids, z),
        )

    if getattr(profile, "varies", False):
        return _at
    fixed = _at(0.0)
    return lambda _z: fixed


def _sampled(
    profile: _Shape, grids: list[np.ndarray] | tuple[np.ndarray, ...], z: float
) -> np.ndarray:
    """Evaluate ``u`` on meshgrid arrays ordered ``(y, x)`` or ``(x,)``, at z."""
    x = grids[-1]
    y = grids[0] if len(grids) == 2 else np.zeros_like(x)
    return profile(x.ravel(), y.ravel(), z).reshape(x.shape)


def _radial_march(  # noqa: PLR0917 - the radial return's own arguments
    space: RadialGrid,
    rate: Float[np.ndarray, " n_r"],
    launch: Complex[np.ndarray, " n_r"],
    k: float,
    planes: np.ndarray,
    half_size: float,
    shape: _Shape,
) -> tuple[np.ndarray, float]:
    """Return a taper's aperture difference energy at each plane, radially.

    A Strang march on the design grid and on the bare grid alike, the profile read at
    each step's middle (SEP 57 section 4.7): exponentiating a varying generator would
    take a decomposition a step.
    """
    hankel = space.hankel
    diagonal = hankel.j1[:, None] / hankel.j1[None, :]
    forward = hankel.forward_scale * diagonal * hankel.matrix
    inverse = np.linalg.inv(forward)
    k_r = np.asarray(space.k_r)
    phase = np.sqrt(k * k - k_r * k_r + 0j) - k
    r = np.asarray(space.r)
    aperture = r <= space.radius
    weights = np.asarray(space.radial_weights)[aperture]
    initial = inverse @ launch
    energy = float(np.sum(np.asarray(space.radial_weights) * np.abs(initial) ** 2))
    spacing = float(space.outer_radius) / space.n_r
    count = max(space.n_r, round(half_size / spacing))
    large = QDHT(count * spacing, count)
    outside = large.r > space.outer_radius
    series = j0(np.outer(large.r, k_r)) * (
        np.asarray(space.spectral_weights) / (2 * np.pi)
    )
    field_large = series @ launch
    field_large[outside] = 0.0
    large_diagonal = large.j1[:, None] / large.j1[None, :]
    large_forward = large.forward_scale * large_diagonal * large.matrix
    large_inverse = np.linalg.inv(large_forward)
    k_large = np.asarray(large.k_r)
    large_phase = np.sqrt(k * k - k_large * k_large + 0j) - k
    evaluate = j0(np.outer(r[aperture], k_large)) * (
        np.asarray(large.spectral_weights) / (2 * np.pi)
    )
    step = _step(planes, float(planes[-1]))
    columns, big = launch.astype(np.complex128), large_forward @ field_large
    differences = np.empty(planes.size)
    position = 0.0
    for index, z in enumerate(planes):
        while position < z - 1e-15 * max(z, 1.0):
            h = min(step, z - position)
            middle = position + 0.5 * h
            local = shape(r, np.zeros(space.n_r), middle)
            columns = np.exp(0.5j * phase * h) * columns
            columns = forward @ (
                np.exp((1j * k * local - 0.5 * rate) * h) * (inverse @ columns)
            )
            columns = np.exp(0.5j * phase * h) * columns
            large_local = shape(np.asarray(large.r), np.zeros(count), middle)
            big = np.exp(0.5j * large_phase * h) * big
            big = large_forward @ (
                np.exp(1j * k * large_local * h) * (large_inverse @ big)
            )
            big = np.exp(0.5j * large_phase * h) * big
            position += h
        collar = (inverse @ columns)[aperture]
        bare = evaluate @ big
        differences[index] = float(np.sum(weights * np.abs(collar - bare) ** 2))
    return differences, energy


def _estimate(  # noqa: PLR0915, PLR0917 - one estimate at one resolution; called positionally
    space: RadialGrid | FreeGrid | PlanarGrid,
    rate: Float[np.ndarray, " n_nodes"],
    launch: Complex[np.ndarray, "n_columns n_pol n_omega"],
    dispersion: SpatialDispersion,
    z_max: float,
    width: float,
    *,
    nodes: int,
    planes: int,
    enlarge: float,
) -> tuple[float, tuple[float, ...], int, bool]:
    """Return ``U_ret`` at one resolution of the check.

    - ``rate``: the collar's rate on the nodes, 1/m (zeros for the bare wall).
    - ``z_max``: the run's length, m.
    - ``width``: the collar's narrowest width, m.
    - Returns: ``U_ret``, the nodes in rad/s and the planes compared.
    """
    grid = dispersion.grid
    shape = _profile_shape(dispersion, space)

    band = np.nonzero(grid.inband_mask & grid.active_mask)[0]
    weights = np.asarray(space.spectral_weights)
    power = np.sum(weights[:, None, None] * np.abs(launch[..., band]) ** 2, axis=(0, 1))
    chosen, shares = _frequency_nodes(power, nodes)
    omega = np.asarray(grid.omega[band[chosen]], dtype=np.float64)
    radial = isinstance(space, RadialGrid)
    if isinstance(space, PlanarGrid):
        kappa_columns = np.abs(np.repeat(space.k_y, space.n_p))
    elif radial:
        kappa_columns = np.asarray(space.k_r)
    else:
        kappa_columns = np.sqrt(np.asarray(space.kperp_sq))
    reach = 0.0
    for omega_j, bin_j in zip(omega, band[chosen], strict=True):
        k = (
            float(np.real(dispersion.medium.index(np.array([omega_j]))[0]))
            * omega_j
            / C
        )
        column_power = weights * np.sum(np.abs(launch[:, :, bin_j]) ** 2, axis=1)
        reach = max(reach, _reach(kappa_columns, column_power, k))
    spacing = min(
        z_max / planes,
        width / (2.0 * reach) if reach > 0.0 else math.inf,
        _taper_step(dispersion.medium.profile),
    )
    count = max(2, math.ceil(z_max / spacing))
    positions = np.linspace(0.0, z_max, count + 1)[1:]
    total_difference = np.zeros(positions.size)
    total_energy = 0.0
    outgrown = False
    for omega_j, bin_j, share in zip(omega, band[chosen], shares, strict=True):
        index = float(np.real(dispersion.medium.index(np.array([omega_j]))[0]))
        k = index * omega_j / C
        node_difference = np.zeros(positions.size)
        node_energy = 0.0
        for pol in range(launch.shape[1]):
            columns = launch[:, pol, bin_j]
            if not np.any(columns):
                continue
            if radial:
                assert isinstance(space, RadialGrid)
                hankel = space.hankel
                diagonal = hankel.j1[:, None] / hankel.j1[None, :]
                inverse = hankel.inverse_scale * diagonal * hankel.matrix
                physical = inverse @ columns
                extent = _extent(
                    np.asarray(space.r),
                    np.asarray(space.radial_weights) * np.abs(physical) ** 2,
                )
                half = (
                    enlarge
                    * max(
                        space.outer_radius,
                        0.5 * (space.radius + extent + reach * z_max),
                    )
                    * 2.0
                )
                outgrown |= half > _LARGEST * space.outer_radius
                half = min(half, _LARGEST * space.outer_radius)
                difference, energy = _radial_return(
                    space, rate, columns, k, positions, half, shape
                )
            elif isinstance(space, PlanarGrid):
                # One y line per slab mode, with its own beta_p in place of k.
                difference = np.zeros(positions.size)
                energy = 0.0
                for p, mode in enumerate(space.modes):
                    beta = (
                        float(np.real(np.asarray(mode.neff(np.array([omega_j])))[0]))
                        * omega_j
                        / C
                    )
                    line = columns[p :: space.n_p]
                    y_rate = rate.reshape(space.n_y, -1)[:, 0]
                    half_y, beyond = _half(
                        space.y,
                        space.radius_y,
                        np.fft.ifft(line),
                        reach,
                        z_max,
                        enlarge,
                    )
                    outgrown |= beyond
                    d, e = _periodic_return(
                        (np.asarray(space.y),),
                        (space.radius_y,),
                        y_rate,
                        line,
                        beta,
                        positions,
                        _step(positions, z_max),
                        (half_y,),
                    )
                    difference += d
                    energy += e
            else:
                axes = (
                    (np.asarray(space.x),)
                    if isinstance(space, LineGrid)
                    else (np.asarray(space.x), np.asarray(space.y))
                )
                sizes = (
                    (space.radius_x,)
                    if isinstance(space, LineGrid)
                    else (space.radius_x, space.radius_y)
                )
                physical = np.fft.ifftn(
                    columns.reshape(tuple(a.size for a in reversed(axes)))
                )
                sized = tuple(
                    _half(
                        axis,
                        size,
                        physical,
                        reach,
                        z_max,
                        enlarge,
                        along=len(axes) - 1 - i,
                    )
                    for i, (axis, size) in enumerate(zip(axes, sizes, strict=True))
                )
                halves = tuple(half for half, _ in sized)
                outgrown |= any(beyond for _, beyond in sized)
                difference, energy = _periodic_return(
                    axes,
                    sizes,
                    rate,
                    columns,
                    k,
                    positions,
                    _step(positions, z_max),
                    halves,
                    shape,
                )
            node_difference += difference
            node_energy += energy
        if node_energy > 0.0:
            total_difference += share * node_difference / node_energy
            total_energy += share
    returned = float(np.max(total_difference)) / max(total_energy, 1e-300)
    return returned, tuple(float(w) for w in omega), int(positions.size), outgrown


def _taper_step(profile: PowerLawProfile | SeparableProfile | None) -> float:
    """Return the longest step of a taper's march, m; infinite for any other guide.

    A taper is marched in Strang steps (SEP 57 section 4.7), whose error the
    comparison would read as light returned: a fortieth of the guide's shortest ray
    period puts the march within an eighth of its converged return, and the
    refinement's halved step within a quarter of it.
    """
    if isinstance(profile, PowerLawProfile) and profile.varies:
        return profile.shortest_ray_period / _TAPER_STEPS
    return math.inf


def _step(positions: np.ndarray, z_max: float) -> float:
    """Return the Strang march's longest step: the plane spacing.

    - ``positions``: the planes, m.
    - ``z_max``: the run's length, m.
    - Returns: the step, m.
    """
    return z_max / positions.size


def _half(  # noqa: PLR0917 - called positionally
    axis: np.ndarray,
    size: float,
    field: np.ndarray,
    reach: float,
    z_max: float,
    enlarge: float,
    *,
    along: int = 0,
) -> tuple[float, bool]:
    """Return the bare grid's half-size along one periodic axis (section 4.4).

    ``S >= (R + x_q + v_q L) / 2``, at least the design's own half-size, at most
    :data:`_LARGEST` times it, times `enlarge`.

    - ``axis``: the centred axis, m.
    - ``size``: the requested half-size, m.
    - ``field``: the launch's physical field, axes reversed (y, x).
    - ``z_max``: the run's length, m.
    - ``along``: the array axis of `field` this coordinate runs along.
    - Returns: the half-size, m, and whether the bare grid needed more than its cap.
    """
    profile = np.sum(
        np.abs(field) ** 2, axis=tuple(i for i in range(field.ndim) if i != along)
    )
    extent = _extent(np.abs(axis), profile)
    outer = 0.5 * float(axis.size) * float(axis[1] - axis[0])
    half = 2.0 * enlarge * max(outer, 0.5 * (size + extent + reach * z_max))
    return min(half, _LARGEST * outer), half > _LARGEST * outer


def design_check(  # noqa: PLR0917 - called positionally
    space: RadialGrid | FreeGrid | PlanarGrid,
    rate: Float[np.ndarray, " n_nodes"],
    launch: Complex[np.ndarray, "n_columns n_pol n_omega"],
    dispersion: SpatialDispersion,
    z_max: float,
    width: float,
) -> CheckResult:
    """Run the design check of SEP 40 section 4.4 on one launch.

    Parameters
    ----------
    space : solprop.grid.RadialGrid, solprop.grid.FreeGrid or PlanarGrid
        The design's grid.
    rate : numpy.ndarray
        The collar's power rate on the nodes, 1/m.
    launch : numpy.ndarray
        The noise-free launch, canonical layout.
    dispersion : solprop.spatial.SpatialDispersion
        The medium and the temporal grid.
    z_max : float
        The run's length, m.
    width : float
        The collar's narrowest width, m.

    Returns
    -------
    CheckResult
        The verdict, ``"pending"`` for a launch that is zero everywhere.
    """
    started = time.perf_counter()
    columns = np.asarray(launch, dtype=np.complex128)
    if not np.any(columns):
        return CheckResult("pending", reason="no launch to check yet")
    returned, nodes, planes, outgrown = _estimate(
        space,
        rate,
        columns,
        dispersion,
        z_max,
        width,
        nodes=_NODES,
        planes=_PLANES,
        enlarge=1.0,
    )
    wall, _, _, _ = _estimate(
        space,
        np.zeros_like(rate),
        columns,
        dispersion,
        z_max,
        width,
        nodes=_NODES,
        planes=_PLANES,
        enlarge=1.0,
    )
    refined = False
    status: Status
    reason = ""
    if outgrown:
        # A launch that would reach the bare grid's own edge within the run cannot be
        # compared against it: inconclusive is not a pass (section 4.4).
        status = "inconclusive"
        reason = (
            "the launch outgrows the bare reference grid, which may hold at most "
            f"{_LARGEST:g} times the design's samples per axis"
        )
    elif 0.5 * BUDGET <= returned <= 2.0 * BUDGET:
        refined = True
        again, nodes, planes, _ = _estimate(
            space,
            rate,
            columns,
            dispersion,
            z_max,
            width,
            nodes=2 * _NODES,
            planes=2 * _PLANES,
            enlarge=1.5,
        )
        if abs(again - returned) > 0.25 * max(again, returned):
            status = "inconclusive"
            reason = (
                f"the refined estimate {again:.2e} disagrees with the first, "
                f"{returned:.2e}, by more than a quarter"
            )
        else:
            status = "passed" if again <= REFINED_BUDGET else "refused"
        returned = again
    else:
        status = "passed" if returned <= BUDGET else "refused"
    return CheckResult(
        status,
        returned=returned,
        bare_wall=wall,
        refined=refined,
        nodes=nodes,
        planes=planes,
        wall_time=time.perf_counter() - started,
        reason=reason,
    )
