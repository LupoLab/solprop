# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""A plane interface between two isotropic media, plane wave by plane wave (SEP 62).

The array code of :class:`solprop.coupling.elements.PlanarInterface`, on a plane's
stored columns and bins. The physics of a face is :mod:`solprop.crystal.face`, with an
isotropic medium on each side:

- :func:`cross_interface` applies the exact Fresnel coefficients, or the transfer of
  equal flux without reflection, to each plane wave of a Cartesian or line plane (SEP 62
  sections 4.3 and 4.4), and accounts for the light that does not cross;
- :func:`normal_departure` says how wrong the normal-incidence coefficient is on a
  plane, for the model that applies it to every wave;
- :func:`interface_index` and :func:`refuse_absorption` judge the media, where the light
  is.

The coefficients use the real index of each medium, and are real on a wave that
propagates on both sides, so they act on the stored (conjugate) spectrum as they are.
Which waves propagate is the rule of :mod:`solprop.coupling.flux`, on both sides: a
column that lies on cutoff, where rounding would otherwise decide, counts as evanescent.
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from jaxtyping import Bool, Complex, Float

from solprop import fourier
from solprop._process import parallel_rows
from solprop.constants import C
from solprop.coupling.flux import (
    column_flux,
    polarised_density,
    polarised_weights,
    transverse_squares,
)
from solprop.crystal.face import (
    GRAZING_COSINE,
    LARGEST_GRAZING,
    LARGEST_LOSS,
    LIT_BIN,
    FaceModel,
    entrance_reflection,
    face_maps,
    outside_vectors,
)
from solprop.exceptions import CouplingError
from solprop.grid import FreeGrid, RadialGrid, TimeGrid
from solprop.spatial import SpatialFlux

__all__ = [
    "EVANESCENT_REMEDY",
    "InterfaceCrossing",
    "InterfaceModel",
    "cross_interface",
    "interface_index",
    "normal_departure",
    "refuse_absorption",
]

type InterfaceModel = Literal["normal", "fresnel", "reflectionless"]
"""An interface's model: the normal-incidence coefficient, Fresnel's, or equal flux."""

EVANESCENT_REMEDY = (
    "FreeSpace(0.0, first, band_limit=1.57) (with edge_tolerance=1.0 if it refuses "
    "light in the window's outer band: a gap of no length moves none there)"
)
"""How a message says to remove light that is evanescent in the first medium.

What the cut leaves can ring into the window's outer band, or fill it as before.
"""

_EPS = float(np.finfo(float).eps)
_TILE_SAMPLES = 2**13
"""Columns times band bins mapped at a time."""
_SAMPLE_BYTES = 512
"""About what a sample's vectors and maps take while they are formed."""
_CRITICAL_CHANGE = 8.0
"""How far a small loss x changes a reflected share at the critical angle, over sqrt(x).

The larger of s and p between glass and air. It is 16 from 1.5 into 1.45 and 15 from 3.5
into 1, and grows further only for nearly equal media, whose critical angle is grazing.
"""
_TRACE = 1e-12
"""The share of the incident energy below which transmitted light is not judged."""


@dataclass(frozen=True, eq=False)
class InterfaceCrossing:
    """A plane's spectrum past an interface, and the light that did not cross.

    Attributes
    ----------
    spectrum : numpy.ndarray
        The transmitted internal spectrum, V/m, shape ``(n_modes, 1 or 2, n_omega)``.
    reflected : float
        The energy of the reflected waves, total reflection included, J, or J/m on a
        line.
    totally_reflected : float
        The part of `reflected` in waves that are evanescent in the second medium.
    evanescent_share : float
        The share of the input, in the reference measure ``Re n |E|^2``, in waves that
        are evanescent in the first medium, which are set to zero. They carry no flux.
    grazing_share : float
        The share of the transmitted energy at a cosine below 0.1 in the second medium.
    """

    spectrum: Complex[np.ndarray, "n_modes n_components n_omega"]
    reflected: float
    totally_reflected: float
    evanescent_share: float
    grazing_share: float


def _band(grid: TimeGrid) -> np.ndarray:
    """Return the indices of the bins that can hold light."""
    return np.flatnonzero(grid.active_mask & (grid.omega > 0))


def _bin_energy(flux: SpatialFlux) -> Float[np.ndarray, " n_omega"]:
    """Return each bin's energy per unit of weighted ``Y |E|^2``."""
    grid = flux.grid
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    return flux.energy_scale * weights


def _transverse_grid(flux: SpatialFlux) -> RadialGrid | FreeGrid:
    """Return the plane's grid; a slab's amplitudes never reach an element."""
    assert isinstance(flux.space, RadialGrid | FreeGrid)
    return flux.space


def _real_admittance(
    index: Float[np.ndarray, " n_omega"], flux: SpatialFlux, columns: slice
) -> Float[np.ndarray, "n_columns n_band"]:
    """Return ``n cos(theta)`` of a block of columns in a medium of real index.

    Zero in a wave that carries no flux, by the rule of :mod:`solprop.coupling.flux`.
    The index is real, as the coefficients are; :func:`refuse_absorption` has judged the
    rest of it.
    """
    grid, space, band = flux.grid, _transverse_grid(flux), _band(flux.grid)
    omega = grid.omega[band]
    square = index[band] ** 2 - transverse_squares(space)[columns, None] / (
        (omega / C) ** 2
    )
    admittance = np.sqrt(np.maximum(square, 0.0)) + 0j
    return polarised_weights(admittance, omega, space, columns=columns)[0]


def interface_index(
    index: Complex[np.ndarray, " n_omega"],
    light: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
    side: str,
) -> Complex[np.ndarray, " n_omega"]:
    """Return a medium's index with a positive real part in every bin.

    Parameters
    ----------
    index : numpy.ndarray
        The medium's complex index in the bins that can hold light, shape
        ``(n_omega,)``.
    light : numpy.ndarray
        The incident energy of each bin, shape ``(n_omega,)``.
    grid : solprop.grid.TimeGrid
        The temporal grid.
    side : str
        ``"first"`` or ``"second"``, for the refusal.

    Returns
    -------
    numpy.ndarray
        `index`, and 1 in a dark bin whose real index is not positive and in a bin that
        cannot hold light.

    Raises
    ------
    CouplingError
        If the real index is not positive in a bin that holds more than 1e-6 of the
        strongest one's energy.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.interface import interface_index
    >>> from solprop.grid import EnvelopeGrid
    >>> grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    >>> index = np.where(grid.active_mask, 1.5 + 0j, 0.0)
    >>> filled = interface_index(index, np.ones(grid.n_omega), grid, "first")
    >>> filled[grid.active_mask][0].item(), filled[~grid.active_mask][0].item()
    ((1.5+0j), (1+0j))
    """
    unusable = np.real(index) <= 0
    band = _band(grid)
    wrong = band[unusable[band] & (light[band] > LIT_BIN * np.max(light))]
    if wrong.size:
        msg = (
            f"the interface's {side} medium must have a positive real index wherever "
            f"the light lies, got {complex(index[wrong[0]])!r} at "
            f"{2e9 * np.pi * C / grid.omega[wrong[0]]:.4g} nm"
        )
        raise CouplingError(msg)
    return np.where(unusable, 1.0, index)


def refuse_absorption(
    spectrum: Complex[np.ndarray, "n_modes n_pol n_omega"],
    flux: SpatialFlux,
    indices: tuple[Complex[np.ndarray, " n_omega"], Complex[np.ndarray, " n_omega"]],
) -> None:
    r"""Refuse a medium that absorbs the light at the interface (SEP 62 section 4.4).

    An interface uses the real index. With :math:`x=|\operatorname{Im}n|/
    \operatorname{Re}n` and :math:`\theta` the wave's angle in that medium, the error is
    judged by :math:`x/|\cos^2\theta|`, at most the smaller of :math:`8\sqrt{x}` and 1
    for each wave. Averaged over all the incident energy it may be at most 1e-4.

    This departs from SEP 62, which leaves totally reflected waves out. Of a beam that
    is totally reflected only a vanishing tail, or a transform's noise, crosses, and
    rounding would decide whether that is judged; and absorption spoils total reflection
    too, so that a metal of low real index would pass for a perfect mirror. Beyond the
    critical angle :math:`\cos^2\theta` is negative, and its magnitude measures the loss
    alike. At the critical angle itself absorption changes :math:`\cos\theta` by about
    :math:`\sqrt{x}` and not without limit, and the reflected share by up to 8 times
    that between glass and air, hence the cap: without it one column that a grid puts
    exactly there would refuse a beam at any absorption.

    Elsewhere the change of the reflected share is at most about 4 times the weight,
    reached by steep p light that is totally reflected, and far below it for light that
    crosses, except between nearly equal media, where it reaches 20 at the critical
    angle.

    Parameters
    ----------
    spectrum : numpy.ndarray
        The incident internal spectrum, shape ``(n_modes, n_pol, n_omega)``.
    flux : solprop.spatial.SpatialFlux
        The incident plane's measure.
    indices : tuple of numpy.ndarray
        The first and the second medium's index (:func:`interface_index`), each of
        shape ``(n_omega,)``.

    Raises
    ------
    CouplingError
        If the average exceeds 1e-4 in either medium.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.interface import refuse_absorption
    >>> from solprop.grid import EnvelopeGrid, LineGrid
    >>> from solprop.spatial import SpatialFlux, SpatialMedium
    >>> grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    >>> line = LineGrid(1e-3, 8)
    >>> flux = SpatialFlux.resolve(grid, line, SpatialMedium())
    >>> field = np.zeros((8, 1, grid.n_omega), complex)
    >>> field[0, 0, 0] = 1.0
    >>> glass = np.full(grid.n_omega, 1.5 + 1e-3j)
    >>> refuse_absorption(field, flux, (np.ones_like(glass), glass))
    Traceback (most recent call last):
        ...
    solprop.exceptions.CouplingError: the interface's second medium absorbs ...
    """
    if not any(np.any(np.imag(index)) for index in indices):
        return
    grid, space, band = flux.grid, _transverse_grid(flux), _band(flux.grid)
    omega, scale = grid.omega[band], _bin_energy(flux)[band]
    squares = transverse_squares(space)
    energy, shares = 0.0, np.zeros((2, grid.n_omega))
    for columns in flux.chunks():
        density = column_flux(
            spectrum[columns],
            flux.admittance(columns),
            grid.omega,
            space,
            columns=columns,
        )[:, band]
        density = scale * space.spectral_weights[columns, None] * density
        energy += float(np.sum(density))
        for total, index in zip(shares, indices, strict=True):
            real, loss = np.real(index)[band], np.abs(np.imag(index))[band]
            loss = np.broadcast_to(loss / real, density.shape)
            square = np.abs(1.0 - squares[columns, None] / (real * omega / C) ** 2)
            cap = np.minimum(_CRITICAL_CHANGE * np.sqrt(loss), 1.0)
            # The cap also stands for a wave at the critical angle, where square is 0.
            weight = np.divide(loss, square, out=cap.copy(), where=loss < cap * square)
            total[band] += np.sum(weight * density, axis=0)
    if energy == 0:
        return
    for side, index, light in zip(("first", "second"), indices, shares, strict=True):
        average = float(np.sum(light)) / energy
        if average <= LARGEST_LOSS:
            continue
        worst = int(np.argmax(light))
        msg = (
            f"the interface's {side} medium absorbs the light at it: |Im n| / "
            "(Re n |cos^2(theta)|), capped at the critical angle and averaged over the "
            f"incident energy, is {average:.3e}, above {LARGEST_LOSS:g}, most "
            f"of it from the light at {2e9 * np.pi * C / grid.omega[worst]:.4g} nm, "
            "where |Im n| / Re n is "
            f"{abs(index[worst].imag) / index[worst].real:.3e}. Keep the light clear "
            "of that wavelength and of the critical angle, or, to neglect the "
            "absorption, give a medium with a real index"
        )
        if side == "first":
            msg += ", to the plane as well as to the interface"
        raise CouplingError(msg)


def normal_departure(
    spectrum: Complex[np.ndarray, "n_modes n_pol n_omega"],
    fluxes: tuple[SpatialFlux, SpatialFlux],
    factor: Float[np.ndarray, " n_omega"],
    reflectance: Float[np.ndarray, " n_omega"],
) -> tuple[float, float]:
    """Estimate the error of one coefficient for every wave from its energy balance.

    Over the s and the p part of every plane wave, the output flux less ``1 -
    reflectance`` times the input flux, added in magnitude, over the whole input. In
    the sum with signs s and p cancel in a round beam, however steep. This is not the
    coefficient's error itself, the distance from Fresnel's transmitted energies:
    at the angles where the default begins to warn it is within about 25 % of it between
    glass and air, and within about a factor of 2 at a high contrast of index.

    Parameters
    ----------
    spectrum : numpy.ndarray
        The incident internal spectrum, shape ``(n_modes, n_pol, n_omega)``. On a
        radial grid each wave is taken as half s and half p, the azimuthal mean.
    fluxes : tuple of solprop.spatial.SpatialFlux
        The measures of the plane in the first and in the second medium.
    factor : numpy.ndarray
        The coefficient applied to the field, shape ``(n_omega,)``.
    reflectance : numpy.ndarray
        The reflected share of the energy it stands for, shape ``(n_omega,)``.

    Returns
    -------
    departure : float
        The share of the incident energy: infinite where energy comes out of light that
        is evanescent in the first medium and carries none, and 0 where none does.
    evanescent : float
        The part of the departure, 0 to 1, that comes from waves which are evanescent in
        the first medium.

    Examples
    --------
    A p wave at 30 degrees in glass, which leaves at 48.6 degrees into vacuum:

    >>> import numpy as np
    >>> from solprop.constants import C
    >>> from solprop.coupling.interface import normal_departure
    >>> from solprop.grid import EnvelopeGrid, LineGrid
    >>> from solprop.spatial import SpatialFlux, SpatialMedium
    >>> grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    >>> line = LineGrid(5 * np.pi * C / (0.75 * grid.omega[0]), 16)
    >>> fluxes = tuple(
    ...     SpatialFlux.resolve(grid, line, SpatialMedium(n)) for n in (1.5, 1.0))
    >>> field = np.zeros((16, 1, grid.n_omega), complex)
    >>> field[5, 0, 0] = 1.0
    >>> ones = np.ones(grid.n_omega)
    >>> departure, evanescent = normal_departure(
    ...     field, fluxes, 1.2 * ones, 0.04 * ones)
    >>> round(departure, 4), evanescent
    (0.2969, 0.0)
    """
    omega, space = fluxes[0].grid.omega, _transverse_grid(fluxes[0])
    scale = _bin_energy(fluxes[0])
    incident = departure = unborne = 0.0
    for columns in fluxes[0].chunks():
        weight = scale * space.spectral_weights[columns, None]
        parts = polarised_density(spectrum[columns], space, columns=columns)
        before, after = (
            polarised_weights(flux.admittance(columns), omega, space, columns=columns)
            for flux in fluxes
        )
        for part, given, taken in zip(parts, before, after, strict=True):
            content = weight * part
            incident += float(np.sum(content * given))
            error = np.abs(factor**2 * taken - (1.0 - reflectance) * given)
            error = content * error
            departure += float(np.sum(error))
            unborne += float(np.sum(error, where=given == 0))
    if departure == 0:
        return 0.0, 0.0
    share = departure / incident if incident > 0 else math.inf
    return share, unborne / departure


def cross_interface(
    spectrum: Complex[np.ndarray, "n_modes n_pol n_omega"],
    flux: SpatialFlux,
    indices: tuple[Float[np.ndarray, " n_omega"], Float[np.ndarray, " n_omega"]],
    model: FaceModel,
) -> InterfaceCrossing:
    """Carry each plane wave of a Cartesian or line plane through an interface.

    A wave that is evanescent in the second medium is totally reflected and transmits
    nothing. One that is evanescent in the first could tunnel into a denser second
    medium, which no coefficient here describes: above the rounding of the transforms
    that formed the field it is refused, and below it set to zero.

    Parameters
    ----------
    spectrum : numpy.ndarray
        The incident internal spectrum, V/m, shape ``(n_modes, n_pol, n_omega)``.
    flux : solprop.spatial.SpatialFlux
        The incident plane's measure, on a Cartesian or line grid.
    indices : tuple of numpy.ndarray
        The real, positive index of the first and of the second medium, each of shape
        ``(n_omega,)``.
    model : str
        "fresnel" or "reflectionless".

    Returns
    -------
    InterfaceCrossing
        The transmitted spectrum and the energies. A one-component plane, polarised
        along x, gains its second component where a wave off the grid's axes mixes s
        and p by more than rounding.

    Raises
    ------
    CouplingError
        If the plane holds evanescent light above rounding, or if the reflectionless
        model would send more than 1e-4 of the transmitted energy out at a cosine below
        0.1, and that is more than 1e-12 of the incident energy.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.interface import cross_interface
    >>> from solprop.grid import EnvelopeGrid, LineGrid
    >>> from solprop.spatial import SpatialFlux, SpatialMedium
    >>> grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    >>> flux = SpatialFlux.resolve(grid, LineGrid(1e-3, 8), SpatialMedium())
    >>> field = np.zeros((8, 1, grid.n_omega), complex)
    >>> field[0, 0, 0] = 1.0
    >>> one = np.ones(grid.n_omega)
    >>> crossed = cross_interface(field, flux, (one, 1.5 * one), "fresnel")
    >>> round(float(crossed.spectrum[0, 0, 0].real), 12)  # 2 / (1 + 1.5)
    0.8
    """
    grid, space = flux.grid, flux.space
    assert isinstance(space, FreeGrid)  # the element refuses a radial plane
    band = _band(grid)
    result = np.zeros((space.n_columns, 2, grid.n_omega), dtype=np.complex128)
    step = max(1, _TILE_SAMPLES // band.size)

    def _cross_run(tiles: slice) -> list[Float[np.ndarray, "7"]]:
        """Cross a run of tiles, in one thread."""
        sums = []
        for number in range(tiles.start, tiles.stop):
            columns = slice(number * step, (number + 1) * step)
            transverse, parts = _cross_tile(
                spectrum[columns], flux, space, indices, model, columns=columns
            )
            result[columns][..., band] = np.moveaxis(transverse, 2, 1)
            sums.append(parts)
        return sums

    n_bytes = space.n_columns * band.size * _SAMPLE_BYTES
    runs = parallel_rows(math.ceil(space.n_columns / step), n_bytes, _cross_run)
    # Tile by tile in order, so that the threads do not regroup the sums.
    sums = np.add.reduce([parts for run in runs for parts in run])
    content, unborne, incident, reflected, beyond, transmitted, steep = sums.tolist()
    evanescent = unborne / content if content > 0 else 0.0
    grazing = steep / transmitted if transmitted > 0 else 0.0
    # The rounding budget of FreeSpace, for the same transforms.
    _refuse_evanescent(evanescent, 8 * space.n_columns * grid.n_omega * _EPS)
    if model == "reflectionless" and steep > _TRACE * incident:
        _refuse_grazing(grazing)
    if spectrum.shape[1] == 1:
        kept, made = (float(np.sum(np.abs(result[:, i]) ** 2)) for i in (0, 1))
        if made <= _EPS * kept:
            result = result[:, :1]
    return InterfaceCrossing(result, reflected, beyond, evanescent, grazing)


def _cross_tile(
    spectrum: Complex[np.ndarray, "n_columns n_pol n_omega"],
    flux: SpatialFlux,
    space: FreeGrid,
    indices: tuple[Float[np.ndarray, " n_omega"], Float[np.ndarray, " n_omega"]],
    model: FaceModel,
    *,
    columns: slice,
) -> tuple[Complex[np.ndarray, "n_columns n_band 2"], Float[np.ndarray, "7"]]:
    """Cross a tile of columns: the transmitted ``(E_x, E_y)``, and the tile's sums.

    The sums are the content in the reference measure and its evanescent part, then the
    energies incident, reflected, totally reflected, transmitted, and transmitted near
    grazing.
    """
    grid, band = flux.grid, _band(flux.grid)
    omega = grid.omega[band]
    weight = _bin_energy(flux)[band] * space.spectral_weights[columns, None]
    first, second = (index[band] for index in indices)
    # A stored column's physical transverse wave vector is minus its own.
    q_x = -np.tile(space.k_x, space.n_y)[columns]
    q_y = -np.repeat(space.k_y, space.n_x)[columns]
    field = np.zeros((q_x.size, band.size, 2), dtype=np.complex128)
    field[..., : spectrum.shape[1]] = np.moveaxis(spectrum[..., band], 1, 2)
    wave = (omega, q_x[:, None], q_y[:, None])
    incident, _, _ = outside_vectors(first, *wave)
    leaving, eta, _ = outside_vectors(second, *wave)
    arriving, propagating = (
        _real_admittance(index, flux, columns) > 0 for index in indices
    )
    crossing = arriving & propagating
    amplitudes = _equal_flux_pair(field, incident, arriving)
    maps = face_maps(incident, leaving, crossing, model)
    crossed = (maps.entrance @ amplitudes[..., None])[..., 0]
    transverse = (leaving[..., :2, :] @ crossed[..., None])[..., 0]

    # A reflected share is taken of the plane's own flux: near grazing two evaluations
    # of cos(theta) differ by some 1e-10, which would open the ledger.
    given = column_flux(
        spectrum, flux.admittance(columns), grid.omega, space, columns=columns
    )
    given = weight * given[:, band]
    beyond = reflected = float(np.sum(given[arriving & ~crossing]))
    if model == "fresnel":
        backward, _, _ = outside_vectors(first, *wave, direction=-1)
        returned = _power(entrance_reflection(backward, leaving, crossed))
        power = _power(amplitudes)
        share = np.divide(
            returned, power, out=np.zeros_like(power), where=crossing & (power > 0)
        )
        reflected += float(np.sum(share * given))
    content = weight * first * _power(field)
    passed = weight * _power(crossed)
    grazing = np.sum(passed[eta < GRAZING_COSINE * second])
    sums = [np.sum(content), np.sum(content[~arriving]), np.sum(given)]
    return transverse, np.array([*sums, reflected, beyond, np.sum(passed), grazing])


def _power(
    pair: Complex[np.ndarray, "n_columns n_band 2"],
) -> Float[np.ndarray, "n_columns n_band"]:
    """Return the sum of the squares of a pair of components."""
    return np.sum(np.abs(pair) ** 2, axis=-1)


def _equal_flux_pair(
    field: Complex[np.ndarray, "n_columns n_band 2"],
    vectors: Float[np.ndarray, "n_columns n_band 4 2"],
    live: Bool[np.ndarray, "n_columns n_band"],
) -> Complex[np.ndarray, "n_columns n_band 2"]:
    """Return the equal-flux ``(s, p)`` amplitudes of transverse fields; 0 off `live`.

    The electric rows of the unit waves are the transverse field per unit amplitude.
    """
    electric = np.where(live[..., None, None], vectors[..., :2, :], np.eye(2))
    amplitudes = (np.linalg.inv(electric) @ field[..., None])[..., 0]
    return np.where(live[..., None], amplitudes, 0.0)


def _refuse_evanescent(share: float, tolerance: float) -> None:
    """Refuse light in the first medium's evanescent columns above rounding."""
    if share <= tolerance:
        return
    msg = (
        f"the plane puts {share:.3e} of its reference measure into waves that are "
        "evanescent in the interface's first medium. They could tunnel into a denser "
        "second medium, which the oblique models do not describe: remove them first, "
        f"{EVANESCENT_REMEDY}, or widen the beam"
    )
    raise CouplingError(msg)


def _refuse_grazing(share: float) -> None:
    """Refuse a reflectionless crossing with light too close to grazing."""
    if share <= LARGEST_GRAZING:
        return
    msg = (
        f"the reflectionless interface sends {share:.3e} of the transmitted light "
        f"within 5.7 degrees of grazing (cos(theta) < {GRAZING_COSINE:g} in the "
        f"second medium), above {LARGEST_GRAZING:g}: a real interface reflects most "
        'of that light, and this model none of it. Use model="fresnel", which '
        "reflects it"
    )
    raise CouplingError(msg)
