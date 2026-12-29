# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A spatial state's field, energy and account, as every linear element takes them.

The transverse transforms and the node and band layout of a plane; its energy, the exact
axial flux, and its content in the local reference measure ``Re n |E|^2``; the shares
that the elements judge; and :func:`close_report`, which closes an element's ledger.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from jaxtyping import Bool, Complex, Float

from solprop import fourier
from solprop._process import parallel_rows
from solprop.constants import C
from solprop.coupling.flux import (
    CUTOFF_COSINE,
    column_flux,
    per_component_flux,
    polarised_density,
    polarised_weights,
    transverse_squares,
)
from solprop.coupling.position import (
    WRAPPED_SHARE,
    crossing_shares,
    edge_nodes,
    translation_factor,
)
from solprop.coupling.state import (
    ElementReport,
    ScreenCertificate,
    SpatialState,
    SpectralCalibration,
)
from solprop.exceptions import CouplingError
from solprop.grid import FreeGrid, LineGrid, RadialGrid, TimeGrid
from solprop.spatial import SpatialFlux, SpatialMedium

_EPS = float(np.finfo(float).eps)
OCCUPIED = 1e-12
"""Relative content below which a node or column counts as empty in a diagnostic."""


def band_mask(grid: TimeGrid) -> Bool[np.ndarray, " n_omega"]:
    """Return the bins that can carry field: active and at positive frequency."""
    return grid.active_mask & (grid.omega > 0)


def band_index(
    medium: SpatialMedium, grid: TimeGrid
) -> Complex[np.ndarray, " n_omega"]:
    """Return the medium's complex index on the band, zero elsewhere."""
    band = band_mask(grid)
    index = np.zeros(grid.n_omega, dtype=np.complex128)
    index[band] = medium.index(grid.omega[band])
    return index


def same_medium(first: SpatialMedium, second: SpatialMedium, grid: TimeGrid) -> bool:
    """Return whether two media have the same index on the band.

    True for the same object or exactly equal indices on every band bin: no tolerance.
    """
    return first is second or bool(
        np.array_equal(band_index(first, grid), band_index(second, grid))
    )


def to_field(
    space: RadialGrid | FreeGrid, spectrum: Complex[np.ndarray, "n_modes n_pol n_omega"]
) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
    """Synthesise the field samples from a stored transverse spectrum.

    - Returns: field samples in the internal temporal convention, V/m times the temporal
      DFT scaling, at the grid's nodes (x fastest on a Cartesian grid).
    """
    if isinstance(space, RadialGrid):
        return np.moveaxis(space.hankel.inverse(np.moveaxis(spectrum, 0, -1)), -1, 0)
    shape = (space.n_y, space.n_x, *spectrum.shape[1:])
    return np.fft.ifft2(spectrum.reshape(shape), axes=(0, 1)).reshape(spectrum.shape)


def to_spectrum(
    space: RadialGrid | FreeGrid, samples: Complex[np.ndarray, "n_modes n_pol n_omega"]
) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
    """Transform field samples to the stored transverse spectrum.

    - Returns: the raw Hankel or DFT spectrum of the samples, the same shape.
    """
    if isinstance(space, RadialGrid):
        return np.moveaxis(space.hankel.forward(np.moveaxis(samples, 0, -1)), -1, 0)
    shape = (space.n_y, space.n_x, *samples.shape[1:])
    return np.fft.fft2(samples.reshape(shape), axes=(0, 1)).reshape(samples.shape)


def node_positions(space: RadialGrid | FreeGrid) -> tuple[np.ndarray, np.ndarray]:
    """Return the x and y coordinates of the grid's nodes.

    - ``space``: transverse representation; radial nodes lie on the x axis.
    - Returns: ``x`` and ``y`` in m, each shape ``(n_nodes,)``, x fastest.
    """
    if isinstance(space, RadialGrid):
        return np.asarray(space.r), np.zeros(space.n_r)
    return (
        np.tile(space.x, space.n_y),
        np.repeat(space.y, space.n_x),
    )


def node_spacings(space: RadialGrid | FreeGrid) -> dict[str, float]:
    """Return the largest spacing in m between neighbouring nodes along each axis.

    - Returns: x and y, x alone on a line, or the radius.
    """
    if isinstance(space, RadialGrid):
        return {"the radius": float(np.max(np.diff(np.concatenate([[0.0], space.r]))))}
    spacings = {"x": float(space.x[1] - space.x[0])}
    if not isinstance(space, LineGrid):
        spacings["y"] = float(space.y[1] - space.y[0])
    return spacings


def plane_flux(state: SpatialState) -> SpatialFlux:
    """Resolve the axial-flux measure of the state's plane.

    The plane's medium is homogeneous, so the position is immaterial.
    """
    return SpatialFlux.resolve(state.grid, state.space, state.medium, z=0.0)


@dataclass(frozen=True)
class Measured:
    """The physical energy of a plane, in total and per bin.

    Attributes
    ----------
    energy : float
        Total energy in J.
    spectrum : numpy.ndarray
        Energy per bin in J.
    component : float
        Total without the axial field component's share, J: a diagnostic.
    """

    energy: float
    spectrum: Float[np.ndarray, " n_omega"]
    component: float


def measure_energy(
    state: SpatialState,
    flux: SpatialFlux,
    spectrum: Complex[np.ndarray, "n_modes n_pol n_omega"] | None = None,
) -> Measured:
    """Measure the physical energy of a state, its axial field component included.

    - ``spectrum``: another spectrum on the state's plane; the state's own by default.
    - Returns: total and per-bin energy, J, and the total without the axial component.
    """
    grid, space = state.grid, state.space
    spectrum = state.spectrum if spectrum is None else spectrum
    total, component = np.zeros(grid.n_omega), np.zeros(grid.n_omega)
    for columns in flux.chunks():
        samples, admittance = spectrum[columns], flux.admittance(columns)
        density = column_flux(samples, admittance, grid.omega, space, columns=columns)
        parseval = space.spectral_weights[columns, None]
        total += np.sum(parseval * density, axis=0)
        component += np.sum(parseval * per_component_flux(samples, admittance), axis=0)
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    bins = flux.energy_scale * weights * total
    reading = float(np.sum(flux.energy_scale * weights * component))
    return Measured(float(np.sum(bins)), bins, reading)


@dataclass(frozen=True)
class ReferenceContent:
    """A plane's content in the local reference measure, and its defect.

    Attributes
    ----------
    total : float
        The whole content ``U_0``, J.
    evanescent : float
        Content of the columns without flux, J; part of `total` and of `defect`.
    beyond_cutoff : float
        Content of the columns that decay along z, J: `evanescent` without the columns
        at cutoff, whose k_z is zero to rounding.
    defect : float
        The bound on ``|U_0 - U|``, ``U`` the plane's energy, J.
    """

    total: float
    evanescent: float
    beyond_cutoff: float
    defect: float


def less_rounding(squares: Float[np.ndarray, " n"]) -> Float[np.ndarray, " n"]:
    """Return squared transverse wave numbers less the margin of a column at cutoff.

    A column with ``|k_z| <= CUTOFF_COSINE q`` lies at cutoff: which side of ``q = k``
    it falls on is rounding, and with the margin off it is always on the near side.
    """
    return squares * (1 - CUTOFF_COSINE**2)


def reference_content(state: SpatialState, flux: SpatialFlux) -> ReferenceContent:
    r"""Compare the local reference measure :math:`U_0` with the exact flux.

    :math:`U_0` weighs each column with :math:`Y_0=\operatorname{Re}n\,\varepsilon_0c`.
    An s wave's flux is below its content and a p wave's above it. The two differences
    are added in magnitude: their signed sum bounds the energy too, but it cancels to
    second order in the angle on a circular wave or a radial ring, and would certify a
    steep one.
    """
    grid, space = state.grid, state.space
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    index = np.real(band_index(state.medium, grid))
    band = band_mask(grid)
    square = np.zeros(grid.n_omega)
    square[band] = np.real((grid.omega * band_index(state.medium, grid) / C)[band] ** 2)
    squares = less_rounding(transverse_squares(space))[:, None]
    total = evanescent = beyond_cutoff = defect = 0.0
    for columns in flux.chunks():
        scale = flux.energy_scale * weights * space.spectral_weights[columns, None]
        parts = polarised_density(state.spectrum[columns], space, columns=columns)
        measures = polarised_weights(
            flux.admittance(columns), grid.omega, space, columns=columns
        )
        content = scale * index * (parts[0] + parts[1])
        total += float(np.sum(content))
        evanescent += float(np.sum(content[measures[0] <= 0]))
        beyond_cutoff += float(np.sum(content[squares[columns] > square]))
        for part, measure in zip(parts, measures, strict=True):
            defect += float(np.sum(scale * np.abs(measure - index) * part))
    return ReferenceContent(total, evanescent, beyond_cutoff, defect)


def reference_norm(
    space: RadialGrid | FreeGrid,
    grid: TimeGrid,
    index: Float[np.ndarray, " n_omega"],
    spectrum: Complex[np.ndarray, "n_modes n_pol n_omega"],
) -> float:
    """Return the squared reference-measure norm of a spectrum, up to a constant.

    - ``index``: real index per bin, zero off band.
    - Returns: ``sum v_j gamma_k n_k |X_jpk|^2``, in the units of ``|X|^2`` m^-2 s.
    """
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    density = np.sum(np.abs(spectrum) ** 2, axis=1)
    return float(np.sum(space.spectral_weights[:, None] * (weights * index) * density))


def node_content(
    space: RadialGrid | FreeGrid,
    grid: TimeGrid,
    index: Float[np.ndarray, " n_omega"],
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
) -> Float[np.ndarray, " n_modes"]:
    """Return each node's reference-measure content, up to a constant.

    - ``index``: real index per bin, zero off band.
    """
    return _summed_content(space, grid, index, np.sum(np.abs(samples) ** 2, axis=1))


def _summed_content(
    space: RadialGrid | FreeGrid,
    grid: TimeGrid,
    index: Float[np.ndarray, " n_omega"],
    density: Float[np.ndarray, "n_modes n_omega"],
) -> Float[np.ndarray, " n_modes"]:
    """Return :func:`node_content` from ``|E|^2`` per node and bin, overwriting it."""
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    radial = isinstance(space, RadialGrid)
    area = space.radial_weights if radial else space.spatial_weights
    density *= weights * index
    return area * np.sum(density, axis=1)


def edge_share(state: SpatialState) -> float:
    """Return the share of the field in the window's outer band.

    - Returns: Reference-measure share of the field at the edge nodes, in [0, 1]; zero
      for a zero field.
    """
    index = np.real(band_index(state.medium, state.grid))
    space, spectrum = state.space, state.spectrum
    if isinstance(space, RadialGrid):
        content = node_content(space, state.grid, index, to_field(space, spectrum))
    else:
        # The field some bins at a time: the whole of it would be another state.
        n_columns, _, n_omega = spectrum.shape
        density = np.empty((n_columns, n_omega))

        def fill(bins: slice) -> None:
            field = to_field(space, spectrum[:, :, bins])
            density[:, bins] = np.sum(np.abs(field) ** 2, axis=1)

        parallel_rows(n_omega, spectrum.nbytes, fill)
        content = _summed_content(space, state.grid, index, density)
    total = float(np.sum(content))
    if total == 0:
        return 0.0
    return float(np.sum(content[edge_nodes(state.space)])) / total


def occupied_nodes(
    content: Float[np.ndarray, " n_modes"],
) -> Bool[np.ndarray, " n_modes"]:
    """Return the nodes whose content is above the diagnostic floor."""
    peak = float(np.max(content)) if content.size else 0.0
    return content > OCCUPIED * peak if peak > 0 else np.zeros(content.shape, bool)


def round_trip_error(state: SpatialState) -> float:
    r"""Return the relative energy error bound of one synthesis round trip.

    The raw QDHT is only approximately self-inverse; a field that is synthesised
    and transformed back differs by :math:`\delta` in the reference norm, which
    bounds the relative energy discrepancy by :math:`2\delta+\delta^2` (SEP 31
    §4.7). On a Cartesian grid it is rounding.
    """
    index = np.real(band_index(state.medium, state.grid))
    norm = reference_norm(state.space, state.grid, index, state.spectrum)
    if norm == 0:
        return 0.0
    back = to_spectrum(state.space, to_field(state.space, state.spectrum))
    delta = math.sqrt(
        reference_norm(state.space, state.grid, index, back - state.spectrum) / norm
    )
    return 2 * delta + delta * delta


@dataclass(frozen=True)
class ReportExtras:
    """The optional parts of an element report.

    Attributes
    ----------
    certificate : ScreenCertificate or None
        Thin-screen certificate.
    calibration : tuple of SpectralCalibration
        Affine-phase records.
    reconstruction : bool
        Whether the operation is a reconstruction.
    diagnostics : collections.abc.Mapping
        Element-specific numbers.
    notes : tuple of str
        Element-specific statements.
    """

    certificate: ScreenCertificate | None = None
    calibration: tuple[SpectralCalibration, ...] = ()
    reconstruction: bool = False
    diagnostics: Mapping[str, float] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


def close_report(
    element: str,
    measured_in: Measured,
    measured_out: Measured,
    *,
    specified_loss: float = 0.0,
    removed: float = 0.0,
    numerical_error: float = 0.0,
    extras: ReportExtras | None = None,
) -> ElementReport:
    """Close an element's ledger and build its report.

    The diagnostics gain both planes' readings without the axial component.

    - ``specified_loss``: declared loss, J.
    - ``removed``: intentional removal, J.
    - ``numerical_error``: estimated numerical error, J.
    """
    extras = ReportExtras() if extras is None else extras
    approximation = measured_out.energy - measured_in.energy + specified_loss + removed
    return ElementReport(
        element=element,
        position=0,
        energy_in=measured_in.energy,
        energy_out=measured_out.energy,
        specified_loss=specified_loss,
        removed=removed,
        approximation_error=approximation,
        numerical_error=numerical_error,
        spectrum_in=measured_in.spectrum,
        spectrum_out=measured_out.spectrum,
        certificate=extras.certificate,
        calibration=extras.calibration,
        reconstruction=extras.reconstruction,
        diagnostics={
            "component_energy_in": measured_in.component,
            "component_energy_out": measured_out.component,
            **extras.diagnostics,
        },
        notes=extras.notes,
    )


def translated(
    state: SpatialState, shift: tuple[float, float], element: str
) -> tuple[Complex[np.ndarray, "n_modes n_pol n_omega"], float]:
    """Return a Cartesian or line spectrum moved rigidly by `shift` (m), and its wrap.

    The translation is periodic. What passes the window's edge comes back in at the
    other side, where nothing later can tell it from light that belongs there, so more
    than :data:`~solprop.coupling.position.WRAPPED_SHARE` of it is refused.

    - Returns: the internal spectrum, and the share of the field moved past the edge in
      the measure of :func:`edge_share`.
    """
    space = state.space
    assert isinstance(space, FreeGrid)  # both callers settle a radial plane before
    if not any(shift):
        return state.spectrum, 0.0
    index = np.real(band_index(state.medium, state.grid))
    samples = to_field(space, state.spectrum)
    content = node_content(space, state.grid, index, samples)
    wrapped = crossing_shares(content[None], space, np.array([shift]))[2]
    if wrapped > WRAPPED_SHARE:
        msg = (
            f"{element} moves the field by ({shift[0]:.4g}, {shift[1]:.4g}) m in its "
            f"window, which carries {wrapped:.3e} of it past the window's edge, more "
            f"than {WRAPPED_SHARE:g}: it would come back in at the other side. Widen "
            "the window"
        )
        raise CouplingError(msg)
    factor = translation_factor(space, shift)
    return factor[:, None, None] * state.spectrum, wrapped
