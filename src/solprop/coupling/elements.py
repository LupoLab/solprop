# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""Linear optical elements acting on a spatial field between planes (SEP 31 §4.6).

Each element is a frozen record satisfying the :class:`Element` protocol: its
``apply`` takes a :class:`SpatialState` (a radial, Cartesian or line spectrum with its
temporal grid, homogeneous medium and oriented local frame) and returns an
:class:`ElementResult`, the new state with an :class:`ElementReport`. The elements are
:class:`FreeSpace`, :class:`ThinLens`, :class:`Aperture`, :class:`TransmissionMask`,
:class:`Alignment`, :class:`PolarisationTransform`, :class:`Attenuator`,
:class:`Mirror`, :class:`PlanarInterface` and :class:`SpectralTransfer`;
:class:`ScreenCertificate`
is a thin screen's admission record and :class:`SpectralCalibration` says which
affine spectral phase a frequency-only element removes.
:func:`solprop.coupling.transport` carries a
:class:`~solprop.coupling.plane.FieldPlane` through a sequence of them.

The stored spectrum keeps the layout and units of
:meth:`solprop.pulses.SpatialPulse.build`, shape ``(n_modes, n_pol, n_omega)``, in the
internal (FFT) temporal convention: every physical expression here (a propagation
phase :math:`e^{+ik_zL}`, a lens, a mask, a Jones matrix) is written in the optics
convention of ``docs/dev/conventions.md`` section 2 and crosses to the stored spectrum
as its complex conjugate, as :func:`solprop.optics.stored_factor` does; transverse
transforms are not conjugated. Energies are the plane's exact axial Poynting flux
(:func:`solprop.coupling.flux.column_flux`), and every report closes its own ledger
in joules, or in joules per metre of y on a line (:class:`solprop.grid.LineGrid`, SEP 62
section 5.5),
:math:`U_{\rm out} = U_{\rm in} - L_{\rm spec} - U_{\rm removed} + \epsilon`,
where :math:`\epsilon` is the signed change that neither a declared loss nor an
intentional removal explains. Every refusal raises
:class:`solprop.exceptions.CouplingError`. The manual page is
``docs/guide/workflows/coupling.md``, section "Transporting a plane between planes".
"""

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal, Protocol, get_args, runtime_checkable

import numpy as np
from jaxtyping import Bool, Complex, Float
from numpy.typing import ArrayLike
from scipy.special import j0, j1

from solprop import fourier
from solprop._display import engineering
from solprop._process import parallel_rows
from solprop._validation import PACKAGE_FILES
from solprop.constants import C
from solprop.coupling.flux import (
    CUTOFF_COSINE,
    column_flux,
    equal_flux_frame,
    per_component_flux,
    polarised_density,
    polarised_weights,
    transverse_squares,
)
from solprop.coupling.interface import (
    InterfaceModel,
    cross_interface,
    interface_index,
    normal_departure,
    refuse_absorption,
)
from solprop.coupling.moves import share_outside_window
from solprop.coupling.plane import _frozen
from solprop.coupling.position import (
    crossing_shares,
    edge_nodes,
    translation_factor,
)
from solprop.crystal.face import inhomogeneity
from solprop.exceptions import (
    CouplingError,
    ObliqueInterfaceWarning,
    OutputError,
    OutputSpacingWarning,
    OutputWindowWarning,
    SlitWidthWarning,
    WindowDelayWarning,
)
from solprop.grid import FreeGrid, LineGrid, RadialGrid, TimeGrid
from solprop.optics import (
    Chain,
    ChirpedMirror,
    GratingPair,
    Material,
    PrismPair,
    TaylorPhase,
    TransferFunction,
    stored_factor,
)
from solprop.spatial import (
    ApertureShape,
    SpatialFlux,
    SpatialMedium,
    aperture_outline,
    aperture_profile,
)

__all__ = [
    "Alignment",
    "Aperture",
    "Attenuator",
    "Element",
    "ElementReport",
    "ElementResult",
    "FreeSpace",
    "Mirror",
    "PlanarInterface",
    "PolarisationTransform",
    "ScreenCertificate",
    "SpatialState",
    "SpectralCalibration",
    "SpectralTransfer",
    "ThinLens",
    "TransmissionMask",
]

_EPS = float(np.finfo(float).eps)
_CHUNK = 2**20
"""Complex elements of a direct-summation kernel block (16 MiB)."""
_OCCUPIED = 1e-12
"""Relative content below which a node or column counts as empty in a diagnostic."""
_FRAME_TOLERANCE = 1e-12
"""Orthonormality tolerance of a local frame and of a declared direction."""
_DELAY_WRAP = 1e-6
"""Energy share moved out of the time window above which a gap warns."""
_OUTPUT_FOLDED = 1e-4
"""Energy share too steep for an angular output's spacing above which a gap warns."""
_OUTPUT_MISSED = 0.01
"""Energy share that falls outside a Fresnel output above which a gap warns."""
_OBLIQUE_DEPARTURE = 0.01
"""Error of the normal-incidence coefficient, over the input, above which it warns."""
_SLIT_WIDTH = 0.05
"""Relative error of the light a slit passes on its grid above which it warns."""
_SLIT_SAMPLES = 64
"""Samples per node spacing that the light through a soft slit is judged against."""
_SLIT_ROUNDING = 1e-6
"""Share of the node spacing by which a hard slit's edges give way to rounding."""
_WRAPPED = 1e-4
"""Energy share a rigid move may carry past the window's edge, where it wraps."""

_Positions = Float[np.ndarray, " n_nodes"]
_Band = Float[np.ndarray, " n_band"]
_Transmission = Callable[[_Positions, _Positions, _Band], ArrayLike]
"""A field transmission ``T(x, y, omega)`` in the optics convention.

Positions in m, shape ``(n_nodes,)``; positive in-band angular frequencies in rad/s,
shape ``(n_band,)``. The result broadcasts to ``(n_nodes, n_band)``.
"""

_SpectralFunction = Callable[[Float[np.ndarray, " n_band"]], ArrayLike]
"""A function of positive angular frequency in rad/s, shape ``(n_band,)``."""


# --------------------------------------------------------------------- state record


@dataclass(frozen=True, eq=False)
class SpatialState:
    """A spatial field at one plane, with its grids, medium and local frame.

    The plain input of every element; :func:`solprop.coupling.transport` builds it
    from a :class:`~solprop.coupling.plane.FieldPlane` (the internal conjugate of
    the plane's samples, with the plane's axes as the frame's rows). The single
    component of a scalar state (``n_pol = 1``) is polarised along the frame's x
    axis; two components are the optics-convention ``(x, y)`` Jones components
    stored conjugated, as :meth:`solprop.pulses.SpatialPulse.build` stores them.
    An element returns ``state.with_spectrum(...)``, which keeps the frame and the held
    shift; a state built anew has neither.

    Attributes
    ----------
    grid : solprop.grid.TimeGrid
        Temporal grid of the spectrum.
    space : solprop.grid.RadialGrid, solprop.grid.FreeGrid or solprop.grid.LineGrid
        Transverse representation. A line is a field uniform in y, whose energies are
        per metre of y, J/m. A planar grid (slab amplitudes) is refused.
    spectrum : numpy.ndarray
        Internal-convention Hankel/temporal spectrum in V m or Cartesian
        DFT/temporal spectrum in V/m, complex128, shape ``(n_modes, n_pol,
        n_omega)``; exactly zero outside the active band and at nonpositive
        frequency. Stored as a read-only copy.
    medium : solprop.spatial.SpatialMedium
        Homogeneous medium at the plane: every parameter path is constant.
    frame : numpy.ndarray
        Right-handed orthonormal local frame in laboratory coordinates, shape
        ``(3, 3)``: the rows are the transverse x and y axes and the forward
        propagation direction. Default: the identity. Stored as a read-only copy.
    held : tuple of float
        Held shift ``(h_x, h_y)`` along the frame's x and y axes, m
        (:attr:`solprop.coupling.plane.PlaneGeometry.held`): the point ``(x, y)`` of the
        window lies at ``(h_x + x, h_y + y)`` from the path axis. Default ``(0, 0)``.

    Raises
    ------
    CouplingError
        If the representation, the spectrum's shape, finiteness or band, the frame or
        the held shift is invalid, or the medium varies along z.
    """

    grid: TimeGrid
    space: RadialGrid | FreeGrid | LineGrid
    spectrum: Complex[np.ndarray, "n_modes n_pol n_omega"]
    medium: SpatialMedium
    frame: Float[np.ndarray, "3 3"] = field(default_factory=lambda: np.eye(3))
    held: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        """Validate and freeze the representation, the spectrum and the position."""
        space = self.space
        if not isinstance(space, RadialGrid | FreeGrid):  # a LineGrid is a FreeGrid
            msg = (
                "transport takes a radial, Cartesian or line field plane; a planar "
                "grid (slab amplitudes) is not a field plane, got "
                f"{type(space).__name__}"
            )
            raise CouplingError(msg)
        spectrum = np.array(self.spectrum, dtype=np.complex128, copy=True)
        if (
            spectrum.ndim != 3
            or spectrum.shape[0] != space.n_columns
            or spectrum.shape[1] not in (1, 2)
            or spectrum.shape[2] != self.grid.n_omega
            or not np.all(np.isfinite(spectrum))
        ):
            msg = (
                "a spatial state's spectrum must be finite with shape "
                f"({space.n_columns}, 1 or 2, {self.grid.n_omega}), got "
                f"{spectrum.shape}"
            )
            raise CouplingError(msg)
        if np.any(spectrum[:, :, ~_band(self.grid)]):
            msg = (
                "a spatial state is exactly zero outside the active band and at "
                "nonpositive frequency, as a launch or a saved plane is"
            )
            raise CouplingError(msg)
        if not all(path.is_constant for path in self.medium.parameter_paths.values()):
            msg = (
                "transport between planes needs a homogeneous medium; a medium that "
                "varies along z is an ordinary propagation, not a free-space element"
            )
            raise CouplingError(msg)
        frame = _unit_frame(self.frame)
        held = _frozen(self.held, float, "a spatial state's held shift", (2,))
        spectrum.setflags(write=False)
        object.__setattr__(self, "spectrum", spectrum)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "held", (float(held[0]), float(held[1])))

    @property
    def n_pol(self) -> int:  # numpydoc ignore=RT01
        """Number of stored polarisation components.

        One for a scalar state, two for ``(x, y)``.
        """
        return int(self.spectrum.shape[1])

    def with_spectrum(
        self,
        spectrum: Complex[np.ndarray, "n_columns n_components n_omega"],
        *,
        space: RadialGrid | FreeGrid | None = None,
        medium: SpatialMedium | None = None,
        frame: Float[np.ndarray, "3 3"] | None = None,
        held: tuple[float, float] | None = None,
    ) -> "SpatialState":
        """Return a state with a new spectrum and, optionally, new plane data.

        Parameters
        ----------
        spectrum : numpy.ndarray
            New internal spectrum, shape ``(n_columns, n_components, n_omega)``.
        space : solprop.grid.RadialGrid, solprop.grid.FreeGrid or None, optional
            New transverse representation; None keeps this one.
        medium : solprop.spatial.SpatialMedium or None, optional
            New medium; None keeps this one.
        frame : numpy.ndarray or None, optional
            New local frame, shape ``(3, 3)``; None keeps this one.
        held : tuple of float or None, optional
            New held shift along the new frame's axes, m; None keeps this one.

        Returns
        -------
        SpatialState
            The validated new state.
        """
        return SpatialState(
            self.grid,
            self.space if space is None else space,
            spectrum,
            self.medium if medium is None else medium,
            self.frame if frame is None else frame,
            self.held if held is None else held,
        )


def _unit_frame(frame: ArrayLike) -> Float[np.ndarray, "3 3"]:
    """Return a validated, read-only right-handed orthonormal frame.

    - ``frame``: rows x, y and forward direction in laboratory coordinates, shape ``(3,
      3)``.
    - Returns: a read-only float64 copy.
    """
    values = np.array(frame, dtype=np.float64, copy=True)
    if (
        values.shape != (3, 3)
        or not np.all(np.isfinite(values))
        or np.max(np.abs(values @ values.T - np.eye(3))) > _FRAME_TOLERANCE
        or np.linalg.det(values) <= 0
    ):
        msg = (
            "a local frame is a right-handed orthonormal 3x3 array whose rows are "
            "the x, y and forward directions"
        )
        raise CouplingError(msg)
    values.setflags(write=False)
    return values


# --------------------------------------------------------------------- reports


@dataclass(frozen=True, eq=False)
class ScreenCertificate:
    r"""The single-field thin-screen admission record of SEP 31 §4.6.

    A thin screen is exact in the local reference measure
    :math:`U_0=\int Y_0|\tilde{\mathbf E}_\perp|^2\,d\kappa\,d\omega/2` with
    :math:`Y_0=\operatorname{Re}n\,\varepsilon_0c`, which weighs every plane wave
    alike. The energy :math:`U` is the exact axial flux, in which an s wave weighs
    :math:`\cos\theta` of that and a p wave :math:`1/\cos\theta` in a transparent
    medium. The defect (SEP 62 section 4.2)

    .. math::

        d(E)=\tfrac12\int Y_0\left[(1-\cos\theta)|\tilde{\mathbf E}_s|^2
        +\left(\frac1{\cos\theta}-1\right)|\tilde{\mathbf E}_q|^2\right]
        d\kappa\,d\omega,

    with :math:`\tilde{\mathbf E}_q` and :math:`\tilde{\mathbf E}_s` the parts of the
    transverse field along and across the wave's transverse wave vector, bounds
    :math:`|U_0-U|`. An absorbing medium takes its own two weights
    (:func:`solprop.coupling.flux.polarised_weights`), and an evanescent wave, which
    carries no flux, counts whole. The two parts are added in magnitude, since their
    signed sum cancels on a ring. The screen is admitted when
    :math:`[d(E_{\rm in})+d(E_{\rm out})]/U(E_{\rm in})` plus the numerical error is at
    most :math:`\epsilon_m`.

    Attributes
    ----------
    model_error : float
        The required budget :math:`\epsilon_m`, in (0, 1).
    defect_in, defect_out : float
        :math:`d(E)` of the input and output fields, J (reference measure).
    reference_energy : float
        :math:`U(E_{\rm in})`, the input plane's energy, J.
    numerical_error : float
        Relative numerical and domain error added to the ratio: the transform
        round trip's energy discrepancy bound :math:`2\delta+\delta^2` plus the
        field's share at the window's edge on input and output.
    ratio : float
        The admitted quantity, at most `model_error`; zero for a zero input.
    exact_zero : bool
        True when the input is exactly zero, the exact separate case.
    scope : str
        Always ``"single field"``: the certificate applies only to this field,
        not to a reusable map over a subspace.
    """

    model_error: float
    defect_in: float
    defect_out: float
    reference_energy: float
    numerical_error: float
    ratio: float
    exact_zero: bool
    scope: str = "single field"


@dataclass(frozen=True)
class SpectralCalibration:
    """Which affine spectral phase a frequency-only element removes or keeps.

    A plane's reference record (SEP 31 §4.5) accumulates the carrier phase and the
    delay of its path; an element that removes them from its own response leaves
    them unknown to that record unless the removal is recorded.

    Attributes
    ----------
    removes_phase : bool or None
        True if the element drops its constant phase at the reference frequency,
        False if it keeps it, None if unknown.
    removes_delay : bool or None
        True if the element drops its group delay at the reference frequency,
        False if it keeps it, None if unknown.
    reference_wavelength : float or None
        Vacuum wavelength in m at which the removal is referenced, or None.
    note : str
        How the record was obtained.

    Examples
    --------
    >>> from solprop.coupling.elements import SpectralCalibration
    >>> SpectralCalibration(True, True, 800e-9, "measured compressor").removes_delay
    True
    """

    removes_phase: bool | None
    removes_delay: bool | None
    reference_wavelength: float | None
    note: str = ""


@dataclass(frozen=True, eq=False)
class ElementReport:
    """The accounting of one element's application (SEP 31 §4.7).

    Energies are the exact axial Poynting flux in the plane's medium, the axial field
    included (SEP 62 section 4.2), on the whole represented plane, in J, or in J/m, per
    metre of y, on a line (:class:`solprop.grid.LineGrid`). They satisfy ``energy_out =
    energy_in - specified_loss - removed + approximation_error`` exactly.

    Attributes
    ----------
    element : str
        A short description of the element.
    position : int
        Index of the element in a transport sequence; 0 when applied alone.
    energy_in, energy_out : float
        Energy crossing the input and output planes, J.
    specified_loss : float
        Loss the element declares: material absorption, reflection, a mask's
        local loss :math:`L_0` or a transfer function's attenuation, J.
    removed : float
        Energy that leaves the represented plane otherwise: an explicit angular band
        limit, the light that falls outside a Fresnel output plane, or the bins a
        transfer function sets to exactly zero, J.
    approximation_error : float
        Signed remainder of the ledger, J: the thin-screen axial-flux defect,
        obliquity at an interface, truncation by an angular output's window,
        resampling, or rounding for an exact element. Never absorption.
    numerical_error : float
        Estimated numerical energy error of the representation, J.
    spectrum_in, spectrum_out : numpy.ndarray
        Energy per temporal bin at the input and output planes, J, shape
        ``(n_omega,)``; each sums to its energy.
    certificate : ScreenCertificate or None
        The thin-screen certificate of a lens, mask, aperture or tilt.
    calibration : tuple of SpectralCalibration
        One record per frequency-only factor; empty for a spatial element.
    reconstruction : bool
        True for an operation that is not a passive physical element: a negative
        length, an inverse phase or a backward propagation.
    diagnostics : collections.abc.Mapping
        ``component_energy_in`` and ``component_energy_out``, the plane energies without
        the axial field component's share (SEP 34's measure,
        :meth:`solprop.coupling.plane.FieldPlane.component_energy`), in the same unit,
        and element-specific numbers (sampling and wrap shares, bounds). An element
        with a length of its own gives the distance its output plane lies ahead of its
        input plane, m, as ``axial_advance``, by which
        :func:`~solprop.coupling.transport` moves the plane on. Read-only.
    notes : tuple of str
        Element-specific statements, such as the factors of a chain.
    """

    element: str
    position: int
    energy_in: float
    energy_out: float
    specified_loss: float
    removed: float
    approximation_error: float
    numerical_error: float
    spectrum_in: Float[np.ndarray, " n_omega_in"]
    spectrum_out: Float[np.ndarray, " n_omega_out"]
    certificate: ScreenCertificate | None = None
    calibration: tuple[SpectralCalibration, ...] = ()
    reconstruction: bool = False
    diagnostics: Mapping[str, float] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Freeze the arrays and the diagnostics."""
        for name in ("spectrum_in", "spectrum_out"):
            values = np.array(getattr(self, name), dtype=np.float64, copy=True)
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        frozen = MappingProxyType(dict(self.diagnostics))
        object.__setattr__(self, "diagnostics", frozen)


@dataclass(frozen=True, eq=False)
class ElementResult:
    """The state after an element and the report of its application.

    Attributes
    ----------
    state : SpatialState
        The field at the element's output plane.
    report : ElementReport
        Its accounting.
    """

    state: SpatialState
    report: ElementReport


@runtime_checkable
class Element(Protocol):
    """A linear element between two planes."""

    def apply(self, state: SpatialState) -> ElementResult:
        """Apply the element to a field plane.

        Parameters
        ----------
        state : SpatialState
            The field at the element's input plane.

        Returns
        -------
        ElementResult
            The output plane and the report.
        """
        ...


# --------------------------------------------------------------------- shared numerics


def _band(grid: TimeGrid) -> Bool[np.ndarray, " n_omega"]:
    """Return the bins that can carry field: active and at positive frequency."""
    return grid.active_mask & (grid.omega > 0)


def _index(medium: SpatialMedium, grid: TimeGrid) -> Complex[np.ndarray, " n_omega"]:
    """Return the medium's complex index on the band, zero elsewhere."""
    band = _band(grid)
    index = np.zeros(grid.n_omega, dtype=np.complex128)
    index[band] = medium.index(grid.omega[band])
    return index


def _same_medium(first: SpatialMedium, second: SpatialMedium, grid: TimeGrid) -> bool:
    """Return whether two media have the same index on the band.

    True for the same object or exactly equal indices on every band bin: no tolerance.
    """
    return first is second or bool(
        np.array_equal(_index(first, grid), _index(second, grid))
    )


def _to_field(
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


def _to_spectrum(
    space: RadialGrid | FreeGrid, samples: Complex[np.ndarray, "n_modes n_pol n_omega"]
) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
    """Transform field samples to the stored transverse spectrum.

    - Returns: the raw Hankel or DFT spectrum of the samples, the same shape.
    """
    if isinstance(space, RadialGrid):
        return np.moveaxis(space.hankel.forward(np.moveaxis(samples, 0, -1)), -1, 0)
    shape = (space.n_y, space.n_x, *samples.shape[1:])
    return np.fft.fft2(samples.reshape(shape), axes=(0, 1)).reshape(samples.shape)


def _nodes(space: RadialGrid | FreeGrid) -> tuple[np.ndarray, np.ndarray]:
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


def _flux(state: SpatialState) -> SpatialFlux:
    """Resolve the axial-flux measure of the state's plane.

    The plane's medium is homogeneous, so the position is immaterial.
    """
    return SpatialFlux.resolve(state.grid, state.space, state.medium, z=0.0)


@dataclass(frozen=True)
class _Measured:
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


def _measure(
    state: SpatialState,
    flux: SpatialFlux,
    spectrum: Complex[np.ndarray, "n_modes n_pol n_omega"] | None = None,
) -> _Measured:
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
    return _Measured(float(np.sum(bins)), bins, reading)


@dataclass(frozen=True)
class _Reference:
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


def _less_rounding(squares: Float[np.ndarray, " n"]) -> Float[np.ndarray, " n"]:
    """Return squared transverse wave numbers less the margin of a column at cutoff.

    A column with ``|k_z| <= CUTOFF_COSINE q`` lies at cutoff: which side of ``q = k``
    it falls on is rounding, and with the margin off it is always on the near side.
    """
    return squares * (1 - CUTOFF_COSINE**2)


def _reference_content(state: SpatialState, flux: SpatialFlux) -> _Reference:
    r"""Compare the local reference measure :math:`U_0` with the exact flux.

    :math:`U_0` weighs each column with :math:`Y_0=\operatorname{Re}n\,\varepsilon_0c`.
    An s wave's flux is below its content and a p wave's above it. The two differences
    are added in magnitude: their signed sum bounds the energy too, but it cancels to
    second order in the angle on a circular wave or a radial ring, and would certify a
    steep one.
    """
    grid, space = state.grid, state.space
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    index = np.real(_index(state.medium, grid))
    band = _band(grid)
    square = np.zeros(grid.n_omega)
    square[band] = np.real((grid.omega * _index(state.medium, grid) / C)[band] ** 2)
    squares = _less_rounding(transverse_squares(space))[:, None]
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
    return _Reference(total, evanescent, beyond_cutoff, defect)


def _reference_norm(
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


def _node_content(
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
    """Return :func:`_node_content` from ``|E|^2`` per node and bin, overwriting it."""
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    radial = isinstance(space, RadialGrid)
    area = space.radial_weights if radial else space.spatial_weights
    density *= weights * index
    return area * np.sum(density, axis=1)


def _edge_share(state: SpatialState) -> float:
    """Return the share of the field in the window's outer band.

    - Returns: Reference-measure share of the field at the edge nodes, in [0, 1]; zero
      for a zero field.
    """
    index = np.real(_index(state.medium, state.grid))
    space, spectrum = state.space, state.spectrum
    if isinstance(space, RadialGrid):
        content = _node_content(space, state.grid, index, _to_field(space, spectrum))
    else:
        # The field some bins at a time: the whole of it would be another state.
        n_columns, _, n_omega = spectrum.shape
        density = np.empty((n_columns, n_omega))

        def fill(bins: slice) -> None:
            field = _to_field(space, spectrum[:, :, bins])
            density[:, bins] = np.sum(np.abs(field) ** 2, axis=1)

        parallel_rows(n_omega, spectrum.nbytes, fill)
        content = _summed_content(space, state.grid, index, density)
    total = float(np.sum(content))
    if total == 0:
        return 0.0
    return float(np.sum(content[edge_nodes(state.space)])) / total


def _round_trip_error(state: SpatialState) -> float:
    r"""Return the relative energy error bound of one synthesis round trip.

    The raw QDHT is only approximately self-inverse; a field that is synthesised
    and transformed back differs by :math:`\delta` in the reference norm, which
    bounds the relative energy discrepancy by :math:`2\delta+\delta^2` (SEP 31
    §4.7). On a Cartesian grid it is rounding.
    """
    index = np.real(_index(state.medium, state.grid))
    norm = _reference_norm(state.space, state.grid, index, state.spectrum)
    if norm == 0:
        return 0.0
    back = _to_spectrum(state.space, _to_field(state.space, state.spectrum))
    delta = math.sqrt(
        _reference_norm(state.space, state.grid, index, back - state.spectrum) / norm
    )
    return 2 * delta + delta * delta


@dataclass(frozen=True)
class _Extras:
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


def _report(
    element: str,
    measured_in: _Measured,
    measured_out: _Measured,
    *,
    specified_loss: float = 0.0,
    removed: float = 0.0,
    numerical_error: float = 0.0,
    extras: _Extras | None = None,
) -> ElementReport:
    """Close an element's ledger and build its report.

    The diagnostics gain both planes' readings without the axial component.

    - ``specified_loss``: declared loss, J.
    - ``removed``: intentional removal, J.
    - ``numerical_error``: estimated numerical error, J.
    """
    extras = _Extras() if extras is None else extras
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


def _spectral_values(
    values: float | complex | _SpectralFunction,
    omega: Float[np.ndarray, " n_band"],
    name: str,
) -> Complex[np.ndarray, " n_band"]:
    """Evaluate a constant or a function of frequency on the band.

    - ``values``: a constant, or a function of positive angular frequency.
    - ``omega``: band frequencies in rad/s, shape ``(n_band,)``.
    """
    result = values(omega) if callable(values) else values
    array = np.asarray(result, dtype=np.complex128)
    try:
        array = np.broadcast_to(array, omega.shape)
    except ValueError as error:
        msg = (
            f"{name} is one value or one per band frequency, shape {omega.shape}, got "
            f"shape {array.shape}"
        )
        raise CouplingError(msg) from error
    if not np.all(np.isfinite(array)):
        msg = f"{name} must be finite on every band frequency"
        raise CouplingError(msg)
    return np.array(array)


def _check_model_error(model_error: float) -> None:
    """Refuse a model-error budget outside (0, 1)."""
    if not (math.isfinite(model_error) and 0 < model_error < 1):
        msg = f"model_error is a required budget in (0, 1), got {model_error!r}"
        raise CouplingError(msg)


def _translated(
    state: SpatialState, shift: tuple[float, float], element: str
) -> tuple[Complex[np.ndarray, "n_modes n_pol n_omega"], float]:
    """Return a Cartesian or line spectrum moved rigidly by `shift` (m), and its wrap.

    The translation is periodic. What passes the window's edge comes back in at the
    other side, where nothing later can tell it from light that belongs there, so more
    than `_WRAPPED` of it is refused.

    - Returns: the internal spectrum, and the share of the field moved past the edge in
      the measure of :func:`_edge_share`.
    """
    space = state.space
    assert isinstance(space, FreeGrid)  # both callers settle a radial plane before
    if not any(shift):
        return state.spectrum, 0.0
    index = np.real(_index(state.medium, state.grid))
    samples = _to_field(space, state.spectrum)
    content = _node_content(space, state.grid, index, samples)
    wrapped = crossing_shares(content[None], space, np.array([shift]))[2]
    if wrapped > _WRAPPED:
        msg = (
            f"{element} moves the field by ({shift[0]:.4g}, {shift[1]:.4g}) m in its "
            f"window, which carries {wrapped:.3e} of it past the window's edge, more "
            f"than {_WRAPPED:g}: it would come back in at the other side. Widen the "
            "window"
        )
        raise CouplingError(msg)
    factor = translation_factor(space, shift)
    return factor[:, None, None] * state.spectrum, wrapped


# --------------------------------------------------------------------- thin screens


def _window_centre(
    state: SpatialState, centre: tuple[float, float] | None, element: str
) -> tuple[float, float]:
    """Return the point of the window an element's centre lies at, m.

    The centre counts from the path axis, which lies at minus the held shift (SEP 62
    section 4.8). None is the axis. A line, uniform in y, has no held shift in y.

    - ``element``: the element's name in a refusal, such as ``"aperture"``.
    """
    x, y = (0.0, 0.0) if centre is None else centre
    if not (math.isfinite(x) and math.isfinite(y)):
        msg = f"the {element}'s centre must be finite, got {centre} m"
        raise CouplingError(msg)
    if isinstance(state.space, RadialGrid):
        if x or y:
            msg = (
                f"an off-axis {element} breaks cylindrical symmetry: use a Cartesian "
                "FreeGrid"
            )
            raise CouplingError(msg)
        if any(state.held):
            msg = (
                f"the radial plane holds a shift of {state.held} m, so the {element} "
                "is off the beam's centre and breaks cylindrical symmetry: use a "
                "Cartesian FreeGrid"
            )
            raise CouplingError(msg)
        return 0.0, 0.0
    if isinstance(state.space, LineGrid):
        if y:
            msg = (
                f"a line plane (LineGrid) is uniform in y, so the {element}'s centre "
                f"has y = 0, got {y:g} m: use a Cartesian FreeGrid"
            )
            raise CouplingError(msg)
        return x - state.held[0], 0.0
    return x - state.held[0], y - state.held[1]


def _occupied(content: Float[np.ndarray, " n_modes"]) -> Bool[np.ndarray, " n_modes"]:
    """Return the nodes whose content is above the diagnostic floor."""
    peak = float(np.max(content)) if content.size else 0.0
    return content > _OCCUPIED * peak if peak > 0 else np.zeros(content.shape, bool)


def _phase_steps(
    space: RadialGrid | FreeGrid,
    transmission: Complex[np.ndarray, "n_modes n_band"],
    occupied: Bool[np.ndarray, " n_modes"],
) -> list[float]:
    """Return a screen's largest phase change between occupied neighbours, per axis.

    A step of pi or more samples the screen's phase below its Nyquist rate: the
    spatial frequencies it generates alias onto the grid.

    - ``transmission``: Optics-convention transmission at the nodes, shape ``(n_modes,
      n_band)``.
    - Returns: the largest step in rad over neighbours that are both occupied and both
      transmitting, along each axis of :func:`_spacings`; zero if there are none.
    """
    pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if isinstance(space, RadialGrid):
        pairs.append(
            (transmission[1:], transmission[:-1], occupied[1:] & occupied[:-1])
        )
    else:
        values = transmission.reshape(space.n_y, space.n_x, -1)
        mask = occupied.reshape(space.n_y, space.n_x)
        pairs.append((values[:, 1:], values[:, :-1], mask[:, 1:] & mask[:, :-1]))
        pairs.append((values[1:], values[:-1], mask[1:] & mask[:-1]))
    steps = []
    for later, earlier, both in pairs[: len(_spacings(space))]:
        ratio = later * np.conj(earlier)
        valid = both[..., None] & (np.abs(ratio) > 0)
        steps.append(float(np.max(np.abs(np.angle(ratio[valid])), initial=0.0)))
    return steps


def _apply_screen(
    state: SpatialState,
    transmission: Complex[np.ndarray, "n_modes n_band"],
    *,
    element: str,
    model_error: float,
    phase_only: bool,
    gradient: Sequence[Float[np.ndarray, "n_modes n_band"]] | None = None,
    notes: tuple[str, ...] = (),
) -> ElementResult:
    """Apply a thin local screen and certify it against its budget.

    - ``transmission``: Optics-convention field transmission at the nodes on the band
      bins, shape ``(n_modes, n_band)``.
    - ``model_error``: the required budget in (0, 1).
    - ``phase_only``: the screen is declared unit-modulus, so its local loss is zero.
    - ``gradient``: the magnitudes of the x and y components of the screen's analytic
      phase gradient in rad/m at the nodes, each of shape ``(n_modes, n_band)``, when
      it is known; along the radius the first counts. Sampled phases wrap, so only an
      analytic gradient detects a step beyond pi.
    """
    _check_model_error(model_error)
    if not np.all(np.isfinite(transmission)):
        msg = f"{element}: the transmission must be finite"
        raise CouplingError(msg)
    if np.max(np.abs(transmission), initial=0.0) > 1 + 8 * _EPS:
        msg = (
            f"{element}: a passive screen has |T| <= 1; a gain screen is not "
            "a linear passive element"
        )
        raise CouplingError(msg)
    band = _band(state.grid)
    index = np.real(_index(state.medium, state.grid))
    samples = _to_field(state.space, state.spectrum)
    occupied = _occupied(_node_content(state.space, state.grid, index, samples))
    axes = _spacings(state.space)
    steps = _phase_steps(state.space, transmission, occupied)
    if gradient is not None and np.any(occupied):
        # Each component against its own spacing: a line has no y, whose slope is zero.
        steps = [
            max(sampled, float(np.max(slope[occupied])) * spacing)
            for sampled, slope, spacing in zip(
                steps, gradient, axes.values(), strict=False
            )
        ]
    step, axis = max(zip(steps, axes, strict=True))
    if step >= math.pi:
        msg = (
            f"{element}: the screen's phase changes by {step:.3g} rad between "
            f"neighbouring nodes along {axis} where the field is, beyond the grid's "
            f"Nyquist rate; refine the transverse grid along {axis}"
        )
        raise CouplingError(msg)
    factor = np.ones((state.space.n_columns, state.grid.n_omega), dtype=np.complex128)
    factor[:, band] = fourier.to_internal(transmission)
    after = state.with_spectrum(_to_spectrum(state.space, factor[:, None, :] * samples))
    flux = _flux(state)
    measured_in = _measure(state, flux)
    measured_out = _measure(after, flux)
    # Numerical and domain error: the synthesis round trip, plus the field at the
    # window's edge before and after, which the representation may wrap or clip.
    numerical = _round_trip_error(state) + _edge_share(state) + _edge_share(after)
    content_in, content_out = (
        _reference_content(plane, flux) for plane in (state, after)
    )
    certificate = _screen_certificate(
        content_in,
        content_out,
        measured_in.energy,
        model_error=model_error,
        numerical=numerical,
    )
    local_loss = 0.0 if phase_only else content_in.total - content_out.total
    report = _report(
        element,
        measured_in,
        measured_out,
        specified_loss=local_loss,
        numerical_error=numerical * measured_in.energy,
        extras=_Extras(
            certificate=certificate, diagnostics={"phase_step": step}, notes=notes
        ),
    )
    return ElementResult(after, report)


def _screen_certificate(
    before: _Reference,
    after: _Reference,
    energy: float,
    *,
    model_error: float,
    numerical: float,
) -> ScreenCertificate:
    """Admit or refuse a screen by the defects of its input and output.

    - ``energy``: the input plane's energy, J.
    - ``model_error``: the budget in (0, 1).
    """
    if before.total == 0:
        return ScreenCertificate(model_error, 0.0, 0.0, 0.0, 0.0, 0.0, True)
    if energy <= 0:
        msg = "a thin screen's input carries no forward flux to certify against"
        raise CouplingError(msg)
    ratio = (before.defect + after.defect) / energy + numerical
    if ratio > model_error:
        msg = (
            f"the thin-screen defect is {ratio:.3e} of the input energy, beyond "
            f"model_error={model_error:g}: the field before or after the screen holds "
            "waves too steep for a thin screen, or the transform is not resolved; "
            "relax the budget only if a larger axial-flux error is acceptable"
        )
        raise CouplingError(msg)
    return ScreenCertificate(
        model_error, before.defect, after.defect, energy, numerical, ratio, False
    )


def _evaluate_transmission(
    transmission: _Transmission,
    x: Float[np.ndarray, " n_nodes"],
    y: Float[np.ndarray, " n_nodes"],
    omega: Float[np.ndarray, " n_band"],
    element: str,
) -> Complex[np.ndarray, "n_nodes n_band"]:
    """Evaluate a transmission callable and check its shape.

    - ``transmission``: ``T(x, y, omega)`` in the optics convention.
    - ``x``, ``y``: node positions in m, shape ``(n_nodes,)``.
    - ``omega``: band frequencies in rad/s, shape ``(n_band,)``.
    """
    values = np.asarray(transmission(x, y, omega), dtype=np.complex128)
    try:
        return np.array(np.broadcast_to(values, (x.size, omega.size)))
    except ValueError as error:
        msg = (
            f"{element}: the transmission must broadcast to (n_nodes, n_band) = "
            f"({x.size}, {omega.size}), got {values.shape}"
        )
        raise CouplingError(msg) from error


def _symmetric_transmission(
    transmission: _Transmission,
    space: RadialGrid,
    omega: Float[np.ndarray, " n_band"],
    element: str,
) -> Complex[np.ndarray, "n_nodes n_band"]:
    """Evaluate a transmission on a radial grid, refusing an asymmetric one.

    The order-zero Hankel representation holds a cylindrically symmetric field; a
    screen that depends on the azimuth would break it silently.

    - ``omega``: band frequencies in rad/s.
    """
    radius = np.asarray(space.r)
    reference = _evaluate_transmission(
        transmission, radius, np.zeros_like(radius), omega, element
    )
    for angle in (0.7, 1.9, 3.3, 4.6):
        rotated = _evaluate_transmission(
            transmission,
            radius * math.cos(angle),
            radius * math.sin(angle),
            omega,
            element,
        )
        if np.max(np.abs(rotated - reference)) > 64 * _EPS * max(
            1.0, float(np.max(np.abs(reference)))
        ):
            msg = (
                f"{element} depends on the azimuth, and a radial grid holds only "
                "cylindrically symmetric fields: use a Cartesian FreeGrid"
            )
            raise CouplingError(msg)
    return reference


@dataclass(frozen=True, eq=False)
class ThinLens:
    r"""A thin paraxial lens, the phase screen :math:`e^{-ik(\omega)r^2/(2f(\omega))}`.

    :math:`k=\operatorname{Re}n\,\omega/c` is the wave number of the plane's
    medium and :math:`r` the distance from the lens's centre. With `axis` the lens is
    cylindrical and focuses **along** that axis: ``axis="x"`` is the screen
    :math:`e^{-ik(\omega)x^2/(2f(\omega))}`, whose cylinder lies along y and which
    leaves y alone, and ``axis="y"`` is :math:`e^{-ik(\omega)y^2/(2f(\omega))}`. A line
    (:class:`solprop.grid.LineGrid`) has :math:`r=|x|`, so its lens is the x one. The
    screen is certified per field against `model_error` (:class:`ScreenCertificate`).

    Attributes
    ----------
    focal_length : float or callable
        Focal length in m, finite and nonzero (negative diverges), or a function of
        positive angular frequency in rad/s returning it per band bin.
    model_error : float
        Required thin-screen budget in (0, 1).
    axis : {'x', 'y'} or None
        The transverse axis a cylindrical lens focuses along; None, the default, is a
        spherical lens on a radial or Cartesian grid and the x lens on a line. A radial
        grid takes None alone, and a line None or ``'x'``.
    centre : tuple of float or None
        The lens's centre ``(x, y)`` in m, in the plane's own axes from its path axis,
        wherever the plane holds its beam (:attr:`SpatialState.held`); a cylindrical
        lens uses the part along its `axis`. None, the default, is the path axis. A
        radial grid needs the axis, and a line y = 0.
    warn_offset : bool
        Whether :func:`solprop.coupling.transport` warns
        (:class:`~solprop.exceptions.OffAxisWarning`) when a lens without a stated
        centre meets a beam off the path axis. Default True.

    Examples
    --------
    >>> from solprop.coupling.elements import ThinLens
    >>> ThinLens(0.5, model_error=1e-3).focal_length
    0.5
    >>> ThinLens(0.5, model_error=1e-3, axis="x").axis
    'x'
    """

    focal_length: float | _SpectralFunction
    model_error: float
    axis: Literal["x", "y"] | None = None
    centre: tuple[float, float] | None = None
    warn_offset: bool = True

    def apply(self, state: SpatialState) -> ElementResult:
        """Apply the lens screen.

        Parameters
        ----------
        state : SpatialState
            The input plane.

        Returns
        -------
        ElementResult
            The output plane and its certified report.

        Raises
        ------
        CouplingError
            If a focal length is zero or not finite, the grid does not take the
            lens's axis or centre, or a radial plane holds a shift.
        """
        self._check_axis(state.space)
        at = _window_centre(state, self.centre, "lens")
        band = _band(state.grid)
        omega = state.grid.omega[band]
        focal = np.real(_spectral_values(self.focal_length, omega, "focal_length"))
        if np.any(focal == 0):
            msg = "a thin lens needs a nonzero focal length on every band bin"
            raise CouplingError(msg)
        wavenumber = np.real(_index(state.medium, state.grid))[band] * omega / C
        x, y = _nodes(state.space)
        x = (x - at[0]) * (self.axis != "y")
        y = (y - at[1]) * (self.axis != "x")
        square = x * x + y * y
        curvature = wavenumber / (2 * focal)
        transmission = np.exp(-1j * square[:, None] * curvature[None, :])
        slope = np.abs(2 * curvature)
        gradient = [np.outer(np.abs(x), slope), np.outer(np.abs(y), slope)]
        return _apply_screen(
            state,
            transmission,
            element=self._label(),
            model_error=self.model_error,
            phase_only=True,
            gradient=gradient,
        )

    def _label(self) -> str:
        """Return the lens's name in reports and warnings."""
        focus = (
            f"f={self.focal_length:g} m"
            if isinstance(self.focal_length, float | int)
            else "chromatic f"
        )
        along = "" if self.axis is None else f", axis={self.axis}"
        return f"ThinLens({focus}{along})"

    def _check_axis(self, space: RadialGrid | FreeGrid) -> None:
        """Refuse an axis that is unknown, or that the grid does not have."""
        if self.axis not in ("x", "y", None):
            msg = f"a thin lens's axis is 'x', 'y' or None, got {self.axis!r}"
            raise CouplingError(msg)
        if isinstance(space, RadialGrid) and self.axis is not None:
            msg = (
                "a cylindrical lens breaks cylindrical symmetry: use axis=None, the "
                "spherical lens, or a Cartesian FreeGrid"
            )
            raise CouplingError(msg)
        if isinstance(space, LineGrid) and self.axis == "y":
            msg = (
                "a line plane (LineGrid) is uniform in y, which a lens focusing along "
                "y would end: use axis='x', or a Cartesian FreeGrid"
            )
            raise CouplingError(msg)


@dataclass(frozen=True, eq=False)
class Aperture:
    """An aperture built on the SEP 23 edge profile, with its weighting declared.

    :func:`solprop.spatial.aperture_profile` gives the edge profile ``W``. Its
    meaning is fixed by `weighting`, exactly as for the in-run aperture statistics
    of :class:`solprop.stats.ApertureSet`: ``'amplitude'`` (the default) takes
    ``W`` as the **field** transmission, so the power goes as ``W**2``;
    ``'quadrature'`` takes ``W`` as a **power** weight, applied to the field as
    ``sqrt(W)``. SEP 31 §4.6's intensity-defined aperture is the ``'quadrature'``
    case. A hard aperture (``W`` zero or one) is the same either way.

    `shape` asks for the other outlines of the statistics' seam,
    :class:`solprop.spatial.ApertureOutline`, with the same conventions: an ellipse is a
    scaled circle, a rectangle the product of two straight edges, and a half-plane
    keeps ``x >= X`` or ``x < X`` of the centre ``X``, half-open. As here the profile
    is evaluated at the half-width given, a quadrature ellipse carries no correction of
    its half-width, as a circle carries none.

    ``shape="slit"`` is a slit along y of full width ``D_x``, on a Cartesian or line
    grid: the edge profile of the distance in x from the centre. A line
    (:class:`solprop.grid.LineGrid`) takes it and the half-planes in x, and refuses the
    shapes with an edge in y. A hard slit keeps the nodes with
    ``X - D_x/2 <= x < X + D_x/2``, half-open as the half-planes are, so what it passes
    is the light of its realised width, the nodes kept times the spacing. The report
    gives that as ``realised_width`` (m) in its diagnostics, and
    :class:`~solprop.exceptions.SlitWidthWarning` says where it is more than 5 % off
    `extent`, unless the slit keeps every node and clips nothing. A soft slit has no
    such number. It warns alike where the light that its nodes pass, of an even
    illumination, is more than 5 % off its profile's own: a slit at least two spacings
    wide, with an edge of about one, is resolved wherever its centre is. A slit that
    keeps no node, hard or soft, is refused.

    Attributes
    ----------
    radius : float
        Half-width of the profile in m, finite and positive for a circle; zero for any
        other shape, whose measure is `extent`.
    model_error : float
        Required thin-screen budget in (0, 1).
    edge : float
        Edge width in m for ``tanh`` and ``rcos``, order for ``supergauss``,
        unused for ``hard``. Default 0.
    kind : {'hard', 'tanh', 'rcos', 'supergauss'}
        Edge profile. Default ``'hard'``.
    centre : tuple of float or None
        Centre ``(x, y)`` in m, in the plane's own axes from its path axis, wherever
        the plane holds its beam (:attr:`SpatialState.held`). None, the default, is the
        path axis; a radial grid needs it. A half-plane's edge is at the coordinate it
        names, and the other must be zero, as must a slit's y.
    weighting : {'amplitude', 'quadrature'}
        ``'amplitude'`` applies ``W`` to the field, ``'quadrature'`` applies
        ``sqrt(W)``. Default ``'amplitude'``.
    shape : str or None
        One of :data:`solprop.spatial.APERTURE_SHAPES`, or ``"slit"``; ``None`` (the
        default) is ``circle``, and ``"circle"`` is stored as ``None``, so the two
        record alike.
    extent : tuple of float, float or None
        The full widths ``(D_x, D_y)`` of an ellipse or a rectangle in m, or the one
        full width ``D_x`` of a slit, positive; ``None`` for any other shape.
    warn_offset : bool
        Whether :func:`solprop.coupling.transport` warns
        (:class:`~solprop.exceptions.OffAxisWarning`) when an aperture without a stated
        centre meets a beam off the path axis. Default True.

    Examples
    --------
    >>> from solprop.coupling import Aperture
    >>> Aperture(1e-3, model_error=1e-2, weighting="quadrature").weighting
    'quadrature'
    >>> Aperture(0.0, model_error=1e-2, shape="slit", extent=300e-6).extent
    0.0003
    """

    radius: float
    model_error: float
    edge: float = 0.0
    kind: Literal["hard", "tanh", "rcos", "supergauss"] = "hard"
    centre: tuple[float, float] | None = None
    weighting: Literal["amplitude", "quadrature"] = "amplitude"
    shape: ApertureShape | Literal["slit"] | None = None
    extent: tuple[float, float] | float | None = None
    warn_offset: bool = True

    def __post_init__(self) -> None:
        """Store a circle as ``None``, so naming the default records nothing new."""
        if self.shape == "circle":
            object.__setattr__(self, "shape", None)

    def apply(self, state: SpatialState) -> ElementResult:
        """Apply the aperture.

        Parameters
        ----------
        state : SpatialState
            The input plane.

        Returns
        -------
        ElementResult
            The output plane and its certified report.

        Raises
        ------
        CouplingError
            If the weighting is unknown; the centre is not finite; an off-axis aperture
            or anything but a circle is asked of a radial grid, or its plane holds a
            shift; a shape with an edge or a centre in y is asked of a line; the shape's
            measures break their rules; or a slit keeps no node.

        Warns
        -----
        SlitWidthWarning
            If a hard slit's realised width is more than 5 % off the requested one
            and it does not keep every node, or the nodes of a soft one pass a share of
            the light that is as far off its profile's.
        """
        if self.weighting not in ("amplitude", "quadrature"):
            msg = f"weighting is 'amplitude' or 'quadrature', got {self.weighting!r}"
            raise CouplingError(msg)
        at = _window_centre(state, self.centre, "aperture")
        if isinstance(state.space, LineGrid) and self.shape not in (
            "slit",
            "half_plane_x_ge",
            "half_plane_x_lt",
        ):
            msg = (
                "a line plane (LineGrid) is uniform in y, so its aperture is a slit "
                '(shape="slit", extent=D_x) or a half-plane in x, not '
                f"{self.shape or 'circle'!r}: use one of those, or a Cartesian FreeGrid"
            )
            raise CouplingError(msg)
        x, y = _nodes(state.space)
        if self.shape is None and self.extent is not None:
            msg = "extent is an ellipse's or a rectangle's; a circle has a radius"
            raise CouplingError(msg)
        if self.shape is None:
            distance = np.hypot(x - at[0], y - at[1])
            weight = aperture_profile(distance, self.radius, self.edge, self.kind)
        else:
            weight = self._shaped_weight(isinstance(state.space, RadialGrid), x, y, at)
        amplitude = np.sqrt(weight) if self.weighting == "quadrature" else weight
        n_band = int(np.sum(_band(state.grid)))
        transmission = np.repeat(amplitude[:, None], n_band, axis=1).astype(complex)
        realised: dict[str, float] = {}
        if self.shape == "slit":
            assert isinstance(state.space, FreeGrid)  # a radial grid refused the slit
            width = self._realised_width(state.space, weight, at[0])
            if self.kind == "hard":
                realised["realised_width"] = width
            else:
                self._check_soft_slit(state.space, amplitude, at[0])
        result = _apply_screen(
            state,
            transmission,
            element=self._label(),
            model_error=self.model_error,
            phase_only=False,
            notes=(
                "power weight W applied to the field as sqrt(W)"
                if self.weighting == "quadrature"
                else "field transmission W; power goes as W**2",
            ),
        )
        report = result.report
        return replace(
            result,
            report=replace(report, diagnostics={**report.diagnostics, **realised}),
        )

    def _label(self) -> str:
        """Return the aperture's name in reports and warnings."""
        outline = f"radius={self.radius:g} m" if self.shape is None else f"{self.shape}"
        return f"Aperture({outline}, {self.kind}, {self.weighting})"

    def _realised_width(
        self, space: FreeGrid, weight: Float[np.ndarray, " n_nodes"], at: float
    ) -> float:
        """Return the width of the nodes a slit keeps, m, and check a hard one's.

        A slit that keeps none is refused, and a hard one far off its width warns.

        - ``weight``: the slit's weight at the nodes, in ``[0, 1]``.
        - ``at``: the slit's centre in the window, m.
        """
        row = weight[: space.n_x]  # every row is the same
        kept = int(np.count_nonzero(row > _OCCUPIED))
        spacing = float(space.x[1] - space.x[0])
        asked = self._slit_width()
        if kept == 0 and abs(at) > np.max(np.abs(space.x)):
            msg = (
                f"a {self.kind} slit of {asked:.4g} m lies {at:+.4g} m from the "
                "window's centre, outside the window, and passes nothing: move it or "
                "the beam, or widen the window"
            )
            raise CouplingError(msg)
        if kept == 0:
            msg = (
                f"a {self.kind} slit of {asked:.4g} m keeps no node of a grid of "
                f"{spacing:.3g} m spacing: refine the grid until the slit is at least "
                "two spacings wide, with any soft edge about one grid spacing wide"
            )
            raise CouplingError(msg)
        width = kept * spacing
        if (
            self.kind == "hard"
            and kept < space.n_x
            and abs(width - asked) > _SLIT_WIDTH * asked
        ):
            msg = (
                f"a hard slit of {asked:.4g} m keeps {kept} of the grid's nodes "
                f"in x, {spacing:.3g} m apart, and passes the light of one of "
                f"{width:.4g} m: refine or widen the grid, ask for a width it "
                "realises, or, on a slit at least two spacings wide, use a soft edge "
                "about one grid spacing wide"
            )
            warnings.warn(SlitWidthWarning(msg), skip_file_prefixes=PACKAGE_FILES)
        return width

    def _check_soft_slit(
        self, space: FreeGrid, amplitude: Float[np.ndarray, " n_nodes"], centre: float
    ) -> None:
        """Warn where the nodes pass another share of the light than a soft profile.

        - ``amplitude``: the slit's field transmission at the nodes.
        - ``centre``: the slit's in the window, m.
        """
        spacing, half = float(space.x[1] - space.x[0]), self._slit_width() / 2
        count = space.n_x * _SLIT_SAMPLES
        offsets = (np.arange(count) + 0.5) / _SLIT_SAMPLES - 0.5
        distance = np.abs(space.x[0] + spacing * offsets - centre)
        assert self.kind != "hard"
        profile = aperture_profile(distance, half, self.edge, self.kind)
        power = profile if self.weighting == "quadrature" else profile**2
        due = float(np.sum(power)) * spacing / _SLIT_SAMPLES
        passed = float(np.sum(amplitude[: space.n_x] ** 2)) * spacing
        if abs(passed - due) <= _SLIT_WIDTH * due:
            return
        msg = (
            f"a {self.kind} slit of {2 * half:.4g} m passes the light of {passed:.3g} "
            f"m of the beam on a grid of {spacing:.3g} m spacing, and its profile that "
            f"of {due:.3g} m: refine the grid until the slit is at least two spacings "
            "wide and its edge about one"
        )
        warnings.warn(SlitWidthWarning(msg), skip_file_prefixes=PACKAGE_FILES)

    def _slit_width(self) -> float:
        """Return a slit's requested full width, m, once checked."""
        width = np.asarray(self.extent, dtype=float)  # None becomes nan
        if width.ndim != 0 or not np.isfinite(width) or width <= 0:
            msg = (
                "a slit needs one finite, positive full width, extent=D_x, got "
                f"{self.extent!r}"
            )
            raise CouplingError(msg)
        return float(width)

    def _shaped_weight(
        self,
        radial: bool,
        x: Float[np.ndarray, " n_nodes"],
        y: Float[np.ndarray, " n_nodes"],
        at: tuple[float, float],
    ) -> Float[np.ndarray, " n_nodes"]:
        """Return the weight of a shape other than a circle at the nodes.

        - ``x``, ``y``: the nodes in m, shape ``(n_nodes,)``.
        - ``at``: the shape's centre in the window, m.
        - Returns: the weight in ``[0, 1]``, shape ``(n_nodes,)``.
        """
        shape = self.shape
        assert shape is not None  # a circle does not come here
        if radial:
            msg = (
                f"a {shape} breaks cylindrical symmetry: use a Cartesian FreeGrid, or "
                "a circle on the axis"
            )
            raise CouplingError(msg)
        slit, half_plane = shape == "slit", shape.startswith("half_plane")
        if self.radius != 0:
            msg = f"a radius is a circle's; give zero for a {shape}, and extent"
            raise CouplingError(msg)
        off_axis = 1 if slit or shape.startswith("half_plane_x") else 0
        # The stated centre: a held shift on that axis moves no edge.
        across = 0.0 if self.centre is None else self.centre[off_axis]
        if (half_plane or slit) and across != 0:
            msg = f"a {shape} has edges on one axis; its other centre must be zero"
            raise CouplingError(msg)
        try:
            if shape == "slit":
                offset = x - at[0]
                half = self._slit_width() / 2
                if self.kind == "hard":
                    # A node on an edge is in at the left one and out at the right one,
                    # whichever side of it rounding has put the difference.
                    slack = _SLIT_ROUNDING * float(x[1] - x[0])
                    inside = (offset >= -half - slack) & (offset < half - slack)
                    return inside.astype(float)
                return aperture_profile(np.abs(offset), half, self.edge, self.kind)
            widths = self._full_widths(shape, half_plane)
            outline = aperture_outline(shape, 0.0, widths, self.edge, self.kind)
        except OutputError as error:
            raise CouplingError(str(error)) from error
        return outline.weight(at[0] - x, at[1] - y)

    def _full_widths(self, shape: str, half_plane: bool) -> tuple[float, float]:
        """Return a shape's checked full widths in x and y, m; zero for a half-plane."""
        if half_plane:
            if self.extent is not None:
                msg = f"a {shape} needs no extent"
                raise CouplingError(msg)
            return 0.0, 0.0
        widths = np.asarray(self.extent, dtype=float)  # None becomes nan
        if (
            widths.shape != (2,)
            or not np.all(np.isfinite(widths))
            or np.min(widths) <= 0
        ):
            msg = f"a {shape} needs finite, positive full widths, extent=(D_x, D_y)"
            raise CouplingError(msg)
        return float(widths[0]), float(widths[1])


@dataclass(frozen=True, eq=False)
class TransmissionMask:
    """A complex field transmission, as a function or as samples at the nodes.

    Attributes
    ----------
    transmission : callable or array_like
        ``T(x, y, omega)`` in the optics convention (positions in m, shape
        ``(n_nodes,)``; band angular frequencies in rad/s, shape ``(n_band,)``;
        a result broadcasting to ``(n_nodes, n_band)``), or samples at the
        state's nodes, shape ``(n_nodes,)`` or ``(n_nodes, n_band)``. A function takes
        positions from the mask's `centre`; samples are the window's own, so they need
        that centre on the path axis and a plane that holds no shift. A
        function on a radial grid must not depend on the azimuth. A line, uniform
        in y, takes no mask. ``|T| <= 1`` everywhere.
    model_error : float
        Required thin-screen budget in (0, 1).
    phase_only : bool
        Declare ``|T| = 1``: the local loss is then exactly zero. Default False.
    centre : tuple of float or None
        Where a function's origin lies, ``(x, y)`` in m, in the plane's own axes from
        its path axis, wherever the plane holds its beam (:attr:`SpatialState.held`).
        None, the default, is the path axis; a radial grid needs it.
    warn_offset : bool
        Whether :func:`solprop.coupling.transport` warns
        (:class:`~solprop.exceptions.OffAxisWarning`) when a mask without a stated
        centre meets a beam off the path axis. Default True.
    """

    transmission: _Transmission | ArrayLike
    model_error: float
    phase_only: bool = False
    centre: tuple[float, float] | None = None
    warn_offset: bool = True

    def apply(self, state: SpatialState) -> ElementResult:
        """Apply the mask.

        Parameters
        ----------
        state : SpatialState
            The input plane.

        Returns
        -------
        ElementResult
            The output plane and its certified report.

        Raises
        ------
        CouplingError
            If sampled values have the wrong shape or do not lie on the path axis, a
            declared phase-only mask changes the modulus, a function depends on the
            azimuth on a radial grid, a radial grid is given a centre or its plane
            holds a shift, or the plane is a line.
        """
        if isinstance(state.space, LineGrid):
            msg = (
                "TransmissionMask does not take a line plane (LineGrid): evaluated at "
                "the line's one y, it would silently be assumed uniform in y. Use an "
                "Aperture slit, a cylindrical ThinLens or a Cartesian FreeGrid"
            )
            raise CouplingError(msg)
        at = _window_centre(state, self.centre, "mask")
        band = _band(state.grid)
        omega = state.grid.omega[band]
        n_nodes = state.space.n_columns
        if callable(self.transmission):
            if isinstance(state.space, RadialGrid):
                values = _symmetric_transmission(
                    self.transmission, state.space, omega, "TransmissionMask"
                )
            else:
                x, y = _nodes(state.space)
                values = _evaluate_transmission(
                    self.transmission, x - at[0], y - at[1], omega, "TransmissionMask"
                )
        else:
            if any(at) or any(state.held):
                msg = (
                    "a TransmissionMask's samples are the window's own, so they need "
                    f"the centre on the path axis, got {self.centre}, and a plane that "
                    f"holds no shift, got {state.held} m: give the mask as a function "
                    "T(x, y, omega), or put the beam on the axis with Recentre()"
                )
                raise CouplingError(msg)
            array = np.asarray(self.transmission, dtype=np.complex128)
            if array.ndim == 1:
                array = array[:, None]
            if (
                array.ndim != 2
                or array.shape[0] != n_nodes
                or array.shape[1]
                not in (
                    1,
                    omega.size,
                )
            ):
                msg = (
                    "TransmissionMask samples have shape (n_nodes,) or (n_nodes, "
                    f"n_band) = ({n_nodes}, {omega.size}), got {array.shape}"
                )
                raise CouplingError(msg)
            values = np.array(np.broadcast_to(array, (n_nodes, omega.size)))
        if self.phase_only and np.max(np.abs(np.abs(values) - 1), initial=0.0) > (
            8 * _EPS
        ):
            msg = "a mask declared phase-only must have unit modulus"
            raise CouplingError(msg)
        return _apply_screen(
            state,
            values,
            element="TransmissionMask",
            model_error=self.model_error,
            phase_only=self.phase_only,
        )


@dataclass(frozen=True, eq=False)
class Alignment:
    """A lateral displacement and a paraxial tilt of a Cartesian or line field.

    The field is tilted about the path axis and then displaced rigidly:
    ``E'(x, y) = T(x - d_x, y - d_y) E(x - d_x, y - d_y)`` with the optics-convention
    tilt ``T = exp(+i k (x sin(theta_x) + y sin(theta_y)))``, ``k`` the medium's
    real wave number and ``x``, ``y`` counted from the path axis, wherever the plane
    holds its beam (:attr:`SpatialState.held`); the pivot sets a constant phase alone. A
    positive displacement moves the beam towards +x (+y); a positive tilt makes it
    propagate towards +x (+y). The displacement is exact in the periodic DFT
    representation, and one that carries more than 1e-4 of the field past the window's
    edge is refused; the report gives that share as ``wrapped_share``. The tilt is a
    phase screen certified against `model_error`. A radial grid refuses both. A line
    refuses a tilt in y, and a displacement in y leaves its field, uniform in y, as it
    is.

    Attributes
    ----------
    displacement : tuple of float
        ``(d_x, d_y)`` in m, finite. Default no displacement.
    tilt : tuple of float
        ``(theta_x, theta_y)`` in rad, finite, each below pi/2 in magnitude.
        Default no tilt.
    model_error : float or None
        Thin-screen budget in (0, 1), required for a nonzero tilt.
    """

    displacement: tuple[float, float] = (0.0, 0.0)
    tilt: tuple[float, float] = (0.0, 0.0)
    model_error: float | None = None

    def apply(self, state: SpatialState) -> ElementResult:
        """Apply the tilt, then the displacement.

        Parameters
        ----------
        state : SpatialState
            The input plane.

        Returns
        -------
        ElementResult
            The output plane and its report.

        Raises
        ------
        CouplingError
            If a nonzero alignment is asked of a radial grid or a y tilt of a line,
            a tilt has no budget or exceeds it, or the displacement carries more than
            1e-4 of the field past the window's edge.
        """
        values = (*self.displacement, *self.tilt)
        if not all(math.isfinite(value) for value in values) or any(
            abs(angle) >= math.pi / 2 for angle in self.tilt
        ):
            msg = "alignment needs finite displacements and tilts below pi/2"
            raise CouplingError(msg)
        if isinstance(state.space, RadialGrid):
            if any(values):
                msg = (
                    "displacement and tilt break cylindrical symmetry: use a "
                    "Cartesian FreeGrid"
                )
                raise CouplingError(msg)
            flux = _flux(state)
            measured = _measure(state, flux)
            return ElementResult(state, _report("Alignment(none)", measured, measured))
        space = state.space
        if isinstance(space, LineGrid) and self.tilt[1] != 0:
            msg = (
                "a tilt in y takes a line plane (LineGrid) out of its x-z plane, and "
                "the line carries k_y = 0 alone: use a Cartesian FreeGrid"
            )
            raise CouplingError(msg)
        result: ElementResult | None = None
        current = state
        if any(self.tilt):
            if self.model_error is None:
                msg = "a tilt is a phase screen and needs its model_error budget"
                raise CouplingError(msg)
            band = _band(state.grid)
            index = np.real(_index(state.medium, state.grid))[band]
            wavenumber = index * state.grid.omega[band] / C
            x, y = _nodes(space)
            axis = _window_centre(state, None, "tilt")
            sines = [math.sin(angle) for angle in self.tilt]
            projection = (x - axis[0]) * sines[0] + (y - axis[1]) * sines[1]
            result = _apply_screen(
                state,
                np.exp(1j * projection[:, None] * wavenumber[None, :]),
                element=f"Alignment(tilt={self.tilt} rad)",
                model_error=self.model_error,
                phase_only=True,
                gradient=[
                    np.broadcast_to(abs(sine) * wavenumber, (x.size, wavenumber.size))
                    for sine in sines
                ],
            )
            current = result.state
        spectrum, wrapped = _translated(current, self.displacement, "Alignment")
        moved = current.with_spectrum(spectrum)
        flux = _flux(state)
        measured_in = _measure(state, flux)
        measured_out = _measure(moved, flux)
        label = f"Alignment(displacement={self.displacement} m, tilt={self.tilt} rad)"
        if result is None:
            extras = _Extras(diagnostics={"wrapped_share": wrapped})
            report = _report(label, measured_in, measured_out, extras=extras)
            return ElementResult(moved, report)
        report = replace(
            result.report,
            element=label,
            energy_out=measured_out.energy,
            spectrum_out=measured_out.spectrum,
            diagnostics={
                **result.report.diagnostics,
                "component_energy_out": measured_out.component,
                "wrapped_share": wrapped,
            },
            approximation_error=measured_out.energy
            - measured_in.energy
            + result.report.specified_loss,
        )
        return ElementResult(moved, report)


# --------------------------------------------------------------------- uniform maps


def _uniform_result(
    before: SpatialState,
    after: SpatialState,
    *,
    element: str,
    removed_bins: Bool[np.ndarray, " n_omega"] | None = None,
    reflected: Float[np.ndarray, " n_omega"] | None = None,
    extras: _Extras | None = None,
) -> ElementResult:
    """Account for a spatially uniform map.

    A uniform map commutes with the transverse transform: on one medium every
    column keeps its obliquity, and a passive map its flux or less
    (:func:`_apply_jones`), so the loss per bin is the energy change per bin and
    the ledger closes to rounding. Across a medium change the loss is the declared
    reflection and the rest is obliquity.

    - ``removed_bins``: bins the element sets to exactly zero; their input energy is
      reported as removed.
    - ``reflected``: declared reflectance per bin across a medium change; the specified
      loss is then ``sum(R * spectrum_in)``.
    """
    measured_in = _measure(before, _flux(before))
    measured_out = _measure(after, _flux(after))
    removed = 0.0
    if removed_bins is not None:
        removed = float(np.sum(measured_in.spectrum[removed_bins]))
    if reflected is not None:
        loss = float(np.sum(reflected * measured_in.spectrum))
    else:
        kept = np.ones(before.grid.n_omega, bool)
        if removed_bins is not None:
            kept = ~removed_bins
        loss = float(np.sum((measured_in.spectrum - measured_out.spectrum)[kept]))
    report = _report(
        element,
        measured_in,
        measured_out,
        specified_loss=loss,
        removed=removed,
        extras=extras,
    )
    return ElementResult(after, report)


def _apply_jones(
    state: SpatialState,
    jones: Complex[np.ndarray, "n_band 2 2"],
    flips: tuple[bool, bool] = (False, False),
) -> Complex[np.ndarray, "n_modes n_components n_omega"]:
    """Apply an optics-convention Jones matrix per band bin to the stored spectrum.

    On a Cartesian or line plane of two components the matrix acts on equal-flux
    amplitudes, ``S(q_out)^-1 J S(q_in)``
    (:func:`solprop.coupling.flux.equal_flux_frame`), so a passive matrix never raises
    the flux of any column (SEP 62 section 4.2). On a radial plane, whose mean metric is
    the same for both components, in an evanescent column, and where it is a multiple of
    the identity with no image, it acts on the field.

    A scalar state is polarised along x. Where the matrix makes no y of x, to rounding,
    the state stays scalar and takes the x coefficient alone, which is passive in every
    column too: a wave along x and its image carry the same flux. Otherwise it gains
    its second component, and the full map.

    - ``flips``: the axes, x and y, that a mirror images. Each column then lands on its
      image and takes that column's own ``S``. An even axis' Nyquist column is its own
      image, and ``S`` of itself on both sides keeps its flux.
    - Returns: the new internal spectrum, shape ``(n_modes, 1 or 2, n_omega)``.
    """
    stored = np.zeros((state.grid.n_omega, 2, 2), dtype=np.complex128)
    stored[:] = np.eye(2)
    stored[_band(state.grid)] = fourier.to_internal(jones)
    spectrum, space = state.spectrum, state.space
    if state.n_pol == 1:
        if np.max(np.abs(stored[:, 1, 0])) <= 8 * _EPS:
            return _imaged(space, stored[None, None, :, 0, 0] * spectrum, flips)
        spectrum = np.concatenate([spectrum, np.zeros_like(spectrum)], axis=1)
    multiple = np.array_equal(stored, stored[:, :1, :1] * np.eye(2))
    # A reflected wave has another direction, so even the identity needs both S.
    if isinstance(space, RadialGrid) or (multiple and not any(flips)):
        return np.einsum("kab,jbk->jak", stored, spectrum)
    amplitudes = _equal_flux(state, spectrum)
    mapped = _imaged(space, np.einsum("kab,jbk->jak", stored, amplitudes), flips)
    return _equal_flux(state, mapped, inverse=True)


def _equal_flux(
    state: SpatialState,
    spectrum: Complex[np.ndarray, "n_modes 2 n_omega"],
    *,
    inverse: bool = False,
) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
    """Turn a spectrum on the state's plane into equal-flux amplitudes, or back."""
    space, flux = state.space, _flux(state)
    assert isinstance(space, FreeGrid)  # a radial plane takes the plain map
    out = np.empty_like(spectrum)
    for columns in flux.chunks():
        weights = polarised_weights(
            flux.admittance(columns), state.grid.omega, space, columns=columns
        )
        out[columns] = equal_flux_frame(
            spectrum[columns], weights, space, columns=columns, inverse=inverse
        )
    return out


def _imaged(
    space: RadialGrid | FreeGrid,
    spectrum: Complex[np.ndarray, "n_modes n_components n_omega"],
    flips: tuple[bool, bool],
) -> Complex[np.ndarray, "n_modes n_components n_omega"]:
    """Reverse a spectrum's x and y axes where asked, ``X[k]`` to ``X[-k]``.

    The mirror image of the samples about the node at zero, exact on the DFT's columns.
    A radial plane, symmetric about the axis, is its own image.
    """
    if isinstance(space, RadialGrid) or not any(flips):
        return spectrum
    cube = spectrum.reshape(space.n_y, space.n_x, *spectrum.shape[1:])
    for axis, count, flip in ((1, space.n_x, flips[0]), (0, space.n_y, flips[1])):
        if flip:
            cube = np.take(cube, (-np.arange(count)) % count, axis=axis)
    return cube.reshape(spectrum.shape)


def _check_passive_jones(
    jones: Complex[np.ndarray, "n_band 2 2"], element: str
) -> None:
    """Refuse a Jones map that amplifies some polarisation."""
    if not np.all(np.isfinite(jones)):
        msg = f"{element}: the Jones matrices must be finite"
        raise CouplingError(msg)
    if jones.size and float(np.max(np.linalg.svd(jones, compute_uv=False))) > (
        1 + 8 * _EPS
    ):
        msg = f"{element}: a passive Jones map has singular values of at most one"
        raise CouplingError(msg)


@dataclass(frozen=True, eq=False)
class PolarisationTransform:
    r"""A spatially uniform Jones matrix in the plane's local ``(x, y)`` axes.

    On a Cartesian or line plane of two components the matrix acts on each plane wave's
    equal-flux amplitudes (SEP 62 section 4.2): the wave's transverse field is turned to
    the plane's axis, mapped, and turned back to the wave's direction, which the element
    leaves alone. A passive matrix therefore never raises the energy of any wave, and a
    unitary one conserves it. The map differs from the same matrix on
    :math:`(E_x,E_y)` at second order in the wave's angle to the axis, and not at all
    for a multiple of the identity. On a radial plane the matrix acts on
    :math:`(E_x,E_y)`.

    A plane of one component, polarised along x, stays so when the matrix makes no y
    field of an x one, as a retarder or a polariser along the axes: the field is
    multiplied by :math:`J_{xx}`, which is passive for every wave. This departs from
    SEP 62 section 4.2, whose map adds a y field of the second order in the angle, since
    a wave off the grid's axes holds s and p at once. The x field differs from that
    map's by 6e-7 of itself at a 5 um waist and 1e-9 at 25 um, at 800 nm. For the full
    map give the plane two components, the second zero, as ``jones=(1, 0)`` of a
    :class:`solprop.pulses.SpatialPulse` does. Any other matrix gives the plane its
    second component, and the full map.

    Attributes
    ----------
    jones : array_like or callable
        Optics-convention 2x2 matrix acting on ``(E_x, E_y)``, or a function of
        positive angular frequency in rad/s returning shape ``(n_band, 2, 2)``.
        Passive: singular values of at most one.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling.elements import PolarisationTransform
    >>> PolarisationTransform(np.diag([1.0, -1.0])).jones.shape
    (2, 2)
    """

    jones: ArrayLike | Callable[[Float[np.ndarray, " n_band"]], ArrayLike]

    def apply(self, state: SpatialState) -> ElementResult:
        """Apply the Jones matrix.

        Parameters
        ----------
        state : SpatialState
            The input plane.

        Returns
        -------
        ElementResult
            The output plane and its report.

        Raises
        ------
        CouplingError
            If the matrices have the wrong shape or amplify.
        """
        omega = state.grid.omega[_band(state.grid)]
        values = self.jones(omega) if callable(self.jones) else self.jones
        array = np.asarray(values, dtype=np.complex128)
        try:
            jones = np.array(np.broadcast_to(array, (omega.size, 2, 2)))
        except ValueError as error:
            msg = f"a Jones matrix is 2x2 per band bin, got shape {array.shape}"
            raise CouplingError(msg) from error
        _check_passive_jones(jones, "PolarisationTransform")
        after = state.with_spectrum(_apply_jones(state, jones))
        return _uniform_result(state, after, element="PolarisationTransform")


@dataclass(frozen=True, eq=False)
class Attenuator:
    r"""A neutral loss: the field times :math:`\sqrt{T(\omega)}` at every node.

    It stands for a neutral filter, or for one output of a beam splitter, whose two
    outputs are two applications to the same plane, with :math:`T` and :math:`1-T`.
    Both polarisations are attenuated alike, and it adds no phase, delay or
    displacement: the glass of a real splitter is a separate element, and a splitter
    whose s and p transmissions differ is a :class:`PolarisationTransform`. The energy
    of each frequency falls by exactly :math:`T(\omega)` on any grid (SEP 62 section
    5.5), and the report gives what was taken as the element's specified loss.

    Attributes
    ----------
    transmission : float or callable
        Power fraction :math:`T` in [0, 1], or a function of positive angular frequency
        in rad/s, shape ``(n_band,)``, returning it per band bin. It is not evaluated
        off the band.

    Examples
    --------
    >>> from solprop.coupling import Attenuator
    >>> Attenuator(0.5).transmission
    0.5
    """

    transmission: float | _SpectralFunction

    def apply(self, state: SpatialState) -> ElementResult:
        """Attenuate the plane.

        Parameters
        ----------
        state : SpatialState
            The input plane.

        Returns
        -------
        ElementResult
            The output plane and its report.

        Raises
        ------
        CouplingError
            If the transmission is complex, not finite or outside [0, 1] on a band
            bin.
        """
        band = _band(state.grid)
        values = _spectral_values(
            self.transmission, state.grid.omega[band], "transmission"
        )
        fraction = np.real(values)
        if np.any((np.imag(values) != 0) | (fraction < 0) | (fraction > 1)):
            msg = "an attenuator's transmission is a real power fraction in [0, 1]"
            raise CouplingError(msg)
        factor = np.ones(state.grid.n_omega)
        factor[band] = np.sqrt(fraction)
        after = state.with_spectrum(factor * state.spectrum)
        label = "T(omega)" if callable(self.transmission) else f"{self.transmission:g}"
        return _uniform_result(state, after, element=f"Attenuator({label})")


def _unit_vector(
    vector: Sequence[float] | np.ndarray, name: str
) -> Float[np.ndarray, " 3"]:
    """Return a normalised three-vector.

    - ``vector``: three finite components, not all zero.
    """
    array = np.asarray(vector, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)) or not np.any(array):
        msg = f"{name} must be a finite nonzero three-vector"
        raise CouplingError(msg)
    return array / np.linalg.norm(array)


@dataclass(frozen=True, eq=False)
class Mirror:
    r"""A flat mirror: spectral p/s reflection and the incoming/outgoing frame map.

    Each beam has the right-handed local frame :math:`(\hat p,\hat s,\hat k)` with
    :math:`\hat p=\hat s\times\hat k`, for incoming and outgoing directions alike.
    A field with components :math:`(E_p,E_s)` leaves as
    :math:`(r_pE_p,r_sE_s)` on :math:`(\hat p_{\rm out},\hat s)`; there is no
    conjugation. The outgoing local axes have the same p/s components as the
    incoming ones, so the frame stays right-handed, and the improper reflection
    appears as a mirror image of the transverse pattern, and of the plane's held
    shift, along p (SEP 31 §4.6, SEP 62 section 4.7).
    In this convention a perfect conductor at any incidence has
    :math:`r_s=-1, r_p=+1`, and a dielectric at normal incidence
    :math:`r_p=-r_s`; coefficients calibrated in another p/s convention must be
    converted first.

    On a Cartesian or line plane of two components the coefficients act on equal-flux
    amplitudes, as a :class:`PolarisationTransform` does, with the incoming wave's
    metric on one side and the reflected wave's on the other, so a lossless mirror keeps
    the energy of every wave. The perfect conductor's map is the plain one in every
    column but the Nyquist one of the p axis, whose reflected direction is not on the
    grid and which keeps its energy instead.

    A one-component Cartesian or line plane keeps its one component: its mirror image is
    multiplied by the coefficient of its own axis, :math:`r_p` or :math:`r_s`. This
    departs from SEP 62 section 4.2 as :class:`PolarisationTransform` says; for the full
    map give the plane two components.

    Attributes
    ----------
    reflectivity_p, reflectivity_s : complex or callable
        Optics-convention amplitude reflection coefficients, constants or functions
        of positive angular frequency in rad/s; ``|r| <= 1``.
    incident : sequence of float or numpy.ndarray
        Incoming propagation direction in laboratory coordinates; must match the
        plane's forward axis.
    outgoing : sequence of float or numpy.ndarray
        Outgoing propagation direction; not parallel to `incident`.
    s_axis : sequence of float or numpy.ndarray
        Direction perpendicular to both, hence normal to the plane of incidence
        when there is one; at normal incidence it resolves the degeneracy. Its
        sign does not change the map. On a Cartesian grid or a line it lies along a
        local transverse axis, x or y.
    """

    reflectivity_p: complex | _SpectralFunction
    reflectivity_s: complex | _SpectralFunction
    incident: Sequence[float] | np.ndarray
    outgoing: Sequence[float] | np.ndarray
    s_axis: Sequence[float] | np.ndarray

    def __post_init__(self) -> None:
        """Check the geometry at construction."""
        self._geometry()

    def _geometry(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Validate the directions and return them normalised.

        - Returns: incoming direction, outgoing direction and s axis, each shape
          ``(3,)``.
        """
        incident = _unit_vector(self.incident, "incident")
        outgoing = _unit_vector(self.outgoing, "outgoing")
        s_axis = _unit_vector(self.s_axis, "s_axis")
        if float(incident @ outgoing) > 1 - _FRAME_TOLERANCE:
            msg = "a mirror changes the propagation direction: outgoing == incident"
            raise CouplingError(msg)
        if (
            abs(float(s_axis @ incident)) > _FRAME_TOLERANCE
            or abs(float(s_axis @ outgoing)) > _FRAME_TOLERANCE
        ):
            msg = "the s axis must be perpendicular to both propagation directions"
            raise CouplingError(msg)
        return incident, outgoing, s_axis

    def apply(self, state: SpatialState) -> ElementResult:
        """Reflect the plane.

        Parameters
        ----------
        state : SpatialState
            The input plane, propagating along `incident`.

        Returns
        -------
        ElementResult
            The reflected plane in its outgoing frame, and the report.

        Raises
        ------
        CouplingError
            If the geometry is invalid, the plane does not propagate along
            `incident`, a coefficient exceeds one in modulus, or the mirror image
            cannot be represented exactly on a Cartesian grid.
        """
        incident, outgoing, s_axis = self._geometry()
        frame = state.frame
        if float(frame[2] @ incident) < 1 - _FRAME_TOLERANCE:
            msg = "the plane does not propagate along the mirror's incident direction"
            raise CouplingError(msg)
        p_out = np.cross(s_axis, outgoing)
        rotation = self._rotation(frame)
        omega = state.grid.omega[_band(state.grid)]
        r_p = _spectral_values(self.reflectivity_p, omega, "reflectivity_p")
        r_s = _spectral_values(self.reflectivity_s, omega, "reflectivity_s")
        diagonal = np.zeros((omega.size, 2, 2), dtype=np.complex128)
        diagonal[:, 0, 0] = r_p
        diagonal[:, 1, 1] = r_s
        jones = np.einsum("ba,kbc,cd->kad", rotation, diagonal, rotation)
        _check_passive_jones(jones, "Mirror")
        image = self._image(frame)
        flips = (False, False)
        if isinstance(state.space, FreeGrid):
            flips = _mirror_flips(state.space, image)
        spectrum = _apply_jones(state, jones, flips)
        new_frame = np.array(
            [
                rotation[0, 0] * p_out + rotation[1, 0] * s_axis,
                rotation[0, 1] * p_out + rotation[1, 1] * s_axis,
                outgoing,
            ]
        )
        # The held shift is a position, imaged as the pattern is; 0.0 + keeps a zero's
        # sign out of the plane's record.
        held = 0.0 + image @ np.array(state.held)
        after = state.with_spectrum(
            spectrum, frame=new_frame, held=(float(held[0]), float(held[1]))
        )
        return _uniform_result(
            state,
            after,
            element="Mirror",
            extras=_Extras(notes=("p = s x k for both beams; no conjugation",)),
        )

    def _rotation(self, frame: Float[np.ndarray, "3 3"]) -> Float[np.ndarray, "2 2"]:
        """Return the incoming p and s directions, the rows, on a frame's x and y."""
        incident, _, s_axis = self._geometry()
        p_in = np.cross(s_axis, incident)
        return np.array(
            [[p_in @ frame[0], p_in @ frame[1]], [s_axis @ frame[0], s_axis @ frame[1]]]
        )

    def _image(self, frame: Float[np.ndarray, "3 3"]) -> Float[np.ndarray, "2 2"]:
        """Return the map of positions, on a frame's x and y, that reverses p."""
        rotation = self._rotation(frame)
        return rotation.T @ np.diag([-1.0, 1.0]) @ rotation


def _mirror_flips(
    space: FreeGrid, image: Float[np.ndarray, "2 2"]
) -> tuple[bool, bool]:
    """Return which of the grid's axes, x and y, a mirror image reverses.

    - ``image``: the 2x2 position map, ``diag(-1, 1)`` or ``diag(1, -1)`` to rounding.
    """
    signs = np.round(np.diag(image))
    if np.max(np.abs(image - np.diag(signs))) > _FRAME_TOLERANCE:
        msg = (
            "this mirror image is a reflection through an axis oblique to the grid; "
            "align the s axis with the local x or y axis, or build the plane on a "
            "Cartesian FreeGrid whose x or y axis is the mirror's s axis"
        )
        raise CouplingError(msg)
    # A line's one y sample, of a field uniform in y, is its own mirror image.
    flips = (bool(signs[0] < 0), bool(signs[1] < 0) and not isinstance(space, LineGrid))
    if (flips[0] and space.n_x % 2) or (flips[1] and space.n_y % 2):
        msg = (
            "an odd sample count places no sample at zero, so the mirror "
            "image is not on the grid; use an even count"
        )
        raise CouplingError(msg)
    return flips


@dataclass(frozen=True, eq=False)
class PlanarInterface:
    r"""A plane boundary between two media, at right angles to the plane's axis.

    Tangential E/H continuity conserves the frequency and the transverse wave vector of
    every plane wave. The `model` says what each wave's amplitude does (SEP 62 sections
    4.3 and 4.4):

    - ``"normal"``, the default, gives every wave the coefficient of normal incidence,
      :math:`t_E=2n_1/(n_1+n_2)` per frequency. Its loss is
      :math:`R=(n_1-n_2)^2/(n_1+n_2)^2` of the input, and what an oblique wave does
      otherwise is reported as approximation error. For steep light that is wrong. An
      :class:`~solprop.exceptions.ObliqueInterfaceWarning` is issued where an estimate
      of the error exceeds 1 % of the input, and the plane is refused where, besides,
      more energy would come out than went in. The estimate is ``oblique_departure`` in
      the diagnostics, the departure of each wave's s and p energy from :math:`1-R`,
      added in magnitude. Where the warning begins it is within about 25 % of the error
      between glass and air, and within about a factor of 2 at a high contrast of index.
    - ``"fresnel"`` gives each wave its own s and p coefficients, which are exact, on a
      Cartesian or line plane. The reflected light is the loss.
    - ``"reflectionless"`` refracts each wave at equal flux, as a perfect coating would,
      on a Cartesian or line plane. It is refused where more than 1e-4 of the
      transmitted light is within 5.7 degrees of grazing in `second`.

    The two oblique models report the loss to total reflection, in J (J/m on a line), as
    ``totally_reflected``, and as ``grazing_share`` and ``evanescent_share`` the share
    of the transmitted light at a cosine below 0.1 and the share of the input that was
    evanescent in `first`, which is set to zero, and refused above rounding. A
    one-component Cartesian plane becomes a two-component one under them, since a wave
    off the grid's axes mixes s and p; a receiving run needs two components then.

    The coefficients use the real index. Each medium may absorb a little: it is refused
    where :math:`x/|\cos^2\theta|`, with :math:`x=|\operatorname{Im}n|/
    \operatorname{Re}n`, averaged over the incident light exceeds 1e-4. For one wave it
    counts at most :math:`8\sqrt{x}`, about what absorption changes at the critical
    angle, and at most 1. The output plane is in `second`, so a second application of
    the same interface is refused: a Fresnel factor is applied once.

    Attributes
    ----------
    first : solprop.spatial.SpatialMedium
        The incident medium; must be the plane's medium.
    second : solprop.spatial.SpatialMedium
        The transmitted medium, homogeneous.
    model : {'normal', 'fresnel', 'reflectionless'}
        The coefficients. Default ``'normal'``, the only one for a radial plane.

    Raises
    ------
    CouplingError
        If `model` is none of these.

    Examples
    --------
    >>> from solprop.coupling import PlanarInterface
    >>> from solprop.spatial import SpatialMedium
    >>> PlanarInterface(SpatialMedium(), SpatialMedium(1.5), model="fresnel").model
    'fresnel'
    """

    first: SpatialMedium
    second: SpatialMedium
    model: InterfaceModel = "normal"

    def __post_init__(self) -> None:
        """Refuse a model that is not one."""
        models = get_args(InterfaceModel.__value__)
        if self.model not in models:
            msg = f"model must be one of {models!r}, got {self.model!r}"
            raise CouplingError(msg)

    def apply(self, state: SpatialState) -> ElementResult:
        """Transmit the plane through the interface.

        Parameters
        ----------
        state : SpatialState
            The input plane, in `first`.

        Returns
        -------
        ElementResult
            The transmitted plane, in `second`, and the report.

        Raises
        ------
        CouplingError
            If the plane is not in `first`, `second` is not homogeneous, a medium
            absorbs the light or has no positive real index where it is, or, under an
            oblique model, the plane is radial or holds evanescent light, or the
            reflectionless model would send light out close to grazing. Under the
            default model, if more energy would come out than went in and the estimated
            error exceeds 1 % of the input: p light from glass into air beyond about 14
            degrees in the glass, for example.

        Warns
        -----
        ObliqueInterfaceWarning
            If the estimated error of the default model exceeds 1 % of the input, and
            no more energy comes out than went in. Where most of it comes from light
            that is evanescent in `first`, the warning says so and names how to remove
            that light.
        """
        grid = state.grid
        if not _same_medium(state.medium, self.first, grid):
            msg = (
                "the plane is not in the interface's first medium; a Fresnel factor "
                "is applied once, at the declared interface"
            )
            raise CouplingError(msg)
        if varies := inhomogeneity(self.second):
            msg = f"the interface's second medium must be homogeneous, but {varies}"
            raise CouplingError(msg)
        if self.model != "normal" and isinstance(state.space, RadialGrid):
            msg = (
                f"the {self.model} interface needs a plane on a Cartesian or line "
                "grid: a radial plane cannot hold the difference between s and p at an "
                'angle. Use model="normal" on it, or build the plane on a FreeGrid'
            )
            raise CouplingError(msg)
        fluxes = (
            _flux(state),
            SpatialFlux.resolve(grid, state.space, self.second, z=0.0),
        )
        measured_in = _measure(state, fluxes[0])
        first, second = (
            interface_index(_index(medium, grid), measured_in.spectrum, grid, side)
            for medium, side in ((self.first, "first"), (self.second, "second"))
        )
        refuse_absorption(state.spectrum, fluxes[0], (first, second))
        if self.model == "normal":
            return self._normal(state, fluxes, np.real(first), np.real(second))
        crossing = cross_interface(
            state.spectrum, fluxes[0], (np.real(first), np.real(second)), self.model
        )
        after = state.with_spectrum(crossing.spectrum, medium=self.second)
        report = _report(
            f"PlanarInterface({self.model})",
            measured_in,
            _measure(after, fluxes[1]),
            specified_loss=crossing.reflected,
            extras=_Extras(
                diagnostics={
                    "totally_reflected": crossing.totally_reflected,
                    "grazing_share": crossing.grazing_share,
                    "evanescent_share": crossing.evanescent_share,
                }
            ),
        )
        return ElementResult(after, report)

    def _normal(
        self,
        state: SpatialState,
        fluxes: tuple[SpatialFlux, SpatialFlux],
        n_1: Float[np.ndarray, " n_omega"],
        n_2: Float[np.ndarray, " n_omega"],
    ) -> ElementResult:
        """Apply the normal-incidence coefficient to every wave, and judge its error.

        - ``fluxes``: the plane's measures in the two media.
        - ``n_1``, ``n_2``: the real indices, 1 in a bin that cannot hold light.
        """
        transmission = 2 * n_1 / (n_1 + n_2)
        reflectance = ((n_1 - n_2) / (n_1 + n_2)) ** 2
        after = state.with_spectrum(
            transmission[None, None, :] * state.spectrum, medium=self.second
        )
        defect = np.max(np.abs(reflectance + (n_2 / n_1) * transmission**2 - 1))
        departure, evanescent = normal_departure(
            state.spectrum, fluxes, transmission, reflectance
        )
        result = _uniform_result(
            state,
            after,
            element="PlanarInterface(normal incidence)",
            reflected=reflectance,
            extras=_Extras(
                diagnostics={
                    "fresnel_defect": float(defect),
                    "oblique_departure": departure,
                }
            ),
        )
        if departure > _OBLIQUE_DEPARTURE:
            _judge_oblique(result.report, departure, evanescent, state.space)
        return result


def _judge_oblique(
    report: ElementReport,
    departure: float,
    evanescent: float,
    space: RadialGrid | FreeGrid,
) -> None:
    """Refuse the normal-incidence coefficient where it creates energy, or warn.

    - ``departure``, ``evanescent``: the results of :func:`.interface.normal_departure`,
      the first above the level of the warning.
    """
    clear = "FreeSpace(0.0, first, band_limit=1.57)"
    radial = "a radial plane cannot hold the difference between s and p"
    tunnels = (
        "light that is evanescent in the first medium carries no energy there, yet the "
        "normal-incidence coefficient gives it some in the second, and that is most of "
        "the error estimated here. No model here describes light that tunnels: remove "
        f"it first, {clear}, or widen the beam"
    )
    if report.energy_out > report.energy_in:
        given = report.energy_in
        ratio = report.energy_out / given if given > 0 else math.inf
        stated = f"{ratio:.4g}" if ratio > 1.001 else f"(1 + {ratio - 1:.2g})"
        msg = (
            "PlanarInterface: the normal-incidence coefficient gives out "
            f"{stated} times the energy that came in: "
        )
        if evanescent > 0.5:
            raise CouplingError(msg + tunnels)
        msg += (
            'the light is too steep for it. Use model="fresnel", which gives each wave '
            'its own coefficient, or model="reflectionless" for a surface with an '
            "antireflection coating"
        )
        if isinstance(space, RadialGrid):
            msg += f", with the plane built on a Cartesian grid (FreeGrid): {radial}"
        # Less than this the oblique models admit, or name the same remedy themselves.
        if evanescent > 1e-12:
            msg += (
                ". Both refuse light that is evanescent in the first medium: remove "
                f"that first, {clear}"
            )
        raise CouplingError(msg)
    if evanescent > 0.5:
        msg = f"PlanarInterface: {tunnels}"
    else:
        msg = (
            "PlanarInterface: the error of the normal-incidence coefficient is "
            f"estimated at {departure:.3g} of the incident energy, added up over the s "
            "and p parts of every plane wave: the light is too steep for it. Use "
            'model="fresnel", which gives each wave its own coefficient'
        )
        if isinstance(space, RadialGrid):
            msg += f", with the plane built on a Cartesian grid (FreeGrid): {radial}"
    warnings.warn(ObliqueInterfaceWarning(msg), skip_file_prefixes=PACKAGE_FILES)


# --------------------------------------------------------------------- spectral optics


def _known_calibration(  # noqa: PLR0911 - one return per known element type
    transfer: TransferFunction,
) -> tuple[SpectralCalibration, ...] | None:
    """Return the affine-phase record of a known optics element.

    - Returns: one record per factor (a chain gives one per member), or None for an
      unknown type.
    """
    if isinstance(transfer, Chain):
        records: list[SpectralCalibration] = []
        for member in transfer.elements:
            known = _known_calibration(member)
            if known is None:
                return None
            records.extend(known)
        return tuple(records)
    if isinstance(transfer, TaylorPhase):
        return (
            SpectralCalibration(
                False,
                False,
                transfer.wavelength,
                "TaylorPhase applies its coefficients as given",
            ),
        )
    if isinstance(transfer, Material):
        removes = transfer.wavelength is not None
        return (
            SpectralCalibration(
                False,
                removes,
                transfer.wavelength,
                "Material keeps beta0"
                + (" and removes the group delay at its wavelength" if removes else ""),
            ),
        )
    if isinstance(transfer, ChirpedMirror):
        return (
            SpectralCalibration(
                True,
                True,
                None,
                "ChirpedMirror data lack constant phase and delay",
            ),
        )
    if isinstance(transfer, GratingPair | PrismPair):
        return (
            SpectralCalibration(
                True,
                True,
                transfer.wavelength,
                f"{type(transfer).__name__} removes phase and group delay",
            ),
        )
    return None


def _phase_only(transfer: TransferFunction) -> bool | None:
    """Return whether a known optics model omits all loss.

    - Returns: True for a phase-only model, False for one with loss, None if unknown.
    """
    if isinstance(transfer, Chain):
        members = [_phase_only(member) for member in transfer.elements]
        if any(member is None for member in members):
            return None
        return all(members)
    if isinstance(transfer, TaylorPhase | GratingPair | PrismPair):
        return True
    if isinstance(transfer, Material):
        return not transfer.loss
    if isinstance(transfer, ChirpedMirror):
        return transfer.reflections < 0 or transfer.amplitude.size == 0
    return None


def _reconstruction(transfer: TransferFunction) -> bool:
    """Return whether a known optics element is a reconstruction operation.

    True for a negative material length or an inverse mirror phase, in the element or
    any member of a chain.
    """
    if isinstance(transfer, Chain):
        return any(_reconstruction(member) for member in transfer.elements)
    if isinstance(transfer, Material):
        return transfer.thickness < 0
    if isinstance(transfer, ChirpedMirror):
        return transfer.reflections < 0
    return False


@dataclass(frozen=True, eq=False)
class SpectralTransfer:
    """A frequency-only transfer function acting coherently on every sample.

    Adapts any :class:`solprop.optics.TransferFunction` -- ``Material``,
    ``ChirpedMirror``, ``GratingPair``, ``PrismPair``, ``TaylorPhase`` -- an
    :class:`solprop.optics.Chain` as one block whose factors commute among
    themselves only, or a compressor's response described by its callable and
    metadata. The response crosses to the stored spectrum through
    :func:`solprop.optics.stored_factor`. Losses are kept per frequency.

    Attributes
    ----------
    transfer : solprop.optics.TransferFunction
        The optics-convention response ``H(omega)``.
    efficiency : float, callable or None
        Power efficiency per frequency in [0, 1], applied as ``sqrt(efficiency)``
        on top of a **phase-only** model. None applies none.
    calibration : SpectralCalibration, tuple of SpectralCalibration or None
        The affine phase the element removes. None derives it from a known type
        and is refused for any other callable.
    predict_loss : bool
        Ask for a lossy prediction: refused for a phase-only model without an
        explicit `efficiency`. Default False.
    reconstruction : bool
        Declare a reconstruction (inverse) operation; negative material lengths and
        inverse mirror phases are detected and flagged regardless. Default False.
    """

    transfer: TransferFunction
    efficiency: float | _SpectralFunction | None = None
    calibration: SpectralCalibration | tuple[SpectralCalibration, ...] | None = None
    predict_loss: bool = False
    reconstruction: bool = False

    def _calibrations(self) -> tuple[SpectralCalibration, ...]:
        """Return the affine-phase records, derived or given."""
        if isinstance(self.calibration, SpectralCalibration):
            return (self.calibration,)
        if self.calibration is not None:
            return tuple(self.calibration)
        known = _known_calibration(self.transfer)
        if known is None:
            msg = (
                f"{type(self.transfer).__name__} is not a known optics element: give "
                "calibration=SpectralCalibration(...) saying which affine phase it "
                "removes"
            )
            raise CouplingError(msg)
        return known

    def apply(self, state: SpatialState) -> ElementResult:
        """Apply the transfer function.

        Parameters
        ----------
        state : SpatialState
            The input plane.

        Returns
        -------
        ElementResult
            The output plane and its report, with the calibration records.

        Raises
        ------
        CouplingError
            If a lossy prediction lacks its efficiency, an efficiency is given to a
            lossy model, an efficiency is outside [0, 1], or the calibration is
            missing.
        """
        calibrations = self._calibrations()
        phase_only = _phase_only(self.transfer)
        grid = state.grid
        band = _band(grid)
        factor = stored_factor(grid, self.transfer)
        if phase_only is None:
            occupied = np.any(state.spectrum != 0, axis=(0, 1))
            phase_only = bool(np.all(np.abs(np.abs(factor[occupied]) - 1) <= 8 * _EPS))
        if self.efficiency is not None:
            if not phase_only:
                msg = (
                    "the transfer function already carries loss; an efficiency on "
                    "top of it would count the loss twice"
                )
                raise CouplingError(msg)
            efficiency = np.real(
                _spectral_values(self.efficiency, grid.omega[band], "efficiency")
            )
            if np.any((efficiency < 0) | (efficiency > 1)):
                msg = "an efficiency is a power fraction in [0, 1]"
                raise CouplingError(msg)
            factor = factor.copy()
            factor[band] = factor[band] * np.sqrt(efficiency)
        elif self.predict_loss and phase_only:
            msg = (
                f"{type(self.transfer).__name__} is a phase-only model: a lossy "
                "prediction needs an explicit efficiency="
            )
            raise CouplingError(msg)
        if not np.all(np.isfinite(factor)) or np.max(np.abs(factor)) > 1 + 8 * _EPS:
            msg = "a passive transfer function is finite with |H| <= 1"
            raise CouplingError(msg)
        after = state.with_spectrum(factor[None, None, :] * state.spectrum)
        notes: tuple[str, ...] = ()
        if isinstance(self.transfer, Chain):
            notes = tuple(
                f"factor {number}: {member!r}"
                for number, member in enumerate(self.transfer.elements)
            )
        return _uniform_result(
            state,
            after,
            element=f"SpectralTransfer({type(self.transfer).__name__})",
            removed_bins=band & (factor == 0),
            extras=_Extras(
                calibration=calibrations,
                reconstruction=self.reconstruction or _reconstruction(self.transfer),
                notes=notes,
            ),
        )


# --------------------------------------------------------------------- free space


@dataclass(frozen=True, eq=False)
class FreeSpace:
    r"""Homogeneous propagation over a distance, :math:`e^{+ik_zL}` per frequency.

    :math:`k_z=\sqrt{(\omega n/c)^2-\kappa^2}` at each absolute frequency and
    transverse wave number, on the order-zero Hankel columns of a radial grid or the
    DFT columns of a Cartesian grid or a line. An affine frame term is removed from the
    whole field, :math:`e^{-i(\phi_f+\omega\tau_f)}`, so that the pulse stays in its
    window; the report records ``delay_removed`` and ``phase_removed`` and
    :func:`solprop.coupling.transport` adds them to the plane's reference.

    Without `output` the field stays on its grid, propagated exactly in its
    periodic (Cartesian) or Dirichlet (radial) representation. A column at angle
    :math:`\theta` moves its rays by :math:`L\tan\theta`; content whose rays leave
    the window would wrap (or reflect), which is the same condition as sampling the
    propagator's phase :math:`k_zL` below its Nyquist rate in :math:`\kappa`. Content
    beyond ``sampling_tolerance`` is refused, unless ``beyond_window='remove'``
    declares its removal, which is then reported as removed energy. A propagated
    field whose share in the window's outer band (the declared collar, or the outer
    tenth of each half-width) exceeds ``edge_tolerance`` is refused too: it is
    already meeting the periodic or reflecting edge, which the ray test does not
    see. With `output`,
    a plane of another radius or sampling is evaluated by chunked direct summation;
    the method is always the caller's explicit choice:

    - ``output_method='angular'`` sums the propagated source spectrum at the output
      nodes (:math:`\sum_j v_jH_jJ_0(k_j\rho)/2\pi` or the trigonometric
      interpolant), exact and nonparaxial, inside the source window only; the field
      must stay away from the source window's edge.
    - ``output_method='fresnel'`` evaluates the Fresnel integral of the source
      samples (zero outside the source window) at the output nodes with the
      paraxial kernel, radial
      :math:`\frac{k}{iL}e^{ikL}e^{ik\rho^2/2L}\int E\,e^{ikr^2/2L}J_0(k\rho r/L)r\,dr`,
      Cartesian separably, and on a line the one-dimensional
      :math:`\sqrt{\frac{k}{2\pi iL}}e^{ikL}\int E\,e^{ik(x-x')^2/2L}dx'`.
      It reaches any observation window; its paraxial phase
      bound :math:`k(\rho_{\max}+r_{\rm occ})^4/(8L^3)` is reported, and an
      undersampled kernel is refused.

    Significant evanescent content is refused rather than capped, unless an explicit
    `band_limit` removes it, with the removed energy reported.

    **Spacing of the output.** A grid of spacing :math:`\Delta x` holds transverse wave
    numbers up to :math:`\pi/\Delta x`. Steeper light has the right field at the nodes
    but is read there at another angle, and by every later element. Free space keeps
    each wave's transverse wave number, so the report's ``output_folded_share``, the
    share of the energy in waves beyond the output's limit in x or in y (on a radial
    grid, beyond its largest ``k_r``), is known from the input. An angular output warns
    above 1e-4 with an :class:`~solprop.exceptions.OutputSpacingWarning`, which names
    the spacing that holds the light, :math:`\lambda/(2\sin\theta)` for its steepest
    wave. A Fresnel output only reports the share: a coarse, distant screen, read for
    its profile alone, is ordinary use.

    **Light beside a Fresnel output.** A Fresnel output reaches any window and so can
    miss the beam. The light that falls outside its edges, half a spacing beyond its
    outermost nodes, is reported as removed, and its share of the energy that arrives
    as ``output_missed_share``. It is found from the source samples and the kernel,
    integrated in closed form over the output's window, so that the output's own
    sampling error does not enter: that stays in the approximation error. Above 1 % an
    :class:`~solprop.exceptions.OutputWindowWarning` says where the light is.

    **Delay.** Light at an angle arrives later than the one delay removed from the
    field, and its arrival is read modulo the time window. The report's
    ``delay_wrap_share`` is the share of the energy this gap moves out of the window:
    each column's own temporal profile, as it lies in the window at the input, is moved
    and dispersed by its delay :math:`L\,dk_z/d\omega-\tau_f`, the derivative taken at
    fixed transverse wave number, and what falls outside is counted. The Fresnel output
    uses its own kernel's :math:`k-\kappa^2/2k`. Above 1e-6 a
    :class:`~solprop.exceptions.WindowDelayWarning` is issued: the remedy is a longer
    time window or, if all the light is late together, a `frame_delay` at its arrival,
    about :math:`\beta_1L(1+\theta^2/2)`. The count covers the pulse's duration, chirp
    and place in the window, and so every gap of a chain; light that wrapped in an
    earlier gap is taken where the window shows it, the ringing in time of an angular
    band that `band_limit` or `beyond_window` cuts is not counted on its own, and other
    elements, a :class:`SpectralTransfer` among them, are not checked.

    Attributes
    ----------
    distance : float
        Propagation distance in m, finite; negative back-propagates and is flagged
        as a reconstruction.
    medium : solprop.spatial.SpatialMedium
        The homogeneous medium of the gap; must be the plane's medium (a change of
        medium is a :class:`PlanarInterface`).
    output : RadialGrid, FreeGrid, LineGrid or None
        Output plane of the same kind as the source, a line for a line
        (:mod:`solprop.grid`); None keeps the source grid.
    output_method : {'angular', 'fresnel'}
        How an `output` plane is evaluated. Default ``'angular'``.
    band_limit : float or None
        Largest retained propagation angle in rad, in (0, pi/2]; columns beyond it,
        and every nonpropagating column, are removed and reported. A column within
        1e-6 of grazing in the cosine lies at pi/2, so any limit smaller than pi/2 by
        more than about 1e-6 rad removes it; it carries no energy to report. None
        removes nothing.
    frame_delay : float or None
        Delay :math:`\tau_f` in s removed from the whole field; None removes the
        group delay of the medium at the grid's reference frequency,
        ``beta1(omega0) L``. :func:`solprop.coupling.transport` fills it from the
        plane's frame when it is given one.
    frame_phase : float
        Constant phase :math:`\phi_f` in rad removed with the delay. Default 0.
    evanescent_tolerance : float or None
        Largest admitted reference-measure share of nonpropagating content; None is
        the rounding budget of the transforms that formed the field. Backwards none is
        admitted. A column within 1e-6 of grazing in the cosine neither grows nor
        decays and is not counted.
    sampling_tolerance : float
        Largest admitted reference-measure share of content whose rays leave the
        window (same-grid and angular routes), of field at the source edge
        (angular output) and of aliased content (Fresnel output). Default 1e-6.
    edge_tolerance : float
        Largest admitted reference-measure share of the propagated field in the
        window's outer band on the same-grid route. Default 1e-4: on a radial
        window without a collar a Gaussian beam meets it when the window's radius
        is about 2.4 times its 1/e^2 radius, and the well-resolved transports of
        the coupling chapter stay at or below a few 1e-6.
    beyond_window : {'refuse', 'remove'}
        What to do with content whose rays leave the window over the distance:
        refuse it (the default), or remove it explicitly as an angular band,
        reported as ``removed`` with ``window_removed`` in the diagnostics.

    Examples
    --------
    >>> from solprop.coupling import FreeSpace
    >>> from solprop.spatial import SpatialMedium
    >>> FreeSpace(0.5, SpatialMedium(), beyond_window="remove").beyond_window
    'remove'
    """

    distance: float
    medium: SpatialMedium
    output: RadialGrid | FreeGrid | None = None
    output_method: Literal["angular", "fresnel"] = "angular"
    band_limit: float | None = None
    frame_delay: float | None = None
    frame_phase: float = 0.0
    evanescent_tolerance: float | None = None
    sampling_tolerance: float = 1e-6
    edge_tolerance: float = 1e-4
    beyond_window: Literal["refuse", "remove"] = "refuse"

    def _validate(self, state: SpatialState) -> None:
        """Check the element against the plane."""
        if not (math.isfinite(self.distance) and math.isfinite(self.frame_phase)):
            msg = (
                f"distance and frame_phase must be finite, got {self.distance!r} and "
                f"{self.frame_phase!r}"
            )
            raise CouplingError(msg)
        if self.frame_delay is not None and not math.isfinite(self.frame_delay):
            msg = f"frame_delay must be finite, got {self.frame_delay!r}"
            raise CouplingError(msg)
        if self.beyond_window not in ("refuse", "remove"):
            msg = f"beyond_window is 'refuse' or 'remove', got {self.beyond_window!r}"
            raise CouplingError(msg)
        if self.output_method not in ("angular", "fresnel"):
            msg = f"output_method is 'angular' or 'fresnel', got {self.output_method!r}"
            raise CouplingError(msg)
        if self.band_limit is not None and not 0 < self.band_limit <= math.pi / 2:
            msg = f"band_limit is an angle in (0, pi/2], got {self.band_limit!r}"
            raise CouplingError(msg)
        if not _same_medium(state.medium, self.medium, state.grid):
            msg = (
                "the gap's medium is not the plane's: a change of medium is a "
                "PlanarInterface, applied once"
            )
            raise CouplingError(msg)
        if self.output is not None and any(
            isinstance(self.output, kind) != isinstance(state.space, kind)
            for kind in (RadialGrid, LineGrid)
        ):
            msg = (
                "the output plane must be the same kind of grid as the source: give a "
                f"{type(state.space).__name__}, not a {type(self.output).__name__}"
            )
            raise CouplingError(msg)

    def _delay(self, state: SpatialState) -> float:
        """Return the delay removed from the whole field.

        - Returns: ``frame_delay``, or ``beta1(omega0) L`` in s.
        """
        return self._own_delay(state) if self.frame_delay is None else self.frame_delay

    def _own_delay(self, state: SpatialState) -> float:
        """Return the medium's group delay over the gap, ``beta1(omega0) L``, s."""
        reference = np.array([state.grid.omega0])
        index = float(np.real(self.medium.index(reference))[0])
        slope = float(np.real(self.medium.dindex_domega(reference))[0])
        return (index + reference[0] * slope) / C * self.distance

    def apply(self, state: SpatialState) -> ElementResult:
        """Propagate the plane.

        Parameters
        ----------
        state : SpatialState
            The input plane.

        Returns
        -------
        ElementResult
            The output plane and the report, whose diagnostics include
            ``delay_removed`` in s and ``phase_removed`` in rad.

        Raises
        ------
        CouplingError
            If the element is invalid, the medium is not the plane's, the field
            holds significant evanescent content, its rays wrap beyond the window,
            the propagated field fills the window's outer band on the same grid,
            the angular output leaves the source window, or the Fresnel kernel is
            undersampled.

        Warns
        -----
        WindowDelayWarning
            If the gap moves more than 1e-6 of the energy out of the time window.
        OutputSpacingWarning
            If more than 1e-4 of the energy is too steep for the spacing of an angular
            output.
        OutputWindowWarning
            If more than 1 % of the energy that arrives falls outside a Fresnel output.
        """
        self._validate(state)
        delay = self._delay(state)
        flux = _flux(state)
        measured_in = _measure(state, flux)
        kept, removed = self._limited(state, flux, measured_in)
        if self.output is not None and self.output_method == "fresnel":
            result = self._fresnel(state, kept, measured_in, removed, delay)
            self._check_arrival(result.report, self._own_delay(state))
            return result
        propagated, absorbed, window_removed, diagnostics = self._propagate(
            kept, flux, delay
        )
        removed += window_removed
        notes: tuple[str, ...] = ()
        result = propagated
        if self.output is None:
            self._check_edge(diagnostics["edge_share"])
        else:
            edge = _edge_share(propagated)
            if edge > self.sampling_tolerance:
                msg = (
                    f"the propagated field puts {edge:.3e} of itself at the source "
                    "window's edge, and the angular output treats the source as zero "
                    "beyond it: enlarge the source window, or evaluate this plane "
                    'with output_method="fresnel", which reaches any window'
                )
                raise CouplingError(msg)
            result = propagated.with_spectrum(
                _angular_output(propagated, self.output), space=self.output
            )
            diagnostics["output_edge_share"] = _edge_share(result)
            folded, finest = _folded(propagated, self.output)
            diagnostics["output_folded_share"] = folded
            if folded > _OUTPUT_FOLDED:
                self._warn_folded(folded, finest)
            notes = ("output plane by direct angular-spectrum summation",)
        diagnostics["delay_removed"] = delay
        diagnostics["phase_removed"] = self.frame_phase
        element = f"FreeSpace(L={self.distance:g} m)"
        measured_out = _measure(result, _flux(result))
        report = _report(
            element,
            measured_in,
            measured_out,
            specified_loss=absorbed,
            removed=removed,
            numerical_error=(
                0.0 if self.beyond_window == "remove" else diagnostics["wrap_share"]
            )
            * measured_in.energy,
            extras=_Extras(
                reconstruction=self.distance < 0, diagnostics=diagnostics, notes=notes
            ),
        )
        self._check_arrival(report, self._own_delay(state))
        return ElementResult(result, report)

    def _outside(
        self, state: SpatialState, flux: SpatialFlux, delay: float, *, paraxial: bool
    ) -> float:
        r"""Return the share of the energy the gap moves out of the time window.

        At fixed :math:`\kappa` the delay is :math:`L\,dk_z/d\omega=Lk'k/k_z` for the
        exact propagator and :math:`Lk'(1+\kappa^2/2k^2)` for the Fresnel kernel's
        :math:`k-\kappa^2/2k`, with :math:`k'=dk/d\omega`. A nonpropagating column
        carries no energy, and is given its bin's delay on the axis.

        - ``state``: the input plane, with the gap's absorption already applied.
        - ``flux``: the plane's measure, which weighs the amplitudes.
        - ``delay``: delay removed from the whole field, s.
        """
        grid, space = state.grid, state.space
        band = np.flatnonzero(_band(grid))
        # An envelope grid may store its one run of band bins in another order.
        band = band[np.argsort(grid.omega[band])]
        omega = grid.omega[band]
        index = np.real(_index(state.medium, grid)[band])
        slope = np.real(state.medium.dindex_domega(omega))
        axial = self.distance * (index + omega * slope) / C
        square = (index * omega / C) ** 2
        transverse = transverse_squares(space)
        weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)[band]

        def parts(columns: slice) -> tuple[np.ndarray, np.ndarray]:
            admittance = np.real(flux.admittance(columns))[:, band]
            measure = space.spectral_weights[columns, None] * weights * admittance
            # The stored spectrum is the conjugate of the optics-convention one.
            amplitudes = np.conj(state.spectrum[columns][:, :, band])
            amplitudes *= np.sqrt(measure)[:, None, :]
            # A glass can have no real index, square = 0, at a dark end of the band.
            ratio = np.zeros((amplitudes.shape[0], square.size))
            across = np.broadcast_to(transverse[columns, None], ratio.shape)
            np.divide(across, square, out=ratio, where=across < square)
            obliquity = 1 + ratio / 2 if paraxial else 1 / np.sqrt(1 - ratio)
            delays = (axial * obliquity)[:, None, :]
            return amplitudes, np.broadcast_to(delays, amplitudes.shape)

        return share_outside_window(parts, flux.chunks(), delay, grid.n_t * grid.dt)

    def _check_arrival(self, report: ElementReport, own: float) -> None:
        """Warn where the gap moves light out of the time window.

        - ``own``: the medium's group delay over the gap, s. Where another was removed,
          the caller chose it, perhaps to keep the phase ``k L``, and the message says
          how to read that phase.
        """
        share = report.diagnostics["delay_wrap_share"]
        if share <= _DELAY_WRAP:
            return
        msg = (
            f"{report.element}: {share:.3e} of the energy leaves the time window over "
            f"the gap, relative to the {report.diagnostics['delay_removed']:.4g} s it "
            "removes, so it wraps round the window and is read at a wrong time. Use a "
            "longer time window, or, if all the light is late together, a frame_delay "
            "at its arrival, about beta1 L (1 + theta^2 / 2) for light at an angle "
            "theta"
        )
        if not math.isclose(report.diagnostics["delay_removed"], own, rel_tol=1e-9):
            msg += (
                ". The spectrum stays exact. If only the phase k L is wanted, remove "
                "the arrival delay and read plane.absolute(), which restores the phase"
            )
        warnings.warn(WindowDelayWarning(msg), skip_file_prefixes=PACKAGE_FILES)

    def _warn_folded(self, share: float, finest: Sequence[float]) -> None:
        """Warn that the angular output's spacing folds the light to another angle.

        - ``share``: energy share in waves the output cannot hold.
        - ``finest``: the spacing that holds the light along each axis, m.
        """
        axes = ("the radius",) if isinstance(self.output, RadialGrid) else ("x", "y")
        needed = " and ".join(
            f"{spacing * 1e6:.3g} um in {axis}"
            for axis, spacing in zip(axes, finest, strict=False)  # a line has no y
            if math.isfinite(spacing)
        )
        msg = (
            f"FreeSpace(L={self.distance:g} m): {share:.3e} of the energy is too steep "
            "for the spacing of the output grid. The field at its nodes is right, but "
            "that light is read at another angle there and by every later element. "
            "Space the output's nodes below lambda / (2 sin(theta)) of the steepest "
            f"light, here {needed}"
        )
        warnings.warn(OutputSpacingWarning(msg), skip_file_prefixes=PACKAGE_FILES)

    def _warn_missed(
        self,
        element: str,
        share: float,
        state: SpatialState,
        samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
    ) -> None:
        """Warn that light falls outside the Fresnel output, and say where it is.

        - ``share``: the share of the energy that arrives.
        - ``state``, ``samples``: the source plane, and its field at the nodes.
        """
        space, output = state.space, self.output
        assert output is not None
        place, radius = _landing(state, samples, self.distance)
        at = "on the axis"
        remedy = "Widen the output grid until it holds the light"
        reach = engineering(float(np.max(_nodes(output)[0])), "m", 3)
        if not isinstance(space, RadialGrid):
            axes = ("x",) if isinstance(space, LineGrid) else ("x", "y")
            at = "at " + " and ".join(
                f"{axis} = {engineering(round(value / radius, 3) * radius, 'm')}"
                for axis, value in zip(axes, place, strict=False)
            )
            remedy += ", or turn the beam onto it with the tilt of an Alignment"
            if len(axes) == 2:
                reach_y = engineering(float(np.max(np.abs(_nodes(output)[1]))), "m", 3)
                reach = f"{reach} in x and {reach_y} in y"
        msg = (
            f"{element}: {share:.3g} of the energy that arrives falls outside the "
            f"output plane and is counted as removed. The light is centred {at} with "
            f"an rms radius of {engineering(radius, 'm')}, and the plane reaches "
            f"{reach} from its centre. {remedy}"
        )
        warnings.warn(OutputWindowWarning(msg), skip_file_prefixes=PACKAGE_FILES)

    def _check_edge(self, edge: float) -> None:
        """Refuse a same-grid result that fills the window's outer band."""
        if edge <= self.edge_tolerance:
            return
        # The wrap test follows rays per column; a field that has spread into the
        # outer band is already meeting the periodic (Cartesian) or reflecting
        # (radial) edge whatever its rays do next, so it is refused on its own.
        msg = (
            f"the propagated field puts {edge:.3e} of itself in the window's outer "
            f"band (edge_tolerance {self.edge_tolerance:.1e}), where the "
            "representation wraps or reflects it: enlarge the window"
            + (
                ", or declare the removal of content leaving it with "
                "beyond_window='remove'"
                if self.beyond_window == "refuse"
                else ""
            )
            + ', or evaluate a larger output plane with output_method="fresnel"'
        )
        raise CouplingError(msg)

    def _limited(
        self, state: SpatialState, flux: SpatialFlux, measured: _Measured
    ) -> tuple[SpatialState, float]:
        """Refuse evanescent content, or remove the declared angular band.

        A column at cutoff neither grows nor decays over a gap, so it is not refused,
        and it lies at 90 degrees for `band_limit`.

        - Returns: the retained plane and the physical energy removed, J.
        """
        content = _reference_content(state, flux)
        if self.band_limit is None:
            tolerance = self.evanescent_tolerance
            if tolerance is None:
                tolerance = 8 * state.space.n_columns * state.grid.n_omega * _EPS
            share = 0.0 if content.total == 0 else content.beyond_cutoff / content.total
            if share > tolerance or (self.distance < 0 and content.beyond_cutoff > 0):
                msg = (
                    f"the field puts {share:.3e} of its reference measure into "
                    "nonpropagating columns, which no forward plane carries; remove "
                    "them explicitly with band_limit= or widen the beam"
                )
                raise CouplingError(msg)
            return state, 0.0
        index = np.real(_index(state.medium, state.grid))
        reach = (index * state.grid.omega / C * math.sin(self.band_limit)) ** 2
        squares = _less_rounding(transverse_squares(state.space))
        keep = (squares[:, None] <= reach[None, :]) & _band(state.grid)[None, :]
        # A column beyond cutoff is never kept, whatever the angle: sin <= 1.
        kept = state.with_spectrum(keep[:, None, :] * state.spectrum)
        return kept, measured.energy - _measure(kept, flux).energy

    def _wavenumber(
        self, state: SpatialState, columns: slice
    ) -> Complex[np.ndarray, "n_chunk n_omega"]:
        """Return the longitudinal wave number of a chunk of columns.

        - Returns: :math:`k_z` in m^-1 with nonnegative imaginary part for a lossless
          medium (decay of a nonpropagating column), shape ``(n_chunk, n_omega)``; zero
          off band. At cutoff the root is a rounding error of either sign; its size is
          returned, real and above zero, so the wave keeps its magnitude and the ray
          test sees it at grazing.
        """
        grid = state.grid
        band = _band(grid)
        square = np.zeros(grid.n_omega, dtype=np.complex128)
        square[band] = (grid.omega[band] * _index(state.medium, grid)[band] / C) ** 2
        squares = transverse_squares(state.space)[columns, None]
        longitudinal = square[None, :] - squares
        # +0j keeps the principal root's branch at +i|k_z| on the cutoff side.
        root = np.sqrt(longitudinal + 0j)
        size, across = np.abs(root), np.sqrt(squares)
        at_cutoff = size <= CUTOFF_COSINE * across
        root = np.where(at_cutoff, np.maximum(size, _EPS * across), root)
        return np.where(band[None, :], root, 0.0)

    def _propagate(
        self, state: SpatialState, flux: SpatialFlux, delay: float
    ) -> tuple[SpatialState, float, float, dict[str, float]]:
        """Propagate the stored spectrum exactly on its own grid.

        - ``delay``: delay removed from the whole field, s.
        - Returns: the propagated plane, the energy absorbed by the medium in J, the
          energy removed beyond the window in J, and the wrap diagnostics.
        """
        grid = state.grid
        band = _band(grid)
        wrap = _WrapCount()
        beyond = np.zeros((state.space.n_columns, grid.n_omega), dtype=bool)
        for columns in flux.chunks():
            k_z = self._wavenumber(state, columns)
            beyond[columns] = wrap.add(state, columns, k_z, self.distance)
        share = wrap.share()
        window_removed = 0.0
        source = state
        if self.beyond_window == "remove":
            source = state.with_spectrum(~beyond[:, None, :] * state.spectrum)
            window_removed = (
                _measure(state, flux).energy - _measure(source, flux).energy
            )
        elif share > self.sampling_tolerance:
            msg = (
                f"{share:.3e} of the field travels beyond the window over "
                f"{self.distance:g} m (largest ray shift {wrap.max_ratio:.3g} "
                "half-widths) and would wrap: the propagator's phase is "
                "undersampled there. Enlarge the window"
                + (
                    ', evaluate this output plane with output_method="fresnel", '
                    "which reaches any window,"
                    if self.output is not None
                    else ", evaluate a larger output plane with output_method="
                    '"fresnel",'
                )
                + " or declare the angular band removal with beyond_window='remove'"
            )
            raise CouplingError(msg)
        spectrum = np.array(source.spectrum)
        attenuated = np.array(source.spectrum)
        for columns in flux.chunks():
            k_z = self._wavenumber(state, columns)
            # Optics exp(+i(k_z L - phi - omega tau)) crosses as its conjugate.
            exponent = -1j * np.conj(k_z) * self.distance + 1j * (
                grid.omega * delay + self.frame_phase
            )
            factor = np.where(band[None, :], np.exp(exponent), 1.0)
            spectrum[columns] *= factor[:, None, :]
            attenuated[columns] *= np.abs(factor)[:, None, :]
        absorbed = (
            _measure(source, flux).energy - _measure(source, flux, attenuated).energy
        )
        if np.all(np.imag(_index(state.medium, grid))[band] == 0):
            absorbed = 0.0
        propagated = state.with_spectrum(spectrum)
        diagnostics = {
            "wrap_share": share,
            "max_ray_shift_ratio": wrap.max_ratio,
            "edge_share": _edge_share(propagated),
            "window_removed": window_removed,
            "delay_wrap_share": self._outside(
                state.with_spectrum(attenuated), flux, delay, paraxial=False
            ),
        }
        return propagated, absorbed, window_removed, diagnostics

    def _fresnel(
        self,
        state: SpatialState,
        kept: SpatialState,
        measured_in: _Measured,
        removed: float,
        delay: float,
    ) -> ElementResult:
        """Evaluate the Fresnel integral of the source samples at the output nodes.

        - ``removed``: energy removed by the band limit, J.
        - ``delay``: delay removed from the whole field, s.
        """
        output = self.output
        assert output is not None
        if self.distance <= 0:
            msg = "the Fresnel output needs a positive distance"
            raise CouplingError(msg)
        grid = state.grid
        band = _band(grid)
        index = _index(state.medium, grid)
        flux = _flux(state)
        samples = _to_field(kept.space, kept.spectrum)
        real_index = np.real(index)
        occupied = _occupied(_node_content(kept.space, grid, real_index, samples))
        source_x, source_y = _nodes(kept.space)
        source_radius = np.hypot(source_x, source_y)
        reach = float(np.max(source_radius[occupied], initial=0.0))
        out_x, out_y = _nodes(output)
        out_reach = float(np.max(np.hypot(out_x, out_y)))
        wavenumber = real_index * grid.omega / C
        k_max = float(np.max(wavenumber[band], initial=0.0))
        spacing = max(_spacings(kept.space).values())
        # The integrand's local spatial frequency is the source's own transverse
        # wave number plus the kernel's chirp; content whose sum passes the nodes'
        # Nyquist rate aliases in the node rule.
        chirp = k_max * (reach + out_reach) / self.distance
        step = chirp * spacing
        aliased = _share_beyond(kept, real_index, math.pi / spacing - chirp)
        if aliased > self.sampling_tolerance:
            msg = (
                f"the Fresnel kernel's phase changes by {step:.3g} rad between source "
                f"nodes, and {aliased:.3e} of the field would alias with it; refine "
                "the source grid or move the plane further"
            )
            raise CouplingError(msg)
        bound = k_max * (reach + out_reach) ** 4 / (8 * self.distance**3)
        field_out = np.zeros(
            (output.n_columns, kept.n_pol, grid.n_omega), dtype=np.complex128
        )
        missed = np.zeros(grid.n_omega)
        for bin_index in np.flatnonzero(band):
            k = complex(index[bin_index]) * grid.omega[bin_index] / C
            missed[bin_index] = _missed_share(
                kept.space, output, samples[:, :, bin_index], k.real / self.distance
            )
            field_out[:, :, bin_index] = _fresnel_bin(
                kept.space, output, samples[:, :, bin_index], k, self.distance
            ) * np.exp(1j * (grid.omega[bin_index] * delay + self.frame_phase))
        result = kept.with_spectrum(_to_spectrum(output, field_out), space=output)
        measured_out = _measure(result, _flux(result))
        element = f"FreeSpace(L={self.distance:g} m, Fresnel output)"
        loss = np.exp(-np.imag(index) * grid.omega / C * self.distance)
        # What the band limit has removed is neither absorbed nor arrives.
        given = measured_in.spectrum if kept is state else _measure(kept, flux).spectrum
        arriving = given * loss**2
        outside = float(np.sum(arriving * missed))
        share = outside / float(np.sum(arriving)) if outside > 0 else 0.0
        if share > _OUTPUT_MISSED:
            self._warn_missed(element, share, kept, samples)
        attenuated = kept.with_spectrum(kept.spectrum * loss)
        late = self._outside(attenuated, flux, delay, paraxial=True)
        report = _report(
            element,
            measured_in,
            measured_out,
            specified_loss=float(np.sum(given * (1 - loss**2))),
            removed=removed + outside,
            extras=_Extras(
                diagnostics={
                    "fresnel_phase_bound": bound,
                    "kernel_phase_step": step,
                    "kernel_alias_share": aliased,
                    "output_edge_share": _edge_share(result),
                    "output_folded_share": _folded(kept, output)[0],
                    "output_missed_share": share,
                    "delay_removed": delay,
                    "phase_removed": self.frame_phase,
                    "delay_wrap_share": late,
                },
                notes=("paraxial Fresnel kernel from the source samples",),
            ),
        )
        return ElementResult(result, report)


class _WrapCount:
    """Accumulate the reference-measure share whose rays leave the window."""

    def __init__(self) -> None:
        """Start an empty count."""
        self.total = 0.0
        self.wrapped = 0.0
        self.max_ratio = 0.0

    def add(
        self,
        state: SpatialState,
        columns: slice,
        k_z: Complex[np.ndarray, "n_chunk n_omega"],
        distance: float,
    ) -> Bool[np.ndarray, "n_chunk n_omega"]:
        """Add a chunk of columns and return which of their bins leave the window.

        A column at angle theta moves its rays by ``L tan(theta) = L kappa / k_z``;
        beyond the window's half-width the periodic (Cartesian) or reflecting
        (radial) representation folds them back.

        - ``distance``: propagation distance in m.
        - Returns: True where a propagating column's rays move beyond the window's
          half-width, shape ``(n_chunk, n_omega)``.
        """
        grid = state.grid
        space = state.space
        weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
        index = np.real(_index(state.medium, grid))
        density = np.sum(np.abs(state.spectrum[columns]) ** 2, axis=1)
        content = space.spectral_weights[columns, None] * (weights * index) * density
        real = np.real(k_z)
        if isinstance(space, RadialGrid):
            ratios = [space.k_r[columns][:, None] / space.outer_radius]
        else:
            k_x = np.tile(space.k_x, space.n_y)[columns]
            k_y = np.repeat(space.k_y, space.n_x)[columns]
            half_x = space.n_x * float(space.x[1] - space.x[0]) / 2
            ratios = [np.abs(k_x)[:, None] / half_x]
            if not isinstance(space, LineGrid):  # which has k_y = 0 and no y edge
                half_y = space.n_y * float(space.y[1] - space.y[0]) / 2
                ratios.append(np.abs(k_y)[:, None] / half_y)
        ratio = np.zeros(content.shape)
        positive = real > 0
        for part in ratios:
            shift = np.divide(
                abs(distance) * np.broadcast_to(part, real.shape),
                real,
                out=np.zeros(real.shape),
                where=positive,
            )
            ratio = np.maximum(ratio, shift)
        occupied = content > _OCCUPIED * float(np.max(content, initial=0.0))
        self.total += float(np.sum(content))
        self.wrapped += float(np.sum(content[ratio > 1]))
        if np.any(occupied):
            self.max_ratio = max(self.max_ratio, float(np.max(ratio[occupied])))
        return ratio > 1

    def share(self) -> float:
        """Return the wrapped share.

        - Returns: share in [0, 1]; zero for a zero field.
        """
        return 0.0 if self.total == 0 else self.wrapped / self.total


def _share_beyond(
    state: SpatialState, index: Float[np.ndarray, " n_omega"], limit: float
) -> float:
    """Return the reference-measure share in columns beyond a transverse wave number.

    - ``limit``: transverse wave number in rad/m; a nonpositive limit counts every
      column.
    - Returns: share in [0, 1]; zero for a zero field.
    """
    grid = state.grid
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    density = np.sum(np.abs(state.spectrum) ** 2, axis=1)
    content = state.space.spectral_weights * np.sum((weights * index) * density, axis=1)
    total = float(np.sum(content))
    if total == 0:
        return 0.0
    beyond = transverse_squares(state.space) > max(limit, 0.0) ** 2
    if limit <= 0:
        beyond[:] = True
    return float(np.sum(content[beyond])) / total


def _folded(
    state: SpatialState, output: RadialGrid | FreeGrid
) -> tuple[float, list[float]]:
    """Measure the light too steep for an output grid's spacing.

    - ``state``: the plane whose spectrum the output is evaluated from.
    - Returns: the share of the energy beyond the output's largest transverse wave
      number along any axis; and, per axis (x and y, x on a line, or the radius), the
      spacing in m that holds all but 1e-6 of the energy, infinite for light along the
      normal alone.
    """
    space, flux = state.space, _flux(state)
    grid = state.grid
    scale = flux.energy_scale * fourier.energy_weights(
        grid.n_omega, grid.dt, kind=grid.kind
    )
    energy = np.zeros(space.n_columns)
    for columns in flux.chunks():
        density = column_flux(
            state.spectrum[columns],
            flux.admittance(columns),
            grid.omega,
            space,
            columns=columns,
        )
        energy[columns] = space.spectral_weights[columns] * (density @ scale)
    total = float(np.sum(energy))
    if isinstance(space, RadialGrid):
        assert isinstance(output, RadialGrid)
        sizes, limits = [np.asarray(space.k_r)], [float(np.max(output.k_r))]
    else:
        assert isinstance(output, FreeGrid)
        sizes = [np.abs(np.tile(space.k_x, space.n_y))]
        limits = [math.pi / float(output.x[1] - output.x[0])]
        if not isinstance(space, LineGrid):  # which has k_y = 0
            sizes.append(np.abs(np.repeat(space.k_y, space.n_x)))
            limits.append(math.pi / float(output.y[1] - output.y[0]))
    if total == 0:
        return 0.0, [math.inf] * len(sizes)
    beyond = np.zeros(space.n_columns, dtype=bool)
    finest = []
    for size, limit in zip(sizes, limits, strict=True):
        # A grid of the source's own spacing holds its last column, to rounding.
        beyond |= size > limit * (1 + 1e-9)
        order = np.argsort(size)
        within = np.cumsum(energy[order])
        steepest = size[order][np.searchsorted(within, (1 - 1e-6) * within[-1])]
        finest.append(math.pi / steepest if steepest > 0 else math.inf)
    return float(np.sum(energy[beyond])) / total, finest


def _spacings(space: RadialGrid | FreeGrid) -> dict[str, float]:
    """Return the largest spacing in m between neighbouring nodes along each axis.

    - Returns: x and y, x alone on a line, or the radius.
    """
    if isinstance(space, RadialGrid):
        return {"the radius": float(np.max(np.diff(np.concatenate([[0.0], space.r]))))}
    spacings = {"x": float(space.x[1] - space.x[0])}
    if not isinstance(space, LineGrid):
        spacings["y"] = float(space.y[1] - space.y[0])
    return spacings


def _angular_output(
    state: SpatialState, output: RadialGrid | FreeGrid
) -> Complex[np.ndarray, "n_out n_pol n_omega"]:
    r"""Sum a stored spectrum at another grid's nodes and transform it there.

    Radial: :math:`E(\rho)=\sum_jv_jH_jJ_0(k_j\rho)/2\pi`, the QDHT inverse
    evaluated off its nodes. Cartesian: the trigonometric interpolant with its
    first-sample origin, the Nyquist column split symmetrically. Nodes outside the
    source window are zero. The kernel is built in blocks of output nodes; no
    transverse-by-transverse-by-frequency array is formed.
    """
    space = state.space
    spectrum = state.spectrum
    flat = spectrum.reshape(spectrum.shape[0], -1)
    if isinstance(space, RadialGrid):
        assert isinstance(output, RadialGrid)
        rho = np.asarray(output.r)
        samples = np.zeros((rho.size, flat.shape[1]), dtype=np.complex128)
        scale = space.spectral_weights / (2 * math.pi)
        block = max(1, _CHUNK // space.n_r)
        for start in range(0, rho.size, block):
            part = rho[start : start + block]
            kernel = j0(np.outer(part, space.k_r)) * scale[None, :]
            values = kernel @ flat
            samples[start : start + block] = np.where(
                (part < space.outer_radius)[:, None], values, 0.0
            )
        field_out = samples.reshape(rho.size, *spectrum.shape[1:])
        return _to_spectrum(output, field_out)
    assert isinstance(output, FreeGrid)
    kernel_x = _interpolant(space.x, space.k_x, output.x)
    # A line's one y sample carries k_y = 0, whose interpolant is one.
    kernel_y = (
        np.ones((1, 1), dtype=np.complex128)
        if isinstance(space, LineGrid)
        else _interpolant(space.y, space.k_y, output.y)
    )
    cube = spectrum.reshape(space.n_y, space.n_x, -1)
    n_inner = cube.shape[2]
    block = max(1, _CHUNK // max(1, space.n_y * output.n_x))
    result = np.zeros((output.n_y, output.n_x, n_inner), dtype=np.complex128)
    for start in range(0, n_inner, block):
        part = cube[:, :, start : start + block]
        along_x = np.einsum("yxp,xq->yqp", part, kernel_x)
        result[:, :, start : start + block] = np.einsum(
            "yqp,yr->rqp", along_x, kernel_y
        )
    field_out = result.reshape(output.n_columns, *spectrum.shape[1:]) / space.n_columns
    return _to_spectrum(output, field_out)


def _interpolant(
    axis: Float[np.ndarray, " n_source"],
    frequencies: Float[np.ndarray, " n_source"],
    target: Float[np.ndarray, " n_target"],
) -> Complex[np.ndarray, "n_source n_target"]:
    """Return the trigonometric interpolation kernel of one periodic axis.

    - ``axis``: source sample positions in m, uniform, shape ``(n_source,)``.
    - ``frequencies``: their DFT angular frequencies in rad/m, FFT order.
    - ``target``: output positions in m, shape ``(n_target,)``.
    - Returns: ``exp(i k (x' - x_0))``, zero for outputs outside the source period; the
      Nyquist row of an even axis is the cosine, so a real field stays real.
    """
    origin = float(axis[0])
    spacing = float(axis[1] - axis[0])
    offset = target - origin
    kernel = np.exp(1j * np.outer(frequencies, offset))
    count = axis.size
    if count % 2 == 0:
        kernel[count // 2] = np.cos(frequencies[count // 2] * offset)
    inside = (offset >= -spacing / 2) & (offset < count * spacing - spacing / 2)
    return kernel * inside[None, :]


def _fresnel_bin(
    source: RadialGrid | FreeGrid,
    output: RadialGrid | FreeGrid,
    samples: Complex[np.ndarray, "n_source n_pol"],
    wavenumber: complex,
    distance: float,
) -> Complex[np.ndarray, "n_target n_pol"]:
    r"""Evaluate the paraxial Fresnel integral at one frequency.

    Optics convention, crossed to the stored samples by conjugating the kernel:
    radial :math:`\frac{k}{iL}e^{ikL}e^{ik\rho^2/2L}\sum_m\frac{v_m}{2\pi}E_m
    e^{ikr_m^2/2L}J_0(k\rho r_m/L)`, Cartesian
    :math:`\frac{k}{2\pi iL}e^{ikL}\sum_nE_ne^{ik|\boldsymbol\rho-\mathbf r_n|^2/2L}
    \Delta A`, separable in x and y, and on a line
    :math:`\sqrt{k/2\pi iL}\,e^{ikL}\sum_nE_ne^{ik(x-x_n)^2/2L}\Delta x`, its integral
    over y for a field uniform in y. The real part of ``k`` sets the phases and
    the imaginary part attenuates through ``exp(ikL)`` only.

    - ``wavenumber``: :math:`k = \omega n / c` in m^-1.
    - ``distance``: positive distance in m.
    """
    k = wavenumber.real
    prefactor = (wavenumber / (1j * distance)) * np.exp(1j * wavenumber * distance)
    common = np.conj(prefactor)
    if isinstance(source, RadialGrid):
        assert isinstance(output, RadialGrid)
        rho = np.asarray(output.r)
        weights = source.radial_weights / (2 * math.pi)
        chirp_in = np.exp(-1j * k * source.r**2 / (2 * distance))
        inner = samples * (weights * chirp_in)[:, None]
        values = np.zeros((rho.size, samples.shape[1]), dtype=np.complex128)
        block = max(1, _CHUNK // source.n_r)
        for start in range(0, rho.size, block):
            part = rho[start : start + block]
            kernel = j0(np.outer(part, source.r) * (k / distance))
            values[start : start + block] = kernel @ inner
        chirp = np.exp(-1j * k * rho**2 / (2 * distance))
        return common * chirp[:, None] * values
    assert isinstance(output, FreeGrid)
    assert isinstance(source, FreeGrid)
    phase = k / (2 * distance)
    kernel_x = np.exp(-1j * phase * np.subtract.outer(output.x, source.x) ** 2)
    if isinstance(source, LineGrid):
        # The square root, too, is taken in the optics convention and then conjugated.
        root = np.sqrt(wavenumber / (2j * math.pi * distance))
        scale = np.conj(root * np.exp(1j * wavenumber * distance))
        return scale * float(source.spatial_weights[0]) * (kernel_x @ samples)
    kernel_y = np.exp(-1j * phase * np.subtract.outer(output.y, source.y) ** 2)
    area = float(source.spatial_weights[0])
    plane = samples.reshape(source.n_y, source.n_x, -1)
    values = np.einsum("ry,yxp,qx->rqp", kernel_y, plane, kernel_x, optimize=True)
    scale = common / (2 * math.pi) * area
    return scale * values.reshape(output.n_columns, -1)


def _missed_share(
    source: RadialGrid | FreeGrid,
    output: RadialGrid | FreeGrid,
    samples: Complex[np.ndarray, "n_source n_pol"],
    rate: float,
) -> float:
    r"""Return the share of one frequency's Fresnel field outside an output's window.

    The Fresnel integral is the Fourier (Hankel) transform of the source samples times
    :math:`e^{ikr^2/2L}`, read at :math:`\kappa=k\rho/L`. The integral of its squared
    modulus over the window is therefore a quadratic form in the source samples, exact
    for any count of output nodes: with :math:`\sin(h(x_n-x_m))/\pi(x_n-x_m)` between
    two nodes along an axis, ``h`` the window's half-width in :math:`\kappa`, and with
    Lommel's integral of :math:`J_0(b_m\rho)J_0(b_n\rho)\rho` in a circle.

    - ``samples``: the stored field at the source's nodes.
    - ``rate``: :math:`k/L` in m^-2; zero where the medium has no real index.
    - Returns: the share in [0, 1]; zero for a dark frequency.
    """
    total = float(np.sum(np.abs(samples) ** 2))
    if total == 0 or rate <= 0:
        return 0.0
    if isinstance(source, RadialGrid):
        assert isinstance(output, RadialGrid)
        weights, edge = source.radial_weights, output.outer_radius
        chirped = samples * np.exp(-0.5j * rate * source.r**2)[:, None]
        size = rate * np.asarray(source.r)
        zero, one = j0(size * edge), j1(size * edge)
        above = np.outer(size * one, zero)
        apart = np.subtract.outer(size**2, size**2)
        np.fill_diagonal(apart, 1.0)
        within = edge * (above - above.T) / apart
        np.fill_diagonal(within, edge**2 / 2 * (zero**2 + one**2))
        part = weights[:, None] * chirped
        held = float(np.real(np.sum(np.conj(part) * (within @ part))))
        held *= rate**2 / (2 * math.pi)
        total = float(np.sum(weights[:, None] * np.abs(samples) ** 2))
    else:
        assert isinstance(output, FreeGrid)
        x, y = _nodes(source)
        chirped = samples * np.exp(-0.5j * rate * (x**2 + y**2))[:, None]
        chirped = chirped.reshape(source.n_y, source.n_x, -1)
        part = _band_part(chirped, 1, source.x, output.x, rate)
        if not isinstance(source, LineGrid):
            part = _band_part(part, 0, source.y, output.y, rate)
        held = float(np.real(np.sum(np.conj(chirped) * part)))
    return min(max(1 - held / total, 0.0), 1.0)


def _band_part(
    values: Complex[np.ndarray, "n_y n_x n_pol"],
    along: int,
    nodes: Float[np.ndarray, " n_source"],
    window: Float[np.ndarray, " n_target"],
    rate: float,
) -> Complex[np.ndarray, "n_y n_x n_pol"]:
    """Return the part of chirped samples whose Fresnel field lies in a window.

    The convolution with the window's sinc along one axis, on twice its length so that
    it does not wrap.

    - ``along``: the axis of `values` that `nodes` counts.
    - ``window``: the output's nodes in m; its edges are half a spacing beyond them.
    - ``rate``: ``k / L`` in m^-2.
    """
    count, shape = nodes.size, [1, 1, 1]
    spacing, cell = float(nodes[1] - nodes[0]), float(window[1] - window[0])
    # A window wider than the period of the samples' spectrum holds it once.
    held = min(rate * window.size * cell * spacing / (2 * math.pi), 1.0)
    taps = np.fft.fft(held * np.sinc(held * np.fft.fftfreq(2 * count, 0.5 / count)))
    shape[along] = count
    centre = rate * (window[0] + window[-1]) / 2
    turn = np.exp(1j * centre * nodes).reshape(shape)
    spectrum = np.fft.fft(values * turn, 2 * count, axis=along)
    shape[along] = 2 * count
    longer = np.fft.ifft(spectrum * taps.reshape(shape), axis=along)
    return np.take(longer, np.arange(count), axis=along) / turn


def _landing(
    state: SpatialState,
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"],
    distance: float,
) -> tuple[tuple[float, float], float]:
    """Return where a plane's light lands after a Fresnel gap, and its rms radius.

    A column of the chirped samples' spectrum is the light that lands at one place, so
    neither depends on the output plane.

    - ``samples``: the stored field at the nodes.
    - Returns: the centroid's x and y, and the root-mean-square distance from it, m.
    """
    space, grid = state.space, state.grid
    band = _band(grid)
    index = np.real(_index(state.medium, grid))
    x, y = _nodes(space)
    wavenumber = index * grid.omega / C * band
    chirp = np.exp(np.outer(x**2 + y**2, -0.5j * wavenumber / distance))
    spectrum = _to_spectrum(space, samples * chirp[:, None, :])
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind) * index
    content = space.spectral_weights[:, None] * weights
    content = content * np.sum(np.abs(spectrum) ** 2, axis=1)
    reach = np.zeros(grid.n_omega)
    np.divide(distance, wavenumber, out=reach, where=wavenumber > 0)
    total = float(np.sum(content))
    second = np.sum(content * reach**2, axis=1) @ transverse_squares(space) / total
    if isinstance(space, RadialGrid):
        return (0.0, 0.0), math.sqrt(second)
    # The stored spectrum is the conjugate, whose wave numbers have the other sign.
    first = -np.sum(content * reach, axis=1) / total
    place = (
        float(first @ np.tile(space.k_x, space.n_y)),
        float(first @ np.repeat(space.k_y, space.n_x)),
    )
    return place, math.sqrt(max(second - place[0] ** 2 - place[1] ** 2, 0.0))
