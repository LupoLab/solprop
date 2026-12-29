# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The record a linear element acts on, and what it returns (SEP 31 §4.6).

:class:`SpatialState` is a radial, Cartesian or line spectrum with its temporal grid,
homogeneous medium and oriented local frame; :func:`plane_state` makes one of a
:class:`~solprop.coupling.plane.FieldPlane`. An element, anything with the ``apply`` of
:class:`Element`, returns an :class:`ElementResult`: the new state and its
:class:`ElementReport`, with the :class:`ScreenCertificate` of a thin screen and the
:class:`SpectralCalibration` of each frequency-only factor.

:mod:`solprop.coupling.elements` states the conventions and exports these names beside
the elements.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol, runtime_checkable

import numpy as np
from jaxtyping import Complex, Float
from numpy.typing import ArrayLike

from solprop.coupling.plane import FieldPlane, finite_copy
from solprop.exceptions import CouplingError
from solprop.fourier import spectrum_to_internal
from solprop.grid import FreeGrid, LineGrid, RadialGrid, TimeGrid
from solprop.spatial import SpatialMedium

__all__ = [
    "FRAME_TOLERANCE",
    "Element",
    "ElementReport",
    "ElementResult",
    "ScreenCertificate",
    "SpatialState",
    "SpectralCalibration",
    "plane_state",
]

FRAME_TOLERANCE = 1e-12
"""Orthonormality tolerance of a local frame and of a declared direction."""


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
        band = self.grid.active_mask & (self.grid.omega > 0)
        if np.any(spectrum[:, :, ~band]):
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
        held = finite_copy(self.held, float, "a spatial state's held shift", (2,))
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
        or np.max(np.abs(values @ values.T - np.eye(3))) > FRAME_TOLERANCE
        or np.linalg.det(values) <= 0
    ):
        msg = (
            "a local frame is a right-handed orthonormal 3x3 array whose rows are "
            "the x, y and forward directions"
        )
        raise CouplingError(msg)
    values.setflags(write=False)
    return values


def plane_state(plane: FieldPlane) -> SpatialState:
    """Return the internal spatial state of a radial, Cartesian or line plane.

    Parameters
    ----------
    plane : solprop.coupling.plane.FieldPlane
        A radial, Cartesian or line plane with its medium.

    Returns
    -------
    SpatialState
        Its internal-convention spectrum on its grids, medium and local frame, with the
        shift it holds.

    Raises
    ------
    CouplingError
        If the plane holds guide coefficients or slab amplitudes, or has no medium.
    """
    if plane.kind in ("modal", "general_modal"):
        msg = (
            f"a {plane.kind} plane holds guide coefficients, not a field on a "
            "transverse grid: synthesise the guide's exit field with Outcouple "
            "before transporting it"
        )
        raise CouplingError(msg)
    space = plane.basis.space
    if plane.kind not in ("radial", "cartesian") or space is None:
        msg = (
            "transport takes a radial, Cartesian or line plane, got a "
            f"{plane.kind} plane"
        )
        raise CouplingError(msg)
    if plane.medium is None:
        msg = (
            "transport needs the plane's medium: read a run's plane with "
            "field_plane(..., source=simulation) and a plane file with "
            "load_field_plane(path, medium=...), or build the plane with its medium"
        )
        raise CouplingError(msg)
    geometry = plane.geometry
    frame = np.array([geometry.x_axis, geometry.y_axis, geometry.normal])
    internal = spectrum_to_internal(plane.samples, kind=plane.grid.kind)
    return SpatialState(plane.grid, space, internal, plane.medium, frame, geometry.held)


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
