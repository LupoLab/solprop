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
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, get_args

import numpy as np
from jaxtyping import Bool, Complex, Float
from numpy.typing import ArrayLike

from solprop import fourier
from solprop._validation import PACKAGE_FILES
from solprop.constants import C
from solprop.coupling._measure import (
    OCCUPIED,
    ReferenceContent,
    ReportExtras,
    band_index,
    band_mask,
    close_report,
    edge_share,
    measure_energy,
    node_content,
    node_positions,
    node_spacings,
    occupied_nodes,
    plane_flux,
    reference_content,
    round_trip_error,
    same_medium,
    to_field,
    to_spectrum,
    translated,
)
from solprop.coupling.flux import equal_flux_frame, polarised_weights
from solprop.coupling.free_space import FreeSpace
from solprop.coupling.interface import (
    EVANESCENT_REMEDY,
    InterfaceModel,
    cross_interface,
    interface_index,
    normal_departure,
    refuse_absorption,
)
from solprop.coupling.state import (
    FRAME_TOLERANCE,
    Element,
    ElementReport,
    ElementResult,
    ScreenCertificate,
    SpatialState,
    SpectralCalibration,
)
from solprop.crystal.face import inhomogeneity
from solprop.exceptions import (
    CouplingError,
    ObliqueInterfaceWarning,
    OutputError,
    SlitWidthWarning,
)
from solprop.grid import FreeGrid, LineGrid, RadialGrid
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
_OBLIQUE_DEPARTURE = 0.01
"""Error of the normal-incidence coefficient, over the input, above which it warns."""
_SLIT_WIDTH = 0.05
"""Relative error of the light a slit passes on its grid above which it warns."""
_SLIT_SAMPLES = 64
"""Samples per node spacing that the light through a soft slit is judged against."""
_SLIT_ROUNDING = 1e-6
"""Share of the node spacing by which a hard slit's edges give way to rounding."""

_Positions = Float[np.ndarray, " n_nodes"]
_Band = Float[np.ndarray, " n_band"]
_Transmission = Callable[[_Positions, _Positions, _Band], ArrayLike]
"""A field transmission ``T(x, y, omega)`` in the optics convention.

Positions in m, shape ``(n_nodes,)``; positive in-band angular frequencies in rad/s,
shape ``(n_band,)``. The result broadcasts to ``(n_nodes, n_band)``.
"""

_SpectralFunction = Callable[[Float[np.ndarray, " n_band"]], ArrayLike]
"""A function of positive angular frequency in rad/s, shape ``(n_band,)``."""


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
    try:
        array = np.asarray(result, dtype=np.complex128)
    except (TypeError, ValueError) as error:
        msg = f"{name} is a number or an array of them, got {result!r}"
        raise CouplingError(msg) from error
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


def _real_spectral_values(
    values: float | _SpectralFunction, omega: Float[np.ndarray, " n_band"], name: str
) -> Float[np.ndarray, " n_band"]:
    """Evaluate a real quantity on the band, as :func:`_spectral_values` does.

    The product of an amplitude and its conjugate has an imaginary part of rounding.
    """
    array = _spectral_values(values, omega, name)
    if np.any(np.abs(np.imag(array)) > 8 * np.finfo(float).eps * np.abs(array)):
        msg = f"{name} must be real"
        raise CouplingError(msg)
    return np.real(array)


def _check_model_error(model_error: float) -> None:
    """Refuse a model-error budget outside (0, 1)."""
    if not (math.isfinite(model_error) and 0 < model_error < 1):
        msg = f"model_error is a required budget in (0, 1), got {model_error!r}"
        raise CouplingError(msg)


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
      transmitting, along each axis of :func:`node_spacings`; zero if there are none.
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
    for later, earlier, both in pairs[: len(node_spacings(space))]:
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
    band = band_mask(state.grid)
    index = np.real(band_index(state.medium, state.grid))
    samples = to_field(state.space, state.spectrum)
    occupied = occupied_nodes(node_content(state.space, state.grid, index, samples))
    axes = node_spacings(state.space)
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
    after = state.with_spectrum(to_spectrum(state.space, factor[:, None, :] * samples))
    flux = plane_flux(state)
    measured_in = measure_energy(state, flux)
    measured_out = measure_energy(after, flux)
    # Numerical and domain error: the synthesis round trip, plus the field at the
    # window's edge before and after, which the representation may wrap or clip.
    numerical = round_trip_error(state) + edge_share(state) + edge_share(after)
    content_in, content_out = (
        reference_content(plane, flux) for plane in (state, after)
    )
    certificate = _screen_certificate(
        content_in,
        content_out,
        measured_in.energy,
        model_error=model_error,
        numerical=numerical,
    )
    local_loss = 0.0 if phase_only else content_in.total - content_out.total
    report = close_report(
        element,
        measured_in,
        measured_out,
        specified_loss=local_loss,
        numerical_error=numerical * measured_in.energy,
        extras=ReportExtras(
            certificate=certificate, diagnostics={"phase_step": step}, notes=notes
        ),
    )
    return ElementResult(after, report)


def _screen_certificate(
    before: ReferenceContent,
    after: ReferenceContent,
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
        positive angular frequency in rad/s returning it per band bin. The real part
        of a complex value is taken, so that a function may use a glass's complex
        index; the glass's absorption is not applied.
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
        band = band_mask(state.grid)
        omega = state.grid.omega[band]
        # An index of a glass that absorbs is complex, and so is a focal length from it.
        focal = np.real(_spectral_values(self.focal_length, omega, "focal_length"))
        if np.any(focal == 0):
            msg = "a thin lens needs a nonzero focal length on every band bin"
            raise CouplingError(msg)
        wavenumber = np.real(band_index(state.medium, state.grid))[band] * omega / C
        x, y = node_positions(state.space)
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
            element=self.label,
            model_error=self.model_error,
            phase_only=True,
            gradient=gradient,
        )

    @property
    def label(self) -> str:  # numpydoc ignore=RT01
        """The lens's name in reports and warnings."""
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
        x, y = node_positions(state.space)
        if self.shape is None and self.extent is not None:
            msg = "extent is an ellipse's or a rectangle's; a circle has a radius"
            raise CouplingError(msg)
        if self.shape is None:
            distance = np.hypot(x - at[0], y - at[1])
            try:
                weight = aperture_profile(distance, self.radius, self.edge, self.kind)
            except OutputError as error:
                raise CouplingError(str(error)) from error
        else:
            weight = self._shaped_weight(isinstance(state.space, RadialGrid), x, y, at)
        amplitude = np.sqrt(weight) if self.weighting == "quadrature" else weight
        n_band = int(np.sum(band_mask(state.grid)))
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
            element=self.label,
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

    @property
    def label(self) -> str:  # numpydoc ignore=RT01
        """The aperture's name in reports and warnings."""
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
        kept = int(np.count_nonzero(row > OCCUPIED))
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

    def __post_init__(self) -> None:
        """Take a copy of samples, which the caller may change later."""
        if not callable(self.transmission):
            object.__setattr__(self, "transmission", np.array(self.transmission))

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
        band = band_mask(state.grid)
        omega = state.grid.omega[band]
        n_nodes = state.space.n_columns
        if callable(self.transmission):
            if isinstance(state.space, RadialGrid):
                values = _symmetric_transmission(
                    self.transmission, state.space, omega, "TransmissionMask"
                )
            else:
                x, y = node_positions(state.space)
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
            flux = plane_flux(state)
            measured = measure_energy(state, flux)
            return ElementResult(
                state, close_report("Alignment(none)", measured, measured)
            )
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
            band = band_mask(state.grid)
            index = np.real(band_index(state.medium, state.grid))[band]
            wavenumber = index * state.grid.omega[band] / C
            x, y = node_positions(space)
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
        spectrum, wrapped = translated(current, self.displacement, "Alignment")
        moved = current.with_spectrum(spectrum)
        flux = plane_flux(state)
        measured_in = measure_energy(state, flux)
        measured_out = measure_energy(moved, flux)
        label = f"Alignment(displacement={self.displacement} m, tilt={self.tilt} rad)"
        if result is None:
            extras = ReportExtras(diagnostics={"wrapped_share": wrapped})
            report = close_report(label, measured_in, measured_out, extras=extras)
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
    extras: ReportExtras | None = None,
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
    measured_in = measure_energy(before, plane_flux(before))
    measured_out = measure_energy(after, plane_flux(after))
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
    report = close_report(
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
    stored[band_mask(state.grid)] = fourier.to_internal(jones)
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
    space, flux = state.space, plane_flux(state)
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
        omega = state.grid.omega[band_mask(state.grid)]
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
        band = band_mask(state.grid)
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
        if float(incident @ outgoing) > 1 - FRAME_TOLERANCE:
            msg = "a mirror changes the propagation direction: outgoing == incident"
            raise CouplingError(msg)
        if (
            abs(float(s_axis @ incident)) > FRAME_TOLERANCE
            or abs(float(s_axis @ outgoing)) > FRAME_TOLERANCE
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
        if float(frame[2] @ incident) < 1 - FRAME_TOLERANCE:
            msg = "the plane does not propagate along the mirror's incident direction"
            raise CouplingError(msg)
        p_out = np.cross(s_axis, outgoing)
        rotation = self._rotation(frame)
        omega = state.grid.omega[band_mask(state.grid)]
        r_p = _spectral_values(self.reflectivity_p, omega, "reflectivity_p")
        r_s = _spectral_values(self.reflectivity_s, omega, "reflectivity_s")
        diagonal = np.zeros((omega.size, 2, 2), dtype=np.complex128)
        diagonal[:, 0, 0] = r_p
        diagonal[:, 1, 1] = r_s
        jones = np.einsum("ba,kbc,cd->kad", rotation, diagonal, rotation)
        _check_passive_jones(jones, "Mirror")
        image = self.image(frame)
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
            extras=ReportExtras(notes=("p = s x k for both beams; no conjugation",)),
        )

    def _rotation(self, frame: Float[np.ndarray, "3 3"]) -> Float[np.ndarray, "2 2"]:
        """Return the incoming p and s directions, the rows, on a frame's x and y."""
        incident, _, s_axis = self._geometry()
        p_in = np.cross(s_axis, incident)
        return np.array(
            [[p_in @ frame[0], p_in @ frame[1]], [s_axis @ frame[0], s_axis @ frame[1]]]
        )

    def image(self, frame: Float[np.ndarray, "3 3"]) -> Float[np.ndarray, "2 2"]:
        """Return the map of positions, on a frame's x and y, that reverses p.

        Parameters
        ----------
        frame : numpy.ndarray
            The incoming plane's local frame, shape ``(3, 3)``, the rows its axes
            (:attr:`SpatialState.frame`).

        Returns
        -------
        numpy.ndarray
            The mirror's reflection of a position across the beam, shape ``(2, 2)``.
        """
        rotation = self._rotation(frame)
        return rotation.T @ np.diag([-1.0, 1.0]) @ rotation


def _mirror_flips(
    space: FreeGrid, image: Float[np.ndarray, "2 2"]
) -> tuple[bool, bool]:
    """Return which of the grid's axes, x and y, a mirror image reverses.

    - ``image``: the 2x2 position map, ``diag(-1, 1)`` or ``diag(1, -1)`` to rounding.
    """
    signs = np.round(np.diag(image))
    if np.max(np.abs(image - np.diag(signs))) > FRAME_TOLERANCE:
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
        if not same_medium(state.medium, self.first, grid):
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
            plane_flux(state),
            SpatialFlux.resolve(grid, state.space, self.second, z=0.0),
        )
        measured_in = measure_energy(state, fluxes[0])
        first, second = (
            interface_index(band_index(medium, grid), measured_in.spectrum, grid, side)
            for medium, side in ((self.first, "first"), (self.second, "second"))
        )
        refuse_absorption(state.spectrum, fluxes[0], (first, second))
        if self.model == "normal":
            return self._normal(state, fluxes, np.real(first), np.real(second))
        crossing = cross_interface(
            state.spectrum, fluxes[0], (np.real(first), np.real(second)), self.model
        )
        after = state.with_spectrum(crossing.spectrum, medium=self.second)
        report = close_report(
            f"PlanarInterface({self.model})",
            measured_in,
            measure_energy(after, fluxes[1]),
            specified_loss=crossing.reflected,
            extras=ReportExtras(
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
            extras=ReportExtras(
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
    # Less than this the oblique models admit, or name the same remedy themselves.
    also = (
        ". Both oblique models refuse light that is evanescent in the first medium: "
        f"remove that first, {EVANESCENT_REMEDY}"
        if evanescent > 1e-12
        else ""
    )
    if isinstance(space, RadialGrid):
        also = (
            ", with the plane built on a Cartesian grid (FreeGrid): a radial plane "
            f"cannot hold the difference between s and p{also}"
        )
    tunnels = (
        "light that is evanescent in the first medium carries no energy there, yet the "
        "normal-incidence coefficient gives it some in the second, and that is most of "
        "the error estimated here. No model here describes light that tunnels: remove "
        f"it first, {EVANESCENT_REMEDY}, or widen the beam"
    )
    if report.energy_out > report.energy_in:
        given = report.energy_in
        stated = "energy where none came in"
        if given > 0:
            ratio = report.energy_out / given
            stated = f"{ratio:.4g}" if ratio > 1.001 else f"(1 + {ratio - 1:.2g})"
            stated += " times the energy that came in"
        msg = f"PlanarInterface: the normal-incidence coefficient gives out {stated}: "
        if evanescent > 0.5:
            raise CouplingError(msg + tunnels)
        msg += (
            'the light is too steep for it. Use model="fresnel", which gives each wave '
            'its own coefficient, or model="reflectionless" for a surface with an '
            f"antireflection coating{also}"
        )
        raise CouplingError(msg)
    if evanescent > 0.5:
        msg = f"PlanarInterface: {tunnels}"
    else:
        msg = (
            "PlanarInterface: the error of the normal-incidence coefficient is "
            f"estimated at {departure:.3g} of the incident energy, added up over the s "
            "and p parts of every plane wave: the light is too steep for it. Use "
            f'model="fresnel", which gives each wave its own coefficient{also}'
        )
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
        band = band_mask(grid)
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
            efficiency = _real_spectral_values(
                self.efficiency, grid.omega[band], "efficiency"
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
            extras=ReportExtras(
                calibration=calibrations,
                reconstruction=self.reconstruction or _reconstruction(self.transfer),
                notes=notes,
            ),
        )
