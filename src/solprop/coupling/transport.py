# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""Transport a field plane through an ordered sequence of linear elements (SEP 31).

:func:`transport` takes a radial, Cartesian or line
:class:`~solprop.coupling.plane.FieldPlane`, applies spatial and spectral elements in
the order given and returns the plane at the last element's output with a sequential
ledger in joules (SEP 31 §4.7), or in joules per metre of y on a line (SEP 62 section
5.5). A frequency-only block -- an
:class:`solprop.optics.Chain` or any known :class:`solprop.optics.TransferFunction` --
may appear directly in the sequence; it is adapted by
:class:`solprop.coupling.elements.SpectralTransfer`, reported at its position, and never
moved past a spatial element. Losses add in joules and the per-frequency energy spectra
stay in every report; broadband efficiencies are never multiplied.

The plane's record follows the field. The frame term every
:class:`~solprop.coupling.elements.FreeSpace` removes is added to the plane's
reference, so the absolute spectrum
(:meth:`~solprop.coupling.plane.FieldPlane.absolute`) stays exact over any distance;
a spectral element that drops its own constant phase or group delay leaves that term
of the reference uncalibrated; a mirror turns the plane's axes with its polarisation and
images its held shift (:attr:`~solprop.coupling.plane.PlaneGeometry.held`);
an interface changes its medium; and the power metric, the exact axial Poynting flux of
:func:`solprop.coupling.flux.column_flux`, takes the admittance of the output medium and
grid (:meth:`solprop.spatial.SpatialFlux.resolve`).

A lens, an aperture or a mask acts about the path axis. Where one without a stated
centre meets a beam off that axis, :func:`transport` warns
(:class:`~solprop.exceptions.OffAxisWarning`) and names what displaced the beam where it
knows (:class:`~solprop.coupling.off_axis.OffAxisLedger`, SEP 62 section 5.5).

The elements themselves act on the plain internal record
:class:`~solprop.coupling.elements.SpatialState`, the documented interface for
writing a new element; :func:`transport` is the one public way to run a sequence.
"""

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from solprop._display import Displayed, engineering, line
from solprop.adiabatic import AdiabaticAdmission
from solprop.constants import C
from solprop.coupling.elements import (
    Element,
    ElementReport,
    FreeSpace,
    Mirror,
    SpatialState,
    SpectralTransfer,
    _flux,
    _measure,
)
from solprop.coupling.off_axis import OffAxisLedger
from solprop.coupling.plane import (
    Calibration,
    FieldPlane,
    PlaneBasis,
    PlaneGeometry,
    PlaneMetric,
    PlaneReference,
)
from solprop.exceptions import CouplingError, SolpropError
from solprop.fourier import spectrum_to_internal, spectrum_to_optics
from solprop.grid import LineGrid, TimeGrid
from solprop.linear import Frame, frame_origin
from solprop.optics import TransferFunction
from solprop.spatial import FluxSide, SpatialFlux, SpatialMedium

__all__ = ["TransportReport", "transport"]

_AXIS_TOLERANCE = 1e-12
"""Agreement of a declared output axis or held shift (m) with the transported one."""


@dataclass(frozen=True, eq=False)
class TransportReport(Displayed):
    """The sequential ledger of a transport.

    Every element's input energy is the previous element's output energy, so
    ``energy_out = energy_in - specified_loss - removed + approximation_error``
    holds for the whole sequence as for each element, to the rounding of the sums. On a
    line (:class:`solprop.grid.LineGrid`) every energy is per metre of y, J/m, as
    `energy_unit` says.

    Attributes
    ----------
    elements : tuple of ElementReport
        One report per element, in order, each with its position.
    energy_in, energy_out : float
        Energy crossing the first input and the last output plane, J.
    specified_loss : float
        Sum of the declared losses, J.
    removed : float
        Sum of the intentional removals, J.
    approximation_error : float
        Sum of the signed approximation errors, J.
    numerical_error : float
        Sum of the numerical error estimates, J; a conservative composition.
    reference_in, reference_out : PlaneReference or None
        The plane's reference before and after.
    frame : str
        Where each free-space frame term came from; empty without a gap.
    source_certificate : solprop.adiabatic.AdiabaticAdmission or None
        The source plane's path certificate (SEP 34 §4.5), carried as its own item:
        it bounds the producing run's linear background path, not this transport.
    energy_unit : {'J', 'J/m'}
        The unit of every energy here and in `elements`: J/m for a plane on a
        :class:`solprop.grid.LineGrid`, and J, the default, otherwise.
    """

    elements: tuple[ElementReport, ...]
    energy_in: float
    energy_out: float
    specified_loss: float
    removed: float
    approximation_error: float
    numerical_error: float
    reference_in: PlaneReference | None = None
    reference_out: PlaneReference | None = None
    frame: str = ""
    source_certificate: AdiabaticAdmission | None = None
    energy_unit: Literal["J", "J/m"] = "J"

    @property
    def ledger_residual(self) -> float:  # numpydoc ignore=RT01
        """Part of the energy change the ledger does not account for.

        ``energy_out - (energy_in - specified_loss - removed +
        approximation_error)`` in J; rounding only.
        """
        explained = self.energy_in - self.specified_loss - self.removed
        return self.energy_out - (explained + self.approximation_error)

    def __repr__(self) -> str:
        """Return a one-line description, never an array.

        Returns
        -------
        str
            For example ``TransportReport(2 elements, 1 uJ in, 500 nJ out)``.
        """
        return line(
            "TransportReport",
            [
                ("", f"{len(self.elements)} elements"),
                ("", f"{engineering(self.energy_in, self.energy_unit)} in"),
                ("", f"{engineering(self.energy_out, self.energy_unit)} out"),
            ],
        )

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and ``(key, value)`` rows.
        """
        unit = self.energy_unit
        rows: list[tuple[str, object]] = [
            (name.replace("_", " "), engineering(getattr(self, name), unit))
            for name in (
                "energy_in",
                "energy_out",
                "specified_loss",
                "removed",
                "approximation_error",
                "numerical_error",
            )
        ]
        rows += [
            (
                f"[{item.position}]",
                f"{item.element}: {engineering(item.energy_out, unit)} out",
            )
            for item in self.elements
        ]
        return "TransportReport: a plane carried through elements", rows


def _as_element(item: object, position: int) -> Element:
    """Return an element, adapting a frequency-only transfer function."""
    if isinstance(item, Element):
        return item
    if isinstance(item, TransferFunction):
        return SpectralTransfer(item)
    msg = (
        f"item {position} of a transport sequence is neither an element nor a "
        f"transfer function: {type(item).__name__}"
    )
    raise CouplingError(msg)


def _name_element(error: SolpropError, element: Element, position: int) -> None:
    """Put a refusing element's place in the sequence before its message.

    The error is changed in place, so its type and what else it carries are kept.
    """
    message, *rest = error.args or ("",)
    name = type(element).__name__
    named = str(message) if str(message).startswith(name) else f"{name}: {message}"
    error.args = (f"transport[{position}]: {named}", *rest)


def _frame_term(
    frame: Frame | None, medium: SpatialMedium, grid: TimeGrid, distance: float
) -> tuple[float, float, str]:
    r"""Return the frame phase and delay a gap removes, and how they were chosen.

    With a frame, the gap removes :math:`RL` with :math:`R=\beta_0+\beta_1
    (\omega-\omega_o)` of the gap's medium at the frame's reference frequency (its
    fixed values where it has them), the term a run's linear operator removes
    (:class:`solprop.linear.Frame`): :math:`\beta_0` only on an envelope grid that
    subtracts it, and :math:`\omega_o` the reference frequency there and zero on
    a field grid or on an envelope grid that keeps :math:`\beta_0`
    (:func:`solprop.linear.frame_origin`). In the reference this is the phase
    :math:`(\beta_0-\omega_o\beta_1)L` and the delay :math:`\beta_1L`, as in
    :func:`solprop.coupling.plane.reference_at`. Without a frame only the delay
    :math:`\beta_1(\omega_0)L` at the grid's reference frequency is removed.

    - ``frame``: the plane's frame, or None.
    - ``distance``: the gap's length, m.
    - Returns: the phase in rad, the delay in s, and a description of the source.
    """
    reference = grid.omega0 if frame is None else frame.omega0
    at = np.array([reference])
    index = float(np.real(medium.index(at))[0])
    slope = float(np.real(medium.dindex_domega(at))[0])
    beta1 = (index + reference * slope) / C
    if frame is None:
        return 0.0, beta1 * distance, "beta1(omega0) L of the medium (no frame given)"
    beta1 = beta1 if frame.beta1 is None else frame.beta1
    envelope = grid.kind == "envelope"
    beta0 = 0.0
    if envelope and frame.subtract_beta0:
        beta0 = index * reference / C if frame.beta0 is None else frame.beta0
    origin = frame_origin(frame, grid.kind)
    return (beta0 - origin * beta1) * distance, beta1 * distance, "the plane's frame"


def _state(plane: FieldPlane) -> SpatialState:
    """Return the internal spatial state of a radial, Cartesian or line plane.

    - Returns: its internal-convention spectrum on its grids, medium and local frame.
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


def _sequence(
    state: SpatialState,
    elements: Sequence[object],
    frame: Frame | None = None,
    *,
    track: bool = False,
) -> tuple[SpatialState, TransportReport]:
    """Apply an ordered sequence to an internal state and keep the ledger.

    - ``track``: the caller tracks a reference, so a gap without an explicit
      ``frame_delay`` takes its frame term from `frame`; otherwise the element's own
      default applies.
    """
    current = state
    reports: list[ElementReport] = []
    sources: list[str] = []
    ledger = OffAxisLedger()
    for position, item in enumerate(elements):
        element = _as_element(item, position)
        ledger.check(element, current, position)
        if track and isinstance(element, FreeSpace) and element.frame_delay is None:
            phase, delay, source = _frame_term(
                frame, element.medium, state.grid, element.distance
            )
            element = dataclasses.replace(element, frame_delay=delay, frame_phase=phase)
            sources.append(f"item {position}: {source}")
        try:
            applied = element.apply(current)
        except SolpropError as error:
            _name_element(error, element, position)
            raise
        reports.append(dataclasses.replace(applied.report, position=position))
        ledger.after(element, applied.report, position)
        current = applied.state
    if reports:
        energy_in = reports[0].energy_in
        energy_out = reports[-1].energy_out
    else:
        energy_in = energy_out = _measure(state, _flux(state)).energy
    report = TransportReport(
        elements=tuple(reports),
        energy_in=energy_in,
        energy_out=energy_out,
        specified_loss=sum(item.specified_loss for item in reports),
        removed=sum(item.removed for item in reports),
        approximation_error=sum(item.approximation_error for item in reports),
        numerical_error=sum(item.numerical_error for item in reports),
        frame="; ".join(sources),
        energy_unit="J/m" if isinstance(state.space, LineGrid) else "J",
    )
    return current, report


def _reference(
    reference: PlaneReference, reports: Sequence[ElementReport]
) -> PlaneReference:
    """Return the plane's reference after the elements.

    Each free-space gap adds the phase and delay it removed. A spectral element
    that drops its constant phase or its group delay, or does not say, leaves that
    term uncalibrated: the physical element adds what its model omits.
    """
    phase, delay = reference.phase, reference.delay
    known = set(reference.calibrated)
    for report in reports:
        phase += float(report.diagnostics.get("phase_removed", 0.0))
        delay += float(report.diagnostics.get("delay_removed", 0.0))
        for record in report.calibration:
            if record.removes_phase is not False:
                known.discard("phase")
            if record.removes_delay is not False:
                known.discard("delay")
    calibrated: tuple[Calibration, ...] = tuple(
        name for name in ("phase", "delay") if name in known
    )
    return PlaneReference(phase, delay, calibrated)


def _geometry(
    plane: FieldPlane,
    state: SpatialState,
    elements: Sequence[object],
    reports: Sequence[ElementReport],
    declared: PlaneGeometry | None,
) -> PlaneGeometry:
    """Return the output plane's geometry.

    Without a declaration the plane moves forward along its current normal by every
    gap's distance and by the ``axial_advance`` an element reports, and keeps its origin
    otherwise; either leaves it away from any declared jump (no side); its axes are the
    state's frame, turned by any mirror. A declaration states the path; the held shift
    is the beam's own and stays with it.

    - ``state``: the output state, with the output axes and held shift.
    - ``reports``: one per element.
    - ``declared``: the caller's output geometry, checked against the output axes and,
      where it states one, the held shift.
    """
    row_normal, row_x = state.frame[2], state.frame[0]
    normal = (float(row_normal[0]), float(row_normal[1]), float(row_normal[2]))
    x_axis = (float(row_x[0]), float(row_x[1]), float(row_x[2]))
    if declared is not None:
        if not (
            np.allclose(declared.normal, normal, rtol=0.0, atol=_AXIS_TOLERANCE)
            and np.allclose(declared.x_axis, x_axis, rtol=0.0, atol=_AXIS_TOLERANCE)
        ):
            msg = (
                f"the declared output plane has normal {declared.normal} and x axis "
                f"{declared.x_axis}, but the transported field arrives with normal "
                f"{normal} and x axis {x_axis}"
            )
            raise CouplingError(msg)
        if np.allclose(declared.held, state.held, rtol=0.0, atol=_AXIS_TOLERANCE):
            return declared
        if any(declared.held):
            msg = (
                f"the declared output plane holds a shift of {declared.held} m, but "
                f"the beam arrives with {state.held} m held: declare the plane without "
                "one, and it takes the beam's"
            )
            raise CouplingError(msg)
        return dataclasses.replace(declared, held=state.held)
    geometry = plane.geometry
    z = geometry.z
    origin = np.array(geometry.origin)
    side: FluxSide | None = geometry.side
    direction = np.array(geometry.normal)
    for item, report in zip(elements, reports, strict=True):
        if isinstance(item, FreeSpace):
            advance = item.distance
        else:
            advance = float(report.diagnostics.get("axial_advance", 0.0))
        if advance != 0 or isinstance(item, FreeSpace):
            z += advance
            origin = origin + advance * direction
            side = None
        if isinstance(item, Mirror):
            outgoing = np.asarray(item.outgoing, dtype=float)
            direction = outgoing / np.linalg.norm(outgoing)
    return PlaneGeometry(
        z,
        side,
        (float(origin[0]), float(origin[1]), float(origin[2])),
        normal,
        x_axis,
        state.held,
    )


def transport(
    plane: FieldPlane,
    elements: Sequence[object],
    *,
    geometry: PlaneGeometry | None = None,
    frame: Frame | None = None,
) -> tuple[FieldPlane, TransportReport]:
    """Apply an ordered sequence of linear elements to a field plane.

    Parameters
    ----------
    plane : solprop.coupling.FieldPlane
        A radial, Cartesian or line plane with its medium. A modal plane is refused:
        its guide field is synthesised first by ``Outcouple``.
    elements : sequence
        Elements of :mod:`solprop.coupling.elements`, applied in order. A
        :class:`solprop.optics.Chain` or another known transfer function is one
        frequency-only block at its position; an unknown callable needs an explicit
        :class:`solprop.coupling.elements.SpectralTransfer` with its calibration.
    geometry : solprop.coupling.PlaneGeometry or None, optional
        The output plane, declared in the receiving system's coordinates; its axes
        must be the transported ones. The shift the beam holds is kept with it, and
        another one declared is refused. None moves the input plane along its path.
    frame : solprop.linear.Frame or None, optional
        The frame the plane is written in, such as the source simulation's
        ``frame``: every :class:`~solprop.coupling.elements.FreeSpace` without
        its own ``frame_delay`` then removes the affine term the run would have
        removed over its distance. None removes only the delay
        ``beta1(omega0) L`` of the gap's medium, as the report records.

    Returns
    -------
    tuple
        The plane at the last element's output -- reference, geometry, medium,
        metric and provenance updated -- and the
        :class:`~solprop.coupling.transport.TransportReport`.

    Raises
    ------
    CouplingError
        If the plane cannot be transported, its exterior is unknown and a gap
        propagates it, an item is neither an element nor a transfer function, an
        element refuses, or a declared geometry disagrees with the transported
        axes. An element's refusal keeps its type, and its message begins with the
        element's place and name, as ``transport[1]: PlanarInterface: ...``.

    Warns
    -----
    OffAxisWarning
        If a lens, an aperture or a mask without a stated centre meets a beam whose
        energy centroid is more than a tenth of its rms radius from the path axis; once
        for each element.

    Examples
    --------
    >>> from solprop.coupling import (FieldPlane, FreeSpace, PlaneGeometry,
    ...                               ThinLens, transport)
    >>> from solprop.grid import EnvelopeGrid, RadialGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.spatial import SpatialMedium
    >>> grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    >>> air = SpatialMedium()
    >>> beam = SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=30e-15,
    ...                                   energy=1e-6), 1e-3)
    >>> plane = FieldPlane.from_pulse(beam, grid, PlaneGeometry(0.0),
    ...                               space=RadialGrid(4e-3, 128), medium=air)
    >>> focus, report = transport(plane, [ThinLens(1.0, model_error=1e-3),
    ...                                   FreeSpace(0.5, air)])
    >>> f"{report.energy_out:.4e} J at z = {focus.geometry.z} m"
    '1.0000e-06 J at z = 0.5 m'
    """
    state = _state(plane)
    if plane.exterior == "unknown" and any(
        isinstance(item, FreeSpace) for item in elements
    ):
        msg = (
            "this plane's field outside its samples is unknown, and propagation "
            "depends on the whole field: declare the exterior zero or pad the record"
        )
        raise CouplingError(msg)
    final, report = _sequence(state, elements, frame, track=True)
    reference = _reference(plane.reference, report.elements)
    output = _geometry(plane, final, elements, report.elements, geometry)
    flux = SpatialFlux.resolve(
        final.grid, final.space, final.medium, z=output.z, side=output.side
    )
    basis = PlaneBasis.of_space(final.space)
    provenance = plane.provenance
    for item in report.elements:
        step = f"transport[{item.position}]: {item.element}"
        if item.reconstruction:
            step += " (reconstruction)"
        provenance = provenance.then(step)
    if report.frame:
        provenance = provenance.then(f"transport frame: {report.frame}")
    result = FieldPlane(
        basis.kind,
        spectrum_to_optics(final.spectrum, kind=final.grid.kind),
        final.grid,
        "V m" if basis.kind == "radial" else "V/m",
        basis,
        reference,
        output,
        PlaneMetric.from_flux(flux),
        plane.exterior,
        final.medium,
        plane.certificate,
        provenance=provenance,
    )
    report = dataclasses.replace(
        report,
        reference_in=plane.reference,
        reference_out=reference,
        source_certificate=plane.certificate,
    )
    return result, report
