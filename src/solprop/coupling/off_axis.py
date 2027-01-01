# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A beam off its path axis: put back on it, or warned of (SEP 62 section 5.5).

A plane's path axis is where a lens, an aperture, a mask or a receiving port sits. A
beam leaves it when a tilted or birefringent plate displaces it, whether the plane shows
the shift in its window or holds it beside
(:attr:`~solprop.coupling.plane.PlaneGeometry.held`). :class:`Recentre` is the element
that realigns the beam onto the axis. :class:`OffAxisLedger` is what
:func:`solprop.coupling.transport` keeps, for one call, to warn
(:class:`~solprop.exceptions.OffAxisWarning`) of an element on the axis that meets a
beam off it, and to name what put it there.
:func:`solprop.coupling.coupler.couple` warns by the same measure of a guide's port.

The beam's place is the centroid of its energy flux
(:func:`~solprop.coupling.position.flux_content`). The manual page is
``docs/guide/workflows/coupling.md``, section "Transporting a plane between planes".
"""

import math
import warnings
from dataclasses import dataclass

import numpy as np
from jaxtyping import Complex, Float

from solprop import fourier
from solprop._validation import PACKAGE_FILES
from solprop.coupling._measure import (
    ReportExtras,
    band_index,
    close_report,
    measure_energy,
    node_content,
    node_spacings,
    plane_flux,
    to_field,
    translated,
)
from solprop.coupling.elements import (
    Alignment,
    Aperture,
    Mirror,
    ThinLens,
    TransmissionMask,
)
from solprop.coupling.flux import polarised_weights
from solprop.coupling.plane import FieldPlane
from solprop.coupling.position import centroid, flux_content, rms_widths
from solprop.coupling.state import Element, ElementReport, ElementResult, SpatialState
from solprop.exceptions import CouplingError, OffAxisWarning
from solprop.grid import FreeGrid, LineGrid, RadialGrid

__all__ = ["OFFSET_THRESHOLD", "OffAxisLedger", "Recentre"]

OFFSET_THRESHOLD = 0.1
"""Offset from the path axis, in rms radii of the beam, above which transport warns."""

_PRINTED = 1e-4
"""Share of a vector's length below which a component is printed as zero."""

_PLACED = 1e-9
"""Share of the node spacing below which a move is the rounding of a beam's place."""


def _window_centroid(state: SpatialState) -> tuple[float, float] | None:
    """Return the centroid of a plane's energy flux in its window, m.

    None for a plane that carries no energy. The plane is Cartesian or a line.
    """
    space, grid, flux = state.space, state.grid, plane_flux(state)
    assert isinstance(space, FreeGrid)  # a radial beam has no centroid to read
    admittance = np.empty((space.n_columns, grid.n_omega), dtype=np.complex128)
    for columns in flux.chunks():
        block = flux.admittance(columns)
        admittance[columns] = _carrying(block, grid.omega, space, columns)
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    weights = flux.energy_scale * weights
    content = flux_content(state.spectrum, admittance, grid.omega, weights, space)
    return centroid(content, space) if np.sum(content) > 0 else None


def _carrying(
    admittance: Complex[np.ndarray, "n_modes n_omega"],
    omega: Float[np.ndarray, " n_omega"],
    space: FreeGrid,
    columns: slice = slice(None),
) -> Complex[np.ndarray, "n_modes n_omega"]:
    """Return the admittance of the columns that carry energy, zero in the others.

    Light at cutoff carries no flux, but its 1/k_z is the rounding of zero and would
    outweigh the beam.
    """
    across = polarised_weights(admittance, omega, space, columns=columns)[0]
    return np.where(across > 0, admittance, 0)


@dataclass(frozen=True, eq=False)
class Recentre:
    """An ideal realignment: the beam moved rigidly onto the path axis.

    The field is translated so that the centroid of its energy flux, over all
    frequencies and both components, lies at the window's centre, and the held shift is
    cleared (:attr:`~solprop.coupling.elements.SpatialState.held`), so the output does
    not depend on where the plane kept the beam's displacement. The translation is exact
    in the periodic DFT representation. It is a physical move, as by a pair of steering
    mirrors, and one that carries more than 1e-4 of the field past the window's edge is
    refused.

    The report's diagnostics give the whole move, ``recentred_x`` and ``recentred_y``,
    and its two parts: the field's, ``window_shift_x`` and ``_y``, less the shift that
    was held, ``held_cleared_x`` and ``_y``, all in m on the plane's own axes; and
    ``wrapped_share``, the share of the field moved past the window's edge.

    A line is moved in x alone; a shift it holds in y, along which its field is uniform,
    is cleared and reported but is no move. A radial beam is on its axis: there the
    element is the identity, and a held shift is refused. A plane without energy has no
    centroid, and only its held shift is cleared.

    After a birefringent plate the total energy is centred, with the two polarisations
    either side of the axis.

    Examples
    --------
    >>> from solprop.coupling import FieldPlane, PlaneGeometry, Recentre, transport
    >>> from solprop.grid import EnvelopeGrid, LineGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.spatial import SpatialMedium
    >>> grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    >>> sheet = SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=30e-15,
    ...                                    energy=1e-3), 100e-6)
    >>> plane = FieldPlane.from_pulse(sheet, grid, PlaneGeometry(0.0, held=(5e-4, 0.0)),
    ...                               space=LineGrid(1e-3, 64), medium=SpatialMedium())
    >>> centred, report = transport(plane, [Recentre()])
    >>> centred.geometry.held
    (0.0, 0.0)
    >>> f"{report.elements[0].diagnostics['recentred_x']:.3e} m"
    '-5.000e-04 m'
    """

    def apply(self, state: SpatialState) -> ElementResult:
        """Move the beam onto the path axis.

        Parameters
        ----------
        state : SpatialState
            The input plane.

        Returns
        -------
        ElementResult
            The plane with its beam on the axis and no held shift, and the report.

        Raises
        ------
        CouplingError
            If a radial plane holds a shift, or the move carries more than 1e-4 of the
            field past the window's edge.
        """
        space, held = state.space, state.held
        x = y = wrapped = 0.0
        spectrum = state.spectrum
        if isinstance(space, RadialGrid):
            if any(held):
                msg = (
                    f"the radial plane holds a shift of {held} m, and a radially "
                    "symmetric field cannot be moved: use a Cartesian FreeGrid"
                )
                raise CouplingError(msg)
        else:
            x, y = _window_centroid(state) or (0.0, 0.0)
            spectrum, wrapped = translated(state, (0.0 - x, 0.0 - y), "Recentre")
        moved = state.with_spectrum(spectrum, held=(0.0, 0.0))
        across = 0.0 if isinstance(space, LineGrid) else held[1]
        total = 0.0 - held[0] - x, 0.0 - across - y
        floor = _PLACED * max(node_spacings(space).values())
        shown = [one if abs(one) > floor else 0.0 for one in total]
        name = f"moved by ({shown[0]:.6g}, {shown[1]:.6g}) m" if any(shown) else "none"
        flux = plane_flux(state)
        report = close_report(
            f"Recentre({name})",
            measure_energy(state, flux),
            measure_energy(moved, flux),
            extras=ReportExtras(
                diagnostics={
                    "recentred_x": total[0],
                    "recentred_y": total[1],
                    "window_shift_x": 0.0 - x,
                    "window_shift_y": 0.0 - y,
                    "held_cleared_x": held[0],
                    "held_cleared_y": held[1],
                    "wrapped_share": wrapped,
                }
            ),
        )
        return ElementResult(moved, report)


@dataclass(frozen=True)
class _Beam:
    """Where a beam lies and how wide it is, along the plane's x and y.

    Attributes
    ----------
    offset : numpy.ndarray
        Energy centroid from the path axis, held shift included, m.
    widths : numpy.ndarray
        Root-mean-square distances from the centroid, m, weighted by n|E|^2, which
        unlike the flux is nowhere negative.
    """

    offset: Float[np.ndarray, " 2"]
    widths: Float[np.ndarray, " 2"]

    def off(self, axes: Float[np.ndarray, " 2"]) -> bool:
        """Return whether the beam is off the axis, seen along `axes` alone."""
        return math.hypot(*(self.offset * axes)) > self.limit(axes)

    def limit(self, axes: Float[np.ndarray, " 2"]) -> float:
        """Return the offset along `axes` up to which nothing is said, m."""
        return OFFSET_THRESHOLD * math.hypot(*(self.widths * axes))


def _locate(state: SpatialState) -> _Beam | None:
    """Measure a Cartesian or line plane's beam; None for one without energy."""
    at = _window_centroid(state)
    if at is None:
        return None
    space = state.space
    assert isinstance(space, FreeGrid)
    index = np.real(band_index(state.medium, state.grid))
    samples = to_field(space, state.spectrum)
    content = node_content(space, state.grid, index, samples)
    held = state.held[0], 0.0 if isinstance(space, LineGrid) else state.held[1]
    return _Beam(np.add(at, held), np.array(rms_widths(content, space, at)))


def _locate_plane(plane: FieldPlane) -> _Beam | None:
    """Measure a field plane's beam; None for one without energy or a place of its own.

    By the plane's own metric, so a plane read from a file, which has no medium, is
    measured too. A modal or radial plane is on its axis.
    """
    space, grid = plane.basis.space, plane.grid
    admittance = plane.metric.admittance
    if not isinstance(space, FreeGrid) or admittance is None:
        return None
    spectrum = fourier.spectrum_to_internal(plane.samples, kind=grid.kind)
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    carrying = _carrying(admittance, grid.omega, space)
    flux = flux_content(spectrum, carrying, grid.omega, weights, space)
    if not np.sum(flux) > 0:
        return None
    at = centroid(flux, space)
    content = _plane_content(plane, space, admittance)
    held = plane.geometry.held
    across = 0.0 if isinstance(space, LineGrid) else held[1]
    return _Beam(
        np.add(at, (held[0], across)), np.array(rms_widths(content, space, at))
    )


def _plane_content(
    plane: FieldPlane,
    space: FreeGrid,
    admittance: Complex[np.ndarray, "n_modes n_omega"],
) -> Float[np.ndarray, " n_nodes"]:
    """Return n|E|^2 of a Cartesian or line plane at each node, up to a constant."""
    # The first column is the axial wave, whose admittance is the medium's index.
    index = np.real(admittance[0])
    spectrum = fourier.spectrum_to_internal(plane.samples, kind=plane.grid.kind)
    return node_content(space, plane.grid, index, to_field(space, spectrum))


class OffAxisLedger:
    """What one transport knows of its beam's distance from the path axis.

    :func:`solprop.coupling.transport` calls :meth:`check` before each element and
    :meth:`after` behind it. The ledger lasts one call: a later call on the same beam
    warns again, without the cause.

    It holds the displacements that elements made as a side effect, which an element
    reports as ``side_shift_x`` and ``side_shift_y`` in its diagnostics (m, on the
    plane's own axes); the deliberate ones of
    :class:`~solprop.coupling.elements.Alignment`, which are nothing to warn of; and the
    plane the call began with. A :class:`~solprop.coupling.elements.Mirror` images them
    and :class:`Recentre` clears them.

    Examples
    --------
    >>> from solprop.coupling import FieldPlane, PlaneGeometry, ThinLens, transport
    >>> from solprop.grid import EnvelopeGrid, LineGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.spatial import SpatialMedium
    >>> grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
    >>> sheet = SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=30e-15,
    ...                                    energy=1e-3), 100e-6)
    >>> plane = FieldPlane.from_pulse(sheet, grid, PlaneGeometry(0.0, held=(1e-4, 0.0)),
    ...                               space=LineGrid(1e-3, 64), medium=SpatialMedium())
    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     _ = transport(plane, [ThinLens(0.5, model_error=1e-2)])
    >>> str(caught[0].message)[:59]
    'ThinLens(f=0.5 m) (element 0) is centred on the optical axi'
    """

    def __init__(self) -> None:
        self._warned: set[int] = set()
        self._clear()

    def _clear(self) -> None:
        """Forget every displacement: the next plane checked is where the beam began."""
        self._causes: list[tuple[str, np.ndarray]] = []
        self._deliberate = np.zeros(2)
        self._start: SpatialState | None = None
        self._image = np.eye(2)
        self._frame = np.eye(3)

    def check(self, element: Element, state: SpatialState, position: int) -> None:
        """Warn if an element on the path axis meets a beam off it.

        Only a lens, an aperture or a mask without a stated centre is checked, unless
        its ``warn_offset`` is False, and once per ledger. The offset and the beam's rms
        radius are taken along the axes the element acts on: x alone for a cylindrical
        lens along x, a slit or a half-plane in x.

        Parameters
        ----------
        element : solprop.coupling.elements.Element
            The element about to be applied.
        state : solprop.coupling.elements.SpatialState
            The plane it will act on.
        position : int
            The element's index in the sequence.

        Warns
        -----
        OffAxisWarning
            If the beam's centroid is more than :data:`OFFSET_THRESHOLD` rms radii from
            the axis, and deliberate moves of this call do not account for it.
        """
        if self._start is None:
            self._start = state
        self._frame = state.frame
        if isinstance(state.space, LineGrid):
            self._deliberate[1] = 0.0  # a beam uniform in y stays where it is
        if (
            not isinstance(element, ThinLens | Aperture | TransmissionMask)
            or element.centre is not None
            or not element.warn_offset
            or id(element) in self._warned
            or isinstance(state.space, RadialGrid)
            or _refuses(element, state)
        ):
            return
        beam, axes = _locate(state), _acting_axes(element)
        if beam is None or not beam.off(axes):
            return
        side = axes * sum((shift for _, shift in self._causes), np.zeros(2))
        named = math.hypot(*side) > beam.limit(axes)
        unexplained = axes * (beam.offset - self._deliberate)
        if not named and math.hypot(*unexplained) <= beam.limit(axes):
            return
        self._warned.add(id(element))
        if named:
            source = self._named(beam, axes, side)
        else:
            source = self._unnamed(beam, axes, state)
        # The plate is a remedy where it alone put the beam off the axis.
        gap = math.hypot(*(axes * beam.offset - side))
        by_plate = named and gap <= beam.limit(axes)
        msg = (
            f"{_name(element)} (element {position}) is centred on the optical axis, "
            f"but {source}; {_consequence(element, axes * beam.offset)}. "
            f"{_remedies(element, axes * beam.offset, by_plate=by_plate)}"
        )
        if not np.allclose(self._image, np.eye(2), rtol=0.0, atol=1e-9):
            msg += (
                " The figures are along the plane's own x and y, which a mirror has "
                "turned."
            )
        warnings.warn(OffAxisWarning(msg), skip_file_prefixes=PACKAGE_FILES)

    def after(self, element: Element, report: ElementReport, position: int) -> None:
        """Record what an applied element did to the beam's place.

        Parameters
        ----------
        element : solprop.coupling.elements.Element
            The element, which :meth:`check` was given before.
        report : solprop.coupling.elements.ElementReport
            Its report, whose ``side_shift_x`` and ``side_shift_y`` diagnostics, m, are
            a displacement it made as a side effect. One that is not finite is left
            out: the beam's measured offset still warns, without this cause.
        position : int
            Its index in the sequence.
        """
        if isinstance(element, Recentre):
            self._clear()
        elif isinstance(element, Alignment):
            self._deliberate = self._deliberate + element.displacement
        elif isinstance(element, Mirror):
            image = element.image(self._frame)
            self._causes = [(name, image @ shift) for name, shift in self._causes]
            self._deliberate = image @ self._deliberate
            self._image = image @ self._image
        side = np.array([report.diagnostics.get(f"side_shift_{a}", 0.0) for a in "xy"])
        if np.any(side) and np.all(np.isfinite(side)):
            self._causes.append((f"{report.element} (element {position})", side))

    def _named(
        self,
        beam: _Beam,
        axes: Float[np.ndarray, " 2"],
        side: Float[np.ndarray, " 2"],
    ) -> str:
        """Say which elements displaced the beam, by `side` in all."""
        causes = " and ".join(name for name, _ in self._causes)
        text = f"{causes} displaced the beam by {_in_microns(side)} "
        text += _in_radii(side, beam, axes)
        if math.hypot(*(axes * beam.offset - side)) > beam.limit(axes):
            now = _in_microns(axes * beam.offset)
            text += f", and its centroid is now {now} off the axis"
        return text

    def _unnamed(
        self, beam: _Beam, axes: Float[np.ndarray, " 2"], state: SpatialState
    ) -> str:
        """Say how far off the beam is, and what of it came with the plane."""
        assert self._start is not None  # check() has set it
        began = beam if state is self._start else _locate(self._start)
        arrived = np.zeros(2) if began is None else axes * (self._image @ began.offset)
        offset, deliberate = axes * beam.offset, axes * self._deliberate
        # What is left out must be small beside the offset too: just above the limit
        # one part can be nearly all of it and still lie below the limit.
        part = min(beam.limit(axes), math.hypot(*offset) / 4)
        since = offset - arrived
        # A deliberate move may hide what a steering element did, or undo what the
        # plane brought, so each sum is taken with it and without.
        if max(math.hypot(*since), math.hypot(*(since - deliberate))) <= part:
            origin = f"from {self._brought(arrived, axes, part)}"
            if not any(self._start.held):
                # A plane that holds a shift is no crystal run's.
                origin += " (for example walk-off in a preceding crystal run)"
        elif min(math.hypot(*arrived), math.hypot(*(arrived + deliberate))) > part:
            origin = (
                f"of which {self._brought(arrived, axes, part)} brought "
                f"{_in_microns(arrived)} and the elements before this one the rest"
            )
        else:
            origin = "where the elements before it have sent it"
        return (
            f"the beam's centroid is {_in_microns(offset)} off it "
            f"{_in_radii(offset, beam, axes)}, {origin}"
        )

    def _brought(
        self,
        arrived: Float[np.ndarray, " 2"],
        axes: Float[np.ndarray, " 2"],
        part: float,
    ) -> str:
        """Say what in the plane the call began with put its beam off the axis.

        - ``arrived``: that beam's offset, m, imaged by the mirrors since.
        - ``part``: a distance, m, that does not count.
        """
        assert self._start is not None
        held = axes * (self._image @ np.array(self._start.held))
        if math.hypot(*held) <= part:
            return "the plane's field"
        if math.hypot(*(arrived - held)) <= part:
            return "the shift that the plane holds (geometry.held)"
        return "the plane's field and the shift that it holds (geometry.held)"


def _refuses(
    element: ThinLens | Aperture | TransmissionMask, state: SpatialState
) -> bool:
    """Return whether a mask refuses the plane for its kind or its held shift.

    Its error then says what is wrong; a warning before it would only repeat that.
    """
    return isinstance(element, TransmissionMask) and (
        isinstance(state.space, LineGrid)
        or (not callable(element.transmission) and any(state.held))
    )


def _acting_axes(
    element: ThinLens | Aperture | TransmissionMask,
) -> Float[np.ndarray, " 2"]:
    """Return 1 for x and for y where the element acts on that position, else 0."""
    along: str | None = None
    if isinstance(element, ThinLens):
        along = element.axis
    elif isinstance(element, Aperture):
        shape = element.shape or ""
        if shape == "slit" or shape.startswith("half_plane_x"):
            along = "x"
        elif shape.startswith("half_plane_y"):
            along = "y"
    return np.array([float(along != "y"), float(along != "x")])


def _name(element: ThinLens | Aperture | TransmissionMask) -> str:
    """Return the element's name as its report gives it."""
    if isinstance(element, TransmissionMask):
        return "TransmissionMask"
    return element.label


def _consequence(
    element: ThinLens | Aperture | TransmissionMask, offset: Float[np.ndarray, " 2"]
) -> str:
    """Say what the element does to a beam at `offset` (m) from its centre."""
    if isinstance(element, Aperture):
        return "the aperture will clip it off-centre"
    if isinstance(element, TransmissionMask):
        return "the mask acts about the path axis, not about the beam"
    focal = element.focal_length
    if isinstance(focal, float | int) and focal != 0:
        return f"the lens will steer it by {_vector(-offset / focal, 1e3, 'mrad')}"
    return "the lens will steer it by minus the offset over f at each frequency"


def _remedies(
    element: ThinLens | Aperture | TransmissionMask,
    offset: Float[np.ndarray, " 2"],
    *,
    by_plate: bool,
) -> str:
    """Say how to centre the beam, keep its offset (m) or silence the warning."""
    what = {ThinLens: "lens", Aperture: "aperture"}.get(type(element), "mask")
    plate = ' or use LinearPlate(..., displacement="recentre")' if by_plate else ""
    x, y = _rounded(offset)
    given = f"the {what}"
    if isinstance(element, TransmissionMask) and not callable(element.transmission):
        given = "the mask as a function with"  # samples take no centre
    return (
        f"To centre the beam, add Recentre() before the {what}{plate}; to keep the "
        f"offset, give {given} centre=({x:.4g}, {y:.4g}) m; if the offset is "
        "intended, pass warn_offset=False."
    )


def _rounded(vector: Float[np.ndarray, " 2"]) -> list[float]:
    """Return a vector's components, one below its printed digits as zero."""
    size = math.hypot(*vector)
    return [float(one) if abs(one) > _PRINTED * size else 0.0 for one in vector]


def _vector(vector: Float[np.ndarray, " 2"], scale: float, unit: str) -> str:
    """Return a nonzero vector in words, such as ``+3 µm in x and -1 µm in y``."""
    parts = zip(_rounded(vector), "xy", strict=True)
    return " and ".join(f"{scale * one:+.4g} {unit} in {a}" for one, a in parts if one)


def _in_microns(vector: Float[np.ndarray, " 2"]) -> str:
    """Return a displacement in words, from m."""
    return _vector(vector, 1e6, "µm")


def _in_radii(
    vector: Float[np.ndarray, " 2"], beam: _Beam, axes: Float[np.ndarray, " 2"]
) -> str:
    """Return a displacement (m) against the beam's rms radius, in brackets."""
    radius = math.hypot(*(axes * beam.widths))
    ratio = math.hypot(*vector) / radius if radius > 0 else math.inf
    return f"({ratio:.2f} of its rms radius, {1e6 * radius:.4g} µm)"
