# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""The receiving side of a transfer: a simulation's input port and its launch.

An :class:`InputPort` describes what a simulation can receive at its entrance,
already sampled (SEP 31, section 5.1): the route, the temporal lattice and basis
with their identities, the entrance plane and the frame accumulated there, the
native metric Q, the reference index of the medium, and the coupling models it
admits. :meth:`solprop.driver.simulation.Simulation.input_port` returns one; the
translation layer fills it. It is a P-layer value type, so that computing a coupling
never imports the translation layer (a spatial plane's metric still calls it lazily,
through :class:`solprop.spatial.SpatialFlux`).

A :class:`CouplingLaunch` is bound to one port: it carries the port, the target
coefficients and the reference origin the launched run inherits, and
:meth:`solprop.driver.simulation.Simulation.with_input` refuses it for any other port,
whatever the array shapes. :func:`solprop.coupling.coupler.couple` computes one.
:func:`check_same_medium` refuses a relaunch across a change of medium or metric
(to :data:`METRIC_TOLERANCE`; two ports' entrances agree to
:data:`ENTRANCE_TOLERANCE`), and :func:`occupied_outside` measures a record's share
outside a grid's active band.

The port of a χ⁽²⁾ crystal run also holds its :class:`CrystalEntrance`. A field plane
enters it as given, whatever the port's path, so what is asked of the plane is less than
of a coupling: the run's own grids (:func:`plane_grid_refusal`) and the medium outside
its entrance face (:func:`plane_medium_refusal`).
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from jaxtyping import Bool, Complex, Float

from solprop import fourier
from solprop._identity import canonical_digest
from solprop.coupling.models import ScalarModeBasis
from solprop.coupling.plane import (
    FieldPlane,
    PlaneBasis,
    PlaneGeometry,
    PlaneKind,
    PlaneMetric,
    PlaneReference,
    lattice_identity,
    light_in_another_medium,
    medium_text,
    quantised_digest,
)
from solprop.exceptions import CouplingError
from solprop.grid import FreeGrid, PlaneWaveGrid, TimeGrid
from solprop.spatial import SpatialFlux, SpatialMedium

if TYPE_CHECKING:
    # The crystal package imports the planes of this one.
    from solprop.crystal.face import Face

    # translate imports this module through translate.coupling.
    from solprop.translate.modal_tables import ModalReference

__all__ = [
    "ENTRANCE_TOLERANCE",
    "METRIC_TOLERANCE",
    "CouplingLaunch",
    "CrystalEntrance",
    "InputPort",
    "band_rounding",
    "check_same_medium",
    "evaluated_bins",
    "moved_carrier_refusal",
    "occupied_outside",
    "own_band_refusal",
    "plane_grid_refusal",
    "plane_medium_refusal",
]

ENTRANCE_TOLERANCE = 1e-12
"""Relative agreement of two entrance positions, of the larger of 1 m and abs(z).

A launch names its entrance by position; within this, two positions are the same
plane, as a plane the run reached by summing steps sits within a few ulp of it.
"""

METRIC_TOLERANCE = 1e-10
"""Largest relative difference of two admittance metrics that counts as one medium.

The same medium at the same plane evaluates its admittance through one arithmetic
path (SEP 34) and agrees to rounding; a different medium differs by its index, a
few parts in a million for a gas. Anything between is a different medium.
"""


_OTHER_MEDIUM = 1e-6
"""The share of a plane's light that may lie where the entrance's medium differs."""


def occupied_outside(
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"], grid: TimeGrid
) -> float:
    """Return the share of a record's squared samples outside a grid's active band.

    Parameters
    ----------
    samples : numpy.ndarray
        Stored spectrum, shape ``(n_modes, n_pol, n_omega)``.
    grid : solprop.grid.TimeGrid
        The receiving grid, on the same lattice.

    Returns
    -------
    float
        The share, zero for a zero record.
    """
    power = np.sum(np.abs(samples) ** 2, axis=(0, 1))
    total = float(np.sum(power))
    return 0.0 if total == 0.0 else float(np.sum(power[~grid.active_mask]) / total)


def band_rounding(grid: TimeGrid) -> float:
    """Return the share of a record's light that a transform's rounding explains.

    Parameters
    ----------
    grid : solprop.grid.TimeGrid
        The record's grid.

    Returns
    -------
    float
        ``(n_omega eps)^2``, a share of the squared samples.
    """
    return (grid.n_omega * float(np.finfo(float).eps)) ** 2


def evaluated_bins(plane: FieldPlane) -> Bool[np.ndarray, " n_omega"]:
    """Return the bins in which everything a plane holds is evaluated.

    A medium, the E and H of a guide and the scalar profiles of its modes are zero or
    missing outside the grid's active band, where the light they describe is lost or
    measured wrongly. A metric without them may reach further: the identity of mode
    powers does, and so does an index given in every bin.

    Parameters
    ----------
    plane : FieldPlane
        The plane.

    Returns
    -------
    numpy.ndarray
        True in the grid's active band and where a metric that stands alone is
        evaluated, shape ``(n_omega,)``.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.coupling import FieldPlane, PlaneBasis, PlaneGeometry
    >>> from solprop.coupling.port import evaluated_bins
    >>> from solprop.grid import FieldGrid
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 2e-6), 200e-15)
    >>> powers = FieldPlane.from_samples(np.ones((1, 1, grid.n_omega), complex), grid,
    ...     PlaneGeometry(0.0), exterior="zero", basis=PlaneBasis("modal", "0" * 64))
    >>> bool(np.all(evaluated_bins(powers)))
    True
    """
    band = np.asarray(plane.grid.active_mask)
    if any(part is not None for part in (plane.medium, plane.nodal, plane.profiles)):
        return band
    measured = plane.metric._measured()
    if measured is None:
        return np.ones_like(band)
    return band | np.any(measured, axis=0)


def own_band_refusal(plane: FieldPlane) -> str | None:
    """Return why a plane holds light its own grid cannot measure, or None if not.

    Media and guides are evaluated on a grid's active band only, but another grid on
    the same time samples may hold the light outside it in its own band. A plane that is
    evaluated there too is not refused (:func:`evaluated_bins`).

    Parameters
    ----------
    plane : FieldPlane
        The plane.

    Returns
    -------
    str or None
        The share of the plane's squared samples outside its own grid's active band,
        when it is not evaluated there and above rounding, with the way out.

    Examples
    --------
    >>> import dataclasses
    >>> import numpy as np
    >>> from solprop.coupling import FieldPlane, PlaneGeometry
    >>> from solprop.coupling.port import own_band_refusal
    >>> from solprop.grid import FieldGrid, LineGrid
    >>> from solprop.spatial import SpatialMedium
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 2e-6), 200e-15)
    >>> nodes = np.zeros((32, 1, grid.n_omega), complex)
    >>> nodes[:, :, grid.active_mask] = 1.0
    >>> plane = FieldPlane.from_samples(nodes, grid, PlaneGeometry(0.0),
    ...     exterior="zero", space=LineGrid(500e-6, 32), medium=SpatialMedium())
    >>> own_band_refusal(plane) is None
    True
    >>> everywhere = dataclasses.replace(plane, samples=np.ones_like(nodes))
    >>> "crop_band=True" in own_band_refusal(everywhere)
    True
    """
    power = np.sum(np.abs(plane.samples) ** 2, axis=(0, 1))
    beyond = float(np.sum(power, where=~evaluated_bins(plane)))
    if beyond <= band_rounding(plane.grid) * float(np.sum(power)):
        return None
    beyond /= float(np.sum(power))
    return (
        f"{beyond:.3e} of the field plane lies outside its own grid's active band, "
        "where its medium or guide is not evaluated: build the plane on "
        "the receiving run's grid, or remove that light first and see how much it was, "
        "solprop.coupling.regrid(plane, grid, crop_band=True)"
    )


def plane_grid_refusal(
    plane: FieldPlane, grid: TimeGrid, space: PlaneWaveGrid | FreeGrid
) -> str | None:
    """Return why a crystal run cannot take a field plane's record, or None if it can.

    The one rule of :func:`~solprop.coupling.coupler.couple` and of a launch built with
    :meth:`CrystalLaunch.plane <solprop.crystal.launch.CrystalLaunch.plane>`
    (SEP 62 section 4.8).

    Parameters
    ----------
    plane : FieldPlane
        The plane to launch.
    grid : TimeGrid
        The run's temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The run's transverse grid.

    Returns
    -------
    str or None
        That the run is a plane wave, that the plane's time samples or transverse grid
        are not the run's, that its field outside its samples is unknown, or that it
        holds light outside the active band of the run or of its own grid
        (:func:`own_band_refusal`), where no medium is evaluated; with the way out.

    Examples
    --------
    >>> from solprop.coupling import FieldPlane, PlaneGeometry
    >>> from solprop.coupling.port import plane_grid_refusal
    >>> from solprop.grid import FieldGrid, LineGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.spatial import SpatialMedium
    >>> beam = SpatialPulse(
    ...     GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6), 100e-6)
    >>> grid, line = FieldGrid.from_limits(
    ...     1e-3, 800e-9, (500e-9, 2e-6), 200e-15), LineGrid(500e-6, 32)
    >>> plane = FieldPlane.from_pulse(
    ...     beam, grid, PlaneGeometry(0.0), space=line, medium=SpatialMedium())
    >>> plane_grid_refusal(plane, grid, line) is None
    True
    >>> "the plane's own grid" in plane_grid_refusal(plane, grid, LineGrid(4e-4, 32))
    True
    """
    if isinstance(space, PlaneWaveGrid):
        return (
            "a field plane has a transverse shape, which a plane-wave run cannot "
            "carry: run the crystal on the plane's own line or Cartesian grid"
        )
    if lattice_identity(plane.grid) != lattice_identity(grid):
        return (
            "the field plane's time samples are not the run's: put it on the run's "
            "grid first, solprop.coupling.regrid(plane, grid)"
        )
    if plane.basis.identity != PlaneBasis.of_space(space).identity:
        return (
            f"the field plane's transverse grid is not the run's {space!r}: a "
            "plane is launched as given, not resampled, so run the crystal on the "
            "plane's own grid"
        )
    if plane.exterior == "unknown":
        # As transport refuses it before FreeSpace: light from there would spread in.
        return (
            "the field plane's field outside its samples is unknown, and the crystal "
            "propagates it, which depends on the whole field: declare the exterior "
            'zero, dataclasses.replace(plane, exterior="zero"), if the record holds '
            "the whole beam and pulse, or pad the record"
        )
    beyond = occupied_outside(plane.samples, grid)
    # The rounding of a transform, as solprop.coupling.couple admits it.
    if not beyond <= band_rounding(grid):
        return (
            f"{beyond:.3e} of the field plane lies outside the run's active band, "
            "which the run would remove: widen the run's band, or remove that "
            "light first and see how much it was, solprop.coupling.regrid(plane, "
            "grid, crop_band=True)"
        )
    # Grids of one lattice may differ in their bands.
    return own_band_refusal(plane)


def plane_medium_refusal(plane: FieldPlane, outside: SpatialMedium) -> str | None:
    """Return why a plane's medium is not the one outside a face, or None if it is.

    The face would be applied to light on neither of its sides. The media are compared
    where the plane holds light, by what they do to it
    (:func:`~solprop.coupling.plane.light_in_another_medium`; SEP 62 section 5.3).

    Parameters
    ----------
    plane : FieldPlane
        A line or Cartesian plane with its medium that :func:`plane_grid_refusal`
        admits: the media are evaluated on its own active band.
    outside : SpatialMedium
        The medium outside the run's entrance face.

    Returns
    -------
    str or None
        The share of the light, when it is above 1e-6, that the two media would measure
        otherwise, with the way out.

    Examples
    --------
    >>> from solprop.coupling import FieldPlane, PlaneGeometry
    >>> from solprop.coupling.port import plane_medium_refusal
    >>> from solprop.grid import FieldGrid, LineGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.spatial import SpatialMedium
    >>> beam = SpatialPulse(
    ...     GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6), 100e-6)
    >>> plane = FieldPlane.from_pulse(
    ...     beam, FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 2e-6), 200e-15),
    ...     PlaneGeometry(0.0), space=LineGrid(500e-6, 32), medium=SpatialMedium())
    >>> plane_medium_refusal(plane, SpatialMedium()) is None
    True
    >>> "PlanarInterface" in plane_medium_refusal(plane, SpatialMedium(material=1.5))
    True
    """
    space = cast("FreeGrid", plane.basis.space)
    where, own = plane.geometry, cast("SpatialMedium", plane.medium)
    media = [
        SpatialFlux.resolve(plane.grid, space, own, z=where.z, side=where.side),
        SpatialFlux.resolve(plane.grid, space, outside),
    ]
    one, other = (PlaneMetric.from_flux(flux) for flux in media)
    changed = light_in_another_medium(plane.samples, plane.grid, one, other)
    if changed <= _OTHER_MEDIUM:
        return None
    return (
        f"the field plane lies in {medium_text(own, where.z)}, which for "
        f"{changed:.3e} of its light is not the medium outside the entrance face, "
        f"{medium_text(outside)}: state the plane's medium, "
        "entrance=Face(plane.medium, ...), or carry the light into the face's "
        "medium first (PlanarInterface)"
    )


def moved_carrier_refusal(what: str, shift: float) -> str | None:
    """Return why samples cannot enter a crystal run that moved its grid's carrier.

    Parameters
    ----------
    what : str
        What was given, with its article: ``"a field plane"``.
    shift : float
        How far the run moved the carrier, in frequency bins.

    Returns
    -------
    str or None
        The refusal with the way out; None for no shift.

    Examples
    --------
    >>> from solprop.coupling.port import moved_carrier_refusal
    >>> moved_carrier_refusal("a field plane", 0.0) is None
    True
    >>> "moved_grid(grid)" in moved_carrier_refusal("a field plane", 0.25)
    True
    """
    if shift == 0.0:
        return None
    return (
        f"{what} belongs to the grid as given, whose carrier this route moves by "
        f"{shift:+.4f} of a bin onto the frequency lattice (SEP 8 section 5.5): sample "
        "it on, and build the simulation with, "
        "solprop.translate.crystal_envelope.moved_grid(grid)"
    )


@dataclass(frozen=True, eq=False)
class CrystalEntrance:
    """What a χ⁽²⁾ crystal run's port has beside every other's (SEP 62 section 5.3).

    The laboratory frame that the crystal's orientation is stated in is the port's: the
    normal and the x axis of :attr:`InputPort.geometry`. A field plane launched there
    brings its own, which become the run's.

    Attributes
    ----------
    face : solprop.crystal.Face or None
        The entrance face, which a field plane crosses: the medium outside and the
        face's model. None for a run without one, which takes no field plane.
    energy_unit : {'J', 'J/m'}
        The unit of the run's energies: J on a Cartesian grid, J/m on a line.
    carrier_shift : float
        How far the run moved the carrier of the envelope grid it was given, in
        frequency bins; 0 for a run on the grid as given. Any other value refuses every
        field plane (:func:`moved_carrier_refusal`). Not in the port's identity, whose
        lattice is the moved one.

    Examples
    --------
    >>> from solprop.coupling.port import CrystalEntrance
    >>> from solprop.crystal import Face
    >>> from solprop.spatial import SpatialMedium
    >>> CrystalEntrance(Face(SpatialMedium(), "fresnel"), "J/m").face.model
    'fresnel'
    """

    face: "Face | None"
    energy_unit: Literal["J", "J/m"]
    carrier_shift: float = 0.0


@dataclass(frozen=True, eq=False)
class InputPort:
    r"""What a simulation can receive at its entrance, already sampled.

    Attributes
    ----------
    route : {'modal', 'general_modal', 'radial', 'cartesian', 'planar'}
        The receiving representation.
    grid : solprop.grid.TimeGrid
        The receiving temporal grid.
    basis : PlaneBasis
        The receiving basis, with its identity, labels and transverse grid.
    shape : tuple of int
        The launch's ``(n_modes, n_pol, n_omega)``.
    geometry : PlaneGeometry
        The entrance plane: its position along the receiving path and side. It holds
        no shift: a run's axis is its window's centre.
    frame : PlaneReference
        The receiving run's own frame accumulated from its path origin to the
        entrance, without any inherited origin: zero at a path's start.
    metric : PlaneMetric
        The native metric Q at the entrance: the identity for ordinary
        true-power coefficients, the basis Gram (optics convention) for a general
        guide, the axial admittance for a spatial grid.
    reference_index : numpy.ndarray or None, optional
        Real phase index of the entrance medium at each bin, shape
        ``(n_omega,)``, where the route defines one (a spatial medium).
    reference : solprop.translate.modal_tables.ModalReference or None, optional
        A general guide's E/H at its entrance nodes over the port's bins, in the
        **internal** convention the reference is built in, with the nodes and their
        area weights. Held as given, not copied: it is the largest array a launch
        reads, and a frozen record already. None where no basis is sampled at
        nodes.
    models : tuple of str, optional
        The coupling models of :class:`~solprop.coupling.models.CouplingModel` the
        port admits; ``same_basis`` always, but for a crystal's port, which admits
        ``crystal`` alone.
    profiles : solprop.coupling.models.ScalarModeBasis or None, optional
        The scalar transverse profiles of an ordinary mode set's columns: a
        capillary's HE1m modes or a weakly guiding step-index fibre's LP0m modes.
    contrast : numpy.ndarray or None, optional
        The weak-guidance screen
        :math:`\Delta = \max|n^2 - n_{\rm ref}^2|/(2n_{\rm ref}^2)` over the
        guide's dielectric regions at each bin, shape ``(n_omega,)``, zero off the
        active band; None where the screen does not apply (a capillary wall, a
        spatial medium).
    normalised_frequency : numpy.ndarray or None, optional
        A step-index general guide's normalised frequency
        :math:`V = (\omega/c)\,a\sqrt{n_{\rm co}^2 - n_{\rm cl}^2}` at its entrance
        at each bin, shape ``(n_omega,)``, zero off the active band: what the
        recorded vector envelope's range is checked against. None for every other
        port.
    channel_mask : numpy.ndarray or None, optional
        A general guide's channel bins, Boolean, shape ``(n_modes, n_omega)``: the
        route's ``channel_mask`` (SEP 55). A launch is solved at each bin on the
        channels present there and holds zero in the others. None where every channel
        has the whole band.
    crystal : CrystalEntrance or None, optional
        The entrance face and energy unit of a χ⁽²⁾ crystal run, whose
        `reference_index` is the index of the medium outside the face; None for every
        other run.

    Raises
    ------
    CouplingError
        If the shape disagrees with the grid or the basis kind with the route, the
        entrance holds a shift, or a crystal's face has no reference index.
    """

    route: PlaneKind
    grid: TimeGrid
    basis: PlaneBasis
    shape: tuple[int, int, int]
    geometry: PlaneGeometry
    frame: PlaneReference
    metric: PlaneMetric
    reference_index: Float[np.ndarray, " n_omega"] | None = None
    reference: "ModalReference | None" = None
    models: tuple[str, ...] = ("same_basis",)
    profiles: ScalarModeBasis | None = None
    contrast: Float[np.ndarray, " n_omega"] | None = None
    normalised_frequency: Float[np.ndarray, " n_omega"] | None = None
    channel_mask: Bool[np.ndarray, "n_modes n_omega"] | None = None
    crystal: CrystalEntrance | None = None

    def __post_init__(self) -> None:
        """Check the entrance, the shape, the basis and the reference index."""
        if any(self.geometry.held):
            msg = (
                "a port's entrance holds no shift, since a run's axis is its window's "
                f"centre; got held={self.geometry.held} m"
            )
            raise CouplingError(msg)
        if self.basis.kind != self.route:
            msg = f"a {self.route} port needs a {self.route} basis"
            raise CouplingError(msg)
        shape = tuple(int(one) for one in self.shape)
        if len(shape) != 3 or shape[2] != self.grid.n_omega or min(shape) < 1:
            msg = f"a port's shape is (n_modes, n_pol, n_omega), got {self.shape}"
            raise CouplingError(msg)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "models", tuple(self.models))
        if self.reference_index is not None:
            index = np.array(self.reference_index, dtype=np.float64, copy=True)
            if index.shape != (self.grid.n_omega,) or not np.all(np.isfinite(index)):
                msg = "a reference index is finite, one value per bin"
                raise CouplingError(msg)
            index.setflags(write=False)
            object.__setattr__(self, "reference_index", index)
        if self.profiles is not None and self.profiles.n_modes != shape[0]:
            msg = "a port's scalar profiles describe its columns, one per mode"
            raise CouplingError(msg)
        if self.reference is not None and self.reference.electric.shape[2:] != (
            shape[0],
            shape[2],
        ):
            msg = (
                f"a port's reference holds (n_modes, n_omega) = "
                f"{self.reference.electric.shape[2:]} columns, not {shape[0::2]}"
            )
            raise CouplingError(msg)
        for name, dtype in (
            ("contrast", np.float64),
            ("normalised_frequency", np.float64),
        ):
            value = getattr(self, name)
            if value is not None:
                array = np.array(value, dtype=dtype, copy=True)
                array.setflags(write=False)
                object.__setattr__(self, name, array)
        if self.channel_mask is not None:
            mask = np.array(self.channel_mask, dtype=bool, copy=True)
            if mask.shape != (shape[0], shape[2]):
                msg = (
                    f"a port's channel mask is (n_modes, n_omega) = "
                    f"{shape[0::2]}, got {mask.shape}"
                )
                raise CouplingError(msg)
            mask.setflags(write=False)
            object.__setattr__(self, "channel_mask", mask)
        if (
            self.crystal is not None
            and self.crystal.face is not None
            and self.reference_index is None
        ):
            msg = (
                "a crystal's port with an entrance face needs the reference index of "
                "the medium outside it"
            )
            raise CouplingError(msg)

    def present(self, index: int) -> Bool[np.ndarray, " n_modes"]:
        """Return which channels are present at one bin.

        Parameters
        ----------
        index : int
            The bin.

        Returns
        -------
        numpy.ndarray
            One flag per channel; every channel where the port has no mask.
        """
        if self.channel_mask is None:
            return np.ones(self.shape[0], dtype=bool)
        return self.channel_mask[:, index]

    @property
    def lattice(self) -> str:  # numpydoc ignore=RT01
        """Identity of the receiving temporal lattice.

        :func:`~solprop.coupling.plane.lattice_identity` of `grid`.
        """
        return lattice_identity(self.grid)

    @property
    def identity(self) -> str:  # numpydoc ignore=RT01
        """The port's identity: route, lattice, basis and entrance.

        A SHA-256 hex digest; two ports with the same identity accept the same
        launch. A crystal's holds its face, by the model and the index outside, and its
        energy unit as well.
        """
        record: dict[str, object] = {
            "route": self.route,
            "lattice": self.lattice,
            "basis": self.basis.identity,
            "shape": list(self.shape),
            "z": self.geometry.z,
            "side": self.geometry.side,
        }
        entrance = self._entrance_record()
        if entrance is not None:
            record["crystal"] = entrance
        return canonical_digest(record)

    def _entrance_record(self) -> dict[str, object] | None:
        """Return the identity of a crystal's entrance; None for any other port.

        The medium outside is its index on the lattice, so two spellings of one medium
        are one.
        """
        if self.crystal is None:
            return None
        face = self.crystal.face
        return {
            "energy_unit": self.crystal.energy_unit,
            "face": None
            if face is None
            else {
                "model": face.model,
                "index": quantised_digest(cast("np.ndarray", self.reference_index)),
            },
        }

    def accepts(self, other: "InputPort") -> str | None:
        """Return why a launch bound to `other` cannot enter this port, or None.

        Parameters
        ----------
        other : InputPort
            The port a launch was bound to.

        Returns
        -------
        str or None
            The first disagreement -- route, lattice, basis, shape, entrance,
            a crystal's face, orientation or metric (the medium) -- named; None when
            the two are the same port.
        """
        for name, mine, theirs in (
            ("route", self.route, other.route),
            ("lattice", self.lattice, other.lattice),
            ("basis", self.basis.identity, other.basis.identity),
            ("shape", self.shape, other.shape),
            ("side", self.geometry.side, other.geometry.side),
            ("crystal entrance", self._entrance_record(), other._entrance_record()),
        ):
            if mine != theirs:
                return f"the launch's {name} is not this simulation's"
        scale = max(1.0, abs(self.geometry.z))
        if abs(self.geometry.z - other.geometry.z) > ENTRANCE_TOLERANCE * scale:
            return (
                f"the launch enters at z = {other.geometry.z!r} m and this simulation "
                f"at z = {self.geometry.z!r} m"
            )
        if not self.geometry.oriented_as(other.geometry):
            return "the launch's entrance plane is oriented differently"
        try:
            check_same_medium(other.metric, self.metric)
        except CouplingError as refused:
            return f"the launch's metric is not this simulation's: {refused}"
        return None


@dataclass(frozen=True, eq=False)
class CouplingLaunch:
    """A launch bound to one input port.

    Attributes
    ----------
    port : InputPort
        The port it was computed for; its grid, basis, metric and entrance are the
        launch's identity.
    samples : numpy.ndarray
        The target coefficients, optics-convention stored spectrum, shape
        ``port.shape``, read-only, in the port's native units.
    origin : PlaneReference
        The reference of the launched run's path origin, whose planes add their own
        frame to it: the source plane's delay less the one the port has accumulated at
        its entrance. :func:`~solprop.coupling.coupler.couple` leaves no phase in it,
        since a nonlinear run must have that in its samples.
    model : str
        The coupling model that produced it.
    provenance : collections.abc.Mapping
        JSON-ready record of where it came from: the source plane's provenance and
        the model, recorded in the launched run's configuration.

    Raises
    ------
    CouplingError
        If the samples do not have the port's shape or are not finite.
    """

    port: InputPort
    samples: Complex[np.ndarray, "n_modes n_pol n_omega"]
    origin: PlaneReference
    model: str
    provenance: Mapping[str, object]

    def __post_init__(self) -> None:
        """Own read-only samples of the port's shape."""
        samples = np.array(self.samples, dtype=np.complex128, copy=True)
        if samples.shape != self.port.shape or not np.all(np.isfinite(samples)):
            msg = (
                f"a launch holds finite samples of its port's shape {self.port.shape}, "
                f"got {samples.shape}"
            )
            raise CouplingError(msg)
        samples.setflags(write=False)
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))

    def __repr__(self) -> str:
        """Return a one-line description without arrays.

        Returns
        -------
        str
            The model, route and entrance.
        """
        return (
            f"CouplingLaunch({self.model}, {self.port.route}, "
            f"z={self.port.geometry.z:.6g} m)"
        )

    def internal(self) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
        """Return the samples in the internal convention a simulation takes.

        Returns
        -------
        numpy.ndarray
            :func:`solprop.fourier.spectrum_to_internal` of `samples`.
        """
        return np.asarray(
            fourier.spectrum_to_internal(self.samples, kind=self.port.grid.kind),
            dtype=np.complex128,
        )

    def record(self) -> dict[str, object]:
        """Return the coupling provenance a launched run records.

        Returns
        -------
        dict
            The model, the port identity, the origin and the source provenance.
        """
        return {
            "model": self.model,
            "port": self.port.identity,
            "origin": self.origin.record(),
            "source": dict(self.provenance),
        }


def check_same_medium(source: PlaneMetric, target: PlaneMetric) -> None:
    """Refuse a relaunch across a change of medium or metric.

    Used by :meth:`InputPort.accepts` and by the ``same_basis`` model.

    Parameters
    ----------
    source : PlaneMetric
        The plane's metric.
    target : PlaneMetric
        The port's metric.

    Raises
    ------
    CouplingError
        If the kinds differ, or the admittances or Grams differ by more than
        :data:`METRIC_TOLERANCE`.
    """
    if source.kind == "unknown":
        msg = (
            f"the plane's metric is unknown ({source.reason}), so its medium cannot "
            "be checked"
        )
        raise CouplingError(msg)
    if source.kind != target.kind:
        msg = f"the plane's metric is {source.kind} and the port's {target.kind}"
        raise CouplingError(msg)
    for name in ("admittance", "matrix", "weights"):
        mine = getattr(source, name)
        theirs = getattr(target, name)
        if mine is None:
            continue
        mine = cast("np.ndarray", mine)
        theirs = cast("np.ndarray", theirs)
        scale = max(float(np.max(np.abs(one), initial=0.0)) for one in (mine, theirs))
        if mine.shape == theirs.shape:
            differs = np.abs(mine - theirs) > METRIC_TOLERANCE * scale
            if not np.any(differs):
                continue
            if name == "admittance" and not np.any(
                differs & np.any(mine != 0, axis=0) & np.any(theirs != 0, axis=0)
            ):
                msg = (
                    "the plane's medium is evaluated on another active band than the "
                    "port's: put the plane on the port's grid, "
                    "solprop.coupling.regrid(plane, port.grid). One loaded from a file "
                    "needs its medium for that, load_field_plane(path, medium=...)"
                )
                raise CouplingError(msg)
        msg = (
            f"the plane's {name} differs from the port's: a change of medium "
            "needs an interface, not a relaunch"
        )
        raise CouplingError(msg)
    if not math.isclose(source.scale, target.scale, rel_tol=1e-15):
        msg = "the plane's metric scale is not the port's"
        raise CouplingError(msg)
