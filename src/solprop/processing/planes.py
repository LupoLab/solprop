# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read one saved plane of a run: a coherent field plane (SEP 31), or a fluence map.

- :func:`field_plane` turns a stored plane into a
  :class:`solprop.coupling.plane.FieldPlane`: its native coefficients exactly as
  stored, the reference rebuilt from the run's plane-reference record, the medium's
  metric at the plane's own position, the path certificate and the provenance. It is
  the extraction half of plane exchange (:mod:`solprop.processing.plane_file` is the
  file half).
- :func:`fluence_map` lays a spatial plane's fluence out on its transverse axes, as a
  :class:`FluenceMap`.

A file records the identities of a general guide's reference, not its arrays, so a
general modal plane's physical E/H and a dense basis Gram are read with the simulation
that ran it (``source=``), checked against the file through
:mod:`solprop.processing.modal`. It records no basis identity: a plane's is derived
when it is read, an ordinary mode set's from the source's modes or, when coupling first
reads it, the recorded recipe's. The manual page is
``docs/guide/workflows/coupling.md``.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
from jaxtyping import Float

from solprop import fourier
from solprop.adiabatic import AdiabaticAdmission
from solprop.constants import EPS0, C
from solprop.coupling import (
    FieldPlane,
    NodalField,
    PlaneBasis,
    PlaneGeometry,
    PlaneMetric,
    PlaneProvenance,
    ScalarModeBasis,
    reference_at,
)
from solprop.crystal.face import Face
from solprop.exceptions import CouplingError, OutputError, ProcessingError
from solprop.grid import FreeGrid, LineGrid, RadialGrid, TimeGrid
from solprop.modes.guide import ModalGuide
from solprop.modes.protocol import Mode
from solprop.modes.slab import PlanarGrid
from solprop.output.capability import capability_of
from solprop.output.metadata import RunMetadata
from solprop.output.store import Output, PlaneStore
from solprop.processing.axes import (
    _check_plane_or_z,
    _plane_field,
    grid_of,
    refuse_crystal,
    spatial_grid_of,
)
from solprop.processing.modal import (
    ReferenceTables,
    _checked_tables,
    _plane_rule,
    _spectra,
)
from solprop.recipe import Recipe
from solprop.spatial import (
    SpatialFlux,
    SpatialMedium,
    planar_fluence,
    spatial_fluence,
)
from solprop.translate.coupled import ModalMetricTables, metric_at
from solprop.translate.flux import flux_from_record
from solprop.translate.general import GeneralModalRoute
from solprop.translate.spatial import axial_admittance

__all__ = ["PLANE_TOLERANCE", "FluenceMap", "field_plane", "fluence_map"]

PLANE_TOLERANCE = 1e-9
"""Relative distance, of the larger of 1 m and abs(z), within which a z names a plane.

A requested position names a stored plane only if it is that plane to well within a
step; a nearby physical plane that was not stored is refused, not substituted.
"""


def _source_part(source: object, name: str) -> object:
    """Return an attribute of a ``source=`` simulation, refusing one without it."""
    if not hasattr(source, name):
        msg = f"source= is a Simulation; {type(source).__name__} has no {name}"
        raise ProcessingError(msg)
    return getattr(source, name)


def _selected(output: Output, plane: int | None, z: float | None) -> tuple[int, float]:
    """Return the index and stored position of the plane a selection names.

    - ``plane``: plane index, negative from the end; ``None``, the last.
    - ``z``: position that must match a stored plane, m; refused beside a `plane`.
    - Returns: the index counted from the start, and its stored position in m.
    """
    _check_plane_or_z(plane, z)
    positions = np.asarray(output["z"], dtype=float)
    if positions.size == 0:
        msg = "the output holds no saved plane"
        raise ProcessingError(msg)
    if z is not None:
        distance = np.abs(positions - z)
        index = int(np.argmin(distance))
        if distance[index] > PLANE_TOLERANCE * max(1.0, abs(z)):
            msg = (
                f"no plane is stored at z = {z!r} m; the nearest is at "
                f"{positions[index]!r} m. Name a stored plane, or save one there"
            )
            raise ProcessingError(msg)
        return index, float(positions[index])
    plane = -1 if plane is None else plane
    index = plane + positions.size if plane < 0 else plane
    if not 0 <= index < positions.size:
        msg = f"plane {plane} is out of range for {positions.size} saved planes"
        raise ProcessingError(msg)
    return index, float(positions[index])


@dataclass(frozen=True)
class FluenceMap:
    """Hold one saved plane's fluence laid out on its transverse axes.

    Attributes
    ----------
    fluence : numpy.ndarray
        Signed fluence in J/m^2 (J/m^2 per unit y width on a line), the same quantity
        as :func:`solprop.spatial.spatial_fluence`: broadband or absorbing fields can
        give a negative local value. Its shape is ``(n_r,)``, ``(n_x,)`` or
        ``(n_y, n_x)``, the axes of `axes` in order.
    axes : tuple of numpy.ndarray
        The node positions in m: ``(r,)``, ``(x,)`` or ``(y, x)``.
    axis_names : tuple of str
        The names of `axes`: ``('r',)``, ``('x',)`` or ``('y', 'x')``.
    z : float
        Position of the plane in m.
    """

    fluence: Float[np.ndarray, "*_axes"]
    axes: tuple[Float[np.ndarray, " _axis"], ...]
    axis_names: tuple[str, ...]
    z: float


def _recorded_flux(output: Output, space: object, z: float) -> SpatialFlux:
    """Return the plane measure a spatial record holds, at one position.

    - ``z``: position of the plane in m.
    """
    metadata = cast("RunMetadata", output.metadata)
    spatial = metadata.spatial
    if spatial is None or "flux_plan" not in spatial:
        msg = (
            "this spatial output carries no plane measure (flux_plan, SEP 34) and "
            "cannot be measured as an axial flux"
        )
        raise ProcessingError(msg)
    plan = flux_from_record(cast("Mapping[str, object]", spatial["flux_plan"]))
    return SpatialFlux(
        grid_of(output),
        cast("RadialGrid | FreeGrid | PlanarGrid", space),
        None,
        z,
        None,
        plan.at(z),
    )


def _plane_fluence(
    output: Output,
    index: int,
    z: float,
    space: RadialGrid | FreeGrid | PlanarGrid,
) -> Float[np.ndarray, " n_nodes"]:
    """Return a stored spatial plane's fluence at the transverse nodes.

    The plane is paired with the measure its own record rebuilds at its position, and
    measured by the functions that measure a live one.

    - ``z``: its position in m.
    - Returns: fluence in J/m^2, shape ``(n_nodes,)``, flattened as the run's nodes are.
    """
    field = _plane_field(output, index, None, convention="fft")
    flux = _recorded_flux(output, space, z)
    if isinstance(space, PlanarGrid):
        return planar_fluence(field, flux)
    return spatial_fluence(field, flux)


def fluence_map(
    output: Output, plane: int | None = None, *, z: float | None = None
) -> FluenceMap:
    """Lay one saved plane's fluence out on the run's transverse axes.

    Read from the record alone, in any bulk medium, so a file written by a script is
    read like one written from a recipe; only the selected plane is read. A hybrid
    planar file is refused by :func:`~solprop.processing.axes.spatial_grid_of`.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened memory or HDF5 output of a spatial run.
    plane : int or None, optional
        Index of the saved plane, negative from the end; default the last.
    z : float or None, optional
        Position of the plane instead, m; it must be a stored plane's to
        :data:`PLANE_TOLERANCE`. A nearby plane is never substituted. Refused beside
        a `plane`.

    Returns
    -------
    FluenceMap
        The fluence with its axes: ``(r,)``, ``(x,)`` or ``(y, x)``.

    Raises
    ------
    ProcessingError
        If the run has no transverse grid, the plane is not stored or is named both
        by index and by position, the record carries no plane measure, or the run is
        a hybrid planar file.

    Examples
    --------
    >>> from solprop.driver import Simulation, SimulationSettings
    >>> from solprop.grid import EnvelopeGrid, RadialGrid
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> from solprop.spatial import SpatialMedium
    >>> from solprop.stepper import PIController
    >>> simulation = Simulation.from_free(
    ...     EnvelopeGrid.from_limits(1e-3, 800e-9, (600e-9, 1.2e-6), 400e-15),
    ...     RadialGrid(1e-3, 16),
    ...     SpatialMedium(),
    ...     [],
    ...     SpatialPulse(
    ...         GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-9), 1e-4
    ...     ),
    ...     settings=SimulationSettings(
    ...         controller=PIController(rtol=1e-6, atol=1e-12),
    ...         save_planes=[1e-3],
    ...         dz_init=1e-3,
    ...         dz_max=1e-3,
    ...         backend="numpy_ref",
    ...         spatial_absorber=False,
    ...     ),
    ...     noise=None,
    ... )
    >>> beam = fluence_map(simulation.run(progress="none"))
    >>> beam.axis_names, beam.fluence.shape, beam.z
    (('r',), (16,), 0.001)
    """
    refuse_crystal(output, "fluence_map")
    space = spatial_grid_of(output)
    index, position = _selected(output, plane, z)
    fluence = _plane_fluence(output, index, position, space)
    if isinstance(space, RadialGrid):
        return FluenceMap(fluence, (np.asarray(space.r),), ("r",), position)
    if isinstance(space, LineGrid):
        return FluenceMap(fluence, (np.asarray(space.x),), ("x",), position)
    # Both flatten their nodes with x fastest (spatial_fluence, planar_fluence).
    x = np.asarray(space.x)
    return FluenceMap(
        fluence.reshape(space.n_y, x.size),
        (np.asarray(space.y), x),
        ("y", "x"),
        position,
    )


def _lineage(metadata: RunMetadata) -> tuple[str, ...]:
    """Return the configuration hashes a run descends from, oldest first.

    - Returns: its parent's lineage and its parent, or empty for a run launched
      directly.
    """
    reference = cast("Mapping[str, object]", metadata.reference)
    parent = reference.get("parent")
    if not isinstance(parent, Mapping):
        return ()
    plane = cast("Mapping[str, object]", parent).get("plane")
    if not isinstance(plane, Mapping):
        return ()
    record = cast("Mapping[str, object]", plane)
    earlier = tuple(cast("Sequence[str]", record.get("lineage", ())))
    return (*earlier, cast("str", record["source"]))


def _reference_record(metadata: RunMetadata) -> Mapping[str, object]:
    """Return a run's plane-reference record; refuse a run without one."""
    if metadata.reference is None:
        msg = (
            "this output's record carries no plane-reference record (SEP 31): its "
            "planes cannot be exchanged"
        )
        raise ProcessingError(msg)
    return metadata.reference


def _source_modes(metadata: RunMetadata, source: object) -> Sequence[Mode]:
    """Return the source simulation's mode set, checked by configuration hash."""
    record = cast(
        "RunMetadata",
        cast("Callable[[], object]", _source_part(source, "metadata"))(),
    )
    _check_source(metadata, record)
    return cast("Sequence[Mode]", _source_part(source, "modes"))


def _recipe_modes(output: Output) -> Callable[[], Sequence[Mode] | None]:
    """Return how to rebuild an output's mode set from the recipe it records.

    A callable, so that the simulation is built only when a plane's basis identity is
    read -- when the plane is coupled -- and not for a plane read for its field.

    - Returns: the callable; it returns None for a run from a script, whose planes'
      basis is then not known.
    """
    # A store keeps the recipe it read when it was opened, so this outlives the file.
    store = (
        output if isinstance(output, PlaneStore) and output.recipe is not None else None
    )

    def _rebuilt() -> Sequence[Mode] | None:
        if store is None:
            return None
        return Recipe.from_output(store, resolved=True).build().modes

    return _rebuilt


def _spatial_metric(
    metadata: RunMetadata,
    grid: TimeGrid,
    space: RadialGrid | FreeGrid,
    z: float,
    source: object | None,
) -> tuple[PlaneMetric, SpatialMedium | None, AdiabaticAdmission | None]:
    """Return a spatial plane's admittance metric, medium and path certificate.

    - ``z``: the plane's position, m.
    - Returns: the metric (with a resolved measure when the medium is at hand), the
      medium or None, and the path certificate the record rebuilds, or None.
    """
    spatial = cast("Mapping[str, object]", metadata.spatial)
    if "flux_plan" not in spatial:
        msg = "this spatial output carries no plane measure (flux_plan, SEP 34)"
        raise ProcessingError(msg)
    plan = flux_from_record(cast("Mapping[str, object]", spatial["flux_plan"]))
    admittance = axial_admittance(plan.at(z), grid.omega, slice(None))
    medium = None
    flux = None
    if source is not None:
        record = cast(
            "RunMetadata",
            cast("Callable[[], object]", _source_part(source, "metadata"))(),
        )
        _check_source(metadata, record)
        # The simulation that wrote a spatial run always holds its bulk medium.
        medium = cast("SpatialMedium", _source_part(source, "medium"))
        flux = SpatialFlux.resolve(grid, space, medium, z=z)
    metric = PlaneMetric(
        "admittance",
        admittance=admittance,
        weights=space.spectral_weights,
        scale=0.5 * EPS0 * C,
        flux=flux,
        space=space,
    )
    return metric, medium, plan.admission


def _check_source(metadata: RunMetadata, record: RunMetadata) -> None:
    """Refuse a ``source=`` simulation that did not write this output.

    As a resume does (ADR-066): the two records' configuration hashes must be equal.
    """
    if metadata.configuration_hash() != record.configuration_hash():
        msg = (
            "source= is not the simulation that wrote this output; "
            f"{metadata.summarise_differences(record)}"
        )
        raise ProcessingError(msg)


def _modal_profiles(
    modes: Sequence[Mode], grid: TimeGrid, position: float
) -> ScalarModeBasis | None:
    """Return an ordinary modal plane's scalar profiles from its source's modes.

    - ``position``: the plane's position, m.
    - Returns: the profiles; None for a mode family with angular structure, which has
      none.
    """
    try:
        return ScalarModeBasis.from_modes(modes, grid, position)
    except CouplingError:
        return None


def _general_parts(
    output: Output,
    metadata: RunMetadata,
    index: int,
    z: float,
    source: object | None,
) -> tuple[PlaneMetric, NodalField | None]:
    """Return a general modal plane's metric and, with its source, its E/H.

    - ``z``: the plane's position, m.
    - Returns: the metric -- the identity, the source's dense Gram at the plane, or
      unknown without a source -- and the nodal field or None.
    """
    modal = cast("Mapping[str, object]", metadata.modal)
    declared = cast("Mapping[str, object]", modal.get("metric") or {}).get("kind")
    if source is None:
        if declared in (None, "identity"):
            return PlaneMetric("identity"), None
        return (
            PlaneMetric(
                "unknown",
                reason=(
                    f"the basis metric is {declared!r} and the file stores its "
                    "identity, not its arrays: read the plane with source="
                ),
            ),
            None,
        )
    general = _source_part(source, "general")
    guide = _source_part(source, "guide")
    if general is None or not isinstance(guide, ModalGuide):
        msg = "source= carries no general modal guide"
        raise ProcessingError(msg)
    try:
        route = cast("GeneralModalRoute", general)
        _checked_tables(metadata, route.tables, guide)
        checked = ReferenceTables(route.tables, route.reference())
        # The E/H synthesis is electric_field's and magnetic_field's, admitted by
        # that name on every general basis.
        electric, magnetic, _ = _spectra(
            output, index, "electric_field", guide, checked
        )
        nodes, weights = _plane_rule(checked, guide, z)
    except OutputError as refused:
        msg = f"source= is not the reference this output was written with: {refused}"
        raise ProcessingError(msg) from refused
    kind = metadata.grid.kind
    nodal = NodalField(
        nodes,
        weights,
        fourier.spectrum_to_optics(electric, kind=kind),
        fourier.spectrum_to_optics(magnetic, kind=kind),
    )
    problem = cast("Callable[[], object]", _source_part(source, "translate"))()
    linear = _source_part(problem, "linear")
    matrix = metric_at(
        cast("ModalMetricTables | None", _source_part(linear, "modal_metric")), z
    )
    metric = (
        PlaneMetric("identity")
        if matrix is None
        else PlaneMetric("dense", matrix=np.conj(matrix))
    )
    return metric, nodal


def _outside_crystal(
    output: Output,
    exit: object,
    plane: int | None,
    z: float | None,
    source: object | None,
) -> FieldPlane:
    """Return a crystal run's plane outside its exit face; refuse it without one."""
    # Here: the exit module selects its plane with this module's helpers.
    from solprop.processing.crystal_exit import (  # noqa: PLC0415
        _refuse_no_face,
        crystal_exit,
    )

    if exit is None:
        msg = (
            "field_plane reads a crystal run's plane outside the crystal, through its "
            "exit face, which has no default: state it, exit=Face(outside, model), "
            "with the outside SpatialMedium and the model 'reflectionless' or "
            "'fresnel'. The field inside is read by solprop.processing.crystal"
        )
        raise ProcessingError(msg)
    _refuse_no_face(exit, "exit")
    if source is not None:
        msg = (
            "source= is not used with exit=: a crystal file holds all that its exit "
            "needs. Leave source= out"
        )
        raise ProcessingError(msg)
    return crystal_exit(output, cast("Face", exit), plane, z=z)[0]


def field_plane(
    output: Output,
    plane: int | None = None,
    *,
    z: float | None = None,
    source: object | None = None,
    exit: Face | None = None,
) -> FieldPlane:
    """Read one saved plane of a run as a :class:`~solprop.coupling.plane.FieldPlane`.

    The samples are the stored optics-convention spectrum, unchanged. The reference
    is rebuilt from the run's plane-reference record (SEP 31) at the
    plane's stored position; the metric is the run's own at that position -- the
    axial admittance of a spatial plane (SEP 34), the identity for ordinary
    true-power coefficients, a general basis's Gram; the path certificate is the
    :class:`~solprop.adiabatic.AdiabaticAdmission` the spatial record rebuilds. The
    basis is derived here, since a file records none
    (:meth:`~solprop.coupling.plane.PlaneBasis.of_run`): a spatial or general modal
    one from the file, an ordinary mode set's from its modes at the plane -- the
    source's, or those the output's recorded recipe rebuilds, built only when the
    identity is first read, which only coupling does -- and unknown (None) for a run
    from a script read without its source, which ``same_basis`` then refuses to copy.
    Radial, Cartesian, ordinary modal and general modal runs are read; a hybrid
    planar run is refused by name, and so is a run with the modified noise model,
    whose auxiliary noise phase is not reconstructed into the plane.

    A crystal run's plane is read outside the crystal, through the exit face `exit`
    (:func:`~solprop.processing.crystal_exit.crystal_exit`, which returns the exit's
    energy account beside it).

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened memory or HDF5 output whose record carries its plane reference.
    plane : int or None, optional
        Index of the saved plane, negative from the end; default the last.
    z : float or None, optional
        Position of the plane instead, m; it must be a stored plane's to
        :data:`PLANE_TOLERANCE`. A nearby plane is never substituted. Refused beside
        a `plane`.
    source : solprop.driver.Simulation or None, optional
        The simulation that wrote the output, for what the file deliberately does
        not embed: a general guide's E/H reference and a dense Gram, checked against
        the file's identities; a spatial run's medium, or an ordinary mode set's
        basis and scalar profiles (:class:`~solprop.coupling.models.ScalarModeBasis`,
        for a capillary's HE1m or a step-index fibre's HE1m modes), checked by
        configuration hash. Not needed otherwise.
    exit : solprop.crystal.Face or None, optional
        The exit face of a crystal run: the medium outside it and its model. Required
        on a crystal run, which has no default face, and refused on any other.

    Returns
    -------
    solprop.coupling.FieldPlane
        The plane.

    Raises
    ------
    ProcessingError
        If the output holds no record or no plane reference, both `plane` and `z`
        are given, the selection names no stored plane, the run is planar or used
        the modified noise model, `source` is not the run that wrote it, `exit` is
        missing on a crystal run or given on another, or `source` is given with it;
        and as :func:`~solprop.processing.crystal_exit.crystal_exit`.
    solprop.exceptions.TranslationError
        As :func:`~solprop.processing.crystal_exit.crystal_exit`.
    solprop.recipe.RecipeError
        If the recipe the output records no longer builds its simulation.

    Examples
    --------
    >>> from solprop.driver import Simulation
    >>> from solprop.processing import field_plane
    >>> simulation = Simulation.from_gnlse(
    ...     0.11, 0.01, [0.0, 0.0, -1.183e-26], wavelength=835e-9,
    ...     wavelength_limits=(500e-9, 2e-6), trange=1.2e-12,
    ...     width=100e-15, peak_power=9.8, shape="sech", n_save=3,
    ... )
    >>> plane = field_plane(simulation.run())
    >>> plane.kind, plane.geometry.z, plane.units
    ('modal', 0.01, 'sqrt(W)')
    >>> plane.basis.identity is None  # a run from a script, read without its source
    True
    """
    metadata = output.metadata
    if metadata is None:
        msg = "field_plane needs an opened output holding its run record"
        raise ProcessingError(msg)
    if metadata.crystal is not None:
        return _outside_crystal(output, exit, plane, z, source)
    if exit is not None:
        msg = (
            "exit= is the exit face of a crystal run, and this is a "
            f"{metadata.simulation_kind!r} run: read its plane without exit="
        )
        raise ProcessingError(msg)
    record = _reference_record(metadata)
    if metadata.noise is not None and metadata.noise.model == "modified":
        # A modified-noise run injects its one-photon background as a source term
        # and saves the field without it; the auxiliary ``noise_phase`` is what lets
        # processing restore the background. Exchanging the stored samples alone
        # would silently drop it in the next stage (SEP 31 section 4.7).
        msg = (
            "this run used the modified noise model, whose saved field leaves the "
            "one-photon background to the auxiliary noise_phase; that phase is not "
            "reconstructed into a plane, so its planes are not exchanged: rerun with "
            "noise='input' or noise=None to couple the output"
        )
        raise ProcessingError(msg)
    index, position = _selected(output, plane, z)
    samples = _plane_field(output, index, None, convention="optics")
    grid = grid_of(output)
    if metadata.simulation_kind == "slab":
        msg = (
            "a hybrid planar run's columns are slab amplitudes per y frequency; "
            "planar planes are not exchanged in this release"
        )
        raise ProcessingError(msg)
    reference = reference_at(record, position)
    provenance = PlaneProvenance(
        metadata.configuration_hash(), index, position, _lineage(metadata), ()
    )
    geometry = PlaneGeometry(position)
    if metadata.simulation_kind in ("radial", "free"):
        # A planar plane was refused above: this is a radial or Cartesian grid.
        space = cast("RadialGrid | FreeGrid", spatial_grid_of(output))
        basis = PlaneBasis.of_run(metadata.simulation_kind, space=space)
        kind = basis.kind
        metric, medium, certificate = _spatial_metric(
            metadata, grid, space, position, source
        )
        return FieldPlane(
            kind,
            samples,
            grid,
            "V m" if kind == "radial" else "V/m",
            basis,
            reference,
            geometry,
            metric,
            "zero",
            medium,
            certificate,
            provenance=provenance,
        )
    labels = tuple(
        cast("str", mode.label["display_label"])
        for mode in metadata.modes
        if mode.label is not None
    )
    general = capability_of(metadata) == "general_modal"
    # The source is in hand and checked, so its modes are read now; a recipe is built
    # only if the basis identity is read, which only coupling does.
    modes = None if general or source is None else _source_modes(metadata, source)
    basis = PlaneBasis.of_run(
        metadata.simulation_kind,
        labels=labels,
        modal=metadata.modal,
        modes=_recipe_modes(output) if modes is None and not general else modes,
        grid=grid,
        z=position,
    )
    kind = basis.kind
    nodal = None
    profiles = None
    metric = PlaneMetric("identity")
    if general:
        metric, nodal = _general_parts(output, metadata, index, position, source)
    elif source is not None and modes is not None:
        profiles = _modal_profiles(modes, grid, position)
    return FieldPlane(
        kind,
        samples,
        grid,
        "sqrt(W)",
        basis,
        reference,
        geometry,
        metric,
        "zero",
        nodal=nodal,
        provenance=provenance,
        profiles=profiles,
    )
