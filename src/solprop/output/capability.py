# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""What a stored basis admits: the accessor gate of the run record.

A run's record names the **capability** of its mode axis (:data:`BasisCapability`: an
ordinary orthogonal modal basis, a general modal guide, a spatial beam, or a crystal's
equal-flux branch amplitudes), and every accessor that capability does not admit is
refused by name rather than redefined.

- The gate: :func:`declared_capability` (of a translated problem) and
  :func:`capability_of` (of a stored record) say which capability applies;
  :data:`ACCESSOR_WHITELIST` and :func:`refusal_for` what it admits and why not;
  :func:`withheld_accessors` and :func:`withheld_from` what a run withholds beyond it.
  The name sets come from :mod:`solprop.stats.catalogue`, so that a translation module
  records them without importing an output one.
- The per-channel readers: :func:`reading_refusal` refuses the processing readers and
  plots on a basis they do not describe, and :data:`COLUMN_READINGS` names the readers
  of a spatial file's columns as modes with the spatial functional to use instead
  (:func:`spatial_field_unit` gives those columns' unit); on a crystal file it admits
  only :data:`CRYSTAL_READERS`.
- :func:`quantities` returns a :class:`Quantity` per derived quantity of a file
  (:data:`QuantityKind`: a physical flux or a coordinate quantity, with its unit), and
  :func:`compression_refusal` why the compressors refuse a basis.

The four doors the gate is applied at, and what each capability admits, are in
``docs/guide/results/statistics.md`` ("Which names a basis admits").
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from solprop.output.metadata import RunMetadata
from solprop.stats.catalogue import (
    _GAS_OR_SPATIAL_NAMES,
    _STEP_DIAGNOSTICS,
    ACCESSOR_ADVICE,
    CATALOGUE,
    CRYSTAL_STATISTICS,
    GENERAL_MODAL_ACCESSORS,
    WITHHELD_WITH_A_FLOW,
    crystal_refusal,
)

__all__ = [
    "ACCESSOR_ADVICE",
    "ACCESSOR_WHITELIST",
    "CAPABILITIES",
    "COLUMN_READINGS",
    "CRYSTAL_READERS",
    "GENERAL_MODAL_ACCESSORS",
    "BasisCapability",
    "Quantity",
    "QuantityKind",
    "capability_of",
    "compression_refusal",
    "declared_capability",
    "quantities",
    "reading_refusal",
    "refusal_for",
    "spatial_field_unit",
    "withheld_accessors",
    "withheld_from",
]

BasisCapability = Literal["modal", "general_modal", "spatial", "crystal"]
"""Which kind of basis a run's mode axis is, and so which accessors it admits."""

CAPABILITIES: tuple[BasisCapability, ...] = (
    "modal",
    "general_modal",
    "spatial",
    "crystal",
)
"""Every declared basis capability, in the order the manual lists them."""

_GENERAL_ONLY: frozenset[str] = frozenset(
    {
        "physical_energy",
        "spectral_flux",
        "analytic_flux",
        "reconstructed_flux",
        "coordinate_intensity",
        "instantaneous_flux",
        "electric_field",
        "magnetic_field",
        "plane_nodes",
        "channel_amplitudes",
    }
)
"""Accessors that need a certified metric and a stored E/H reference.

These ten are what an ordinary modal or spatial run is refused.
``channel_amplitudes`` is among them although it takes
two arrays and a table rather than an opened handler, and so is never asked of a
record: it is here so that the one direction a caller could reach -- inverting a nodal
E/H pair a run of another basis produced -- is refused for the right reason.
"""

ACCESSOR_WHITELIST: Mapping[BasisCapability, frozenset[str] | None] = {
    "modal": None,
    "general_modal": GENERAL_MODAL_ACCESSORS,
    "spatial": None,
    "crystal": CRYSTAL_STATISTICS,
}
"""Which statistics and accessors each capability admits.

``None`` means "every name this run has always had, and no general one".

An orthogonal modal run and a spatial run keep every statistic they have always had --
this table never narrows an existing route's statistics -- and refuse the ten names of
``_GENERAL_ONLY``, which need a certified flux metric and a stored E/H reference
they do not carry. A general modal run admits exactly its own list, plus the
basis-independent step diagnostics section 6 allows. A crystal run admits exactly the
crystal route's statistics (SEP 8 section 6.5), each other name refused with its
group's reason (:func:`solprop.stats.catalogue.crystal_refusal`).

The table is read at every door, so it speaks of statistic names, and on a spatial
run those are the physical flux the run recorded. What it does not cover is the
processing readers that take each column of a file's mode axis for a modal amplitude:
on a spatial file those are refused at the processing door by :data:`COLUMN_READINGS`,
not here, because ``energy`` the statistic is admitted where ``energy`` the reader of
the stored columns is not.
"""

COLUMN_READINGS: Mapping[str, str] = MappingProxyType(
    {
        "energy": "use solprop.spatial.spatial_energy{slab}",
        "peak_power": "use the largest value of solprop.spatial.spatial_power",
        "get_power": "use solprop.spatial.spatial_power",
        "get_spectral_density": "{spectrum}",
        "fwhm_t": "use solprop.processing.fwhm of solprop.spatial.spatial_power",
        "fwhm_f": "{spectrum}",
        "time_bandwidth": "use solprop.processing.fwhm of "
        "solprop.spatial.spatial_power for the duration; for the bandwidth, {spectrum}",
        "arrival_time": "use solprop.processing.moment of "
        "solprop.spatial.spatial_power",
        "field_autocorrelation": "use solprop.spatial.spatial_energy for its value at "
        "zero delay",
        "intensity_autocorrelation": "use solprop.spatial.spatial_power",
        "coherence_time": "it is the width of the transform of a spectrum: {spectrum}",
        "prop_2d": "use solprop.spatial.spatial_power at each saved plane for the "
        "temporal map; for the spectral map, {spectrum}",
        "time_1d": "use solprop.spatial.spatial_power for the power; get_field reads "
        "a column's field, in the file's own units",
        "spec_1d": "{spectrum}",
        "plot_energy": "use the run's stats/energy, which is the beam's energy at each "
        "plane",
    }
)
"""The readers that take each column of a file's mode axis for a modal amplitude.

Each of the processing and plotting readers named here forms ``|a|^2`` of a column in
the square root of watts and sums it over polarisation and, on request, over columns.
This is the one list of what a spatial file refuses. The value of each entry is what to
use instead, a functional of :mod:`solprop.spatial` on a saved plane and its
:class:`~solprop.spatial.SpatialFlux`; ``{spectrum}`` and ``{slab}`` stand for the
route's own spectral functional and slab-mode energy, which :func:`reading_refusal`
fills in, so that the advice names only what works on the file's route. On a modal or
general modal file these readers are what they always were.
"""

_SPECTRUM_ADVICE: Mapping[str, str] = MappingProxyType(
    {
        "radial": "use solprop.spatial.spatial_energy_spectrum (J per bin, or J/m per "
        "bin on a line, in the measure of the run's stats/energy), the "
        "spectral_energy of the plane solprop.processing.field_plane reads (which "
        "includes the axial field), or "
        "solprop.spatial.on_axis_spectrum on the axis",
        "planar": "use solprop.spatial.spatial_energy_spectrum (J per bin, summed "
        "over the slab modes and y frequencies)",
    }
)
"""The spectral functional of each spatial route.

The Cartesian and line routes share the radial one's. The planar route, whose planes
``field_plane`` refuses and which has no axis, has the per-bin split of the stored slab
amplitudes alone.
"""

_BEAM_STATISTICS: frozenset[str] = frozenset(
    {
        "energy",
        "peak_intensity",
        *(
            name
            for name, entry in CATALOGUE.items()
            if "spatial_geometry" in entry.requires
        ),
    }
)
"""The statistics a spatial run measures of its beam, which a refusal may point to."""

_MEASURES: Mapping[str, str] = MappingProxyType({"plot_energy": "energy"})
"""The whitelisted name a reader measures, where it is not the reader's own.

A plot of the energy is admitted wherever ``energy`` is, and refused with its text on a
general modal file.
"""

CRYSTAL_READERS: frozenset[str] = frozenset(
    {
        "grid_of",
        "nearest_plane",
        "layout",
        "crystal_field_map",
        "rebuilt_field_map",
        "laboratory_field",
        "branch_amplitudes",
        "crystal_statistic",
        "crystal_exit",
        "field_plane",
    }
)
"""The readers a crystal file admits, by name; every other reader is refused.

A crystal file's mode axis holds equal-flux branch amplitudes in V/m per transverse
column, which no reader of modal or spatial columns interprets (SEP 8 section 5.6):
only the readers of the file's layout, of :mod:`solprop.processing.crystal` and of
the field outside its exit face (:func:`solprop.processing.crystal_exit.crystal_exit`,
and ``field_plane`` with ``exit=``) read it. A separate set from the statistics
:data:`ACCESSOR_WHITELIST` admits, because the readers named ``energy`` and
``peak_power`` read columns as modes in sqrt(W) while the statistics of those names are
crystal statistics.
"""

_WHITELISTED: frozenset[str] = frozenset(
    {*CATALOGUE, *GENERAL_MODAL_ACCESSORS, *_GENERAL_ONLY}
)
"""The names :data:`ACCESSOR_WHITELIST` speaks of: statistics and the general accessors.

A reader of no such name -- a trace, a density, a plot -- is admitted on every modal
basis, as it always was, and only :data:`COLUMN_READINGS` can refuse it.
"""

_GENERIC_ADVICE = (
    "physical_energy, analytic_flux, or reconstructed E/H with an explicit detector "
    "definition"
)


def declared_capability(
    *, general_modal: bool, spatial: bool, crystal: bool = False
) -> BasisCapability:
    """Return the capability a translated problem declares.

    The problem-side companion of :func:`capability_of`, for the two places that hold
    a problem rather than a record: the run loop's statistics admission and the
    reference backend's own ``stats``. A crystal problem is ``"crystal"`` whatever
    the other two say: its plane wave has no geometry and would read as modal.

    Parameters
    ----------
    general_modal : bool
        Whether ``transform.modal_tables`` is set, which is what makes a run a
        general modal one.
    spatial : bool
        Whether ``transform.geometry`` is set, which is what makes it a radial or
        Cartesian beam.
    crystal : bool, optional
        Whether the route carries crystal tables
        (:func:`solprop.translate.routes.crystal_tables_of`), which is what makes it
        a crystal run.

    Returns
    -------
    str
        One of :data:`CAPABILITIES`.

    Examples
    --------
    >>> from solprop.output.capability import declared_capability
    >>> declared_capability(general_modal=True, spatial=False)
    'general_modal'
    >>> declared_capability(general_modal=False, spatial=False)
    'modal'
    >>> declared_capability(general_modal=False, spatial=True, crystal=True)
    'crystal'
    """
    if crystal:
        return "crystal"
    if general_modal:
        return "general_modal"
    return "spatial" if spatial else "modal"


def capability_of(metadata: RunMetadata) -> BasisCapability:
    """Return the capability a stored record declares.

    A record whose modal identity declares the **general modal basis** is a general
    modal run; a radial or Cartesian run is spatial; everything else -- including
    a record that carries no modal identity at all, and
    a capillary carrying a coherent wall block, whose identity declares the same
    orthogonal ``HE_1m`` basis it always had -- is the ordinary modal basis. It is
    keyed on ``modal["basis"]`` rather than on the identity being present at all
    because a second route (a capillary with a coherent wall) carries an identity of
    its own, and a coupled flow through a basis does not change the basis; a general
    modal record declares ``"general_modal"`` there, so nothing already stored reads
    differently. A record of kind ``"crystal"`` is a crystal run, first.

    Parameters
    ----------
    metadata : solprop.output.metadata.RunMetadata
        The record read back from a handler.

    Returns
    -------
    str
        One of :data:`CAPABILITIES`.

    Examples
    --------
    >>> from solprop.output.capability import capability_of
    >>> from solprop.output.metadata import _example_metadata
    >>> capability_of(_example_metadata())
    'modal'
    """
    if metadata.simulation_kind == "crystal":
        return "crystal"
    if metadata.modal is not None and metadata.modal.get("basis") == "general_modal":
        return "general_modal"
    return (
        "spatial" if metadata.simulation_kind in ("radial", "free", "slab") else "modal"
    )


def refusal_for(
    capability: BasisCapability,
    names: Sequence[str],
    *,
    withheld: Sequence[str] = (),
    grid_kind: Literal["field", "envelope"] = "field",
) -> str | None:
    """Return why the first inadmissible accessor is inadmissible, or ``None``.

    The one text both doors use, so that a name refused at admission and the same
    name refused in processing say the same thing. The message names the basis and
    the replacement, and never redefines the old name.

    **Each name is refused for its own reason.** A per-channel power name is refused
    because a general basis's coordinate quantities are not additive; a gas or
    spatial name is refused because this guide has no gas fill and no transverse
    geometry, which is not a statement about the basis at all; and a
    basis-independent step diagnostic is admitted here whatever the basis, so that
    whoever owns its real reason is the one that refuses it.

    Parameters
    ----------
    capability : {'modal', 'general_modal', 'spatial', 'crystal'}
        What the run's basis is, from :func:`capability_of` or
        :func:`declared_capability`. A crystal run's refusal is the route's, of
        :func:`solprop.stats.catalogue.crystal_refusal` on a line or Cartesian grid:
        a plane wave's two further refusals need its kind, which the problem doors
        hold.
    names : collections.abc.Sequence
        The accessor or statistic names asked for, in the order they were asked.
    withheld : collections.abc.Sequence, optional
        Names the basis admits in general but **this run** does not publish: a
        declared basis of a split block executes through a coupled flow whose
        channels beat, so a per-channel propagation constant is the block's mean and
        ``zdw`` from it is a number that propagates nothing. The route withholds the
        name from its record and every door refuses it by name.
    grid_kind : {'field', 'envelope'}, optional
        The kind of the run's time grid, a field grid by default: on an envelope
        grid a crystal run also refuses the statistics the route refuses there
        (:data:`~solprop.stats.catalogue.CRYSTAL_ENVELOPE_REFUSED`). A file's is
        its grid record's ``kind``.

    Returns
    -------
    str or None
        The refusal, or ``None`` when every name is admitted.

    Examples
    --------
    >>> from solprop.output.capability import refusal_for
    >>> refusal_for("general_modal", ["peak_power"])[:34]
    'peak_power is unavailable for this'
    >>> refusal_for("modal", ["energy"]) is None
    True
    >>> refusal_for("general_modal", ["quadrature_error"]) is None
    True
    >>> refusal_for("general_modal", ["zdw"], withheld=("zdw",))[:30]
    'zdw is unavailable for this ru'
    """
    if capability == "crystal":
        return crystal_refusal(names, "cartesian", grid_kind)
    allowed = ACCESSOR_WHITELIST[capability]
    for name in names:
        if name in withheld:
            return (
                f"{name} is unavailable for this run: its declared change of basis "
                "couples channels whose propagation constants differ, so the block "
                "executes through a coupled flow and a per-channel propagation "
                "constant is the block's mean, from which the statistic would be a "
                "number that propagates nothing. Ask "
                "the plain basis for it"
            )
        if allowed is None:
            if name not in _GENERAL_ONLY:
                continue
            return (
                f"{name} is unavailable for this {capability} run: it needs a "
                "general modal guide's certified flux metric and the stored E/H "
                "reference of its run record, and this record carries neither, so "
                "the number would be a promise the file cannot keep. Use the "
                "existing energy, peak_power and peak_intensity accessors, which "
                "are what this basis does define"
            )
        if name in allowed or name in _STEP_DIAGNOSTICS:
            continue
        if name in _GAS_OR_SPATIAL_NAMES:
            return (
                f"{name} is unavailable for this general modal guide: it needs a "
                "gas fill or a spatial geometry this guide has none of. A guide's "
                "material regions declare their own responses at fixed density, "
                "and its channels are solved on a transverse quadrature rather "
                "than on a radial or Cartesian grid, so there is no pressure, no "
                "ionised species and no beam width to report. This is not a "
                "statement about the basis"
            )
        return (
            f"{name} is unavailable for this nonorthogonal or three-component "
            f"modal basis; use {ACCESSOR_ADVICE.get(name, _GENERIC_ADVICE)}. A "
            "general modal guide resolves E_x, E_y and E_z at its own quadrature "
            "nodes, and its coordinate quantities are not additive, so the old "
            "name is refused rather than redefined. "
            f"This basis admits {', '.join(sorted(allowed))}"
        )
    return None


def reading_refusal(
    metadata: RunMetadata, name: str, *, recorded: Sequence[str] = ()
) -> str | None:
    """Return why a reader of a stored record refuses it, or ``None``.

    The processing door of the gate, for the readers that see only the stored record:
    on a spatial record a reader of :data:`COLUMN_READINGS` is refused, because it
    would read each transverse column as a modal amplitude in sqrt(W); otherwise a
    name :data:`ACCESSOR_WHITELIST` speaks of is asked of :func:`refusal_for`, with
    the names the record withholds. A reader of no such name -- a trace, a density, a
    plot -- is admitted on every modal basis, as it always was. On a crystal record
    every reader but :data:`CRYSTAL_READERS` is refused, first, whatever its name: the
    readers ``energy`` and ``peak_power`` read columns as modes although the crystal
    statistics of those names are admitted.

    Parameters
    ----------
    metadata : solprop.output.metadata.RunMetadata
        The stored record.
    name : str
        The reader or accessor asked for, which the refusal names.
    recorded : collections.abc.Sequence, optional
        The statistics the file holds. A spatial refusal points to those of them that
        measure the beam, and to none the run did not record.

    Returns
    -------
    str or None
        The refusal, or ``None`` when the record admits `name`.

    Examples
    --------
    >>> from dataclasses import replace
    >>> from solprop.output.capability import reading_refusal
    >>> from solprop.output.metadata import _example_metadata
    >>> reading_refusal(_example_metadata(), "get_power") is None
    True
    >>> radial = replace(
    ...     _example_metadata(),
    ...     simulation_kind="radial",
    ...     spatial={"geometry": "radial", "flux_model": "scalar-axial-admittance"},
    ... )
    >>> reading_refusal(radial, "get_power", recorded=["energy"])[:44]
    'get_power measures modal amplitudes and this'
    """
    capability = capability_of(metadata)
    if capability == "crystal":
        if name in CRYSTAL_READERS:
            return None
        return (
            f"{name} reads modal or spatial columns; a crystal file holds equal-flux "
            "branch amplitudes in V/m: use solprop.processing.crystal"
        )
    if capability == "spatial" and name in COLUMN_READINGS:
        return _column_refusal(metadata, name, recorded)
    measured = _MEASURES.get(name, name)
    if measured not in _WHITELISTED:
        return None
    return refusal_for(capability, [measured], withheld=withheld_from(metadata))


def _spatial_route(metadata: RunMetadata) -> str:
    """Return a spatial record's route: radial, Cartesian, line or planar."""
    kind = metadata.simulation_kind
    if kind == "free":
        # A line grid runs as the free transform with one y sample, and is the only
        # free grid measured per metre of y.
        per_width = metadata.transverse_measure == "per_unit_width"
        return "line" if per_width else "Cartesian"
    return "planar" if kind == "slab" else kind


_SPATIAL_FIELD_UNITS: Mapping[str, str] = MappingProxyType(
    {"radial": "V m", "Cartesian": "V/m", "line": "V/m", "planar": "sqrt(W/m)"}
)
"""The unit of a spatial route's stored field: a radial Hankel spectrum, a Cartesian
or line field, or a planar slab amplitude per y frequency."""


def spatial_field_unit(metadata: RunMetadata) -> str:
    """Return the unit of a spatial record's stored field.

    Parameters
    ----------
    metadata : solprop.output.metadata.RunMetadata
        The record of a spatial run (radial, free or slab).

    Returns
    -------
    str
        ``"V m"`` for a radial Hankel spectrum, ``"V/m"`` for a Cartesian or line
        field, ``"sqrt(W/m)"`` for a planar slab amplitude per y frequency.
    """
    return _SPATIAL_FIELD_UNITS[_spatial_route(metadata)]


def _column_refusal(metadata: RunMetadata, name: str, recorded: Sequence[str]) -> str:
    """Return a spatial file's refusal of a column reader, with its route's advice."""
    route = _spatial_route(metadata)
    advice = COLUMN_READINGS[name].format(
        spectrum=_SPECTRUM_ADVICE.get(route, _SPECTRUM_ADVICE["radial"]),
        slab=" (planar_mode_energy per slab mode)" if route == "planar" else "",
    )
    beam = [one for one in recorded if one in _BEAM_STATISTICS]
    statistics = (
        f"; the run's own beam statistics are {', '.join(beam)}" if beam else ""
    )
    return (
        f"{name} measures modal amplitudes and this is a {route} run, whose columns "
        f"are not: {advice}{statistics}. A column here is a field sample or a slab "
        "amplitude, and each spatial functional takes a saved plane's field and its "
        "SpatialFlux"
    )


def withheld_accessors(*, general_modal: bool, coupled_flow: bool) -> tuple[str, ...]:
    """Return the names a problem withholds beyond its basis's whitelist.

    A general modal problem carrying ``linear.coupled_flow`` executes a declared
    basis of a split block, whose per-channel propagation constant is the block's
    mean, so it withholds :data:`solprop.stats.catalogue.WITHHELD_WITH_A_FLOW`;
    every other problem withholds nothing. The two execution doors pass this to
    :func:`refusal_for`, and the route leaves the same names out of the record's
    published list so that the file doors agree (:func:`withheld_from`).

    Parameters
    ----------
    general_modal : bool
        Whether ``transform.modal_tables`` is set.
    coupled_flow : bool
        Whether ``linear.coupled_flow`` is set.

    Returns
    -------
    tuple of str
        The withheld names, sorted; empty for every problem without a split block.

    Examples
    --------
    >>> from solprop.output.capability import withheld_accessors
    >>> withheld_accessors(general_modal=True, coupled_flow=True)
    ('zdw',)
    >>> withheld_accessors(general_modal=False, coupled_flow=True)
    ()
    """
    if not (general_modal and coupled_flow):
        return ()
    return tuple(sorted(WITHHELD_WITH_A_FLOW))


def withheld_from(metadata: RunMetadata) -> tuple[str, ...]:
    """Return the names a stored record withholds beyond its basis's whitelist.

    The file doors' half of :func:`withheld_accessors`: a general modal record whose
    published ``accessors`` list leaves out a name of
    :data:`solprop.stats.catalogue.WITHHELD_WITH_A_FLOW` was written by a split-block
    route, and the name is refused from the file exactly as it was from the run. A
    record of any other basis, or one with no published list, withholds nothing.

    Parameters
    ----------
    metadata : solprop.output.metadata.RunMetadata
        The stored record.

    Returns
    -------
    tuple of str
        The withheld names, sorted.
    """
    if capability_of(metadata) != "general_modal" or metadata.modal is None:
        return ()
    published = metadata.modal.get("accessors")
    if not isinstance(published, list):
        return ()
    return tuple(sorted(name for name in WITHHELD_WITH_A_FLOW if name not in published))


QuantityKind = Literal["physical", "coordinate"]
"""Whether a derived quantity is a physical flux, or a quantity of the coordinates."""


@dataclass(frozen=True)
class Quantity:
    """What a derived quantity of a file is.

    Attributes
    ----------
    kind : {'physical', 'coordinate'}
        A physical flux, which sums to the pulse's power and energy, or a quantity
        of the basis's coordinates, which does not on a basis with cross terms.
    unit : str
        Its unit.
    """

    kind: QuantityKind
    unit: str


def quantities(metadata: RunMetadata, basis: BasisCapability) -> dict[str, Quantity]:
    """Return what each derived quantity of a stored record is on its basis.

    On an orthogonal modal basis the power, energy, spectral density and field are
    physical; on a general one they are coordinate quantities (whose physical energy
    is :func:`solprop.processing.modal.physical_energy`). On a spatial grid there is
    only the field, per transverse column in its route's stored unit: the readers that
    would give the power, energy and spectral density read the columns as modes and
    refuse the file (:func:`reading_refusal`). A crystal file holds the field alone too,
    as equal-flux branch amplitudes in V/m.

    Parameters
    ----------
    metadata : solprop.output.metadata.RunMetadata
        The stored record, which gives a spatial route's field unit.
    basis : {'modal', 'general_modal', 'spatial', 'crystal'}
        The record's basis, from :func:`capability_of`.

    Returns
    -------
    dict
        :class:`Quantity` by name: ``power`` (W), ``energy`` (J),
        ``spectral_density`` (J s/rad) and ``field`` (sqrt(W)) on a modal basis;
        ``field`` alone on a spatial one, and in V/m on a crystal one.

    Examples
    --------
    >>> from solprop.output.capability import quantities
    >>> from solprop.output.metadata import _example_metadata
    >>> quantities(_example_metadata(), "general_modal")["energy"]
    Quantity(kind='coordinate', unit='J')
    """
    if basis == "spatial":
        return {"field": Quantity("coordinate", spatial_field_unit(metadata))}
    if basis == "crystal":
        return {"field": Quantity("coordinate", "V/m")}
    kind: QuantityKind = "physical" if basis == "modal" else "coordinate"
    return {
        "power": Quantity(kind, "W"),
        "energy": Quantity(kind, "J"),
        "spectral_density": Quantity(kind, "J s/rad"),
        "field": Quantity(kind, "sqrt(W)"),
    }


def compression_refusal(basis: BasisCapability) -> str | None:
    """Return why the compressors refuse a basis, or ``None`` when they admit it.

    Every compressor's objective sums ``|a|^2`` over the selected modes and
    polarisations, which is the physical power only on an orthogonal modal basis. A
    general modal, spatial or crystal run's coordinates are not that, so it is refused
    by name rather than optimised on a quantity that is not a power.

    Parameters
    ----------
    basis : {'modal', 'general_modal', 'spatial', 'crystal'}
        The output's basis, from :func:`capability_of`.

    Returns
    -------
    str or None
        The refusal, or ``None`` on an orthogonal modal basis.

    Examples
    --------
    >>> from solprop.output.capability import compression_refusal
    >>> compression_refusal("modal") is None
    True
    >>> compression_refusal("spatial")[:47]
    'compression requires orthogonal modal power amp'
    """
    if basis == "modal":
        return None
    return (
        f"compression requires orthogonal modal power amplitudes, and this is a "
        f"{basis} output: its summed |a|^2 is not a physical power, so it needs an "
        "explicit physical-flux objective"
    )
