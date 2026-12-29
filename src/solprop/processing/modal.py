# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Physical E and H on a saved plane of a general modal run, and what they measure.

A general modal file stores channel amplitudes on a coordinate axis, not a physical
field, and records the guide's identity rather than its E/H reference arrays. This
module is the way back: :func:`reference_tables` rebuilds the run's tables and its
E/H reference from the guide, a :class:`ReferenceTables` (``guide=`` is **required**
everywhere; ``tables=`` reuses one rebuild), checking the tables, the guide's sampling
and its regions against the stored identity path by path, and refusing the first
entry that disagrees. A run does not hold the E/H reference (SEP 55), so a rebuild is
the only way to it.

- Fields: :func:`electric_field` and :func:`magnetic_field` (V/m, A/m at the guide's
  nodes), :func:`plane_nodes` (where those nodes are, with their area weights) and
  :func:`channel_labels`. A guide whose geometry moves along z is solved again at each
  plane's own position.
- What a detector sees: :func:`reconstructed_flux` (cycle-averaged),
  :func:`instantaneous_flux` (with its sum-frequency term), :func:`coordinate_intensity`
  (per channel, **not additive**) and :func:`physical_energy`.
- :func:`channel_amplitudes` inverts a nodal E/H pair, on the entrance reference only.

These names are admitted on a general modal basis and refused on every other
(:mod:`solprop.output.capability`). The manual covers this in
``docs/guide/results/reading-output.md`` and ``docs/guide/results/resuming.md``
("Reading E and H back").
"""

import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
from jaxtyping import Complex, Float, Inexact
from scipy.special import j0

from solprop import fourier, stats
from solprop.exceptions import ModeError, OutputError, TranslationError
from solprop.grid import TimeGrid
from solprop.modes.guide import ModalGuide
from solprop.modes.path import path_rule, path_snapshot
from solprop.modes.protocol import ChannelLabel
from solprop.modes.tables import (
    DEFAULT_GRAM_ATOL,
    raised_supports,
    sample_modal_table,
)
from solprop.modes.vector import ModalNodeRule
from solprop.output.capability import capability_of, refusal_for, withheld_from
from solprop.output.metadata import RunMetadata
from solprop.output.records import Convention
from solprop.output.store import Output
from solprop.processing._saved import (
    stored_spectrum,
)
from solprop.processing.axes import (
    _plane_index,
    grid_of,
    refuse_crystal,
)
from solprop.translate import general
from solprop.translate.chebyshev import EDGE_SLACK_FRACTION
from solprop.translate.modal_tables import (
    ModalReference,
    ModalTransformTables,
    modal_reference,
)

__all__ = [
    "ReferenceTables",
    "channel_amplitudes",
    "channel_labels",
    "coordinate_intensity",
    "electric_field",
    "instantaneous_flux",
    "magnetic_field",
    "mode_amplitudes",
    "physical_energy",
    "plane_nodes",
    "reconstructed_flux",
    "reference_tables",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class ReferenceTables:
    """Hold a general modal run's rebuilt tables and E/H reference.

    What :func:`reference_tables` returns and every reconstruction accessor here
    takes as ``tables=``: the tables, whose identity is the file's, and the E/H
    reference the run read none of and so did not hold, rebuilt from the same
    sampling of the guide.

    Attributes
    ----------
    tables : solprop.translate.modal_tables.ModalTransformTables
        The run's tables, rebuilt from the guide.
    fields : solprop.translate.modal_tables.ModalReference or None
        The E/H reference at the guide's position, or ``None`` for a moving guide,
        which is solved again at each plane's own position.

    Raises
    ------
    OutputError
        If the fields are absent beside a fixed guide's tables or present beside a
        moving guide's, or are not on the tables' bins, channels and gauge.
    """

    tables: ModalTransformTables
    fields: ModalReference | None

    def __post_init__(self) -> None:
        """Check the fields belong to the tables."""
        tables, fields = self.tables, self.fields
        if (fields is None) != tables.moves:
            msg = (
                "a moving guide's tables are held without fields, and a fixed guide's "
                "with the reference rebuilt beside them"
            )
            raise OutputError(msg)
        if fields is not None and (
            not np.array_equal(fields.omega, tables.omega)
            or fields.electric.shape[2] != tables.n_modes
            or fields.gauge_id != tables.gauge_id
        ):
            msg = (
                "these fields are not the tables' reference: their bins, channels or "
                "gauge differ; rebuild both with reference_tables"
            )
            raise OutputError(msg)


def _require_general(output: Output, name: str) -> RunMetadata:
    """Return the record of a general modal run, refusing any other basis by name.

    - Returns: the record, whose ``modal`` identity is not ``None``.
    """
    metadata = output.metadata
    if metadata is None:
        msg = f"{name} needs an opened output holding its run record"
        raise OutputError(msg)
    refusal = refusal_for(
        capability_of(metadata), [name], withheld=withheld_from(metadata)
    )
    if refusal is not None:
        raise OutputError(refusal)
    return metadata


def _in_convention(
    signal: Complex[np.ndarray, "*shape"], convention: Convention
) -> Complex[np.ndarray, "*shape"]:
    """Return an analytic signal in the sign convention the caller asked for.

    The reference is solved, and the state is stored, in the internal FFT
    convention; every other accessor of :mod:`solprop.processing` hands back the
    optics convention by default, and this one does too, through the one sanctioned
    boundary (:func:`solprop.fourier.spectrum_to_optics`).

    - Returns: the same signal in that convention.
    """
    return fourier.to_optics(signal) if convention == "optics" else signal


def _identity_leaves(value: object, prefix: str = "") -> Iterator[tuple[str, object]]:
    """Yield the dotted path and value of every leaf of one JSON identity.

    An identity is a tree of mappings, lists and scalars, and what a refusal has to
    name is the **path** at which two of them part company -- ``model_id``,
    ``sampling.omega.6``, ``regions.0.kerr.chi3`` -- not the top-level block that
    contains it. Flattening both sides to paths is what makes that possible, and
    also what makes a stored block that is a subset of the expected one visible as
    the missing paths it is.

    - ``prefix``: the path of `value` itself; empty at the root.
    """
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _identity_leaves(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, Sequence) and not isinstance(value, str | bytes):
        for index, item in enumerate(value):
            head = f"{prefix}.{index}" if prefix else str(index)
            yield from _identity_leaves(item, head)
    else:
        yield prefix, value


_IDENTITY_SUBJECT: Mapping[str, str] = {
    "tables": "these tables are not the ones that produced this file",
    "guide": "this guide is not the one that produced this file",
}
"""The opening clause a refusal uses for each identity block."""


def _identity_refusal(
    block: str, expected: Mapping[str, object], stored: object
) -> str | None:
    """Return why a stored identity block is not this one's, or ``None``.

    The walk is over the **expected** identity's own paths, so a stored block that
    carries fewer of them is refused as incomplete rather than silently agreeing
    on the few it has: the file must say everything the rebuilt reference says, or
    what was not compared was not checked.

    - Returns: the refusal, or ``None`` when the two agree path for path.
    """
    root = f"modal.{block}"
    if not isinstance(stored, Mapping):
        return (
            f"this file records no {root} identity to check against: it carries "
            f"{stored!r}. A record written by "
            "solprop.translate.general.modal_identity carries one"
        )
    live = {f"{root}.{path}": value for path, value in _identity_leaves(expected)}
    saved = {f"{root}.{path}": value for path, value in _identity_leaves(stored)}
    missing = [path for path in live if path not in saved]
    extra = [path for path in saved if path not in live]
    if missing or extra:
        side = (
            f"carries no {missing[0]}"
            if missing
            else f"carries {extra[0]}, which this reference has no entry for"
        )
        return (
            f"this file's {root} identity does not have the same entries as the one "
            f"offered here: it {side}. An identity that is a subset of the other "
            "cannot be checked -- what was not compared was not checked -- so the "
            "first entry that differs in shape is named instead of a value. Rebuild "
            "the reference from the guide this file names"
        )
    for path, value in live.items():
        if saved[path] != value:
            return (
                f"{_IDENTITY_SUBJECT[block]}: their {path} is {value!r} and the file "
                f"records {saved[path]!r}. Rebuild the reference from the guide the "
                "file names in metadata.modal['guide'], with the same sampling"
            )
    return None


def _checked_tables(
    metadata: RunMetadata,
    tables: ModalTransformTables,
    guide: ModalGuide,
) -> ModalTransformTables:
    """Return the tables, having checked they are the ones that produced the file.

    Each identity is compared **path by path**, so the refusal names the entry that
    disagrees -- ``model_id`` for a different guide, ``n_nodes`` for a different node
    rule, ``omega_span`` for a different run band -- rather than saying only that the
    two are not the same.

    A table identity cannot see everything a reconstruction depends on. It records
    the run's own coarse and fine extents, the node count and the three declared
    IDs, and **not** the frequencies the provider was solved at or what each region
    declared: a guide re-sampled at different interior knots, or with a different
    ``chi3``, builds tables whose identity is the same to the entry. So the caller
    hands over the guide the tables were rebuilt from -- which it has, since that is
    what :func:`solprop.translate.general.general_modal_route` takes -- and
    ``metadata.modal['guide']`` is checked too, which closes the gap. **Both
    identities are always checked**: the guide is required and the gate has no
    narrower mode.

    - ``guide``: the guide it was rebuilt from. It is **required**: a caller that
      rebuilt the tables has the guide, because that is what they were rebuilt from, and
      a check that closes the hole only when it is asked for is not a gate.
    """
    modal = metadata.modal
    assert modal is not None
    stored = modal["tables"]
    if isinstance(stored, Mapping) and "has_synthesis" in stored:
        # A general modal record written by solprop 0.4 or earlier held its guide's
        # E/H reference and said so in `has_*` entries. This build rebuilds the
        # reference from the guide (SEP 55) and refuses the older record by name
        # rather than reading two layouts.
        msg = (
            "this file's general modal record was written by solprop 0.4 or "
            "earlier, which stored the guide's E/H reference with it; this build "
            "rebuilds the reference from the guide and does not read that record "
            "(SEP 55): reconstruct this file's fields with solprop 0.4.x"
        )
        raise OutputError(msg)
    refusal = _identity_refusal("tables", tables.identity, stored)
    if refusal is None:
        try:
            expected = general.guide_identity(guide)
        except TranslationError as absent:
            # A guide built by `from_step_index` declares no sampling and so has no
            # identity at all. That is the translation layer's refusal, and it is
            # re-raised in this module's own class because an accessor documents one
            # exception and a caller should not have to catch two to ask one question.
            msg = f"this guide has no identity to check against the file's: {absent}"
            raise OutputError(msg) from absent
        refusal = _identity_refusal("guide", expected, modal["guide"])
    if refusal is not None:
        raise OutputError(refusal)
    return tables


def _amplitudes(
    output: Output, index: int
) -> Complex[np.ndarray, "n_modes n_pol n_omega"]:
    """Return one plane's channel amplitudes in the internal convention.

    - ``index``: the plane, negative from the end.
    """
    return stored_spectrum(output, index, None, convention="fft")


def _plane_position(output: Output, index: int) -> float:
    """Return the stored position of one saved plane, in m.

    - ``index``: the plane, negative from the end.
    """
    return float(output["z"][index])


def _reference(
    output: Output,
    name: str,
    guide: ModalGuide,
    tables: ReferenceTables | None,
) -> ReferenceTables:
    """Return the run's tables and reference, rebuilt from the guide unless given.

    The record keeps the tables' identity and not their arrays (the module's notes);
    the end of its ``z_span`` and the basis budget are what rebuild the same extent
    and gate (:func:`solprop.translate.general.reference_tables`).

    - ``name``: the accessor asking, for its refusal on another basis.
    - Returns: tables whose identity, and whose guide's, are the file's, with their
      E/H reference.
    """
    metadata = _require_general(output, name)
    if tables is None:
        modal = metadata.modal
        assert modal is not None
        identity = modal.get("tables")
        span = identity.get("z_span") if isinstance(identity, Mapping) else None
        if not isinstance(span, Sequence) or len(span) != 2:
            msg = (
                "this file's modal.tables identity records no z_span, so the extent "
                "its reference was tabulated over is unknown"
            )
            raise OutputError(msg)
        metric = modal.get("metric")
        budget = metric.get("budget") if isinstance(metric, Mapping) else None
        try:
            tables = ReferenceTables(
                *general.reference_tables(
                    guide,
                    grid_of(output),
                    z_end=float(span[1]),
                    gram_atol=DEFAULT_GRAM_ATOL if budget is None else float(budget),
                )
            )
        except (TranslationError, ModeError) as refused:
            msg = f"the reference cannot be rebuilt from this guide: {refused}"
            raise OutputError(msg) from refused
    _checked_tables(metadata, tables.tables, guide)
    return tables


@dataclass(frozen=True, eq=False)
class _PlaneReference:
    """The E/H reference and the area weights a plane is reconstructed on.

    Attributes
    ----------
    electric, magnetic : numpy.ndarray
        Reference E and H in V/m and A/m per sqrt(W), shape
        ``(n_nodes, 3, n_modes, n_omega)``, on the run's coarse grid.
    weights : numpy.ndarray
        The area weights of the nodes the reference lives on, m^2, shape
        ``(n_nodes,)``.
    """

    electric: Complex[np.ndarray, "n_nodes 3 n_modes n_omega"]
    magnetic: Complex[np.ndarray, "n_nodes 3 n_modes n_omega"]
    weights: Float[np.ndarray, " n_nodes"]


def _moved_rule(guide: ModalGuide, position: float) -> tuple[float, ModalNodeRule]:
    """Return a moving guide's rule at a plane, and the position it was built at.

    - ``position``: the plane's own position, m.
    - Returns: the position, snapped onto the path's end when within the edge slack, and
      the provider's own rule there (:func:`solprop.modes.path.path_rule`).
    """
    sampling = guide.sampling
    if sampling is None or sampling.path is None:
        msg = (
            "these tables move along z and this guide records no path to solve the "
            "plane's own modes along: rebuild the reference from the moving guide the "
            "file names"
        )
        raise OutputError(msg)
    # A plane the run landed on by summing its steps sits within a few ulp of the
    # path's end rather than on it; within the edge slack a schedule is matched to
    # its kinks with, it is the end.
    edges = sampling.path.z_edges
    slack = EDGE_SLACK_FRACTION * float(edges[-1] - edges[0])
    if edges[0] - slack <= position <= edges[-1] + slack:
        position = min(max(position, float(edges[0])), float(edges[-1]))
    return position, path_rule(guide.field_provider, sampling.nodes, position)


def _plane_rule(
    tables: ReferenceTables, guide: ModalGuide, position: float
) -> tuple[Float[np.ndarray, "n_nodes 2"], Float[np.ndarray, " n_nodes"]]:
    """Return the nodes and area weights a plane at `position` is reconstructed on.

    - ``position``: the plane's own position, m.
    - Returns: node positions, shape ``(n_nodes, 2)`` in m, and weights in m^2.
    """
    if not tables.tables.moves:
        assert tables.fields is not None
        return tables.fields.node_xy, tables.fields.weights
    try:
        _, rule = _moved_rule(guide, position)
    except ModeError as refused:
        msg = f"the plane at z = {position:.6g} m cannot be solved again: {refused}"
        raise OutputError(msg) from refused
    return rule.xy, rule.weights


def _plane_reference(
    tables: ReferenceTables, guide: ModalGuide, position: float
) -> _PlaneReference:
    """Return the reference a plane at `position` is reconstructed on.

    A guide whose geometry does not move has one reference, rebuilt with the tables. A
    moving guide's saved amplitudes are coefficients of **that plane's** modes, on
    the rule that has moved with the interfaces to that plane (node ``q`` is the point
    ``x_q(z)``), so the guide is solved again there exactly as
    its path was sampled -- the provider's own rule asked for as the entrance rule was
    (:func:`solprop.modes.path.path_rule`), in the provider's own gauge
    (:func:`solprop.modes.path.path_snapshot`), then carried to the run's
    bins by the same cubic in frequency the maps were built with. It is the same
    field the run's Chebyshev-expanded synthesis stores at that position, to the
    path's held-out accuracy, and H comes from the same solve; the expansion carries
    no H at all, which is why the solve is repeated rather than read.

    - ``position``: the plane's own position, m.
    """
    if not tables.tables.moves:
        assert tables.fields is not None
        return _PlaneReference(
            tables.fields.electric, tables.fields.magnetic, tables.fields.weights
        )
    sampling = guide.sampling
    try:
        position, rule = _moved_rule(guide, position)
        assert sampling is not None
        snapshot = path_snapshot(
            guide.field_provider,
            sampling.omega,
            position,
            rule,
            degenerate_blocks=sampling.degenerate_blocks,
            basis=sampling.basis,
        )
    except ModeError as refused:
        msg = f"the plane at z = {position:.6g} m cannot be solved again: {refused}"
        raise OutputError(msg) from refused
    omega = tables.tables.omega
    shape = (rule.weights.size, 3, tables.tables.n_modes, omega.size)
    electric = np.zeros(shape, np.complex128)
    magnetic = np.zeros(shape, np.complex128)
    # Outside the solved band the maps are explicit zeros, as the run's are.
    inside = (sampling.omega[0] <= omega) & (omega <= sampling.omega[-1])
    for column in np.flatnonzero(inside):
        sample = snapshot.evaluate(float(omega[column]), position)
        electric[..., column] = sample.electric
        magnetic[..., column] = sample.magnetic
    logger.debug(
        "reconstruction reference solved again at z = %.6e m on %d nodes",
        position,
        rule.weights.size,
    )
    return _PlaneReference(electric, magnetic, rule.weights)


def _spectra(
    output: Output,
    index: int,
    name: str,
    guide: ModalGuide,
    tables: ReferenceTables | None,
) -> tuple[
    Complex[np.ndarray, "n_nodes 3 n_omega"],
    Complex[np.ndarray, "n_nodes 3 n_omega"],
    Float[np.ndarray, " n_nodes"],
]:
    """Return the nodal E and H spectra of one saved plane, in V/m and A/m.

    On a moving guide they are the plane's own modes at that plane's own nodes
    (:func:`_plane_reference`).

    - ``index``: the plane, negative from the end.
    - Returns: the electric and magnetic spectra, each ``(n_nodes, 3, n_omega)``, and
      the area weights of the nodes they live on, m^2.
    """
    tables = _reference(output, name, guide, tables)
    field = _amplitudes(output, index)
    grid = grid_of(output)
    omega = tables.tables.omega
    if not np.array_equal(grid.omega, omega):
        msg = (
            f"the reference is tabulated on {omega.size} frequencies from "
            f"{np.min(omega):.6e} to {np.max(omega):.6e} rad/s and the file's "
            f"grid carries {grid.omega.size} from {np.min(grid.omega):.6e} to "
            f"{np.max(grid.omega):.6e}: rebuild the route on this run's own grid"
        )
        raise OutputError(msg)
    reference = _plane_reference(tables, guide, _plane_position(output, index))
    # n_pol is one on this route, and the backend refuses anything else; summing
    # it keeps the contraction honest if that ever changes.
    amplitudes = np.sum(field, axis=1)
    electric = np.einsum("qcmw,mw->qcw", reference.electric, amplitudes)
    magnetic = np.einsum("qcmw,mw->qcw", reference.magnetic, amplitudes)
    return electric, magnetic, reference.weights


def channel_labels(output: Output) -> tuple[ChannelLabel, ...]:
    """Return the ordered channel labels a file records for its mode axis.

    The run record persists one :class:`solprop.modes.protocol.ChannelLabel` per
    row of the mode axis, so a plot legend, a selection by name and a resume check
    all read the same identity. A record whose mode records were built without
    labels names its channels by class and position only, and is refused.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler.

    Returns
    -------
    tuple
        One label per mode-axis row, in state order.

    Raises
    ------
    solprop.exceptions.OutputError
        If the handler holds no record, or the record carries no labels.

    Examples
    --------
    >>> from solprop.processing._examples import example_general_output
    >>> from solprop.processing.modal import channel_labels
    >>> [label.display_label for label in channel_labels(example_general_output())]
    ['HE1,1:even']
    """
    refuse_crystal(output, "channel_labels", "modes")
    metadata = output.metadata
    if metadata is None:
        msg = "channel_labels needs an opened output holding its run record"
        raise OutputError(msg)
    missing = [one for one in metadata.modes if one.label is None]
    if missing or not metadata.modes:
        msg = (
            "this run's record carries no channel labels: its mode records were "
            "built without them, and name a channel only by its class and its "
            "position on the mode axis. A run's own record (ModeRecord.from_mode) "
            "carries them"
        )
        raise OutputError(msg)
    return tuple(
        ChannelLabel.from_mapping(dict(one.label))
        for one in metadata.modes
        if one.label is not None
    )


def reference_tables(output: Output, *, guide: ModalGuide) -> ReferenceTables:
    """Rebuild a general modal run's tables and E/H reference from its guide.

    What every reconstruction accessor here does when it is not given ``tables=``,
    done once: a loop over many planes passes the result to each call rather than
    rebuilding it each time. The tables are tabulated over the extent the file's
    table identity records (:func:`solprop.translate.general.reference_tables`) and
    checked against that identity and the guide's, path by path.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler holding a general modal run.
    guide : solprop.modes.guide.ModalGuide
        The guide the run was made with.

    Returns
    -------
    ReferenceTables
        The run's own tables, with the E/H reference they were built from.

    Raises
    ------
    solprop.exceptions.OutputError
        If the run is not a general modal one, its record carries no table extent,
        the reference cannot be rebuilt from the guide, or the guide is not the one
        that produced the file.

    Examples
    --------
    >>> from solprop.processing._examples import example_general_run
    >>> from solprop.processing.modal import reconstructed_flux, reference_tables
    >>> run, _, guide = example_general_run()
    >>> tables = reference_tables(run, guide=guide)
    >>> [
    ...     reconstructed_flux(run, guide=guide, tables=tables, plane=index).ndim
    ...     for index in (0, 1)
    ... ]
    [1, 1]
    """
    refuse_crystal(output, "reference_tables")
    metadata = output.metadata
    if metadata is None or capability_of(metadata) != "general_modal":
        msg = (
            "reference_tables rebuilds the reference of a general modal run, and this "
            "output does not hold one"
        )
        raise OutputError(msg)
    # The tables a reconstruction reads; any of its accessors' names passes the gate.
    return _reference(output, "electric_field", guide, None)


def _carried(
    grid: TimeGrid, spectrum: Complex[np.ndarray, "*batch n_omega"]
) -> Complex[np.ndarray, "*batch n_t"]:
    """Return the analytic signal of a stored spectrum with its carrier, internal sign.

    :func:`solprop.stats.analytic_field` returns an envelope grid's carrier-free
    envelope ``A``, which serves every power and every cycle-averaged product, where the
    carrier cancels; a real field is ``Re E_a`` with ``E_a = A exp(i omega0 t)`` in the
    internal convention, at the grid's own samples. Those are the real field's exact
    values at those instants, and a narrow envelope grid's step may not resolve the
    carrier between them (:func:`solprop.processing.fields.real_field_oversampling`).
    """
    signal = stats.analytic_field(grid, spectrum)
    if grid.kind == "envelope":
        signal = signal * np.exp(1j * grid.omega0 * grid.t)
    return signal


def electric_field(
    output: Output,
    *,
    guide: ModalGuide,
    tables: ReferenceTables | None = None,
    plane: int | None = None,
    z: float | None = None,
    analytic: bool = False,
    convention: Convention = "optics",
) -> Inexact[np.ndarray, "n_nodes 3 n_t"]:
    """Return the electric field at the guide's nodes on one saved plane, in V/m.

    ``E_i(x_q, t) = sum_m e_i^m(x_q, omega) a_m(omega)`` transformed back to time,
    with ``e`` the stored reference in V/(m sqrt(W)) and ``a`` the saved amplitudes
    in the square root of watts. The three components are ``E_x``, ``E_y``, ``E_z``.
    On a guide whose geometry moves along z, ``e`` and the nodes are the guide's at
    the plane's own position, solved again there (the module's notes).

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler holding a general modal run.
    guide : solprop.modes.guide.ModalGuide
        The guide the run was made with. The reference is rebuilt from it when
        `tables` is not given, and its sampling and regions are checked against the
        file's own guide identity, which the tables' identity cannot see. Required.
    tables : ReferenceTables or None, optional
        The run's tables and reference (:func:`reference_tables`), rebuilt from
        `guide` by default; pass them to reuse one rebuild across many calls. Their
        identity is checked against the file's either way.
    plane : int or None, optional
        Index of the plane wanted, negative from the end; the last by default.
    z : float or None, optional
        Position of the plane instead, m: the nearest saved plane. Refused beside a
        `plane`.
    analytic : bool, optional
        Return the complex analytic signal instead of the real physical field. The
        real field is ``numpy.real`` of it, and the two flux accessors differ in
        exactly this choice. On an envelope grid both carry the carrier the stored
        envelope removed, sampled at the grid's own instants, which a narrow band's
        step may not resolve between them.
    convention : {'optics', 'fft'}, optional
        Sign convention of the analytic signal, as every other accessor of
        :mod:`solprop.processing` takes it and with the same default: the optics
        convention of ``docs/dev/conventions.md`` section 2 unless ``'fft'`` asks
        for the internal one the reference is solved in. The **real** field is
        convention-free, so this is read only with `analytic`.

    Returns
    -------
    numpy.ndarray
        The field, shape ``(n_nodes, 3, n_t)``, V/m; real unless `analytic`.

    Raises
    ------
    solprop.exceptions.OutputError
        If the run is not a general modal one, the tables or the guide are not the
        ones that produced the file, or the reference cannot be rebuilt from the
        guide.
    solprop.exceptions.ProcessingError
        If the plane is named both by index and by position.
    """
    refuse_crystal(output, "electric_field")
    index = _plane_index(output, plane, z)
    spectrum, _, _ = _spectra(output, index, "electric_field", guide, tables)
    signal = _carried(grid_of(output), spectrum)
    return _in_convention(signal, convention) if analytic else np.real(signal)


def magnetic_field(
    output: Output,
    *,
    guide: ModalGuide,
    tables: ReferenceTables | None = None,
    plane: int | None = None,
    z: float | None = None,
    analytic: bool = False,
    convention: Convention = "optics",
) -> Inexact[np.ndarray, "n_nodes 3 n_t"]:
    """Return the magnetic field at the guide's nodes on one saved plane, in A/m.

    The partner of :func:`electric_field`, from the stored ``magnetic`` reference in
    A/(m sqrt(W)). The pair is what makes a flux: the provider normalises every
    channel to unit longitudinal Poynting flux, so ``int Re(E x conj(H))/2 . z dA``
    is one watt for a unit amplitude and the reconstruction carries SI units
    throughout.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler holding a general modal run.
    guide : solprop.modes.guide.ModalGuide
        The guide the run was made with. The reference is rebuilt from it when
        `tables` is not given, and its sampling and regions are checked against the
        file's own guide identity, which the tables' identity cannot see. Required.
    tables : ReferenceTables or None, optional
        The run's tables and reference (:func:`reference_tables`), rebuilt from
        `guide` by default; pass them to reuse one rebuild across many calls. Their
        identity is checked against the file's either way.
    plane : int or None, optional
        Index of the plane wanted, negative from the end; the last by default.
    z : float or None, optional
        Position of the plane instead, m: the nearest saved plane. Refused beside a
        `plane`.
    analytic : bool, optional
        Return the complex analytic signal instead of the real physical field.
    convention : {'optics', 'fft'}, optional
        Sign convention of the analytic signal, as :func:`electric_field` takes it
        and with the same default.

    Returns
    -------
    numpy.ndarray
        The field, shape ``(n_nodes, 3, n_t)``, A/m; real unless `analytic`.

    Raises
    ------
    solprop.exceptions.OutputError
        If the run is not a general modal one, the tables or the guide are not the
        ones that produced the file, or the reference cannot be rebuilt from the
        guide.
    solprop.exceptions.ProcessingError
        If the plane is named both by index and by position.
    """
    refuse_crystal(output, "magnetic_field")
    index = _plane_index(output, plane, z)
    _, spectrum, _ = _spectra(output, index, "magnetic_field", guide, tables)
    signal = _carried(grid_of(output), spectrum)
    return _in_convention(signal, convention) if analytic else np.real(signal)


def _longitudinal(
    electric: Inexact[np.ndarray, "n_nodes 3 n_t"],
    magnetic: Inexact[np.ndarray, "n_nodes 3 n_t"],
    *,
    cycle_averaged: bool,
) -> Float[np.ndarray, "n_nodes n_t"]:
    """Return the longitudinal Poynting flux density of one E/H pair, in W/m^2.

    - Returns: the flux density, shape ``(n_nodes, n_t)``, W/m^2. Negative values are
      interference and are never clipped.
    """
    if cycle_averaged:
        cross = electric[:, 0] * np.conj(magnetic[:, 1]) - electric[:, 1] * np.conj(
            magnetic[:, 0]
        )
        return 0.5 * np.real(cross)
    return np.real(electric[:, 0] * magnetic[:, 1] - electric[:, 1] * magnetic[:, 0])


def reconstructed_flux(
    output: Output,
    *,
    guide: ModalGuide,
    tables: ReferenceTables | None = None,
    plane: int | None = None,
    z: float | None = None,
    density: bool = False,
) -> Float[np.ndarray, "*shape"]:
    """Return the cycle-averaged Poynting flux of one saved plane, in watts.

    ``Re(E_a x conj(H_a))/2 . z`` integrated over the cross-section with the guide's
    own area weights, from the reconstructed analytic fields. This is the physical
    power through the plane at each instant, a trace in time, and it is **not** the
    trace the run statistic :func:`solprop.stats.analytic_flux` is the maximum of
    (hence the different name): that statistic is a scalar, the peak of the
    same-frequency diagonal, ``max_t sum_m |a_m(t)|^2``, while this carries
    the guide's cross-frequency flux kernel
    ``K_ij = sum_q w_q [e_x(w_i) conj(h_y(w_j)) - e_y(w_i) conj(h_x(w_j))]/2`` as
    well. The two peaks differ by at most ``sum_ij |B_i||B_j||K_ij - 1|``, measured
    at 1.3e-5 of the peak inside a bound of 3.4e-5 on the general-basis test
    fixture; their **time integrals** agree, because the cross-frequency
    terms are an integer number of cycles in the window. This one is the quantity a
    detector sees.

    **Negative values are kept.** A broadband field's Hermitian flux can go negative
    where two channels interfere; clipping it would make the trace look like a power
    and stop it integrating to the right energy.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler holding a general modal run.
    guide : solprop.modes.guide.ModalGuide
        The guide the run was made with. The reference is rebuilt from it when
        `tables` is not given, and its sampling and regions are checked against the
        file's own guide identity, which the tables' identity cannot see. Required.
    tables : ReferenceTables or None, optional
        The run's tables and reference (:func:`reference_tables`), rebuilt from
        `guide` by default; pass them to reuse one rebuild across many calls. Their
        identity is checked against the file's either way.
    plane : int or None, optional
        Index of the plane wanted, negative from the end; the last by default.
    z : float or None, optional
        Position of the plane instead, m: the nearest saved plane. Refused beside a
        `plane`.
    density : bool, optional
        Return the flux **density** at each node, ``(n_nodes, n_t)`` in W/m^2,
        instead of its weighted sum over the cross-section.

    Returns
    -------
    numpy.ndarray
        The flux, shape ``(n_t,)`` in W, or ``(n_nodes, n_t)`` in W/m^2 with
        `density`.

    Raises
    ------
    solprop.exceptions.OutputError
        If the run is not a general modal one, the tables or the guide are not the
        ones that produced the file, or the reference cannot be rebuilt from the
        guide.
    solprop.exceptions.ProcessingError
        If the plane is named both by index and by position.
    """
    refuse_crystal(output, "reconstructed_flux")
    index = _plane_index(output, plane, z)
    electric, magnetic, weights = _spectra(
        output, index, "reconstructed_flux", guide, tables
    )
    grid = grid_of(output)
    flux = _longitudinal(
        stats.analytic_field(grid, electric),
        stats.analytic_field(grid, magnetic),
        cycle_averaged=True,
    )
    return flux if density else np.einsum("q,qt->t", weights, flux)


def instantaneous_flux(
    output: Output,
    *,
    guide: ModalGuide,
    tables: ReferenceTables | None = None,
    plane: int | None = None,
    z: float | None = None,
    density: bool = False,
) -> Float[np.ndarray, "*shape"]:
    """Return the instantaneous Poynting flux of one saved plane, in watts.

    ``(E x H) . z`` of the **real** fields, integrated over the cross-section. It
    carries the sum-frequency term the cycle-averaged :func:`reconstructed_flux`
    drops -- the oscillation at twice the carrier -- and averages to it over a
    cycle. Which one a measurement wants is a statement about the detector: an
    instrument slower than the carrier sees the analytic flux, and a field-resolved
    measurement sees this one.

    **The sum-frequency oscillation is aliased when the grid does not resolve it.**
    The trace is formed from products of two real fields sampled on the run's own
    time axis, so the term at ``2 omega_0`` is only representable while
    ``2 omega_0`` is below the grid's Nyquist frequency. The **sample values are
    exact** either way -- each is the product of two exact samples -- and so is the
    integral identity below; what moves is the apparent frequency of the plotted
    oscillation, which folds to ``abs(2 omega_0 - 2 omega_Nyq)``. A field grid
    declared for a carrier near the top of its band will therefore show a slow
    ripple where the physical one is fast, and a plot that means to show the
    carrier beat needs a window sampled for it.

    ``int inst dt`` equals ``int analytic dt`` **when no sum-frequency content
    folds onto DC**: the cross terms are an integer number of cycles in the window
    and integrate away only while none of them aliases to zero frequency. That
    holds whenever the spectrum's support, doubled, stays clear of the sampling
    frequency's multiples, which a run whose carrier is inside its declared band
    satisfies.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler holding a general modal run.
    guide : solprop.modes.guide.ModalGuide
        The guide the run was made with. The reference is rebuilt from it when
        `tables` is not given, and its sampling and regions are checked against the
        file's own guide identity, which the tables' identity cannot see. Required.
    tables : ReferenceTables or None, optional
        The run's tables and reference (:func:`reference_tables`), rebuilt from
        `guide` by default; pass them to reuse one rebuild across many calls. Their
        identity is checked against the file's either way.
    plane : int or None, optional
        Index of the plane wanted, negative from the end; the last by default.
    z : float or None, optional
        Position of the plane instead, m: the nearest saved plane. Refused beside a
        `plane`.
    density : bool, optional
        Return the flux **density** at each node, ``(n_nodes, n_t)`` in W/m^2,
        instead of its weighted sum over the cross-section.

    Returns
    -------
    numpy.ndarray
        The flux, shape ``(n_t,)`` in W, or ``(n_nodes, n_t)`` in W/m^2 with
        `density`.

    Raises
    ------
    solprop.exceptions.OutputError
        If the run is not a general modal one, the tables or the guide are not the
        ones that produced the file, or the reference cannot be rebuilt from the
        guide.
    solprop.exceptions.ProcessingError
        If the plane is named both by index and by position.
    """
    refuse_crystal(output, "instantaneous_flux")
    index = _plane_index(output, plane, z)
    electric, magnetic, weights = _spectra(
        output, index, "instantaneous_flux", guide, tables
    )
    grid = grid_of(output)
    flux = _longitudinal(
        np.real(_carried(grid, electric)),
        np.real(_carried(grid, magnetic)),
        cycle_averaged=False,
    )
    return flux if density else np.einsum("q,qt->t", weights, flux)


def coordinate_intensity(
    output: Output,
    *,
    guide: ModalGuide,
    tables: ReferenceTables | None = None,
    plane: int | None = None,
    z: float | None = None,
) -> Float[np.ndarray, "n_modes n_nodes n_t"]:
    """Return the flux density each channel would carry alone, in W/m^2.

    The coordinate decomposition of the intensity: channel ``m``'s own analytic flux
    density ``Re(E^m x conj(H^m))/2 . z``, with ``E^m`` synthesised from that channel
    alone. It is what a per-mode intensity means on a modal basis.

    **It is not additive.** The sum over channels of these densities is the physical
    flux density only where the channels do not interfere; in general the difference
    is the cross term, which is exactly what :func:`reconstructed_flux` with ``density``
    carries and this does not. Even a positive spectral metric does not make an
    instantaneous cross-frequency flux a sum of coordinate powers. Nothing is clipped,
    here or there.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler holding a general modal run.
    guide : solprop.modes.guide.ModalGuide
        The guide the run was made with. The reference is rebuilt from it when
        `tables` is not given, and its sampling and regions are checked against the
        file's own guide identity, which the tables' identity cannot see. Required.
    tables : ReferenceTables or None, optional
        The run's tables and reference (:func:`reference_tables`), rebuilt from
        `guide` by default; pass them to reuse one rebuild across many calls. Their
        identity is checked against the file's either way.
    plane : int or None, optional
        Index of the plane wanted, negative from the end; the last by default.
    z : float or None, optional
        Position of the plane instead, m: the nearest saved plane. Refused beside a
        `plane`.

    Returns
    -------
    numpy.ndarray
        The per-channel flux density, shape ``(n_modes, n_nodes, n_t)``, W/m^2.

    Raises
    ------
    solprop.exceptions.OutputError
        If the run is not a general modal one, the tables or the guide are not the
        ones that produced the file, or the reference cannot be rebuilt from the
        guide.
    solprop.exceptions.ProcessingError
        If the plane is named both by index and by position.
    """
    refuse_crystal(output, "coordinate_intensity")
    index = _plane_index(output, plane, z)
    tables = _reference(output, "coordinate_intensity", guide, tables)
    amplitudes = np.sum(_amplitudes(output, index), axis=1)
    reference = _plane_reference(tables, guide, _plane_position(output, index))
    grid = grid_of(output)
    return np.stack(
        [
            _longitudinal(
                stats.analytic_field(grid, reference.electric[:, :, mode] * row),
                stats.analytic_field(grid, reference.magnetic[:, :, mode] * row),
                cycle_averaged=True,
            )
            for mode, row in enumerate(amplitudes)
        ]
    )


def plane_nodes(
    output: Output,
    *,
    guide: ModalGuide,
    tables: ReferenceTables | None = None,
    plane: int | None = None,
    z: float | None = None,
) -> tuple[Float[np.ndarray, "n_nodes 2"], Float[np.ndarray, " n_nodes"]]:
    """Return where one saved plane is reconstructed: its nodes and area weights.

    The field accessors of this module return values at the guide's quadrature
    nodes and integrate them with its area weights; this returns those nodes and
    weights, in the same order as the node axis of :func:`electric_field`,
    :func:`reconstructed_flux` with ``density=True`` and :func:`coordinate_intensity`.
    For a guide whose geometry does not move they are the tables' own, the same at
    every plane. For a **moving** guide they are the plane's own: the rule that has
    moved with the interfaces to that plane's position, which is the provider's
    rule asked for there exactly as the entrance rule was
    (:func:`solprop.modes.path.path_rule`) -- the same rule the field
    accessors solve on, so no caller needs the translation layer to plot a plane.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler holding a general modal run.
    guide : solprop.modes.guide.ModalGuide
        The guide the run was made with. The reference is rebuilt from it when
        `tables` is not given, and its sampling and regions are checked against the
        file's own guide identity, which the tables' identity cannot see. Required.
    tables : ReferenceTables or None, optional
        The run's tables and reference (:func:`reference_tables`), rebuilt from
        `guide` by default; pass them to reuse one rebuild across many calls. Their
        identity is checked against the file's either way.
    plane : int or None, optional
        Index of the plane wanted, negative from the end; the last by default.
    z : float or None, optional
        Position of the plane instead, m: the nearest saved plane. Refused beside a
        `plane`.

    Returns
    -------
    tuple of numpy.ndarray
        The node positions ``(x, y)`` in the cross-section, shape ``(n_nodes, 2)``
        in m, and their area weights, shape ``(n_nodes,)`` in m^2, so that
        ``weights @ reconstructed_flux(..., density=True)`` is
        ``reconstructed_flux(...)``.

    Raises
    ------
    solprop.exceptions.OutputError
        If the run is not a general modal one, the tables or the guide are not the
        ones that produced the file, the reference cannot be rebuilt from the guide,
        or a moving guide cannot be solved again at the plane's position.
    solprop.exceptions.ProcessingError
        If the plane is named both by index and by position.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.processing._examples import example_general_run
    >>> from solprop.processing.modal import plane_nodes, reconstructed_flux
    >>> run, tables, guide = example_general_run()
    >>> xy, weights = plane_nodes(run, guide=guide)
    >>> xy.shape == (weights.size, 2)
    True
    >>> density = reconstructed_flux(run, guide=guide, tables=tables, density=True)
    >>> flux = reconstructed_flux(run, guide=guide, tables=tables)
    >>> bool(np.allclose(weights @ density, flux, rtol=1e-12, atol=0.0))
    True
    """
    refuse_crystal(output, "plane_nodes")
    index = _plane_index(output, plane, z)
    tables = _reference(output, "plane_nodes", guide, tables)
    # Read for its refusals alone: the same plane selection the field accessors make.
    _amplitudes(output, index)
    return _plane_rule(tables, guide, _plane_position(output, index))


def physical_energy(
    output: Output,
    *,
    plane: int | None = None,
    z: float | None = None,
) -> Float[np.ndarray, "*shape"]:
    """Return the physical energy through a plane, or through every plane, in joules.

    :func:`solprop.stats.physical_energy`, which is the same-frequency product of the
    state with the basis's flux metric integrated over frequency, so a number read
    off a file and the number the run recorded agree to the bit. It is a scalar per
    plane because a coordinate energy is not additive on a basis that is not
    orthonormal. The run record holds the metric's **identity** and not its
    arrays, so this accessor evaluates the unweighted form and
    **refuses by name** a record whose ``modal.metric.kind`` is not ``"identity"``
    -- the number it could form from the stored state alone is the answer for a
    different basis. Read the run's own recorded ``physical_energy`` statistic, or
    :func:`reconstructed_flux` here, which reconstructs the physical flux from the
    guide's stored reference and needs no metric at all.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened output handler holding a general modal run.
    plane : int or None, optional
        Index of the plane wanted, negative from the end; with neither `plane` nor
        `z`, every plane is returned with a leading ``n_z`` axis.
    z : float or None, optional
        Position of the plane wanted, m.

    Returns
    -------
    numpy.ndarray
        The energy, J, a scalar per plane.

    Raises
    ------
    solprop.exceptions.OutputError
        If the run is not a general modal one. If the recorded basis metric is not
        the identity, so that the weighted energy cannot be formed from the stored
        state.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.processing._examples import example_general_output
    >>> from solprop.processing.modal import physical_energy
    >>> values = physical_energy(example_general_output())
    >>> bool(np.allclose(values, values[0], rtol=1e-12))
    True
    """
    refuse_crystal(output, "physical_energy")
    _require_identity_metric(_require_general(output, "physical_energy"))
    field = stored_spectrum(output, plane, z, convention="fft")
    grid = grid_of(output)
    if field.ndim == 3:
        return stats.physical_energy(grid, field)
    return np.stack([stats.physical_energy(grid, one) for one in field])


def _require_identity_metric(metadata: RunMetadata) -> None:
    """Refuse a metric-weighted accessor on a file whose metric is not in it.

    :data:`solprop.stats.METRIC_WEIGHTED_STATISTICS` are functionals of the physical
    same-frequency flux ``a.H W a``. The run record holds the **identity** of the
    basis metric -- its kind, its gauge and its measured defect -- and not the
    metric's arrays, exactly as it records the identity of the reference tables and
    not the tables, so a file-time accessor that reduces the stored
    state alone cannot evaluate one on a basis whose ``W`` is not the identity. It
    refuses by name rather than returning the unweighted number, which would be the
    answer for a different basis: the run's own recorded ``physical_energy``
    statistic carries the weighted value, and :func:`reconstructed_flux` here
    reconstructs the physical flux from the guide's stored reference, which needs no
    metric at all.
    """
    modal = metadata.modal
    metric = modal.get("metric") if isinstance(modal, dict) else None
    kind = metric.get("kind") if isinstance(metric, dict) else None
    if kind in (None, "identity"):
        return
    gauge = metric.get("gauge_id") if isinstance(metric, dict) else None
    msg = (
        f"physical_energy is unavailable for this run: its basis metric is of kind "
        f"{kind!r} in the gauge {gauge!r}, and a metric-weighted energy is the "
        "same-frequency product of the state with that metric, whose arrays the "
        "run record does not store -- only its identity. Read the "
        "run's own recorded physical_energy statistic, or reconstructed_flux, which "
        "reconstructs the physical flux from the guide's stored reference and needs "
        "no metric at all"
    )
    raise OutputError(msg)


def channel_amplitudes(
    electric: Complex[np.ndarray, "n_nodes 3 n_omega"],
    magnetic: Complex[np.ndarray, "n_nodes 3 n_omega"],
    tables: ReferenceTables,
) -> Complex[np.ndarray, "n_modes n_omega"]:
    """Recover channel amplitudes from a nodal E/H pair, in the square root of watts.

    The inverse of the synthesis :func:`electric_field` and :func:`magnetic_field`
    perform, through the coefficient dual of the reference
    (:meth:`solprop.translate.modal_tables.ModalReference.coordinate_dual`):
    ``a_m = sum_q w_q [W^-1]_mn (E x conj(h_n) + conj(e_n) x H)_z / 4``, the same
    Hermitian pairing the flux metric is built from. It is amplitude recovery and
    **not** source projection, which carries the separate ``-i omega`` factor.

    Reprojecting a physical field that was not synthesised from this basis creates a
    new initial-value problem; it is not a resume path.

    Parameters
    ----------
    electric : numpy.ndarray
        Nodal electric spectrum, shape ``(n_nodes, 3, n_omega)``, V/m, internal
        convention.
    magnetic : numpy.ndarray
        Nodal magnetic spectrum, same shape, A/m.
    tables : ReferenceTables
        The run's tables and reference (:func:`reference_tables`), the reference
        the fields were synthesised from.

    Returns
    -------
    numpy.ndarray
        The amplitudes, shape ``(n_modes, n_omega)``, square root of watts.

    Raises
    ------
    solprop.exceptions.OutputError
        If the guide moves, so that there is no one entrance reference, or the
        fields do not match the reference's node and frequency extents.
    """
    reference = tables.fields
    if reference is None:
        msg = (
            "these tables are a moving guide's, whose reference is solved again at "
            "each plane: an amplitude is recovered on a guide that does not move"
        )
        raise OutputError(msg)
    nodes, _, _, frequencies = reference.electric.shape
    expected = (nodes, 3, frequencies)
    if electric.shape != expected or magnetic.shape != expected:
        msg = (
            f"the nodal fields have shapes {electric.shape} and {magnetic.shape} "
            f"and this reference expects {expected} (nodes, components, "
            "frequencies)"
        )
        raise OutputError(msg)
    stacked = np.concatenate([electric, magnetic], axis=1)
    return np.einsum("mqcw,qcw->mw", reference.coordinate_dual(), stacked)


def mode_amplitudes(
    output: Output,
    guide: ModalGuide,
    *,
    planes: Sequence[int] | None = None,
) -> Complex[np.ndarray, "n_z n_modes n_pol n_omega"]:
    """Project a free-space run's saved planes onto the channels of a modal guide.

    The comparison of a run with a transverse index profile (SEP 57) and the general
    modal route of the same fibre. The saved field is evaluated at the guide's
    quadrature nodes spectrally, from the columns the state holds (the order-zero
    Bessel series of a radial grid, the Fourier series of a Cartesian or line grid),
    not by interpolating samples; at each frequency each polarisation is projected
    onto the channels' scalar shapes with their own Gram matrix, ``a = G^-1 C`` with
    ``G_mn = sum_q w_q conj(psi_m) psi_n`` and ``C_m = sum_q w_q conj(psi_m) E``,
    where ``psi_m`` is the channel's dominant transverse electric component. The
    modes of the scalar guide are orthogonal under these weights, so for a field that
    the channels hold the projection returns their amplitudes, and a field's share
    outside them projects onto none. A channel absent at a frequency, below its
    limit (``cutoff="drop"``) or outside the guide's band, takes the identity's row
    and column there and its amplitude is zero, as
    :meth:`~solprop.translate.modal_tables.ModalReference.coordinate_dual` treats it.

    The guide's modes are evaluated at the output's own frequencies, so a run on an
    envelope grid, whose bins are in FFT order about the carrier, is projected bin
    by bin; the modal route's translation, which takes a field grid only, is not used.
    The guide must not move along z (a moving guide's planes are phase 5's of SEP 57).

    Parameters
    ----------
    output : solprop.output.store.Output
        A radial, Cartesian or line free-space run that kept its fields.
    guide : solprop.modes.guide.ModalGuide
        A guide built by :meth:`~solprop.modes.guide.ModalGuide.from_provider`, whose
        band covers the run's active band and whose axis medium is the run's.
    planes : sequence of int or None, optional
        The saved planes, negative from the end; every saved plane by default.

    Returns
    -------
    numpy.ndarray
        Amplitudes in the internal convention and the square root of watts, shape
        ``(n_z, n_modes, n_pol, n_omega)``, in the output's bin order; zero where a
        channel is absent and off the active band.

    Raises
    ------
    solprop.exceptions.OutputError
        If the output is not a radial, Cartesian or line run, or the guide declares no
        sampling or moves along z, or the output is a crystal run's (SEP 8 section
        5.6).
    """
    refuse_crystal(output, "mode_amplitudes")
    metadata = output.metadata
    spatial = None if metadata is None else metadata.spatial
    if spatial is None or spatial.get("kind") not in ("radial", "free"):
        msg = "mode_amplitudes projects a radial, Cartesian or line free-space run"
        raise OutputError(msg)
    sampling = guide.sampling
    if sampling is None or sampling.path is not None:
        msg = (
            "mode_amplitudes takes a guide built by ModalGuide.from_provider that does "
            "not move along z"
        )
        raise OutputError(msg)
    # The guide's E/H, sampled as the general route's reconstruction samples it
    # (solprop.translate.general.reference_tables), its raised limits included.
    try:
        table = sample_modal_table(
            guide.field_provider,
            sampling.omega,
            np.array([sampling.z]),
            sampling.nodes,
            degenerate_blocks=sampling.degenerate_blocks,
            basis=sampling.basis,
            partial=sampling.partial,
        )
    except ModeError as refused:  # pragma: no cover - from_provider sampled them once
        msg = f"the guide's fields cannot be sampled again: {refused}"
        raise OutputError(msg) from refused
    if sampling.partial:
        table = raised_supports(table, sampling.supports)
    omega = np.asarray(grid_of(output).omega, dtype=np.float64)
    order = np.argsort(omega)
    reference = modal_reference(table, omega[order])
    basis = _node_basis(spatial, reference.node_xy)
    shapes = _scalar_shapes(reference.electric)
    weights = reference.weights
    present = reference.present
    chosen = range(len(output["z"])) if planes is None else planes
    results = []
    for index in chosen:
        field = stored_spectrum(output, int(index), None, convention="fft")
        n_columns, n_pol, n_omega = field.shape
        nodal = (basis @ field.reshape(n_columns, -1)).reshape(-1, n_pol, n_omega)
        amplitudes = np.zeros((shapes.shape[1], n_pol, n_omega), np.complex128)
        for sorted_bin in np.flatnonzero(reference.inside):
            column = int(order[sorted_bin])
            psi = shapes[:, :, sorted_bin]
            gram = (psi.conj().T * weights) @ psi
            absent = ~present[:, sorted_bin]
            gram[absent, absent] = 1.0
            overlap = (psi.conj().T * weights) @ nodal[:, :, column]
            amplitudes[:, :, column] = np.linalg.solve(gram, overlap)
        results.append(amplitudes)
    return np.stack(results)


def _node_basis(
    spatial: Mapping[str, object], node_xy: Float[np.ndarray, "n_nodes 2"]
) -> Complex[np.ndarray, "n_nodes n_columns"]:
    """Return the map from a plane's columns to its field at points, spectrally.

    Radially ``E(r) = sum_c E_c J0(k_c r) w_c / (2 pi)`` (the reconstruction whose
    value at ``r = 0`` is the geometry's ``on_axis``); on a Cartesian grid the raw
    DFT's inverse at the points, ``E = sum_c E_c exp(i k . (r - r_0)) / N``, exact at
    the grid's own points.
    """
    axes = [
        np.asarray(axis, dtype=np.float64)
        for axis in cast("Sequence[object]", spatial["axes"])
    ]
    spectral = [
        np.asarray(axis, dtype=np.float64)
        for axis in cast("Sequence[object]", spatial["spectral_axes"])
    ]
    if spatial["kind"] == "radial":
        weights = np.asarray(
            cast("np.ndarray", spatial["spectral_weights"]), dtype=np.float64
        )
        radius = np.hypot(node_xy[:, 0], node_xy[:, 1])
        return (j0(np.outer(radius, spectral[0])) * (weights / (2 * np.pi))).astype(
            np.complex128
        )
    (x, y), (k_x, k_y) = axes, spectral
    phase_x = np.exp(1j * np.outer(node_xy[:, 0] - x[0], k_x))
    phase_y = np.exp(1j * np.outer(node_xy[:, 1] - y[0], k_y))
    # Columns are ix + n_x*iy, x fastest.
    basis = (phase_y[:, :, None] * phase_x[:, None, :]).reshape(len(node_xy), -1)
    return basis / (x.size * y.size)


def _scalar_shapes(
    electric: Complex[np.ndarray, "n_nodes 3 n_modes n_omega"],
) -> Complex[np.ndarray, "n_nodes n_modes n_omega"]:
    """Return each channel's dominant transverse electric component at each bin."""
    power = np.sum(np.abs(electric[:, :2]) ** 2, axis=(0, 3))
    component = np.argmax(power, axis=0)
    modes = np.arange(electric.shape[2])
    return electric[:, component, modes, :]
