# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The run record: what produced an output file, and the resume key it is checked by.

- :class:`RunMetadata` answers, years later, *what produced this file?*: the grid, the
  modes, the serialised configuration, the package versions, the git provenance, the
  noise and the stepper settings. Its :meth:`~RunMetadata.hashed` part is what was
  computed (not the start time, the versions or the provenance), and
  :meth:`~RunMetadata.configuration_hash`, a SHA-256 of its canonical JSON, is the
  identity a resume, a suspended writer, a snapshot and a scan row are checked by
  (ADR-066); :meth:`~RunMetadata.summarise_differences` names what changed.
- :data:`SCHEMA_VERSION` is the output schema; a file of another one is refused.
- :func:`resolve_metadata_write` is the one rule for writing a record into a handler
  that holds one already; the ``*_ANNOTATION`` constants name the post-run annotations.

The manual pages are ``docs/guide/results/provenance.md`` and, for what the hash
covers, ``docs/guide/results/resuming.md`` ("What a resume compares").
"""

import dataclasses
import functools
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np

from solprop._display import Displayed, engineering, line
from solprop._identity import canonical_digest, canonical_json, text_digest
from solprop.exceptions import MaterialError, OutputError
from solprop.grid import EnvelopeGrid, PlaneWaveMeasure
from solprop.modes.material import JsonValue
from solprop.modes.protocol import TransverseMeasure
from solprop.output.provenance import BackendRecord, GitProvenance, package_versions
from solprop.output.records import (
    FIELD_LAYOUT,
    SPECTRAL_CONVENTION,
    DefaultsResolution,
    GridRecord,
    ModeRecord,
    NoiseRecord,
    NoiseResolution,
    SimulationKind,
    StepperRecord,
)
from solprop.output.serialisation import (
    _RECORD_ARRAY,
    _ArrayReference,
    _rebuild,
    _resolved,
    deserialise,
    serialise,
)
from solprop.physdata.selection import MaterialManifest, hashed_document

__all__ = [
    "INTERPOLATED_RESUMES_ANNOTATION",
    "PEAK_FIELDS_ANNOTATION",
    "RUN_SUMMARY_ANNOTATION",
    "SCHEMA_VERSION",
    "RunMetadata",
    "resolve_metadata_write",
]

logger = logging.getLogger(__name__)

_DIFFERENCES_SHOWN = 4
"""How many changed fields a refusal names in each part of the record before it counts
the rest of that part."""

_PATH_SEPARATOR = re.compile(r"[.\[]")
"""What ends a changed path's top-level key, the part of the record it belongs to."""

_ELEMENT_INDICES = re.compile(r"(?:\[\d+\])+$")
"""The trailing indices of a changed path into an array's element."""

_ARRAY_PART = re.compile(r"\.__(?:ndarray|imaginary)__$")
"""The key of an array record's real or imaginary part, dropped from its stem."""

SCHEMA_VERSION = 4
"""Version of the saved-output layout; incremented when a stored field changes meaning.

Schema 1 is the first released layout, 0.1.0's: the record types of this module, written
by :class:`solprop.output.memory.MemoryOutput` and
:class:`solprop.output.hdf5.HDF5Output` as ``docs/guide/results/output.md`` describes
them. Schema 2, 0.2.0's, records ``DataPulse.spectral_phase``. Schema 3, written by 0.3
and 0.4, stores a march snapshot's state and engine rows without the leading axis of one
they kept before, and records no basis identities in the plane reference: a plane's
basis is derived when it is read. Schema 4 adds the simulation kind ``"crystal"`` and
its run record, :attr:`RunMetadata.crystal` (SEP 8 section 5.6); the record of every
other kind is unchanged but for its schema number. A record that declares any other
version is refused by name (:class:`RunMetadata`): files written by an earlier release
or by development versions of solprop before 0.1.0, which declared output schemas up to
28, are not read, and nor is a file from a later release. Read such a file with the
solprop version that wrote it.
"""

_WRITTEN_BY = {1: "0.1", 2: "0.2", 3: "0.3 or 0.4"}
"""The release series that wrote each earlier output schema, which its refusal names."""

PEAK_FIELDS_ANNOTATION = "material_peak_fields"
"""Name of the post-run annotation holding the material manifest's peak-field report.

A list with one plain mapping per population with an optmat ionisation rate:
the largest field it reached against its model's maximum field, and the energy per
event there against the constant the run paid
(:class:`solprop.nonlinear.optmat_rates.PeakFieldReport`). Written by
:meth:`solprop.driver.simulation.Simulation.run` when a run closes, outside the
configuration hash (SEP 3, Q13).
"""

INTERPOLATED_RESUMES_ANNOTATION = "interpolated_resumes"
"""Name of the post-run annotation listing where a dense run was resumed, m.

A list of the positions of the interpolated save planes a run observed densely was
continued from with ``resume="interpolated"``: each continuation started afresh from a
field interpolated inside a step, not a state the march passed through (SEP 14).
Written by :meth:`solprop.driver.simulation.Simulation.run` before the continuation's
first step, so a session stopped or failed later still records it, outside the
configuration hash.
"""

RUN_SUMMARY_ANNOTATION = "run_summary"
"""Name of the annotation holding the start-of-run summaries of a plane store.

A list with one mapping per start, ``{"title": str, "rows": [[key, value], ...]}``: a
run that is resumed adds the summary of its continuation to the first one's. Written
when a run starts, not when it closes, and outside the configuration hash.
"""


def _differences(
    left: JsonValue, right: JsonValue, path: str, found: list[str]
) -> None:
    """Collect the dotted paths at which two serialised structures differ."""
    if isinstance(left, dict) and isinstance(right, dict):
        if _RECORD_ARRAY in left and _RECORD_ARRAY in right:
            # One entry, whatever changed in it: the array has no text to walk.
            if dict(left) != dict(right):
                found.append(path)
            return
        for key in sorted(set(left) | set(right)):
            child = f"{path}.{key}" if path else key
            if key not in left or key not in right:
                found.append(child)
            else:
                _differences(left[key], right[key], child, found)
        return
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            found.append(f"{path}[length]")
            return
        for index, (one, other) in enumerate(zip(left, right, strict=True)):
            _differences(one, other, f"{path}[{index}]", found)
        return
    if canonical_json(left) != canonical_json(right):
        found.append(path)


def _refuse_schema(declared: object) -> None:
    """Refuse a record of any output schema but :data:`SCHEMA_VERSION`.

    One rule for every other number: an earlier release wrote a lower output schema, a
    development version of solprop wrote schemas up to 28, and a later release may write
    a higher one, and this release reads none of them (ADR-058).
    """
    if type(declared) is int and declared == SCHEMA_VERSION:
        return
    msg = (
        f"this record declares output schema_version {declared!r}, and this release "
        f"of solprop reads output schema {SCHEMA_VERSION} only: a file written by an "
        "earlier release, by a development version of solprop or by a later release is "
        f"not read; {_schema_remedy(declared)}"
    )
    raise OutputError(msg)


def _schema_remedy(declared: object) -> str:
    """Say which solprop reads a file of another output schema: its release if known."""
    # A bool equals 0 or 1 but is not a schema number, so it names no release.
    release = _WRITTEN_BY.get(declared) if type(declared) is int else None
    if release is None:
        return "read it with the solprop version that wrote it"
    return (
        f"output schema {declared} was written by solprop {release}: read it with that "
        "release"
    )


def _stored_hashed(document: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Return the hashed part of a stored record, as the stored text holds it.

    The entries :meth:`RunMetadata.hashed` covers, taken from the document rather than
    from the objects rebuilt from it, with the material manifest's hashed part
    (:func:`solprop.physdata.selection.hashed_document`). An entry the document lacks
    stays absent, so the record digests to the stamp its writer computed.
    """
    hashed = {name: document[name] for name in _HASHED_ENTRIES if name in document}
    crystal = hashed.get("crystal")
    if isinstance(crystal, dict):
        hashed["crystal"] = _crystal_key(crystal)
    if "materials" in hashed:
        materials = hashed["materials"]
        hashed["materials"] = cast(
            "JsonValue",
            hashed_document(
                None if materials is None else cast("dict[str, object]", materials)
            ),
        )
    return hashed


def _guide_text(guide: object) -> str:
    """Return the one printed line describing the guide a general run was built on.

    - Returns: the provider's model, its region count and the resolution its reference
      was sampled at, or ``'none'`` when the entry is missing or malformed.
    """
    if not isinstance(guide, Mapping):
        return "none"
    provider = guide.get("provider")
    sampling = guide.get("sampling")
    regions = guide.get("regions")
    model = provider.get("model") if isinstance(provider, Mapping) else "unnamed"
    count = len(regions) if isinstance(regions, Sequence) else 0
    if not isinstance(sampling, Mapping):
        return f"{model}, {count} region(s)"
    return (
        f"{model}, {count} region(s), {sampling.get('n_knots')} knots on "
        f"{sampling.get('n_nodes')} nodes, profile error "
        f"{float(cast('float', sampling.get('profile_error', float('nan')))):.3e}"
    )


def _tables_text(tables: object) -> str:
    """Return the one printed line describing a general run's transform tables.

    The ``model_id`` of a general modal reference is the provider's whole physical
    identity as a JSON document -- 412 characters on the slice's one-channel
    fixture, and longer with more channels -- so printing it filled the row with
    the first eighty characters of a serialised mapping and said nothing. What a
    reader wants from this row is the gauge, the numeric policy and something short
    that two files can be compared by, which is what a digest is for. The full
    document is in ``metadata.modal['tables']['model_id']``.

    - Returns: a 12-hex digest of the model identity, the gauge and the policy, or
      ``'none'`` when the entry is missing or malformed.
    """
    if not isinstance(tables, Mapping):
        return "none"
    model = tables.get("model_id")
    digest = text_digest(str(model))[:12] if model is not None else "unnamed"
    # The digest first: the row is truncated to the block's width, and it is the
    # entry two files are compared by.
    return (
        f"model {digest}, gauge {tables.get('gauge_id')}, "
        f"policy {tables.get('policy_id')}"
    )


def _responses_text(responses: object) -> str:
    """Return the one printed line describing a general run's regional responses.

    - ``responses``: the ``responses`` entry of a general modal identity, or ``None``
      for a guide whose regions are all linear.
    - Returns: the compiled model, the responding region count and each region's
      declared susceptibility, or ``'none'`` when no region responds.
    """
    if not isinstance(responses, Mapping):
        return "none"
    chi3 = responses.get("chi3")
    values = (
        ", ".join(f"{float(one):.3e}" for one in chi3)
        if isinstance(chi3, Sequence) and not isinstance(chi3, str)
        else "unrecorded"
    )
    return (
        f"{responses.get('model_id')}, {responses.get('policy_id')}, "
        f"{responses.get('n_responses')} region(s), chi3 {values}"
    )


def _flow_text(flow: object) -> str:
    """Return the printed summary of a coupled-flow entry, or that there is none."""
    if not isinstance(flow, Mapping):
        return "diagonal"
    ratios = [
        float(cast("float", flow.get(name, 0.0)))
        for name in ("transverse_ratio", "vacuum_ratio", "quasi_static")
    ]
    methods = flow.get("section_methods")
    named = (
        ", ".join(str(one) for one in methods)
        if isinstance(methods, Sequence) and not isinstance(methods, str)
        else "none"
    )
    conditioning = float(cast("float", flow.get("inverse_condition_bound", 1.0)))
    return (
        f"{flow.get('model')}, {named}, worst ratio {max(ratios):.3e}, "
        f"conditioning {conditioning:.3e}"
    )


def _crystal_rows(crystal: Mapping[str, object] | None) -> list[tuple[str, object]]:
    """Return the printed rows of a crystal run's record, or none at all.

    The kind, its columns of two forward branches and their measure, the frame, the
    gauge rule that fixed the branches' signs, and the mask-share warning level, so
    that a printed record says which crystal route produced the file (SEP 8 section
    5.6); the rows are absent on every other route.

    - ``crystal``: the record, or ``None`` on another route.
    """
    if crystal is None:
        return []
    q = crystal.get("q")
    columns = len(q) if isinstance(q, np.ndarray) else "unknown"
    frame = crystal.get("frame")
    if isinstance(frame, Mapping) and frame.get("label") is not None:
        wavelength = float(cast("float", frame.get("wavelength")))
        framed = f"{frame.get('label')} branch at {engineering(wavelength, 'm')}"
    elif isinstance(frame, Mapping):
        delay = float(cast("float", frame.get("group_delay")))
        framed = f"direct, group delay {delay:.6g} s/m"
    else:
        framed = "none"
    level = crystal.get("mask_warning")
    return [
        (
            "crystal",
            f"{crystal.get('kind')}, {columns} column(s) of two forward branches, "
            f"{crystal.get('transverse_measure')}",
        ),
        ("frame", framed),
        ("gauge rule", crystal.get("gauge_rule")),
        ("mask warning", "none stated" if level is None else level),
    ]


def _modal_rows(modal: Mapping[str, object] | None) -> list[tuple[str, object]]:
    """Return the printed rows of a general modal identity, or none at all.

    Every field of :attr:`RunMetadata.modal` appears in one of these rows,
    including the ``flow`` entry of a coherent wall,
    so that a printed record says which guide, which table and which basis produced
    the file; the rows are absent altogether for a route that has no such identity.

    - ``modal``: the identity, or ``None`` for a route that declares none.
    """
    if modal is None:
        return []
    tables = modal.get("tables")
    metric = modal.get("metric")
    guide = modal.get("guide")
    band = modal.get("active_band")
    channels = modal.get("channels")
    names = (
        ", ".join(str(one.get("display_label")) for one in channels)
        if isinstance(channels, Sequence) and not isinstance(channels, str)
        else "none"
    )
    published = modal.get("accessors")
    accessors = (
        cast("Sequence[object]", published)
        if isinstance(published, Sequence) and not isinstance(published, str)
        else None
    )
    return [
        ("basis", f"{modal.get('basis')}, {modal.get('n_components')} components"),
        ("channels", names),
        ("channel count", modal.get("n_channels")),
        ("tables", _tables_text(tables)),
        (
            "metric",
            f"{metric.get('kind')}, defect "
            f"{float(metric.get('defect', float('nan'))):.3e}, certificate "
            f"{metric.get('certificate_id')}"
            if isinstance(metric, Mapping)
            else "none",
        ),
        ("responses", _responses_text(modal.get("responses"))),
        ("guide", _guide_text(guide)),
        (
            "active band",
            f"{engineering(float(band[0]), 'rad/s')} to "
            f"{engineering(float(band[1]), 'rad/s')}"
            if isinstance(band, Sequence) and len(band) == 2
            else "none",
        ),
        ("frame", modal.get("frame")),
        ("power weight", modal.get("power_weight")),
        ("flow", _flow_text(modal.get("flow"))),
        ("noise basis", modal.get("noise_reference_basis") or "none"),
        (
            "accessors",
            # The count first: the row is truncated to the block's width, and a
            # reader who cannot see the last name can still see how many there are
            # and read the list off `metadata.modal['accessors']`.
            f"{len(accessors)}: {', '.join(str(one) for one in accessors)}"
            if accessors is not None
            else "unrestricted",
        ),
    ]


def _material_rows(manifest: MaterialManifest) -> list[tuple[str, object]]:
    """Return the printed row of a material manifest, or none for an empty one."""
    if manifest.empty:
        return []
    names = ", ".join(sorted({record.name for record in manifest.records})) or "none"
    return [("materials", f"optmat {manifest.optmat_version}: {names}")]


def _optional[T](build: type[T], *path: str) -> Callable[[object], T | None]:
    """Return the reader of an optional stored record: ``None`` stays ``None``."""
    return lambda value: (
        None
        if value is None
        else _rebuild(build, cast("Mapping[str, object]", value), path)
    )


def _modes(value: object) -> tuple[ModeRecord, ...]:
    """Read the stored mode records, each named by its index in a refusal."""
    return tuple(
        _rebuild(ModeRecord, one, ("modes", index))
        for index, one in enumerate(cast("list[Mapping[str, object]]", value))
    )


_HASHED = {"hashed": True}
"""A :class:`RunMetadata` field the resume key covers, serialised as stored."""

_CRYSTAL_KINDS = ("plane_wave", "line", "cartesian")
"""The transverse kinds of a crystal run (SEP 8 section 6.4)."""

_CRYSTAL_UNKEYED = frozenset(
    {
        "field_map",
        "admitted",
        "k_z",
        "beta1",
        "mask_warning",
        "label_rule.direction",
        "label_rule.refused",
        "longitudinal_feedback_n2",
        "longitudinal_feedback_refused",
        "synthesis",
        "carrier",
        "handed_over",
        "launch",
    }
)
"""The crystal record's entries stored beside the resume key, by dotted path.

The key holds what the caller asked for and the exact inputs: the kind and the grid,
the permittivity at the active bins, the orientation, the medium and its laboratory
tensor, the frame as requested, the thresholds, the gauge rule and its anchor, the
rates and the feedback estimate's frequency. What the solver derives from them -- the
field map, the mask, the axial wavenumbers, the frame's group delay, the label
direction and the feedback index -- and the texts of refusals are stored but not keyed,
so that a resume on a build whose eigensolver rounds the last bit differently, or whose
messages are worded differently, is not refused. Nor is the mask-share warning level,
which changes what a run reports and not what it computes, and the synthesis axes,
which follow from the keyed grid. Nor is an envelope run's carrier group: the keyed
grid holds the carrier the run used, and the keyed frame the request it was resolved
from. Nor is the launch's energy account, which the solver derives from the launch, its
budget and the entrance face, all in the keyed configuration, nor whether the launch is
handed over, which the keyed launch says.
"""

_CRYSTAL_FIELD_CONVENTION = (
    "equal-flux branch amplitudes in V/m, optics convention: (-1)^k times the "
    "conjugate of the kernel's DFT samples, k the frequency bin; column c holds the "
    "physical transverse wavevector q_c"
)
"""What a crystal file's stored field is, written as its ``field_convention``."""

_CRYSTAL_SPECTRAL_AXIS = (
    "physical q_x, q_y of the column (x fastest; the kernel grid's wavenumber axes "
    "are -q), then branch (slow, fast)"
)
"""What a crystal file's transverse spectral axis is, written as an attribute."""

_TEXT = "text"
"""The units entry of a text entry of the crystal record."""

_COLUMN_WEIGHT_UNITS = {"plane_wave": "1", "line": "m", "cartesian": "m^2"}
"""The units of a crystal column's weight, by kind."""

_LAUNCH_ENERGY = "J/m^2 (plane wave), J/m (line) or J (Cartesian)"
"""The units of a crystal launch member's energies, by kind."""

_CRYSTAL_ENTRIES: dict[str, tuple[str, str]] = {
    "kind": (
        _TEXT,
        "the transverse kind: 'plane_wave' (one column at q = 0), 'line' (x only, per "
        "metre of y) or 'cartesian'",
    ),
    "transverse_measure": (
        _TEXT,
        "what a transverse sum measures: 'per_unit_area' (plane wave; energies in "
        "J/m^2), 'per_unit_width' (line; J/m) or 'area' (Cartesian; J)",
    ),
    "mask_warning": (
        "1",
        "the level of the off-mask share of sum |P|^2, relative to the part on the "
        "sample mask, above which the run warned once (mask_shares[2]); empty when the "
        "run asked for no warning; not in the resume key",
    ),
    "field_map": (
        "1",
        "the gauged branch field map F_E, shape (n_columns, 3, 2, n_omega): the "
        "laboratory (x, y, z) components of each equal-flux branch (0 slow, 1 fast) at "
        "each frequency bin, so that E = F_E a with the amplitudes a in V/m; F_E is "
        "real, so this holds for the stored (optics convention) amplitudes and the "
        "kernel's alike; exactly zero where admitted is false",
    ),
    "admitted": (
        "1",
        "the sample mask M, shape (n_columns, n_omega): true where a column and bin "
        "carry the two forward branches",
    ),
    "k_z": (
        "rad/m",
        "the axial wavenumber of each branch, shape (n_columns, 2, n_omega), as the "
        "run's linear operator holds it: -Im D + beta1 omega on the mask, 0.0 off it",
    ),
    "space": (
        f"{_TEXT} (JSON; lengths in m)",
        "the transverse grid: its class and constructor arguments (half-widths in m, "
        "sample counts), from which its axes and weights are rebuilt",
    ),
    "q": (
        "rad/m",
        "the physical transverse wavevector (q_x, q_y) each column was solved at, "
        "shape (n_columns, 2), columns x fastest; the kernel grid's wavenumber axes "
        "(k_x, k_y of the grid record) are its negative",
    ),
    "column_weight": (
        "1 (plane wave), m (line) or m^2 (Cartesian)",
        "each column's weight in a transverse sum, shape (n_columns,)",
    ),
    "product_box": (
        "1",
        "whether each column lies in the box |q| <= product_margin max|q| and "
        "3|j| < N per axis, j the column's integer DFT index and N the axis's "
        "sample count, within which the launch may put light unless it is handed over "
        "(handed_over), shape (n_columns,)",
    ),
    "handed_over": (
        "1",
        "whether the launch has a field plane of an earlier stage, whose light may lie "
        "outside product_box",
    ),
    "active": (
        "index",
        "the active frequency bins, indices into the kernel's frequency axis, shape "
        "(n_active,): where the permittivity was evaluated",
    ),
    "omega_active": (
        "rad/s",
        "the angular frequencies of the active bins, shape (n_active,)",
    ),
    "principal_permittivity": (
        "1",
        "the relative permittivity along principal axes 1, 2 and 3 at omega_active, "
        "shape (n_active, 3); the laboratory tensor is R diag(eps) R^T, R the rotation",
    ),
    "rotation": (
        "1",
        "the rotation R from the crystal's principal frame to the laboratory, shape "
        "(3, 3): its columns are principal axes 1, 2 and 3 in laboratory components",
    ),
    "medium.model_names": (_TEXT, "the index model of each principal axis, shape (3,)"),
    "medium.model_sources": (
        _TEXT,
        "where each principal axis's index model comes from, shape (3,)",
    ),
    "medium.model_citations": (
        _TEXT,
        "the citation of each principal axis's index model, shape (3,)",
    ),
    "medium.model_wavelength_ranges": (
        "m",
        "the vacuum wavelengths each principal axis's index model covers, shape (3, 2)",
    ),
    "medium.optic_class": (
        _TEXT,
        "'uniaxial' (optic axis along principal axis 3), 'biaxial' or 'isotropic'",
    ),
    "medium.form": (
        _TEXT,
        "whether the tensor was given as d ('d') or as chi2 = 2 d ('chi2')",
    ),
    "medium.source": (
        _TEXT,
        "the tensor's provenance: citation, reference wavelengths and sign convention",
    ),
    "medium.symmetrise": (
        "1",
        "whether the model took the given tensor's fully (Kleinman) symmetric part",
    ),
    "medium.symmetry_tolerance": (
        "1",
        "the largest Kleinman defect, relative to the largest entry, accepted as "
        "symmetric",
    ),
    "medium.discarded": (
        "1",
        "the Kleinman defect discarded by symmetrising, relative to the largest entry",
    ),
    "medium.d_lab": (
        "m/V",
        "the model's second-order tensor d_ijk in the laboratory frame, shape "
        "(3, 3, 3); it drives P_i = 2 eps0 d_ijk E_j E_k",
    ),
    "medium.chi3": (
        "m^2/V^2",
        "the coefficient of the isotropic, instantaneous Kerr term "
        "P = eps0 chi3 (E.E) E on the real three-component field, an approximation "
        "to the crystal's anisotropic third-order response; empty for none",
    ),
    "medium.chi3_source": (_TEXT, "where chi3 comes from; empty for none"),
    "frame.label": (
        _TEXT,
        "the branch whose group delay sets the moving frame: a polarisation label or "
        "'slow' or 'fast'; empty for a frame given by its group delay",
    ),
    "frame.wavelength": (
        "m",
        "the vacuum wavelength of the frame's branch; empty for a direct frame",
    ),
    "frame.group_delay": (
        "s/m",
        "the group delay per length of a direct frame; empty for a branch frame",
    ),
    "frame.plane_normal_axis": (
        "index",
        "the principal axis (1, 2 or 3) normal to the plane a biaxial label is taken "
        "in; empty when none was named",
    ),
    "beta1": (
        "s/m",
        "the frame's group delay per length, which the linear operator subtracts; "
        "derived by the solver, not in the resume key",
    ),
    "anchor_bin": ("index", "the frequency bin of the gauge's anchor at q = 0"),
    "gauge_rule": (
        _TEXT,
        "the identifier of the rule that orders and signs the branches",
    ),
    "label_rule.family": (
        _TEXT,
        "'uniaxial' or 'principal_plane'; empty when the branches have no labels",
    ),
    "label_rule.direction": (
        "1",
        "the unit laboratory vector the labels are taken against (the optic axis or "
        "the principal plane's normal), shape (3,); empty when there are no labels",
    ),
    "label_rule.labels": (
        _TEXT,
        "the label of the branch whose field is normal to the direction, then the "
        "other's, shape (2,); empty when there are no labels",
    ),
    "label_rule.refused": (
        _TEXT,
        "why the branches have no polarisation labels; empty when they have",
    ),
    "thresholds.cutoff_fraction": (
        "1",
        "a sample whose smaller forward root is at most this fraction of omega/c is "
        "off the mask",
    ),
    "thresholds.separation_margin": (
        "1 (units of omega/c)",
        "the least admitted separation of the forward and backward roots",
    ),
    "thresholds.angular_margin": (
        "rad",
        "the least admitted angle between an optic axis and the cone of wave normals",
    ),
    "thresholds.birefringence_tolerance": (
        "1",
        "the largest principal-index difference counted as a zero of the birefringence",
    ),
    "thresholds.n_band_samples": (
        "1",
        "the number of frequencies at which the degeneracy check samples the band",
    ),
    "thresholds.anchor_tolerance": (
        "1",
        "the least admitted distance of an anchor component from half the column's "
        "largest, relative to that largest",
    ),
    "thresholds.sign_bound": (
        "1",
        "the least admitted cosine between a branch's field and the anchor's",
    ),
    "thresholds.product_margin": (
        "1",
        "the fraction of the largest |q_x| and |q_y| within which the launch may put "
        "light",
    ),
    "evanescent_rate": (
        "1/m",
        "the field decay rate of samples off the mask in the active band",
    ),
    "spectral_rate": (
        "1/m",
        "the spectral absorber's power rate per frequency bin, shape (n_omega,)",
    ),
    "transverse_rate": (
        "1/m",
        "the transverse safety ramp's power rate per column, shape (n_columns,)",
    ),
    "flux_convention": (
        _TEXT,
        "'equal-flux': each branch amplitude a carries the axial flux eps0 c |a|^2 / 2",
    ),
    "field_units": (
        _TEXT,
        "the units of the stored amplitudes and of the laboratory field F_E a",
    ),
    "longitudinal_feedback_omega": (
        "rad/s",
        "the pump frequency of the estimate of the omitted 2 omega self-phase",
    ),
    "longitudinal_feedback_n2": (
        "m^2/W",
        "the nonlinear index equivalent to the 2 omega self-phase the forward model "
        "omits, the longitudinal feedback plus the backward-harmonic cascade, per "
        "branch (slow, fast) at normal incidence, shape (2,) (SEP 8 section 4.6); "
        "empty when it could not be formed",
    ),
    "longitudinal_feedback_refused": (
        _TEXT,
        "why the estimate of the omitted 2 omega self-phase could not be formed; "
        "empty when it was",
    ),
    "synthesis.omega": (
        "rad/s",
        "the angular frequency of every bin of the stored spectra, shape (n_omega,)",
    ),
    "synthesis.n_t": ("1", "the number of time samples, n_omega = n_t // 2 + 1"),
    "synthesis.dt": ("s", "the time step"),
    "synthesis.t_first": (
        "s",
        "the time of the first sample, -(n_t / 2) dt: the phase origin of the "
        "kernel's spectra; t is the time in the frame moving at beta1",
    ),
    "synthesis.t_origin": (
        "s",
        "the phase origin of the stored (optics convention) spectra: the window "
        "centre, sample n_t / 2",
    ),
    "synthesis.x": (
        "m",
        "the x coordinates of the transverse nodes, shape (n_x,); 0.0 alone on the "
        "plane wave",
    ),
    "synthesis.y": (
        "m",
        "the y coordinates of the transverse nodes, shape (n_y,); 0.0 alone on the "
        "plane wave and a line",
    ),
    "synthesis.recipe": (
        _TEXT,
        "how the laboratory field at the nodes is formed from a saved plane",
    ),
    "synthesis.omega0": (
        "rad/s",
        "an envelope grid's carrier, the one the run used: the stored spectra are "
        "of the envelope about it, at omega, omega0 + p domega in FFT order",
    ),
    "synthesis.carrier_sign": (
        "1",
        "the sign s of the carrier's exponent in the kernel's convention, +1: the "
        "field is Re(envelope exp(s 1j omega0 t))",
    ),
    "carrier.requested_reference_wavelength": (
        "m",
        "the reference wavelength of the grid the run was built from, before its "
        "carrier was moved onto the frequency lattice; for a grid already on the "
        "lattice, such as one read back from a file, that grid's own carrier, with "
        "shift 0. The frame the run was built with is frame/wavelength",
    ),
    "carrier.reference_wavelength": (
        "m",
        "the vacuum wavelength of the carrier the run used, 2 pi c / "
        "synthesis/omega0: the requested one moved onto the frequency lattice, "
        "omega0 = bin domega, with domega = 2 pi / (n_t dt) from synthesis/n_t and "
        "synthesis/dt",
    ),
    "carrier.shift": (
        "rad/s",
        "the used carrier's angular frequency less the requested one's",
    ),
    "carrier.bin": (
        "index",
        "the used carrier's bin m on the frequency lattice, omega0 = m domega, "
        "domega = 2 pi / (n_t dt) from synthesis/n_t and synthesis/dt",
    ),
    "launch.kind": (
        _TEXT,
        "what each launch member is, in the launch's order: 'branch' (a beam on one "
        "branch), 'fields' (a beam of laboratory fields), 'external' (a beam from "
        "outside), 'sampled branches' or 'sampled fields' (an array launched as "
        "given) or 'plane' (a field plane of an earlier stage, launched as given), "
        "shape (n_members,)",
    ),
    "launch.crossed": (
        "1",
        "whether each launch member came from outside, through the entrance face, "
        "shape (n_members,), in the launch's order, as every entry of this group",
    ),
    "launch.given": (
        _LAUNCH_ENERGY,
        "each member's energy as given, shape (n_members,): before the entrance face, "
        "in the outside medium, for a member that crossed it, and in the crystal for "
        "one launched inside (of sampled laboratory fields, the part the sample mask "
        "admits)",
    ),
    "launch.reflected": (
        _LAUNCH_ENERGY,
        "each member's energy reflected at the entrance face, shape (n_members,); "
        "0.0 for a member that did not cross it",
    ),
    "launch.removed_share": (
        "1",
        "the share of each member's field norm that the run does not hold, shape "
        "(n_members,): for a beam, the light off the sample mask or outside the "
        "product box, in the active band; for a beam from outside, that and the light "
        "no column of the grid holds, because its direction leaves the grid's "
        "transverse band or does not reach the face; for a sampled field, the light "
        "off the mask or outside the box over every bin of the array as given; for a "
        "field plane, the light in the active band that is evanescent outside the "
        "entrance face or off the mask",
    ),
    "launch.cut": (
        _LAUNCH_ENERGY,
        "each field plane's energy that propagates outside the entrance face and is "
        "off the sample mask, not launched, shape (n_members,): given is launched, "
        "reflected and cut together; NaN for a member of another kind",
    ),
    "launch.outside_box": (
        "1",
        "the share of each field plane's given energy that is launched outside "
        "product_box, shape (n_members,); NaN for a member of another kind, which is "
        "cut there",
    ),
    "launch.component_energy": (
        _LAUNCH_ENERGY,
        "each crossing member's energy before the face as the per-component measure "
        "(refractive index times cos(theta) times |E_x|^2 + |E_y|^2) reads it, low by "
        "cos^2(theta) for p light, shape (n_members,); NaN for a member that did not "
        "cross",
    ),
    "launch.launched": (
        _LAUNCH_ENERGY,
        "each member's energy in the crystal, alone, per branch (slow, fast) and "
        "frequency bin (as synthesis/omega), shape (n_members, 2, n_omega)",
    ),
}
"""Every leaf of a crystal record: its units and its meaning, by dotted path.

What :mod:`solprop.output.hdf5` writes beside each dataset of a crystal file's
``crystal`` group, so that the file is read without solprop. A text entry's units are
``"text"``, an index's ``"index"``, a dimensionless number's ``"1"``; an entry that may
be ``None`` is an empty dataset then, and its description says what that means.
"""

_ENVELOPE_CRYSTAL_DESCRIPTIONS: dict[str, str] = {
    "synthesis.omega": (
        "the angular frequency of every bin of the stored envelope spectra, shape "
        "(n_omega,), in FFT order, not sorted: omega0 + p domega with the offsets "
        "p = 0, 1, ..., n_t / 2 - 1, -n_t / 2, ..., -1 and domega = 2 pi / (n_t dt)"
    ),
    "synthesis.n_t": "the number of time samples; on an envelope grid n_omega = n_t",
}
"""The meaning of the crystal record's entries whose field-grid text is false on an
envelope grid, by dotted path: :mod:`solprop.output.hdf5` writes these instead on an
envelope run's file, and the text of :data:`_CRYSTAL_ENTRIES` on a field run's.
"""

_CRYSTAL_GROUPS = {
    "": "the record of a crystal run (SEP 8 section 5.6): what a reader needs to form "
    "the laboratory fields without the solver",
    "medium": "the crystal: its principal index models and its second-order tensor",
    "frame": "the moving frame as requested",
    "label_rule": "the rule that names the branches by polarisation",
    "thresholds": "the thresholds of SEP 8 Appendix E the run was built with",
    "synthesis": "the axes and the recipe that form the laboratory field E(r, t) at "
    "the transverse nodes from a saved plane, with h5py and numpy alone",
    "carrier": "an envelope grid's carrier, as the run asked for it and as moved onto "
    "the frequency lattice (SEP 8 section 4.9); not on a field grid",
    "launch": "the energy account of each launch member (SEP 62 section 4.5); absent "
    "from a file written before it was recorded",
}
"""The meaning of the crystal group and of each of its subgroups."""


def _keyed(record: Mapping[str, object], prefix: str) -> dict[str, object]:
    """Return a crystal record, or one of its groups, without its unkeyed entries."""
    keyed: dict[str, object] = {}
    for name, value in record.items():
        path = f"{prefix}{name}"
        if path in _CRYSTAL_UNKEYED:
            continue
        group = isinstance(value, Mapping) and path in _CRYSTAL_GROUPS
        keyed[name] = (
            _keyed(cast("Mapping[str, object]", value), f"{path}.") if group else value
        )
    return keyed


def _crystal_key(record: Mapping[str, object]) -> JsonValue:
    """Return the hashed form of a crystal record: all of it but its unkeyed entries.

    The entries of :data:`_CRYSTAL_UNKEYED` are left out, at any depth.
    """
    return serialise(_keyed(record, ""))


def _omitted(record: object, entry: dataclasses.Field[object]) -> bool:
    """Whether a field is left out of a record altogether.

    One that is ``None`` and whose metadata says so is, as the crystal record of every
    kind but the crystal one is.
    """
    return bool(entry.metadata.get("omit_none")) and getattr(record, entry.name) is None


def _read_crystal(value: object) -> object:
    """Rebuild every inlined array of a stored crystal record, recursively.

    The large tables come back as arrays already, from beside the record; a small
    array was written into the text and is rebuilt here with its dtype and shape.
    """
    if isinstance(value, dict):
        if "__ndarray__" in value:
            return deserialise(value)
        return {key: _read_crystal(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_read_crystal(item) for item in value]
    return value


@dataclass(frozen=True, eq=False, kw_only=True)
class RunMetadata(Displayed):
    """Everything needed to say what produced a file, and to refuse a wrong resume.

    Equality is by identity (``eq=False``); two runs are the same run when their
    :meth:`configuration_hash` agree, which is what a resume actually asks.

    Attributes
    ----------
    grid : GridRecord
        The grid the run was computed on.
    modes : tuple
        One :class:`~solprop.output.records.ModeRecord` per propagated mode, in state
        order.
    simulation_kind : str
        Which transform the run used: ``'mode_averaged'``, ``'multimode'``,
        ``'radial'``, ``'free'``, ``'slab'`` or ``'crystal'``.
    configuration : dict
        The physics objects that built the run -- responses, profiles, pulses,
        boundaries -- as :func:`~solprop.output.serialisation.serialise` records them.
        Nothing is silently dropped: a callable is present as its ``repr`` with
        ``reproducible: False``.
    stepper : StepperRecord
        The solver settings and the schedule taken.
    noise : NoiseRecord or None
        The shot-noise realisation, or ``None`` for a noiseless run.
    noise_resolution : NoiseResolution or None
        How the noise model was chosen (SEP 37): the requested and the resolved
        model and any fallback's reason. Outside the hash; ``None`` when the record's
        builder did not say, as for a record built by hand.
    defaults : DefaultsResolution or None
        Which of the integrator, the controller and the collar scheme took the
        route's default. Outside the hash; ``None`` when the record's builder did not
        say.
    backend : BackendRecord or None
        What executed the run, written by the driver from the backend's own
        ``metadata()``; ``None`` for a record built before a backend existed. Outside
        the hash, like the versions and the provenance beside it: a run continued on
        the other backend is the same run.
    versions : dict
        Package versions, from :func:`~solprop.output.provenance.package_versions`.
        Outside the hash.
    git : GitProvenance or None
        Provenance of the running checkout, or ``None``. Outside the hash.
    created : str
        When the run started, ISO 8601 in UTC. Outside the hash.
    schema_version : int
        Version of this record layout, :data:`SCHEMA_VERSION`; any other is refused.
    spectral_convention : str
        Sign convention of the stored field, always ``'optics'``.
    field_layout : str
        Axis order of the stored field.
    spatial : collections.abc.Mapping or None
        Spatial geometry, axis meanings, integration measures, field units and the
        plane measure (``flux_model`` and ``flux_plan``, SEP 34). Required for the
        radial, free and slab routes and ``None`` for modal runs. Included in the
        resume key.
    modal : collections.abc.Mapping or None
        The identity of a **general modal guide**: the ordered channel labels, the
        table, metric, response and provider identities, the sampling the reference
        is rebuilt from, the gauge, the frame, the active band, the noise reference
        basis and the accessors this basis admits, as
        :func:`solprop.translate.general.modal_identity` writes it. ``None`` for
        every other route. Included in the resume key, accessor list and all, so
        that a run continued against a different guide, a different table, a
        reordered mode axis or another set of admitted accessors is refused by the
        field that changed (:mod:`solprop.output.capability`).
    materials : solprop.physdata.selection.MaterialManifest
        The run's **material manifest**: the optmat version, the
        identity of every optmat model the run resolved, its species, compositions
        and solids, the policies in force and what was measured about them. Empty
        for a run of solprop's own materials. Its identities and policies are in the
        resume key (:meth:`~solprop.physdata.selection.MaterialManifest.hashed`), so
        a run continued with another model, policy or optmat version is refused by
        the entry that changed.
    initial_z : float
        Absolute launch position in metres; zero for a run launched at the entrance.
        Included in the resume key.
    tdse : collections.abc.Mapping or None
        Resolved scientific atomic descriptor, included in the resume key; ``None``
        for a run without a TDSE response. Provider execution and device facts
        belong to the backend record.
    quadrature : collections.abc.Mapping or None
        The transverse rule of a resolved modal run, as
        :meth:`solprop.modes.quadrature.TransverseQuadrature.record` writes it: the
        family, the counts, the nodes and the physical weights, in the resume key
        (SEP 19). ``None`` for the mode-averaged and spatial routes.
    reference : collections.abc.Mapping or None
        The plane-reference record (SEP 31): ``carrier``, the
        grid's reference frequency in rad/s; ``origin``, the reference of the run's
        path origin (phase, delay, calibrated), with the delay of the parent plane for
        a run launched from one, whose phase is in the run's samples; ``parent``, that
        parent's provenance or ``None``;
        ``frame``, the frame integral of
        :func:`solprop.translate.coupling.frame_record` (on a crystal run
        :func:`~solprop.translate.coupling.crystal_frame_record`), or ``None`` for an
        operator supplied without frame tables. It holds no basis identity: a plane's
        basis is derived when the plane is read
        (:meth:`solprop.coupling.plane.PlaneBasis.of_run`).
        :func:`solprop.coupling.plane.reference_at` rebuilds any saved plane's
        reference from it. Derived numbers, so outside
        the hash; the inherited origin enters it through
        ``configuration["coupling"]``. Every run records one; ``None`` on a record
        built without it, as by hand, whose planes cannot be exchanged
        (:func:`solprop.processing.planes.field_plane`).
    transverse : collections.abc.Mapping or None
        A free-space run's resolved transverse boundary (SEP 40), as
        :meth:`solprop.spatial_absorber.SpatialAbsorberDesign.record` writes it: the
        safety ramp's start and strength, and a collar's strength, band, threshold
        and step limit. Derived numbers, so outside the hash; the specification is in
        ``configuration["spatial_absorber"]`` where one was given. ``None`` without
        a transverse boundary.
    crystal : collections.abc.Mapping or None
        The record of a **crystal run** (SEP 8 section 5.6), as
        :func:`solprop.driver.crystal_record.crystal_record` writes it: the gauged field
        map with its mask and axial wavenumbers, the transverse grid and its columns,
        the permittivity at the active frequencies, the orientation, the medium and
        its tensor, the frame, the gauge and label rules, the thresholds, the rates,
        the flux convention, the mask-share warning level and the estimate of the
        omitted 2 omega self-phase (the longitudinal part plus the backward-harmonic
        cascade). Required on a crystal run, which has no `spatial` record, and
        refused on any other, from whose stored record and resume key it is absent.
        In the resume key but for its field map, mask and wavenumbers, whose bytes the
        rest determines; those are stored beside the record (:meth:`record_arrays`).

    Examples
    --------
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.output.metadata import RunMetadata
    >>> from solprop.output.records import GridRecord, StepperRecord
    >>> from solprop.stepper import DOPRI5, PIController
    >>> grid = EnvelopeGrid.from_limits(1.0, 835e-9, (400e-9, 2e-6), 2e-12)
    >>> metadata = RunMetadata(
    ...     grid=GridRecord.from_grid(grid),
    ...     modes=(),
    ...     simulation_kind="mode_averaged",
    ...     configuration={"gamma": 0.11},
    ...     stepper=StepperRecord.from_settings(
    ...         DOPRI5, PIController(rtol=1e-8, atol=0.0)
    ...     ),
    ... )
    >>> len(metadata.configuration_hash())
    64
    >>> metadata.spectral_convention
    'optics'
    """

    # Each field is stored under its own name, serialised (to_json); `hashed` puts it
    # in the resume key, `key` gives it a hashed form of its own and `store` a stored
    # one, `read` rebuilds it from the stored form (from_json), and `absent` is what a
    # record written without it reads as, where that is not the field's default. A
    # field without a default is required in a stored record.
    grid: GridRecord = dataclasses.field(
        metadata={
            **_HASHED,
            "read": lambda value: _rebuild(GridRecord, value, ("grid",)),
        }
    )
    modes: tuple[ModeRecord, ...] = dataclasses.field(
        metadata={**_HASHED, "read": _modes}
    )
    simulation_kind: SimulationKind = dataclasses.field(metadata=_HASHED)
    configuration: Mapping[str, object] = dataclasses.field(metadata=_HASHED)
    stepper: StepperRecord = dataclasses.field(
        metadata={**_HASHED, "read": StepperRecord.from_record}
    )
    noise: NoiseRecord | None = dataclasses.field(
        default=None, metadata={**_HASHED, "read": _optional(NoiseRecord, "noise")}
    )
    backend: BackendRecord | None = dataclasses.field(
        default=None, metadata={"read": _optional(BackendRecord)}
    )
    versions: Mapping[str, str] = dataclasses.field(
        default_factory=package_versions, metadata={"absent": {}}
    )
    git: GitProvenance | None = dataclasses.field(
        default_factory=GitProvenance.detect,
        metadata={"absent": None, "read": _optional(GitProvenance)},
    )
    created: str = dataclasses.field(default="", metadata={"read": str})
    schema_version: int = dataclasses.field(default=SCHEMA_VERSION, metadata=_HASHED)
    spectral_convention: str = dataclasses.field(
        default=SPECTRAL_CONVENTION, metadata={"read": str}
    )
    field_layout: str = dataclasses.field(default=FIELD_LAYOUT, metadata={"read": str})
    spatial: Mapping[str, object] | None = dataclasses.field(
        default=None, metadata=_HASHED
    )
    modal: Mapping[str, object] | None = dataclasses.field(
        default=None, metadata=_HASHED
    )
    # The whole manifest, measurements included, is stored; the key takes its
    # identities and policies, and a run of solprop's own materials keys on `None`.
    materials: MaterialManifest = dataclasses.field(
        default_factory=MaterialManifest,
        metadata={
            **_HASHED,
            "key": lambda manifest: serialise(manifest.hashed()),
            "store": lambda manifest: serialise(manifest.to_dict()),
            "absent": None,
            "read": MaterialManifest.from_dict,
        },
    )
    initial_z: float = dataclasses.field(default=0.0, metadata=_HASHED)
    tdse: Mapping[str, object] | None = dataclasses.field(
        default=None, metadata=_HASHED
    )
    quadrature: Mapping[str, object] | None = dataclasses.field(
        default=None, metadata=_HASHED
    )
    # Omitted from the record and the key where it is None, so that no other kind's
    # record or resume key gains an entry; its large tables are stored, not hashed.
    crystal: Mapping[str, object] | None = dataclasses.field(
        default=None,
        metadata={
            **_HASHED,
            "key": _crystal_key,
            "omit_none": True,
            "read": _read_crystal,
        },
    )
    # Derived from the hashed problem, so stored beside the key, not in it: a resume
    # on another build may evaluate the frame to a different last bit.
    reference: Mapping[str, object] | None = None
    # The transverse boundary's derived values (SEP 40), from a root-finder: beside
    # the key, so that a resume on another build is not refused.
    transverse: Mapping[str, object] | None = None
    # How the model was chosen, beside the key: the resolved model is in the hashed
    # noise record already, and a request is not part of the physics.
    noise_resolution: NoiseResolution | None = dataclasses.field(
        default=None, metadata={"read": _optional(NoiseResolution)}
    )
    # Which numerics took the route's default, beside the key for the same reason.
    defaults: DefaultsResolution | None = dataclasses.field(
        default=None, metadata={"read": _optional(DefaultsResolution)}
    )
    _stored: dict[str, JsonValue] | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False, metadata={"record": False}
    )
    _stored_arrays: dict[str, np.ndarray] | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False, metadata={"record": False}
    )

    def __repr__(self) -> str:
        """Return a one-line description: what kind of run, on what, made when.

        Returns
        -------
        str
            For example ``RunMetadata(modal, field grid of 8192, 2 modes, native,
            2026-09-17T12:00:00+00:00)``.
        """
        backend = "no backend" if self.backend is None else self.backend.name
        return line(
            "RunMetadata",
            [
                ("", self.simulation_kind),
                ("", f"{self.grid.kind} grid of {self.grid.n_t}"),
                ("", f"{len(self.modes)} modes"),
                ("", backend),
                ("", self.created or "undated"),
            ],
        )

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and ``(key, value)`` rows.
        """
        grid = self.grid
        kinds = [mode.kind.rsplit(".", 1)[-1] for mode in self.modes]
        versions = ", ".join(f"{name} {value}" for name, value in self.versions.items())
        return f"RunMetadata: a {self.simulation_kind} run", [
            (
                "grid",
                f"{grid.kind}, {grid.n_t} samples, reference "
                f"{engineering(grid.reference_wavelength, 'm')}, length "
                f"{engineering(grid.length, 'm')}",
            ),
            ("modes", ", ".join(kinds) or "none"),
            ("backend", "none recorded" if self.backend is None else self.backend.name),
            ("created", self.created or "undated"),
            (
                "convention",
                f"{self.spectral_convention} spectra, {self.power_convention} "
                f"amplitudes, schema {self.schema_version}",
            ),
            ("versions", versions),
            ("configuration", self.configuration_hash()),
            *_modal_rows(self.modal),
            *_material_rows(self.materials),
            *_crystal_rows(self.crystal),
        ]

    def __post_init__(self) -> None:
        """Refuse another schema, stamp the creation time and adopt plain copies.

        Raises
        ------
        OutputError
            If the record declares an output schema other than :data:`SCHEMA_VERSION`,
            if `initial_z` is not finite and nonnegative, or if a spatial record is
            missing or names no plane measure, or if a crystal record is missing on a
            crystal run, present on another, has no known kind or sits beside a
            spatial record.
        """
        _refuse_schema(self.schema_version)
        if not self.created:
            object.__setattr__(self, "created", datetime.now(UTC).isoformat())
        object.__setattr__(self, "modes", tuple(self.modes))
        object.__setattr__(self, "configuration", dict(self.configuration))
        object.__setattr__(self, "versions", dict(self.versions))
        for name in (
            "spatial",
            "modal",
            "reference",
            "tdse",
            "quadrature",
            "transverse",
            "crystal",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, dict(value))
        if not np.isfinite(self.initial_z) or self.initial_z < 0:
            raise OutputError("initial_z must be finite and nonnegative")
        if self.simulation_kind in ("radial", "free", "slab") and self.spatial is None:
            msg = "spatial metadata requires a spatial geometry record"
            raise OutputError(msg)
        if self.spatial is not None and "flux_model" not in self.spatial:
            msg = (
                "spatial metadata must name its flux_model and carry its flux_plan "
                "(SEP 34)"
            )
            raise OutputError(msg)
        self._check_crystal()

    def _check_crystal(self) -> None:
        """Refuse a crystal record without its kind, or one on another kind of run.

        A crystal run has no spatial record: its transverse grid and measure are in
        its own (SEP 8 section 5.6).
        """
        crystal = self.crystal
        if self.simulation_kind != "crystal":
            if crystal is not None:
                msg = (
                    "the crystal record belongs to a crystal run, and this record's "
                    f"simulation_kind is {self.simulation_kind!r}"
                )
                raise OutputError(msg)
            return
        if crystal is None:
            msg = "a crystal run's metadata requires its crystal record, got None"
            raise OutputError(msg)
        if crystal.get("kind") not in _CRYSTAL_KINDS:
            msg = (
                f"the crystal record's kind must be one of {_CRYSTAL_KINDS}, got "
                f"{crystal.get('kind')!r}"
            )
            raise OutputError(msg)
        if self.spatial is not None:
            msg = (
                "a crystal run's metadata has no spatial record: its transverse grid "
                "is in the crystal record"
            )
            raise OutputError(msg)

    @property
    def transverse_measure(
        self,
    ) -> TransverseMeasure | PlaneWaveMeasure:  # numpydoc ignore=RT01
        """What the run's transverse integrals measure.

        A run on modes uniform in y (:class:`solprop.modes.slab.SlabMode`) records
        ``configuration["transverse_measure"] = "per_unit_width"``: its powers are
        W/m, its energies J/m and its intensities still W/m². A crystal line does too.
        A plane-wave crystal run measures ``"per_unit_area"``: its energies are
        fluences, J/m², and its powers intensities, W/m² (SEP 8 section 6.4). Every
        other run measures an area. The key sits in the free-form configuration and is
        written only where it is not the default.

        ``"area"``, ``"per_unit_width"`` or, on a plane-wave crystal run only,
        ``"per_unit_area"``.

        Raises
        ------
        OutputError
            If the stored value is none of these, or is ``"per_unit_area"`` on any
            other run.

        Examples
        --------
        >>> from solprop.output.metadata import _example_metadata
        >>> _example_metadata().transverse_measure
        'area'
        """
        crystal = self.crystal
        if crystal is not None and crystal.get("kind") == "plane_wave":
            return "per_unit_area"
        value = self.configuration.get("transverse_measure", "area")
        if value not in ("area", "per_unit_width"):
            msg = (
                f"configuration.transverse_measure is {value!r}; a run measures "
                "'area' or 'per_unit_width' ('per_unit_area' on a plane-wave crystal "
                "run only)"
            )
            raise OutputError(msg)
        return cast("TransverseMeasure", value)

    @property
    def power_convention(self) -> str:  # numpydoc ignore=RT01
        """Amplitude label of the stored field.

        ``"poynting"`` on every run but a crystal one: the interface modal amplitude,
        whose squared modulus is the true power in watts (``docs/dev/conventions.md``
        §4). ``"equal-flux"`` on a crystal run: each branch amplitude ``a``, in V/m,
        carries the axial flux ``eps0 c |a|^2 / 2`` (SEP 8 section 4.4).
        """
        return "poynting" if self.crystal is None else "equal-flux"

    def hashed(self) -> dict[str, JsonValue]:
        """Return the part of the record the resume key is taken over.

        Everything that describes *what was computed*, and nothing that describes
        *when* or *with which build*: the wall-clock time, the package versions and the
        git provenance are excluded, so that a resume survives an unrelated commit or a
        dirty working tree, as long as they move no number the record holds; a new
        library or platform may move one, and the resume is then refused.

        Returns
        -------
        dict
            The serialised schema version, grid, modes, simulation kind, configuration,
            noise and stepper settings, the spatial record, the power convention, the
            general modal identity, the material manifest's identities and policies,
            the launch position, the TDSE descriptor and the transverse quadrature.

        Examples
        --------
        >>> from solprop.output.metadata import _example_metadata
        >>> sorted(_example_metadata().hashed())[:4]
        ['configuration', 'grid', 'initial_z', 'materials']
        """
        return dict(self._hashed_record)

    @functools.cached_property
    def _hashed_record(self) -> dict[str, JsonValue]:
        """The serialised hashed part, built once per record (:meth:`hashed`).

        A run asks for it several times -- the resume key twice and the stored JSON
        once -- and serialising the configuration was most of an output's opening
        (SEP 25 section 6.3). The record is frozen, so the first answer stands;
        :meth:`hashed` hands out a shallow copy, which its callers extend.
        """
        if self._stored is not None:
            return self._stored
        record: dict[str, JsonValue] = {
            entry.name: entry.metadata.get("key", serialise)(getattr(self, entry.name))
            for entry in dataclasses.fields(self)
            if entry.metadata.get("hashed") and not _omitted(self, entry)
        }
        record["power_convention"] = self.power_convention
        return record

    def configuration_hash(self) -> str:
        """Return the resume key: a digest of everything that was computed.

        A SHA-256 of the canonical JSON of :meth:`hashed`, so it is stable across
        processes -- unlike :func:`hash`, which is salted per interpreter. It covers the
        physics and the numerics, and not only the statistic names and the state shape,
        so a resume continues exactly when the two hashes are equal (ADR-066).

        Returns
        -------
        str
            Sixty-four lowercase hexadecimal characters.

        Examples
        --------
        >>> from solprop.output.metadata import _example_metadata
        >>> metadata = _example_metadata()
        >>> metadata.configuration_hash() == metadata.configuration_hash()
        True
        """
        return self._configuration_digest

    @functools.cached_property
    def _configuration_digest(self) -> str:
        """The resume key, computed once per record (:meth:`configuration_hash`)."""
        return canonical_digest(self._hashed_record)

    def with_backend(self, backend: BackendRecord) -> "RunMetadata":
        """Return this record with a run's execution facts, its resume key kept.

        The backend record is outside the hash, so the hashed part and the resume key
        already computed stand: a run opening its output does not serialise and digest
        its configuration a second time, which cost a capillary run 30 ms and a large
        launch seconds (solprop issue #347).

        Parameters
        ----------
        backend : BackendRecord
            The execution facts of the prepared backend.

        Returns
        -------
        RunMetadata
            A copy of this record with `backend` in place of its own.

        Examples
        --------
        >>> from solprop.output.metadata import _example_metadata
        >>> from solprop.output.provenance import BackendRecord
        >>> metadata = _example_metadata()
        >>> backend = BackendRecord(name="numpy_ref", propagator_mode="tabulate")
        >>> executed = metadata.with_backend(backend)
        >>> executed.backend.name
        'numpy_ref'
        >>> executed.configuration_hash() == metadata.configuration_hash()
        True
        """
        replaced = dataclasses.replace(self, backend=backend)
        # functools.cached_property stores in the instance dictionary, past the
        # frozen dataclass's __setattr__.
        for name in ("_hashed_record", "_configuration_digest"):
            if name in self.__dict__:
                replaced.__dict__[name] = self.__dict__[name]
        return replaced

    def differences(self, other: "RunMetadata") -> tuple[str, ...]:
        """Return the dotted paths at which two records describe different runs.

        This is what a refused resume names, so that the reason is the field that
        changed rather than "the hash does not agree".

        Parameters
        ----------
        other : RunMetadata
            The record to compare against.

        Returns
        -------
        tuple
            Dotted paths into :meth:`hashed`, in depth-first order; empty when the two
            describe the same run.

        Examples
        --------
        >>> import dataclasses
        >>> from solprop.output.metadata import _example_metadata
        >>> one = _example_metadata()
        >>> two = dataclasses.replace(one, configuration={"gamma": 0.22})
        >>> one.differences(two)
        ('configuration.gamma',)
        """
        found: list[str] = []
        _differences(self.hashed(), other.hashed(), "", found)
        return tuple(found)

    def summarise_differences(
        self,
        other: "RunMetadata",
        *,
        shown: int = _DIFFERENCES_SHOWN,
    ) -> str:
        """Say how two records differ, briefly enough to read in a refusal.

        The paths of :meth:`differences`, with every array's element paths grouped
        under the array's name and counted. Every part of the record that changed
        (``configuration``, ``materials``, ``noise``, ``schema_version``, ...) is
        named, with its first `shown` entries and a count of the rest, so that no
        cause is hidden behind another part's many entries. Where the noise differs
        and this record's realisation was drawn from a known seed, the summary says
        which seed draws it again.

        Parameters
        ----------
        other : RunMetadata
            The record to compare against; this one is the stored record.
        shown : int, optional
            How many entries to name in each part of the record.

        Returns
        -------
        str
            ``"these fields changed: ..."``, empty of entries when the two describe
            the same run.

        Examples
        --------
        >>> import dataclasses
        >>> from solprop.output.metadata import _example_metadata
        >>> one = _example_metadata()
        >>> two = dataclasses.replace(
        ...     one, configuration={"gamma": 0.22, "betas": [1.0, 2.0, 3.0]}
        ... )
        >>> one.summarise_differences(two)
        'these fields changed: configuration.betas, configuration.gamma'
        >>> three = dataclasses.replace(one, configuration={"gamma": [0.1, 0.2, 0.3]})
        >>> three.summarise_differences(
        ...     dataclasses.replace(one, configuration={"gamma": [0.4, 0.5, 0.6]})
        ... )
        'these fields changed: configuration.gamma (3 elements)'
        """
        # An array is recorded as its real and imaginary parts' nested lists, so an
        # element is a stem and its trailing indices, counted once for both parts.
        groups: dict[str, dict[str, str]] = {}
        for path in self.differences(other):
            container = _ELEMENT_INDICES.sub("", path)
            stem = _ARRAY_PART.sub("", container)
            groups.setdefault(stem, {}).setdefault(path[len(container) :], path)
        parts: dict[str, list[str]] = {}
        for stem, elements in groups.items():
            part = _PATH_SEPARATOR.split(stem, maxsplit=1)[0]
            parts.setdefault(part, []).append(
                next(iter(elements.values()))
                if len(elements) == 1
                else f"{stem} ({len(elements)} elements)"
            )
        named: list[str] = []
        for part, entries in parts.items():
            named.extend(entries[:shown])
            if len(entries) > shown:
                named[-1] += f" (and {len(entries) - shown} more in {part})"
        text = ", ".join(named)
        stored = self.noise
        if "noise" in parts and stored is not None and stored.seed is not None:
            text += (
                f"; the stored run drew its {stored.model} noise from seed "
                f"{stored.seed}: pass seed={stored.seed} to draw it again"
            )
        return f"these fields changed: {text}"

    def record_arrays(self) -> dict[str, np.ndarray]:
        """Return the arrays stored beside the record, by digest.

        What :meth:`to_json`'s references name: each numeric array of more than
        :data:`~solprop.output.serialisation.RECORD_ARRAY_LIMIT` elements. A store keeps
        them with the document, and :meth:`from_json` takes them back.

        Returns
        -------
        dict
            The arrays, not copied, each by the digest of its bytes with its dtype and
            shape.

        Examples
        --------
        >>> import dataclasses
        >>> import numpy as np
        >>> from solprop.output.metadata import _example_metadata
        >>> metadata = dataclasses.replace(
        ...     _example_metadata(), configuration={"rate": np.zeros(5000)}
        ... )
        >>> [array.size for array in metadata.record_arrays().values()]
        [5000]
        """
        found = dict(self._stored_arrays or {})

        def _walk(value: object) -> None:
            """Collect the arrays of a serialised structure."""
            if isinstance(value, _ArrayReference):
                found[str(value[_RECORD_ARRAY])] = value.array
            elif isinstance(value, dict):
                for item in value.values():
                    _walk(item)
            elif isinstance(value, list):
                for item in value:
                    _walk(item)

        _walk(self._document)
        return found

    def to_json(self) -> str:
        """Return the whole record as one JSON document.

        An array of more than :data:`~solprop.output.serialisation.RECORD_ARRAY_LIMIT`
        elements is a reference to what :meth:`record_arrays` holds.

        Returns
        -------
        str
            Canonical JSON carrying the hashed part plus the whole material
            manifest, the plane-reference record, the noise model's resolution, the
            conventions, the backend record, the versions, the git provenance and the
            creation time.

        Examples
        --------
        >>> import json
        >>> from solprop.output.metadata import _example_metadata
        >>> sorted(json.loads(_example_metadata().to_json()))[:3]
        ['backend', 'configuration', 'created']
        """
        return canonical_json(self._document)

    @functools.cached_property
    def _document(self) -> dict[str, JsonValue]:
        """The whole serialised record, built once per record (:meth:`to_json`).

        - Returns: the hashed part and what is stored beside it, JSON-ready.
        """
        document = self.hashed()
        # A hashed field is stored as hashed unless the key takes a form of its own:
        # what a file records and what its resume key is taken over are two
        # different questions.
        for entry in dataclasses.fields(self):
            if (
                entry.init
                and not _omitted(self, entry)
                and (not entry.metadata.get("hashed") or "key" in entry.metadata)
            ):
                store = entry.metadata.get("store", serialise)
                document[entry.name] = store(getattr(self, entry.name))
        return document

    @classmethod
    def from_json(
        cls,
        text: str,
        arrays: Mapping[str, object] | None = None,
    ) -> "RunMetadata":
        """Return the record a JSON document describes.

        The configuration comes back as the plain structures
        :func:`~solprop.output.serialisation.serialise` made of it, not as the physics
        objects: a callable was recorded by ``repr`` and cannot be rebuilt. That is
        enough for the hash, which is what a resume compares.

        Parameters
        ----------
        text : str
            A document produced by :meth:`to_json`.
        arrays : collections.abc.Mapping or None, optional
            What :meth:`record_arrays` gave for it, by digest, or an HDF5 group holding
            them. Each comes back in place of its reference, its digest checked.

        Returns
        -------
        RunMetadata
            The record, hashing identically to the one that produced ``text``.

        Raises
        ------
        OutputError
            If the document is not valid JSON, declares an output schema other than
            :data:`SCHEMA_VERSION`, a required field is missing, or an array it names
            is absent from `arrays` or does not have its digest.

        Examples
        --------
        >>> from solprop.output.metadata import _example_metadata
        >>> metadata = _example_metadata()
        >>> back = RunMetadata.from_json(metadata.to_json())
        >>> back.configuration_hash() == metadata.configuration_hash()
        True
        """
        try:
            document = json.loads(text)
        except json.JSONDecodeError as error:
            msg = f"stored metadata is not valid JSON: {error}"
            raise OutputError(msg) from error
        if not isinstance(document, dict) or "schema_version" not in document:
            msg = "stored metadata is missing or malformed: no schema_version"
            raise OutputError(msg)
        # The version first: a file of another schema is refused by its version,
        # not by the first field its layout lacks.
        _refuse_schema(document["schema_version"])
        # The record as written, references and all, is what digests to its stamp.
        written = document
        held: dict[str, np.ndarray] = {}
        document = cast("dict[str, Any]", _resolved(document, arrays or {}, held))

        try:
            values = {}
            for entry in dataclasses.fields(cls):
                if not entry.init:
                    continue
                if entry.name in document:
                    value = document[entry.name]
                elif (
                    entry.default is dataclasses.MISSING
                    and entry.default_factory is dataclasses.MISSING
                ):
                    raise KeyError(entry.name)
                else:
                    # Another build of this schema may lack a top-level entry.
                    value = entry.metadata.get("absent", entry.default)
                read = entry.metadata.get("read")
                values[entry.name] = value if read is None else read(value)
            metadata = cls(**values)
        except (KeyError, TypeError, MaterialError) as error:
            msg = f"stored metadata is missing or malformed: {error}"
            raise OutputError(msg) from error
        # The record as written: it digests to its own stamp, whatever today's code
        # would write.
        object.__setattr__(metadata, "_stored", _stored_hashed(written))
        object.__setattr__(metadata, "_stored_arrays", held)
        return metadata


_HASHED_ENTRIES = (
    *(
        entry.name
        for entry in dataclasses.fields(RunMetadata)
        if entry.metadata.get("hashed")
    ),
    "power_convention",
)
"""The entries of :meth:`RunMetadata.hashed`."""


def _example_metadata() -> RunMetadata:
    """Return a minimal record, so the examples above stay one line each.

    A documentation and experimentation helper, not part of the public surface: build a
    real record with the :class:`RunMetadata` constructor, whose own example shows how.
    """
    grid = EnvelopeGrid.from_limits(1.0, 835e-9, (400e-9, 2e-6), 2e-12)
    return RunMetadata(
        grid=GridRecord.from_grid(grid),
        modes=(),
        simulation_kind="mode_averaged",
        configuration={"gamma": 0.11},
        stepper=StepperRecord(tableau="DOPRI5", controller={"rtol": 1e-8, "atol": 0.0}),
    )


def resolve_metadata_write(
    existing: RunMetadata | None, new: RunMetadata, *, force: bool = False
) -> bool:
    """Decide whether a handler may write metadata, under one rule for both handlers.

    Metadata is written once. A second write describing the same run is a no-op; one
    describing a different run is a mistake and raises, naming the fields that changed,
    unless the caller insists with ``force``, in which case the record is replaced and
    the replacement is logged.

    "The same run" means the same :meth:`RunMetadata.configuration_hash`, so a rerun of
    identical physics under a newer NumPy, or from a checkout that has since gained a
    commit, is still the same run.

    Parameters
    ----------
    existing : RunMetadata or None
        What the handler already holds, or ``None`` when it holds nothing.
    new : RunMetadata
        What the caller is offering.
    force : bool, optional
        Whether to overwrite a different record instead of refusing.

    Returns
    -------
    bool
        Whether the caller should write ``new``.

    Raises
    ------
    OutputError
        If a different record is already held and ``force`` is false.

    Examples
    --------
    >>> from solprop.output.metadata import _example_metadata, resolve_metadata_write
    >>> metadata = _example_metadata()
    >>> resolve_metadata_write(None, metadata)
    True
    >>> resolve_metadata_write(metadata, metadata)
    False
    """
    if existing is None:
        return True
    if existing.configuration_hash() == new.configuration_hash():
        return False
    changed = existing.summarise_differences(new)
    if not force:
        msg = (
            f"metadata has already been written for a different run; {changed}. "
            "Pass force=True to overwrite it."
        )
        raise OutputError(msg)
    logger.warning("overwriting run metadata; %s", changed)
    return True
