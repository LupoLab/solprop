# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Save a field plane to a file and load it back, to launch another run from it.

:func:`save_field_plane` writes what :func:`solprop.processing.planes.field_plane` reads
from a run: the samples as stored, the temporal grid's record, the basis with its
identity, the reference, the geometry, the metric's arrays, the provenance and the path
certificate. :func:`load_field_plane` rebuilds the plane, which couples as the original
does.

The file is one HDF5 file holding one plane, with its own :data:`PLANE_FILE_SCHEMA`.
A :class:`~solprop.coupling.plane.FieldPlane` lives in the physics layer, which reads no
files, so the file form is here and not on the class. A plane's live medium and its
resolved measure are Python objects with no file form, so the file leaves them out;
``load_field_plane(path, medium=...)`` puts them back, checked against the stored
metric. The manual page is ``docs/guide/workflows/coupling.md``.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import cast

import h5py
import numpy as np

from solprop.adiabatic import admission_from_record, admission_record
from solprop.coupling import (
    FieldPlane,
    NodalField,
    PlaneBasis,
    PlaneGeometry,
    PlaneMetric,
    PlaneProvenance,
    PlaneReference,
    ScalarModeBasis,
    space_record,
)
from solprop.coupling.plane import AnalyticRecord, light_in_another_medium
from solprop.exceptions import OutputError, ProcessingError
from solprop.output.records import GridRecord
from solprop.processing._saved import space_from_record
from solprop.processing.axes import grid_from_record
from solprop.spatial import SpatialFlux, SpatialMedium

__all__ = ["PLANE_FILE_SCHEMA", "load_field_plane", "save_field_plane"]

PLANE_FILE_SCHEMA = 2
"""The newest layout of a field-plane file; this release reads every one from 1.

Only a plane that holds a shift (:attr:`~solprop.coupling.plane.PlaneGeometry.held`) is
written as 2. Any other is written as 1, which releases that know of no held shift read;
they refuse 2, where they would lose the shift.
"""

_SCHEMA_KEY = "field_plane_schema"
_SCALARS_KEY = "scalars"

_UNSEEN_ENERGY = 1e-6
"""The share of a plane's light that may lie where a medium given back differs."""


def _record(plane: FieldPlane) -> dict[str, object]:
    """Return a plane as a tree of mappings, arrays and JSON-ready values.

    - Returns: one entry per part; a part the plane does not have is None.
    """
    metric = plane.metric
    basis = plane.basis
    profiles = plane.profiles
    return {
        "kind": plane.kind,
        "samples": np.asarray(plane.samples),
        "units": plane.units,
        "exterior": plane.exterior,
        "grid": asdict(GridRecord.from_grid(plane.grid)),
        "basis": {
            "kind": basis.kind,
            "identity": basis.identity,
            "labels": list(basis.labels),
            "space": None if basis.space is None else space_record(basis.space),
        },
        "reference": plane.reference.record(),
        "geometry": asdict(plane.geometry),
        "metric": {
            "kind": metric.kind,
            "matrix": metric.matrix,
            "admittance": metric.admittance,
            "weights": metric.weights,
            "scale": metric.scale,
            "reason": metric.reason,
            "covered": metric.covered,
        },
        "certificate": None
        if plane.certificate is None
        else admission_record(plane.certificate),
        "nodal": None if plane.nodal is None else asdict(plane.nodal),
        "provenance": plane.provenance.record(),
        "profiles": None
        if profiles is None
        else {
            "family": profiles.family,
            "labels": list(profiles.labels),
            "radius": profiles.radius,
            "u": profiles.u,
            "w": profiles.w,
            "jones": profiles.jones,
            "effective_index": profiles.effective_index,
            "core_index": profiles.core_index,
            "cladding_index": profiles.cladding_index,
            "wall_term": profiles.wall_term,
            "identity": profiles.identity,
        },
        "analytic": None if plane.analytic is None else asdict(plane.analytic),
    }


def _plain(value: object) -> object:
    """Return a NumPy scalar or array as the Python value JSON writes."""
    if isinstance(value, np.generic | np.ndarray):
        return value.tolist()
    msg = f"{type(value).__name__} has no form in a field-plane file"
    raise TypeError(msg)


def _write(group: h5py.Group, record: Mapping[str, object]) -> None:
    """Write a tree: arrays as datasets, mappings as groups, the rest as JSON.

    - ``record``: the tree. A None is recorded with the scalars, so a part left out of a
      damaged file is told apart from a part the plane does not have.
    """
    scalars: dict[str, object] = {}
    for name, value in record.items():
        if isinstance(value, np.ndarray):
            group.create_dataset(name, data=value)
        elif isinstance(value, Mapping):
            _write(group.create_group(name), cast("Mapping[str, object]", value))
        else:
            scalars[name] = value
    # JSON writes a float's shortest exact form, so the values come back bit for bit.
    group.attrs[_SCALARS_KEY] = json.dumps(scalars, default=_plain)


def _read(group: h5py.Group) -> dict[str, object]:
    """Read a tree :func:`_write` wrote."""
    record = cast(
        "dict[str, object]", json.loads(cast("str", group.attrs[_SCALARS_KEY]))
    )
    for name, item in group.items():
        if isinstance(item, h5py.Group):
            record[name] = _read(item)
        else:
            record[name] = cast("h5py.Dataset", item)[()]
    return record


def _inferred_coverage(matrix: np.ndarray) -> np.ndarray | None:
    """Return where a Gram was evaluated, for a file older than the record of it.

    A guide's Gram has the identity's row for a channel where it was not evaluated. Such
    a row is read as a filling, though a guide may have it by chance in a bin or two; a
    channel with it in every bin is taken as stated.
    """
    filled = np.all(matrix == np.eye(matrix.shape[0])[:, :, None], axis=1)
    filled &= ~np.all(filled, axis=1, keepdims=True)
    return ~filled if np.any(filled) else None


def _plane(record: Mapping[str, object]) -> FieldPlane:
    """Rebuild a plane from its tree."""

    def part(name: str) -> dict[str, object]:
        """Return one mapping of the tree."""
        return dict(cast("Mapping[str, object]", record[name]))

    basis = part("basis")
    space = None if basis["space"] is None else space_from_record(basis["space"])
    geometry = part("geometry")
    provenance = part("provenance")
    metric = part("metric")
    nodal = record["nodal"]
    certificate = record["certificate"]
    profiles = record["profiles"]
    analytic = record["analytic"]
    covered = metric.get("covered")
    if "covered" not in metric and metric["kind"] == "dense":
        covered = _inferred_coverage(cast("np.ndarray", metric["matrix"]))
    return FieldPlane(
        record["kind"],  # pyright: ignore[reportArgumentType] - the constructor checks it
        cast("np.ndarray", record["samples"]),
        grid_from_record(GridRecord(**part("grid"))),  # pyright: ignore[reportArgumentType] - as asdict wrote it
        cast("str", record["units"]),
        PlaneBasis(
            cast("str", basis["kind"]),  # pyright: ignore[reportArgumentType] - checked
            cast("str | None", basis["identity"]),
            tuple(cast("Sequence[str]", basis["labels"])),
            space,
        ),
        PlaneReference.from_record(part("reference")),
        PlaneGeometry(
            cast("float", geometry["z"]),
            geometry["side"],  # pyright: ignore[reportArgumentType] - checked
            tuple(cast("Sequence[float]", geometry["origin"])),  # pyright: ignore[reportArgumentType] - three
            tuple(cast("Sequence[float]", geometry["normal"])),  # pyright: ignore[reportArgumentType] - three
            tuple(cast("Sequence[float]", geometry["x_axis"])),  # pyright: ignore[reportArgumentType] - three
            tuple(cast("Sequence[float]", geometry["held"])),  # pyright: ignore[reportArgumentType] - two
        ),
        PlaneMetric(
            metric["kind"],  # pyright: ignore[reportArgumentType] - checked
            metric.get("matrix"),  # pyright: ignore[reportArgumentType] - checked
            metric.get("admittance"),  # pyright: ignore[reportArgumentType] - checked
            metric.get("weights"),  # pyright: ignore[reportArgumentType] - checked
            cast("float", metric["scale"]),
            None,
            cast("str", metric["reason"]),
            # The file holds the grid once, in the basis.
            space if metric["kind"] == "admittance" else None,
            covered,  # pyright: ignore[reportArgumentType] - checked
        ),
        record["exterior"],  # pyright: ignore[reportArgumentType] - checked
        None,
        None
        if certificate is None
        else admission_from_record(cast("Mapping", certificate)),
        None if nodal is None else NodalField(**cast("Mapping", nodal)),
        PlaneProvenance(
            cast("str", provenance["source"]),
            cast("int | None", provenance["plane"]),
            cast("float | None", provenance["z"]),
            tuple(cast("Sequence[str]", provenance["lineage"])),
            tuple(cast("Sequence[str]", provenance["history"])),
        ),
        None
        if profiles is None
        else ScalarModeBasis(
            **{
                **cast("Mapping", profiles),
                "labels": tuple(cast("Mapping", profiles)["labels"]),
            }
        ),
        None if analytic is None else AnalyticRecord(**cast("Mapping", analytic)),
    )


def save_field_plane(plane: FieldPlane, path: Path | str) -> None:
    """Write a field plane to a new file, to launch another run from it.

    The plane's live medium and its resolved measure have no file form and are left
    out; the metric's numbers are kept. Give the medium to :func:`load_field_plane` to
    transport the loaded plane or to put it on another temporal grid.

    Parameters
    ----------
    plane : solprop.coupling.plane.FieldPlane
        The plane: usually :func:`~solprop.processing.planes.field_plane` of a run.
    path : pathlib.Path or str
        The file to create. An existing file is not replaced.

    Raises
    ------
    ProcessingError
        If the plane is a hybrid planar plane, which is not exchanged.
    OutputError
        If the file exists or cannot be written.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from solprop.coupling import (
    ...     FieldPlane,
    ...     PlaneBasis,
    ...     PlaneGeometry,
    ...     basis_identity,
    ... )
    >>> from solprop.fourier import spectrum_to_optics
    >>> from solprop.grid import EnvelopeGrid
    >>> from solprop.processing import load_field_plane, save_field_plane
    >>> from solprop.pulses import GaussianPulse
    >>> grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (600e-9, 1.2e-6), 200e-15)
    >>> pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    >>> plane = FieldPlane.from_samples(
    ...     spectrum_to_optics(pulse.build(grid), kind=grid.kind),
    ...     grid,
    ...     PlaneGeometry(0.0),
    ...     exterior="zero",
    ...     basis=PlaneBasis("modal", basis_identity("modal", {"modes": ["HE11"]})),
    ... )
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = Path(folder) / "plane.h5"
    ...     save_field_plane(plane, path)
    ...     bool((load_field_plane(path).samples == plane.samples).all())
    True
    """
    if plane.kind == "planar":
        msg = (
            "a hybrid planar plane's columns are slab amplitudes per y frequency; "
            "planar planes are not exchanged in this release"
        )
        raise ProcessingError(msg)
    record = _record(plane)
    created = False
    try:
        with h5py.File(path, "x") as file:
            created = True
            file.attrs[_SCHEMA_KEY] = (
                PLANE_FILE_SCHEMA if any(plane.geometry.held) else 1
            )
            _write(file, record)
        created = False
    except OSError as error:
        msg = f"cannot create the field-plane file {path}: {error}"
        raise OutputError(msg) from error
    finally:
        if created:  # and not finished: a part of a plane is of no use
            Path(path).unlink(missing_ok=True)


def load_field_plane(
    path: Path | str, *, medium: SpatialMedium | None = None
) -> FieldPlane:
    """Read a field plane back from a file :func:`save_field_plane` wrote.

    The plane has what it was saved with, its samples, grid and metric to the last bit,
    but for its medium, which the file does not hold.

    Parameters
    ----------
    path : pathlib.Path or str
        The file.
    medium : solprop.spatial.SpatialMedium or None, optional
        The medium a radial or Cartesian plane lies in, which
        :func:`~solprop.coupling.transport` needs. It is checked against the stored
        metric where the plane holds light. None, the default, leaves the plane
        without one, which :func:`~solprop.coupling.coupler.couple` accepts.

    Returns
    -------
    solprop.coupling.plane.FieldPlane
        The plane.

    Raises
    ------
    ProcessingError
        If `medium` is not a :class:`~solprop.spatial.SpatialMedium`, is not the one the
        plane was saved in, or is given for a plane whose metric is not a medium's.
    OutputError
        If the file cannot be read, is not a field-plane file, declares a schema
        outside 1 to :data:`PLANE_FILE_SCHEMA`, or is damaged.
    """
    try:
        with h5py.File(path, "r") as file:
            declared = file.attrs.get(_SCHEMA_KEY)
            if declared is None:
                msg = f"{path} is not a field-plane file"
                raise OutputError(msg)
            if not 1 <= int(declared) <= PLANE_FILE_SCHEMA:
                msg = (
                    f"{path} declares field-plane schema {declared}, and this release "
                    f"of solprop reads schemas 1 to {PLANE_FILE_SCHEMA}: read it with "
                    "the solprop version that wrote it"
                )
                raise OutputError(msg)
            record = _read(file)
        if int(declared) == 1:
            # A release that knew of no held shift wrote none. Schema 2 is written for a
            # plane that holds one, so there its absence is damage.
            cast("dict[str, object]", record["geometry"]).setdefault("held", (0.0, 0.0))
        plane = _plane(record)
    except (OSError, KeyError, TypeError, ValueError) as error:
        msg = f"cannot read the field-plane file {path}: {error!r}"
        raise OutputError(msg) from error
    return plane if medium is None else _in_medium(plane, medium)


def _in_medium(plane: FieldPlane, medium: object) -> FieldPlane:
    """Return a loaded plane with its medium and measure; refuse another medium.

    The stored admittance is what the plane's energy is measured with, so the medium
    must give the same one on the samples that hold the light.
    """
    if not isinstance(medium, SpatialMedium):
        msg = (
            "medium must be a SpatialMedium or None, got "
            f"{type(medium).__name__}: {medium!r}"
        )
        raise ProcessingError(msg)
    metric, space = plane.metric, plane.metric.space
    if metric.admittance is None or metric.weights is None or space is None:
        msg = (
            "medium= is the medium of a radial or Cartesian plane, and this file holds "
            f"a {plane.kind} plane with an {metric.kind!r} metric: load it without "
            "medium="
        )
        raise ProcessingError(msg)
    geometry = plane.geometry
    flux = SpatialFlux.resolve(
        plane.grid, space, medium, z=geometry.z, side=geometry.side
    )
    resolved = PlaneMetric.from_flux(flux)
    changed = light_in_another_medium(plane.samples, plane.grid, metric, resolved)
    if changed > _UNSEEN_ENERGY:
        msg = (
            "medium= is not the medium this plane was saved in: its admittance "
            "c k_z / omega differs from the stored one where the plane holds "
            f"{changed:.3e} of its light. Give the medium the plane had"
        )
        raise ProcessingError(msg)
    return replace(plane, medium=medium, metric=resolved)
