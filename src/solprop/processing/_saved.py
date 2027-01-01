# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""What the readers take from a saved run: its planes, its grid and its records."""

import math
from collections.abc import Mapping, Sequence
from typing import cast

import h5py
import numpy as np
from jaxtyping import Complex, Float
from numpy.typing import ArrayLike

from solprop.exceptions import OutputError, ProcessingError, SolpropError
from solprop.grid import FreeGrid, LineGrid, PlaneWaveGrid, RadialGrid
from solprop.output.hdf5 import HDF5Output
from solprop.output.metadata import RunMetadata
from solprop.output.records import Convention
from solprop.output.store import Output

_SPACES = {
    "solprop.grid.RadialGrid": RadialGrid,
    "solprop.grid.FreeGrid": FreeGrid,
    "solprop.grid.LineGrid": LineGrid,
}
"""The transverse grids a spatial file's record names, by qualified class name."""

_PLANE_WAVE = "solprop.grid.PlaneWaveGrid"
"""The plane wave's record: its qualified class name, as a crystal record writes it."""


def space_from_record(record: object) -> RadialGrid | FreeGrid:
    """Rebuild a transverse grid from the record ``coupling.space_record`` writes.

    - ``record``: ``{"__class__": "module.Name", <init fields>...}``.
    """
    fields = dict(cast("Mapping[str, object]", record))
    name = cast("str", fields.pop("__class__", ""))
    kind = _SPACES.get(name)
    if kind is None:
        if name.endswith(".PlanarGrid"):
            msg = (
                "a hybrid planar file's transverse grid is not rebuilt: its record "
                "holds the slab modes' serialised materials. The nodes are in "
                "metadata.spatial['axes']; a memory output keeps the live grid"
            )
            raise ProcessingError(msg)
        msg = f"this run's transverse grid {name or record!r} is not one solprop reads"
        raise ProcessingError(msg)
    return kind(**fields)  # pyright: ignore[reportArgumentType] - the grid's own fields


def one_position(z: ArrayLike | float, error: type[SolpropError]) -> float:
    """Return a position as a float; refuse with `error` what names no single plane.

    An array of one element is the position it holds. Every distance to a position that
    is not finite is NaN or infinite, and the least of those is the first plane's.
    """
    values = np.asarray(z)
    if values.size != 1:
        msg = (
            f"z must be one position in m, got {values.size}: read one plane at a time"
        )
        raise error(msg)
    position = float(values.item())
    if not math.isfinite(position):
        msg = f"z = {z} is not finite and names no saved plane; give a position in m"
        raise error(msg)
    return position


def nearest_plane_index(output: Output, z: float) -> int:
    """Return the index of the saved plane nearest a position.

    - ``z``: position along the propagation, m, finite.
    """
    position = one_position(z, OutputError)
    positions = output["z"]
    if positions.size == 0:
        msg = "the output holds no saved plane, so no position can be selected"
        raise OutputError(msg)
    return int(np.argmin(np.abs(positions - position)))


def check_plane_or_z(plane: int | None, z: float | None) -> None:
    """Refuse a selection that names a plane both by index and by position."""
    if plane is not None and z is not None:
        msg = f"give a plane index or a position, not both: plane={plane}, z={z}"
        raise ProcessingError(msg)


def selected_plane(
    output: Output, plane: int | None, z: float | None, *, tolerance: float
) -> tuple[int, float]:
    """Return the index and stored position of the plane a selection names.

    - ``plane``: plane index, negative from the end; ``None``, the last.
    - ``z``: position that must match a stored plane, m, finite; refused beside a
      `plane`.
    - ``tolerance``: largest miss, over the larger of 1 m and ``abs(z)``.
    - Returns: the index counted from the start, and its stored position in m.
    """
    check_plane_or_z(plane, z)
    positions = np.asarray(output["z"], dtype=float)
    if positions.size == 0:
        msg = "the output holds no saved plane"
        raise ProcessingError(msg)
    if z is not None:
        z = one_position(z, ProcessingError)
        distance = np.abs(positions - z)
        index = int(np.argmin(distance))
        if distance[index] > tolerance * max(1.0, abs(z)):
            msg = (
                f"no plane is stored at z = {z!r} m; the nearest is at "
                f"{positions[index]!r} m. Name a stored plane, or save one there"
            )
            raise ProcessingError(msg)
        return index, float(positions[index])
    plane = -1 if plane is None else plane
    if isinstance(plane, bool):
        msg = f"plane must be an integer index, got {plane!r}"
        raise ProcessingError(msg)
    index = plane + positions.size if plane < 0 else plane
    if not 0 <= index < positions.size:
        msg = f"plane {plane} is out of range for {positions.size} saved planes"
        raise ProcessingError(msg)
    return index, float(positions[index])


def stored_spectrum(
    output: Output, plane: int | None, z: float | None, *, convention: Convention
) -> Complex[np.ndarray, "*planes n_modes n_pol n_omega"]:
    """Return the stored spectrum of the selected plane, or of every plane.

    One plane is read alone (``Output.plane_field``), so a run that kept its field
    on some planes only answers for those and refuses the others by name.

    - ``plane``: plane index, negative from the end, or ``None``.
    - ``z``: plane position, m, or ``None``: the nearest saved plane.
    - ``convention``: sign convention wanted.
    - Returns: shape ``(n_z, n_modes, n_pol, n_omega)`` when no plane was selected, and
      ``(n_modes, n_pol, n_omega)`` when one was.
    """
    check_plane_or_z(plane, z)
    if z is not None:
        return output.plane_field(nearest_plane_index(output, z), convention)
    if plane is not None:
        return output.plane_field(plane, convention)
    return output.fields(convention)


def plane_reference(metadata: RunMetadata) -> Mapping[str, object]:
    """Return a run's plane-reference record; refuse a run without one."""
    if metadata.reference is None:
        msg = (
            "this output's record carries no plane-reference record (SEP 31): its "
            "planes cannot be exchanged"
        )
        raise ProcessingError(msg)
    return metadata.reference


def run_lineage(metadata: RunMetadata) -> tuple[str, ...]:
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


def crystal_record(output: Output, name: str) -> Mapping[str, object]:
    """Return a crystal file's record; refuse a handler that holds none, by name."""
    metadata = output.metadata
    if metadata is None:
        msg = (
            f"{name} reads a crystal file's record, and the output carries no "
            "metadata: open the handler with a RunMetadata before reading it"
        )
        raise OutputError(msg)
    if metadata.crystal is None:
        msg = (
            f"{name} reads a crystal file, and this is a {metadata.simulation_kind!r} "
            "run, which holds no crystal record"
        )
        raise OutputError(msg)
    return metadata.crystal


def crystal_space(record: Mapping[str, object]) -> PlaneWaveGrid | FreeGrid:
    """Return the transverse grid a crystal record names, rebuilt from its arguments."""
    space = record["space"]
    if not isinstance(space, Mapping):
        msg = (
            "the crystal record's entry 'space' must be the transverse grid's record, "
            f"a mapping with its '__class__', got {space!r}"
        )
        raise OutputError(msg)
    if space.get("__class__") == _PLANE_WAVE:
        return PlaneWaveGrid()
    rebuilt = space_from_record(space)
    if not isinstance(rebuilt, FreeGrid):
        msg = f"a crystal record's transverse grid must be a FreeGrid, got {rebuilt!r}"
        raise OutputError(msg)
    return rebuilt


def group_entries(output: Output, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Return the named datasets of a file's ``/crystal`` group, those it holds.

    Empty for a handler that is not a file, or a file without the group.
    """
    if not isinstance(output, HDF5Output):
        return {}
    with h5py.File(output.path, "r") as file:
        group = file.get("crystal")
        if not isinstance(group, h5py.Group):
            return {}
        return {
            name: np.asarray(cast("h5py.Dataset", group[name])[()])
            for name in names
            if name in group
        }


def checked_field_map(
    output: Output, name: str
) -> Float[np.ndarray, "n_columns 3 2 n_omega"]:
    """Return the record's field map; on the plane wave, check the group's copy.

    The plane wave's map is small enough to be held in the record's text and in
    ``/crystal/field_map`` both; they must agree bit for bit.
    """
    record = crystal_record(output, name)
    field_map = np.asarray(record["field_map"])
    if isinstance(crystal_space(record), PlaneWaveGrid):
        group = group_entries(output, ("field_map",))
        if "field_map" in group and not np.array_equal(group["field_map"], field_map):
            msg = (
                f"{name}: the plane wave's field map in meta/json and its copy in "
                "/crystal/field_map differ: the file has been altered since the run "
                "wrote it"
            )
            raise OutputError(msg)
    return field_map
