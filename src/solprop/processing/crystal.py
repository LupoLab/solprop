# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read a crystal run's file: its field map, branch amplitudes and laboratory field.

A crystal file (SEP 8 section 5.6) stores, at each saved plane, the two equal-flux
branch amplitudes of every transverse column in V/m, and once, in its record, the
gauged and masked field map ``F_E`` the run used, dimensionless, shape
``(n_columns, 3, 2, n_omega)``, with which the laboratory electric field of a column
is ``E = F_E a``. No reader of modal or spatial columns interprets those amplitudes,
so every other processing and plotting reader refuses a crystal file by name; these
read it:

- :func:`crystal_field_map`: the map as stored, whatever gauge rule made it;
- :func:`rebuilt_field_map`: the map rebuilt from the recorded permittivity, grids,
  thresholds and anchor bin through
  :func:`~solprop.translate.crystal.branch_tiles_from_permittivity`, the function the
  run built it with: a check of the stored map (SEP 8 V-G5), refused for a gauge
  rule other than this code's :data:`~solprop.crystal.gauge.GAUGE_RULE`;
- :func:`laboratory_field`: ``E = F_E a`` per column at a saved plane, V/m;
- :func:`branch_amplitudes`: the stored amplitudes at a saved plane, V/m;
- :func:`crystal_statistic`: a statistic the run stored, against ``z``;
- :func:`requested_frame_wavelength`: the wavelength an envelope run's frame was
  built at, to pass as the frame when the run is rebuilt from its file's grid.

The readers take a run on a field grid and one on an envelope grid alike. On a field
grid the frequency bins are the one-sided axis ``k domega``; on an envelope grid they
are the offsets about the carrier the run used, in FFT order (``omega0 + j domega``,
``j = 0, 1, ..., -1``), and an amplitude, a map sample or a laboratory field at bin
``k`` is that of the complex envelope there. No reader sorts the axis: each returns
the bins in the order the file stores them.

Memory: opening a handler reads the run record, so the field map, 48 bytes per
column-bin sample (float64, three components of two branches), is held from then on,
whichever reader is called. :func:`branch_amplitudes` reads one plane of ``/field``,
32 bytes per sample; :func:`laboratory_field` allocates a further complex array of
shape (n_columns, 3, n_omega), 48 bytes per sample; :func:`rebuilt_field_map` builds
the branch tables again, in the tiles the run used.

A saved plane is chosen by position, as every reader chooses one: the saved plane
nearest `z` is read (:func:`~solprop.processing.fields.nearest_plane` names it), so
that a `z` beyond the last plane, or before the first, reads that plane. A NaN `z`
names no plane and is refused.

solprop reads the record from ``meta/json``, the run record every file holds. The
``/crystal`` group mirrors it for ``h5py`` alone. Where the readers depend on an entry
that both hold, they compare the two and refuse a file on which they differ:
:func:`rebuilt_field_map` the gauge rule and the anchor bin, and the plane wave's
readers of the map its two copies (a line's or a Cartesian grid's map is held once,
linked). A malformed record, an entry of the wrong type, an unknown threshold or a
non-finite permittivity or rotation, is refused by the entry's name.

The file stores the optics convention, ``(-1)^k`` times the conjugate of the kernel's
DFT samples at bin ``k`` (``conventions.md`` section 2), on either kind of grid; the
readers return that by default and the kernel's samples on request. Column ``c`` holds
the physical transverse wavevector ``q_c`` of the record's ``q``. The record's
``synthesis/recipe`` states how a column spectrum becomes ``E(x, y, t)``, the
envelope's recipe on an envelope grid. The manual page is
``docs/guide/results/output.md`` ("A crystal run's record").
"""

import dataclasses
import math
from collections.abc import Mapping
from typing import Literal, cast

import h5py
import numpy as np
from jaxtyping import Complex, Float, Shaped

from solprop._validation import choice
from solprop.crystal import GAUGE_RULE, CrystalThresholds
from solprop.crystal.medium import laboratory_permittivity
from solprop.exceptions import OutputError
from solprop.grid import FreeGrid, PlaneWaveGrid
from solprop.output.hdf5 import HDF5Output
from solprop.output.store import Output
from solprop.processing.axes import _nearest_plane, _space_from_record, grid_of
from solprop.translate.crystal import branch_tiles_from_permittivity, crystal_columns

__all__ = [
    "branch_amplitudes",
    "crystal_field_map",
    "crystal_statistic",
    "laboratory_field",
    "rebuilt_field_map",
    "requested_frame_wavelength",
]

_PLANE_WAVE = "solprop.grid.PlaneWaveGrid"
"""The plane wave's record: its qualified class name, as a crystal record writes it."""


def _record(output: Output, name: str) -> Mapping[str, object]:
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


def _space(record: Mapping[str, object]) -> PlaneWaveGrid | FreeGrid:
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
    rebuilt = _space_from_record(space)
    if not isinstance(rebuilt, FreeGrid):
        msg = f"a crystal record's transverse grid must be a FreeGrid, got {rebuilt!r}"
        raise OutputError(msg)
    return rebuilt


def _array(record: Mapping[str, object], key: str) -> np.ndarray:
    """Return a record entry as an array."""
    return np.asarray(record[key])


def _finite(record: Mapping[str, object], key: str) -> Float[np.ndarray, "..."]:
    """Return a real record entry as a float array; refuse a non-finite one by name."""
    values = np.asarray(record[key], dtype=float)
    if not np.all(np.isfinite(values)):
        msg = (
            f"the crystal record's entry {key!r} holds a non-finite value: the "
            "permittivity the run used cannot be formed from it"
        )
        raise OutputError(msg)
    return values


def _thresholds(record: Mapping[str, object]) -> CrystalThresholds:
    """Return the record's thresholds; refuse an entry that is not one, by name."""
    entry = record["thresholds"]
    names = {field.name for field in dataclasses.fields(CrystalThresholds)}
    if not isinstance(entry, Mapping):
        msg = (
            f"the crystal record's entry 'thresholds' must be a mapping, got {entry!r}"
        )
        raise OutputError(msg)
    unknown = sorted(set(entry) - names)
    missing = sorted(names - set(entry))
    if unknown or missing:
        msg = (
            "the crystal record's entry 'thresholds' does not hold the thresholds of "
            f"this code: unknown {unknown}, missing {missing}"
        )
        raise OutputError(msg)
    return CrystalThresholds(**cast("Mapping[str, float]", entry))  # pyright: ignore[reportArgumentType] - checked above


def _group_entries(output: Output, names: tuple[str, ...]) -> dict[str, np.ndarray]:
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


def _field_map(output: Output, name: str) -> Float[np.ndarray, "n_columns 3 2 n_omega"]:
    """Return the record's field map; on the plane wave, check the group's copy.

    The plane wave's map is small enough to be held in the record's text and in
    ``/crystal/field_map`` both; they must agree bit for bit.
    """
    record = _record(output, name)
    field_map = _array(record, "field_map")
    if isinstance(_space(record), PlaneWaveGrid):
        group = _group_entries(output, ("field_map",))
        if "field_map" in group and not np.array_equal(group["field_map"], field_map):
            msg = (
                f"{name}: the plane wave's field map in meta/json and its copy in "
                "/crystal/field_map differ: the file has been altered since the run "
                "wrote it"
            )
            raise OutputError(msg)
    return field_map


def _plane(output: Output, z: float, name: str) -> int:
    """Return the saved plane nearest `z`, as every reader does; refuse a NaN `z`."""
    if math.isnan(z):
        msg = f"{name}: z is NaN, which names no saved plane; give a position in m"
        raise OutputError(msg)
    return _nearest_plane(output, z)


def crystal_field_map(output: Output) -> Float[np.ndarray, "n_columns 3 2 n_omega"]:
    """Return the field map a crystal run used, as its file stores it.

    The gauged, masked ``F_E`` of SEP 8 section 5.6: the laboratory electric field of
    unit equal-flux amplitude on each branch, real and dimensionless, zero off the
    sample mask and outside the active band. It is read whatever gauge rule the
    record names: the stored map is what the run used (:func:`rebuilt_field_map`
    checks it).

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened handler of a crystal run.

    Returns
    -------
    numpy.ndarray
        Shape (n_columns, 3, 2, n_omega): column, laboratory component ``x, y, z``,
        branch (0 the slow one), frequency bin.

    Raises
    ------
    solprop.exceptions.OutputError
        If the handler carries no metadata, its run is not a crystal run, or the
        plane wave's two copies of the map differ.

    Examples
    --------
    >>> from solprop.processing._examples import example_crystal_output
    >>> from solprop.processing.crystal import crystal_field_map
    >>> crystal_field_map(example_crystal_output()).shape
    (1, 3, 2, 129)
    """
    return _field_map(output, "crystal_field_map")


def rebuilt_field_map(output: Output) -> Float[np.ndarray, "n_columns 3 2 n_omega"]:
    """Rebuild a crystal run's field map from its record, as a check (SEP 8 V-G5).

    The laboratory permittivity is formed from the recorded principal permittivity at
    the active bins and the rotation
    (:func:`~solprop.crystal.medium.laboratory_permittivity`, the formula the run's
    :meth:`~solprop.crystal.medium.CrystalMedium.permittivity_lab` applies); the time
    grid from the grid record, the transverse grid from the record's ``space``, the
    thresholds and the anchor bin from the record; then
    :func:`~solprop.translate.crystal.branch_tiles_from_permittivity`, the function
    the run's tables were built by. No glass model is evaluated again. On an
    envelope grid the time grid rebuilt is the one the run used, its carrier on the
    frequency lattice, and the active bins are compared with the record's in the
    grid's own (FFT) order.

    On the machine and NumPy/LAPACK build that wrote the file, the same function on
    the same inputs gives the stored map bit for bit. On another the eigensolver
    rounds differently: each sample may then differ from the stored one by the
    eigen-rounding bound of the branch solver, a small multiple of the float64
    rounding unit times the sample's conditioning (the inverse of its roots'
    relative separation) times its largest entry. The gauge fixes the signs, not the
    last bits.

    Agreement checks the recorded permittivity only as far as the map depends on it.
    On the plane wave the one column, ``q = 0``, does not see the ``zz`` entry of the
    inverse laboratory permittivity, so a record wrong there alone rebuilds the
    stored map exactly (as the record's own check of the medium cannot see it
    either, :func:`solprop.driver.crystal_record.crystal_record`); on a line or a
    Cartesian grid the columns at ``q != 0`` see it.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened handler of a crystal run.

    Returns
    -------
    numpy.ndarray
        The rebuilt ``F_E``, shape (n_columns, 3, 2, n_omega), as
        :func:`crystal_field_map`.

    Raises
    ------
    solprop.exceptions.OutputError
        If the handler holds no crystal run; if the record's gauge rule is not
        :data:`~solprop.crystal.gauge.GAUGE_RULE`, the only rule this code applies,
        naming both (the stored map is still read by :func:`crystal_field_map`); or if
        the record's active bins, their frequencies or its columns' wavevectors are
        not those of the grids rebuilt from it, or its anchor bin is not active; if the
        ``/crystal`` group's gauge rule or anchor bin is not the record's; or if the
        record is malformed (an entry named).

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.processing._examples import example_crystal_output
    >>> from solprop.processing.crystal import crystal_field_map, rebuilt_field_map
    >>> output = example_crystal_output()
    >>> bool(np.array_equal(rebuilt_field_map(output), crystal_field_map(output)))
    True
    """
    record = _record(output, "rebuilt_field_map")
    rule = record["gauge_rule"]
    group = _group_entries(output, ("gauge_rule", "anchor_bin"))
    mirrored = {
        "gauge_rule": (
            group["gauge_rule"].item().decode() if "gauge_rule" in group else None,
            rule,
        ),
        "anchor_bin": (
            int(group["anchor_bin"]) if "anchor_bin" in group else None,
            record["anchor_bin"],
        ),
    }
    for key, (stored, read) in mirrored.items():
        if stored is not None and stored != read:
            msg = (
                f"rebuilt_field_map reads the record in meta/json, whose {key} is "
                f"{read!r}, and the /crystal group mirrors it as {stored!r}: the file "
                "has been altered since the run wrote it"
            )
            raise OutputError(msg)
    if rule != GAUGE_RULE:
        msg = (
            f"rebuilt_field_map applies the gauge rule {GAUGE_RULE!r}, and the file's "
            f"map was signed by {rule!r}: it cannot be rebuilt here. The stored map "
            "is what the run used; read it with crystal_field_map"
        )
        raise OutputError(msg)
    grid = grid_of(output)
    space = _space(record)
    active = np.flatnonzero(grid.active_mask)
    omega_active = _array(record, "omega_active")
    if not (
        np.array_equal(active, _array(record, "active"))
        and np.array_equal(grid.omega[active], omega_active)
    ):
        msg = (
            "the crystal record's active bins or their frequencies are not those of "
            "the time grid rebuilt from the file's grid record: the map cannot be "
            "rebuilt on the run's samples"
        )
        raise OutputError(msg)
    if not np.array_equal(np.column_stack(crystal_columns(space)), _array(record, "q")):
        msg = (
            "the crystal record's column wavevectors q are not those of its "
            f"transverse grid {space!r}: the map cannot be rebuilt on the run's "
            "columns"
        )
        raise OutputError(msg)
    anchor = int(cast("int", record["anchor_bin"]))
    if anchor not in active:
        msg = (
            f"the crystal record's anchor_bin {anchor} is not an active bin of the "
            "time grid rebuilt from the file's grid record: the gauge has no anchor"
        )
        raise OutputError(msg)
    thresholds = _thresholds(record)
    permittivity = laboratory_permittivity(
        _finite(record, "principal_permittivity"), _finite(record, "rotation")
    )
    tables = branch_tiles_from_permittivity(
        permittivity,
        grid,
        space,
        anchor_bin=anchor,
        thresholds=thresholds,
    )
    return tables.field_map


def branch_amplitudes(
    output: Output,
    z: float,
    *,
    convention: Literal["optics", "kernel"] = "optics",
) -> Complex[np.ndarray, "n_columns 2 n_omega"]:
    """Return a crystal run's equal-flux branch amplitudes at the saved plane nearest z.

    The amplitudes ``a`` of SEP 8 section 4.4, V/m: a forward wave of amplitude
    ``a_j`` on branch ``j`` carries the axial flux ``eps0 c |a_j|^2 / 2``. On an
    envelope grid they are the complex envelope's, bin ``k`` at the offset of the
    record's ``synthesis/omega[k]`` from its ``synthesis/omega0``.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened handler of a crystal run.
    z : float
        Position along the crystal, m. The nearest saved plane is read, the one
        :func:`~solprop.processing.fields.nearest_plane` names: the first or the
        last for a `z` outside the saved planes.
    convention : {'optics', 'kernel'}, optional
        ``'optics'``, the default, as the file stores them: ``(-1)^k`` times the
        conjugate of the kernel's DFT samples, the phase origin at the window's
        centre. ``'kernel'``: the kernel's own samples, the phase origin at the first
        time sample.

    Returns
    -------
    numpy.ndarray
        Shape (n_columns, 2, n_omega), complex, V/m: column, branch (0 the slow one),
        frequency bin.

    Raises
    ------
    solprop.exceptions.OutputError
        If the handler holds no crystal run, `z` is NaN, the
        plane kept no field, or `convention` is neither.

    Notes
    -----
    Reads one plane of ``/field``, 32 bytes per sample, besides the map the handler
    holds from opening.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.processing._examples import example_crystal_output
    >>> from solprop.processing.crystal import branch_amplitudes
    >>> output = example_crystal_output()
    >>> optics = branch_amplitudes(output, 0.0)
    >>> kernel = branch_amplitudes(output, 0.0, convention="kernel")
    >>> sign = (-1.0) ** np.arange(optics.shape[-1])
    >>> bool(np.array_equal(optics, sign * np.conj(kernel)))
    True
    """
    choice(convention, "convention", ("optics", "kernel"), OutputError)
    return _amplitudes(output, z, convention, "branch_amplitudes")


def _amplitudes(
    output: Output, z: float, convention: str, name: str
) -> Complex[np.ndarray, "n_columns 2 n_omega"]:
    """Return the stored amplitudes of the plane `name` asks for, in `convention`."""
    _record(output, name)
    stored = "optics" if convention == "optics" else "fft"
    return output.plane_field(_plane(output, z, name), stored)


def laboratory_field(
    output: Output, z: float, *, optics: bool = True
) -> Complex[np.ndarray, "n_columns 3 n_omega"]:
    """Return a crystal run's laboratory electric field per column, nearest z.

    ``E_c = F_E a_c`` with the stored field map (:func:`crystal_field_map`) and the
    branch amplitudes of the saved plane nearest `z` (:func:`branch_amplitudes`), V/m.
    The map is real, so the product holds in the optics convention and the kernel's
    alike. Column ``c`` is the plane wave of transverse wavevector ``q_c`` (the
    record's ``q``); the record's ``synthesis/recipe`` forms ``E(x, y, t)`` from it.

    On a field grid this is the real field's one-sided spectrum. On an envelope grid
    it is the spectrum of the complex envelope of each laboratory component about
    the carrier the run used, the record's ``synthesis/omega0``, in FFT order: the
    real field is ``Re(envelope exp(+1j omega0 t))`` in the kernel's convention, as
    the record's ``synthesis/recipe`` states, with every bin weighted 1.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened handler of a crystal run.
    z : float
        Position along the crystal, m. The nearest saved plane is read, the one
        :func:`~solprop.processing.fields.nearest_plane` names: the first or the
        last for a `z` outside the saved planes.
    optics : bool, optional
        True, the default: in the optics convention, as the file stores the
        amplitudes. False: the kernel's DFT samples.

    Returns
    -------
    numpy.ndarray
        Shape (n_columns, 3, n_omega), complex, V/m: column, laboratory component
        ``x, y, z``, frequency bin; the envelope's spectrum on an envelope grid.

    Raises
    ------
    solprop.exceptions.OutputError
        If the handler holds no crystal run, `z` is NaN, the
        plane kept no field, or the plane wave's two copies of the map differ.

    Notes
    -----
    Reads one plane of ``/field``, 32 bytes per sample, and allocates the result, a
    further 48 bytes per sample, besides the map the handler holds from opening.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.processing._examples import example_crystal_output
    >>> from solprop.processing.crystal import laboratory_field
    >>> field = laboratory_field(example_crystal_output(), 0.0)
    >>> field.shape, bool(np.any(field[0, 1] != 0))  # the slow ordinary branch is y
    ((1, 3, 129), True)
    """
    field_map = _field_map(output, "laboratory_field")
    amplitudes = _amplitudes(
        output, z, "optics" if optics else "kernel", "laboratory_field"
    )
    return np.einsum("cujk,cjk->cuk", field_map, amplitudes)


def crystal_statistic(
    output: Output, name: str
) -> tuple[Float[np.ndarray, " n_z"], Shaped[np.ndarray, "n_z ..."]]:
    """Return a statistic a crystal run stored, with the positions of its planes.

    ``output["stats/<name>"]`` against ``output["z"]``, refused by name when the file
    holds no such statistic. The crystal statistics are those of
    :data:`~solprop.stats.catalogue.CRYSTAL_STATISTICS`, each in the units of its
    catalogue entry (:data:`~solprop.stats.catalogue.CATALOGUE`). An energy and the
    other integrals over the transverse plane carry the file's
    ``transverse_measure``: per unit area on the plane wave (an energy in J/m^2), per
    metre of ``y`` on a line (J/m), whole on a Cartesian grid (J); where the entry
    gives one unit it is the Cartesian grid's, where three, they are in that order.
    ``energy`` is the total of both branches, ``branch_energy`` each branch's.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened handler of a crystal run.
    name : str
        The statistic's name, as ``output.stat_names`` lists it.

    Returns
    -------
    z : numpy.ndarray
        The saved planes' positions, m, shape (n_z,).
    values : numpy.ndarray
        The statistic at each plane, shape (n_z,) followed by the entry's shape.

    Raises
    ------
    solprop.exceptions.OutputError
        If the handler holds no crystal run, or the file holds no statistic `name`,
        naming those it holds.

    Examples
    --------
    >>> from solprop.processing._examples import example_crystal_output
    >>> from solprop.processing.crystal import crystal_statistic
    >>> z, energy = crystal_statistic(example_crystal_output(), "energy")
    >>> z.shape, energy.shape
    ((1,), (1,))
    """
    _record(output, "crystal_statistic")
    names = output.stat_names
    if name not in names:
        msg = (
            f"crystal_statistic: the file holds no statistic {name!r}; it holds "
            f"{', '.join(names) or 'none'}"
        )
        raise OutputError(msg)
    return np.asarray(output["z"], dtype=float), np.asarray(output[f"stats/{name}"])


def requested_frame_wavelength(record: Mapping[str, object]) -> float | None:
    """Return the wavelength an envelope run's branch frame was built at, or None.

    A run on an envelope grid moves its carrier onto the frequency lattice before it
    starts, so the grid its file records, and every grid rebuilt from it, has the
    moved carrier. A crystal frame left to its default takes the requested carrier,
    and the grid read back is already on the lattice, so a run rebuilt from the
    file's grid with the default frame would be framed at the moved carrier. To
    rebuild the file's run, pass ``frame=CrystalFrame.branch(label,
    wavelength=w, plane_normal_axis=axis)`` with ``w`` this function's value and
    ``label`` and ``axis`` the record's ``frame/label`` and
    ``frame/plane_normal_axis``. The value is the record's ``frame/wavelength``:
    the frame the run was built with, the requested carrier's when the frame was
    left to its default and the given one's otherwise. A run rebuilt this way
    records the same frame, so the value holds for every file in a chain of
    rebuilds; the record's ``carrier/requested_reference_wavelength`` does not,
    since it is the reference wavelength of the grid that run was built from.

    Parameters
    ----------
    record : Mapping
        A crystal run's record, ``output.metadata.crystal``.

    Returns
    -------
    float or None
        The branch frame's vacuum wavelength, m; ``None`` for a run on a field grid,
        whose carrier is not moved: its frame's default is the grid's own.

    Raises
    ------
    solprop.exceptions.OutputError
        If the record is an envelope run's (it holds a ``carrier`` group, or its
        ``synthesis`` holds the carrier ``omega0``) and its ``frame`` is a direct
        one (a ``group_delay`` and no wavelength), which a rebuild passes as
        ``CrystalFrame.direct(group_delay)``; or if its ``frame`` is not a mapping
        holding a finite, positive ``wavelength`` or a ``group_delay``.

    Examples
    --------
    >>> from solprop.processing._examples import example_crystal_output
    >>> from solprop.processing.crystal import requested_frame_wavelength
    >>> record = example_crystal_output().metadata.crystal  # a field-grid run
    >>> print(requested_frame_wavelength(record))
    None
    >>> requested_frame_wavelength({
    ...     "carrier": {"requested_reference_wavelength": 1.0364e-6},
    ...     "frame": {"label": "ordinary", "wavelength": 1.03e-6}})
    1.03e-06
    """
    synthesis = record.get("synthesis")
    envelope = "carrier" in record or (
        isinstance(synthesis, Mapping) and "omega0" in synthesis
    )
    if not envelope:
        return None
    frame = record.get("frame")
    value = frame.get("wavelength") if isinstance(frame, Mapping) else None
    if (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0.0
    ):
        return float(value)
    if value is None and isinstance(frame, Mapping):
        delay = frame.get("group_delay")
        if isinstance(delay, int | float) and not isinstance(delay, bool):
            msg = (
                "the envelope run's frame is a direct one, group_delay = "
                f"{float(delay)!r} s/m, with no wavelength: rebuild it with "
                "frame=CrystalFrame.direct(group_delay), which does not depend on "
                "the grid's carrier"
            )
            raise OutputError(msg)
    msg = (
        "the crystal record's entry 'frame' must hold the branch frame's wavelength "
        "in m, finite and positive, as wavelength, or a direct frame's group_delay; "
        f"got {frame!r}"
    )
    raise OutputError(msg)
