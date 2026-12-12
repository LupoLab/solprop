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
  rule other than this code's :data:`~solprop.crystal.GAUGE_RULE`;
- :func:`laboratory_field`: ``E = F_E a`` per column at a saved plane, V/m;
- :func:`branch_amplitudes`: the stored amplitudes at a saved plane, V/m.

The file stores the optics convention, ``(-1)^k`` times the conjugate of the kernel's
DFT samples at bin ``k`` (``conventions.md`` section 2); the readers return that by
default and the kernel's samples on request. Column ``c`` holds the physical
transverse wavevector ``q_c`` of the record's ``q``. The record's
``synthesis/recipe`` states how a column spectrum becomes ``E(x, y, t)``. The manual
page is ``docs/guide/results/output.md`` ("A crystal run's record").
"""

from collections.abc import Mapping
from typing import Literal, cast

import numpy as np
from jaxtyping import Complex, Float

from solprop._validation import choice
from solprop.constants import C
from solprop.crystal import GAUGE_RULE, CrystalThresholds
from solprop.crystal.medium import laboratory_permittivity
from solprop.exceptions import OutputError
from solprop.grid import FreeGrid, PlaneWaveGrid
from solprop.output.memory import MemoryOutput
from solprop.output.store import Output
from solprop.processing.axes import _space_from_record, grid_of
from solprop.processing.fields import nearest_plane
from solprop.translate.crystal import branch_tiles_from_permittivity, crystal_columns

__all__ = [
    "branch_amplitudes",
    "crystal_field_map",
    "laboratory_field",
    "rebuilt_field_map",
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
    if cast("Mapping[str, object]", space).get("__class__") == _PLANE_WAVE:
        return PlaneWaveGrid()
    rebuilt = _space_from_record(space)
    if not isinstance(rebuilt, FreeGrid):
        msg = f"a crystal record's transverse grid must be a FreeGrid, got {rebuilt!r}"
        raise OutputError(msg)
    return rebuilt


def _array(record: Mapping[str, object], key: str) -> np.ndarray:
    """Return a record entry as an array."""
    return np.asarray(record[key])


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
        If the handler carries no metadata, or its run is not a crystal run.

    Examples
    --------
    >>> from solprop.processing.crystal import (
    ...     _example_crystal_output, crystal_field_map)
    >>> crystal_field_map(_example_crystal_output()).shape
    (1, 3, 2, 129)
    """
    return _array(_record(output, "crystal_field_map"), "field_map")


def rebuilt_field_map(output: Output) -> Float[np.ndarray, "n_columns 3 2 n_omega"]:
    """Rebuild a crystal run's field map from its record, as a check (SEP 8 V-G5).

    The laboratory permittivity is formed from the recorded principal permittivity at
    the active bins and the rotation
    (:func:`~solprop.crystal.medium.laboratory_permittivity`, the formula the run's
    :meth:`~solprop.crystal.CrystalMedium.permittivity_lab` applies); the time grid
    from the grid record, the transverse grid from the record's ``space``, the
    thresholds and the anchor bin from the record; then
    :func:`~solprop.translate.crystal.branch_tiles_from_permittivity`, the function
    the run's tables were built by. No glass model is evaluated again.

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
        :data:`~solprop.crystal.GAUGE_RULE`, the only rule this code applies, naming
        both (the stored map is still read by :func:`crystal_field_map`); or if the
        record's active bins, their frequencies or its columns' wavevectors are not
        those of the grids rebuilt from it, or its anchor bin is not active.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.processing.crystal import (
    ...     _example_crystal_output, crystal_field_map, rebuilt_field_map)
    >>> output = _example_crystal_output()
    >>> bool(np.array_equal(rebuilt_field_map(output), crystal_field_map(output)))
    True
    """
    record = _record(output, "rebuilt_field_map")
    rule = record["gauge_rule"]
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
    thresholds = CrystalThresholds(
        **cast("Mapping[str, float]", record["thresholds"])  # pyright: ignore[reportArgumentType] - the record's own fields
    )
    permittivity = laboratory_permittivity(
        _array(record, "principal_permittivity"), _array(record, "rotation")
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
    ``a_j`` on branch ``j`` carries the axial flux ``eps0 c |a_j|^2 / 2``.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened handler of a crystal run.
    z : float
        Position along the crystal, m; the nearest saved plane is read
        (:func:`~solprop.processing.fields.nearest_plane`).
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
        If the handler holds no crystal run, the plane kept no field, or
        `convention` is neither.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.processing.crystal import (
    ...     _example_crystal_output, branch_amplitudes)
    >>> output = _example_crystal_output()
    >>> optics = branch_amplitudes(output, 0.0)
    >>> kernel = branch_amplitudes(output, 0.0, convention="kernel")
    >>> sign = (-1.0) ** np.arange(optics.shape[-1])
    >>> bool(np.array_equal(optics, sign * np.conj(kernel)))
    True
    """
    choice(convention, "convention", ("optics", "kernel"), OutputError)
    _record(output, "branch_amplitudes")
    stored = "optics" if convention == "optics" else "fft"
    return output.plane_field(nearest_plane(output, z), stored)


def laboratory_field(
    output: Output, z: float, *, optics: bool = True
) -> Complex[np.ndarray, "n_columns 3 n_omega"]:
    """Return a crystal run's laboratory electric field per column, nearest z.

    ``E_c = F_E a_c`` with the stored field map (:func:`crystal_field_map`) and the
    branch amplitudes of the saved plane nearest `z` (:func:`branch_amplitudes`), V/m.
    The map is real, so the product holds in the optics convention and the kernel's
    alike. Column ``c`` is the plane wave of transverse wavevector ``q_c`` (the
    record's ``q``); the record's ``synthesis/recipe`` forms ``E(x, y, t)`` from it.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened handler of a crystal run.
    z : float
        Position along the crystal, m; the nearest saved plane is read.
    optics : bool, optional
        True, the default: in the optics convention, as the file stores the
        amplitudes. False: the kernel's DFT samples.

    Returns
    -------
    numpy.ndarray
        Shape (n_columns, 3, n_omega), complex, V/m: column, laboratory component
        ``x, y, z``, frequency bin.

    Raises
    ------
    solprop.exceptions.OutputError
        If the handler holds no crystal run, or the plane kept no field.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.processing.crystal import (
    ...     _example_crystal_output, laboratory_field)
    >>> field = laboratory_field(_example_crystal_output(), 0.0)
    >>> field.shape, bool(np.any(field[0, 1] != 0))  # the slow ordinary branch is y
    ((1, 3, 129), True)
    """
    field_map = _array(_record(output, "laboratory_field"), "field_map")
    amplitudes = branch_amplitudes(
        output, z, convention="optics" if optics else "kernel"
    )
    return np.einsum("cujk,cjk->cuk", field_map, amplitudes)


def _example_crystal_output() -> MemoryOutput:
    """Return a crystal run's handler with one plane, the launch, for the examples.

    A plane wave in a uniaxial crystal of constant indices 1.6 and 1.5, cut at 0.5
    rad, a Gaussian pulse on both branches; the record is the one
    :func:`solprop.driver.crystal_record.crystal_record` writes. Nothing is solved:
    the entrance plane is the launch.
    """
    # Imported here: a documentation fixture of the run's own builders.
    from solprop.crystal import (  # noqa: PLC0415
        CrystalFrame,
        CrystalMedium,
        CrystalOrientation,
    )
    from solprop.driver.crystal_record import crystal_record  # noqa: PLC0415
    from solprop.driver.metadata import metadata_for  # noqa: PLC0415
    from solprop.grid import FieldGrid  # noqa: PLC0415
    from solprop.output.records import SavedPlane  # noqa: PLC0415
    from solprop.physdata import SellmeierGlass  # noqa: PLC0415
    from solprop.stepper import PIController  # noqa: PLC0415
    from solprop.translate.crystal_assembly import assemble_crystal  # noqa: PLC0415
    from solprop.translate.routes import crystal_tables_of  # noqa: PLC0415

    def constant(index: float) -> SellmeierGlass:
        return SellmeierGlass(
            name="test",
            source="constant",
            wavelength_range=(2e-7, 5e-6),
            citation="a dispersionless index",
            poles=((index**2 - 1.0, 0.0),),
        )

    medium = CrystalMedium.uniaxial(
        ordinary=constant(1.6),
        extraordinary=constant(1.5),
        chi2=np.zeros((3, 6)),
        form="d",
        source="no tensor",
        symmetry_tolerance=0.0,
    )
    orientation = CrystalOrientation.from_wave_normal(0.5, 0.0)
    thresholds = CrystalThresholds(  # illustrative values: SEP 8 sets none yet
        cutoff_fraction=0.05,
        separation_margin=1e-3,
        angular_margin=0.05,
        birefringence_tolerance=1e-4,
        n_band_samples=16,
        anchor_tolerance=1e-3,
        sign_bound=0.5,
        product_margin=0.5,
    )
    grid = FieldGrid.from_limits(1e-4, 1e-6, (5e-7, 2e-6), 1e-13)
    space = PlaneWaveGrid()
    carrier = 2.0 * np.pi * C / 1e-6
    spectrum = np.exp(-(((grid.omega - carrier) / 1e14) ** 2)) * grid.active_mask
    launch = np.stack([spectrum, 0.5 * spectrum])[np.newaxis].astype(complex)
    problem, request = assemble_crystal(
        grid,
        space,
        medium,
        orientation,
        launch,
        frame=CrystalFrame.direct(5e-9),
        thresholds=thresholds,
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[1e-4],
        dz_max=1e-4,
        dz_init=1e-5,
    )
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    record = crystal_record(
        problem,
        tables,
        medium=medium,
        orientation=orientation,
        space=space,
        feedback_omega=None,
        mask_warning=None,
    )
    output = MemoryOutput()
    output.open(metadata_for(problem, request, grid, crystal=record))
    output.save(SavedPlane(z=0.0, field=launch))
    return output
