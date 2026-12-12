# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A crystal run's record, its kind and output schema 4 (SEP 8 sections 5.6 and 9 C10).

The record carries the run's gauged field map, so that a reader forms laboratory fields
without the solver; the resume key covers what determines the map, not its bytes; and
no other kind's record or key changes but for the schema number.
"""

import dataclasses
import json
import math
from collections.abc import Mapping
from typing import Any

import h5py
import numpy as np
import pytest

from backends.crystal_cases import (
    FRAME,
    GRID,
    MEDIUM,
    ORIENTATION,
    crystal_case,
    make_crystal_problem,
)
from builders import uniaxial_medium
from solprop._identity import canonical_digest
from solprop.constants import C
from solprop.crystal import longitudinal_feedback_index
from solprop.crystal.tensor import expand_contracted, rotate_tensor
from solprop.driver.crystal_record import crystal_record
from solprop.driver.metadata import metadata_for
from solprop.exceptions import DriverError, OutputError
from solprop.grid import FreeGrid, PlaneWaveGrid
from solprop.output import hdf5 as hdf5_module
from solprop.output.hdf5 import HDF5Output
from solprop.output import serialisation
from solprop.output.metadata import RunMetadata, _example_metadata
from solprop.translate import crystal
from solprop.translate.masks import build_masks
from solprop.translate.routes import CrystalKind, crystal_tables_of

KINDS: tuple[CrystalKind, ...] = ("plane_wave", "line", "cartesian")


def _record(kind: CrystalKind, **changes: Any) -> dict[str, Any]:
    """The crystal record of a shared test problem of `kind`."""
    problem, _ = make_crystal_problem(kind)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    case = crystal_case(kind)
    arguments: dict[str, Any] = {
        "medium": case.medium,
        "orientation": case.orientation,
        "space": case.space,
        "feedback_omega": None,
        "mask_warning": 0.5,  # a test value: SEP 8 Appendix E sets none yet
    }
    return crystal_record(problem, tables, **(arguments | changes))


def _metadata(kind: CrystalKind, record: Mapping[str, object] | None = None):
    """The run record of a shared test problem of `kind`, with its crystal record."""
    problem, request = make_crystal_problem(kind)
    return metadata_for(
        problem, request, GRID, crystal=_record(kind) if record is None else record
    )


def _assert_same(written: object, read: object, path: str = "crystal") -> None:
    """Assert two records equal entry for entry, arrays bit for bit with their dtype."""
    if isinstance(written, np.ndarray):
        assert isinstance(read, np.ndarray), path
        assert read.dtype == written.dtype, path
        # Bit for bit: the bytes, not the values, so that -0.0 and 0.0 differ.
        assert read.shape == written.shape, path
        assert read.tobytes() == written.tobytes(), path
        return
    if isinstance(written, Mapping):
        assert isinstance(read, Mapping), path
        assert set(read) == set(written), path
        for key, value in written.items():
            _assert_same(value, read[key], f"{path}.{key}")
        return
    if isinstance(written, list):
        assert isinstance(read, list), path
        assert len(read) == len(written), path
        for index, (one, other) in enumerate(zip(written, read, strict=True)):
            _assert_same(one, other, f"{path}[{index}]")
        return
    assert type(read) is type(written), path
    assert read == written, path


# ------------------------------------------------------------- the record and its file


@pytest.mark.parametrize("kind", ["plane_wave", "cartesian"])
def test_crystal_record_round_trips_through_hdf5(kind, tmp_path):
    # V-G1 (output); SEP 8 section 5.6. The plane wave's map is written into the
    # record's text, the Cartesian one's (15 480 values) beside it.
    problem, _ = make_crystal_problem(kind)
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    metadata = _metadata(kind)
    record = metadata.crystal
    assert record is not None
    assert record["field_map"] is tables.field_map
    path = tmp_path / "crystal.h5"
    with HDF5Output(path) as handler:
        handler.open(metadata)
    stored = hdf5_module.open_file(path)
    read = stored.metadata
    assert read is not None
    assert read.crystal is not None
    _assert_same(dict(record), dict(read.crystal))
    assert np.array_equal(np.asarray(read.crystal["field_map"]), tables.field_map)
    assert read.configuration_hash() == metadata.configuration_hash()
    # Rebuilt from its text, the record is the one written, and hashes the same.
    again = RunMetadata.from_json(read.to_json(), read.record_arrays())
    assert again.configuration_hash() == metadata.configuration_hash()


def test_crystal_record_hash_covers_the_gauge_rule_and_not_the_map():
    # SEP 8 section 5.6: the key covers what determines the map; the map's bytes are
    # stored, not hashed, so a resume on another eigensolver build is not refused.
    record = _record("cartesian")
    metadata = _metadata("cartesian", record)
    changed_rule = _metadata("cartesian", record | {"gauge_rule": "another-rule-1"})
    assert changed_rule.configuration_hash() != metadata.configuration_hash()
    assert changed_rule.differences(metadata) == ("crystal.gauge_rule",)
    perturbed = {}
    for name in ("field_map", "k_z"):
        values = np.array(record[name])
        values.flat[7] = np.nextafter(values.flat[7], np.inf)
        perturbed[name] = values
    admitted = np.array(record["admitted"])
    admitted.flat[0] = not admitted.flat[0]
    perturbed["admitted"] = admitted
    moved = _metadata("cartesian", record | perturbed)
    assert moved.configuration_hash() == metadata.configuration_hash()
    # The stored record holds the perturbed tables: stored, not hashed.
    assert set(moved.record_arrays()) != set(metadata.record_arrays())


def test_crystal_record_tables_are_the_run_s():
    # SEP 8 section 5.6: the map and mask the run used, and k_z read off the
    # operator as -Im D + beta1 omega on M, 0.0 off it.
    problem, _ = make_crystal_problem("line")
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    phi = problem.linear.phi_constant
    assert phi is not None
    record = _record("line")
    assert record["admitted"] is tables.admitted
    assert record["q"] is tables.q
    assert record["column_weight"] is tables.column_weight
    k_z = np.asarray(record["k_z"])
    on_mask = np.broadcast_to(tables.admitted[:, None, :], k_z.shape)
    assert np.all(k_z[~on_mask] == 0.0)
    # Against the branch solver itself: the recovery is exact while
    # k_z / (beta1 omega) lies in [1/2, 2] (Sterbenz), as it does on every sample of
    # this problem (0.987 to 1).
    case = crystal_case("line")
    solved = crystal.branch_tiles(
        case.medium,
        case.orientation,
        GRID,
        case.space,
        frame=tables.frame,
        thresholds=tables.thresholds,
    )
    ratio = (
        solved.k_z[on_mask]
        / (tables.beta1 * np.broadcast_to(GRID.omega, k_z.shape))[on_mask]
    )
    assert ratio.min() >= 0.5 and ratio.max() <= 2.0
    assert np.array_equal(k_z[on_mask], solved.k_z[on_mask])
    # And a closed form: the slow branch at q = 0 is the ordinary wave, k_z = n_o
    # omega / c with the constant index 1.66 (measured 2 eps; the solver's and this
    # product's roundings).
    bins = np.flatnonzero(tables.admitted[0])
    reference = 1.66 * GRID.omega[bins] / C
    assert np.max(np.abs(k_z[0, 0, bins] / reference - 1.0)) <= 8 * np.finfo(float).eps
    assert (
        np.asarray(record["active"]).tolist()
        == np.flatnonzero(build_masks(GRID).active_mask).tolist()
    )


def test_crystal_record_permittivity_matches_the_run():
    # SEP 8 section 5.6: the stored principal permittivity and rotation give, by the
    # medium's own einsum and symmetrisation, the laboratory permittivity the run
    # used, bit for bit.
    record = _record("cartesian")
    principal = np.asarray(record["principal_permittivity"])
    rotation = np.asarray(record["rotation"])
    omega = np.asarray(record["omega_active"])
    lab = np.einsum("ia,...a,ja->...ij", rotation, principal, rotation)
    lab = 0.5 * (lab + np.swapaxes(lab, -1, -2))
    assert np.array_equal(lab, MEDIUM.permittivity_lab(omega, ORIENTATION))
    assert np.array_equal(omega, GRID.omega[build_masks(GRID).active_mask])
    # The principal values themselves: constant indices 1.66, 1.66 and 1.55.
    assert np.all(principal == np.array([1.66**2, 1.66**2, 1.55**2]))


def test_crystal_record_medium_frame_labels_and_feedback():
    record = _record("plane_wave")
    medium = record["medium"]
    assert isinstance(medium, dict)
    # d_lab in m/V, the full tensor of the model rotated into the laboratory.
    full = rotate_tensor(expand_contracted(MEDIUM.d), ORIENTATION.rotation)
    assert np.array_equal(medium["d_lab"], full)
    assert medium["d_lab"][2, 2, 2] != 0.0
    assert medium["optic_class"] == "uniaxial"
    assert medium["form"] == "d"
    assert medium["chi3"] is None
    assert record["frame"] == {
        "label": "ordinary",
        "wavelength": FRAME.wavelength,
        "group_delay": None,
        "plane_normal_axis": None,
    }
    labels = record["label_rule"]
    assert isinstance(labels, dict)
    assert labels["family"] == "uniaxial"
    assert labels["labels"] == ["ordinary", "extraordinary"]
    assert labels["refused"] is None
    # The optic axis, principal axis 3, in laboratory components: the third entries
    # of the rows x_l = (cos t, 0, -sin t), y_l = (0, 1, 0), z_l = (sin t, 0, cos t)
    # of from_wave_normal(t = 0.4, 0).
    assert np.allclose(
        labels["direction"],
        [-math.sin(0.4), 0.0, math.cos(0.4)],
        atol=4 * np.finfo(float).eps,  # three rounded trigonometric products
    )
    # The frame's frequency, by default, and the closed form of SEP 8 section 4.6.
    omega = 2.0 * math.pi * C / FRAME.wavelength  # type: ignore[operator]
    assert record["longitudinal_feedback_omega"] == omega
    assert np.array_equal(
        record["longitudinal_feedback_n2"],
        longitudinal_feedback_index(
            MEDIUM, ORIENTATION, omega=omega, separation_margin=1e-3
        ),
    )
    assert record["longitudinal_feedback_refused"] is None
    assert record["flux_convention"] == "equal-flux"
    assert record["field_units"] == "V/m"
    assert record["mask_warning"] == 0.5
    assert record["space"] == {"__class__": "solprop.grid.PlaneWaveGrid"}


def test_crystal_record_states_why_an_estimate_or_a_label_is_missing():
    # A pump at 1.5 times the models' shortest wavelength, whose second harmonic lies
    # outside their range: no estimate, and why.
    shortest = MEDIUM.permittivity[0].wavelength_range[0]
    far = _record("plane_wave", feedback_omega=2.0 * math.pi * C / (1.5 * shortest))
    assert far["longitudinal_feedback_n2"] is None
    assert "outside the range" in str(far["longitudinal_feedback_refused"])
    # An isotropic medium has no polarisation labels: the record says why. (The
    # record does not rebuild the tables, so the run's own tables serve here.)
    problem, _ = make_crystal_problem("plane_wave")
    tables = crystal_tables_of(problem.route)
    assert tables is not None
    uniaxial = uniaxial_medium(1.6, 1.5, np.zeros((3, 6)))
    isotropic = dataclasses.replace(
        uniaxial, permittivity=(uniaxial.permittivity[0],) * 3
    )
    assert isotropic.optic_class == "isotropic"
    record = crystal_record(
        problem,
        tables,
        medium=isotropic,
        orientation=ORIENTATION,
        space=PlaneWaveGrid(),
        feedback_omega=None,
        mask_warning=None,
    )
    labels = record["label_rule"]
    assert isinstance(labels, dict)
    assert labels["family"] is labels["direction"] is labels["labels"] is None
    assert "birefringent" in str(labels["refused"])
    assert record["mask_warning"] is None


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"mask_warning": 0.0}, "mask_warning must be finite and positive"),
        ({"mask_warning": math.nan}, "mask_warning must be finite and positive"),
        ({"mask_warning": True}, "mask_warning must be finite and positive"),
        ({"feedback_omega": -1.0}, "feedback_omega must be finite and positive"),
        ({"space": FreeGrid(300e-6, 16, 300e-6, 8)}, "not the grid the tables'"),
    ],
)
def test_crystal_record_refuses_by_name(change, match):
    with pytest.raises(DriverError, match=match):
        _record("line", **change)


def test_crystal_record_refuses_another_problem_s_tables():
    problem, _ = make_crystal_problem("line")
    other, _ = make_crystal_problem("cartesian")
    tables = crystal_tables_of(other.route)
    assert tables is not None
    with pytest.raises(DriverError, match="tables the problem's route carries"):
        crystal_record(
            problem,
            tables,
            medium=MEDIUM,
            orientation=ORIENTATION,
            space=crystal_case("line").space,
            feedback_omega=None,
            mask_warning=None,
        )


def test_crystal_file_attributes_are_self_describing(tmp_path):
    # Read with h5py alone, not through solprop: the attributes and every dataset of
    # the crystal group carry their units and meaning.
    path = tmp_path / "crystal.h5"
    metadata = _metadata("line")
    with HDF5Output(path) as handler:
        handler.open(metadata)
    datasets: dict[str, Any] = {}
    with h5py.File(path, "r") as file:
        attributes = dict(file.attrs)
        group = file["crystal"]
        assert isinstance(group, h5py.Group)
        assert str(group.attrs["description"])

        def visit(name: str, item: object) -> None:
            if isinstance(item, h5py.Group):
                assert str(item.attrs["description"]), name
            else:
                assert isinstance(item, h5py.Dataset)
                datasets[name] = (
                    str(item.attrs["units"]),
                    str(item.attrs["description"]),
                    item.shape,
                )

        group.visititems(visit)
        field_map = np.asarray(group["field_map"])
        empty = group["longitudinal_feedback_refused"]
        assert isinstance(empty, h5py.Dataset)
        assert empty.shape is None  # an empty dataset: None
    assert attributes["simulation_kind"] == "crystal"
    assert attributes["field_units"] == "V/m"
    assert attributes["field_convention"] == (
        "equal-flux branch amplitudes, kernel DFT samples"
    )
    assert attributes["transverse_spectral_axis"] == (
        "physical q_x, q_y of the column (x fastest; the stored axes are the kernel's, "
        "-q), then branch (slow, fast)"
    )
    assert attributes["transverse_measure"] == "per_unit_width"
    assert attributes["schema_version"] == 4
    for name in (
        "field_map",
        "admitted",
        "k_z",
        "principal_permittivity",
        "omega_active",
        "rotation",
        "thresholds/cutoff_fraction",
        "thresholds/product_margin",
        "label_rule/labels",
        "frame/label",
        "frame/wavelength",
        "mask_warning",
        "medium/d_lab",
        "longitudinal_feedback_n2",
    ):
        assert name in datasets, name
    for name, (units, description, _) in datasets.items():
        assert units, name
        assert description, name
    assert datasets["field_map"][0] == "1"
    assert datasets["k_z"][0] == "rad/m"
    assert datasets["column_weight"][0] == "m"
    assert datasets["medium/d_lab"][0] == "m/V"
    assert datasets["field_map"][2] == (16, 3, 2, GRID.n_omega)
    assert np.array_equal(field_map, np.asarray(metadata.crystal["field_map"]))  # type: ignore[index]


def test_crystal_file_holds_the_field_map_once(tmp_path):
    # 48 B per transverse-spectral sample, once per file: the group links the array
    # stored beside the record rather than copying it.
    path = tmp_path / "crystal.h5"
    with HDF5Output(path) as handler:
        handler.open(_metadata("cartesian"))
    with h5py.File(path, "r") as file:
        linked = file["crystal/field_map"]
        stored = [
            item
            for item in file["meta/arrays"].values()  # type: ignore[union-attr]
            if item.shape == linked.shape  # type: ignore[union-attr]
        ]
        assert len(stored) == 1
        assert stored[0].id == linked.id  # type: ignore[union-attr]
        assert linked.nbytes == 48 * 128 * GRID.n_omega  # type: ignore[union-attr]


def test_crystal_file_links_each_stored_array_to_one_entry(tmp_path, monkeypatch):
    # Two entries of equal bytes name one stored array; a link shares its attributes,
    # so the second entry gets a dataset of its own with its own description. With
    # the record-array limit lowered, the 128 column weights are stored beside the
    # record, and a transverse rate equal to them names the same array.
    monkeypatch.setattr(serialisation, "RECORD_ARRAY_LIMIT", 100)
    record = _record("cartesian")
    record["transverse_rate"] = np.array(record["column_weight"])
    path = tmp_path / "crystal.h5"
    with HDF5Output(path) as handler:
        handler.open(_metadata("cartesian", record))
    with h5py.File(path, "r") as file:
        weight = file["crystal/column_weight"]
        rate = file["crystal/transverse_rate"]
        assert isinstance(weight, h5py.Dataset)
        assert isinstance(rate, h5py.Dataset)
        assert weight.id != rate.id
        assert weight.attrs["units"] == "m^2"
        assert rate.attrs["units"] == "1/m"
        assert np.array_equal(weight[()], rate[()])


def test_crystal_file_replaces_its_group_with_a_forced_record(tmp_path):
    record = _record("plane_wave")
    path = tmp_path / "crystal.h5"
    with HDF5Output(path) as handler:
        handler.open(_metadata("plane_wave", record))
        handler.open(
            _metadata("plane_wave", record | {"gauge_rule": "another-rule-1"}),
            force=True,
        )
    with h5py.File(path, "r") as file:
        rule = file["crystal/gauge_rule"]
        assert isinstance(rule, h5py.Dataset)
        assert rule.asstr()[()] == "another-rule-1"


def test_crystal_file_refuses_an_undescribed_entry(tmp_path):
    record = _record("plane_wave") | {"unexplained": 1.0}
    with (
        HDF5Output(tmp_path / "crystal.h5") as handler,
        pytest.raises(OutputError, match="'unexplained' has no stated units"),
    ):
        handler.open(_metadata("plane_wave", record))


# ------------------------------------------------------------------ the kind and key


def test_crystal_record_requires_kind():
    # A crystal run carries its record and no spatial one; any other kind carries none.
    example = _example_metadata()
    with pytest.raises(OutputError, match="requires its crystal record"):
        dataclasses.replace(example, simulation_kind="crystal")
    with pytest.raises(OutputError, match="simulation_kind is 'free'"):
        dataclasses.replace(
            example,
            simulation_kind="free",
            spatial={"geometry": "free", "flux_model": "scalar-axial-admittance"},
            crystal={"kind": "line"},
        )
    with pytest.raises(OutputError, match="kind must be one of"):
        dataclasses.replace(example, simulation_kind="crystal", crystal={"kind": "x"})
    with pytest.raises(OutputError, match="has no spatial record"):
        dataclasses.replace(
            example,
            simulation_kind="crystal",
            crystal={"kind": "line"},
            spatial={"geometry": "free", "flux_model": "scalar-axial-admittance"},
        )


def test_transverse_measure_per_unit_area_only_on_crystal():
    example = _example_metadata()
    plane = dataclasses.replace(
        example, simulation_kind="crystal", crystal={"kind": "plane_wave"}
    )
    assert plane.transverse_measure == "per_unit_area"
    claimed = dataclasses.replace(
        example, configuration={"transverse_measure": "per_unit_area"}
    )
    with pytest.raises(OutputError, match="'per_unit_area' on a plane-wave crystal"):
        _ = claimed.transverse_measure
    line = dataclasses.replace(
        claimed, simulation_kind="crystal", crystal={"kind": "line"}
    )
    with pytest.raises(OutputError, match="'per_unit_area' on a plane-wave crystal"):
        _ = line.transverse_measure


@pytest.mark.parametrize(
    ("kind", "measure"),
    [
        ("plane_wave", "per_unit_area"),
        ("line", "per_unit_width"),
        ("cartesian", "area"),
    ],
)
def test_crystal_record_power_convention_and_measure(kind, measure):
    metadata = _metadata(kind)
    assert metadata.simulation_kind == "crystal"
    assert metadata.spatial is None
    assert metadata.power_convention == "equal-flux"
    assert metadata.hashed()["power_convention"] == "equal-flux"
    assert metadata.transverse_measure == measure
    assert metadata.crystal is not None
    assert metadata.crystal["transverse_measure"] == measure
    free = dataclasses.replace(
        _example_metadata(),
        simulation_kind="free",
        spatial={"geometry": "free", "flux_model": "scalar-axial-admittance"},
    )
    assert free.power_convention == "poynting"


def _unchanged_records() -> dict[str, RunMetadata]:
    """The example record and a free one, with every unhashed volatile entry fixed."""
    base = dataclasses.replace(
        _example_metadata(), created="2026-01-01T00:00:00+00:00", versions={}, git=None
    )
    free = dataclasses.replace(
        base,
        simulation_kind="free",
        spatial={"geometry": "free", "flux_model": "scalar-axial-admittance"},
    )
    return {"example": base, "free": free}


# Digests written from the tree at a1b592ae, before output schema 4: of the hashed
# part and of the stored record, each without its schema_version entry, and the
# resume key with schema_version 3, which was the record's whole key then.
_BEFORE = {
    "example": (
        "6e773229a5d3b5930cbd056ef4454a484155f90818dfc718aabbb22b74655b05",
        "4456290a86c6861884073997ac9e3759cf8b9732fa9b7b7dca9fece235d4687c",
        "7cf89527a88bf97f031f79b4447ec19cb89639e78db71e9c930b8fbd7717d8fe",
    ),
    "free": (
        "fb6becdbbd98157b0e5c6ed0c1e7e3ea26a515d14d15d511a7ee209a38960328",
        "0438acb523ee0febb5c0bc43077f872cbb4724c99239e16474a2cfa364a22971",
        "f0630179035afdd580ea1733c50d903cdb2970f74fab5928fe564d48b3c17039",
    ),
}


@pytest.mark.parametrize("name", ["example", "free"])
def test_non_crystal_record_and_hash_unchanged(name):
    # The schema number is the one change of every other kind's record and key.
    record = _unchanged_records()[name]
    hashed = record.hashed()
    stored = json.loads(record.to_json())
    assert "crystal" not in hashed
    assert "crystal" not in stored
    assert hashed.pop("schema_version") == stored.pop("schema_version") == 4
    as_schema_3 = record.hashed() | {"schema_version": 3}
    assert (
        canonical_digest(hashed),
        canonical_digest(stored),
        canonical_digest(as_schema_3),
    ) == _BEFORE[name]
    # A stored record without the entry reads it as None, and digests as written.
    back = RunMetadata.from_json(record.to_json())
    assert back.crystal is None
    assert back.configuration_hash() == record.configuration_hash()
