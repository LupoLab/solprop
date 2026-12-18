# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The material manifest on record, and resume refused when it moves.

Each record is a capillary's metadata built without propagating; a file holds one
plane, which is all a resume check reads.
"""

import json
import re
from typing import Any

import numpy as np
import pytest
from optmat.gas.raman_response import raman_response

from solprop.boundaries import absorber
from solprop.constants import ROOM_TEMPERATURE
from solprop.driver import Simulation
from solprop.driver.scan import Scan
from solprop.exceptions import OutputError
from solprop.grid import FieldGrid
from solprop.output import HDF5Output, MemoryOutput, open_file
from solprop.output.hdf5 import check_cache, read_resume_state
from solprop.output.metadata import SCHEMA_VERSION, RunMetadata
from solprop.output.records import SavedPlane
from solprop.output.scan import PointResult, ScanWriter
from solprop.physdata import _optmat
from solprop.physdata.selection import MaterialSelection

pytestmark = pytest.mark.filterwarnings(
    "ignore::solprop.exceptions.MaterialRangeWarning"
)

LENGTH = 4e-4


SELECTION = MaterialSelection()


def metadata(materials: MaterialSelection | None = SELECTION) -> Any:
    """The record of a short argon capillary under a selection, or of today's."""
    grid = FieldGrid.from_limits(LENGTH, 800e-9, (300e-9, 3e-6), 100e-15)
    return Simulation.from_capillary(
        50e-6,
        LENGTH,
        "Ar",
        1.0,
        wavelength=800e-9,
        grid=grid,
        absorber=absorber(grid, boundary_length=1.0),
        fwhm=30e-15,
        energy=1e-6,
        plasma=False,
        n_r=8,
        n_save=2,
        backend="numpy_ref",
        materials=materials,
        noise=None,
    ).metadata()


def written(path, record):
    """Write one plane of a run's record into an HDF5 file at `path`."""
    handler = HDF5Output(path)
    handler.open(record)
    handler.save(SavedPlane(z=0.0, field=np.ones((1, 1, record.grid.n_omega), complex)))
    handler.close()
    return path


@pytest.fixture(scope="module")
def selected():
    return metadata()


def test_the_current_schema_carries_the_manifest_through_memory_and_json(selected):
    assert selected.schema_version == SCHEMA_VERSION
    memory = MemoryOutput()
    memory.open(selected)
    stored: Any = memory.metadata
    assert stored.materials == selected.materials
    back = RunMetadata.from_json(selected.to_json())
    assert back.materials == selected.materials
    assert back.configuration_hash() == selected.configuration_hash()
    document = json.loads(selected.to_json())
    # The file keeps the measurements beside the hashed part.
    assert document["materials"]["dilute_scaling"]
    assert "dilute_scaling" not in selected.hashed()["materials"]


def test_the_manifest_round_trips_through_hdf5_and_resumes(tmp_path, selected):
    path = written(tmp_path / "run.h5", selected)
    stored: Any = open_file(path).metadata
    assert stored.materials == selected.materials
    assert read_resume_state(path).metadata.materials == selected.materials
    assert check_cache(path, selected)
    # An identical manifest rebuilt in the same process resumes too.
    assert check_cache(path, metadata())


def test_the_printed_record_names_optmat_and_its_models(selected):
    block = str(selected)
    assert "materials:" in block and "optmat " in block and "fit/Ar" in block


@pytest.mark.parametrize(
    ("materials", "entry"),
    [
        (
            MaterialSelection(electronic="carrier-kerr"),
            "materials.policies.electronic",
        ),
        (MaterialSelection(carrier_wavelength=800e-9), "materials.policies.carrier"),
    ],
    ids=["electronic", "carrier"],
)
def test_a_changed_policy_refuses_resume(tmp_path, selected, materials, entry):
    path = written(tmp_path / "run.h5", selected)
    with pytest.raises(OutputError, match=re.escape(entry)):
        check_cache(path, metadata(materials))


def test_a_changed_optmat_version_alone_refuses_by_name(
    tmp_path, selected, monkeypatch
):
    # Another optmat release is another version of the run (ADR-066), even if it moved
    # no number.
    path = written(tmp_path / "run.h5", selected)
    monkeypatch.setattr(_optmat, "optmat_version", lambda: "0.1.2")
    changed = metadata()
    assert changed.configuration_hash() != selected.configuration_hash()
    with pytest.raises(OutputError, match=r"materials\.optmat_version"):
        check_cache(path, changed)


def test_a_malformed_stored_manifest_is_refused_on_reading(selected):
    document = json.loads(selected.to_json())
    record = next(iter(document["materials"]["records"].values()))
    del record["kind"]
    with pytest.raises(OutputError, match="missing or malformed"):
        RunMetadata.from_json(json.dumps(document))


def test_a_scan_conflict_without_a_record_keeps_the_workers_reason(tmp_path):
    writer = ScanWriter(tmp_path / "scan.h5", Scan("x", energy=[1.0]), {})
    with pytest.raises(OutputError, match=r"^point 0 differs$"):
        writer.commit(PointResult(0, "conflict", error="point 0 differs"))
    writer.close(consolidate=False)


def run_metadata(gas: str, materials: MaterialSelection, **changes: Any) -> Any:
    """The record of a short capillary of `gas` under `materials`."""
    options: dict[str, Any] = {"plasma": False} | changes
    grid = FieldGrid.from_limits(LENGTH, 800e-9, (300e-9, 3e-6), 100e-15)
    return Simulation.from_capillary(
        50e-6,
        LENGTH,
        gas,
        1.0,
        wavelength=800e-9,
        grid=grid,
        absorber=absorber(grid, boundary_length=1.0),
        fwhm=30e-15,
        energy=1e-6,
        n_r=8,
        n_save=2,
        backend="numpy_ref",
        materials=materials,
        **{"noise": None, **options},
    ).metadata()


@pytest.mark.parametrize(
    ("gas", "run", "changed"),
    [
        ("Ar", {"plasma": True}, MaterialSelection(ionisation="ppt_ilkov")),
        (
            "N2",
            {"raman": True},
            MaterialSelection(
                raman=raman_response(
                    "N2", ROOM_TEMPERATURE, wavelength=800e-9
                ).with_parameters(width_scale=0.8)
            ),
        ),
    ],
    ids=["ionisation", "raman"],
)
def test_a_changed_raman_or_ionisation_choice_refuses_resume(
    tmp_path, gas, run, changed
):
    # SEP 3, Q6: since Phases 1c and 1d resolve them, the selection's `raman` and
    # `ionisation` reach the key through the records and policies they resolve to.
    base = run_metadata(gas, SELECTION, **run)
    other = run_metadata(gas, changed, **run)
    assert other.configuration_hash() != base.configuration_hash()
    path = written(tmp_path / "run.h5", base)
    with pytest.raises(OutputError, match=r"materials\."):
        check_cache(path, other)
    assert check_cache(path, run_metadata(gas, SELECTION, **run))


def test_a_choice_the_run_does_not_use_does_not_refuse_resume(tmp_path):
    # Keyed by what it resolves to, a choice that resolves nothing in a run is not a
    # different run: argon without plasma takes no rate.
    base = run_metadata("Ar", SELECTION)
    other = run_metadata("Ar", MaterialSelection(ionisation="ppt_ilkov"))
    assert other.configuration_hash() == base.configuration_hash()
    assert check_cache(written(tmp_path / "run.h5", base), other)


def test_a_stored_record_without_a_required_entry_is_refused(selected):
    # A field with no default is refused by name, never read as an absent value.
    document = json.loads(selected.to_json())
    del document["simulation_kind"]
    with pytest.raises(
        OutputError,
        match=r"^stored metadata is missing or malformed: 'simulation_kind'$",
    ):
        RunMetadata.from_json(json.dumps(document))


def test_a_stored_stepper_without_its_tableau_is_refused(selected):
    document = json.loads(selected.to_json())
    del document["stepper"]["tableau"]
    with pytest.raises(OutputError, match=r"^stored metadata lacks stepper\.tableau$"):
        RunMetadata.from_json(json.dumps(document))


def test_a_stored_stepper_without_an_optional_entry_is_refused(selected):
    # Every field is recorded at its default too, so an absent one is a damaged record.
    document = json.loads(selected.to_json())
    del document["stepper"]["method"]
    with pytest.raises(OutputError, match=r"^stored metadata lacks stepper\.method$"):
        RunMetadata.from_json(json.dumps(document))
