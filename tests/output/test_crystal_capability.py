# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal capability of the accessor gate (SEP 8 sections 5.6 and 6.5).

A crystal run's mode axis holds equal-flux branch amplitudes in V/m per transverse
column: its statistics are the crystal route's own list, and no reader of modal or
spatial columns reads its file.
"""

import dataclasses
import importlib
import re

import pytest

from backends.crystal_cases import make_crystal_problem
from driver.test_crystal_records import ODD_CARRIER, envelope_case, envelope_metadata
from solprop import processing
from solprop.backends.numpy_ref import statistics as reference_statistics
from solprop.capabilities import OPERATIONS
from solprop.capabilities import output as capabilities_output
from solprop.driver import Simulation
from solprop.exceptions import BackendError, DriverError, OutputError
from solprop.output import MemoryOutput, capability
from solprop.output.capability import (
    ACCESSOR_WHITELIST,
    CAPABILITIES,
    COLUMN_READINGS,
    CRYSTAL_READERS,
    Quantity,
    capability_of,
    compression_refusal,
    declared_capability,
    quantities,
    reading_refusal,
    refusal_for,
)
from solprop.output.metadata import _example_metadata
from solprop.processing._examples import example_crystal_output, example_output
from solprop.processing.crystal import crystal_statistic
from solprop.stats import StatsSpec
from solprop.stats.catalogue import CRYSTAL_ENVELOPE_REFUSED, CRYSTAL_STATISTICS

driver_run = importlib.import_module("solprop.driver.run")

# Written from the tree before the crystal capability, with main's edge_energy (SEP 55)
# as main at 369467e3 has it: no existing basis admits a name more or less than it did.
_GENERAL_MODAL = frozenset(
    {
        "analytic_flux",
        "channel_labels",
        "coordinate_intensity",
        "edge_energy",
        "electric_field",
        "fwhm_t",
        "fwhm_t_outer",
        "instantaneous_flux",
        "magnetic_field",
        "omega0",
        "physical_energy",
        "plane_nodes",
        "reconstructed_flux",
        "spectral_flux",
        "zdw",
    }
)


def _crystal_record():
    # The capability reads the kind; the crystal record a crystal run requires is
    # reduced to its own kind here.
    return dataclasses.replace(
        _example_metadata(), simulation_kind="crystal", crystal={"kind": "cartesian"}
    )


def test_existing_capabilities_unchanged():
    assert ACCESSOR_WHITELIST["modal"] is None
    assert ACCESSOR_WHITELIST["spatial"] is None
    assert ACCESSOR_WHITELIST["general_modal"] == _GENERAL_MODAL
    assert CAPABILITIES == ("modal", "general_modal", "spatial", "crystal")


def test_capability_crystal_whitelist():
    # SEP 8 section 6.5: the statistics whitelist is the crystal route's list.
    assert ACCESSOR_WHITELIST["crystal"] == CRYSTAL_STATISTICS
    assert refusal_for("crystal", ["energy"]) is None
    assert refusal_for("crystal", ["peak_intensity"]) is None
    # Admitted on the crystal route although the other non-general bases refuse them.
    assert refusal_for("crystal", ["spectral_flux", "analytic_flux"]) is None
    assert refusal_for("modal", ["spectral_flux"]) is not None
    refusal = refusal_for("crystal", ["energy", "reconstructed_flux"])
    assert refusal is not None
    assert refusal.startswith("reconstructed_flux is unavailable on the crystal route")
    # The route-level set: the plane wave's own refusals need the kind.
    assert refusal_for("crystal", ["fwhm_r", "beam_radius"]) is None


@pytest.mark.parametrize("reader", ["get_power", "energy", "peak_power", "plot_energy"])
def test_crystal_record_refuses_column_readers(reader):
    # SEP 8 section 5.6: the readers named energy and peak_power read columns as modes
    # in sqrt(W), although the statistics of those names are admitted.
    refusal = reading_refusal(_crystal_record(), reader, recorded=["energy"])
    assert refusal is not None
    assert refusal.startswith(f"{reader} reads modal or spatial columns")
    assert "solprop.processing.crystal" in refusal
    assert "V/m" in refusal


@pytest.mark.parametrize("reader", sorted(CRYSTAL_READERS))
def test_crystal_record_admits_its_own_readers(reader):
    assert reading_refusal(_crystal_record(), reader) is None


def test_crystal_readers_are_the_crystal_and_layout_readers():
    assert (
        frozenset(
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
        == CRYSTAL_READERS
    )
    # The statistics and the readers are separate sets.
    assert not CRYSTAL_READERS & CRYSTAL_STATISTICS


def test_capability_of_a_crystal_record():
    record = _crystal_record()
    assert capability_of(record) == "crystal"
    assert capability_of(_example_metadata()) == "modal"
    # A modal identity that names the general basis does not make a crystal general.
    general = dataclasses.replace(record, modal={"basis": "general_modal"})
    assert capability_of(general) == "crystal"


def test_declared_capability_crystal_wins():
    for general_modal in (False, True):
        for spatial in (False, True):
            assert (
                declared_capability(
                    general_modal=general_modal, spatial=spatial, crystal=True
                )
                == "crystal"
            )
    assert declared_capability(general_modal=False, spatial=True) == "spatial"
    assert declared_capability(general_modal=False, spatial=False) == "modal"


def test_crystal_quantities_and_compression():
    assert quantities(_crystal_record(), "crystal") == {
        "field": Quantity("coordinate", "V/m")
    }
    refusal = compression_refusal("crystal")
    assert refusal is not None
    assert "crystal output" in refusal


def test_the_capability_module_exports_the_crystal_readers():
    assert "CRYSTAL_READERS" in capability.__all__


@pytest.fixture(scope="module")
def modal_problem():
    simulation = Simulation.from_gnlse(
        0.11,
        0.01,
        [0.0, 0.0, -1.183e-26],
        wavelength=835e-9,
        wavelength_limits=(500e-9, 2e-6),
        trange=1e-12,
        width=100e-15,
        peak_power=9.8,
        shape="sech",
    )
    return simulation.translate()


def test_the_backend_door_refuses_a_crystal_statistic_off_the_route(modal_problem):
    # The direct door says the true reason, not a plasma or spatial one.
    for name in ("branch_energy", "mask_shares"):
        with pytest.raises(
            BackendError,
            match=re.escape(f"the {name!r} statistic requires the crystal route"),
        ):
            reference_statistics._refuse_inadmissible(
                modal_problem, StatsSpec(names=("energy", name))
            )
    reference_statistics._refuse_inadmissible(
        modal_problem, StatsSpec(names=("energy", "peak_power"))
    )


@pytest.mark.parametrize("name", ["fwhm_r", "beam_radius"])
def test_the_backend_door_refuses_radial_widths_on_the_plane_wave(name):
    # The door knows the kind: a plane wave has no transverse profile.
    problem, _ = make_crystal_problem("plane_wave")
    with pytest.raises(BackendError, match=rf"^{name} is unavailable on the plane"):
        reference_statistics._refuse_inadmissible(problem, StatsSpec(names=(name,)))
    line, _ = make_crystal_problem("line")
    reference_statistics._refuse_inadmissible(line, StatsSpec(names=(name,)))


def test_the_driver_gate_admits_general_names_on_a_crystal_problem():
    # spectral_flux and analytic_flux are refused on a modal or spatial declaration;
    # the crystal route admits them (SEP 8 section 6.5).
    problem, request = make_crystal_problem("line")
    spec = StatsSpec(names=("energy", "spectral_flux", "analytic_flux", "peak_power"))
    record = _crystal_record()
    driver_run._refuse_unrunnable(problem, request, spec, 0, 1, metadata=record)
    with pytest.raises(DriverError, match=r"^omega0 is unavailable on the crystal"):
        driver_run._refuse_unrunnable(
            problem,
            request,
            StatsSpec(names=("omega0",)),
            0,
            1,
            metadata=_crystal_record(),
        )


def test_the_output_statement_of_a_crystal_file():
    # SEP 8 section 5.6: the statement a front end shows says what the gates say. A
    # crystal file admits its statistics of the laboratory fields, refuses the
    # general modal accessors and compression, and every column reader refuses it;
    # its own readers are not among the refusals.
    statement = capabilities_output(example_crystal_output())
    assert statement.basis == "crystal"
    assert statement.simulation_kind == "crystal"
    assert set(statement.quantities) == {"field"}
    assert set(statement.refused) == {
        "physical_energy",
        "reconstructed_flux",
        "electric_field",
        "compression",
    }
    assert set(statement.refused_readers) == set(COLUMN_READINGS)
    assert not set(statement.refused_readers) & CRYSTAL_READERS
    for text in statement.refused_readers.values():
        assert "solprop.processing.crystal" in text
    # The readers it admits are stated whole: a reader outside them, listed among
    # the column readers or not, refuses the file. admits() answers for the
    # operations only: the energy operation is the statistic, admitted, while the
    # energy reader refuses; a reader's name is refused by name.
    assert statement.admitted_readers == CRYSTAL_READERS
    record = _crystal_record()
    for reader in ("get_field", "fluence_map", "energy", "species_ionisation"):
        assert reader not in CRYSTAL_READERS
        assert reading_refusal(record, reader) is not None
    # An operation named energy, peak_power or peak_intensity is the statistic, as on
    # a spatial file: admitted exactly where it is a crystal statistic (on every
    # kind), read with crystal_statistic, while the processing reader of that name
    # refuses the file.
    admitted = {name for name in OPERATIONS if statement.admits(name)}
    assert admitted == set(OPERATIONS) & set(CRYSTAL_STATISTICS)
    assert admitted == {"energy", "peak_power", "peak_intensity"}
    output = example_crystal_output()
    z, energy = crystal_statistic(output, "energy")
    assert energy.shape == z.shape
    with pytest.raises(OutputError, match=re.escape("solprop.processing.crystal")):
        processing.energy(output)
    for reader in ("get_field", "fluence_map", "species_ionisation"):
        with pytest.raises(
            DriverError, match=f"admits covers the operations.*{reader}"
        ):
            statement.admits(reader)
    modal = capabilities_output(example_output())
    assert modal.admitted_readers is None


def test_the_output_statement_of_an_envelope_crystal_file():
    # On an envelope grid the crystal route refuses its time-domain, real-space and
    # absorber statistics; the statement of the file says the same, from its grid
    # record's kind. A field grid's statement is unchanged.
    output = MemoryOutput()
    output.open(envelope_metadata(envelope_case(ODD_CARRIER)))
    metadata = output.metadata
    assert metadata is not None and metadata.grid.kind == "envelope"
    statement = capabilities_output(output)
    assert statement.basis == "crystal"
    admitted = {name for name in OPERATIONS if statement.admits(name)}
    # Premise: the operations include statistics the envelope grid refuses.
    refused_here = set(OPERATIONS) & CRYSTAL_ENVELOPE_REFUSED
    assert refused_here >= {"peak_power", "peak_intensity"}
    assert admitted == (set(OPERATIONS) & set(CRYSTAL_STATISTICS)) - refused_here
    assert admitted == {"energy"}
    assert "envelope" in statement.refused["peak_power"]
    field = capabilities_output(example_crystal_output())
    assert {name for name in OPERATIONS if field.admits(name)} == {
        "energy",
        "peak_power",
        "peak_intensity",
    }
    # The door itself: by default, and named, a field grid; an envelope grid
    # refuses.
    assert refusal_for("crystal", ["peak_power"]) is None
    assert refusal_for("crystal", ["peak_power"], grid_kind="field") is None
    assert refusal_for("crystal", ["peak_power"], grid_kind="envelope") is not None
    assert refusal_for("crystal", ["energy"], grid_kind="envelope") is None
