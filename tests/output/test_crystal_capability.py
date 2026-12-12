# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal capability of the accessor gate (SEP 8 sections 5.6 and 6.5).

A crystal run's mode axis holds equal-flux branch amplitudes in V/m per transverse
column: its statistics are the crystal route's own list, and no reader of modal or
spatial columns reads its file.
"""

import dataclasses

import pytest

from solprop.output import capability
from solprop.output.capability import (
    ACCESSOR_WHITELIST,
    CAPABILITIES,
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
from solprop.stats.catalogue import CRYSTAL_STATISTICS

# Written from the tree before the crystal capability: no existing basis admits a
# name more or less than it did.
_GENERAL_MODAL = frozenset(
    {
        "analytic_flux",
        "channel_labels",
        "coordinate_intensity",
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
    return dataclasses.replace(_example_metadata(), simulation_kind="crystal")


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
