# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Carry argon TDCIS across the seam: its descriptor, gate and material check."""

import dataclasses
import json
import warnings

import pytest
from tests.hacc_cases import argon_response, hacc_response, tiny_argon_basis

from solprop.capabilities import RULES
from solprop.constants import EPS0
from solprop.driver import Simulation
from solprop.exceptions import MaterialRangeWarning, TranslationError
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import TDSEConsistency, TDSEExecution
from solprop.physdata import species
from solprop.stats import StatsSpec
from solprop.translate.routes import tdse_descriptor
from solprop.translate.tdse import DESCRIPTOR_SCHEMA, TDSEDescriptor

_GRID = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 1600e-9), 10e-15)


def _descriptor(**changes):
    return TDSEDescriptor.from_response(argon_response(**changes), _GRID)


@pytest.mark.parametrize(
    ("kerr_model", "window", "order", "gated"),
    [
        ("optmat_cubic", "window", 3, True),
        ("optmat_cubic", None, 3, False),
        ("tdse_native", "window", 1, True),
        ("tdse_native", None, 1, True),
    ],
)
def test_the_descriptor_records_the_model_and_gates_a_windowed_remainder(
    kerr_model, window, order, gated
):
    changes = {"kerr_model": kerr_model}
    if window is None:
        changes["atomic_window"] = None
    descriptor = _descriptor(**changes)
    record = json.loads(descriptor.configuration_json)
    assert record["schema"] == DESCRIPTOR_SCHEMA
    assert record["response"]["model"] == "tdcis"
    assert record["response"]["target"] == "argon"
    assert record["response"]["basis"]["kind"] == "tdcis_argon"
    assert record["response"]["basis"]["thresholds"] == "experimental_holes"
    # The pinned coupled-channel setup, as for haCC.
    assert record["setup"]["restart"] == "every_evaluation"
    assert (descriptor.shadow_order, descriptor.outputs) == (order, "total_current")
    assert descriptor.model == "tdcis" and descriptor.whole_atom
    assert descriptor.gated is gated
    assert (descriptor.source_gate() is None) is (window is None)
    # The record rebuilds the declared response, its policy apart.
    assert descriptor.response == argon_response(**changes)
    assert descriptor.response.basis == tiny_argon_basis()
    # A consistency policy never enters the identity.
    other = _descriptor(**changes, consistency=TDSEConsistency(enforce=False))
    assert other.identity == descriptor.identity


def test_a_helium_descriptor_is_not_a_tdcis_one_and_keeps_its_kind():
    helium = TDSEDescriptor.from_response(hacc_response(), _GRID)
    record = json.loads(helium.configuration_json)
    assert record["response"]["basis"]["kind"] == "hacc_helium"
    assert helium.whole_atom and helium.model == "hacc"
    assert helium.identity != _descriptor(kerr_model="tdse_native").identity
    # A descriptor's scalar fields must follow its recorded policy.
    cubic = _descriptor()
    with pytest.raises(TranslationError, match="order/output policy"):
        dataclasses.replace(cubic, shadow_order=1)


def _simulation(gas="Ar", **changes):
    values = {
        "wavelength": 800e-9,
        "wavelength_limits": (400e-9, 1.6e-6),
        "trange": 40e-15,
        "fwhm": 6e-15,
        "energy": 1e-12,
        "modes": 1,
        "radial_rule": "field_scale",
        "n_r": 2,
        "noise": None,
        "dz_init": 2.0**-20,
        "dz_max": 2.0**-20,
        "stats": StatsSpec(names=("energy",)),
        "tdse": argon_response(atomic_window="auto"),
        "tdse_execution": TDSEExecution(max_atomic_calls=10),
    }
    values.update(changes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        return Simulation.from_capillary(256e-6, 6 * 2.0**-20, gas, 0.1, **values)


def test_an_argon_fill_is_admitted_with_optmat_argons_cubic():
    problem = _simulation().translate()
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None and descriptor.model == "tdcis"
    assert descriptor.gated and descriptor.kerr_model == "optmat_cubic"
    # The cubic replacement is optmat argon's own Kerr coefficient, compiled as the
    # one real cubic beside the atom.
    cubic = problem.responses.kerr_coefficients
    assert cubic is not None and cubic.cubic_form == "real"
    expected = species("Ar").kerr_coefficient(800e-9)
    assert expected is not None
    assert cubic.coefficient == EPS0 * expected
    # The native control compiles no cubic.
    control = argon_response(kerr_model="tdse_native", atomic_window="auto")
    native = _simulation(tdse=control).translate()
    assert native.responses.kerr_coefficients is None


def test_the_fill_must_be_the_targets_gas():
    with pytest.raises(TranslationError, match="optmat argon material") as refused:
        _simulation("He").translate()
    assert refused.value.rule == "tdse-helium"
    assert "argon alone" in RULES["tdse-helium"].reason
    with pytest.raises(TranslationError, match="optmat helium material"):
        _simulation("Ar", tdse=hacc_response()).translate()
