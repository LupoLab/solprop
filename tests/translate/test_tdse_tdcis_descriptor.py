# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Carry argon TDCIS across the seam: its descriptor, gate and material check."""

import dataclasses
import hashlib
import json
import warnings

import numpy as np
import pytest
from tests.hacc_cases import argon_response, hacc_response, tiny_argon_basis

from solprop.capabilities import RULES
from solprop.constants import EPS0, C
from solprop.driver import Simulation
from solprop.exceptions import MaterialRangeWarning, TranslationError
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import TDSEConsistency, TDSEDriveBand, TDSEExecution
from solprop.output.serialisation import serialise
from solprop.physdata import species
from solprop.stats import StatsSpec
from solprop.translate.routes import tdse_descriptor
from solprop.translate.tdse import (
    DESCRIPTOR_SCHEMA,
    TDSEDescriptor,
    drive_band_weight,
)

_GRID = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 1600e-9), 10e-15)

# The model's share of optmat's cubic coefficient measured for the argon presets at
# 800 nm; here it is only a declared number.
_RATIO = 0.4685
_COMPLEMENT = {"kerr_model": "optmat_complement", "cubic_ratio": _RATIO}


def _descriptor(**changes):
    return TDSEDescriptor.from_response(argon_response(**changes), _GRID)


@pytest.mark.parametrize(
    ("kerr_model", "window", "order", "gated"),
    [
        ("optmat_cubic", "window", 3, True),
        ("optmat_cubic", None, 3, False),
        ("tdse_native", "window", 1, True),
        ("tdse_native", None, 1, True),
        ("optmat_complement", "window", 1, True),
        ("optmat_complement", None, 1, True),
    ],
)
def test_the_descriptor_records_the_model_and_gates_a_windowed_remainder(
    kerr_model, window, order, gated
):
    changes = {"kerr_model": kerr_model}
    if kerr_model == "optmat_complement":
        changes["cubic_ratio"] = _RATIO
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
    # The native remainder is the one whose provider order is one.
    assert descriptor.native_remainder is (order == 1)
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
    # The complement compiles the share of optmat's coefficient the model lacks,
    # as the same real cubic: one multiplication by 1 - r before the compiler's own.
    declared = argon_response(**_COMPLEMENT, atomic_window="auto")
    complement = _simulation(tdse=declared).translate()
    descriptor = tdse_descriptor(complement.route)
    assert descriptor is not None and descriptor.kerr_model == "optmat_complement"
    assert descriptor.gated and descriptor.shadow_order == 1
    share = complement.responses.kerr_coefficients
    assert share is not None and share.cubic_form == "real"
    assert not share.analytic_signal
    assert share.coefficient == EPS0 * ((1.0 - _RATIO) * expected)
    assert 0.0 < share.coefficient < cubic.coefficient
    # A complement problem without its compiled cubic is refused, as the cubic
    # replacement's is.
    bare = dataclasses.replace(
        complement,
        responses=dataclasses.replace(complement.responses, kerr_coefficients=None),
    )
    with pytest.raises(
        TranslationError, match="TDSE optmat_complement requires its real full cubic"
    ):
        bare.validate()


def test_the_fill_must_be_the_targets_gas():
    with pytest.raises(TranslationError, match="optmat argon material") as refused:
        _simulation("He").translate()
    assert refused.value.rule == "tdse-helium"
    assert "argon alone" in RULES["tdse-helium"].reason
    with pytest.raises(TranslationError, match="optmat helium material"):
        _simulation("Ar", tdse=hacc_response()).translate()


def test_a_drive_band_enters_the_record_and_its_absence_leaves_none():
    plain_descriptor = _descriptor()
    assert (
        "drive_band" not in json.loads(plain_descriptor.configuration_json)["response"]
    )
    band = TDSEDriveBand(600e-9, 500e-9)
    descriptor = _descriptor(drive_band=band)
    record = json.loads(descriptor.configuration_json)["response"]
    assert record["drive_band"] == {
        "pass_wavelength": 600e-9,
        "stop_wavelength": 500e-9,
    }
    assert descriptor.response.drive_band == band
    assert descriptor.response == argon_response(drive_band=band)
    # The band is science: it changes the identity, and so does each wavelength.
    identities = {
        plain_descriptor.identity,
        descriptor.identity,
        _descriptor(drive_band=TDSEDriveBand(600e-9, 450e-9)).identity,
        _descriptor(drive_band=TDSEDriveBand(650e-9, 500e-9)).identity,
    }
    assert len(identities) == 4
    # The band is a low-pass above the driving field.
    for wavelength in (800e-9, 900e-9):
        with pytest.raises(TranslationError, match="shorter than the grid's reference"):
            _descriptor(drive_band=TDSEDriveBand(wavelength, 500e-9))

    def rebuilt(change):
        record = json.loads(descriptor.configuration_json)
        change(record["response"])
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"))
        return dataclasses.replace(
            descriptor,
            configuration_json=encoded,
            identity=hashlib.sha256(encoded.encode()).hexdigest(),
        )

    # A rebuilt descriptor is held to the same rule, and an unset band is absent,
    # never null: one response has one identity.
    with pytest.raises(TranslationError, match="shorter than the grid's reference"):
        rebuilt(lambda response: response["drive_band"].update(pass_wavelength=9e-7))
    with pytest.raises(TranslationError, match="only when it is set"):
        rebuilt(lambda response: response.update(drive_band=None))
    same = rebuilt(lambda response: None)
    assert same.identity == descriptor.identity and same.response.drive_band == band


# The identities and response-record digests of three argon descriptors on ``_GRID``
# as they were before ``cubic_ratio`` existed. The ratio is recorded at its default,
# so today's differ (``_WITH_THE_RATIO``); a descriptor read from an older file lacks
# the key and keeps the identity it was written with.
_BEFORE_THE_RATIO = {
    "cubic": (
        "6cd3862f19a513e5f4eee8427521b1c93e6da89471acd24932449e9e8e2b9376",
        "ebe392e97f9f4b66faed83c95d825bba334d2cc63acd5e4fbfe8021874d67786",
    ),
    "native": (
        "7c25b3690bd0f55fde7462d2a4455f7711547b9b87e7f5436a135d9036da7c77",
        "dfb86646c29e2e129dab7cc0926c350ac918c18e97496d644f5e726e971187b7",
    ),
    "banded": (
        "061dbb97f90661d705350e144936ddf1026adccfebde6dfd0109c2e8ac4d971b",
        "f6827598a798c78ebbf777a1b4fe4767edd747d32d0571b38951232da4ac7270",
    ),
}


_WITH_THE_RATIO = {
    "cubic": (
        "b07c5b42ccfdd734e0eda07232cb5acba01559af435d371c5b32d7dc4c7b317a",
        "05a8a98936538757e9f6f85eff024b7c1e3b29bed859479093fdddbd772c816b",
    ),
    "native": (
        "9f97df8b65e08433fd6886a7d7bd6119e82171422d6a825077fbfbdb0e70aebb",
        "e64ff740b0e347ddcc28e460b321bd93a6bcd2957ffc6a1002009eea87f9b4e6",
    ),
    "banded": (
        "9a8b32e09d52df03885a27520a6859127107d623ab872e1714a0c5b1f99f2b65",
        "45261e26c08d9383bcca9a019e7742d6e115a289d2325f62dbdb0d0efc15383e",
    ),
}


@pytest.mark.parametrize("kind", sorted(_BEFORE_THE_RATIO))
def test_the_other_policies_record_an_unset_ratio_and_read_older_descriptors(kind):
    declared = {
        "cubic": argon_response(),
        "native": argon_response(kerr_model="tdse_native"),
        "banded": argon_response(drive_band=TDSEDriveBand(600e-9, 500e-9)),
    }[kind]
    descriptor = TDSEDescriptor.from_response(declared, _GRID)
    record = json.loads(descriptor.configuration_json)
    assert record["response"]["cubic_ratio"] is None
    identity, response_record = _WITH_THE_RATIO[kind]
    assert descriptor.identity == identity
    digest = hashlib.sha256(
        json.dumps(serialise(declared), sort_keys=True).encode()
    ).hexdigest()
    assert digest == response_record
    plain = serialise(declared)
    assert isinstance(plain, dict) and plain.pop("cubic_ratio") is None
    assert (
        hashlib.sha256(json.dumps(plain, sort_keys=True).encode()).hexdigest()
        == _BEFORE_THE_RATIO[kind][1]
    )
    # The same descriptor as an older file holds it, without the key: it is read
    # with the ratio unset, under the identity it had then. The two identities
    # differ, so a run does not resume across the version that added the field.
    del record["response"]["cubic_ratio"]
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":"))
    older = dataclasses.replace(
        descriptor,
        configuration_json=encoded,
        identity=hashlib.sha256(encoded.encode()).hexdigest(),
    )
    assert older.identity == _BEFORE_THE_RATIO[kind][0] != descriptor.identity
    assert older.response == descriptor.response
    assert older.response.cubic_ratio is None


def test_the_cubic_ratio_enters_the_record_and_the_identity():
    descriptor = _descriptor(**_COMPLEMENT)
    record = json.loads(descriptor.configuration_json)
    assert record["response"]["cubic_ratio"] == _RATIO
    assert record["response"]["kerr_model"] == "optmat_complement"
    assert (record["shadow_order"], record["outputs"]) == (1, "total_current")
    assert descriptor.response == argon_response(**_COMPLEMENT)
    assert descriptor.response.cubic_ratio == _RATIO
    assert TDSEDescriptor(**dataclasses.asdict(descriptor)) == descriptor
    # The ratio is science: it changes the identity, which is neither the native
    # control's nor the cubic replacement's, and a drive band changes it again.
    band = TDSEDriveBand(600e-9, 500e-9)
    identities = {
        descriptor.identity,
        _descriptor(kerr_model="optmat_complement", cubic_ratio=0.5).identity,
        _descriptor(**_COMPLEMENT, drive_band=band).identity,
        _descriptor(kerr_model="tdse_native").identity,
        _descriptor().identity,
    }
    assert len(identities) == 5
    banded = _descriptor(**_COMPLEMENT, drive_band=band)
    assert banded.response.drive_band == band and banded.gated

    def rebuilt(change, **fields):
        record = json.loads(descriptor.configuration_json)
        change(record)
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"))
        return dataclasses.replace(
            descriptor,
            configuration_json=encoded,
            identity=hashlib.sha256(encoded.encode()).hexdigest(),
            **fields,
        )

    same = rebuilt(lambda record: None)
    assert same.identity == descriptor.identity
    # A rebuilt descriptor is held to the declaration's rules: the complement has
    # a ratio, null or absent is refused; the ratio is a share below one; it belongs
    # to the complement alone; and the complement's provider order is one.
    with pytest.raises(TranslationError, match="optmat_complement requires"):
        rebuilt(lambda record: record["response"].update(cubic_ratio=None))
    with pytest.raises(TranslationError, match="cubic_ratio must be less than 1"):
        rebuilt(lambda record: record["response"].update(cubic_ratio=1.5))
    with pytest.raises(TranslationError, match="optmat_complement requires"):
        rebuilt(lambda record: record["response"].pop("cubic_ratio"))
    with pytest.raises(TranslationError, match="only for optmat_complement"):
        rebuilt(lambda record: record["response"].update(kerr_model="tdse_native"))
    with pytest.raises(TranslationError, match="order/output policy"):
        rebuilt(lambda record: record.update(shadow_order=3), shadow_order=3)
    with pytest.raises(TranslationError, match="order/output policy"):
        dataclasses.replace(descriptor, shadow_order=3)


def test_the_drive_band_weight_is_a_cos2_roll_off_in_frequency():
    band = TDSEDriveBand(600e-9, 500e-9)
    low, high = 2 * np.pi * C / 600e-9, 2 * np.pi * C / 500e-9
    omega = np.array([0.0, 0.5 * low, low, 0.5 * (low + high), high, 2 * high])
    weight = drive_band_weight(band, omega)
    # cos^2(pi/4) is one half to one unit in the last place.
    assert weight[:3].tolist() == [1.0, 1.0, 1.0]
    assert weight[3] == pytest.approx(0.5, rel=4e-16)
    assert weight[4:].tolist() == [0.0, 0.0]
    # The weight depends on the magnitude of the frequency alone and never rises.
    np.testing.assert_array_equal(drive_band_weight(band, -omega), weight)
    fine = drive_band_weight(band, np.linspace(0.0, 2 * high, 4001))
    assert np.all(np.diff(fine) <= 0.0) and np.all((fine >= 0.0) & (fine <= 1.0))
