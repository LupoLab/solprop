# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Carry argon TDCIS across the seam: its descriptor, gate and material check."""

import dataclasses
import hashlib
import json
import math
import warnings

import numpy as np
import pytest
from tests.hacc_cases import argon_response, hacc_response, tiny_argon_basis

from solprop.capabilities import RULES
from solprop.constants import E_CHARGE, EPS0, HBAR, C
from solprop.driver import Simulation
from solprop.exceptions import (
    MaterialRangeWarning,
    TDSEConsistencyWarning,
    TranslationError,
)
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import (
    TDCIS_FIRST_LINE,
    TDCIS_LINE_MARGIN,
    TDSEConsistency,
    TDSEDriveBand,
    TDSEExecution,
)
from solprop.output.serialisation import serialise
from solprop.physdata import species
from solprop.stats import StatsSpec
from solprop.translate.routes import tdse_descriptor
from solprop.translate.tdse import (
    DESCRIPTOR_SCHEMA,
    TDSEDescriptor,
    band_rule_record,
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
    ("kerr_model", "window", "order"),
    [
        ("optmat_cubic", "window", 3),
        ("tdse_native", "window", 1),
        ("tdse_native", None, 1),
        ("optmat_complement", "window", 1),
        ("optmat_complement", None, 1),
    ],
)
def test_the_descriptor_records_the_model_and_gates_the_remainder(
    kerr_model, window, order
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
    # The cubic replacement always has a window, so every argon remainder is gated.
    assert descriptor.gated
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
    # The complement compiles optmat's whole coefficient as the same real cubic:
    # its ratio is not in the coefficient, and the source assembly takes the
    # model's share out of the atom's current.
    declared = argon_response(**_COMPLEMENT, atomic_window="auto")
    complement = _simulation(tdse=declared).translate()
    descriptor = tdse_descriptor(complement.route)
    assert descriptor is not None and descriptor.kerr_model == "optmat_complement"
    assert descriptor.gated and descriptor.shadow_order == 1
    share = complement.responses.kerr_coefficients
    assert share is not None and share.cubic_form == "real"
    assert not share.analytic_signal
    assert share.coefficient == cubic.coefficient
    assert descriptor.response.cubic_ratio == _RATIO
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
    assert refused.value.rule == "tdse-target-gas"
    assert "argon alone" in RULES["tdse-target-gas"].reason
    with pytest.raises(TranslationError, match="optmat helium material"):
        _simulation("Ar", tdse=hacc_response()).translate()


def test_a_drive_band_enters_the_record_and_its_absence_is_recorded_as_null():
    plain_descriptor = _descriptor()
    plain_record = json.loads(plain_descriptor.configuration_json)["response"]
    assert plain_record["drive_band"] is None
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

    # A rebuilt descriptor is held to the same rule. One with a null band is another
    # response with another identity; one without the key is refused.
    with pytest.raises(TranslationError, match="shorter than the grid's reference"):
        rebuilt(lambda response: response["drive_band"].update(pass_wavelength=9e-7))
    with pytest.raises(TranslationError, match="cubic_ratio and drive_band"):
        rebuilt(lambda response: response.pop("drive_band"))
    unset = rebuilt(lambda response: response.update(drive_band=None))
    assert unset.response.drive_band is None
    assert unset.identity != descriptor.identity
    same = rebuilt(lambda response: None)
    assert same.identity == descriptor.identity and same.response.drive_band == band


# The identities and response-record digests of three argon descriptors on ``_GRID``,
# so that a change to either layout is a deliberate one. ``cubic_ratio`` and
# ``drive_band`` are recorded at their defaults.
_PINNED = {
    "cubic": (
        "8acc98d63962706f3dd0817b891493471f4d2a9aa97d64dc1ab7a19220e2fba2",
        "db82f4870604232d38541a73a2b51bbc302303b6d58ec9f28cacb9e70b090f59",
    ),
    "native": (
        "81308bb86ec881de974bf5d5550c09e8c54d86740e7872b99cbba397959cf319",
        "baa3533c15abbb496fa21e1d56c8956f117137065084c5ca210737156f760a1a",
    ),
    "banded": (
        "43ae0ede501f3184e3418d99bb1e9fa2990a30c091257a991ffbb35bc2af3310",
        "88978942a6275985306b324bdf18670ee9cd6955773a03b9b16608cb94f8dad4",
    ),
}


@pytest.mark.parametrize("kind", sorted(_PINNED))
def test_the_other_policies_record_an_unset_ratio_under_pinned_identities(kind):
    declared = {
        "cubic": argon_response(),
        "native": argon_response(kerr_model="tdse_native"),
        "banded": argon_response(drive_band=TDSEDriveBand(600e-9, 500e-9)),
    }[kind]
    descriptor = TDSEDescriptor.from_response(declared, _GRID)
    record = json.loads(descriptor.configuration_json)
    assert record["response"]["cubic_ratio"] is None
    assert (record["response"]["drive_band"] is None) == (kind != "banded")
    identity, response_record = _PINNED[kind]
    assert descriptor.identity == identity
    digest = hashlib.sha256(
        json.dumps(serialise(declared), sort_keys=True).encode()
    ).hexdigest()
    assert digest == response_record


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
    # a ratio, and null is refused; a record without the key is refused whatever
    # the policy; the ratio is a share below one; it belongs to the complement
    # alone; and the complement's provider order is one.
    with pytest.raises(TranslationError, match="optmat_complement requires"):
        rebuilt(lambda record: record["response"].update(cubic_ratio=None))
    with pytest.raises(TranslationError, match="cubic_ratio must be less than 1"):
        rebuilt(lambda record: record["response"].update(cubic_ratio=1.5))
    with pytest.raises(TranslationError, match="cubic_ratio and drive_band"):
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


def _reaching(short):
    """A grid whose short-wavelength limit is ``short``: its window ends 10% above."""
    return FieldGrid.from_limits(1e-3, 800e-9, (short, 1600e-9), 10e-15)


def test_the_first_line_of_the_model_is_tabulated_by_thresholds_option():
    assert set(TDCIS_FIRST_LINE) == {"experimental_holes", "hf"}
    assert TDCIS_FIRST_LINE["experimental_holes"] == 11.94 * E_CHARGE
    assert TDCIS_FIRST_LINE["hf"] == 12.21 * E_CHARGE
    assert TDCIS_LINE_MARGIN == E_CHARGE
    basis = tiny_argon_basis()
    assert basis.first_line == TDCIS_FIRST_LINE["experimental_holes"]
    hartree_fock = dataclasses.replace(basis, thresholds="hf")
    assert hartree_fock.first_line == TDCIS_FIRST_LINE["hf"]


@pytest.mark.parametrize(
    "policy", [{}, {"kerr_model": "tdse_native"}, _COMPLEMENT], ids=str
)
def test_a_window_foot_within_the_margin_of_the_line_is_refused(policy):
    response = argon_response(**policy)
    # 125 nm: the window ends at 10.91 eV, below 11.94 - 1 eV. 120 nm: at 11.37 eV.
    TDSEDescriptor.from_response(response, _reaching(125e-9))
    with pytest.raises(TranslationError) as refusal:
        TDSEDescriptor.from_response(response, _reaching(120e-9))
    message = str(refusal.value)
    assert "up to 11.37 eV (the foot of the frequency window)" in message
    assert "not 1 eV or more below the model's first line at 11.94 eV" in message
    assert "stop_wavelength is 113.4 nm or longer" in message
    assert "TDSEDriveBand(1.235e-07, 1.134e-07)" in message
    assert "TDSEConsistency(band_rule=False)" in message


@pytest.mark.parametrize("policy", [{}, _COMPLEMENT], ids=str)
def test_a_drive_band_is_held_to_the_rule_at_its_stop(policy):
    # The band the refusal names keeps the rule on a grid that holds the line, and
    # so does the band of the runs.
    for band in (TDSEDriveBand(1.235e-07, 1.134e-07), TDSEDriveBand(137e-9, 124.5e-9)):
        response = argon_response(drive_band=band, **policy)
        TDSEDescriptor.from_response(response, _reaching(100e-9))
    # 113.3 nm is 10.943 eV, three thousandths of an electronvolt inside the margin,
    # on a grid that holds it.
    close = argon_response(drive_band=TDSEDriveBand(137e-9, 113.3e-9), **policy)
    with pytest.raises(
        TranslationError, match=r"up to 10\.94 eV \(the stop of the drive band\)"
    ):
        TDSEDescriptor.from_response(close, _reaching(100e-9))
    # On the 400 nm grid the window ends at 3.41 eV and the atom receives nothing
    # at the band's stop: the grid sets the reach and the rule is kept. So it is
    # with a band whose stop is above a 150 nm grid's window (9.09 eV).
    TDSEDescriptor.from_response(close, _GRID)
    record = band_rule_record(close, _GRID.omega_max_window)
    assert record is not None and record["reach_of"] == "frequency_window"
    assert record["kept"] is True
    generous = argon_response(drive_band=TDSEDriveBand(125e-9, 110e-9), **policy)
    TDSEDescriptor.from_response(generous, _reaching(150e-9))
    # A band whose stop is above the line on a grid that reaches it: the message
    # does not say "within" of a line the drive is beyond.
    with pytest.raises(TranslationError) as beyond:
        TDSEDescriptor.from_response(
            argon_response(drive_band=TDSEDriveBand(110e-9, 95e-9), **policy),
            _reaching(90e-9),
        )
    assert (
        "up to 13.05 eV (the stop of the drive band), which is not 1 eV or more"
        in str(beyond.value)
    )


def test_the_band_rule_is_overridden_with_a_warning_and_changes_no_identity():
    kept = TDSEDescriptor.from_response(argon_response(), _reaching(125e-9))
    study = argon_response(consistency=TDSEConsistency(band_rule=False))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        same = TDSEDescriptor.from_response(study, _reaching(125e-9))
    assert same.identity == kept.identity
    with pytest.warns(
        TDSEConsistencyWarning, match="admitted because band_rule is False"
    ) as caught:
        TDSEDescriptor.from_response(study, _reaching(120e-9))
    assert "first line at 11.94 eV" in str(caught[0].message)


def test_the_band_rule_uses_the_line_of_the_thresholds_option():
    hartree_fock = dataclasses.replace(tiny_argon_basis(), thresholds="hf")
    response = argon_response(hartree_fock)
    line = TDCIS_FIRST_LINE["hf"] / E_CHARGE
    with pytest.raises(TranslationError, match=f"first line at {line:.2f} eV"):
        TDSEDescriptor.from_response(response, _reaching(110e-9))


def test_the_band_rule_is_argons_alone():
    TDSEDescriptor.from_response(hacc_response(), _reaching(100e-9))
    assert band_rule_record(hacc_response(), _reaching(100e-9).omega_max_window) is None


def test_the_band_rule_s_record_gives_both_energies_and_the_outcome():
    line, margin = TDCIS_FIRST_LINE["experimental_holes"], TDCIS_LINE_MARGIN
    # Without a band the atom is driven to the top of the frequency window, 1.1
    # times the grid's highest frequency: 10.91 eV for 125 nm, 11.37 eV for 120 nm.
    for short, kept in ((125e-9, True), (120e-9, False)):
        grid = _reaching(short)
        record = band_rule_record(argon_response(), grid.omega_max_window)
        assert record is not None
        assert record == {
            "first_line": line,
            "margin": margin,
            "drive_reach": HBAR * grid.omega_max_window,
            "reach_of": "frequency_window",
            "kept": kept,
        }
        assert record["drive_reach"] == pytest.approx(
            1.1 * 2 * math.pi * HBAR * C / short, rel=1e-12
        )
    # With a band the grid no longer matters: the reach is the band's stop.
    band = TDSEDriveBand(137e-9, 124.5e-9)
    banded = band_rule_record(
        argon_response(drive_band=band), _reaching(100e-9).omega_max_window
    )
    assert banded is not None
    assert banded["reach_of"] == "drive_band" and banded["kept"] is True
    assert banded["drive_reach"] == 2 * math.pi * HBAR * C / 124.5e-9
    # The override does not enter the record: a rule not kept says it was used.
    study = argon_response(consistency=TDSEConsistency(band_rule=False))
    assert band_rule_record(study, _reaching(120e-9).omega_max_window) == (
        band_rule_record(argon_response(), _reaching(120e-9).omega_max_window)
    )
