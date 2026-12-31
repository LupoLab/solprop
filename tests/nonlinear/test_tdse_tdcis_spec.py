# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Declare argon TDCIS: the basis record and the response rules that admit it."""

import dataclasses

import pytest
from tests.hacc_cases import (
    A0,
    argon_preset_basis,
    argon_response,
    calibration,
    hacc_response,
    tiny_argon_basis,
    tiny_basis,
)

from solprop import sol
from solprop.constants import AU_TIME
from solprop.exceptions import MaterialError
from solprop.nonlinear import tdse
from solprop.nonlinear.tdse import (
    TDCISBasis,
    TDSEAtomicWindow,
    TDSEConsistency,
    TDSEDriveBand,
)
from solprop.output.serialisation import serialise


def test_the_basis_is_a_custom_unqualified_record_with_its_own_identity():
    basis = tiny_argon_basis()
    assert sol.TDCISBasis is TDCISBasis
    assert basis.label == "argon TDCIS (custom)"
    assert basis.qualified is False and basis.preset is None
    # Integers given for real fields are stored as floats, as for a haCC basis.
    whole = tiny_argon_basis(scaling_angle=1, cut_energy=2, max_step_au=1)
    assert [type(whole.scaling_angle), type(whole.cut_energy)] == [float, float]
    assert type(whole.max_step_au) is float
    # Every field enters the identity, and the kind tag keeps it apart from haCC's.
    others = {
        basis.identity,
        tiny_argon_basis(thresholds="hf").identity,
        tiny_argon_basis(angular_order=3).identity,
        tiny_argon_basis(gauge_radius=None).identity,
        tiny_argon_basis(source="another reason").identity,
        tiny_basis().identity,
    }
    assert len(others) == 6
    assert tiny_argon_basis().identity == basis.identity


def test_the_provider_preset_is_named_and_stays_unqualified():
    basis = argon_preset_basis()
    assert (basis.label, basis.qualified) == ("argon TDCIS", False)
    # The argon preset has no variant, so neither has a record.
    assert not hasattr(basis, "variant")
    # The identity is a field: a custom copy of the preset's numbers is another basis.
    custom = dataclasses.replace(basis, preset=None)
    assert custom.identity != basis.identity
    assert custom.label == "argon TDCIS (custom)"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"thresholds": "koopmans"}, "thresholds must be"),
        ({"radial_orders": (6,) * 5}, "radial"),
        ({"angular_order": 0}, "angular_order"),
        ({"angular_order": 121}, "angular_order must be <= 120"),
        ({"scaling_radius": 11 * A0}, "scaling_radius must exactly equal"),
        ({"scaling_angle": 2.0}, "angle < pi/2"),
        ({"gauge_radius": 12 * A0}, "strictly inside scaling_radius"),
        ({"gauge_radius": 3 * A0}, "gauge_radius must be a radial edge"),
        ({"cut_energy": 0.0}, "cut_energy"),
        ({"max_step_au": -1.0}, "max_step_au"),
        ({"source": " "}, "basis source"),
        ({"preset": "tdcis-argon-v0-0123456789abcdef"}, "provider identity"),
        # The removed fast variant's identity is no longer one.
        ({"preset": "tdcis-argon-fast-v1-6743d5c46f54b2f6"}, "provider identity"),
        ({"preset": "hacc-helium-1-v1-28f0eae146b1d665"}, "provider identity"),
        ({"preset": 7}, "provider identity"),
        (
            {"preset": "tdcis-argon-v1-0123456789abcdef", "gauge_radius": None},
            "requires a gauge radius",
        ),
    ],
)
def test_the_basis_refuses_an_invalid_field(changes, message):
    # Revalidate in place, as persisted data would be: the test session's annotation
    # checker would otherwise refuse a mistyped value before the record's own rules.
    record = tiny_argon_basis()
    for name, value in changes.items():
        object.__setattr__(record, name, value)
    with pytest.raises(MaterialError, match=message):
        record.__post_init__()


def test_the_response_admits_the_cubic_replacement_and_the_native_control():
    cubic = argon_response()
    assert cubic.whole_atom and cubic.model == "tdcis" and cubic.target == "argon"
    assert cubic.kerr_model == "optmat_cubic"
    # The window is admitted with the cubic replacement: its remainder is gated.
    assert cubic.atomic_window == TDSEAtomicWindow(8e-15, 1e-15, "none")
    assert argon_response(atomic_window="auto").atomic_window == TDSEAtomicWindow(
        continuation="escaped_electrons"
    )
    # It is required with it: without one the remainder would be ungated.
    with pytest.raises(MaterialError, match="requires an atomic window"):
        argon_response(atomic_window=None)
    native = argon_response(kerr_model="tdse_native")
    assert native.kerr_model == "tdse_native"
    whole = argon_response(kerr_model="tdse_native", atomic_window=None)
    assert whole.atomic_window is None
    # The closure's sphere needs two elements inside it: a gauge radius at the third
    # edge has none, which the cubic replacement refuses and the control admits.
    inner = tiny_argon_basis(gauge_radius=1.0 * A0)
    with pytest.raises(MaterialError, match="the fourth radial edge or beyond"):
        argon_response(inner)
    assert argon_response(inner, kerr_model="tdse_native").basis == inner
    outer = tiny_argon_basis(gauge_radius=2.0 * A0)
    assert argon_response(outer).basis == outer
    # The consistency policy is admitted, as for haCC.
    policy = TDSEConsistency(warn=0.2)
    assert argon_response(consistency=policy).consistency == policy
    # The velocity-gauge control has no closure, so it is native only.
    velocity = tiny_argon_basis(gauge_radius=None)
    with pytest.raises(
        MaterialError, match="has no escaped-electron closure; use a mixed"
    ):
        argon_response(velocity)
    assert argon_response(velocity, kerr_model="tdse_native").basis == velocity
    # Helium and SAE are not coupled-channel argon.
    assert hacc_response().whole_atom
    targets = {name: tdse._TARGETS[name] for name in ("sae", "hacc", "tdcis")}
    assert targets == {"sae": ("helium",), "hacc": ("helium",), "tdcis": ("argon",)}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"kerr_model": "tdse_shadow", "cubic_scale": 1.0}, "TDCIS refuses"),
        ({"remainder_scale": 2.0}, "TDCIS requires remainder_scale == 1.0"),
        ({"max_atomic_step": 0.04 * AU_TIME}, "TDCIS max_atomic_step"),
        ({"target": "helium"}, "model='tdcis' requires target='argon'"),
        ({"model": "hacc"}, "model='hacc' requires target='helium'"),
        ({"cubic_scale": 1.0}, "cubic_scale is available only for tdse_shadow"),
        ({"cubic_ratio": 0.5}, "cubic_ratio is available only for optmat_complement"),
        (
            {"kerr_model": "tdse_native", "cubic_ratio": 0.5},
            "cubic_ratio is available only for optmat_complement",
        ),
        ({"kerr_model": "optmat_complement"}, "optmat_complement requires cubic_ratio"),
        (
            {"kerr_model": "optmat_complement", "cubic_ratio": 0.5, "cubic_scale": 1.0},
            "cubic_scale is available only for tdse_shadow",
        ),
    ],
)
def test_the_response_refuses_what_tdcis_does_not_admit(changes, message):
    record = argon_response()
    for name, value in changes.items():
        object.__setattr__(record, name, value)
    with pytest.raises(MaterialError, match=message):
        record.__post_init__()


def test_each_model_requires_its_own_basis_and_target():
    argon, helium = tiny_argon_basis(), tiny_basis()
    with pytest.raises(MaterialError, match="requires a TDCISBasis, not a HaccBasis"):
        argon_response(basis=helium, calibration=calibration(helium))  # pyright: ignore[reportArgumentType]
    with pytest.raises(MaterialError, match="requires a HaccBasis, not a TDCISBasis"):
        hacc_response(basis=argon, calibration=calibration(argon))  # pyright: ignore[reportArgumentType]
    with pytest.raises(MaterialError, match="model='hacc' requires target='helium'"):
        hacc_response(target="argon")
    # Helium haCC keeps its native-only rule, and an SAE window its native closure.
    with pytest.raises(MaterialError, match="haCC refuses kerr_model='optmat_cubic'"):
        hacc_response(kerr_model="optmat_cubic")
    with pytest.raises(MaterialError, match="haCC refuses kerr_model='tdse_shadow'"):
        hacc_response(kerr_model="tdse_shadow", cubic_scale=1.0)
    # The calibration must document the argon basis itself.
    with pytest.raises(MaterialError, match="basis_identity"):
        argon_response(calibration=calibration(helium))


def test_the_complement_keeps_the_native_rules_and_declares_its_cubic_ratio():
    complement = argon_response(kerr_model="optmat_complement", cubic_ratio=0.4685)
    assert complement.kerr_model == "optmat_complement"
    assert complement.cubic_ratio == 0.4685 and complement.cubic_scale is None
    assert complement.whole_atom and complement.remainder_scale == 1.0
    # The remainder is the native one, so the window is admitted in each form.
    assert complement.atomic_window == TDSEAtomicWindow(8e-15, 1e-15, "none")
    for window, resolved in (
        ("auto", TDSEAtomicWindow(continuation="escaped_electrons")),
        (None, None),
    ):
        changed = dataclasses.replace(complement, atomic_window=window)
        assert changed.atomic_window == resolved
    # No third order is asked for, so the velocity gauge is admitted as it is for
    # the native control.
    velocity = tiny_argon_basis(gauge_radius=None)
    declared = argon_response(velocity, kerr_model="optmat_complement", cubic_ratio=0.5)
    assert declared.basis == velocity and declared.cubic_ratio == 0.5
    # Helium has no complement: haCC by name, here; SAE in its own module.
    with pytest.raises(
        MaterialError, match="model='hacc' refuses kerr_model='optmat_complement'"
    ):
        hacc_response(kerr_model="optmat_complement", cubic_ratio=0.5)
    # Run metadata records the ratio whether it is set or not, as it records every
    # configuration field at its default.
    recorded = serialise(complement)
    assert isinstance(recorded, dict) and recorded["cubic_ratio"] == 0.4685
    for other in (argon_response(), argon_response(kerr_model="tdse_native")):
        unset = serialise(other)
        assert isinstance(unset, dict) and unset["cubic_ratio"] is None
        assert other.cubic_ratio is None


@pytest.mark.parametrize(
    ("ratio", "message"),
    [
        (0.0, "cubic_ratio must be finite and positive"),
        (-0.25, "cubic_ratio must be finite and positive"),
        (float("nan"), "cubic_ratio must be finite and positive"),
        (float("inf"), "cubic_ratio must be finite and positive"),
        (True, "cubic_ratio must be finite and positive"),
        (False, "cubic_ratio must be finite and positive"),
        (1.0, "cubic_ratio must be less than 1"),
        (1.5, "cubic_ratio must be less than 1"),
    ],
)
def test_the_cubic_ratio_is_a_share_strictly_between_zero_and_one(ratio, message):
    record = argon_response(kerr_model="optmat_complement", cubic_ratio=0.5)
    object.__setattr__(record, "cubic_ratio", ratio)
    with pytest.raises(MaterialError, match=message):
        record.__post_init__()
    # The open interval's ends are refused and everything inside it is admitted.
    for inside in (5e-324, 0.4685, 1.0 - 2.0**-53):
        admitted = argon_response(kerr_model="optmat_complement", cubic_ratio=inside)
        assert admitted.cubic_ratio == inside


def test_the_drive_band_is_a_validated_record_of_argon_tdcis_alone():
    band = TDSEDriveBand(137, 125)
    assert sol.TDSEDriveBand is TDSEDriveBand
    assert [type(band.pass_wavelength), type(band.stop_wavelength)] == [float, float]
    assert argon_response(drive_band=band).drive_band == band
    assert argon_response().drive_band is None
    for values, message in [
        ((125e-9, 137e-9), "stop_wavelength must be shorter"),
        ((137e-9, 137e-9), "stop_wavelength must be shorter"),
        ((0.0, 125e-9), "drive band pass_wavelength"),
        ((137e-9, float("inf")), "drive band stop_wavelength"),
        ((True, 125e-9), "drive band pass_wavelength"),
    ]:
        with pytest.raises(MaterialError, match=message):
            TDSEDriveBand(*values)
    record = argon_response()
    object.__setattr__(record, "drive_band", (137e-9, 125e-9))
    with pytest.raises(MaterialError, match="TDSEDriveBand record or None"):
        record.__post_init__()
    # Helium has no band, and neither has the native control, whose whole cubic
    # response would come from the filtered field.
    for refused in (
        lambda: hacc_response(drive_band=TDSEDriveBand(60e-9, 55e-9)),
        lambda: argon_response(kerr_model="tdse_native", drive_band=band),
    ):
        with pytest.raises(
            MaterialError,
            match="kerr_model='optmat_cubic' or 'optmat_complement' only",
        ):
            refused()
    # The complement admits one: optmat's Kerr term keeps the whole field.
    complement = argon_response(
        kerr_model="optmat_complement", cubic_ratio=0.4685, drive_band=band
    )
    assert complement.drive_band == band
    # Run metadata records the band whether it is set or not, as the descriptor does.
    unset, recorded = (
        serialise(argon_response()),
        serialise(argon_response(drive_band=band)),
    )
    assert isinstance(unset, dict) and isinstance(recorded, dict)
    assert unset["drive_band"] is None
    assert recorded["drive_band"] == {
        "__class__": "solprop.nonlinear.tdse.TDSEDriveBand",
        "pass_wavelength": 137.0,
        "stop_wavelength": 125.0,
    }
