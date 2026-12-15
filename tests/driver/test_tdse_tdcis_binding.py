# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Bind argon TDCIS through a fake provider: the atom, the orders and the archive.

The fake (``tests/hacc_cases.py``) serves argon from the same coupled-channel plan
as helium, with a manufactured current whose first and third orders are exact dyadic
polynomials of the drive, so every array comparison here is bitwise.
"""

import dataclasses
import inspect
import json
import warnings
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from tests import hacc_cases
from tests.hacc_cases import (
    ARGON_PRESET_IDENTITIES,
    FakeArgon,
    FakeBuild,
    FakeHelium,
    FakeVelocityGauge,
    argon_preset_basis,
    argon_response,
    fake_objects,
    hacc_response,
    install,
    manufactured_currents,
    manufactured_third,
    tiny_argon_basis,
)
from tests.tdse_archive_cases import writer

from solprop.driver import tdse, tdse_consistency
from solprop.driver._pyroraptor import check_info
from solprop.exceptions import (
    BackendError,
    MaterialError,
    TDSEUnqualifiedModelWarning,
)
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import TDCISBasis, TDSEExecution
from solprop.output import TDSEArchive, open_tdse_archive
from solprop.output.tdse_archive import (
    HACC_GRID_RESPONSE,
    HACC_TOTAL_CURRENT_RESPONSE,
    record_serializer,
)
from solprop.translate.tdse import TDSEDescriptor

_GRID = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 1600e-9), 10e-15)
_N = _GRID.n_to

# The two policies whose current is the native remainder: the control, and the
# complement with a declared share of optmat's cubic coefficient.
_NATIVE = {"kerr_model": "tdse_native"}
_COMPLEMENT = {"kerr_model": "optmat_complement", "cubic_ratio": 0.4685}


@pytest.fixture
def fake(monkeypatch):
    return install(monkeypatch)


@pytest.fixture(autouse=True)
def cache(monkeypatch, tmp_path):
    monkeypatch.setenv("SOLPROP_CACHE_DIR", str(tmp_path / "cache"))


def _descriptor(basis=None, **changes):
    return TDSEDescriptor.from_response(argon_response(basis, **changes), _GRID)


def _fields(rows):
    row = np.arange(rows, dtype=np.float64)[:, None]
    sample = np.arange(_N, dtype=np.float64)[None, :]
    return (((row + sample) % 7) - 3) / 4


def _bind(descriptor, n_nodes=3, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TDSEUnqualifiedModelWarning)
        return tdse.prepare_binding(
            descriptor, TDSEExecution(max_batch_rows=2), n_nodes, **kwargs
        )


def _evaluate(binding, fields):
    binding.reserve(1)
    return binding.evaluate(fields, z=0.0, purpose="predictor")


def _expected(descriptor, fields):
    """Return the padded (total, first, third) of the manufactured law."""
    window = descriptor.atomic_window
    if window is None:
        first, total = manufactured_currents(fields, descriptor.spacing)
        return total, first, manufactured_third(fields)
    span = slice(window.first, window.last + 1)
    drive = fields[:, span] * descriptor.source_gate()[span]
    first, total = manufactured_currents(drive, descriptor.spacing)
    padded = [np.zeros_like(fields) for _ in range(3)]
    padded[0][:, span], padded[1][:, span] = total, first
    padded[2][:, span] = manufactured_third(drive)
    return padded[0], padded[1], padded[2]


def _protocol():
    spacing, field = tdse_consistency.protocol_field(800e-9)
    return field[None, :], spacing


def _meta(binding):
    return json.loads(json.dumps(binding.metadata(), allow_nan=False))


def test_the_cubic_replacement_asks_for_order_three_on_the_reduced_route(fake):
    descriptor = _descriptor()
    with pytest.warns(TDSEUnqualifiedModelWarning, match="custom TDCIS basis") as seen:
        binding = tdse.prepare_binding(descriptor, TDSEExecution(max_batch_rows=2), 3)
    assert len(seen) == 1 and "escaped-electron" not in str(seen[0].message)
    # The provider's argon atom on the declared axis, with the mixed gauge.
    atom, native, gauge = fake_objects(tiny_argon_basis())
    assert atom == FakeArgon("experimental_holes")
    assert fake.prepared == [(atom, native, gauge, tiny_argon_basis().cut_energy)]
    assert fake.prepare_options == [{}]
    atomic = descriptor.atomic_window
    assert atomic is not None
    assert [arguments["rows"] for arguments in fake.plan_arguments] == [1, 2]
    for arguments in fake.plan_arguments:
        assert arguments == {
            "rows": arguments["rows"],
            "spacing": descriptor.spacing,
            "samples": atomic.samples,
            "max_step_au": 0.05,
            "field": "electric_field",
            "shadow_order": 3,
            "shadow_route": "reduced",
            "outputs": "total_current",
            "norm_growth_limit": 2.0,
        }
    fields = _fields(3)
    result = _evaluate(binding, fields)
    total, first, third = _expected(descriptor, fields)
    assert result.shadow_orders == (1, 3)
    assert_array_equal(result.total_current, total)
    assert_array_equal(result.first_order_current, first)
    # The third order of the closed total, padded with zeros outside the window.
    assert_array_equal(result.third_order_current, third)
    assert result.third_order_dipole is None
    meta = _meta(binding)
    assert meta["model"] == "tdcis"
    assert meta["hacc"]["label"] == "argon TDCIS (custom)"
    assert meta["hacc"]["closure"] is True and meta["hacc"]["custom"] is True
    assert meta["hacc"]["qualified"] is False and meta["hacc"]["preset"] is None
    assert meta["plans"]["2"]["shadow_route"] == "reduced"
    binding.close()


@pytest.mark.parametrize("policy", [_NATIVE, _COMPLEMENT])
def test_the_native_remainder_asks_for_order_one_alone(fake, policy):
    descriptor = _descriptor(**policy)
    binding = _bind(descriptor)
    for arguments in fake.plan_arguments:
        assert arguments["shadow_order"] == 1 and "shadow_route" not in arguments
    fields = _fields(3)
    result = _evaluate(binding, fields)
    total, first, _ = _expected(descriptor, fields)
    assert result.shadow_orders == (1,) and result.third_order_current is None
    assert_array_equal(result.total_current, total)
    assert_array_equal(result.first_order_current, first)
    binding.close()


def test_the_hf_thresholds_reach_the_provider_atom(fake):
    basis = tiny_argon_basis(thresholds="hf")
    binding = _bind(_descriptor(basis, kerr_model="tdse_native"), n_nodes=1)
    assert fake.prepared[0][0] == FakeArgon("hf")
    binding.close()


@pytest.mark.parametrize("outputs", ["required", "full"])
def test_a_full_archive_reads_the_orders_from_the_full_record(fake, tmp_path, outputs):
    descriptor = _descriptor()
    fields = _fields(3)
    archive = writer(tmp_path / "a.h5", outputs=outputs)
    binding: Any = _bind(descriptor, archive=archive)
    result = _evaluate(binding, fields)
    total, first, third = _expected(descriptor, fields)
    assert_array_equal(result.total_current, total)
    assert_array_equal(result.first_order_current, first)
    assert_array_equal(result.third_order_current, third)
    native = "full" if outputs == "full" else "total_current"
    assert {arguments["outputs"] for arguments in fake.plan_arguments} == {native}
    assert _meta(binding)["hacc"]["native_outputs"] == native
    binding.close()
    archive.close()
    with open_tdse_archive(tmp_path / "a.h5") as reader:
        (evaluation,) = reader.evaluations()
        assert evaluation.labels["model"] == "tdcis"
        assert evaluation.labels["native_outputs"] == native
    assert record_serializer("tdcis", "full") is HACC_GRID_RESPONSE
    assert record_serializer("tdcis", "total_current") is HACC_TOTAL_CURRENT_RESPONSE


@pytest.mark.parametrize("archive", [None, "full"])
def test_the_cubic_replacement_is_refused_without_the_closure(fake, tmp_path, archive):
    # A mixed gauge whose radius admits no closure: compact plans are refused by
    # the provider, and a full plan reports an unqualified total current.
    fake.closure_admitted = False
    session = None if archive is None else writer(tmp_path / "a.h5", outputs="full")
    with pytest.raises(BackendError, match="no escaped-electron closure"):
        _bind(_descriptor(), archive=session)
    if session is not None:
        session.close()
        # The full plan was built before its record showed no closure: it is closed.
        entered = [one[6:] for one in fake.events if one.startswith("enter-plan")]
        closed = [one[6:] for one in fake.events if one.startswith("close-plan")]
        assert len(closed) == len(entered) + 1
    # The native control still runs there, as a recorded research control, and so
    # does the complement, which asks for the first order alone.
    for policy in (_NATIVE, _COMPLEMENT):
        with pytest.warns(TDSEUnqualifiedModelWarning, match="escaped-electron"):
            binding = tdse.prepare_binding(
                _descriptor(**policy), TDSEExecution(max_batch_rows=2), 1
            )
        assert _meta(binding)["hacc"]["closure"] is False
        binding.close()


@pytest.mark.parametrize("policy", [_NATIVE, _COMPLEMENT])
def test_the_velocity_gauge_admits_the_native_remainder_only(fake, policy):
    basis = tiny_argon_basis(gauge_radius=None)
    # Known from the declaration alone, so refused there and not at the plans.
    with pytest.raises(MaterialError, match="no escaped-electron closure"):
        _descriptor(basis)
    assert fake.prepared == []
    binding = _bind(_descriptor(basis, **policy), n_nodes=1)
    assert [arguments["outputs"] for arguments in fake.plan_arguments] == ["full"]
    assert [arguments["shadow_order"] for arguments in fake.plan_arguments] == [1]
    binding.close()


def test_plans_and_results_must_name_the_reduced_route(fake):
    fake.reported_route = "packs"
    with pytest.raises(BackendError, match="metadata disagree"):
        _bind(_descriptor())
    fake.reported_route = None
    binding = _bind(_descriptor(), n_nodes=1)
    # The same rule in the binding's own process, on a returned record's info.
    plan_info = _meta(binding)["plans"]["1"]
    record = SimpleNamespace(**{**plan_info, "shadow_route": "packs"})
    arguments = {
        "rows": 1,
        "samples": plan_info["samples"],
        "spacing": plan_info["spacing"],
        "outputs": "total_current",
        "cut_energy": plan_info["cut_energy"],
        "closure": True,
        "preset": False,
        "model_match": True,
    }
    with pytest.raises(BackendError, match="metadata disagree"):
        check_info(record, **arguments, shadow_order=3)
    record.shadow_route = "reduced"
    check_info(record, **arguments, shadow_order=3)
    binding.close()


@pytest.mark.parametrize(
    ("failure", "outputs", "message"),
    [
        ("labels_one", "required", "shadow-order labels"),
        ("extents_one", "required", "shadow array extents"),
        ("full_labels_one", "full", "shadow-order labels"),
    ],
)
def test_malformed_order_three_results_are_contract_failures(
    fake, tmp_path, failure, outputs, message
):
    archive = writer(tmp_path / "a.h5", outputs=outputs)
    binding = _bind(_descriptor(), n_nodes=1, archive=archive)
    fake.failure = failure
    binding.reserve(1)
    with pytest.raises(BackendError, match=message):
        binding.evaluate(_fields(1), z=0.0, purpose="predictor")
    assert binding.ledger.failed_calls == 1
    binding.close()
    archive.close()


def test_the_consistency_diagnostic_is_order_one_before_the_cubic_plans(fake):
    descriptor = _descriptor()
    binding: Any = _bind(descriptor, defer_plans=True)
    field, spacing = _protocol()
    total, first = binding.diagnostic_currents(field, spacing)
    expected_first, expected_total = manufactured_currents(field, spacing)
    assert_array_equal(first, expected_first[0])
    assert_array_equal(total, expected_total[0])
    # The diagnostic's one-row plan is order one; the propagation plans order three.
    assert [arguments["shadow_order"] for arguments in fake.plan_arguments] == [1]
    assert "shadow_route" not in fake.plan_arguments[0]
    with pytest.warns(TDSEUnqualifiedModelWarning, match="custom TDCIS basis"):
        binding.build_plans()
    orders = [arguments["shadow_order"] for arguments in fake.plan_arguments]
    assert orders == [1, 3, 3]
    result = _evaluate(binding, _fields(3))
    assert_array_equal(result.third_order_current, _expected(descriptor, _fields(3))[2])
    binding.close()


def test_a_deferred_cubic_binding_without_the_closure_fails_at_its_plans(fake):
    fake.closure_admitted = False
    binding: Any = _bind(_descriptor(), defer_plans=True)
    field, spacing = _protocol()
    # The order-one diagnostic settles the output mode: full, without the closure.
    binding.diagnostic_currents(field, spacing)
    with pytest.raises(BackendError, match="no escaped-electron closure"):
        binding.build_plans()


def test_argon_has_no_setup_cache(fake, tmp_path):
    execution = TDSEExecution(max_batch_rows=2, hacc_cache=tmp_path / "setup")
    with pytest.raises(BackendError, match="argon TDCIS has no setup cache"):
        tdse.prepare_binding(_descriptor(), execution, 1)
    assert fake.prepared == []


def test_the_standalone_check_compares_with_optmat_argon(fake, tmp_path):
    response = argon_response()
    result = tdse_consistency.check_consistency(
        response,
        TDSEExecution(max_atomic_calls=1),
        reference_wavelength=800e-9,
        tdse_archive=TDSEArchive(tmp_path / "check.h5", outputs="required"),
    )
    assert result.model == "argon TDCIS (custom)" and result.computed is not None
    assert fake.prepared[0][0] == FakeArgon("experimental_holes")
    assert fake.plan_arguments[0]["shadow_order"] == 1
    # The fake's linear response is not argon's: the check reports, and decides.
    assert result.outcome in ("refused", "invalid")
    with open_tdse_archive(tmp_path / "check.h5") as reader:
        (evaluation,) = reader.evaluations()
        assert evaluation.labels["model"] == "tdcis"
    # The cache entry is keyed by optmat argon, helium's by optmat helium.
    entries = list(tdse_consistency.cache_directory().glob("*.json"))
    assert len(entries) == 1
    assert json.loads(entries[0].read_text())["inputs"]["material"]["material"] == "Ar"
    helium = tdse_consistency.check_consistency(
        hacc_response(), TDSEExecution(max_atomic_calls=1), reference_wavelength=800e-9
    )
    assert helium.model == "haCC(1) (custom)"
    entries = sorted(tdse_consistency.cache_directory().glob("*.json"))
    materials = {
        json.loads(entry.read_text())["inputs"]["material"]["material"]
        for entry in entries
    }
    assert materials == {"Ar", "He"}


# --- the provider's presets by name ------------------------------------------------


@pytest.mark.parametrize("variant", ["standard", "fast"])
def test_a_preset_is_verified_against_the_provider_and_warns_unqualified(fake, variant):
    basis = argon_preset_basis(variant)
    with pytest.warns(TDSEUnqualifiedModelWarning, match="recorded as unqualified"):
        binding = tdse.prepare_binding(
            _descriptor(basis), TDSEExecution(max_batch_rows=2), 3
        )
    # The binding asks for the record's own variant and prepares the preset's model.
    assert fake.variant_requests == [variant]
    assert fake.prepared[0][0] == FakeArgon("experimental_holes")
    assert {arguments["max_step_au"] for arguments in fake.plan_arguments} == {
        basis.max_step_au
    }
    record = _meta(binding)["hacc"]
    assert record["label"] == basis.label and record["preset"] == basis.preset
    assert (record["custom"], record["qualified"], record["closure"]) == (
        False,
        False,
        True,
    )
    assert record["preset_record"]["identity"] == ARGON_PRESET_IDENTITIES[variant]
    assert record["preset_record"]["window"] == 90e-15
    # The remainder's sensitivity belongs to the cubic replacement's record.
    assert record["preset_record"]["remainder_accuracy"] == 0.0046
    binding.close()


def test_a_preset_record_is_refused_by_a_provider_with_another_preset(fake):
    # A moved preset has a new identity: the refusal names it and the record's.
    fake.preset_changes = {"identity": ARGON_PRESET_IDENTITIES["standard"]}
    message = (
        "argon TDCIS preset is 'tdcis-argon-v1-d1183854202d0e0e', not the "
        "expected 'tdcis-argon-fast-v1-6743d5c46f54b2f6'"
    )
    with pytest.raises(BackendError, match=message):
        _bind(_descriptor(argon_preset_basis("fast")))
    fake.preset_changes = {}
    moved = dataclasses.replace(argon_preset_basis(), angular_order=40)
    with pytest.raises(BackendError, match="does not reproduce the record's fields"):
        _bind(_descriptor(moved))
    assert fake.plan_arguments == []


def test_a_preset_is_refused_on_a_device_route_that_does_not_admit_it(fake):
    fake.build = FakeBuild("Cuda")
    fake.device_admissible = False
    with pytest.raises(BackendError, match=r"argon TDCIS preset .* cuda device route"):
        tdse.prepare_binding(
            _descriptor(argon_preset_basis()), TDSEExecution(device="cuda"), 1
        )
    assert fake.prepared == []


def test_a_provider_without_argon_presets_is_refused(fake, monkeypatch):
    monkeypatch.delattr(hacc_cases.FakeHacc, "argon_preset")
    with pytest.raises(BackendError, match="has no argon TDCIS preset"):
        _bind(_descriptor(argon_preset_basis()))
    with pytest.raises(BackendError, match="has no argon TDCIS preset"):
        tdse.tdcis_preset()
    assert fake.prepared == []


@pytest.mark.parametrize("variant", ["standard", "fast"])
def test_tdcis_preset_returns_si_records_of_a_research_preset(fake, variant):
    preset = (
        tdse.tdcis_preset() if variant == "standard" else tdse.tdcis_preset(variant)
    )
    expected = argon_preset_basis(variant)
    assert fake.variant_requests == [variant]
    assert preset.basis.preset == preset.identity == expected.preset
    assert dataclasses.replace(preset.basis, source=expected.source) == expected
    assert preset.basis.source.startswith(f"pyroraptor@{fake.build.source_revision}: ")
    assert preset.source == preset.basis.source
    assert preset.variant == preset.basis.variant == variant
    # The variants differ in the angular limit alone.
    assert preset.basis.angular_order == (30 if variant == "standard" else 20)
    assert (preset.step_margin, preset.basis.max_step_au) == (0.9, 0.02045)
    assert preset.max_atomic_step == expected.max_step_au * hacc_cases.AU_TIME
    assert (preset.accuracy, preset.box_sensitivity, preset.gauge_sensitivity) == (
        0.0128,
        0.0123,
        6.9e-5 if variant == "standard" else 7.1e-5,
    )
    assert preset.remainder_accuracy == 0.0046
    # The provider's limit: its qualification's for the standard preset, and the
    # highest intensity at which the fast one agreed with it on a 10 fs pulse.
    limit = 2.0e18 if variant == "standard" else 1.0e18
    assert (preset.max_peak_intensity, preset.wavelength) == (limit, 800e-9)
    assert preset.window == 90e-15 and preset.device_admissible is True
    assert fake.prepared == []
    # The record admits the preset's own response and is not qualified by its name.
    response = argon_response(preset.basis, max_atomic_step=preset.max_atomic_step)
    assert isinstance(response.basis, TDCISBasis)
    assert response.basis.qualified is False


@pytest.mark.parametrize("variant", ["slow", "Fast", "", 1, None])
def test_tdcis_preset_refuses_other_variants_before_the_provider(fake, variant):
    with pytest.raises(MaterialError, match="variant"):
        inspect.unwrap(tdse.tdcis_preset)(variant)
    assert fake.variant_requests == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"variant": "standard"}, "returned the 'standard' argon preset"),
        ({"identity": ARGON_PRESET_IDENTITIES["standard"]}, "for the 'fast' variant"),
        ({"identity": "tdcis-argon-fast-v0-0123"}, "is not a valid record"),
        ({"atom": FakeHelium()}, "atom is not hacc.Argon"),
        ({"gauge": FakeVelocityGauge()}, "a particle limit and a mixed gauge"),
    ],
)
def test_tdcis_preset_refuses_a_provider_serving_another_preset(fake, change, message):
    fake.preset_changes = change
    with pytest.raises(BackendError, match=message):
        tdse.tdcis_preset("fast")


def test_the_consistency_record_of_an_argon_preset_cites_no_helium_evidence(fake):
    result = tdse_consistency.check_consistency(
        argon_response(argon_preset_basis("fast")),
        TDSEExecution(max_atomic_calls=1),
        reference_wavelength=800e-9,
    )
    assert result.model == "argon TDCIS fast"
    assert result.cubic_evidence is None
