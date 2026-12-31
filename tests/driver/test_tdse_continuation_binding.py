# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""The binding's escaped norm for a continued source (SEP 60 sections 5 and 7.2).

A fake provider returns a manufactured norm with its currents. The binding must hand
that array to the source unchanged on the window's samples and zero outside them,
refuse a provider that reports none or a malformed one, refuse a basis without the
escaped-electron closure, and store the norm, its radius and the per-node record in
the archive. Every comparison is a copy, so the arrays are compared exactly.
"""

import dataclasses
import json
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from tests.driver.test_tdse_archive_binding import _RichProvider
from tests.driver.test_tdse_binding import _descriptor as sae_descriptor
from tests.driver.test_tdse_binding import _norm as sae_norm
from tests.hacc_cases import (
    FakeHacc,
    FakeHaccPlan,
    hacc_response,
    install,
    manufactured_currents,
    manufactured_norm,
    preset_basis,
    tiny_basis,
)
from tests.tdse_archive_cases import writer

import source_channel
from solprop.driver import tdse
from solprop.exceptions import (
    BackendError,
    TDSEContinuationWarning,
    TDSEUnqualifiedModelWarning,
)
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import (
    HaccBasis,
    TDSEAtomicWindow,
    TDSEBasis,
    TDSEExecution,
)
from solprop.output import open_tdse_archive
from solprop.output import tdse_archive as archive_module
from solprop.translate.tdse import TDSEDescriptor, lattice_times
from solprop.translate.tdse_source import continuation_node_record

_GRID = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 1600e-9), 10e-15)
_N = _GRID.n_to

# The fields and norms here are patterns, not pulses: most do not end inside the window,
# which the binding warns of. The tests of that warning assert it themselves.
pytestmark = pytest.mark.filterwarnings(
    "ignore::solprop.exceptions.TDSEContinuationWarning"
)


def _window(continuation):
    return TDSEAtomicWindow(duration=8e-15, taper=1e-15, continuation=continuation)


def _descriptor(basis=None, continuation="escaped_electrons"):
    response = hacc_response(basis, atomic_window=_window(continuation))
    return TDSEDescriptor.from_response(response, _GRID)


def _fields(rows):
    row = np.arange(rows, dtype=np.float64)[:, None]
    sample = np.arange(_N, dtype=np.float64)[None, :]
    return (((row + sample) % 7) - 3) / 4


def _bind(descriptor, n_nodes=3, archive=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TDSEUnqualifiedModelWarning)
        return tdse.prepare_binding(
            descriptor, TDSEExecution(max_batch_rows=2), n_nodes, archive=archive
        )


def _evaluate(binding, fields):
    binding.reserve(1)
    try:
        return binding.evaluate(fields, z=0.1, purpose="startup", density=2.5e24)
    finally:
        binding.release_reservation()


def _driven(descriptor, fields):
    """Return the window's slice and the samples the provider is driven with."""
    window, gate = descriptor.atomic_window, descriptor.source_gate()
    span = slice(window.first, window.last + 1)
    return span, fields[:, span] * gate[span]


@pytest.fixture
def fake(monkeypatch):
    return install(monkeypatch)


@pytest.fixture
def sae(monkeypatch):
    return source_channel.install(monkeypatch, _RichProvider())


# --- the norm reaches the source unchanged --------------------------------------------


@pytest.mark.parametrize("basis", ["preset", "custom"])
def test_the_binding_returns_the_provider_s_norm_unchanged(fake, basis):
    descriptor = _descriptor(preset_basis(1) if basis == "preset" else tiny_basis())
    binding = _bind(descriptor)
    fields = _fields(3)
    result = _evaluate(binding, fields)
    span, driven = _driven(descriptor, fields)
    expected = np.zeros_like(fields)
    expected[:, span] = manufactured_norm(driven)
    norm = result.escaped_norm
    assert norm is not None
    # Two chunks, rows [0, 2) and [2, 3), recombined in row order.
    assert [call.shape[0] for call in fake.calls] == [2, 1]
    assert_array_equal(norm, expected, strict=True)
    assert norm.flags.owndata and not norm.flags.writeable
    # The provider's arrays are the ones returned: not rescaled, shifted or clipped.
    returned = np.concatenate([raw.escaped_norm for raw in fake.responses], axis=0)
    assert_array_equal(norm[:, span], returned, strict=True)
    # The bound at the window's last sample rides in the call's record.
    _, total = manufactured_currents(driven, descriptor.spacing)
    chunks = json.loads(result.monitors_json)["chunks"]
    at_end = [
        value for chunk in chunks for value in chunk["neglected_current_bound_at_end"]
    ]
    assert at_end == list(fake.bound_scale * np.max(np.abs(total), axis=1))
    binding.close()


def test_a_held_source_asks_for_no_norm_and_tolerates_a_provider_without_one(fake):
    descriptor = _descriptor(preset_basis(1), "none")
    binding = _bind(descriptor, n_nodes=2)
    fake.failure = "escaped_missing"
    result = _evaluate(binding, _fields(2))
    assert result.escaped_norm is None
    chunk = json.loads(result.monitors_json)["chunks"][0]
    assert "neglected_current_bound_at_end" not in chunk
    binding.close()


def test_a_continued_source_reserves_one_more_history_per_row(fake):
    held = tdse.estimate_binding_memory(
        _descriptor(preset_basis(1), "none"), TDSEExecution(max_batch_rows=2), 3
    )
    continued = tdse.estimate_binding_memory(
        _descriptor(preset_basis(1)), TDSEExecution(max_batch_rows=2), 3
    )
    extra = {name: continued[name] - held[name] for name in held}
    # One float64 history per node on the lattice, and per row of a chunk's records.
    assert extra["estimate.host_histories"] == 8 * 3 * _N
    assert all(value >= 0 for value in extra.values())


# --- refusals -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("escaped_missing", "needs a provider that reports the escaped norm"),
        ("escaped_list", "escaped norm is malformed or non-finite"),
        ("escaped_dtype", "escaped norm is malformed or non-finite"),
        ("escaped_shape", "escaped norm is malformed or non-finite"),
        ("escaped_nonfinite", "escaped norm is malformed or non-finite"),
        ("escaped_low", r"spans \[-1e-06, .*outside \[0, 1\] by more than 1e-07"),
        ("escaped_high", r"spans \[0, 1\], outside \[0, 1\] by more than 1e-07"),
        ("escaped_radius_bool", "escape radius True is not the model's"),
        ("escaped_radius_integer", "escape radius 1 is not the model's"),
        ("escaped_radius_nonfinite", "escape radius inf is not the model's"),
        ("escaped_radius_zero", "escape radius 0.0 is not the model's"),
        ("escaped_radius_other_edge", "is not the model's, "),
        ("escaped_radius_bohr", "is not the model's, "),
    ],
)
def test_a_missing_or_malformed_norm_is_a_charged_contract_failure(
    fake, failure, message
):
    binding = _bind(_descriptor(preset_basis(1)), n_nodes=2)
    fake.failure = failure
    binding.reserve(1)
    with pytest.raises(BackendError, match=message):
        binding.evaluate(_fields(2), z=0.5, purpose="corrected")
    assert binding.ledger.attempted == binding.ledger.failed_calls == 1
    assert binding.ledger.reserved == 0
    failed = json.loads(json.dumps(binding.metadata(), allow_nan=False))["failures"]
    assert failed[0]["classification"] == "contract"
    binding.close()


def test_a_drift_outside_the_unit_interval_is_admitted_and_not_clipped(
    fake, monkeypatch
):
    # The sizes are the argon preset's: a node that never ionises reaches -3.4e-9
    # to -4e-9 over an 80 fs window (SEP 60, Phase 2), which the first allowance
    # refused.
    descriptor = _descriptor(preset_basis(1))
    binding = _bind(descriptor, n_nodes=1)
    original = FakeHaccPlan.evaluate

    def rounded(plan, fields):
        raw = original(plan, fields)
        raw.escaped_norm[0, 0] = -3.4e-9
        raw.escaped_norm[0, -1] = 1 + 3.4e-9
        return raw

    monkeypatch.setattr(FakeHaccPlan, "evaluate", rounded)
    result = _evaluate(binding, _fields(1))
    window = descriptor.atomic_window
    norm = result.escaped_norm
    assert norm is not None and window is not None
    assert norm[0, window.first] == -3.4e-9
    assert norm[0, window.last] == 1 + 3.4e-9
    binding.close()


def test_the_radius_is_the_closure_sphere_s_or_the_box_s(fake):
    # The provider's rule, stated on the record: the largest element edge strictly
    # below the gauge radius; for the single-active-electron model, the box.
    custom = _descriptor(tiny_basis())
    basis = custom.response.basis
    assert isinstance(basis, HaccBasis)
    edges = basis.radial_edges
    assert basis.gauge_radius == edges[4]
    assert custom.response.escape_radius == edges[3]
    binding = _bind(custom, n_nodes=1)
    _evaluate(binding, _fields(1))
    assert fake.responses[-1].escaped_radius == edges[3]
    binding.close()
    box = sae_descriptor("tdse_native", window=_window("escaped_electrons"))
    basis = box.response.basis
    assert isinstance(basis, TDSEBasis)
    assert box.response.escape_radius == basis.radial_edges[-1] == 1e-9


def test_a_result_whose_plans_lost_the_closure_is_refused(fake, monkeypatch):
    # The binding refuses a continued source when its plans report no closure. Were
    # that refusal skipped, a record without the closure would still not reach the
    # term: the evaluation refuses it.
    binding_type = type(_bind(_descriptor(preset_basis(1)), n_nodes=1))
    monkeypatch.setattr(binding_type, "_require_continued_closure", lambda self: None)
    fake.closure_admitted = False
    binding = _bind(_descriptor(tiny_basis()), n_nodes=1)
    binding.reserve(1)
    with pytest.raises(BackendError, match="which this result's plans do not carry"):
        binding.evaluate(_fields(1), z=0.5, purpose="corrected")
    assert binding.ledger.failed_calls == 1
    binding.close()


def test_a_basis_without_the_closure_is_refused_when_its_plans_say_so(fake):
    fake.closure_admitted = False
    descriptor = _descriptor(tiny_basis())
    with pytest.raises(BackendError, match="escaped-electron closure, and this basis"):
        _bind(descriptor)
    assert fake.calls == []
    assert fake.events[-1] == "close-model"


# --- the SAE records ------------------------------------------------------------------


_REFUSAL = "the installed one does not: install a Pyroraptor that has it"


@dataclasses.dataclass
class _Before:
    """A provider's record type from before the escaped norm."""

    total_current: object = None


@dataclasses.dataclass
class _Since(_Before):
    """The same record type with the escaped norm and its radius."""

    escaped_norm: object = None
    escaped_radius: object = None


@pytest.mark.parametrize("lacking", ["TotalCurrentResponse", "GridResponse"])
def test_a_provider_whose_records_lack_the_norm_is_refused_when_prepared(
    fake, monkeypatch, lacking
):
    # A provider from before the escaped norm: one of its record types is a
    # dataclass with no such field. The run stops before any plan is evaluated.
    for name in ("TotalCurrentResponse", "GridResponse"):
        monkeypatch.setattr(FakeHacc, name, _Before if name == lacking else _Since)
    with pytest.raises(BackendError, match=_REFUSAL):
        _bind(_descriptor(preset_basis(1)))
    assert fake.calls == []
    # The held source asks for no norm and is prepared with the same provider.
    _bind(_descriptor(preset_basis(1), "none")).close()
    # With both record types declaring the norm the run is prepared. (The fake's own
    # types are no dataclasses, and every other test of this file prepares with
    # them: their records are read to find out.)
    monkeypatch.setattr(FakeHacc, lacking, _Since)
    _bind(_descriptor(preset_basis(1))).close()


def test_the_sae_provider_s_compact_record_must_declare_the_norm(
    sae, monkeypatch, tmp_path
):
    descriptor = sae_descriptor("tdse_native", window=_window("escaped_electrons"))
    monkeypatch.setattr(type(sae), "TotalCurrentResponse", _Before)
    with pytest.raises(BackendError, match=_REFUSAL):
        _bind(descriptor)
    # The full record has held the norm beyond the box since before the compact
    # one did, so a run that archives full records is admitted.
    archive = writer(tmp_path / "a.h5", outputs="full")
    binding: Any = _bind(descriptor, 2, archive)
    assert _evaluate(binding, _fields(2)).escaped_norm is not None
    binding.close()
    archive.close()
    monkeypatch.setattr(type(sae), "TotalCurrentResponse", _Since)
    _bind(descriptor).close()


def test_the_sae_binding_reads_the_compact_record_s_norm(sae):
    # A windowed SAE source is the native one, whose plans are compact.
    descriptor = sae_descriptor("tdse_native", window=_window("escaped_electrons"))
    binding = _bind(descriptor, n_nodes=3)
    fields = _fields(3)
    result = _evaluate(binding, fields)
    assert {plan.info.outputs for plan in sae.created} == {"total_current"}
    span, driven = _driven(descriptor, fields)
    expected = np.zeros_like(fields)
    expected[:, span] = sae_norm(driven)
    assert_array_equal(result.escaped_norm, expected, strict=True)
    binding.close()


# --- the archive ----------------------------------------------------------------------


@pytest.mark.parametrize("outputs", ["required", "full"])
def test_the_archive_keeps_the_norm_its_radius_and_the_node_record(
    fake, tmp_path, outputs
):
    descriptor = _descriptor(preset_basis(1))
    archive = writer(tmp_path / "a.h5", outputs=outputs)
    binding: Any = _bind(descriptor, 3, archive)
    fields = _fields(3)
    result = _evaluate(binding, fields)
    binding.close()
    archive.close()
    native = "full" if outputs == "full" else "total_current"
    schema = archive_module.record_serializer("hacc", native, escaped=True)
    assert schema.version == 2
    with open_tdse_archive(tmp_path / "a.h5") as reader:
        (evaluation,) = reader.evaluations()
        assert evaluation.complete and evaluation.outcome == "returned"
        for index, raw in enumerate(fake.responses):
            assert evaluation.chunks[index].serializer == schema.serializer
            stored: Any = reader.raw(evaluation, index)
            assert_array_equal(stored["escaped_norm"], raw.escaped_norm, strict=True)
            assert stored["escaped_radius"] == raw.escaped_radius
        assert evaluation.continuation is not None
        record = dict(evaluation.continuation)
    assert result.escaped_norm is not None
    expected = continuation_node_record(fields, result.escaped_norm, descriptor)
    bound = record.pop("neglected_current_bound_at_window_end")
    assert record == expected
    _, driven = _driven(descriptor, fields)
    _, total = manufactured_currents(driven, descriptor.spacing)
    assert bound == list(fake.bound_scale * np.max(np.abs(total), axis=1))
    assert record["norm_at_window_end"] == list(manufactured_norm(driven)[:, -1])


def test_a_held_source_keeps_the_first_serializer_and_no_node_record(fake, tmp_path):
    descriptor = _descriptor(preset_basis(1), "none")
    archive = writer(tmp_path / "a.h5", outputs="required")
    binding: Any = _bind(descriptor, 2, archive)
    _evaluate(binding, _fields(2))
    binding.close()
    archive.close()
    schema = archive_module.record_serializer("hacc", "total_current")
    assert schema.version == 1
    with open_tdse_archive(tmp_path / "a.h5") as reader:
        (evaluation,) = reader.evaluations()
        assert evaluation.continuation is None
        assert evaluation.chunks[0].serializer == schema.serializer
        assert "escaped_norm" not in reader.raw(evaluation, 0)


@pytest.mark.parametrize("outputs", ["required", "full"])
def test_the_sae_archive_keeps_the_norm_under_either_record(sae, tmp_path, outputs):
    descriptor = sae_descriptor("tdse_native", window=_window("escaped_electrons"))
    archive = writer(tmp_path / "a.h5", outputs=outputs)
    binding: Any = _bind(descriptor, 2, archive)
    fields = _fields(2)
    result = _evaluate(binding, fields)
    binding.close()
    archive.close()
    full = outputs == "full"
    schema = archive_module.record_serializer(
        "sae", "full" if full else "total_current", escaped=True
    )
    # The full record already stores the norm, as ``outside``, and the plasma's
    # radius, so it keeps its first serializer; the binding reads it from there.
    assert schema.version == (1 if full else 2)
    span, driven = _driven(descriptor, fields)
    assert_array_equal(result.escaped_norm[:, span], sae_norm(driven), strict=True)
    with open_tdse_archive(tmp_path / "a.h5") as reader:
        (evaluation,) = reader.evaluations()
        assert evaluation.chunks[0].serializer == schema.serializer
        stored: Any = reader.raw(evaluation, 0)
        norm = stored["outside"] if full else stored["escaped_norm"]
        radius = stored["plasma"]["radius"] if full else stored["escaped_radius"]
        assert_array_equal(norm, sae_norm(driven), strict=True)
        assert radius == 1e-9
        assert evaluation.continuation is not None


def test_a_record_without_the_norm_cannot_be_archived_as_continued(fake, tmp_path):
    # The record is stored before its validation, so the archive is what refuses.
    descriptor = _descriptor(preset_basis(1))
    archive = writer(tmp_path / "a.h5", outputs="required")
    binding: Any = _bind(descriptor, 1, archive)
    fake.failure = "escaped_missing"
    with pytest.raises(BackendError, match="reports the escaped norm") as error:
        _evaluate(binding, _fields(1))
    notes = "\n".join(error.value.__notes__)
    assert "cannot serialize raw.escaped_norm: the record has no such field" in notes
    binding.close()
    archive.close()


# --- the warning of a window that ends too early (SEP 60, Q4) -------------------------


def _plateau_end(descriptor):
    """Return the index of the plateau's last sample, on the lattice."""
    _, low, high, _ = descriptor.atomic_window.gate
    times = lattice_times(descriptor.samples, descriptor.spacing)
    return int(np.flatnonzero((times >= low) & (times <= high))[-1])


def _rising(descriptor, rises, sizes=None):
    """Return a norm law: flat to the plateau's end, then up by ``rises`` of the end."""
    window = descriptor.atomic_window
    turn = _plateau_end(descriptor) - window.first
    sizes = [1e-3] * len(rises) if sizes is None else sizes

    def law(fields):
        norm = np.zeros_like(fields)
        for row, (rise, size) in enumerate(zip(rises, sizes, strict=True)):
            norm[row, 1:] = size * (1 - rise)
            norm[row, turn + 1 :] = np.linspace(
                size * (1 - rise), size, fields.shape[1] - turn - 1
            )
        return norm

    return law


def _late(descriptor, shares):
    """Return fields of one on the plateau and ``shares`` after it, row by row."""
    fields = np.ones((len(shares), _N))
    for row, share in enumerate(shares):
        fields[row, _plateau_end(descriptor) + 1 :] = share
    return fields


def _flags(binding) -> dict[str, Any]:
    """Return the diagnostics the binding has warned of, by name."""
    record: Any = binding.metadata()["continuation"]
    assert list(record) == ["flags", "norm_rise"]
    return record["flags"]


def _mean_rise(binding) -> dict[str, Any]:
    """Return the mean ``D_1`` the binding holds and the evaluations it is over."""
    record: Any = binding.metadata()["continuation"]
    return record["norm_rise"]


def _quiet(binding, fields):
    with warnings.catch_warnings():
        warnings.simplefilter("error", TDSEContinuationWarning)
        return _evaluate(binding, fields)


_CALM = 0.5 * tdse.CONTINUATION_LATE_FIELD_LIMIT


@pytest.fixture
def span(monkeypatch):
    """Shorten the span of the norm rise's mean, so that few evaluations fill it."""
    monkeypatch.setattr(tdse, "CONTINUATION_NORM_RISE_EVALUATIONS", 8)
    return 8


class _Run:
    """Evaluations of one binding, each on a field no earlier one had."""

    def __init__(self, binding, descriptor, shares):
        self._binding = binding
        self._pattern = _late(descriptor, shares)
        self._made = 0

    def field(self):
        # A new size is a new evaluation and leaves the late field's ratio as it was.
        self._made += 1
        return self._made * self._pattern

    def quietly(self, count):
        for _ in range(count):
            _quiet(self._binding, self.field())


def test_a_norm_still_rising_in_the_taper_is_warned_of_once(fake):
    # The one test over the span a run has; the others shorten it.
    span = tdse.CONTINUATION_NORM_RISE_EVALUATIONS
    assert span == 128
    descriptor = _descriptor(preset_basis(1))
    rise = 1.25 * tdse.CONTINUATION_NORM_RISE_LIMIT
    fake.norm = _rising(descriptor, [rise])
    binding = _bind(descriptor, n_nodes=1)
    run = _Run(binding, descriptor, [_CALM])
    # The mean is not judged before it is over the whole of its span.
    run.quietly(span - 1)
    assert _flags(binding) == {}
    assert _mean_rise(binding)["evaluations"] == span - 1
    assert _mean_rise(binding)["mean"] == pytest.approx(rise, rel=1e-12)
    with pytest.warns(TDSEContinuationWarning, match="still ionising") as caught:
        _evaluate(binding, run.field())
    assert len(caught) == 1
    message = str(caught[0].message)
    assert f"over the last {span} atomic evaluations" in message
    assert "lengthen TDSEAtomicWindow" in message
    # Once per run: a later evaluation over the limit is silent.
    run.quietly(1)
    flags = _flags(binding)
    assert list(flags) == ["norm_rise"]
    assert flags["norm_rise"]["value"] == pytest.approx(rise, rel=1e-12)
    assert flags["norm_rise"]["limit"] == tdse.CONTINUATION_NORM_RISE_LIMIT
    assert flags["norm_rise"]["z"] == 0.1
    assert _mean_rise(binding)["evaluations"] == span
    binding.close()


def test_the_norm_s_rise_is_a_mean_over_the_nodes_weighted_by_their_norm(fake, span):
    descriptor = _descriptor(preset_basis(1))
    limit = tdse.CONTINUATION_NORM_RISE_LIMIT
    # One node in two is four times over the limit. Where it holds a tenth of the
    # other's norm, 4/11 of the limit arrived through the taper; where it holds ten
    # times the other's, 40/11.
    fake.norm = _rising(descriptor, [0.0, 4 * limit], [0.1, 0.01])
    binding = _bind(descriptor, n_nodes=2)
    _Run(binding, descriptor, [_CALM] * 2).quietly(span)
    assert _flags(binding) == {}
    assert _mean_rise(binding)["mean"] == pytest.approx(4 / 11 * limit, rel=1e-12)
    binding.close()

    fake.norm = _rising(descriptor, [0.0, 4 * limit], [0.01, 0.1])
    binding = _bind(descriptor, n_nodes=2)
    run = _Run(binding, descriptor, [_CALM] * 2)
    run.quietly(span - 1)
    with pytest.warns(TDSEContinuationWarning, match="still ionising"):
        _evaluate(binding, run.field())
    value = _flags(binding)["norm_rise"]["value"]
    assert value == pytest.approx(40 / 11 * limit, rel=1e-12)
    binding.close()


def test_the_norm_s_rise_is_a_mean_over_the_last_evaluations_only(fake, span):
    descriptor = _descriptor(preset_basis(1))
    limit = tdse.CONTINUATION_NORM_RISE_LIMIT
    binding = _bind(descriptor, n_nodes=1)
    run = _Run(binding, descriptor, [_CALM])
    # A long start with no rise does not hide a rise that comes later: at twice the
    # limit, the mean passes it when more than half of the span has the rise.
    fake.norm = _rising(descriptor, [0.0])
    run.quietly(2 * span)
    fake.norm = _rising(descriptor, [2 * limit])
    under = span // 2 - 1
    run.quietly(under)
    assert _mean_rise(binding)["mean"] == pytest.approx(
        2 * limit * under / span, rel=1e-12
    )
    # One more brings the mean to the limit within rounding, the next past it.
    with pytest.warns(TDSEContinuationWarning, match="still ionising") as caught:
        _evaluate(binding, run.field())
        _evaluate(binding, run.field())
    assert len(caught) == 1
    binding.close()


def test_a_rise_and_a_fall_of_the_norm_offset_each_other(fake, span):
    # While a field is on, norm crosses the closure sphere both ways: evaluations
    # that scatter about a small mean are not a window that ends too early.
    descriptor = _descriptor(preset_basis(1))
    limit = tdse.CONTINUATION_NORM_RISE_LIMIT
    binding = _bind(descriptor, n_nodes=1)
    run = _Run(binding, descriptor, [_CALM])
    for _ in range(span):
        fake.norm = _rising(descriptor, [3 * limit])
        run.quietly(1)
        fake.norm = _rising(descriptor, [-2 * limit])
        run.quietly(1)
    assert _flags(binding) == {}
    assert _mean_rise(binding)["mean"] == pytest.approx(0.5 * limit, rel=1e-12)
    binding.close()


def test_a_field_still_strong_after_the_plateau_is_warned_of_once(fake):
    descriptor = _descriptor(preset_basis(1))
    fake.norm = _rising(descriptor, [0.0])
    binding = _bind(descriptor, n_nodes=1)
    share = 1.25 * tdse.CONTINUATION_LATE_FIELD_LIMIT
    # The field's diagnostic is judged at every evaluation, the first too.
    with pytest.warns(TDSEContinuationWarning, match="inside the pulse") as caught:
        _evaluate(binding, _late(descriptor, [share]))
    assert len(caught) == 1
    _quiet(binding, 2 * _late(descriptor, [share]))
    flags = _flags(binding)
    assert list(flags) == ["late_field_peak"]
    assert flags["late_field_peak"]["value"] == pytest.approx(share, rel=1e-12)
    binding.close()


def test_both_diagnostics_are_warned_of_in_one_evaluation(fake, span):
    descriptor = _descriptor(preset_basis(1))
    fake.norm = _rising(descriptor, [2 * tdse.CONTINUATION_NORM_RISE_LIMIT])
    binding = _bind(descriptor, n_nodes=1)
    _Run(binding, descriptor, [_CALM]).quietly(span - 1)
    with pytest.warns(TDSEContinuationWarning) as caught:
        _evaluate(binding, _late(descriptor, [1.0]))
    assert len(caught) == 2
    assert sorted(_flags(binding)) == ["late_field_peak", "norm_rise"]
    binding.close()


def test_a_window_inside_both_limits_is_not_warned_of(fake, span):
    descriptor = _descriptor(preset_basis(1))
    fake.norm = _rising(descriptor, [0.8 * tdse.CONTINUATION_NORM_RISE_LIMIT] * 2)
    binding = _bind(descriptor, n_nodes=2)
    shares = [0.8 * tdse.CONTINUATION_LATE_FIELD_LIMIT] * 2
    _Run(binding, descriptor, shares).quietly(span + 1)
    assert _flags(binding) == {}
    binding.close()


def test_no_evaluation_holds_a_mean_of_nothing(fake):
    binding = _bind(_descriptor(preset_basis(1)), n_nodes=1)
    assert _flags(binding) == {}
    assert _mean_rise(binding) == {"mean": None, "evaluations": 0}
    binding.close()


def test_a_node_that_carries_none_of_the_term_is_not_judged(fake):
    descriptor = _descriptor(preset_basis(1))
    binding = _bind(descriptor, n_nodes=2)
    half = 0.5 * tdse.CONTINUATION_NORM_RISE_LIMIT
    # The second node's norm rose wholly in the taper and its field stays on, but it
    # holds less than the judged share of the first node's norm.
    below = 0.5 * tdse.CONTINUATION_NODE_SHARE * 0.1
    assert below > tdse.CONTINUATION_NORM_FLOOR
    fake.norm = _rising(descriptor, [half, 1.0], [0.1, below])
    _quiet(binding, _late(descriptor, [_CALM, 1.0]))
    # It is no part of the mean either, where it would have added an eighth.
    assert _mean_rise(binding)["mean"] == pytest.approx(half, rel=1e-12)
    # At twice the share its field is judged, and its rise is in the mean.
    fake.norm = _rising(descriptor, [half, 1.0], [0.1, 4 * below])
    with pytest.warns(TDSEContinuationWarning, match="inside the pulse") as caught:
        _evaluate(binding, 2 * _late(descriptor, [_CALM, 1.0]))
    assert len(caught) == 1
    both = (half * 0.1 + 4 * below) / (0.1 + 4 * below)
    assert _mean_rise(binding)["mean"] == pytest.approx(0.5 * (half + both), rel=1e-12)
    binding.close()


def test_an_atom_that_frees_nothing_is_not_judged(fake):
    descriptor = _descriptor(preset_basis(1))
    fake.norm = np.zeros_like
    binding = _bind(descriptor, n_nodes=1)
    _quiet(binding, _late(descriptor, [1.0]))
    assert _flags(binding) == {}
    assert _mean_rise(binding)["evaluations"] == 0
    binding.close()


@pytest.mark.parametrize("size", [-3.4e-9, 7e-9])
def test_a_norm_at_the_provider_s_drift_is_not_judged(fake, size):
    # The argon preset's norm drifts by a few 1e-9 of either sign where nothing is
    # freed (SEP 60, Phase 2). Such a node has no escaped electrons to judge, even
    # when it holds the evaluation's largest norm.
    descriptor = _descriptor(preset_basis(1))
    fake.norm = _rising(descriptor, [1.0, 1.0], [size, 0.5 * size])
    binding = _bind(descriptor, n_nodes=2)
    _quiet(binding, _late(descriptor, [1.0, 1.0]))
    assert _flags(binding) == {}
    assert _mean_rise(binding)["evaluations"] == 0
    binding.close()


def test_the_absolute_floor_is_where_a_node_starts_to_be_judged(fake):
    descriptor = _descriptor(preset_basis(1))
    binding = _bind(descriptor, n_nodes=1)
    fake.norm = _rising(descriptor, [1.0], [0.5 * tdse.CONTINUATION_NORM_FLOOR])
    _quiet(binding, _late(descriptor, [1.0]))
    assert _mean_rise(binding)["evaluations"] == 0
    fake.norm = _rising(descriptor, [1.0], [2 * tdse.CONTINUATION_NORM_FLOOR])
    with pytest.warns(TDSEContinuationWarning, match="inside the pulse"):
        _evaluate(binding, 2 * _late(descriptor, [1.0]))
    assert _mean_rise(binding) == {"mean": pytest.approx(1.0), "evaluations": 1}
    binding.close()


def test_a_node_with_no_field_on_the_plateau_has_no_late_field_ratio(fake):
    descriptor = _descriptor(preset_basis(1))
    fake.norm = _rising(descriptor, [0.0])
    binding = _bind(descriptor, n_nodes=1)
    fields = np.zeros((1, _N))
    fields[0, _plateau_end(descriptor) + 1 :] = 1.0
    result = _quiet(binding, fields)
    record = continuation_node_record(fields, result.escaped_norm, descriptor)
    assert record["late_field_peak"] == [None]
    assert _flags(binding) == {}
    binding.close()


def test_a_held_source_records_no_continuation_flags(fake):
    binding = _bind(_descriptor(preset_basis(1), continuation="none"), n_nodes=1)
    _quiet(binding, _fields(1))
    assert "continuation" not in binding.metadata()
    binding.close()
