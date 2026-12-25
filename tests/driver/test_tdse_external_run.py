# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run with an external atom (SEP 64 section 7: V1, V7, V10, V11).

The same manufactured law reaches a run by three routes: a factory in a real worker, a
law in this process, and the manufactured haCC provider's own response.
"""

import dataclasses
import hashlib
import json
import math
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from tests import external_atoms
from tests.external_atoms import external_response, factory_atom, law_atom
from tests.hacc_cases import HELD_WINDOW, alpha_law, install, plain

import solprop.driver.tdse_consistency as consistency
from driver.test_tdse_hacc_run import _simulation as hacc_simulation
from solprop.driver._scan_run import _Job, _Options, _Work
from solprop.driver.atomic_provider import AtomicResponse, optmat_first_order
from solprop.driver.executors import Local, Pool
from solprop.driver.scan import Scan, run_scan
from solprop.driver.tdse_consistency import check_consistency, protocol_field
from solprop.exceptions import (
    BackendError,
    DriverError,
    OutputError,
    ResponseBudgetError,
    TDSEConsistencyError,
    TDSEConsistencyWarning,
    TDSECostWarning,
    TDSEDomainWarning,
    TDSEUnqualifiedModelWarning,
)
from solprop.nonlinear.tdse import (
    ExternalAtom,
    TDSEAtomicWindow,
    TDSEConsistency,
    TDSEExecution,
)
from solprop.output import open_file, read_resume_state

pytestmark = pytest.mark.medium

_LAMBDA = 800e-9


@pytest.fixture(autouse=True)
def cache(monkeypatch, tmp_path):
    monkeypatch.setenv("SOLPROP_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("SOLPROP_FFTW_PLAN", "estimate")
    return tmp_path / "cache" / "tdse-consistency"


def _simulation(atom, *, window: Any = "auto", limit=1000, trust=False, **changes):
    response = external_response(
        atom,
        atomic_window=window,
        **{
            name: changes.pop(name)
            for name in ("target", "consistency", "max_atomic_step")
            if name in changes
        },
    )
    return hacc_simulation(
        tdse=response,
        tdse_execution=TDSEExecution(
            max_atomic_calls=limit, trust_declared_identity=trust
        ),
        **changes,
    )


def _run(simulation, output=None, **kwargs) -> Any:
    with warnings.catch_warnings():
        for quiet in (TDSECostWarning, TDSEDomainWarning, TDSEUnqualifiedModelWarning):
            warnings.simplefilter("ignore", quiet)
        return simulation.run(output, progress="none", **kwargs)


def _tdse(output):
    return plain(output.outcome.execution)["tdse"]


def _assert_one_run(outputs) -> None:
    """Assert that the runs took the same steps and saved the same fields, exactly.

    A structural contract, not an accuracy claim (SEP 64 section 7, V1). The routes
    differ only in how the law's arrays reach the binding, which copies them without
    loss; everything after that is one build's code on the same inputs. A change of
    rounding or contraction moves every route alike, so a difference in the last bit
    is a route that changed its data or its steps.
    """
    first, *others = outputs
    positions = [plane.z for plane in first.planes()]
    accepted = plain(first.outcome.logical_calls)["accepted_steps"]
    # The entrance and every accepted step are saved, so these are all the positions.
    assert len(positions) == accepted + 1
    field = first.fields(convention="fft")
    assert np.any(field[-1] != field[0])
    for other in others:
        assert [plane.z for plane in other.planes()] == positions
        assert_array_equal(other.fields(convention="fft"), field)


# --- V1: three routes, one law --------------------------------------------------------


@pytest.mark.parametrize("backend", ["numpy_ref", "native"])
@pytest.mark.parametrize("window", ["auto", None], ids=["window", "full"])
def test_one_law_gives_one_field_by_all_three_routes(monkeypatch, backend, window):
    outputs = []
    for atom, law in (
        (factory_atom(), None),
        (law_atom(), external_atoms.law()),
    ):
        output = _run(_simulation(atom, window=window, backend=backend, tdse_law=law))
        record = _tdse(output)
        assert record["consistency"]["outcome"] == "passed"
        assert record["external"]["form"] == atom.form
        assert plain(output.outcome.atomic_calls)["diagnostic_calls"] == 3
        outputs.append(output)
    fake = install(monkeypatch)
    fake.response = alpha_law(1.02, lambda5=external_atoms.LAMBDA5)
    held = None if window is None else HELD_WINDOW
    outputs.append(_run(hacc_simulation(atomic_window=held, backend=backend)))
    _assert_one_run(outputs)
    # A factory, a law and a haCC model are different runs, whatever they return.
    assert len({output.metadata.configuration_hash() for output in outputs}) == 3


@pytest.mark.parametrize("backend", ["numpy_ref", "native"])
def test_one_law_gives_one_field_at_two_modes_with_its_escaped_norm(
    monkeypatch, backend
):
    """The joint test with SEP 63, and V13's three routes in whole runs."""
    keywords = {
        "modes": 2,
        "radial_rule": "gauss",
        "n_r": 8,
        "backend": backend,
        "trange": 60e-15,
    }
    window = TDSEAtomicWindow(40e-15, 5e-15)
    outputs = []
    for atom, law in (
        (factory_atom("make_counting", escaped_norm=True), None),
        (law_atom(escaped_norm=True), external_atoms.counting()),
    ):
        assert external_response(atom, atomic_window=window).atomic_window == (
            dataclasses.replace(window, continuation="escaped_electrons")
        )
        output = _run(_simulation(atom, window=window, tdse_law=law, **keywords))
        record = _tdse(output)
        assert "norm_rise" in record["continuation"]
        assert record["group_delays"]
        outputs.append(output)
    fake = install(monkeypatch)
    fake.response = alpha_law(1.02, lambda5=external_atoms.LAMBDA5)
    output = _run(hacc_simulation(atomic_window=window, **keywords))
    assert "continuation" in _tdse(output)
    outputs.append(output)
    field = output.fields(convention="fft")
    assert field.shape[1] == 2 and np.all(np.any(field[-1] != 0, axis=-1))
    _assert_one_run(outputs)


# --- V7: resume -----------------------------------------------------------------------


@pytest.fixture
def module(monkeypatch, tmp_path):
    """Write an importable factory module with a table beside it."""
    directory = tmp_path / "atoms"
    directory.mkdir()
    monkeypatch.syspath_prepend(directory)

    def write(comment="first", table="one"):
        (directory / "table.txt").write_text(table)
        (directory / "resumed_atom.py").write_text(
            f"# {comment}\n"
            "from pathlib import Path\n"
            "import external_atoms\n"
            "def make():\n"
            "    table = Path(__file__).with_name('table.txt').read_text()\n"
            "    return external_atoms.make(model_digest=table)\n"
        )

    write()
    return write


def _capped(atom, path, limit, **changes):
    """Run into a cap of atomic calls, leaving a checkpoint."""
    with pytest.raises(ResponseBudgetError):
        _run(_simulation(atom, limit=limit, **changes), path)
    return read_resume_state(path)


def _assert_resumed(path, uninterrupted, diagnostics):
    final = read_resume_state(path)
    assert final.outcome is not None and final.outcome.status == "complete"
    calls = plain(final.outcome.atomic_calls)
    logical = plain(final.outcome.logical_calls)
    assert calls["diagnostic_calls"] == diagnostics
    assert calls["attempted"] == diagnostics + logical["startup"] + logical["predictor"]
    whole = uninterrupted.fields(convention="fft")[-1]
    with open_file(path) as saved:
        last = saved.fields(convention="fft")[-1]
    assert_allclose(last, whole, rtol=0, atol=1e-12 * np.max(np.abs(whole)))
    return _record(path)


def _record(path):
    outcome = read_resume_state(path).outcome
    assert outcome is not None
    return plain(outcome.execution)["tdse"]["external"]


def test_a_factory_run_resumes_while_its_module_and_data_are_the_same(module, tmp_path):
    atom = factory_atom(factory="resumed_atom:make")
    whole = _run(_simulation(atom))
    path = tmp_path / "run.h5"
    first = _capped(atom, path, 6)
    assert first.outcome is not None and first.outcome.status == "budget_exhausted"
    # The check was cached by the uninterrupted run, so neither start repeats it.
    _run(_simulation(atom), path, resume=True)
    record = _assert_resumed(path, whole, 0)
    assert record["resumed"] == {"module_sha256": "equal", "model_digest": "equal"}


@pytest.mark.filterwarnings("ignore:external atom .* a user's own model")
@pytest.mark.parametrize(
    ("change", "named"),
    [({"comment": "second"}, "module_sha256"), ({"table": "two"}, "model_digest")],
)
def test_a_changed_factory_refuses_to_resume_unless_it_is_trusted(
    module, tmp_path, change, named
):
    atom = factory_atom(factory="resumed_atom:make")
    path = tmp_path / "run.h5"
    _capped(atom, path, 9)
    module(**change)
    with pytest.raises(DriverError, match=f"{named} changed since"):
        _run(_simulation(atom), path, resume=True)
    with pytest.warns(TDSEUnqualifiedModelWarning, match=f"{named} changed since"):
        _simulation(atom, trust=True).run(path, progress="none", resume=True)
    assert _record(path)["resumed"][named] == "differs"


def test_a_law_s_run_resumes_only_on_its_user_s_word(tmp_path):
    atom, law = law_atom(), external_atoms.law()
    whole = _run(_simulation(atom, tdse_law=law))
    path = tmp_path / "run.h5"
    _capped(atom, path, 9, tdse_law=law)
    with pytest.raises(DriverError, match="only by the string 'manufactured-1'"):
        _run(_simulation(atom, tdse_law=law), path, resume=True)
    _run(_simulation(atom, tdse_law=law, trust=True), path, resume=True)
    # Never cached: three calls at each start.
    record = _assert_resumed(path, whole, 6)
    assert record["resumed"] == {"source_sha256": "equal"}
    # A finished file opens without the word, and without another call.
    _run(_simulation(atom, tdse_law=law), path, resume=True)


@pytest.mark.filterwarnings("ignore:external atom .* a user's own model")
def test_a_law_with_another_text_resumes_with_a_warning(tmp_path):
    atom, sound = law_atom(), external_atoms.law()
    path = tmp_path / "run.h5"
    _capped(atom, path, 9, tdse_law=sound)

    def rewritten(fields, spacing):
        return sound(fields, spacing)

    simulation = _simulation(atom, tdse_law=rewritten, trust=True)
    with pytest.warns(TDSEUnqualifiedModelWarning, match="source_sha256 changed"):
        simulation.run(path, progress="none", resume=True)
    assert _record(path)["resumed"] == {"source_sha256": "differs"}


def test_a_law_without_text_and_another_declaration(tmp_path):
    atom = law_atom()
    space = {"law": external_atoms.law()}
    exec("def made(fields, spacing): return law(fields, spacing)", space)
    path = tmp_path / "run.h5"
    _capped(atom, path, 9, tdse_law=space["made"])
    assert _record(path)["observed"]["source_sha256"] is None
    # Another declared string is another configuration, refused by its hash.
    other = ExternalAtom("manufactured-2", form="law", closed_current=True, source="x")
    with pytest.raises(OutputError):
        _run(_simulation(other, tdse_law=space["made"], trust=True), path, resume=True)
    _run(_simulation(atom, tdse_law=space["made"], trust=True), path, resume=True)
    assert _record(path)["resumed"] == {"source_sha256": "unavailable"}


# --- V10: where a law may not go ------------------------------------------------------


def _law_point(point):
    del point
    return _simulation(law_atom(), tdse_law=external_atoms.law(), step_planes=0)


def test_a_law_s_scan_runs_on_the_local_executor_only(tmp_path, caplog):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TDSEDomainWarning)
        warnings.simplefilter("ignore", TDSEUnqualifiedModelWarning)
        for executor, name in ((Local(), "local"), (Pool(1), "pool")):
            result = run_scan(
                Scan(name, base_seed=1, index=[0]),
                _law_point,
                executor=executor,
                output=tmp_path / f"{name}.h5",
                progress="none",
            )
            expected = "done" if name == "local" else "failed"
            assert result.status.tolist() == [expected]
    assert "form='factory'" in caplog.text
    # The refusal itself, which the pool raises in its own process.
    work = _Work(_law_point, _Options((), "none", (), "none"), "worker")
    with pytest.raises(DriverError, match="on the Local executor only"):
        work.simulation(_Job(Scan("worker", base_seed=1, index=[0]).point(0)))


# --- V11: the gate --------------------------------------------------------------------


def _check(law, atom=None, **changes) -> Any:
    execution = changes.pop("execution", TDSEExecution())
    refresh = changes.pop("refresh", False)
    atom = law_atom() if atom is None else atom
    return check_consistency(
        external_response(atom, **changes),
        execution,
        reference_wavelength=_LAMBDA,
        law=law,
        refresh=refresh,
    )


def _remainder(shape, material="He", k1=1.0):
    """Return a law of the gas's first order and ``shape(fields, first)``."""

    def evaluate(fields, spacing):
        first = optmat_first_order(fields, spacing, material) / k1
        return AtomicResponse(
            total_current=first + shape(fields, first), first_order_current=first
        )

    return evaluate


def _peak():
    _, drive = protocol_field(_LAMBDA)
    return float(np.max(np.abs(drive)))


def _polynomial(function):
    """Return a remainder whose size is ``function(x)`` of a row's peak amplitude."""
    peak = _peak()

    def shape(fields, first):
        amplitude = np.max(np.abs(fields), axis=1, keepdims=True) / peak
        scale = np.where(amplitude > 0, amplitude, 1.0)
        return 1e-3 * function(amplitude) * first / scale

    return shape


def test_the_reference_is_the_declared_target_s_gas():
    def nothing(fields, first):
        del first
        return 0 * fields

    for target, material in (("helium", "He"), ("argon", "Ar")):
        result = _check(_remainder(nothing, material), target=target)
        assert result.outcome == "passed" and result.model == law_atom().label
        assert result.reduction.deviation < 1e-6
        # A linear atom has no remainder to scale.
        assert result.currents["remainder"] == "inconclusive"
        assert result.currents["remainder_ratio"] is None
    refused = _check(_remainder(nothing, "Ar"), target="helium")
    assert refused.outcome == "refused" and refused.currents["refused"] == []


@pytest.mark.parametrize(
    ("function", "ratio"),
    [
        (lambda x: x**3, 1 / 8),
        (lambda x: x**3 - 0.9 * x**5, (1 / 8 - 0.9 / 32) / 0.1),
        (lambda x: x**3 - x / 4, 0.0),
    ],
)
def test_the_remainder_s_scaling_is_recorded_and_never_refused(function, ratio):
    result = _check(_remainder(_polynomial(function)))
    assert result.outcome == "passed"
    assert result.currents["remainder"] == "recorded"
    assert result.currents["remainder_ratio"] == pytest.approx(ratio, abs=1e-6)


def test_a_small_linear_leak_under_a_cubic_is_the_stated_blind_spot():
    cubic = _polynomial(lambda x: x**3)

    def leaking(fields, first):
        return 0.01 * first + 100 * cubic(fields, first)

    assert _check(_remainder(leaking)).outcome == "passed"


def _impure(fields, spacing):
    """A first order with a cubic part, 1e-5 of it at the protocol's peak."""
    first = optmat_first_order(fields, spacing, "He")
    first = first * (1 + 1e-5 * (fields / _peak()) ** 2)
    return AtomicResponse(total_current=first, first_order_current=first)


def _batched(reduce):
    """Return a law whose rows are scaled by one amplitude of the batch."""

    def evaluate(fields, spacing):
        first = optmat_first_order(fields, spacing, "He")
        amplitude = np.max(np.abs(fields), axis=1)
        return AtomicResponse(
            total_current=first * (1 + 1e-3 * reduce(amplitude) / _peak()),
            first_order_current=first,
        )

    return evaluate


@pytest.mark.parametrize(
    ("law", "refused", "words"),
    [
        (_impure, "homogeneity", "not linear in the field"),
        (_batched(np.max), "row_independence", "the other rows of its call"),
        (_batched(np.min), "row_independence", "the other rows of its call"),
    ],
)
def test_a_bad_first_order_or_a_batched_law_is_refused(law, refused, words):
    result = _check(law)
    assert result.outcome == "refused" and result.currents["refused"] == [refused]
    assert result.currents[refused] > result.currents[f"{refused}_limit"]
    with pytest.raises(TDSEConsistencyError, match=words) as caught:
        consistency.apply_outcome(result)
    assert "these bounds are fixed" in str(caught.value)
    # In a run it stops before any propagation call.
    with pytest.raises(TDSEConsistencyError, match=words):
        _run(_simulation(law_atom(), tdse_law=law))
    skipped = TDSEConsistency(enforce=False)
    with pytest.warns(TDSEConsistencyWarning, match="skipped"):
        output = _run(_simulation(law_atom(), tdse_law=law, consistency=skipped))
    assert plain(output.outcome.atomic_calls)["diagnostic_calls"] == 0


def test_an_infinite_figure_is_recorded_as_none_and_named():
    one, zero = np.ones(4), np.zeros(4)
    record: Any = consistency._currents_record(
        (one, zero), (np.stack([one, one]), np.stack([one, zero])), (one, one)
    )
    assert record["homogeneity"] is None and "homogeneity" in record["refused"]
    assert record["row_independence"] == 0.0
    assert json.loads(json.dumps(record)) == record
    result = _check(external_atoms.law())
    broken = dataclasses.replace(result, currents=record, outcome="refused")
    assert "= infinite, above 1e-08" in consistency.describe(broken)
    assert consistency._relative(zero, zero) == 0.0
    assert math.isinf(consistency._relative(one, zero))


def test_an_atom_without_a_response_is_invalid_and_uncached(cache):
    def silent(fields, spacing):
        del spacing
        return AtomicResponse(total_current=0 * fields, first_order_current=0 * fields)

    result = _check(silent)
    assert result.outcome == "invalid"
    assert not list(cache.glob("*.json"))


def test_a_factory_s_check_is_cached_under_everything_that_affects_it(module, cache):
    atom = factory_atom(factory="resumed_atom:make")
    first = _check(None, atom)
    assert first.outcome == "passed" and not first.from_cache
    assert first.ledger.diagnostic_calls == 3
    again = _check(None, atom)
    assert again.from_cache and again.ledger.diagnostic_calls == 0
    assert again.currents == first.currents and "currents" not in again.computed
    assert "currents" in again.to_record()
    keys = {first.cache_key}
    keys.add(_check(None, atom, max_atomic_step=2e-18).cache_key)
    module(comment="second")
    keys.add(_check(None, atom).cache_key)
    module(comment="second", table="two")
    keys.add(_check(None, atom).cache_key)
    assert len(keys) == len(list(cache.glob("*.json"))) == 4
    assert not _check(None, atom, refresh=True).from_cache
    # An entry without its currents is not one.
    for path in cache.glob("*.json"):
        entry = json.loads(path.read_text())
        del entry["computed"]["currents"]
        path.write_text(json.dumps(entry))
    assert not _check(None, atom).from_cache


def test_a_law_s_check_is_never_cached(cache):
    for _ in range(2):
        result = _check(external_atoms.law())
        assert result.cache_key is None and result.ledger.diagnostic_calls == 3
    assert not list(cache.glob("*.json"))


def test_three_calls_are_reserved_before_the_first():
    calls = []

    def law(fields, spacing):
        calls.append(fields.shape)
        return external_atoms.law()(fields, spacing)

    with pytest.raises(ResponseBudgetError):
        _check(law, execution=TDSEExecution(max_atomic_calls=1))
    assert calls == []
    _check(law)
    assert [rows for rows, _ in calls] == [1, 2, 1]


class _OneRow:
    """A haCC binding's diagnostic, which cannot compare rows."""

    def diagnostic_currents(self, field, spacing):
        raise NotImplementedError


def test_a_skipped_check_and_misplaced_laws(module):
    skipped = _check(external_atoms.law(), consistency=TDSEConsistency(enforce=False))
    assert skipped.outcome == "skipped" and skipped.ledger is None
    with pytest.raises(DriverError, match="needs its callable"):
        _check(None)
    response = external_response(law_atom())
    with pytest.raises(BackendError, match="needs an atomic model"):
        consistency.evaluate_external(
            None, response, reference_wavelength=_LAMBDA, computed_on={}
        )
    with pytest.raises(BackendError, match="needs its binding's rows"):
        consistency.gate_run(
            _OneRow(),
            response,
            reference_wavelength=_LAMBDA,
            provider_revision="none",
            computed_on={},
        )
    digest = hashlib.sha256(b"another module").hexdigest()
    pinned = factory_atom(factory="resumed_atom:make", module_sha256=digest)
    with pytest.raises(BackendError, match="not the declared"):
        _check(None, pinned)
