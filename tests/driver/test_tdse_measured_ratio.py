"""The measured ratio of the Kerr complement through the provider (SEP 56, check 17).

The decision itself is tested in ``test_tdse_consistency.py`` with manufactured
coefficients. These tests are of the provider call: the worker's request, its one
charged call on the run binding and on the standalone session, its failures, and a
whole run that it refuses, admits with a warning and serves from the cache.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from typing import Any

import numpy as np
import pytest
from tests import source_channel
from tests.hacc_cases import (
    FakeAngularLimit,
    FakeKerrCoefficient,
    FakeKerrProtocol,
    alpha_law,
    argon_response,
    hacc_response,
    install,
    optmat_gamma_au,
    plain,
    preset_basis,
    tiny_argon_basis,
)

from solprop.driver import tdse
from solprop.driver._source_worker import RemoteError
from solprop.driver.tdse_consistency import check_consistency
from solprop.exceptions import (
    BackendError,
    ResponseBudgetError,
    TDSEConsistencyError,
    TDSEConsistencyWarning,
    TDSEUnqualifiedModelWarning,
)
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import TDSEConsistency, TDSEExecution
from solprop.translate.tdse import TDSEDescriptor

_GRID = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 1600e-9), 10e-15)
_COMPLEMENT = {"kerr_model": "optmat_complement", "cubic_ratio": 0.4685}
_LAMBDA = 800e-9


@pytest.fixture
def fake(monkeypatch):
    # The TDCIS polarisability, 1.17 of optmat's argon: the linear check warns.
    provider = install(monkeypatch)
    provider.response = alpha_law(1 / 1.17, material="Ar")
    return provider


@pytest.fixture(autouse=True)
def cache(monkeypatch, tmp_path):
    monkeypatch.setenv("SOLPROP_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache" / "tdse-consistency"


def _bind(execution=None, **changes):
    descriptor = TDSEDescriptor.from_response(
        argon_response(**{**_COMPLEMENT, **changes}), _GRID
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TDSEUnqualifiedModelWarning)
        binding: Any = tdse.prepare_binding(
            descriptor, TDSEExecution() if execution is None else execution, 2
        )
    return binding


def _record(**changes):
    protocol = FakeKerrProtocol(_LAMBDA, 0.01, FakeAngularLimit(3, None))
    values = {"gamma_au": 588.83, "alpha_au": 11.9, "residual": 0.007}
    return FakeKerrCoefficient(**{**values, "protocol": protocol, **changes})


def test_the_binding_measures_the_coefficient_in_one_charged_call(fake, tmp_path):
    binding = _bind()
    plans = len(fake.plan_arguments)
    record = binding.kerr_coefficient(_LAMBDA)
    # The manufactured coefficient is 0.4685 of optmat's argon; the record is plain
    # data with the provider's protocol.
    assert record["gamma_au"] == pytest.approx(
        0.4685 * optmat_gamma_au("Ar", _LAMBDA), rel=1e-14
    )
    assert record["alpha_au"] == 11.9 and record["residual"] == 0.007
    assert record["protocol"]["wavelength"] == _LAMBDA
    assert record["protocol"]["samples"] == 1655
    assert set(record) == {"gamma_au", "alpha_au", "residual", "protocol"}
    # One call, on the prepared model, at the basis's step; no plan is built.
    assert fake.kerr_calls == [
        {
            "wavelength": _LAMBDA,
            "max_step_au": tiny_argon_basis().max_step_au,
            "stepper": "rk4",
            "cache": None,
        }
    ]
    assert len(fake.plan_arguments) == plans
    ledger = binding.ledger
    assert (ledger.attempted, ledger.diagnostic_calls, ledger.reserved) == (1, 1, 0)
    assert ledger.failed_calls == 0
    binding.close()
    # A helium model takes the provider's setup cache when the run names one
    # (argon TDCIS has none), and its coefficient is measured against helium's.
    directory = str(tmp_path / "hacc-cache")
    helium = TDSEDescriptor.from_response(hacc_response(preset_basis(1)), _GRID)
    cached: Any = tdse.prepare_binding(helium, TDSEExecution(hacc_cache=directory), 2)
    record = cached.kerr_coefficient(1030e-9)
    assert fake.kerr_calls[-1]["cache"] == directory
    assert fake.kerr_calls[-1]["wavelength"] == 1030e-9
    assert record["gamma_au"] == pytest.approx(
        0.4685 * optmat_gamma_au("He", 1030e-9), rel=1e-14
    )
    cached.close()


def test_the_call_limit_covers_the_measurement(fake):
    binding = _bind(TDSEExecution(max_atomic_calls=1))
    binding.kerr_coefficient(_LAMBDA)
    with pytest.raises(ResponseBudgetError, match="cannot reserve 1 calls"):
        binding.kerr_coefficient(_LAMBDA)
    assert len(fake.kerr_calls) == 1 and binding.ledger.reserved == 0
    binding.close()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {"kerr": ValueError("wavelength must lie between 400 nm and 1600 nm")},
            r"measurement failed: wavelength must lie.*\[interface\]",
        ),
        ({"kerr_function": False}, r"no hacc\.kerr_coefficient.*\[contract\]"),
        ({"kerr": {"gamma_au": 1.0}}, r"returned no Kerr coefficient record"),
        ({"kerr": FakeKerrCoefficient}, r"returned no Kerr coefficient record"),
        ({"kerr": _record(residual=-1e-3)}, r"residual of zero or more"),
        ({"kerr": _record(alpha_au="large")}, r"no finite alpha_au"),
        ({"kerr": _record(protocol=None)}, r"no protocol record"),
    ],
)
def test_a_failed_measurement_is_charged_recorded_and_ends_the_worker(
    fake, change, message
):
    binding = _bind()
    for name, value in change.items():
        setattr(fake, name, value)
    with pytest.raises(BackendError, match=message):
        binding.kerr_coefficient(_LAMBDA)
    ledger = binding.ledger
    assert (ledger.attempted, ledger.failed_calls, ledger.reserved) == (1, 1, 0)
    failure = binding.metadata()["failures"][-1]
    assert failure["purpose"] == "diagnostic"
    assert not binding._worker.alive
    binding.close()


def test_an_interrupted_measurement_is_not_a_failure(fake, monkeypatch):
    binding = _bind()

    def interrupted(kind, value=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(binding._worker, "request", interrupted)
    with pytest.raises(KeyboardInterrupt):
        binding.kerr_coefficient(_LAMBDA)
    ledger = binding.ledger
    assert (ledger.attempted, ledger.failed_calls, ledger.reserved) == (1, 0, 0)
    monkeypatch.undo()
    binding.close()


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (None, "is malformed"),
        ([588.83, 11.9, 0.007], "is malformed"),
        ({"gamma_au": math.nan}, "no finite gamma_au"),
        ({"gamma_au": True}, "no finite gamma_au"),
        ({"gamma_au": 5.0, "alpha_au": 1.0}, "no finite residual"),
        ({"gamma_au": 5.0, "alpha_au": 0.0, "residual": -0.1}, "zero or more"),
        (
            {"gamma_au": 5.0, "alpha_au": 1.0, "residual": 0.0, "protocol": [1]},
            "no protocol record",
        ),
        (
            {
                "gamma_au": 5.0,
                "alpha_au": 1.0,
                "residual": 0.0,
                "protocol": {"pump_energy": math.inf},
            },
            "not plain data",
        ),
        (
            {
                "gamma_au": 5.0,
                "alpha_au": 1.0,
                "residual": 0.0,
                "protocol": {"angular": object()},
            },
            "not plain data",
        ),
    ],
)
def test_a_malformed_coefficient_record_is_refused_by_name(reply, message):
    with pytest.raises(BackendError, match=message):
        tdse._kerr_record(reply)


def test_a_well_formed_record_is_returned_as_plain_data():
    reply = {
        "gamma_au": np.float64(588.83),
        "alpha_au": 11.9,
        "residual": 0.0,
        "protocol": {"samples": 1655, "angular": {"particle": 3, "total": None}},
        "extra": "ignored",
    }
    record = tdse._kerr_record(reply)
    assert record == {
        "gamma_au": 588.83,
        "alpha_au": 11.9,
        "residual": 0.0,
        "protocol": {"samples": 1655, "angular": {"particle": 3, "total": None}},
    }
    assert type(record["gamma_au"]) is float


def test_the_adapter_refuses_the_request_without_a_coupled_channel_model(fake):
    worker = source_channel.InProcessWorker()
    with pytest.raises(RemoteError, match="needs a haCC or TDCIS binding") as raised:
        worker.request("kerr_coefficient", {"wavelength": _LAMBDA})
    assert raised.value.type_name == "solprop.exceptions.BackendError"
    assert fake.kerr_calls == []


def test_the_standalone_check_measures_the_ratio_and_caches_it(fake):
    response = argon_response(**_COMPLEMENT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TDSEUnqualifiedModelWarning)
        warnings.simplefilter("ignore", TDSEConsistencyWarning)
        first = check_consistency(
            response, TDSEExecution(max_atomic_calls=2), reference_wavelength=_LAMBDA
        )
        assert first.ratio is not None and first.ratio.outcome == "passed"
        assert not first.ratio.from_cache
        assert first.ledger is not None and first.ledger.diagnostic_calls == 2
        again = check_consistency(
            response, TDSEExecution(), reference_wavelength=_LAMBDA
        )
        assert again.ratio is not None and again.ratio.from_cache
        assert again.ledger is not None and again.ledger.attempted == 0
        assert len(fake.kerr_calls) == 1
        # Another policy of the same model asks for no coefficient.
        native = check_consistency(
            argon_response(kerr_model="tdse_native"),
            TDSEExecution(),
            reference_wavelength=_LAMBDA,
        )
        assert native.ratio is None and len(fake.kerr_calls) == 1
        # A declared ratio the measurement contradicts is returned as refused; the
        # standalone check raises nothing.
        other = check_consistency(
            dataclasses.replace(response, cubic_ratio=0.6),
            TDSEExecution(),
            reference_wavelength=_LAMBDA,
        )
        assert other.outcome == "refused" and other.ratio is not None
        assert other.ratio.measured == pytest.approx(0.4685, rel=1e-12)


def test_a_coefficient_given_in_atomic_units_is_converted_by_the_check(fake):
    # The fake's default coefficient is built with the conversion under test, so a
    # wrong factor would cancel. Here the provider returns the number of its own
    # record for the argon preset at 800 nm, 588.83 atomic units, whatever the
    # basis: 0.46818 of optmat's 1257.71. The tolerance is 0.007 x 0.46818 =
    # 3.28e-3, so 0.4685 (3.2e-4 away) passes and 1% more (5.0e-3 away) does not.
    fake.kerr = _record(gamma_au=588.83)
    response = argon_response(**_COMPLEMENT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TDSEUnqualifiedModelWarning)
        warnings.simplefilter("ignore", TDSEConsistencyWarning)
        inside = check_consistency(
            response, TDSEExecution(), reference_wavelength=_LAMBDA
        )
        outside = check_consistency(
            dataclasses.replace(response, cubic_ratio=0.4685 * 1.01),
            TDSEExecution(),
            reference_wavelength=_LAMBDA,
        )
    assert inside.ratio is not None and outside.ratio is not None
    assert inside.ratio.measured == pytest.approx(0.46818, abs=5e-6)
    assert inside.ratio.outcome == "passed" and inside.outcome == "warned"
    assert outside.ratio.outcome == "refused" and outside.ratio.from_cache
    assert abs(outside.ratio.declared - outside.ratio.measured) > 1.5 * (
        outside.ratio.tolerance
    )


def test_a_run_is_refused_admitted_with_a_warning_and_served_from_the_cache(fake):
    from tests.driver.test_tdse_tdcis_run import _run, _simulation  # noqa: PLC0415

    # The model's coefficient is 0.25 of optmat's; the run declares 0.4685.
    fake.kerr_ratio = 0.25
    # The refusal comes alone: the linear check's warning belongs to a run that
    # goes on.
    with warnings.catch_warnings():
        warnings.simplefilter("error", TDSEConsistencyWarning)
        with pytest.raises(TDSEConsistencyError, match="measured-ratio check refused"):
            _run(_simulation(**_COMPLEMENT))
    assert len(fake.kerr_calls) == 1
    # The override admits it: the linear check's warning and the ratio's.
    with pytest.warns(TDSEConsistencyWarning) as seen:
        output = _run(
            _simulation(consistency=TDSEConsistency(ratio_rule=False), **_COMPLEMENT)
        )
    messages = [str(one.message) for one in seen]
    assert sum("kappa_1" in message for message in messages) == 1
    assert sum("measured ratio 0.25" in message for message in messages) == 1
    consistency = output.outcome.execution["tdse"]["consistency"]
    assert consistency["outcome"] == "warned"
    ratio = consistency["ratio"]
    assert ratio["outcome"] == "warned" and ratio["enforced"] is False
    # Both checks were read from the cache: the second run made no diagnostic call.
    assert ratio["from_cache"] is True and consistency["from_cache"] is True
    assert len(fake.kerr_calls) == 1
    assert plain(output.outcome.atomic_calls)["diagnostic_calls"] == 0
    assert np.all(np.isfinite(output.fields(convention="fft")))
