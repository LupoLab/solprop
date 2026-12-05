# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run argon TDCIS end to end through the real binding and a fake provider.

The fake's first-order current is the manufactured linear response of optmat argon
scaled by 1.17, the size of TDCIS's own overestimate of the static polarisability,
with a dyadic fifth-order remainder and a zero third order. A few steps of a short
capillary are propagated; nothing here is an atomic result.
"""

import json
import warnings
from typing import Any

import numpy as np
import pytest
from tests.hacc_cases import alpha_law, argon_response, install, plain

from solprop.driver import Simulation
from solprop.exceptions import (
    DriverError,
    MaterialRangeWarning,
    TDSEConsistencyError,
    TDSEConsistencyWarning,
    TDSEUnqualifiedModelWarning,
)
from solprop.nonlinear.tdse import TDSEConsistency, TDSEExecution
from solprop.output import MemoryOutput
from solprop.stats import StatsSpec

pytestmark = pytest.mark.medium

_LENGTH = 6 * 2.0**-20


@pytest.fixture(autouse=True)
def cache(monkeypatch, tmp_path):
    monkeypatch.setenv("SOLPROP_CACHE_DIR", str(tmp_path / "cache"))


@pytest.fixture
def fake(monkeypatch):
    fake = install(monkeypatch)
    # alpha_model = 1.17 alpha_optmat, so kappa_1 = 1 / 1.17 and |kappa_1 - 1| is
    # 0.145: between the default warning (0.1) and refusal (0.3) bounds. The field is
    # about 1e6 V/m, so 2^-200 E^5 stays far below the linear current.
    fake.response = alpha_law(1 / 1.17, lambda5=2.0**-200, material="Ar")
    return fake


def _simulation(**changes):
    execution = changes.pop("execution", TDSEExecution(max_atomic_calls=1000))
    response = argon_response(atomic_window="auto", **changes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        return Simulation.from_capillary(
            256e-6,
            _LENGTH,
            "Ar",
            0.1,
            wavelength=800e-9,
            wavelength_limits=(400e-9, 1.6e-6),
            trange=40e-15,
            fwhm=6e-15,
            energy=1e-12,
            modes=1,
            radial_rule="field_scale",
            n_r=2,
            noise=None,
            dz_init=2.0**-20,
            dz_max=2.0**-20,
            stats=StatsSpec(names=("energy",)),
            tdse=response,
            tdse_execution=execution,
        )


def _run(simulation) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TDSEUnqualifiedModelWarning)
        return simulation.run(MemoryOutput(), progress="none")


@pytest.mark.parametrize("kerr_model", ["optmat_cubic", "tdse_native"])
def test_an_argon_run_warns_at_the_tdcis_polarisability_and_propagates(
    fake, kerr_model
):
    with pytest.warns(TDSEConsistencyWarning, match="kappa_1") as seen:
        output = _run(_simulation(kerr_model=kerr_model))
    assert len([one for one in seen if one.category is TDSEConsistencyWarning]) == 1
    descriptor = json.loads(plain(output.metadata.tdse)["configuration_json"])
    assert descriptor["response"]["model"] == "tdcis"
    assert descriptor["response"]["basis"]["kind"] == "tdcis_argon"
    record = output.outcome.execution["tdse"]
    assert record["model"] == "tdcis"
    assert record["hacc"]["label"] == "argon TDCIS (custom)"
    consistency = record["consistency"]
    assert consistency["outcome"] == "warned"
    # |1 / 1.17 - 1|: the manufactured law is exactly linear, so the band reduction
    # recovers it to rounding (measured 1.3e-14); 1e-9 is the helium test's bound.
    assert consistency["reduction"]["deviation"] == pytest.approx(
        1 - 1 / 1.17, abs=1e-9
    )
    calls = plain(output.outcome.atomic_calls)
    assert calls["diagnostic_calls"] == 1 and calls["failed_calls"] == 0
    cubic = kerr_model == "optmat_cubic"
    orders = [arguments["shadow_order"] for arguments in fake.plan_arguments]
    # The diagnostic's one-row plan first, then the propagation plans.
    assert orders[0] == 1 and set(orders[1:]) == {3 if cubic else 1}
    assert output.metadata.backend is not None
    source = plain(output.metadata.backend.settings)["tdse_source"]
    assert source["gated"] is True
    assert source["steady_current_certificate"] <= source["certificate_limit"]
    fields = output.fields(convention="fft")
    assert np.all(np.isfinite(fields)) and output.n_saved > 1


def test_the_bounds_decide_and_a_skipped_check_makes_no_call(fake):
    refused = TDSEConsistency(warn=0.05, refuse=0.1)
    with pytest.raises(TDSEConsistencyError, match="kappa_1"):
        _run(_simulation(consistency=refused))
    with pytest.warns(TDSEConsistencyWarning, match="skipped"):
        output = _run(_simulation(consistency=TDSEConsistency(enforce=False)))
    assert output.outcome.execution["tdse"]["consistency"]["outcome"] == "skipped"
    assert plain(output.outcome.atomic_calls)["diagnostic_calls"] == 0


def test_the_setup_cache_is_refused_for_argon_before_any_work(fake, tmp_path):
    execution = TDSEExecution(max_atomic_calls=10, hacc_cache=tmp_path / "setup")
    with pytest.raises(DriverError, match="applies to haCC responses"):
        _run(_simulation(execution=execution))
    assert fake.prepared == []
