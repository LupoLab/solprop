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
from tests.hacc_cases import alpha_law, argon_response, cubic_current, install, plain

from solprop.driver import Simulation
from solprop.exceptions import (
    DriverError,
    MaterialRangeWarning,
    TDSEConsistencyError,
    TDSEConsistencyWarning,
    TDSEUnqualifiedModelWarning,
)
from solprop.nonlinear.tdse import TDSEConsistency, TDSEDriveBand, TDSEExecution
from solprop.output import MemoryOutput
from solprop.stats import StatsSpec

pytestmark = pytest.mark.medium

_LENGTH = 6 * 2.0**-20

# A pulse energy in J at which optmat's Kerr term changes the field measurably over
# the six steps: 4.4e-8 of the peak field on both backends.
_KERR_ENERGY = 1e-6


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
    backend = changes.pop("backend", "auto")
    energy = changes.pop("energy", 1e-12)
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
            energy=energy,
            modes=1,
            radial_rule="field_scale",
            n_r=2,
            noise=None,
            dz_init=2.0**-20,
            dz_max=2.0**-20,
            stats=StatsSpec(names=("energy",)),
            tdse=response,
            tdse_execution=execution,
            backend=backend,
        )


def _run(simulation) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TDSEUnqualifiedModelWarning)
        return simulation.run(MemoryOutput(), progress="none")


@pytest.mark.parametrize(
    "policy",
    [
        {"kerr_model": "optmat_cubic"},
        {"kerr_model": "tdse_native"},
        {"kerr_model": "optmat_complement", "cubic_ratio": 0.4685},
    ],
)
def test_an_argon_run_warns_at_the_tdcis_polarisability_and_propagates(fake, policy):
    kerr_model = policy["kerr_model"]
    with pytest.warns(TDSEConsistencyWarning, match="kappa_1") as seen:
        output = _run(_simulation(**policy))
    assert len([one for one in seen if one.category is TDSEConsistencyWarning]) == 1
    descriptor = json.loads(plain(output.metadata.tdse)["configuration_json"])
    assert descriptor["response"]["model"] == "tdcis"
    assert descriptor["response"]["basis"]["kind"] == "tdcis_argon"
    # The run records the policy, and the complement's ratio with it.
    assert descriptor["response"]["kerr_model"] == kerr_model
    assert descriptor["response"].get("cubic_ratio") == policy.get("cubic_ratio")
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


def test_the_models_own_cubic_is_removed_from_a_run(fake):
    # A law whose total is j1 + j3 + 2^-200 E^5, with j3 = eps0 c gamma d/dt E^3 and
    # c = 1e8, about 3e-4 of j1 at this field. With j3 reported, the remainder is
    # the fifth-order term and rounding, as for a law with no cubic at all; with j3
    # withheld (reported as zero) the remainder carries the cubic. A wrong sign of
    # j3 in the source would leave twice the cubic.
    strength, gamma = 1e8, 5.21e-53
    skip = TDSEConsistency(enforce=False)

    def final(cubic, reported):
        fake.response = alpha_law(
            1 / 1.17, cubic=cubic, lambda5=2.0**-200, material="Ar"
        )
        if reported:
            fake.third = lambda fields, spacing: cubic_current(
                fields, spacing, strength * gamma
            )
        else:
            fake.__dict__.pop("third", None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TDSEConsistencyWarning)
            output = _run(_simulation(consistency=skip))
        return np.asarray(output.fields(convention="fft"))[-1]

    plain_law = final(0.0, False)
    removed = final(strength, True)
    withheld = final(strength, False)
    effect = float(np.max(np.abs(withheld - plain_law)))
    peak = float(np.max(np.abs(plain_law)))
    # The cubic is visible: measured 1.5e-7 of the peak field over these six steps.
    assert effect > 1e-8 * peak
    # (j1 + j3) - j1 - j3 rounds at 2 ulp of j1, 1e-12 of the cubic, and the final
    # field itself rounds at a few ulp, each 7e-10 of the effect (measured 2.9e-9).
    # 1e-5 leaves three decades and is five below the error of a wrong sign.
    assert float(np.max(np.abs(removed - plain_law))) <= 1e-5 * effect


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


@pytest.mark.parametrize("backend", ["numpy_ref", "native"])
def test_a_drive_band_cuts_the_atoms_drive_alone_on_each_backend(fake, backend):
    skip = TDSEConsistency(enforce=False)

    def final(band):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TDSEConsistencyWarning)
            simulation = _simulation(consistency=skip, drive_band=band, backend=backend)
            output = _run(simulation)
        assert output.metadata.backend is not None
        assert output.metadata.backend.name == backend
        record = json.loads(plain(output.metadata.tdse)["configuration_json"])
        return np.asarray(output.fields(convention="fft"))[-1], record["response"]

    inside = TDSEDriveBand(700e-9, 600e-9)
    # A fifth order large enough to act on the field: 2^-150 E^5 is 1e-9 of the
    # linear current at about 1e6 V/m.
    fake.response = alpha_law(1 / 1.17, lambda5=2.0**-150, material="Ar")
    whole, record = final(None)
    assert "drive_band" not in record
    # The grid's last bin is at 267 nm, so every bin lies in this band's pass region.
    passed, record = final(TDSEDriveBand(200e-9, 150e-9))
    assert record["drive_band"] == {
        "pass_wavelength": 200e-9,
        "stop_wavelength": 150e-9,
    }
    np.testing.assert_array_equal(passed, whole)
    # A band inside the grid removes part of the drive, so the remainder changes.
    cut, record = final(inside)
    assert record["drive_band"]["stop_wavelength"] == 600e-9
    assert np.all(np.isfinite(cut)) and np.any(cut != whole)
    # With an exactly linear atom the remainder is zero whatever drives it, and the
    # source is optmat's Kerr term alone. That term keeps the whole field, so the
    # band changes no bit; a Kerr term formed from the atom's drive would.
    fake.response = alpha_law(1 / 1.17, material="Ar")
    linear, _ = final(None)
    banded, _ = final(inside)
    np.testing.assert_array_equal(banded, linear)
    assert np.any(linear != whole)


@pytest.mark.parametrize("backend", ["numpy_ref", "native"])
def test_a_complement_run_adds_its_share_of_the_kerr_term_on_each_backend(
    fake, backend
):
    # An exactly linear atom has no remainder, so the native control's source is
    # zero, the cubic replacement's is optmat's Kerr term and the complement's is
    # the share 1 - r of that term. The manufactured atom is linear at any field.
    skip = TDSEConsistency(enforce=False)
    fake.response = alpha_law(1 / 1.17, material="Ar")

    def final(**policy):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TDSEConsistencyWarning)
            simulation = _simulation(
                consistency=skip, backend=backend, energy=_KERR_ENERGY, **policy
            )
            output = _run(simulation)
        assert output.metadata.backend is not None
        assert output.metadata.backend.name == backend
        orders = {arguments["shadow_order"] for arguments in fake.plan_arguments}
        fake.plan_arguments.clear()
        return np.asarray(output.fields(convention="fft"))[-1], orders

    control, orders = final(kerr_model="tdse_native")
    assert orders == {1}
    replaced, orders = final(kerr_model="optmat_cubic")
    assert orders == {3}
    share, orders = final(kerr_model="optmat_complement", cubic_ratio=0.25)
    # The complement asks the provider for the first order alone.
    assert orders == {1}
    whole_effect, share_effect = replaced - control, share - control
    peak = float(np.max(np.abs(control)))
    size = float(np.max(np.abs(whole_effect)))
    # The Kerr term is visible: measured 4.4e-8 of the peak field.
    assert size > 1e-8 * peak
    # The effect is linear in the coefficient up to its own relative size (4e-8) and
    # the rounding of three fields (a few ulp each, 1e-8 of the effect): measured
    # 2e-8 to 3e-8 of the effect on both backends. 1e-5 leaves over two decades and
    # is more than four below the error of a share r in place of 1 - r (0.5).
    deviation = float(np.max(np.abs(share_effect - 0.75 * whole_effect)))
    assert deviation <= 1e-5 * size
    banded, _ = final(
        kerr_model="optmat_complement",
        cubic_ratio=0.25,
        drive_band=TDSEDriveBand(700e-9, 600e-9),
    )
    # The share keeps the whole field under a drive band, and a linear atom has no
    # remainder whatever drives it: the band changes no bit.
    np.testing.assert_array_equal(banded, share)
