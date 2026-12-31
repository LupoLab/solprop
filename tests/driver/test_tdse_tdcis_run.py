# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run argon TDCIS end to end through the real binding and a fake provider.

The fake's first-order current is the manufactured linear response of optmat argon
scaled by 1.17, the size of TDCIS's own overestimate of the static polarisability,
with a dyadic fifth-order remainder and a zero third order. A short capillary is
propagated, in a few hundred adaptive steps; nothing here is an atomic result.

A TDSE run is adaptive and refuses a prescribed schedule, so no two runs here are a
matched computation (SEP 25): they are compared within an accuracy envelope, set
from a run at a hundredth of the tolerance (``tests/march_bounds.py``).
"""

import json
import warnings
from typing import Any

import numpy as np
import pytest
from tests.bounds import departure
from tests.hacc_cases import (
    HELD_WINDOW,
    alpha_law,
    argon_response,
    cubic_current,
    install,
    plain,
)
from tests.march_bounds import ENVELOPE_FACTOR, TIGHTER, assert_in_envelope

from solprop.constants import E_CHARGE, EPS0, HBAR, C
from solprop.driver import Simulation
from solprop.exceptions import (
    DriverError,
    MaterialRangeWarning,
    TDSEConsistencyError,
    TDSEConsistencyWarning,
    TDSEUnqualifiedModelWarning,
)
from solprop.nonlinear.tdse import (
    TDSEAtomicWindow,
    TDSEConsistency,
    TDSEDriveBand,
    TDSEExecution,
)
from solprop.output import MemoryOutput
from solprop.stats import StatsSpec

pytestmark = pytest.mark.medium

_LENGTH = 6 * 2.0**-20

# A pulse energy in J at which optmat's Kerr term changes the field measurably over
# the run: 4.4e-8 of the peak field on both backends.
_KERR_ENERGY = 1e-6

# The relative tolerance of the runs here, the driver's default, and the one of
# their reference runs.
_RTOL = 1e-6
_REFERENCE_RTOL = _RTOL / TIGHTER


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
    rtol = changes.pop("rtol", _RTOL)
    changes.setdefault("atomic_window", HELD_WINDOW)
    response = argon_response(**changes)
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
            rtol=rtol,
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
    assert descriptor["response"]["cubic_ratio"] == policy.get("cubic_ratio")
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
    # The complement also measures its ratio (check 17): one more provider call,
    # at the run's reference wavelength and the basis's step, recorded with both
    # ratios. No other policy asks for the model's Kerr coefficient.
    complement = kerr_model == "optmat_complement"
    assert calls["diagnostic_calls"] == (2 if complement else 1)
    assert calls["failed_calls"] == 0
    assert len(fake.kerr_calls) == (1 if complement else 0)
    ratio = consistency["ratio"]
    if complement:
        assert fake.kerr_calls[0]["wavelength"] == 800e-9
        assert ratio["outcome"] == "passed" and ratio["declared"] == 0.4685
        # The manufactured coefficient is 0.4685 of optmat's, to rounding.
        assert ratio["measured"] == pytest.approx(0.4685, rel=1e-12)
        assert ratio["tolerance"] == pytest.approx(0.007 * 0.4685, rel=1e-12)
        assert ratio["measurement"]["protocol"]["envelope"] == "sin^4"
    else:
        assert ratio is None
    cubic = kerr_model == "optmat_cubic"
    orders = [arguments["shadow_order"] for arguments in fake.plan_arguments]
    # The diagnostic's one-row plan first, then the propagation plans.
    assert orders[0] == 1 and set(orders[1:]) == {3 if cubic else 1}
    assert output.metadata.backend is not None
    source = plain(output.metadata.backend.settings)["tdse_source"]
    assert source["gated"] is True
    assert source["steady_current_certificate"] <= source["certificate_limit"]
    # The band rule's record: no drive band, so the atom is driven to the top of
    # the frequency window, 1.1 times the frequency of the 400 nm limit (3.41 eV).
    rule = source["band_rule"]
    assert rule["reach_of"] == "frequency_window" and rule["kept"] is True
    assert rule["first_line"] == 11.94 * E_CHARGE and rule["margin"] == E_CHARGE
    assert rule["drive_reach"] == pytest.approx(
        1.1 * 2 * np.pi * HBAR * C / 400e-9, rel=1e-12
    )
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

    def final(band, **changes):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TDSEConsistencyWarning)
            simulation = _simulation(
                consistency=skip, drive_band=band, backend=backend, **changes
            )
            output = _run(simulation)
        assert output.metadata.backend is not None
        assert output.metadata.backend.name == backend
        record = json.loads(plain(output.metadata.tdse)["configuration_json"])
        return np.asarray(output.fields(convention="fft"))[-1], record["response"]

    inside = TDSEDriveBand(700e-9, 600e-9)
    # A fifth order large enough to act on the field: with 2^-150 E^5 the final
    # field differs from the linear atom's by 0.33 in relative norm.
    fake.response = alpha_law(1 / 1.17, lambda5=2.0**-150, material="Ar")
    whole, record = final(None)
    assert record["drive_band"] is None
    # The grid's last bin is at 267 nm, so every bin lies in this band's pass region.
    passed, record = final(TDSEDriveBand(200e-9, 150e-9))
    assert record["drive_band"] == {
        "pass_wavelength": 200e-9,
        "stop_wavelength": 150e-9,
    }
    # Two adaptive runs (SEP 25, class T; SEP 56 check 11): the run with the band
    # is held to the accuracy envelope of the run without, four times that run's
    # own departure from a run at a hundredth of the tolerance (measured 1.1e-7,
    # so 4.4e-7). One evaluation's drive is compared at its rounding bound in
    # tests/backends/test_tdse_tdcis_source.py. The weight is exactly one, so the
    # measured departure is zero.
    converged, _ = final(None, rtol=_REFERENCE_RTOL)
    assert_in_envelope([passed], converged, whole, what="an all-pass drive band")
    # A band inside the grid removes part of the drive, so the remainder changes:
    # by 1.6e-2 in relative norm, more than four decades above the envelope. This
    # is the comparison's own check that it would fail for a band that is not
    # all-pass.
    cut, record = final(inside)
    assert record["drive_band"]["stop_wavelength"] == 600e-9
    assert np.all(np.isfinite(cut))
    envelope = ENVELOPE_FACTOR * departure(whole, converged)
    assert departure(cut, whole) > 1e3 * envelope
    # With an exactly linear atom the remainder is zero whatever drives it, and the
    # source is optmat's Kerr term alone. That term keeps the whole field, so the
    # band leaves the run inside its envelope (measured departure zero); the fifth
    # order above moved the run by 0.33.
    fake.response = alpha_law(1 / 1.17, material="Ar")
    linear, _ = final(None)
    banded, _ = final(inside)
    converged, _ = final(None, rtol=_REFERENCE_RTOL)
    assert_in_envelope(
        [banded], converged, linear, what="the Kerr term under a drive band"
    )
    assert departure(whole, linear) > 0.1


def _rising_norm(fields):
    """Return an escaped norm rising to one half through the window's samples.

    Far above any physical value, so that the term it sets is visible in a run of
    six short steps; it does not depend on the fields.
    """
    samples = fields.shape[-1]
    index = np.arange(samples, dtype=np.float64)
    return np.broadcast_to(
        0.5 / (1 + np.exp(-(index - samples / 2) / (samples / 16))), fields.shape
    ).copy()


# The manufactured norm rises with the field's running energy, through the taper too,
# which the binding warns of: the test is of the seam, not of a pulse.
@pytest.mark.filterwarnings("ignore::solprop.exceptions.TDSEContinuationWarning")
@pytest.mark.parametrize("backend", ["numpy_ref", "native"])
@pytest.mark.parametrize("policy", ["tdse_native", "optmat_cubic", "optmat_complement"])
def test_a_continued_run_composes_with_each_kerr_policy_and_a_drive_band(
    fake, backend, policy
):
    """SEP 60 sections 4.3 and 5 through a whole run on each backend: the term adds
    to each Kerr policy's source, and under a drive band its field is the field
    that drove the atom."""
    skip = TDSEConsistency(enforce=False)
    extra = {"cubic_ratio": 0.25} if policy == "optmat_complement" else {}
    # An exactly linear atom has no remainder, so the held source is optmat's Kerr
    # term alone (zero for the native control) and a band cannot move it: what a
    # band changes in a continued run, it changes through the term's field.
    fake.response = alpha_law(1 / 1.17, material="Ar")
    fake.norm = _rising_norm

    def final(continuation, band=None, **changes):
        # A 16 fs window with 5 fs tapers: the 6 fs pulse reaches into the closing
        # taper, where the term's weight acts.
        window = TDSEAtomicWindow(16e-15, 5e-15, continuation=continuation)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TDSEConsistencyWarning)
            simulation = _simulation(
                consistency=skip,
                backend=backend,
                kerr_model=policy,
                atomic_window=window,
                drive_band=band,
                **extra,
                **changes,
            )
            output = _run(simulation)
        assert output.metadata.backend is not None
        assert output.metadata.backend.name == backend
        assert output.outcome is not None
        execution = plain(output.outcome.execution)
        assert execution["tdse_source"]["continuation"] == continuation
        projection = execution["tdse_last_evaluation"]["projection"]
        assert ("continuation" in projection) is (continuation != "none")
        return np.asarray(output.fields(convention="fft"))[-1], projection

    held, _ = final("none")
    whole, projection = final("escaped_electrons")
    term = projection["continuation"]
    assert term["bands"]["active"]["term_norm"] > 0
    assert term["nodes"]["norm_at_window_end"] == [pytest.approx(0.5, rel=1e-3)] * 2
    # Two adaptive runs (SEP 25, class T): the envelope is four times the continued
    # run's own departure from a run at a hundredth of the tolerance.
    converged, _ = final("escaped_electrons", rtol=_REFERENCE_RTOL)
    envelope = ENVELOPE_FACTOR * departure(whole, converged)
    # The term is visible in the run, far outside the envelope (measured 4.4e4
    # envelopes for every policy and backend).
    assert departure(whole, held) > 1e3 * envelope
    if policy == "tdse_native":
        # The native control admits no drive band.
        return
    # The grid's last bin is at 267 nm, so every bin lies in this band's pass
    # region: its weights are exactly one and the drive is the whole field.
    passed, _ = final("escaped_electrons", TDSEDriveBand(200e-9, 150e-9))
    assert_in_envelope([passed], converged, whole, what="an all-pass drive band")
    # A band inside the grid leaves the held run in its envelope and moves the
    # continued run out of it: the term is built from the banded drive.
    inside = TDSEDriveBand(700e-9, 600e-9)
    held_cut, _ = final("none", inside)
    held_converged, _ = final("none", rtol=_REFERENCE_RTOL)
    assert_in_envelope(
        [held_cut], held_converged, held, what="the held source under a drive band"
    )
    cut, _ = final("escaped_electrons", inside)
    # Measured 4.5e3 envelopes: the band removes the pulse's blue wing from the
    # term's field.
    assert departure(cut, whole) > 1e3 * envelope


@pytest.mark.parametrize("backend", ["numpy_ref", "native"])
def test_a_complement_run_keeps_the_whole_kerr_term_on_each_backend(fake, backend):
    # SEP 56 checks 4 and 18 through the binding and a whole run. The complement
    # keeps optmat's whole Kerr term and takes the share r of it out of the atom's
    # current for the rows the atom received.
    skip = TDSEConsistency(enforce=False)
    ratio = 0.25
    band = TDSEDriveBand(700e-9, 600e-9)
    linear = alpha_law(1 / 1.17, material="Ar")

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

    # An exactly linear atom has no remainder: the native control's source is zero
    # and the cubic replacement's is optmat's Kerr term alone.
    fake.response = linear
    control, orders = final(kerr_model="tdse_native")
    assert orders == {1}
    kerr_only, orders = final(kerr_model="optmat_cubic")
    assert orders == {3}
    whole_effect = kerr_only - control
    peak = float(np.max(np.abs(control)))
    size = float(np.max(np.abs(whole_effect)))
    # The Kerr term is visible: measured 4.4e-8 of the peak field.
    assert size > 1e-8 * peak

    # The tolerance. Every comparison below is of two Kerr effects, each the
    # difference of two adaptive runs. A run's own step-size error is 0.4 of the
    # effect, and it is common to the runs, whose sources differ by the Kerr term
    # alone: what is left of it in an effect is measured here, as the effect's
    # departure from the same effect at a hundredth of the tolerance (2.5e-7 of
    # the effect). The envelope is ENVELOPE_FACTOR times that for each of the two
    # effects (2e-6 of the effect), set before the comparisons are made. The
    # rounding of the final fields, 1e-8 of the effect, is far inside it.
    reference = (
        final(kerr_model="optmat_cubic", rtol=_REFERENCE_RTOL)[0]
        - final(kerr_model="tdse_native", rtol=_REFERENCE_RTOL)[0]
    )
    error = float(np.max(np.abs(whole_effect - reference)))
    tolerance = 2 * ENVELOPE_FACTOR * error
    # It decides: the mistakes below leave 4e-2 of the effect or more.
    assert 0.0 < tolerance < 1e-4 * size

    # Check 4. With the linear atom the complement's source is the whole Kerr term
    # less r of the Kerr current of the rows the atom received. The 6 fs pulse lies
    # on the plateau of the 40 fs window: at the tapers, 15 fs out, its field is
    # 2e-4 of the peak and its cube 5e-12. So the run keeps the share 1 - r.
    share, orders = final(kerr_model="optmat_complement", cubic_ratio=ratio)
    # The complement asks the provider for the first order alone.
    assert orders == {1}
    # Measured 2.8e-8 of the effect; a share r in place of 1 - r would leave 0.5.
    deviation = float(np.max(np.abs(share - control - (1 - ratio) * whole_effect)))
    assert deviation <= tolerance
    # A drive band takes part of the pulse away from the atom, and with it part of
    # what is subtracted: the source is no longer one share of the term
    # (measured 2e-2 of the effect).
    banded, _ = final(
        kerr_model="optmat_complement", cubic_ratio=ratio, drive_band=band
    )
    assert np.all(np.isfinite(banded))
    assert float(np.max(np.abs(banded - share))) > 1e-3 * size
    # A window as short as the pulse puts the pulse in its tapers. The atom then
    # receives less of the field and less is subtracted: the share departs from
    # 1 - r by 4e-2 of the effect. This is the size of what a term formed before
    # the gate, or left out of the edge array, would move below.
    # The held source: continued, a window this short warns that it ends in the pulse.
    short = TDSEAtomicWindow(14e-15, 6e-15, "none")
    tapered, _ = final(
        kerr_model="optmat_complement", cubic_ratio=ratio, atomic_window=short
    )
    moved = float(np.max(np.abs(tapered - control - (1 - ratio) * whole_effect)))
    assert moved > 1e-2 * size

    # Check 18, an instantaneous atom: its remainder is r of optmat's Kerr current
    # of the rows it receives, differentiated by the fake's own code. The atom's
    # part of the source is then zero and the run is the Kerr-only run, which does
    # not depend on the window: on the plateau of the long window and in the
    # tapers of the short one, with and without a drive band.
    cubic = _simulation(
        consistency=skip, backend=backend, energy=_KERR_ENERGY
    ).translate()
    coefficient = cubic.responses.kerr_coefficients
    assert coefficient is not None
    fake.response = alpha_law(
        1 / 1.17, cubic=ratio, gamma=coefficient.coefficient / EPS0, material="Ar"
    )
    for window in (HELD_WINDOW, short):
        for policy in ({}, {"drive_band": band}):
            instantaneous, orders = final(
                kerr_model="optmat_complement",
                cubic_ratio=ratio,
                atomic_window=window,
                **policy,
            )
            assert orders == {1}
            # Measured 3e-13 to 1.6e-8 of the effect. The share r that the term
            # would leave if it were not subtracted is 0.25.
            left = float(np.max(np.abs(instantaneous - kerr_only)))
            assert left <= tolerance
    # With the native policy the same atom keeps its own Kerr current, which
    # nothing subtracts: its run differs from the linear control by the share r
    # (measured 0.25 of the effect).
    kept, _ = final(kerr_model="tdse_native")
    assert float(np.max(np.abs(kept - control))) > 0.2 * size
