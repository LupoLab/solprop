# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The ``tdse=`` capillary entry point and its defaults (SEP 20 items 15 and 16)."""

import dataclasses
import inspect
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pytest
from tests.driver.test_sep12_sep14_integration import _Binding
from tests.hacc_cases import hacc_response, plain, preset_basis

import solprop.driver.routes.hollow as hollow_route
from record_numbers import (
    assert_record_numbers,
    record_skeleton,
    skeleton_hash,
)
from solprop.driver import Simulation, prop_capillary
from solprop.driver import tdse as runtime
from solprop.driver.settings import SimulationSettings
from solprop.exceptions import (
    DriverError,
    MaterialRangeWarning,
    TDSECostWarning,
    TranslationError,
)
from solprop.nonlinear.tdse import (
    TDSEAtomicWindow,
    TDSEBasis,
    TDSECalibration,
    TDSEExecution,
    TDSEGasResponse,
    TDSESampling,
)
from solprop.output import MemoryOutput
from solprop.output.serialisation import serialise
from solprop.stats import StatsSpec
from solprop.translate.routes import tdse_descriptor
from solprop.translate.tdse_source import TDSE_UNAVAILABLE_STATISTICS

_LENGTH = 10 * 2.0**-20


def _sae():
    basis = TDSEBasis("entry", (0.0, 1e-9), (8,), 5, 1e-16, source="entry fixture")
    calibration = TDSECalibration(
        "entry",
        "research",
        basis.identity,
        (400e-9, 2e-6),
        source="manufactured",
        limitations=("no physical qualification",),
    )
    return TDSEGasResponse(
        "helium", basis, 1e-19, "tdse_native", 1.0, calibration, TDSESampling()
    )


def _capillary(**changes):
    values = {
        "wavelength": 800e-9,
        "wavelength_limits": (400e-9, 1.6e-6),
        "trange": 60e-15,
        "fwhm": 6e-15,
        "energy": 1e-12,
        "modes": 1,
        "n_r": 4,
        "noise": None,
        "dz_init": 2.0**-20,
        "dz_max": 2.0**-20,
    }
    values.update(changes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        return Simulation.from_capillary(
            256e-6, _LENGTH, "He", 0.1, **{"noise": None, **values}
        )


def test_tdse_keyword_builds_the_one_response_run_in_one_step(caplog):
    response = _sae()
    execution = TDSEExecution(max_atomic_calls=7)
    with caplog.at_level(logging.INFO, logger="solprop.driver.tdse_run"):
        simulation = _capillary(tdse=response, tdse_execution=execution)
    assert simulation.responses == (response,)
    assert simulation.settings.tdse_execution == execution
    assert simulation.settings.backend == "native"
    record = plain(simulation.configuration["tdse_entry"])
    assert record["backend"] == {"requested": "auto", "resolved": "native"}
    assert record["model"] == "sae"
    assert tdse_descriptor(simulation.translate().route) is not None
    # A default execution record is taken when none is given.
    assert _capillary(tdse=response).settings.tdse_execution == TDSEExecution()


def test_hacc_window_duration_resolves_from_the_capillary_request():
    simulation = _capillary(tdse=hacc_response(preset_basis(1), atomic_window="auto"))
    (declared,) = simulation.responses
    assert isinstance(declared, TDSEGasResponse)
    # The duration is the request's; the continuation was resolved at declaration.
    assert declared.atomic_window == TDSEAtomicWindow(
        60e-15, continuation="escaped_electrons"
    )
    entry = plain(simulation.configuration["tdse_entry"])
    assert entry["atomic_window_duration"] == "trange"
    explicit = _capillary(
        tdse=hacc_response(preset_basis(1), atomic_window=TDSEAtomicWindow(60e-15))
    )
    stated = tdse_descriptor(explicit.translate().route)
    resolved = tdse_descriptor(simulation.translate().route)
    assert stated is not None and resolved is not None
    assert stated.identity == resolved.identity
    with pytest.raises(DriverError, match="unresolved"):
        _capillary(
            tdse=hacc_response(preset_basis(1), atomic_window="auto"),
            trange=None,
            grid=simulation._base_grid,
            wavelength_limits=None,
        )


def test_lower_level_construction_refuses_an_unresolved_window_before_any_provider(
    monkeypatch,
):
    parent = _capillary(tdse=_sae())

    def unexpected(**options):
        pytest.fail("the provider's worker was started")

    monkeypatch.setattr(runtime, "_open_provider", unexpected)
    simulation = Simulation(
        parent.grid,
        parent.modes,
        [hacc_response(preset_basis(1), atomic_window="auto")],
        parent._field0,
        settings=parent.settings,
        noise=None,
        profiles=parent.profiles,
        frame=parent.frame,
    )
    with pytest.raises(TranslationError, match="unresolved"):
        simulation.translate()


@pytest.mark.parametrize(
    "keyword",
    [
        {"plasma": True},
        {"plasma": False},
        {"raman": False},
        {"preionisation": 0.0},
        {"plasma_integration": "band"},
        {"ionisation_field_range": (1.0, 2.0)},
        {"thg": True},
        {"kerr": False},
        {"mode_average": True},
    ],
)
def test_electronic_keywords_beside_tdse_are_refused_by_name(keyword):
    (name,) = keyword
    with pytest.raises(DriverError, match=name):
        _capillary(tdse=_sae(), **keyword)


def test_tdse_execution_alone_and_a_foreign_record_are_refused():
    with pytest.raises(DriverError, match="tdse_execution requires"):
        _capillary(tdse_execution=TDSEExecution())
    # The record's own check, beneath the test session's annotation checker.
    entry = inspect.unwrap(hollow_route._tdse_entry)
    with pytest.raises(DriverError, match="must be a TDSEGasResponse"):
        entry(
            object(),
            None,
            trange=None,
            kerr=True,
            mode_average=False,
            unset={},
            backend="auto",
            step_planes=None,
            save_planes=None,
            n_save=None,
        )


def test_the_hacc_setup_cache_is_refused_beside_an_sae_response(tmp_path):
    with pytest.raises(DriverError, match="hacc_cache"):
        _capillary(tdse=_sae(), tdse_execution=TDSEExecution(hacc_cache=tmp_path))


def test_an_explicit_backend_is_kept_for_a_tdse_run():
    # Both backends run the TDSE response (SEP 49).
    for backend in ("native", "numpy_ref"):
        assert _capillary(tdse=_sae(), backend=backend).settings.backend == backend


def test_statistics_default_excludes_what_a_tdse_response_cannot_supply():
    spec = _capillary(tdse=_sae()).settings.stats
    assert spec is not None
    names = spec.names
    assert names and not set(names) & TDSE_UNAVAILABLE_STATISTICS
    explicit = StatsSpec(names=("energy",))
    assert _capillary(tdse=_sae(), stats=explicit).settings.stats == explicit
    with pytest.raises(TranslationError):
        _capillary(
            tdse=_sae(), stats=StatsSpec(names=("energy", "electron_density"))
        ).translate()


def test_tdse_output_defaults_and_their_explicit_overrides():
    final_only = _capillary(tdse=_sae())
    assert final_only.settings.step_planes == 1
    assert tuple(np.asarray(final_only.settings.save_planes)) == (_LENGTH,)
    entry = plain(final_only.configuration["tdse_entry"])
    assert entry["requested_planes"] == "final_only"
    assert entry["step_planes"] == {"requested": None, "resolved": 1}
    no_steps = _capillary(tdse=_sae(), step_planes=0)
    assert no_steps.settings.step_planes == 0
    planes = _capillary(tdse=_sae(), n_save=5)
    assert (
        len(np.asarray(planes.settings.save_planes)) == 4
        and planes.settings.step_planes == 1
    )
    explicit = _capillary(tdse=_sae(), save_planes=[_LENGTH / 2, _LENGTH])
    assert tuple(np.asarray(explicit.settings.save_planes)) == (_LENGTH / 2, _LENGTH)
    assert plain(explicit.configuration["tdse_entry"])["requested_planes"] == (
        "explicit"
    )
    # The lower-level settings keep their defaults.
    assert SimulationSettings.__dataclass_fields__["step_planes"].default == 0


# A rate-based capillary call without `tdse` builds this configuration, responses,
# itinerary and statistics. Its structure is identity metadata and is hashed exactly;
# its numbers, whose last bits another platform's libm and FFT move, are stored beside
# this test and compared within a bound (tests/record_numbers.py). A change of optmat's
# models legitimately moves them: recompute them there, not here.
_CAPILLARY_DEFAULTS = "e164082efb1559372f4bb2aa1999e7c95654289315b35413d508a2ddb5140381"


def test_a_capillary_call_without_tdse_builds_its_recorded_configuration():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        simulation = Simulation.from_capillary(
            265e-6,
            0.05,
            "He",
            (0.005, 0.15),
            wavelength=800e-9,
            wavelength_limits=(9e-8, 1.6e-6),
            trange=60e-15,
            fwhm=10e-15,
            energy=1e-4,
            modes=1,
            backend="numpy_ref",
            noise=None,
        )
    stats = simulation.settings.stats
    assert stats is not None
    record = {
        "configuration": serialise(simulation.configuration),
        "responses": serialise(list(simulation.responses)),
        "save_planes": [float(x) for x in np.asarray(simulation.settings.save_planes)],
        "step_planes": simulation.settings.step_planes,
        "backend": simulation.settings.backend,
        "stats": list(stats.names),
        "tdse_execution": simulation.settings.tdse_execution,
    }
    skeleton, numbers, floors = record_skeleton(
        json.loads(json.dumps(record, sort_keys=True, default=repr))
    )
    assert skeleton_hash(skeleton) == _CAPILLARY_DEFAULTS
    assert_record_numbers(
        numbers,
        floors,
        Path(__file__).with_suffix("")
        / "test_a_capillary_call_without_tdse_builds_its_recorded_configuration.npz",
    )
    assert simulation.settings.step_planes == 0
    assert len(np.asarray(simulation.settings.save_planes)) == 200


def test_prop_capillary_forwards_the_tdse_keywords(monkeypatch):
    seen = []

    def capture(self, output=None, **kwargs):
        seen.append(self)
        return MemoryOutput()

    monkeypatch.setattr(Simulation, "run", capture)
    response = _sae()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        prop_capillary(
            256e-6,
            _LENGTH,
            "He",
            0.1,
            wavelength=800e-9,
            wavelength_limits=(400e-9, 1.6e-6),
            trange=60e-15,
            fwhm=6e-15,
            energy=1e-12,
            n_r=4,
            noise=None,
            tdse=response,
            tdse_execution=TDSEExecution(max_batch_rows=2),
        )
    (simulation,) = seen
    assert simulation.responses == (response,)
    assert simulation.settings.tdse_execution == TDSEExecution(max_batch_rows=2)
    assert simulation.settings.step_planes == 1


def _run_with_zero_binding(monkeypatch, **changes):
    bindings = []

    def prepare(descriptor, execution, *args, **kwargs):
        binding = _Binding(descriptor, execution.max_atomic_calls)
        bindings.append(binding)
        return binding

    monkeypatch.setattr(runtime, "prepare_binding", prepare)
    simulation = _capillary(tdse=_sae(), stats=StatsSpec(names=("energy",)), **changes)
    simulation.run(progress="none")
    return bindings


@pytest.mark.medium
def test_a_many_node_rule_warns_once_with_the_atoms_per_call_reason(monkeypatch):
    with pytest.warns(TDSECostWarning, match=r"5 nodes.*one atom") as record:
        _run_with_zero_binding(monkeypatch, n_r=4)
    assert len([one for one in record if one.category is TDSECostWarning]) == 1


@pytest.mark.medium
def test_a_field_scale_rule_raises_no_cost_warning(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error", TDSECostWarning)
        bindings = _run_with_zero_binding(monkeypatch, radial_rule="field_scale", n_r=2)
    assert bindings and bindings[0].closed
    assert np.all(np.isfinite(bindings[0].inputs[0]))


def test_settings_replacement_keeps_tdse_resources_after_translation():
    simulation = _capillary(tdse=_sae())
    simulation.translate()
    simulation.settings = dataclasses.replace(
        simulation.settings, tdse_execution=TDSEExecution(max_atomic_calls=3)
    )
    assert simulation.settings.tdse_execution == TDSEExecution(max_atomic_calls=3)
