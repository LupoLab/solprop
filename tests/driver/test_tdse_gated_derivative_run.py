# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run ``gated_derivative`` end to end with the fake providers (SEP 26 section 7.2).

The SAE runs use a manufactured host binding whose remainder is a known function of
time (``tests/edge_source_cases.py``); the haCC runs use the fake haCC provider of
``tests/hacc_cases.py``. Every run is a few fixed steps. Identities, resume keys,
ledgers and accounting are exact (class P); the edge ratio of the last evaluation is a
matched recomputation (class R) within its own recorded floors.
"""

import dataclasses
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.special import erf
from tests.edge_source_cases import ManufacturedBinding, case_from_problem, evaluate
from tests.hacc_cases import alpha_law, hacc_response, install, plain, preset_basis

from sessions.runs import bare, to_planes
from sessions.runs import run as session_run
from solprop.backends.events import ObservationReady
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.driver import Simulation
from solprop.driver import tdse as runtime_module
from solprop.exceptions import (
    MaterialRangeWarning,
    OutputError,
    ResponseBudgetError,
    TDSEDomainWarning,
    TDSEUnqualifiedModelWarning,
)
from solprop.grid import FieldGrid
from solprop.nonlinear.tdse import (
    TDSEAtomicWindow,
    TDSEBasis,
    TDSECalibration,
    TDSEExecution,
    TDSEGasResponse,
    TDSESampling,
)
from solprop.output import open_file, read_resume_state
from solprop.stats import StatsSpec
from solprop.stepper.multistep import Multistep
from solprop.translate.routes import tdse_descriptor
from solprop.translate.tdse import TDSEDescriptor, refine_response_grid
from solprop.translate.tdse_source import (
    STEADY_CURRENT_CERTIFICATE_LIMIT,
    steady_current_certificate,
)

pytestmark = [
    pytest.mark.medium,
    pytest.mark.filterwarnings("ignore::solprop.exceptions.TDSECostWarning"),
]

_STEP = 2.0**-20
"""A binary-exact fixed step, so every run takes whole steps."""

_DRIFT = 1e-27
"""Per-atom drift current in A m: far below the optical scale, so no step rejects."""


def _drift(times):
    """A current that rises on the plateau at t = 0 and is steady through the taper."""
    return _DRIFT / 2 * (1 + erf(times / 1e-15))


def _sae(window, *, limit=40, steps=6):
    parent = Simulation.from_capillary(
        256e-6,
        steps * _STEP,
        "He",
        0.1,
        wavelength=800e-9,
        wavelength_limits=(400e-9, 1.6e-6),
        trange=60e-15,
        fwhm=6e-15,
        energy=1e-12,
        modes=1,
        n_r=4,
        n_save=2,
        plasma=False,
        noise=None,
        backend="numpy_ref",
        integrator=Multistep(formulation="interaction"),
        dz_init=_STEP,
        dz_max=_STEP,
    )
    basis = TDSEBasis(
        "manufactured", (0.0, 1e-9), (8,), 5, 1e-16, source="SEP 26 run fixture"
    )
    calibration = TDSECalibration(
        "sep26-run",
        "research",
        basis.identity,
        (400e-9, 2e-6),
        source="manufactured drift; no atomic calculation",
        limitations=("no physical qualification",),
    )
    response = TDSEGasResponse(
        "helium",
        basis,
        1e-19,
        "tdse_native",
        1.0,
        calibration,
        # q = 8: a 969-sample collar taper and 180 samples for 5 fs.
        TDSESampling(8),
        atomic_window=window,
    )
    return Simulation(
        parent.grid,
        parent.modes,
        [response],
        parent._field0,
        settings=dataclasses.replace(
            parent.settings,
            tdse_execution=TDSEExecution(max_atomic_calls=limit),
            absorber=None,
            stats=StatsSpec(names=("energy",)),
        ),
        noise=None,
        profiles=parent.profiles,
        frame=parent.frame,
    )


@pytest.fixture
def bindings(monkeypatch):
    made = []

    def prepare(descriptor, execution, *args, **kwargs):
        del args, kwargs
        binding = ManufacturedBinding(descriptor, execution.max_atomic_calls, _drift)
        made.append(binding)
        return binding

    monkeypatch.setattr(runtime_module, "prepare_binding", prepare)
    return made


_CONTINUED = TDSEAtomicWindow(40e-15, 5e-15, continuation="escaped_electrons")

_SAE_GATES = pytest.mark.parametrize(
    "window",
    [None, TDSEAtomicWindow(40e-15, 5e-15, "none"), _CONTINUED],
    ids=["collar", "window", "continued"],
)


@_SAE_GATES
def test_sae_run_records_certificate_round_trips_and_resumes(
    bindings, tmp_path, window
):
    simulation = _sae(window, limit=8)
    path = tmp_path / "held.h5"
    with pytest.raises(ResponseBudgetError):
        simulation.run(path, progress="none")
    first = read_resume_state(path)
    assert first.outcome is not None and first.outcome.status == "budget_exhausted"
    with open_file(path) as saved:
        assert saved.metadata is not None
        key = saved.metadata.configuration_hash()
        descriptor = json.loads(plain(saved.metadata.tdse)["configuration_json"])
    assert descriptor["schema"] == "solprop.tdse-descriptor.v7"
    assert "source_filter" not in descriptor["response"]
    execution = plain(first.outcome.execution)
    record = execution["tdse_source"]
    assert record["gated"] is True
    assert record["steady_current_certificate"] <= STEADY_CURRENT_CERTIFICATE_LIMIT
    projection = execution["tdse_last_evaluation"]["projection"]
    edge = projection["edge"]
    assert edge["steady_current_certificate"] == record["steady_current_certificate"]
    # SEP 60: the configuration and the run record name the continuation, and a
    # continued source's evaluation records the term and what it assumes.
    continued = window is _CONTINUED
    resolved = "escaped_electrons" if continued else "none"
    assert record["continuation"] == resolved
    lattice = descriptor["lattice"]
    if window is None:
        assert "continuation" not in lattice
    else:
        assert descriptor["response"]["atomic_window"]["continuation"] == resolved
        assert (lattice["continuation"] is not None) is continued
    assert ("continuation" in projection) is continued
    if continued:
        term = projection["continuation"]
        assert term["bands"]["active"]["term_norm"] > 0
        assert term["nodes"]["norm_at_window_end"] == [
            pytest.approx(1e-2, rel=1e-3)
        ] * len(term["nodes"]["norm_rise"])
    simulation.settings = dataclasses.replace(
        simulation.settings, tdse_execution=TDSEExecution(max_atomic_calls=1000)
    )
    simulation.run(path, resume=True, progress="none")
    final = read_resume_state(path)
    assert final.outcome is not None and final.outcome.status == "complete"
    with open_file(path) as saved:
        assert saved.metadata is not None
        assert saved.metadata.configuration_hash() == key
    assert final.plane.field is not None
    assert np.all(np.isfinite(final.plane.field))


def test_a_run_refuses_to_resume_under_another_gate(bindings, tmp_path):
    # The gate is part of the source: the grid collar and a window are different runs,
    # and so are a window's held and continued sources (SEP 60).
    window = TDSEAtomicWindow(40e-15, 5e-15, "none")
    pairs = ((None, window), (window, None), (window, _CONTINUED), (_CONTINUED, window))
    for index, (written, other) in enumerate(pairs):
        path = tmp_path / f"{index}.h5"
        with pytest.raises(ResponseBudgetError):
            _sae(written, limit=8).run(path, progress="none")
        with pytest.raises(OutputError):
            _sae(other, limit=1000).run(path, resume=True, progress="none")
    assert bindings


def test_the_fake_drift_keeps_its_rise_and_reports_its_edge_ratio(bindings):
    window = TDSEAtomicWindow(40e-15, 5e-15, "none")
    simulation = _sae(window)
    output: Any = simulation.run(progress="none")
    assert output.outcome is not None
    last = plain(output.outcome.execution)["tdse_last_evaluation"]
    record = last["projection"]["edge"]["bands"]["active"]
    # T2 (c) on this run's own problem, position and drift, through the source
    # assembly alone and without the run's linear shadow.
    grid = simulation.grid
    assert isinstance(grid, FieldGrid)
    case = case_from_problem(simulation.translate(), grid, last["z"])
    direct = evaluate(case, _drift(case.times)).diagnostics["edge"]
    direct = direct["bands"]["active"]
    # Class R: the same remainder, gate and factors. The run's S carries the
    # rounding of J - j_1, which its recorded floors bound; the ratio moves by at
    # most twice the two norms' relative floors.
    allowance = 2 * (
        record["truncating_floor"] / record["truncating_norm"]
        + record["edge_floor"] / record["edge_norm"]
    )
    assert record["edge_over_truncating"] == pytest.approx(
        direct["edge_over_truncating"], rel=allowance
    )
    assert record["edge_norm"] > 0
    # The rise is kept: the corrected source is not the steady current's zero.
    assert direct["corrected_norm"] > 0.1 * direct["truncating_norm"]


def test_the_edge_entry_is_the_last_evaluation_and_keeps_no_history(bindings):
    simulation = _sae(TDSEAtomicWindow(40e-15, 5e-15, "none"))
    problem = simulation.translate()
    # Two planes, each a session's observation, read between the session's batches.
    run_request = to_planes(bare(simulation.run_request()), [2 * _STEP, 4 * _STEP])
    assert tdse_descriptor(problem.route) is not None
    binding = ManufacturedBinding(tdse_descriptor(problem.route), 1000, _drift)
    backend = NumpyRefBackend(
        problem, run_request, grid=simulation.grid, tdse_binding=binding
    )
    records = []

    def between(_, batch):
        for event in batch.events:
            if isinstance(event, ObservationReady) and event.plane_index >= 0:
                records.append(plain(backend.metadata()["tdse_last_evaluation"]))
                binding.law = lambda times: 3 * _drift(times)

    try:
        session_run(backend, problem, between=between)
    finally:
        backend.close()
    first, second = records
    before = first["projection"]["edge"]["bands"]["active"]
    after = second["projection"]["edge"]["bands"]["active"]
    # A linear map of a remainder three times larger: three times the norms, to the
    # recorded floors; no list of earlier evaluations anywhere in the record.
    assert after["edge_norm"] == pytest.approx(
        3 * before["edge_norm"], rel=4 * before["edge_floor"] / before["edge_norm"]
    )
    assert (
        set(first)
        == set(second)
        == {
            "purpose",
            "z",
            "projection",
            "window_field_share",
        }
    )
    assert not any(isinstance(value, list) for value in after.values())
    assert first["z"] < second["z"]


# --- haCC through the fake provider: windowed and on the grid collar -----------------

_HACC_LENGTH = 6 * 2.0**-20


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setenv("SOLPROP_CACHE_DIR", str(tmp_path / "cache"))
    fake = install(monkeypatch)
    fake.response = alpha_law(1.02, lambda5=2.0**-200)
    return fake


def _hacc(window, *, limit=1000):
    response = hacc_response(
        preset_basis(1),
        atomic_window=window,
        # q = 8 on a 40 fs window: 180 samples per 5 fs taper, 304 for the collar.
        sampling=TDSESampling(8),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        return Simulation.from_capillary(
            256e-6,
            _HACC_LENGTH,
            "He",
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
            tdse_execution=TDSEExecution(max_atomic_calls=limit),
        )


def _quiet(simulation, path=None, **kwargs) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TDSEDomainWarning)
        warnings.simplefilter("ignore", TDSEUnqualifiedModelWarning)
        return simulation.run(path, progress="none", **kwargs)


@pytest.mark.parametrize("window", ["auto", None], ids=["window", "collar"])
def test_hacc_run_round_trips_and_resumes(fake, tmp_path, window):
    path = tmp_path / "hacc.h5"
    simulation = _hacc(window, limit=40)
    simulation.settings = dataclasses.replace(simulation.settings, resume_history=False)
    with pytest.raises(ResponseBudgetError):
        _quiet(simulation, path)
    with open_file(path) as saved:
        assert saved.metadata is not None
        key = saved.metadata.configuration_hash()
        descriptor = json.loads(plain(saved.metadata.tdse)["configuration_json"])
    assert descriptor["schema"] == "solprop.tdse-descriptor.v7"
    assert descriptor["response"]["model"] == "hacc"
    assert ("atomic_window" in descriptor["lattice"]) is (window == "auto")
    simulation.settings = dataclasses.replace(
        simulation.settings, tdse_execution=TDSEExecution(max_atomic_calls=1000)
    )
    _quiet(simulation, path, resume=True)
    final = read_resume_state(path)
    assert final.outcome is not None and final.outcome.status == "complete"
    with open_file(path) as saved:
        assert saved.metadata is not None
        assert saved.metadata.configuration_hash() == key
    record = plain(final.outcome.execution)["tdse_source"]
    assert record["steady_current_certificate"] <= STEADY_CURRENT_CERTIFICATE_LIMIT
    with pytest.raises(OutputError):
        _quiet(_hacc(None if window == "auto" else "auto"), path, resume=True)


_RESEARCH_RECORD = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "tdse"
    / "sep26-selected-gated-derivative.response.json"
)
"""SEP 26's SAE research record (section 7.5): SEP 12's record under
``gated_derivative``."""


def _research_response() -> TDSEGasResponse:
    """Rebuild the research record with the public configuration classes.

    The record keeps the ``source_filter`` it was saved with; ``"gated_derivative"`` is
    what the native closure always does, so the reconstruction drops it.
    """
    record = json.loads(_RESEARCH_RECORD.read_text(encoding="utf-8"))
    assert record.pop("source_filter") == "gated_derivative"
    basis_record = record.pop("basis")
    for key in ("radial_edges", "radial_orders", "cuts"):
        basis_record[key] = tuple(basis_record[key])
    calibration_record = record.pop("calibration")
    for key in ("wavelength_range", "limitations"):
        calibration_record[key] = tuple(calibration_record[key])
    sampling_record = record.pop("sampling")
    return TDSEGasResponse(
        basis=TDSEBasis(**basis_record),
        calibration=TDSECalibration(**calibration_record),
        sampling=TDSESampling(**sampling_record),
        **record,
    )


def test_the_research_record_is_admitted_and_certified_on_its_parent():
    # SEP 12's requested 60 fs, 120 nm-1.6 um parent; its collar taper spans 62
    # samples unrefined, about 2000 at q = 32.
    parent = FieldGrid.from_limits(0.01, 800e-9, (120e-9, 1.6e-6), 60e-15)
    response = _research_response()
    assert response.kerr_model == "tdse_native"
    assert response.calibration.identity == (
        "sep26-native1537-cut400-q32-gated-derivative-research-v1"
    )
    grid = refine_response_grid(parent, response.sampling)
    descriptor = TDSEDescriptor.from_response(response, grid)
    assert '"schema":"solprop.tdse-descriptor.v7"' in descriptor.configuration_json
    kappa = steady_current_certificate(descriptor, grid.omega, grid.active_mask)
    assert kappa is not None and kappa <= STEADY_CURRENT_CERTIFICATE_LIMIT
