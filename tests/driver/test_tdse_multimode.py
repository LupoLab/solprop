# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run the TDSE response over HE_11 to HE_1M through a fake provider (SEP 63).

The fake's first order is optmat's linear response and its remainder an instantaneous
cubic ``eps0 gamma d/dt E^3`` per atom: the macroscopic current of the Kerr
polarisation ``eps0 rho gamma E^3``. The names T1 to T11 are SEP 63 section 7.1's.

* T1: with no atomic window and a pulse whose cube is negligible in either taper of the
  lattice's collar, a run is the multimode Kerr run of the same modes, rule and steps.
  It tests the maps between modes and nodes, and nothing about gates or bands.
* T2: the projected source at the launch, in SI units and with its sign, against an
  overlap integral normalised here.
* T3, T11: the generated mode's coherent growth, and a short energy balance.
* T4: one mode is the route it was.
* T6: the call cap, resume, SIGTERM, the archive and the domain record.
* T9, T10: the window's field share, and the per-mode embedded indicator.
"""

import dataclasses
import platform
import signal
import sys
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import special
from tests.driver.test_tdse_binding import _Plan as SaePlan
from tests.driver.test_tdse_binding import _Provider as SaeProvider
from tests.hacc_cases import (
    alpha_law,
    argon_response,
    hacc_response,
    install,
    plain,
    preset_basis,
)

import source_channel
from bounds import EPS
from solprop._identity import canonical_digest
from solprop.backends import tdse_source
from solprop.constants import EPS0, C
from solprop.driver import Simulation, _pyroraptor
from solprop.exceptions import (
    BackendError,
    DriverError,
    MaterialRangeWarning,
    ModeError,
    ResponseBudgetError,
    RunTerminated,
    SolpropWarning,
    TDSECostWarning,
    TDSEDomainWarning,
    TDSEUnqualifiedModelWarning,
)
from solprop.fourier import pad_scale
from solprop.linear import Frame, frame_quantities
from solprop.log import NullReporter
from solprop.modes import CoherentWall
from solprop.nonlinear.responses import KerrResponse
from solprop.nonlinear.tdse import (
    TDSEAtomicWindow,
    TDSEBasis,
    TDSECalibration,
    TDSEExecution,
    TDSEGasResponse,
    TDSESampling,
)
from solprop.output import (
    TDSEArchive,
    open_file,
    open_tdse_archive,
    read_resume_state,
)
from solprop.physdata import species
from solprop.stats import StatsSpec
from solprop.translate.linop import power_weight_at
from solprop.translate.responses import prefactor_at
from solprop.translate.routes import tdse_descriptor
from solprop.translate.stage import scalars
from solprop.translate.tdse import TDSEResult, lattice_times, waveform_identity

pytestmark = pytest.mark.medium

_STEP = 2.0**-20
_LENGTH = 6 * _STEP
"""Six steps of the fixed 2^-20 m step: a short segment, binary exact."""

_RADIUS = 256e-6

GAMMA = species("He").kerr_coefficient(800e-9) or 0.0
"""Optmat helium's per-atom cubic coefficient at the carrier, m^3 (V/m)^-2: the fake's
cubic and the Kerr reference's ``chi3``, so the two are one law."""

BACKENDS = ["numpy_ref", "native"]


@pytest.fixture(autouse=True)
def cache(monkeypatch, tmp_path):
    monkeypatch.setenv("SOLPROP_CACHE_DIR", str(tmp_path / "cache"))


@pytest.fixture
def fake(monkeypatch):
    fake = install(monkeypatch)
    fake.response = alpha_law(1.0, cubic=1.0, gamma=GAMMA)
    return fake


def _tdse(
    n_modes, backend="numpy_ref", *, rule="gauss", collar=False, **changes
) -> Any:
    """A short helium capillary of `n_modes` HE_1m modes with a haCC response.

    The source gate is the grid collar unless the response has an atomic window: the
    Kerr route's polarisation collar. Without the in-stage absorber's ``collar`` the
    steps reach their cap, so two runs take the same ones.
    """
    values: dict[str, Any] = {
        "wavelength": 800e-9,
        "wavelength_limits": (400e-9, 1.6e-6),
        "trange": 40e-15,
        "fwhm": 6e-15,
        "shape": "gauss",
        "energy": 1e-3,
        "modes": n_modes,
        "radial_rule": rule,
        "n_r": 8,
        "noise": None,
        "dz_init": _STEP,
        "dz_max": _STEP,
        "backend": backend,
        "stats": StatsSpec(names=("energy",)),
        "tdse": hacc_response(preset_basis(1), atomic_window=None),
        "tdse_execution": TDSEExecution(max_atomic_calls=1000),
    }
    values.update(changes)
    length = values.pop("length", _LENGTH)
    pressure = values.pop("pressure", 0.1)
    gas = values.pop("gas", "He")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        simulation = Simulation.from_capillary(_RADIUS, length, gas, pressure, **values)
    if not collar:
        simulation.settings = dataclasses.replace(simulation.settings, absorber=None)
    return simulation


def _rebuilt(simulation, responses, field0=None, **settings) -> Simulation:
    """`simulation` with other responses or another launch, on the same everything."""
    return Simulation(
        simulation.grid,
        simulation.modes,
        responses,
        simulation._field0 if field0 is None else field0,
        settings=dataclasses.replace(simulation.settings, **settings),
        noise=simulation.noise,
        profiles=simulation.profiles,
        frame=simulation.frame,
    )


def _kerr(simulation, chi3=GAMMA, field0=None) -> Simulation:
    """The built-in run of the same modes, rule and steps with a full cubic Kerr."""
    return _rebuilt(
        simulation, [KerrResponse(chi3=chi3, thg=True)], field0, tdse_execution=None
    )


def _launched(simulation, *amplitudes, delay=0.0) -> np.ndarray:
    """The HE_11 launch copied into the modes after it, scaled and delayed."""
    field0 = np.array(simulation._field0, copy=True)
    omega = simulation.grid.omega
    for mode, amplitude in enumerate(amplitudes, start=1):
        field0[mode] = amplitude * field0[0] * np.exp(-1j * omega * delay)
    return field0


def _run(simulation, output=None, **kwargs) -> Any:
    with warnings.catch_warnings():
        # The short test window is far shorter than the preset's tested one, and a
        # several-mode rule is many atoms by design.
        for category in (
            TDSEDomainWarning,
            TDSEUnqualifiedModelWarning,
            MaterialRangeWarning,
            TDSECostWarning,
        ):
            warnings.simplefilter("ignore", category)
        return simulation.run(output, progress=kwargs.pop("progress", "none"), **kwargs)


def _planes(output) -> tuple[np.ndarray, np.ndarray]:
    """The saved positions in m and fields, shape ``(n_z, n_modes, n_omega)``."""
    positions = np.array([plane.z for plane in output.planes()])
    return positions, output.fields(convention="fft")[:, :, 0]


def _rounding(field, evaluations) -> float:
    """The rounding allowance of one mode's field after `evaluations` of the source.

    Two routes to one field differ in every operation: about sixteen rounded
    operations a source evaluation on the field's own scale (SEP 49's budget).
    """
    return 16 * EPS * evaluations * float(np.linalg.norm(field))


# --- T1: the Kerr limit ---------------------------------------------------------------


def _assert_the_kerr_run(simulation, field0=None) -> Any:
    """Assert a cubic atom's run is the Kerr run at every plane, mode by mode."""
    tdse = _run(simulation)
    positions, ours = _planes(tdse)
    reference_positions, kerr = _planes(_run(_kerr(simulation, field0=field0)))
    _, linear = _planes(_run(_kerr(simulation, chi3=0.0, field0=field0)))
    assert_array_equal(positions, reference_positions)
    evaluations = plain(tdse.outcome.execution)["tdse_projection_extrema"][
        "accepted_evaluations"
    ]
    for mode in range(ours.shape[1]):
        change = np.linalg.norm(kerr[-1, mode] - linear[-1, mode])
        assert change > 0.0
        allowed = 1e-8 * change + _rounding(kerr[-1, mode], evaluations)
        for plane in range(positions.size):
            difference = np.linalg.norm(ours[plane, mode] - kerr[plane, mode])
            assert difference <= allowed, (mode, plane, difference, allowed)
    return tdse


@pytest.mark.parametrize("n_modes", [2, 3, 4])
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_cubic_atom_over_several_modes_is_the_multimode_kerr_run(
    fake, backend, n_modes
):
    simulation = _tdse(n_modes, backend)
    problem = simulation.translate()
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None
    # The limit in which the two sources are one: no window, no band, and a cube below
    # 1e-12 of its peak wherever the collar is not one.
    assert descriptor.atomic_window is None
    fields = tdse_source.node_fields(
        problem, problem.initial.field0, scalars(problem, 0.0, 0.0)
    )
    _, one_low, one_high, _ = descriptor.source_breakpoints()
    times = lattice_times(descriptor.samples, descriptor.spacing)
    outside = (times < one_low) | (times > one_high)
    peak = np.max(np.abs(fields))
    assert np.max(np.abs(fields[:, outside])) ** 3 < 1e-12 * peak**3
    _assert_the_kerr_run(simulation)


def _cubic_sae(monkeypatch) -> TDSEGasResponse:
    """Serve the single-active-electron model the cubic law; return its response."""
    law = alpha_law(1.0, cubic=1.0, gamma=GAMMA)

    class Plan(SaePlan):
        def evaluate(self, fields):
            raw: Any = super().evaluate(fields)
            first, total = law(fields, self.info.spacing)
            raw.total_current = total
            raw.shadow_total_current = first[:, None]
            return raw

    class Provider(SaeProvider):
        def response_plan(self, setup, **values):
            return Plan(self, **values)

        ResponsePlan = response_plan

    source_channel.install(monkeypatch, Provider())
    basis = TDSEBasis("cubic", (0.0, 1e-9), (4,), 3, 1e-17, source="cubic law")
    calibration = TDSECalibration(
        "cubic-law",
        "research",
        basis.identity,
        (400e-9, 1.6e-6),
        source="cubic law",
        limitations=("no atomic calculation",),
    )
    return TDSEGasResponse(
        "helium", basis, 1e-17, "tdse_native", 1.0, calibration, TDSESampling(1)
    )


@pytest.mark.parametrize("model", ["sae", "tdcis"])
def test_the_other_atomic_models_are_the_kerr_run_too(monkeypatch, model):
    """T1 with the manufactured provider of the single-active-electron model and of
    argon's: what reaches each mode does not depend on the model's records."""
    monkeypatch.setattr(_pyroraptor.sys, "version_info", (3, 14, 0))
    if model == "sae":
        simulation = _tdse(2, tdse=_cubic_sae(monkeypatch), trange=100e-15)
    else:
        fake = install(monkeypatch)
        fake.response = alpha_law(1.0, cubic=1.0, gamma=GAMMA, material="Ar")
        response = argon_response(kerr_model="tdse_native", atomic_window=None)
        simulation = _tdse(2, tdse=response, gas="Ar")
    descriptor = tdse_descriptor(simulation.translate().route)
    assert descriptor is not None and descriptor.response.model == model
    _assert_the_kerr_run(simulation)


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_launched_modes_on_a_kronrod_rule_are_the_kerr_run(fake, backend):
    """HE_11 and HE_12 both launched drive every cross term of the cubic. The embedded
    rule's indicator comes from the same node currents and makes no call (T10)."""
    parent = _tdse(2, backend, rule="gauss_kronrod", n_r=9)
    field0 = _launched(parent, 0.6)
    output = _assert_the_kerr_run(_rebuilt(parent, parent.responses, field0), field0)
    execution = plain(output.outcome.execution)
    projection = execution["tdse_last_evaluation"]["projection"]
    assert projection["available"] is True
    assert projection["kind"] == "embedded_same_rows"
    calls, logical = execution["atomic_calls"], plain(output.outcome.logical_calls)
    # One call of all nine rows per evaluation, and the consistency check's.
    assert calls["attempted"] == (
        calls["diagnostic_calls"] + logical["startup"] + logical["predictor"]
    )
    for source in ("complete_source", "remainder_source"):
        largest = execution["tdse_projection_extrema"]["largest"][source]
        last = projection[source]["modes"]
        assert len(largest) == len(last) == 2
        for held, one in zip(largest, last, strict=True):
            assert held["relative_difference"] >= one["relative_difference"] > 0.0


# --- T2: the source in SI units, before any propagation -------------------------------


def _overlap(*orders: int) -> float:
    """Return ``int e_a e_b e_c e_d dA / sqrt(N_a N_b N_c N_d)`` in V^4 m^-2 W^-2.

    ``e_m = J_0(u_0m r/a)`` and ``N_m = (eps0 c / 2) pi a^2 J_1(u_0m)^2``, with a
    400-point Gauss-Legendre rule in ``r/a``: independent of solprop's quadrature and
    normalisation.
    """
    zeros = special.jn_zeros(0, 4)
    nodes, weights = np.polynomial.legendre.leggauss(400)
    x = (nodes + 1) / 2
    norm = EPS0 * C / 2 * np.pi * _RADIUS**2
    profiles = [
        special.j0(zeros[m - 1] * x) / np.sqrt(norm * special.j1(zeros[m - 1]) ** 2)
        for m in orders
    ]
    area = weights / 2 * 2 * np.pi * x * _RADIUS**2
    return float(np.sum(area * np.prod(profiles, axis=0)))


def _evaluated(simulation, lab=None, *, problem=None, cubic=1.0):
    """One evaluation of the fake's law through the shared assembly at the launch.

    Returns the problem, its scalars, the lab-frame spectrum, the source and the
    diagnostics.
    """
    problem = simulation.translate() if problem is None else problem
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None
    lab = np.array(problem.initial.field0) if lab is None else lab
    bundle = scalars(problem, 0.0, 0.0)
    fields = tdse_source.node_fields(problem, lab, bundle)
    law = alpha_law(1.0, cubic=cubic, gamma=GAMMA)
    first, total = law(fields, descriptor.spacing)
    result = TDSEResult(
        total,
        first,
        input_identity=waveform_identity(fields),
        configuration_identity=descriptor.identity,
        valid=np.ones(fields.shape, dtype=bool),
        shadow_orders=(1,),
    )
    polarisation, current = tdse_source.atomic_sources(fields, result, problem, bundle)
    source, diagnostics = tdse_source.project_atomic_sources(
        polarisation,
        current,
        result,
        problem,
        bundle,
        prefactor_at(problem.responses, 0.0),
        edge=tdse_source.atomic_edge_source(result, problem, bundle),
    )
    return problem, bundle, lab, source[:, 0], plain(diagnostics)


@pytest.mark.parametrize("refinement", [1, 2])
def test_the_launch_s_source_is_the_overlap_integral_in_si_units(refinement):
    """(a) mode 1's source from its own overlap and the physical time series, which
    checks the pad and crop scales, the normalisation and the sign once each; (b) every
    other mode's from mode 1's, with the signed overlap ratios."""
    response = hacc_response(
        preset_basis(1), atomic_window=None, sampling=TDSESampling(refinement)
    )
    # A window whose collar the unrefined lattice resolves too.
    simulation = _tdse(4, n_r=16, tdse=response, trange=100e-15)
    problem, bundle, lab, source, diagnostics = _evaluated(simulation)
    grids = problem.grids
    fine = np.zeros(grids.n_to // 2 + 1, dtype=np.complex128)
    fine[grids.crop_index] = lab[0, 0]
    physical = np.fft.irfft(fine, n=grids.n_to) * pad_scale(grids.n_t, grids.n_to)
    omega = 2 * np.pi * np.fft.rfftfreq(grids.n_to, grids.dt_fine)
    rate = (1j * omega * np.fft.rfft(physical**3))[grids.crop_index]
    weight = power_weight_at(problem, 0.0)[:, 0]
    active = grids.active_mask
    current = EPS0 * C / 2 * bundle.density * EPS0 * GAMMA * _overlap(1, 1, 1, 1) * rate
    expected = np.zeros_like(source[0])
    expected[active] = (
        -(grids.n_t / grids.n_to) / (2 * EPS0 * C) * current[active] / weight[0][active]
    )
    comparison = diagnostics["complete_source"]["modes"]
    largest = np.max(np.abs(source[0]))
    difference = np.abs(source[0] - expected)
    assert np.max(difference) <= 1e-9 * largest + comparison[0]["roundoff_floor"]
    resolved = np.abs(source[0]) > 1e-6 * largest
    assert np.count_nonzero(resolved) > 20
    signed = {2: 0.478542, 3: 0.022135, 4: -0.002372}
    for mode, quoted in signed.items():
        ratio = _overlap(mode, 1, 1, 1) / _overlap(1, 1, 1, 1)
        assert ratio == pytest.approx(quoted, abs=1e-6)
        predicted = np.zeros_like(source[0])
        predicted[active] = (
            weight[0][active] / weight[mode - 1][active] * ratio * source[0][active]
        )
        error = np.abs(source[mode - 1] - predicted)
        floor = comparison[mode - 1]["roundoff_floor"]
        assert np.all(error[resolved] <= 1e-11 * np.abs(source[0][resolved]) + floor)
        assert np.all(error[~resolved] <= 1e-11 * largest + floor)


# --- T3: coherent growth --------------------------------------------------------------


def test_generated_energy_grows_as_length_squared_and_launch_energy_cubed(fake):
    """The HE_12 energy a segment generates from HE_11 is coherent: over a factor four
    in each, its exponents are 2 in length and 3 in launched energy."""

    def generated(energy):
        positions, fields = _planes(_run(_tdse(2, energy=energy, length=8 * _STEP)))
        assert np.all(fields[0, 1] == 0)
        return positions, np.sum(np.abs(fields[:, 1]) ** 2, axis=-1)

    positions, weak = generated(1e-3)
    _, strong = generated(4e-3)
    at = [int(np.flatnonzero(positions == n * _STEP)[0]) for n in (2, 8)]
    in_length = np.log(weak[at[1]] / weak[at[0]]) / np.log(4)
    in_energy = np.log(strong[at[1]] / weak[at[1]]) / np.log(4)
    assert in_length == pytest.approx(2.0, rel=0.01)
    assert in_energy == pytest.approx(3.0, rel=0.01)


# --- T4: one mode is the route it was -------------------------------------------------


def _one_mode() -> Any:
    return _tdse(1, rule="field_scale", n_r=2, collar=True)


def test_one_mode_keeps_its_identities_and_numbers(fake, ndarrays_regression):
    """The two strings and the stored field are those of the code before several
    modes were admitted."""
    output = _run(_one_mode())
    descriptor = tdse_descriptor(_one_mode().translate().route)
    assert descriptor is not None
    assert descriptor.identity == _IDENTITY
    if sys.platform == "linux" and platform.machine() == "x86_64":
        # What the configuration hash covers, without the radial rule's computed
        # weights: their last bits are the processor's own, even on one platform.
        record: Any = output.metadata.hashed()
        rule = {k: v for k, v in record["quadrature"].items() if k != "weights"}
        assert len(rule) == len(record["quadrature"]) - 1
        record |= {"quadrature": rule}
        assert canonical_digest(record) == _CONFIGURATION
    field = _planes(output)[1][-1, 0]
    scale = float(np.max(np.abs(field)))
    evaluations = plain(output.outcome.execution)["tdse_projection_extrema"][
        "accepted_evaluations"
    ]
    ndarrays_regression.check(
        {"real": field.real, "imag": field.imag},
        default_tolerance={"rtol": 0.0, "atol": 16 * EPS * evaluations * scale},
    )


_IDENTITY = "9c7e7912230e3b7a2890fce08722a0cc83e3fe53baf81aea9e0c62efb0c40b61"
_CONFIGURATION = "807dfe8f728fb2d03eccaa211757b30f8df9a254264cf6c1df99dacebaff937f"


# --- T6: the one-mode machinery at two modes ------------------------------------------


def _assert_resumed(path, whole) -> None:
    """Assert a file's resumed run is the uninterrupted one at their shared planes."""
    with open_file(path) as saved:
        resumed = saved.fields(convention="fft")[:, :, 0]
        positions = np.asarray(saved["z"])
    expected_positions, expected = _planes(whole)
    shared, ours, theirs = np.intersect1d(
        positions, expected_positions, return_indices=True
    )
    assert shared[-1] == expected_positions[-1] and shared.size >= 6
    evaluations = plain(whole.outcome.execution)["tdse_projection_extrema"][
        "accepted_evaluations"
    ]
    for mode in range(2):
        for one, other in zip(ours, theirs, strict=True):
            difference = np.linalg.norm(resumed[one, mode] - expected[other, mode])
            # Every mode's source is formed from the whole field, so its rounding is
            # HE_11's.
            assert difference <= _rounding(expected[other, 0], evaluations)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_capped_two_mode_run_resumes_to_the_uninterrupted_run(
    fake, backend, tmp_path
):
    whole = _run(_tdse(2, backend))
    path = tmp_path / "capped.h5"
    simulation = _tdse(2, backend, tdse_execution=TDSEExecution(max_atomic_calls=6))
    with pytest.raises(ResponseBudgetError):
        _run(simulation, path)
    stopped = read_resume_state(path)
    assert stopped.outcome is not None
    assert stopped.outcome.status == "budget_exhausted"
    assert plain(stopped.outcome.atomic_calls)["attempted"] <= 6
    first = plain(stopped.outcome.execution)["tdse_projection_extrema"]
    simulation.settings = dataclasses.replace(
        simulation.settings, tdse_execution=TDSEExecution(max_atomic_calls=1000)
    )
    _run(simulation, path, resume=True)
    final = read_resume_state(path)
    assert final.outcome is not None and final.outcome.status == "complete"

    # The uninterrupted run made the consistency check and cached it; the propagation
    # calls of the two sessions are those of the one run.
    def propagation(outcome):
        calls = plain(outcome.atomic_calls)
        return calls["attempted"] - calls["diagnostic_calls"]

    assert propagation(final.outcome) == propagation(whole.outcome)
    with open_file(path) as saved:
        assert saved.metadata is not None
        assert saved.metadata.configuration_hash() == (
            whole.metadata.configuration_hash()
        )
    _assert_resumed(path, whole)
    # The resumed session's indicator is its own (T10).
    second = plain(final.outcome.execution)["tdse_projection_extrema"]
    total = plain(whole.outcome.execution)["tdse_projection_extrema"]
    assert first["accepted_evaluations"] > 0
    assert (
        first["accepted_evaluations"] + second["accepted_evaluations"]
        == total["accepted_evaluations"]
    )


class _AfterSteps(NullReporter):
    """Raise SIGTERM once, after the third accepted step."""

    def __init__(self) -> None:
        self.accepted = 0

    def step(self, z, dz, accepted):
        del z, dz
        self.accepted += bool(accepted)
        if self.accepted == 3:
            signal.raise_signal(signal.SIGTERM)


@pytest.mark.skipif(
    signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL,
    reason="SIGTERM already has a handler in this process",
)
@pytest.mark.parametrize("backend", BACKENDS)
def test_sigterm_stops_a_two_mode_run_and_a_resume_completes_it(
    fake, backend, tmp_path
):
    whole = _run(_tdse(2, backend))
    path = tmp_path / "stopped.h5"
    with pytest.raises(RunTerminated) as stopped:
        _run(_tdse(2, backend), path, progress=_AfterSteps())
    assert stopped.value.code == 128 + signal.SIGTERM
    state = read_resume_state(path)
    assert (
        state.outcome is not None and "terminated by SIGTERM" in state.outcome.message
    )
    _run(_tdse(2, backend), path, resume=True)
    final = read_resume_state(path)
    assert final.outcome is not None and final.outcome.status == "complete"
    _assert_resumed(path, whole)


def test_a_cap_inside_a_split_evaluation_is_refused_before_its_first_chunk(fake):
    """33 nodes at 32 rows a call are two calls an evaluation, reserved together."""
    execution = TDSEExecution(max_batch_rows=32, max_atomic_calls=2)
    simulation = _tdse(
        2, rule="gauss_kronrod", n_r=33, tdse_execution=execution, length=_STEP
    )
    before = len(fake.calls)
    with pytest.raises(ResponseBudgetError):
        _run(simulation)
    # The consistency check's one row alone: the second call left cannot pay for an
    # evaluation's two chunks.
    assert [call.shape[0] for call in fake.calls[before:]] == [1]


def test_a_failed_last_chunk_fails_the_evaluation_with_both_calls_charged(
    fake, tmp_path
):
    execution = TDSEExecution(max_batch_rows=5, max_atomic_calls=1000)
    simulation = _tdse(2, tdse_execution=execution)
    law, rows = fake.response, []

    def failing(fields, spacing):
        rows.append(fields.shape[0])
        if rows[-2:] == [5, 3] and len(rows) > 12:
            raise RuntimeError("manufactured second-chunk failure")
        return law(fields, spacing)

    fake.response = failing
    path = tmp_path / "failed.h5"
    with pytest.raises(BackendError, match="manufactured second-chunk failure"):
        _run(simulation, path)
    state = read_resume_state(path)
    assert state.outcome is not None and state.outcome.status == "failed"
    calls = plain(state.outcome.atomic_calls)
    assert calls["attempted"] == len(rows)
    assert calls["failed_calls"] == 1
    assert plain(state.outcome.execution)["tdse"]["failures"]


def test_a_two_mode_archive_replays_each_mode_s_source(fake, tmp_path):
    """Rows are nodes, each driven by every mode's field. On a pressure gradient, the
    archived node currents, the stored maps and the rebuilt problem's power weights and
    density give each mode's source again."""
    parent = _tdse(
        2,
        pressure=(0.1, 0.2),
        tdse_execution=TDSEExecution(max_batch_rows=3),
        length=2 * _STEP,
    )
    simulation = _rebuilt(parent, parent.responses, _launched(parent, 0.6))
    problem = simulation.translate()
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None
    before = len(fake.calls)
    output = _run(simulation, tdse_archive=TDSEArchive(tmp_path / "run.tdse.h5"))
    calls = fake.calls[before:]
    with open_tdse_archive(tmp_path / "run.tdse.h5") as reader:
        (session,) = reader.sessions
        context: Any = session.context
        evaluations = [one for one in reader.evaluations() if one.z is not None]
        drives, totals, shadows = (
            [
                np.concatenate(
                    [reader.load(item, name, chunk=part.index) for part in item.chunks]
                )
                for item in evaluations
            ]
            for name in ("drive", "total_current", "shadow/total_current")
        )
        last = evaluations[-1].z
    assert last is not None
    grids, transform = problem.grids, problem.transform
    assert context["n_nodes"] == 8 and context["n_modes"] == 2
    assert_array_equal(context["transform_synthesis"], transform.synthesis)
    assert_array_equal(context["transform_projection"], transform.projection)
    scale = pad_scale(grids.n_t, grids.n_to)
    assert context["pad_scale"] == scale > 1.0
    profiles = np.array(context["modal_profiles"])
    np.testing.assert_allclose(profiles * scale, transform.synthesis, rtol=2 * EPS)
    # P = (eps0 c / 2) A U^T, the area weights being in the context already.
    np.testing.assert_allclose(
        EPS0 * C / 2 * np.array(context["node_weights_m2"]) * profiles.T,
        transform.projection,
        rtol=1e-14,
        atol=0,
    )
    # Eight nodes in chunks of at most three rows, every one sent and archived.
    sent = np.concatenate(calls[1:])
    assert_array_equal(np.concatenate(drives), sent)
    # Replay the last evaluation.
    bundle = scalars(problem, last, last)
    remainder = totals[-1] - shadows[-1].reshape(totals[-1].shape)
    gate = descriptor.source_gate()
    gate = grids.t_window_fine if gate is None else gate
    projection = np.array(context["transform_projection"])
    omega = grids.omega
    active = grids.active_mask

    def transformed(values):
        return np.fft.rfft(projection @ values, axis=-1)[:, grids.crop_index][:, active]

    edge_free = transformed(gate * remainder) - transformed(
        descriptor.source_gate_derivative() * remainder
    ) / (1j * omega[active])
    weight = power_weight_at(problem, last)[:, 0][:, active]
    replayed = (
        -grids.crop_scale / (2 * EPS0 * C) * bundle.density * edge_free / weight
    ) * grids.omega_window[active]
    record = plain(output.outcome.execution)["tdse_last_evaluation"]
    assert record["z"] == last
    for mode, entry in enumerate(record["projection"]["complete_source"]["modes"]):
        assert np.linalg.norm(replayed[mode]) == pytest.approx(
            entry["norm"], abs=2 * entry["roundoff_floor"], rel=0
        )


def test_the_domain_record_is_the_peak_of_each_node_s_multimode_field(fake):
    """The preset's intensity check reads the field each node's atom is driven by, the
    sum of both launched modes and not HE_11's alone."""
    parent = _tdse(2)
    simulation = _rebuilt(parent, parent.responses, _launched(parent, 0.6))
    record = plain(_run(simulation).outcome.execution)["tdse"]["last_call"]["domain"]
    expected = 0.5 * EPS0 * C * np.max(np.abs(fake.calls[-1]), axis=1) ** 2
    np.testing.assert_allclose(
        record["peak_intensity_w_per_m2"], expected, rtol=4 * EPS, atol=0
    )
    alone = plain(_run(parent).outcome.execution)["tdse"]["last_call"]["domain"]
    assert record["peak_intensity_w_per_m2"][0] > alone["peak_intensity_w_per_m2"][0]


# --- T7: the cost warning, and the refusals of the capillary entry point --------------


@pytest.mark.parametrize(
    ("rows", "calls"), [(8, "1 atomic call at"), (5, "2 atomic calls at")]
)
def test_the_cost_warning_of_several_modes_gives_the_calls_of_an_evaluation(
    fake, rows, calls
):
    execution = TDSEExecution(max_batch_rows=rows)
    simulation = _tdse(2, tdse_execution=execution, length=_STEP)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SolpropWarning)
        warnings.simplefilter("always", TDSECostWarning)
        with pytest.warns(TDSECostWarning, match=calls) as record:
            simulation.run(None, progress="none")
    (warning,) = [one for one in record if one.category is TDSECostWarning]
    message = str(warning.message)
    assert "2 modes" in message and "8 nodes" in message
    assert "field_scale" not in message


@pytest.mark.parametrize(
    ("changes", "kind", "message"),
    [
        (
            {"rule": "field_scale", "n_r": 4},
            ModeError,
            "field-scale radial rule needs exactly one",
        ),
        (
            {"noise": "modified", "seed": 1},
            DriverError,
            "refuses noise='modified'",
        ),
        ({"wall": CoherentWall()}, DriverError, "uncoupled modal capillary route"),
        ({"mode_average": True}, DriverError, "leave mode_average=True unset"),
    ],
    ids=["field-scale", "modified-noise", "wall", "averaged"],
)
def test_a_two_mode_capillary_outside_the_route_is_refused_by_name(
    changes, kind, message
):
    with warnings.catch_warnings(), pytest.raises(kind, match=message):
        # The builder discourages a noise ensemble of an atomic run before refusing.
        warnings.simplefilter("ignore", SolpropWarning)
        _tdse(2, **changes).translate()


# --- section 4.7: the group-delay record ----------------------------------------------


def test_the_group_delay_record_follows_the_modes_and_the_segment(fake):
    """HE_1m trails HE_11 by ``(u_0m^2 - u_01^2) lambda^2 / (8 pi^2 a^2 c)`` a metre,
    the leading term of the Marcatili index; the exact index differs by its next term,
    of relative size ``(u lambda / 2 pi a)^2`` below 1e-4 here."""
    record = plain(_run(_tdse(3)).outcome.execution)["tdse"]["group_delays"]
    zeros = special.jn_zeros(0, 3)
    per_metre = (zeros**2 - zeros[0] ** 2) * (800e-9 / (np.pi * _RADIUS)) ** 2 / (8 * C)
    np.testing.assert_allclose(
        record["relative_to_first_s"], per_metre * _LENGTH, rtol=1e-3, atol=1e-30
    )
    # A co-moving run's frame is HE_11's.
    assert record["in_frame_s"] == record["relative_to_first_s"]
    assert record["segment_m"] == [0.0, _LENGTH]
    assert record["window_plateau_s"] is None
    single = plain(_run(_one_mode()).outcome.execution)["tdse"]
    assert "group_delays" not in single


def test_a_fixed_frame_s_delays_are_measured_from_it(fake):
    window = TDSEAtomicWindow(24e-15, 4e-15, "none")
    parent = _tdse(2, tdse=hacc_response(preset_basis(1), atomic_window=window))
    relative = plain(_run(parent).outcome.execution)["tdse"]["group_delays"]
    moving = Frame.comoving(parent.grid)
    beta1 = frame_quantities(parent.modes[0], moving)[1]
    offset = 1e-12
    frame = dataclasses.replace(moving, beta1=beta1 - offset)
    simulation = Simulation(
        parent.grid,
        parent.modes,
        parent.responses,
        parent._field0,
        settings=parent.settings,
        noise=None,
        profiles=parent.profiles,
        frame=frame,
    )
    record = plain(_run(simulation).outcome.execution)["tdse"]["group_delays"]
    np.testing.assert_allclose(
        np.subtract(record["in_frame_s"], relative["in_frame_s"]),
        offset * _LENGTH,
        rtol=1e-6,
    )
    assert record["relative_to_first_s"] == relative["relative_to_first_s"]
    descriptor = tdse_descriptor(simulation.translate().route)
    assert descriptor is not None and descriptor.atomic_window is not None
    assert record["window_plateau_s"] == list(descriptor.atomic_window.gate[1:3])


def test_a_frame_at_another_frequency_moves_the_first_mode(fake):
    """The operator takes HE_11's beta_1 at the frame's reference, not the grid's."""
    parent = _tdse(2)
    grid_frame = Frame.comoving(parent.grid)
    frame = dataclasses.replace(grid_frame, omega0=1.2 * grid_frame.omega0)
    simulation = Simulation(
        parent.grid,
        parent.modes,
        parent.responses,
        parent._field0,
        settings=parent.settings,
        noise=None,
        profiles=parent.profiles,
        frame=frame,
    )
    record = plain(_run(simulation).outcome.execution)["tdse"]["group_delays"]
    first = parent.modes[0]
    slip = frame_quantities(first, grid_frame)[1] - frame_quantities(first, frame)[1]
    assert abs(slip) > 1e-16  # s/m; zero in a record that took the grid's frequency
    assert record["in_frame_s"][0] == pytest.approx(slip * _LENGTH, rel=1e-6)
    assert record["relative_to_first_s"][0] == 0.0


# --- T9: the window's field share -----------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_window_record_is_each_mode_s_share_outside_the_plateau(fake, backend):
    """HE_12 launched 6 fs late, HE_13 empty: shares of ``sum a_m^2`` formed here."""
    window = TDSEAtomicWindow(20e-15, 2e-15, "none")
    parent = _tdse(
        3, backend, tdse=hacc_response(preset_basis(1), atomic_window=window)
    )
    field0 = _launched(parent, 0.3, 0.0, delay=6e-15)
    simulation = _rebuilt(parent, parent.responses, field0)
    problem = simulation.translate()
    descriptor = tdse_descriptor(problem.route)
    assert descriptor is not None and descriptor.atomic_window is not None
    _, one_low, one_high, _ = descriptor.atomic_window.gate
    grids = problem.grids
    times = (np.arange(grids.n_to) - grids.n_to / 2) * grids.dt_fine
    lab = np.array(problem.initial.field0)
    fields = tdse_source.node_fields(problem, lab, scalars(problem, 0.0, 0.0))
    record: Any = tdse_source.window_field_share(problem, lab, fields)
    fine = np.zeros((3, grids.n_to // 2 + 1), dtype=np.complex128)
    fine[:, grids.crop_index] = lab[:, 0]
    amplitudes = np.fft.irfft(fine, n=grids.n_to, axis=-1)
    weights = problem.transform.node_weights
    assert weights is not None

    def shares(power):
        total = np.sum(power)
        return {
            "leading": np.sum(power[times < one_low]) / total,
            "trailing": np.sum(power[times > one_high]) / total,
        }

    # Sums of n squares, each to a few eps relative; the transforms' own rounding is
    # relative to the mode's norm.
    allowed = 64 * EPS * np.log2(grids.n_to)
    for mode in range(2):
        for side, value in shares(amplitudes[mode] ** 2).items():
            assert record["modes"][mode][side] == pytest.approx(value, abs=allowed)
    assert record["modes"][1]["trailing"] > 10 * record["modes"][0]["trailing"]
    assert record["modes"][2] is None
    for side, value in shares(weights @ fields**2).items():
        assert record["field"][side] == pytest.approx(value, abs=allowed)
    # The run records the last evaluation's.
    held = plain(_run(simulation).outcome.execution)["tdse_last_evaluation"]
    assert held["window_field_share"]["modes"][1]["trailing"] == pytest.approx(
        record["modes"][1]["trailing"], rel=1e-2
    )


def test_a_run_without_a_window_has_no_window_record(fake):
    last = plain(_run(_tdse(2)).outcome.execution)["tdse_last_evaluation"]
    assert "window_field_share" not in last
    problem = _tdse(2).translate()
    route: Any = problem.route
    bare = dataclasses.replace(problem, route=dataclasses.replace(route, tdse=None))
    lab = np.array(problem.initial.field0)
    with pytest.raises(BackendError, match="requires a TDSE descriptor"):
        tdse_source.window_field_share(bare, lab, np.zeros((1, problem.grids.n_to)))


# --- T10: the per-mode embedded indicator ---------------------------------------------


def _with_projections(problem, projection, embedded):
    """`problem` with other fine and embedded projections."""
    transform = dataclasses.replace(
        problem.transform, projection=projection, projection_coarse=embedded
    )
    return dataclasses.replace(
        problem, route=dataclasses.replace(problem.route, transform=transform)
    )


def _projected_by(problem, projection):
    """`problem` with `projection` as its rule's fine and embedded projection."""
    held = np.array(projection)
    held.setflags(write=False)
    return _with_projections(problem, held, held)


def test_the_indicator_is_each_mode_s_own_coarse_projection():
    """Per mode, against the same rows projected by the embedded rule alone."""
    simulation = _tdse(2, rule="gauss_kronrod", n_r=9)
    problem = simulation.translate()
    lab = np.array(problem.initial.field0)
    lab[1] = 0.6 * lab[0]
    _, _, _, source, diagnostics = _evaluated(simulation, lab)
    embedded = _projected_by(problem, problem.transform.projection_coarse)
    _, _, _, coarse, _ = _evaluated(simulation, lab, problem=embedded)
    window = problem.grids.omega_window
    for mode, entry in enumerate(diagnostics["complete_source"]["modes"]):
        fine, other = source[mode] * window, coarse[mode] * window
        floor = entry["roundoff_floor"]
        assert entry["norm"] == pytest.approx(np.linalg.norm(fine), rel=1e-14)
        assert entry["embedded_norm"] == pytest.approx(np.linalg.norm(other), rel=1e-14)
        assert entry["absolute_difference"] == pytest.approx(
            np.linalg.norm(other - fine), abs=floor
        )
        assert entry["relative_difference"] == (
            entry["absolute_difference"] / entry["norm"]
        )
        assert entry["difference_above_floor"] > 0.0


def test_an_error_in_a_weak_mode_is_flagged_in_that_mode():
    """Half of HE_13's embedded projection is lost: 0.5 in its own entry, and about a
    hundredth in the norm over every mode."""
    simulation = _tdse(3, rule="gauss_kronrod", n_r=33)
    problem = simulation.translate()
    planted = np.array(problem.transform.projection)
    planted[2] *= 0.5
    planted.setflags(write=False)
    problem = _with_projections(problem, problem.transform.projection, planted)
    entry = _evaluated(simulation, problem=problem)[-1]["complete_source"]
    assert entry["relative_difference"] < 0.02
    # The other two modes' embedded projection is their fine one, to the bit.
    assert [one["relative_difference"] for one in entry["modes"]] == [
        0.0,
        0.0,
        pytest.approx(0.5, rel=1e-12),
    ]


def test_an_exactly_cancelling_remainder_has_no_relative_difference():
    simulation = _tdse(2, rule="gauss_kronrod", n_r=9)
    entry = _evaluated(simulation, cubic=0.0)[-1]["remainder_source"]
    for one in entry["modes"]:
        assert one["floor_dominated"] is True
        assert one["relative_difference"] is None


def _projection(*differences) -> dict[str, object]:
    modes = [{"relative_difference": one} for one in differences]
    return {"complete_source": {"modes": modes}, "remainder_source": {"modes": modes}}


def test_the_extrema_rank_accepted_evaluations_and_count_the_others():
    log = tdse_source.EvaluationLog()
    empty: Any = log.metadata()
    assert empty["tdse_projection_extrema"]["largest"] == {}
    attempts = [
        (True, [("startup", 0.0, 0.1, None), ("predictor", 1.0, 0.3, None)]),
        (False, [("predictor", 2.0, 0.9, 0.9)]),
        # Abandoned: a failure before the decision.
        (None, [("predictor", 2.0, 0.8, 0.8)]),
        (True, [("predictor", 1.5, 0.2, 0.4)]),
        (True, [("predictor", 2.5, 0.3, 0.1)]),
    ]
    for accepted, evaluations in attempts:
        log.begin()
        for purpose, z, *differences in evaluations:
            log.evaluated(purpose, z, _projection(*differences), None)
        if accepted is not None:
            log.decided(accepted=accepted)
    record: Any = log.metadata()
    extrema = record["tdse_projection_extrema"]
    assert extrema["accepted_evaluations"] == 4
    assert extrema["rejected_evaluations"] == 1
    # HE_11's worst is the earlier evaluation, which an equal later one leaves; its
    # number counts every evaluation of the session.
    assert extrema["largest"]["complete_source"] == [
        {
            "relative_difference": 0.3,
            "z": 1.0,
            "evaluation": 1,
            "purpose": "predictor",
        },
        {
            "relative_difference": 0.4,
            "z": 1.5,
            "evaluation": 4,
            "purpose": "predictor",
        },
    ]
    assert record["tdse_last_evaluation"]["z"] == 2.5


# --- T11: a short balance -------------------------------------------------------------


def test_a_linear_atom_does_no_nonlinear_work_in_a_lossy_guide(fake):
    """With a zero remainder the run is the linear propagation of the same guide."""
    fake.response = alpha_law(1.0)
    parent = _tdse(2, length=0.01, dz_init=1e-3, dz_max=1e-3, trange=80e-15)
    field0 = _launched(parent, 0.6)
    output = _run(_rebuilt(parent, parent.responses, field0))
    positions, ours = _planes(output)
    _, linear = _planes(_run(_kerr(parent, chi3=0.0, field0=field0)))
    evaluations = plain(output.outcome.execution)["tdse_projection_extrema"][
        "accepted_evaluations"
    ]
    powers = np.sum(np.abs(linear) ** 2, axis=-1)
    assert np.all(powers[-1] < powers[0])
    for mode in range(2):
        difference = np.linalg.norm(ours[-1, mode] - linear[-1, mode])
        assert difference <= _rounding(linear[-1, 0], evaluations)
    assert positions[-1] == 0.01


def _defects(step, length=0.032) -> tuple[np.ndarray, np.ndarray]:
    """Each mode's energy change less its loss and the source's work, and its change.

    In units of ``sum |b_m|^2`` over the coarse bins, ``b_m = sqrt(W_m) a_m`` the saved
    amplitude: ``d|b|^2/dz = 2 Re(b* sqrt(W) s) - alpha |b|^2``, both terms integrated
    by the trapezoid rule over the accepted planes, with ``s`` formed here from the law.
    """
    parent = _tdse(
        2,
        length=length,
        dz_init=step,
        dz_max=step,
        rtol=1e-3,
        energy=1e-4,
        n_r=12,
        trange=80e-15,
    )
    positions, fields = _planes(_run(parent))
    problem = parent.translate()
    root = np.sqrt(np.real(power_weight_at(problem, 0.0)))[:, 0]
    active = problem.grids.active_mask
    omega = problem.grids.omega[active]
    loss = np.zeros((2, omega.size))
    for mode, one in enumerate(parent.modes):
        loss[mode] = 2 * omega / C * np.imag(one.neff(omega, 0.0))
    rates = np.zeros((positions.size, 2))
    for plane, field in enumerate(fields):
        lab = np.zeros_like(field)
        lab[:, active] = field[:, active] / root[:, active]
        source = _evaluated(parent, lab[:, None], problem=problem)[3]
        source = source * problem.grids.omega_window
        work = 2 * np.real(np.conj(field) * root * source)
        rates[plane] = np.sum(work, axis=-1) - np.sum(
            loss * np.abs(field[:, active]) ** 2, axis=-1
        )
    energies = np.sum(np.abs(fields) ** 2, axis=-1)
    change = energies[-1] - energies[0]
    return np.abs(change - np.trapezoid(rates, positions, axis=0)), np.abs(change)


def test_the_source_s_work_is_each_mode_s_energy_change(fake):
    """The defect of the balance falls with the square of the step, and at the finest
    step is below 1e-4 of each mode's energy change."""
    steps = [4e-3, 2e-3, 1e-3]
    defects = np.array([_defects(step)[0] for step in steps])
    _, change = _defects(steps[-1])
    orders = np.log2(defects[:-1] / defects[1:])
    np.testing.assert_allclose(orders, 2.0, atol=0.3)
    assert np.all(defects[-1] < 1e-4 * change)
