# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise interior launches and restartable stops on tiny optical problems."""

import dataclasses
from typing import Any, cast

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from tests.backends.test_tdse_march import ManufacturedBinding
from tests.driver.test_resume import run_until
from tests.driver.test_run import NullBackend

from builders import load_reference
from march_bounds import assert_matched, march_bound
from solprop.backends.ledger import CallLedger
from solprop.backends.numpy_ref.session import HostSession
from solprop.backends.numpy_ref.workspace import NumpyWorkspace
from solprop.backends.registry import select
from solprop.backends.session import Start
from solprop.backends.sessions import start_session
from solprop.boundaries import absorber
from solprop.crystal import CrystalLaunch
from solprop.driver import Simulation, SimulationSettings, run_problem
from solprop.driver import inputs as inputs_module
from solprop.driver import resume as resume_module
from solprop.driver import runner as runner_module
from solprop.driver import simulation as simulation_module
from solprop.driver import tdse as runtime_module
from solprop.driver import tdse_run as tdse_run_module
from solprop.exceptions import (
    DriverError,
    ResponseBudgetError,
    TDSECostWarning,
)
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, RadialGrid
from solprop.linear import Frame
from solprop.modes.wall import CoherentWall
from solprop.noise import NoiseRealisation
from solprop.nonlinear.tdse import (
    TDSEBasis,
    TDSECalibration,
    TDSEExecution,
    TDSEGasResponse,
    TDSESampling,
)
from solprop.output import (
    CallbackOutput,
    MemoryOutput,
    RunOutcome,
    SavedPlane,
    StepHistory,
    read_resume_state,
)
from solprop.output.hdf5 import ResumeState, open_file
from solprop.output.metadata import RunMetadata
from solprop.output.records import Convention, TerminalCheckpoint
from solprop.output.serialisation import serialise
from solprop.profiles import PressureGradient
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule, PIController, RungeKutta
from solprop.stepper.multistep import Multistep
from solprop.translate import problem as problem_module
from solprop.translate.linop import power_weight_at
from solprop.translate.routes import tdse_descriptor
from solprop.translate.tdse import AtomicCallLedger

# These fixtures run a TDSE response on a multi-node Gauss-Kronrod rule on purpose;
# the run-start cost warning SEP 20 adds is filtered by its class alone and
# asserted once below (test_this_module_s_tdse_fixture_raises_the_cost_warning).
pytestmark = pytest.mark.filterwarnings("ignore::solprop.exceptions.TDSECostWarning")


def tiny_simulation(*, max_calls=None):
    return Simulation.from_gnlse(
        0.0,
        1e-5,
        [0.0, 0.0, -1e-26],
        wavelength=800e-9,
        wavelength_limits=(500e-9, 1.6e-6),
        trange=200e-15,
        fwhm=20e-15,
        peak_power=1.0,
        n_save=2,
        backend="numpy_ref",
        integrator=Multistep(max_calls=max_calls),
        dz_init=1e-6,
        dz_max=1e-6,
        noise=None,
    )


@pytest.fixture
def atomic_simulation():
    parent = Simulation.from_capillary(
        256e-6,
        1e-5,
        "He",
        0.1,
        wavelength=800e-9,
        wavelength_limits=(400e-9, 1.6e-6),
        trange=60e-15,
        fwhm=6e-15,
        energy=1e-9,
        modes=1,
        n_r=4,
        n_save=2,
        plasma=False,
        noise=None,
        backend="numpy_ref",
        integrator=Multistep(),
    )
    basis = TDSEBasis(
        "manufactured", (0.0, 1e-9), (8,), 5, 1e-16, source="contract fixture"
    )
    calibration = TDSECalibration(
        "research-fixture",
        "research",
        basis.identity,
        (400e-9, 2e-6),
        source="contract fixture",
        limitations=("unqualified",),
    )
    response = TDSEGasResponse(
        "helium", basis, 1e-19, "tdse_native", 1.0, calibration, TDSESampling(2)
    )
    return Simulation(
        parent.grid,
        parent.modes,
        [response],
        parent._field0,
        settings=dataclasses.replace(
            parent.settings,
            tdse_execution=TDSEExecution(max_atomic_calls=4),
            stats=StatsSpec(names=("energy", "peak_power")),
        ),
        noise=None,
        profiles=parent.profiles,
        configuration=parent.configuration,
        frame=parent.frame,
    )


def test_with_input_retains_absolute_tables_and_filters_only_explicit_launch():
    simulation = tiny_simulation()
    original = simulation.translate()
    launch = simulation.with_input(simulation._field0, initial_z=5e-6)
    problem = launch.translate()
    run_request = launch.run_request()
    assert launch.initial_z == problem.initial.z == 5e-6
    assert problem.linear is original.linear
    assert launch.grid is simulation.grid
    assert launch.frame is simulation.frame
    assert launch.metadata().initial_z == 5e-6
    assert (
        launch.metadata().configuration_hash()
        != simulation.metadata().configuration_hash()
    )
    assert_array_equal(run_request.stepper.save_planes, [1e-5])
    again = launch.with_input(launch._field0)
    assert again.initial_z == 5e-6
    assert_array_equal(again.settings.save_planes, launch.settings.save_planes)


def test_a_replaced_modal_input_is_copied_once_by_its_conversion(state_copies):
    # The power conversion is the launch's one copy: the problem takes the quotient
    # as its own, and a later change to the caller's array reaches neither.
    simulation = tiny_simulation()
    simulation.translate()
    field = np.array(simulation._field0)
    problem = simulation.with_input(field).translate()
    assert problem.transform.geometry is None
    # The one copy is the replaced input's; the translation takes no other.
    assert state_copies == [field.shape]
    launch = problem.initial.field0.copy()
    field[...] = 0.0
    assert_array_equal(problem.initial.field0, launch)
    assert np.any(launch)


@pytest.fixture
def state_copies(monkeypatch):
    """Record the shape of every copy the problem's initial arrays take."""
    copies = []
    original_copy = problem_module.frozen_copy

    def counted(values, dtype=None):
        result = original_copy(values, dtype)
        if result is not values:
            copies.append(np.shape(values))
        return result

    monkeypatch.setattr(problem_module, "frozen_copy", counted)
    return copies


def test_a_built_in_pulse_is_held_without_a_copy(state_copies):
    # solprop's own pulses build a new array: neither the simulation nor the problem
    # copies it, on a modal route or in free space.
    modal = tiny_simulation()
    problem = modal.translate()
    grid = EnvelopeGrid.from_limits(1e-4, 800e-9, (700e-9, 950e-9), 150e-15, thg=False)
    space = FreeGrid(4e-4, 4, 3e-4, 3, collar_fraction=0)
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-9), 1e-4
    )
    settings = SimulationSettings(
        save_planes=[1e-4], dz_max=5e-5, dz_init=5e-5, backend="numpy_ref"
    )
    free = Simulation.from_free(
        grid, space, SpatialMedium(), [], pulse, settings=settings, noise=None
    )
    spatial = free.translate()
    assert state_copies == []
    assert spatial.initial.field0 is free._field0
    assert not modal._field0.flags.writeable
    assert not problem.initial.field0.flags.writeable


def test_another_pulse_s_build_is_copied(state_copies):
    # A pulse that is not solprop's may hand back an array it keeps: it is copied, and
    # the pulse's array is neither shared nor frozen.
    simulation = tiny_simulation()

    class Kept:
        """A duck-typed pulse returning the array it holds."""

        def __init__(self, spectrum):
            self.spectrum = spectrum

        def build(self, grid):
            del grid
            return self.spectrum

    kept = Kept(np.array(simulation._field0))
    derived = simulation.with_input(kept)
    assert state_copies == [kept.spectrum.shape]
    assert kept.spectrum.flags.writeable
    assert not np.shares_memory(derived._field0, kept.spectrum)


def _free_from(field):
    """Return a small vacuum Cartesian simulation launched from the array `field`."""
    grid = EnvelopeGrid.from_limits(1e-4, 800e-9, (700e-9, 950e-9), 150e-15, thg=False)
    space = FreeGrid(4e-4, 4, 3e-4, 3, collar_fraction=0)
    # A flat transverse launch is the subject, not the boundary: no ramp, no monitor.
    settings = SimulationSettings(
        save_planes=[1e-4],
        dz_max=5e-5,
        dz_init=5e-5,
        backend="numpy_ref",
        spatial_absorber=False,
        boundary_check=None,
    )
    return Simulation.from_free(
        grid, space, SpatialMedium(), [], field, settings=settings, noise=None
    )


def _column_field():
    """Return a writeable launch for `_free_from`: one Gaussian column per column."""
    grid = EnvelopeGrid.from_limits(1e-4, 800e-9, (700e-9, 950e-9), 150e-15, thg=False)
    column = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-9).build(grid)
    return np.broadcast_to(column, (12, 1, grid.n_omega)).copy()


def test_changing_the_input_array_after_construction_changes_nothing(state_copies):
    # What was passed is what runs: the array is copied once, when the simulation is
    # built, and the translated problem holds that copy rather than a second one.
    field = _column_field()
    reference = _free_from(field.copy())
    simulation = _free_from(field)
    field *= 10.0
    assert state_copies.count(field.shape) == 2  # one per simulation, no more
    problem = simulation.translate()
    assert np.shares_memory(problem.initial.field0, simulation._field0)
    assert np.shares_memory(simulation.initial, simulation._field0)
    assert field.flags.writeable
    estimated = simulation.estimate()
    output = simulation.run(progress="none")
    expected = reference.run(progress="none")
    assert isinstance(output, MemoryOutput) and isinstance(expected, MemoryOutput)
    assert state_copies.count(field.shape) == 2
    assert estimated.memory == reference.estimate().memory
    # The same copied launch on the same backend: the entrance plane is the same bits.
    assert_array_equal(output.plane_field(0), expected.plane_field(0))
    assert (
        simulation.metadata().configuration_hash()
        == reference.metadata().configuration_hash()
    )


def test_the_recorded_input_cannot_be_made_writeable(state_copies):
    # A view of the read-only copy: neither the run nor its record can be changed
    # through it, and it is taken back as it is by a simulation built from it.
    simulation = _free_from(_column_field())
    assert isinstance(simulation.initial, np.ndarray)
    with pytest.raises(ValueError, match="WRITEABLE"):
        simulation.initial.setflags(write=True)
    again = _free_from(simulation.initial)
    assert np.shares_memory(again._field0, simulation._field0)
    assert len(state_copies) == 1


def test_a_real_input_is_recorded_as_given_so_an_older_file_resumes(tmp_path):
    # Before the copy the record was the caller's float64 array itself: the record
    # keeps that dtype and those values, so the configuration and its hash are the
    # same, and a file written then resumes now.
    real = np.ascontiguousarray(np.real(_column_field()))
    before = _free_from(real)
    before._initial = real  # what the simulation recorded before it copied its input
    path = tmp_path / "part.h5"
    run_until(before, path, after=1)
    after = _free_from(real.copy())
    assert isinstance(after.initial, np.ndarray)
    assert after.initial.dtype == np.float64
    assert_array_equal(after.initial, real)
    assert (
        after.metadata().configuration_hash() == before.metadata().configuration_hash()
    )
    resumed = after.run(path, resume=True)
    assert resumed.n_saved == 2


@pytest.mark.parametrize("dtype", [">f8", "<f8", ">c16"])
def test_an_input_s_dtype_is_recorded_byte_order_and_all(dtype):
    # The record serialises the exact dtype string of an inline array: a big-endian
    # input keeps its byte order, so its configuration hash is what it was before the
    # simulation copied its input.
    given = _column_field()
    given = (np.real(given) if dtype.endswith("f8") else given).astype(dtype)
    before = _free_from(given)
    before._initial = given  # what the simulation recorded before it copied its input
    after = _free_from(given.copy())
    assert isinstance(after.initial, np.ndarray)
    assert after.initial.dtype == np.dtype(dtype)
    assert after._field0.dtype == np.complex128
    assert (
        after.metadata().configuration_hash() == before.metadata().configuration_hash()
    )


def test_a_modal_array_input_is_held_beside_its_converted_launch():
    # On a modal route the problem holds the launch converted to its internal
    # amplitude, a second state beside the simulation's copy.
    capillary = Simulation.from_capillary(
        256e-6,
        0.001,
        "He",
        0.1,
        wavelength=800e-9,
        wavelength_limits=(400e-9, 1.6e-6),
        trange=60e-15,
        fwhm=6e-15,
        energy=1e-9,
        modes=1,
        n_save=2,
        plasma=False,
        noise=None,
        backend="numpy_ref",
    )
    derived = capillary.with_input(np.array(capillary._field0))
    problem = derived.translate()
    assert not np.shares_memory(problem.initial.field0, derived._field0)


def test_a_wrongly_shaped_array_is_refused_before_it_is_copied(state_copies):
    field = _column_field()
    with pytest.raises(DriverError, match="spatial input must have shape"):
        _free_from(field[:-1])
    simulation = _free_from(field)
    with pytest.raises(DriverError, match="existing mode and grid shape"):
        simulation.with_input(field[:-1])
    assert state_copies == [field.shape]


def test_a_broadcast_input_is_copied_as_its_block_at_construction(state_copies):
    field = _column_field()
    row = np.array(field[:1])
    simulation = _free_from(np.broadcast_to(row, field.shape))
    row[...] = 0.0
    assert state_copies == [row.shape]
    assert simulation._field0.strides[0] == 0 and np.any(simulation._field0)
    assert np.shares_memory(simulation.translate().initial.field0, simulation._field0)


def test_a_replaced_array_input_is_copied_when_derived(state_copies):
    simulation = _free_from(_column_field())
    replacement = _column_field()
    derived = simulation.with_input(replacement)
    launch = np.array(derived.translate().initial.field0)
    replacement[...] = 0.0
    assert_array_equal(derived.translate().initial.field0, launch)
    assert state_copies.count(replacement.shape) == 2


def test_interior_input_uses_actual_z_modal_weight():
    simulation = Simulation.from_capillary(
        256e-6,
        0.001,
        "He",
        PressureGradient.two_point(0.001, 0.1, 1.0),
        wavelength=800e-9,
        wavelength_limits=(400e-9, 1.6e-6),
        trange=60e-15,
        fwhm=6e-15,
        energy=1e-9,
        modes=1,
        n_r=4,
        n_save=3,
        plasma=False,
        noise=None,
        backend="numpy_ref",
        integrator=Multistep(),
    )
    launch = simulation.with_input(simulation._field0, initial_z=0.0005)
    mask = simulation.grid.active_mask
    expected = simulation._field0[..., mask] / np.sqrt(
        np.real(
            simulation.modes[0].neff(simulation.grid.omega[mask], z=launch.initial_z)
        )
    )
    # The independently sampled effective index and its Chebyshev table agree to
    # the table fit accuracy; zero-position normalization differs by much more.
    assert_allclose(
        launch.translate().initial.field0[..., mask], expected, rtol=1e-9, atol=0
    )
    rebuilt = Simulation(
        simulation.grid,
        simulation.modes,
        simulation.responses,
        simulation._field0,
        settings=dataclasses.replace(simulation.settings, save_planes=[0.001]),
        initial_z=0.0005,
        noise=None,
        profiles=simulation.profiles,
        frame=simulation.frame,
        configuration=simulation.configuration,
    )
    assert_allclose(
        rebuilt.translate().initial.field0,
        launch.translate().initial.field0,
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.medium
def test_a_resume_divides_the_stored_field_by_the_modal_weight_at_its_position(
    tmp_path,
):
    """A resumed run on a pressure gradient continues the uninterrupted one.

    The file stores the interface amplitude ``sqrt(Re n_eff(z)) a``, and a resume that
    restores no march history (any Runge-Kutta method) starts from the stored field
    divided by the weight at the plane's position. On a fixed schedule both runs then
    take the same steps from the same state, so they agree to the matched march's
    rounding budget (SEP 25). Argon rising to 10 bar moves the weight by about 2e-3
    over the fibre, eight decades above that budget, so a weight taken anywhere else
    starts the continuation visibly mis-scaled. Medium: three short runs of a
    single-mode capillary, about 4 s on the reference.
    """
    length = 0.002
    planes = list(np.linspace(0.0, length, 5)[1:])

    def built():
        return Simulation.from_capillary(
            100e-6,
            length,
            "Ar",
            PressureGradient.two_point(length, 0.0, 10.0),
            wavelength=800e-9,
            wavelength_limits=(400e-9, 1.6e-6),
            trange=60e-15,
            fwhm=10e-15,
            energy=1e-9,
            plasma=False,
            noise=None,
            backend="numpy_ref",
            integrator=RungeKutta(),
            # A sixteen-step replay is far longer than the default collar's explicit
            # stability limit; the split step integrates its rate exactly.
            absorber_scheme="split_step",
            schedule=FixedSchedule.uniform(
                0.0, length, length / 16, save_planes=planes
            ),
            n_save=5,
        )

    whole, interrupted = tmp_path / "whole.h5", tmp_path / "part.h5"
    simulation = built()
    simulation.run(whole, progress="none")
    run_until(built(), interrupted, after=3)
    position = read_resume_state(interrupted).plane.z
    assert 0.0 < position < length
    problem = simulation.translate()
    mask = problem.grids.active_mask
    shift = np.max(
        np.abs(
            power_weight_at(problem, position)[..., mask]
            / power_weight_at(problem, 0.0)[..., mask]
            - 1.0
        )
    )
    bound = march_bound(problem, simulation.run_request())
    # The weight at the resume's position must differ from the entrance's by far more
    # than the budget, or a resume at the wrong position could pass.
    assert shift > 1e6 * bound
    built().run(interrupted, resume=True, progress="none")
    with open_file(interrupted) as resumed, open_file(whole) as reference:
        assert resumed["z"].tolist() == reference["z"].tolist()
        assert_matched(
            np.asarray(resumed["field"]),
            np.asarray(reference["field"]),
            bound,
            what="field",
        )


@pytest.mark.parametrize("z", [-1.0, np.nan, np.inf, 1e-5, 2e-5])
def test_interior_launch_refuses_invalid_position(z):
    simulation = tiny_simulation()
    with pytest.raises(DriverError, match="initial_z"):
        simulation.with_input(simulation._field0, initial_z=z)


def test_interior_launch_requires_explicit_field():
    simulation = tiny_simulation()
    # Only a crystal run holds a crystal launch, and it refuses with_input.
    assert not isinstance(simulation.initial, CrystalLaunch)
    with pytest.raises(DriverError, match="explicit modal spectrum"):
        simulation.with_input(simulation.initial, initial_z=5e-6)


@pytest.mark.medium
def test_interior_run_saves_its_actual_entrance_and_completes():
    simulation = tiny_simulation()
    launch = simulation.with_input(simulation._field0, initial_z=5e-6)
    output = launch.run(progress="none")
    assert isinstance(output, MemoryOutput)
    assert_array_equal(output["z"], [5e-6, 1e-5])
    assert output.outcome is not None and output.outcome.status == "complete"
    assert output.terminal_checkpoint is None


@pytest.mark.medium
def test_budget_stop_is_separate_and_resume_cannot_reset_its_budget(tmp_path):
    simulation = tiny_simulation(max_calls=4)
    path = tmp_path / "budget.h5"
    with pytest.raises(ResponseBudgetError):
        simulation.run(path, progress="none")
    stopped = read_resume_state(path)
    assert stopped.n_saved == 1
    assert 0 < stopped.plane.z < 1e-5
    assert stopped.checkpoint is not None and stopped.checkpoint.next_save_index == 0
    assert stopped.outcome is not None and stopped.outcome.status == "budget_exhausted"
    calls = stopped.outcome.logical_calls
    with pytest.raises(ResponseBudgetError):
        simulation.run(path, resume=True, progress="none")
    again = read_resume_state(path)
    assert again.plane.z == stopped.plane.z
    assert again.outcome is not None and again.outcome.logical_calls == calls
    assert_array_equal(again.plane.field, stopped.plane.field)
    assert again.history.n_steps == stopped.history.n_steps


def _loaded(backend, problem, run_request, start) -> int:
    """Load a run's start into a backend through its session, as the run does.

    Returns the start's first save plane still to propagate to; the backend is left
    loaded and open.
    """
    session = start_session(
        backend,
        problem,
        run_request.for_run(start_plane=start.plane_index),
        start,
        owns=False,
    )
    session.close()
    return start.plane_index


def _position(backend) -> float:
    """Return where the reference's last session left its march, m."""
    return float(backend.march.state.z)


def test_resume_uses_checkpoint_position_and_rejects_inconsistent_index(tmp_path):
    simulation = tiny_simulation()
    problem = simulation.translate()
    run_request = simulation.run_request()
    memory = MemoryOutput()
    memory.open(simulation.metadata())
    memory.save(SavedPlane(z=0.0, field=simulation._field0))
    memory.record_outcome(
        RunOutcome("failed", 5e-6),
        TerminalCheckpoint(SavedPlane(z=5e-6, field=simulation._field0), 0),
    )
    path = tmp_path / "checkpoint.h5"
    memory.to_file(path)
    state = read_resume_state(path)
    backend = select(
        "numpy_ref", problem, run_request, grid=simulation.grid, modes=simulation.modes
    )
    try:
        assert (
            _loaded(
                backend,
                problem,
                run_request,
                resume_module._start(simulation, problem, state),
            )
            == 0
        )
        assert _position(backend) == 5e-6
        assert state.checkpoint is not None
        invalid = dataclasses.replace(
            state, checkpoint=dataclasses.replace(state.checkpoint, next_save_index=1)
        )
        with pytest.raises(DriverError, match="next_save_index"):
            resume_module._start(simulation, problem, invalid)
    finally:
        backend.close()


def test_ordinary_resume_without_outcome_restores_plane_and_starts_fresh_ledgers(
    tmp_path,
):
    simulation = tiny_simulation()
    simulation.settings = dataclasses.replace(
        simulation.settings, save_planes=[5e-6, 1e-5]
    )
    problem = simulation.translate()
    run_request = simulation.run_request()
    memory = MemoryOutput()
    memory.open(simulation.metadata())
    memory.save(SavedPlane(z=0.0, field=simulation._field0))
    memory.save(SavedPlane(z=5e-6, field=simulation._field0))
    path = tmp_path / "without-outcome.h5"
    memory.to_file(path)
    state = read_resume_state(path)
    assert state.outcome is None
    backend = select(
        "numpy_ref", problem, run_request, grid=simulation.grid, modes=simulation.modes
    )
    try:
        assert (
            _loaded(
                backend,
                problem,
                run_request,
                resume_module._start(simulation, problem, state),
            )
            == 1
        )
        observed = cast("Any", backend).workspace.committed()
        assert _position(backend) == 5e-6
        assert_array_equal(
            observed[..., problem.grids.active_mask],
            problem.initial.field0[..., problem.grids.active_mask],
        )
        assert np.all(observed[..., ~problem.grids.active_mask] == 0)
        assert backend.metadata()["response_calls"] == CallLedger().to_record()
    finally:
        backend.close()


@pytest.mark.medium
def test_statistics_failure_keeps_drained_history_without_retrying_statistics(
    monkeypatch,
):
    simulation = tiny_simulation()
    problem = simulation.translate()
    run_request = simulation.run_request()
    backend = select(
        "numpy_ref", problem, run_request, grid=simulation.grid, modes=simulation.modes
    )
    calls = []
    # The session evaluates every observation's statistics on its workspace.
    original = NumpyWorkspace.stats

    def fail_second(self, spec, z):
        calls.append(1)
        if len(calls) == 2:
            raise DriverError("manufactured statistics failure")
        return original(self, spec, z)

    monkeypatch.setattr(NumpyWorkspace, "stats", fail_second)
    memory = MemoryOutput()
    try:
        with pytest.raises(DriverError, match="manufactured statistics failure"):
            run_problem(
                problem,
                backend,
                memory,
                start=Start.entrance(problem),
                metadata=simulation.metadata(),
                progress="none",
            )
    finally:
        backend.close()
    assert len(calls) == 2
    assert memory.n_saved == 1
    assert memory.outcome is not None and memory.outcome.status == "failed"
    assert memory.terminal_checkpoint is not None
    assert memory.terminal_checkpoint.plane.z == 1e-5
    assert memory.terminal_checkpoint.plane.step_history.n_steps > 0


def test_backend_construction_failure_closes_owned_binding(
    monkeypatch, atomic_simulation
):
    simulation = atomic_simulation
    closed = []

    class Binding:
        """The binding protocol, of which only `close` is reached."""

        ledger = None

        def evaluate(self, fields, *, z, purpose, density=None):
            raise AssertionError("not reached")

        reserve = release_reservation = restore_ledger = record_trial = evaluate
        metadata = memory_ledger = evaluate

        def close(self):
            closed.append("binding")

    # Native preparation is replaced, so this failure-path check never starts an
    # atomic runtime or imports the optional provider.
    monkeypatch.setattr(
        runtime_module, "prepare_binding", lambda *args, **kwargs: Binding()
    )

    def refuse(*args, **kwargs):
        raise DriverError("manufactured backend construction failure")

    for module in (simulation_module, runner_module):
        monkeypatch.setattr(module, "select", refuse)
    with pytest.raises(DriverError, match="construction failure"):
        simulation.run(progress="none")
    assert closed == ["binding"]


def test_tdse_refines_once_and_execution_does_not_change_scientific_identity(
    atomic_simulation,
):
    simulation = atomic_simulation
    assert simulation.grid.n_to == 2 * simulation._base_grid.n_to
    assert simulation.settings.absorber is not None
    old_boundary = absorber(
        simulation._base_grid,
        boundary_length=simulation.settings.absorber.reference_length,
    )
    assert_array_equal(
        simulation.settings.absorber.temporal_rate, old_boundary.temporal_rate
    )
    assert_array_equal(
        simulation.settings.absorber.spectral_rate, old_boundary.spectral_rate
    )
    assert_array_equal(
        simulation.settings.absorber.temporal_rate_fine[::2],
        old_boundary.temporal_rate_fine,
    )
    launch = simulation.with_input(simulation._field0, initial_z=5e-6)
    assert launch.grid.n_to == simulation.grid.n_to
    assert_array_equal(launch.grid.t, simulation.grid.t)
    identity = simulation.metadata().configuration_hash()
    simulation.settings = dataclasses.replace(
        simulation.settings,
        tdse_execution=TDSEExecution(
            device="cuda", max_atomic_calls=8, max_batch_rows=1
        ),
    )
    assert simulation.metadata().configuration_hash() == identity


def test_tdse_does_not_guess_how_to_resample_custom_absorbers(atomic_simulation):
    simulation = atomic_simulation
    standard = absorber(simulation._base_grid)
    custom = dataclasses.replace(
        standard, temporal_rate_fine=0.5 * standard.temporal_rate_fine
    )
    with pytest.raises(DriverError, match="custom absorber"):
        Simulation(
            simulation._base_grid,
            simulation.modes,
            simulation.responses,
            simulation._field0,
            settings=dataclasses.replace(simulation.settings, absorber=custom),
            noise=None,
            profiles=simulation.profiles,
            configuration=simulation.configuration,
        )


def test_tdse_refuses_implicit_execution_and_dense_saves(atomic_simulation):
    simulation = atomic_simulation
    # backend="auto" runs a TDSE response on native (SEP 49): no refusal.
    assert dataclasses.replace(simulation.settings, backend="auto").backend == "native"
    with pytest.raises(DriverError, match="tdse_execution"):
        simulation.settings = dataclasses.replace(
            simulation.settings, tdse_execution=None
        )
    with pytest.raises(DriverError, match="landed"):
        simulation.settings = dataclasses.replace(
            simulation.settings, interpolate_planes=True
        )


def write_atomic_state(
    simulation, path, *, complete=False, missing_ledger=False, metadata=None
):
    memory = MemoryOutput()
    memory.open(simulation.metadata() if metadata is None else metadata)
    memory.save(SavedPlane(z=0.0, field=simulation._field0))
    z = 1e-5 if complete else 5e-6
    checkpoint = (
        None
        if complete
        else TerminalCheckpoint(SavedPlane(z=z, field=simulation._field0), 0)
    )
    if complete:
        memory.save(SavedPlane(z=z, field=simulation._field0))
    memory.record_outcome(
        RunOutcome(
            "complete" if complete else "failed",
            z,
            logical_calls=CallLedger(startup=1, predictor=1).to_record(),
            atomic_calls={}
            if missing_ledger
            else dataclasses.asdict(AtomicCallLedger(4, 2, 0, 2, 0, 0)),
            execution={"tdse": {"device": "cpu"}},
        ),
        checkpoint,
    )
    memory.to_file(path)


@pytest.mark.parametrize("case", ["missing", "cap"])
def test_tdse_resume_refusal_precedes_native_preparation(
    atomic_simulation, monkeypatch, tmp_path, case
):
    simulation = atomic_simulation
    path = tmp_path / "invalid-resume.h5"
    write_atomic_state(simulation, path, missing_ledger=case == "missing")
    if case == "cap":
        simulation.settings = dataclasses.replace(
            simulation.settings, tdse_execution=TDSEExecution(max_atomic_calls=1)
        )

    def forbidden(*args, **kwargs):
        raise AssertionError("native preparation must follow resume admission")

    monkeypatch.setattr(runtime_module, "prepare_binding", forbidden)
    with pytest.raises(
        DriverError, match=r"cumulative call ledgers|below previously attempted"
    ):
        simulation.run(path, resume=True, progress="none")


def test_tdse_completed_resume_prepares_no_resources(
    atomic_simulation, monkeypatch, tmp_path
):
    path = tmp_path / "complete.h5"
    write_atomic_state(atomic_simulation, path, complete=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("completed output needs no new resources")

    monkeypatch.setattr(runtime_module, "prepare_binding", forbidden)
    for module in (simulation_module, runner_module):
        monkeypatch.setattr(module, "select", forbidden)
    output = atomic_simulation.run(path, resume=True, progress="none")
    assert output.n_saved == 2


@pytest.mark.medium
def test_resume_saves_checkpoint_on_missing_final_plane_before_completion(
    monkeypatch, tmp_path
):
    simulation = tiny_simulation()
    path = tmp_path / "missing-final.h5"
    # The session evaluates every observation's statistics on its workspace.
    original = NumpyWorkspace.stats
    attempts = []

    def fail_final(self, spec, z):
        attempts.append(1)
        if len(attempts) == 2:
            raise DriverError("manufactured final statistics failure")
        return original(self, spec, z)

    monkeypatch.setattr(NumpyWorkspace, "stats", fail_final)
    with pytest.raises(DriverError, match="final statistics"):
        simulation.run(path, progress="none")
    first = read_resume_state(path)
    assert first.n_saved == 1 and first.plane.z == 1e-5
    monkeypatch.setattr(NumpyWorkspace, "stats", original)
    simulation.run(path, resume=True, progress="none")
    finished = read_resume_state(path)
    assert finished.n_saved == 2
    assert finished.checkpoint is None
    assert finished.outcome is not None and finished.outcome.status == "complete"
    assert finished.history.n_steps == first.history.n_steps


@pytest.mark.parametrize("initial_z", [np.nan, -1.0, 1e-5, 2e-5])
def test_constructor_refuses_invalid_launch_before_translation(initial_z):
    simulation = tiny_simulation()
    with pytest.raises(DriverError, match="initial_z"):
        Simulation(
            simulation.grid,
            simulation.modes,
            simulation.responses,
            simulation._field0,
            settings=simulation.settings,
            initial_z=initial_z,
        )


def test_interior_launch_refuses_modified_noise_before_realisation():
    simulation = tiny_simulation()

    def launched(model):
        return Simulation(
            simulation.grid,
            simulation.modes,
            simulation.responses,
            simulation._field0,
            settings=simulation.settings,
            initial_z=5e-6,
            noise=NoiseRealisation(np.zeros_like(simulation._field0), 1, model),
        )

    with pytest.raises(DriverError, match="refuses the modified noise model"):
        launched("modified")
    # SEP 37: an explicit input draw enters at the launch.
    admitted = launched("input").noise
    assert admitted is not None
    assert admitted.model == "input"


def test_a_logical_ledger_continues_under_another_integrator():
    # The charged ledger stays with the earlier execution as provenance and is not
    # installed in a Runge-Kutta march (SEP 42 section 5.6).
    simulation = tiny_simulation(max_calls=None)
    problem = simulation.translate()
    run_request = simulation.run_request()
    run_request = run_request.with_stepper(
        dataclasses.replace(run_request.stepper, integrator=None)
    )
    saved = SavedPlane(z=5e-6, field=simulation._field0)
    outcome = RunOutcome(
        "failed", saved.z, logical_calls=CallLedger(startup=2).to_record()
    )
    state = ResumeState(
        simulation.metadata(), saved, 1, StepHistory.empty(), outcome=outcome
    )
    assert resume_module._validate_resume(problem, run_request, state, None) == 0


@pytest.mark.parametrize("case", ["outside", "field", "cap", "atomic"])
def test_resume_rejects_incompatible_state_before_backend_allocation(case):
    simulation = tiny_simulation(max_calls=1 if case == "cap" else None)
    problem = simulation.translate()
    saved = SavedPlane(z=5e-6, field=simulation._field0)
    outcome = None
    if case == "outside":
        saved = dataclasses.replace(saved, z=2e-5)
        message = "outside"
    elif case == "field":
        saved = dataclasses.replace(saved, field=np.full_like(saved.field, np.nan))
        message = "finite stored field"
    elif case == "cap":
        outcome = RunOutcome(
            "failed", saved.z, logical_calls=CallLedger(startup=2).to_record()
        )
        message = "below previously"
    else:
        outcome = RunOutcome(
            "failed",
            saved.z,
            atomic_calls=dataclasses.asdict(AtomicCallLedger(4, 2, 0, 1, 0, 0)),
        )
        message = "explicit TDSE execution"
    state = ResumeState(
        simulation.metadata(), saved, 1, StepHistory.empty(), outcome=outcome
    )
    with pytest.raises(DriverError, match=message):
        resume_module._validate_resume(problem, simulation.run_request(), state, None)


@pytest.mark.parametrize("case", ["unused", "mixed", "missing"])
def test_tdse_construction_refuses_inconsistent_response_ownership(
    atomic_simulation, case
):
    simulation = atomic_simulation
    responses = simulation.responses
    settings = simulation.settings
    if case == "unused":
        responses = ()
        message = "requires a TDSEGasResponse"
    elif case == "mixed":
        responses = (*responses, *responses)
        message = "complete electronic response"
    else:
        settings = dataclasses.replace(settings, tdse_execution=None)
        message = "explicit tdse_execution"
    with pytest.raises(DriverError, match=message):
        Simulation(
            simulation._base_grid,
            simulation.modes,
            responses,
            simulation._field0,
            settings=settings,
        )


@pytest.mark.parametrize("case", ["unused", "noise", "collar", "route"])
def test_tdse_settings_revalidation_refuses_unsupported_execution(
    atomic_simulation, case
):
    simulation = atomic_simulation
    settings = simulation.settings
    if case == "unused":
        simulation._responses = ()
        message = "requires a TDSEGasResponse"
    elif case == "noise":
        simulation._noise = NoiseRealisation(
            np.zeros_like(simulation._field0), 1, "modified"
        )
        message = "modified"
    elif case == "collar":
        settings = dataclasses.replace(settings, absorber_scheme="split_step")
        message = "in-stage temporal collar"
    else:
        simulation._wall = CoherentWall()
        message = "uncoupled modal capillary"
    with pytest.raises(DriverError, match=message):
        tdse_run_module._check_tdse_execution(simulation, settings)


class UncheckpointedOutput:
    """Delegate ordinary output while deliberately offering no checkpoint protocol."""

    def __init__(self):
        self.stored = MemoryOutput()

    def open(self, metadata, *, force=False):
        self.stored.open(metadata, force=force)

    def save(self, plane):
        self.stored.save(plane)

    def close(self):
        self.stored.close()

    @property
    def n_saved(self):
        return self.stored.n_saved

    @property
    def metadata(self):
        return self.stored.metadata

    @property
    def stat_names(self):
        return self.stored.stat_names

    @property
    def step_stat_names(self):
        return self.stored.step_stat_names

    def __getitem__(self, key):
        return self.stored[key]

    def __contains__(self, key):
        return key in self.stored

    def fields(self, convention: Convention = "optics"):
        return self.stored.fields(convention)

    def plane_field(self, index, convention: Convention = "optics"):
        return self.stored.plane_field(index, convention)


@pytest.mark.parametrize("entry", ["simulation", "run_problem"])
def test_tdse_requires_checkpoint_output_before_preparing_native_resources(
    atomic_simulation, monkeypatch, entry
):
    def forbidden(*args, **kwargs):
        raise AssertionError("resource preparation must follow output admission")

    monkeypatch.setattr(runtime_module, "prepare_binding", forbidden)
    with pytest.raises(DriverError, match="terminal checkpoints"):
        if entry == "simulation":
            atomic_simulation.run(UncheckpointedOutput(), progress="none")
        else:
            run_problem(
                atomic_simulation.translate(),
                NullBackend(request=atomic_simulation.run_request()),
                UncheckpointedOutput(),
                start=Start.entrance(atomic_simulation.translate()),
                metadata=atomic_simulation.metadata(),
                progress="none",
            )


def test_a_handler_that_keeps_nothing_is_refused_a_tdse_run(
    atomic_simulation, monkeypatch
):
    def forbidden(*args, **kwargs):
        raise AssertionError("resource preparation must follow output admission")

    monkeypatch.setattr(runtime_module, "prepare_binding", forbidden)
    with pytest.raises(DriverError, match="terminal checkpoints"):
        atomic_simulation.run(CallbackOutput(lambda plane: None), progress="none")


@pytest.mark.medium
def test_a_custom_output_without_checkpoints_retains_ordinary_success_and_failure():
    simulation = tiny_simulation()
    output = UncheckpointedOutput()
    simulation.run(output, progress="none")
    assert output.n_saved == 2
    limited = tiny_simulation(max_calls=1)
    stopped = UncheckpointedOutput()
    with pytest.raises(ResponseBudgetError):
        limited.run(stopped, progress="none")
    assert stopped.n_saved == 1


@pytest.mark.medium
def test_save_failure_after_append_does_not_duplicate_drained_history():
    class FlushFailure(MemoryOutput):
        def save(self, plane):
            super().save(plane)
            if self.n_saved == 2:
                raise DriverError("manufactured flush failure")

    output = FlushFailure()
    with pytest.raises(DriverError, match="flush failure"):
        tiny_simulation().run(output, progress="none")
    assert output.n_saved == 2
    assert output.terminal_checkpoint is not None
    assert output.terminal_checkpoint.plane.step_history.n_steps == 0
    assert output.terminal_checkpoint.plane.step_stats.n_rows == 0
    assert output["step_history/z"].size > 0


@pytest.mark.medium
def test_checkpoint_write_failure_preserves_original_error_and_note(caplog):
    class FailedCheckpoint(MemoryOutput):
        def record_outcome(self, outcome, checkpoint=None):
            if checkpoint is not None:
                raise DriverError("manufactured checkpoint write failure")
            super().record_outcome(outcome, checkpoint)

    with pytest.raises(ResponseBudgetError) as caught:
        tiny_simulation(max_calls=1).run(FailedCheckpoint(), progress="none")
    assert any("checkpoint write failure" in note for note in caught.value.__notes__)
    assert "could not persist the terminal checkpoint" in caplog.text


def test_run_refuses_lost_execution_settings_before_native_preparation(
    atomic_simulation, monkeypatch
):
    # A cached problem can outlive an externally corrupted settings record.
    atomic_simulation.translate()
    atomic_simulation.metadata()
    object.__setattr__(atomic_simulation.settings, "tdse_execution", None)

    def forbidden(*args, **kwargs):
        raise AssertionError("no native preparation with missing execution settings")

    monkeypatch.setattr(runtime_module, "prepare_binding", forbidden)
    with pytest.raises(DriverError, match="explicit tdse_execution"):
        atomic_simulation.run(progress="none")


@pytest.mark.medium
@pytest.mark.parametrize("limit", [4, None])
def test_driver_records_binding_facts_before_close_on_success_and_budget_stop(
    atomic_simulation, monkeypatch, limit
):
    simulation = atomic_simulation
    simulation.settings = dataclasses.replace(
        simulation.settings,
        tdse_execution=TDSEExecution(max_atomic_calls=limit),
        dz_init=1e-6,
        dz_max=1e-6,
    )
    binding = ManufacturedBinding(tdse_descriptor(simulation.translate().route), limit)
    monkeypatch.setattr(
        runtime_module, "prepare_binding", lambda *args, **kwargs: binding
    )
    output = MemoryOutput()
    if limit is None:
        simulation.run(output, progress="none")
        expected_status = "complete"
    else:
        with pytest.raises(ResponseBudgetError):
            simulation.run(output, progress="none")
        expected_status = "budget_exhausted"
    assert binding.closed
    assert output.metadata is not None and output.metadata.backend is not None
    original_facts = output.metadata.backend.settings["tdse"]
    assert isinstance(original_facts, dict) and original_facts["closed"] is False
    assert output.outcome is not None
    assert output.outcome.status == expected_status
    latest_facts = output.outcome.execution["tdse"]
    assert isinstance(latest_facts, dict) and latest_facts["closed"] is False
    assert output.outcome.atomic_calls == dataclasses.asdict(binding.ledger)
    assert binding.ledger.attempted > 0
    assert binding.ledger.reserved == 0


def test_interior_metadata_retains_an_explicit_absolute_frame():
    simulation = tiny_simulation()
    frame = Frame.comoving(simulation.grid)
    launch = Simulation(
        simulation.grid,
        simulation.modes,
        simulation.responses,
        simulation._field0,
        settings=simulation.settings,
        frame=frame,
        initial_z=5e-6,
    )
    assert launch.metadata().configuration["frame"] is frame


def test_a_resume_without_an_outcome_loads_the_field_without_restoring_ledgers(
    monkeypatch,
):
    simulation = tiny_simulation()
    problem = simulation.translate()
    run_request = simulation.run_request()
    state = ResumeState(
        simulation.metadata(),
        SavedPlane(z=5e-6, field=simulation._field0),
        1,
        StepHistory.empty(),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("a file without an outcome carries no call ledgers")

    # The reference's session restores a start's ledgers.
    monkeypatch.setattr(HostSession, "_restore_ledgers", forbidden)
    backend = select(
        "numpy_ref", problem, run_request, grid=simulation.grid, modes=simulation.modes
    )
    try:
        assert (
            _loaded(
                backend,
                problem,
                run_request,
                resume_module._start(simulation, problem, state),
            )
            == 0
        )
        assert _position(backend) == state.plane.z
    finally:
        backend.close()


@pytest.mark.medium
def test_interior_atomic_budget_message_matches_terminal_checkpoint(
    atomic_simulation, monkeypatch
):
    """A refused trial reports its accepted absolute z in text and stored state."""
    atomic_simulation.settings = dataclasses.replace(
        atomic_simulation.settings,
        tdse_execution=TDSEExecution(max_atomic_calls=4),
        absorber=None,
        dz_init=1e-6,
        dz_max=1e-6,
    )
    simulation = atomic_simulation.with_input(atomic_simulation._field0, initial_z=5e-6)
    binding = ManufacturedBinding(tdse_descriptor(simulation.translate().route), 4)
    monkeypatch.setattr(
        runtime_module, "prepare_binding", lambda *args, **kwargs: binding
    )
    output = MemoryOutput()
    with pytest.raises(ResponseBudgetError) as caught:
        simulation.run(output, progress="none")
    assert output.outcome is not None
    assert output.outcome.status == "budget_exhausted"
    assert output.terminal_checkpoint is not None
    position = output.terminal_checkpoint.plane.z
    assert position > simulation.initial_z
    assert caught.value.z == output.outcome.z == position
    assert f"z = {position:g} m" in str(caught.value)
    assert str(caught.value) in output.outcome.message
    assert caught.value.calls == binding.ledger.attempted == 4
    assert binding.ledger.reserved == 0


def test_spatial_resume_retains_physical_field_without_modal_normalisation(monkeypatch):
    grid = FieldGrid.from_limits(1e-5, 800e-9, (600e-9, 1.2e-6), 60e-15)
    simulation = Simulation.from_free(
        grid,
        RadialGrid(3e-4, 8),
        SpatialMedium(),
        [],
        SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=10e-15, energy=1e-9), 60e-6),
        settings=SimulationSettings(
            backend="numpy_ref",
            controller=PIController(rtol=1e-6, atol=1e-14),
            save_planes=[grid.length],
            dz_init=1e-6,
            dz_max=grid.length,
        ),
        noise=None,
    )
    problem = simulation.translate()
    run_request = simulation.run_request()
    backend = select(
        "numpy_ref", problem, run_request, grid=grid, modes=simulation.modes
    )
    try:
        field = load_reference(backend).copy()
        state = ResumeState(
            simulation.metadata(),
            SavedPlane(z=5e-6, field=field),
            1,
            StepHistory.empty(),
        )

        def forbidden(*args, **kwargs):
            raise AssertionError("spatial physical fields have no modal power weight")

        for module in (inputs_module, resume_module):
            monkeypatch.setattr(module, "power_amplitude", forbidden)
        assert (
            _loaded(
                backend,
                problem,
                run_request,
                resume_module._start(simulation, problem, state),
            )
            == 0
        )
        assert _position(backend) == state.plane.z
        assert_array_equal(cast("Any", backend).workspace.committed(), field)
    finally:
        backend.close()


def test_the_gated_native_source_changes_resume_identity_not_the_atomic_drive(
    atomic_simulation,
):
    # The cubic closure's source is ungated, the native one's gated and edge-free:
    # one field changes the source and the resume key, never the drive or absorber.
    native = atomic_simulation
    assert native.responses[0].kerr_model == "tdse_native"
    original = Simulation(
        native._base_grid,
        native.modes,
        [dataclasses.replace(native.responses[0], kerr_model="optmat_cubic")],
        native._field0,
        settings=native.settings,
        profiles=native.profiles,
        noise=None,
    )
    for simulation in (original, native):
        record = serialise(simulation.responses[0])
        assert isinstance(record, dict) and "source_filter" not in record
    assert_array_equal(original._field0, native._field0)
    assert_array_equal(original.grid.t_fine, native.grid.t_fine)
    assert original.settings.absorber is not None
    assert native.settings.absorber is not None
    assert_array_equal(
        original.settings.absorber.temporal_rate_fine,
        native.settings.absorber.temporal_rate_fine,
    )
    plain, gated = original.metadata(), native.metadata()
    assert plain.tdse is not None and gated.tdse is not None
    assert "source_filter" not in plain.tdse and "source_filter" not in gated.tdse
    assert plain.configuration_hash() != gated.configuration_hash()
    for metadata in (plain, gated):
        assert (
            RunMetadata.from_json(metadata.to_json()).configuration_hash()
            == metadata.configuration_hash()
        )


@pytest.mark.medium
def test_this_module_s_tdse_fixture_raises_the_cost_warning(
    atomic_simulation, monkeypatch
):
    # The module filters the warning by class (above); this asserts it once here.
    simulation = atomic_simulation
    simulation.settings = dataclasses.replace(
        simulation.settings,
        tdse_execution=TDSEExecution(max_atomic_calls=None),
        dz_init=1e-6,
        dz_max=1e-6,
    )
    binding = ManufacturedBinding(tdse_descriptor(simulation.translate().route), None)
    monkeypatch.setattr(
        runtime_module, "prepare_binding", lambda *args, **kwargs: binding
    )
    with pytest.warns(TDSECostWarning, match="one atom in every atomic call") as record:
        simulation.run(MemoryOutput(), progress="none")
    assert len([one for one in record if one.category is TDSECostWarning]) == 1
