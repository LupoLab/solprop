# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Focused CUDA/HIP bring-up checks for the optional native backend."""

from typing import Any, cast

import numpy as np
import pytest
from benchmarks.device_split import STEP, _simulation

from bounds import assert_within, ladder_bound
from sessions.executors import committed_steps
from sessions.runs import launch, load_native, run
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.registry import select
from solprop.stepper import FixedSchedule

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def accelerator_backend():
    """Return a coherent installed accelerator backend or skip the GPU lane."""
    native = pytest.importorskip("solprop_native")
    info = native.build_info()
    if info.device_backend == "none":
        pytest.skip("the installed solprop-native build has no accelerator backend")
    native.check_build()
    assert info.device_backend in {"cuda", "hip"}
    assert info.execution_space in {"Cuda", "HIP"}
    assert info.device_count == 1
    assert info.fftw_threads == 0
    assert info.fft_backend in {"cuFFT", "rocFFT"}
    return native.NativeBackend


def _field(backend_class, problem, run_request, grid):
    """Run the problem to its one plane at 1 mm in the backend's session.

    Returns the state there and the run's accepted and rejected steps.
    """
    assert float(run_request.stepper.save_planes[-1]) == 1e-3
    backend = backend_class(problem, run_request, grid=grid)
    try:
        landed = run(backend, problem, run_request)
        accepted = committed_steps(landed)
        return landed.fields[-1], (accepted, landed.attempts - accepted)
    finally:
        backend.close()


def test_one_device_step_meets_the_predeclared_fft_bound(
    accelerator_backend, soliton_problem, soliton_grid
):
    """Exercise one complete seven-stage device trial against the NumPy oracle."""
    problem, run_request = soliton_problem(
        soliton_grid,
        3,
        save_planes=[1e-3],
        schedule=FixedSchedule.uniform(0.0, 1e-3, 1e-3),
    )
    actual, summary = _field(accelerator_backend, problem, run_request, soliton_grid)
    expected, reference = _field(NumpyRefBackend, problem, run_request, soliton_grid)
    deviation = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    bound = ladder_bound("native", 16 * np.finfo(float).eps, soliton_grid.n_to, 7)
    assert summary[0] == reference[0] == 1
    assert deviation < bound


def test_same_card_launch_geometry_is_repeatable(
    accelerator_backend, soliton_problem, soliton_grid
):
    """Two fresh states on one unchanged build agree within the step's device bound.

    The same one-step computation twice; a device's reductions and transforms may
    order their sums differently from launch to launch, so the two are held to the
    one-step rung's predeclared device envelope (:func:`bounds.ladder_bound`).
    """
    problem, run_request = soliton_problem(
        soliton_grid,
        3,
        save_planes=[1e-3],
        schedule=FixedSchedule.uniform(0.0, 1e-3, 1e-3),
    )
    first, first_summary = _field(
        accelerator_backend, problem, run_request, soliton_grid
    )
    second, second_summary = _field(
        accelerator_backend, problem, run_request, soliton_grid
    )
    # A prescribed one-step schedule: its work is accounting, exact.
    assert first_summary == second_summary
    bound = ladder_bound("native", 16 * np.finfo(float).eps, soliton_grid.n_to, 7)
    assert_within(second, first, bound, what="repeat launch")


# The probe's band reaches below the glass's tabulated range: not the point here.
@pytest.mark.filterwarnings("ignore::solprop.exceptions.MaterialRangeWarning")
def test_a_large_state_crosses_both_ways_through_the_ring_bit_for_bit(
    accelerator_backend,
):
    # The ring needs 256 MiB; 192^2 x 600 is 354 MiB. A lossless copy is exact (SEP 25).
    del accelerator_backend
    simulation = _simulation(192, 2, 1, None)
    problem = simulation.translate()
    run_request = simulation.run_request()
    engine = cast(
        "Any",
        select(
            "native",
            problem,
            run_request,
            grid=simulation.grid,
            modes=simulation.modes,
            profiles=simulation.profiles,
        ),
    )
    try:
        rng = np.random.default_rng(53)
        shape = problem.shape
        field = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        # A load masks outside the active band, which isn't what this test is about.
        field[..., ~np.asarray(problem.grids.active_mask)] = 0.0
        assert field.nbytes >= 2**28
        assert engine.memory_ledger()["host_crossing_ring"] == 0
        # The state's own crossings, each way.
        load_native(engine, field)
        assert engine.memory_ledger()["host_crossing_ring"] > 0
        testing = cast("Any", pytest.importorskip("solprop_native._core"))._testing
        back = testing.field(engine._workspace).reshape(shape)
        assert back.tobytes() == field.tobytes()
        # A session's load and its launch plane's export.
        observed = launch(engine, problem, run_request, field=field).field
        assert observed.tobytes() == field.tobytes()
    finally:
        engine.close()


@pytest.mark.filterwarnings("ignore::solprop.exceptions.MaterialRangeWarning")
def test_the_plans_of_the_scratch_hold_one_work_area(accelerator_backend):
    # A forward and an inverse rank-3 plan take a state's work area each at this size,
    # on their own (solprop #529; cuFFT asks none at 512 points a side). Run a step on
    # it, so that a shared area can't be one no transform has used, and read the field
    # the transforms left. The rank-3 transform needs the state on the fine time grid,
    # an explicit `ffac` of 2 since SEP 59.
    del accelerator_backend
    simulation = _simulation(768, 2, 1, None, ffac=2)
    problem = simulation.translate()
    run_request = simulation.run_request()
    engine = cast(
        "Any",
        select(
            "native",
            problem,
            run_request,
            grid=simulation.grid,
            modes=simulation.modes,
            profiles=simulation.profiles,
        ),
    )
    try:
        state = int(np.prod(problem.shape)) * 16
        assert float(run_request.stepper.save_planes[-1]) == 2 * STEP
        field = run(engine, problem, run_request).fields[-1]
        assert np.isfinite(field).all() and np.any(field != 0.0)
        ledger = engine.memory_ledger()
        # The shared area has its own row; the growth is what planning took besides.
        assert ledger["transform_work"] + ledger["fft_plan_device_growth"] < 1.5 * state
    finally:
        engine.close()


@pytest.mark.filterwarnings("ignore::solprop.exceptions.MaterialRangeWarning")
def test_the_work_area_keeps_to_what_the_device_has_left(
    accelerator_backend, monkeypatch
):
    """A device short of memory holds a small work area and lands the same field.

    solprop issue #991. At 768 points a side cuFFT asks a work area of the state's
    size, both for this run's rank-3 transform (its state is on the fine time grid, an
    explicit `ffac` of 2) and for the planes' batched transforms. Told that the device
    has half a state left beside the march's own arrays, the backend holds no rank-3
    plan and transforms the planes in slabs within their share, an eighth of what is
    left.
    """
    del accelerator_backend
    native_device = pytest.importorskip("solprop_native._device")
    simulation = _simulation(768, 2, 1, None, ffac=2)
    problem = simulation.translate()
    run_request = simulation.run_request()
    state = int(np.prod(problem.shape)) * 16
    resident = native_device.device_resident_bytes(problem, run_request.stepper)
    real = native_device._core.available_device_memory

    def landed(free):
        monkeypatch.setattr(
            native_device._core,
            "available_device_memory",
            real if free is None else lambda: free,
        )
        engine = cast(
            "Any",
            select(
                "native",
                problem,
                run_request,
                grid=simulation.grid,
                modes=simulation.modes,
                profiles=simulation.profiles,
            ),
        )
        try:
            field = run(engine, problem, run_request).fields[-1]
            return field, engine.memory_ledger()
        finally:
            engine.close()

    assert native_device._volume_transform_candidate(problem)
    roomy_field, roomy = landed(None)
    if roomy["transform_work"] < state // 2:
        pytest.skip("this device's transforms ask no work area of the state's size")
    left = state // 2
    free = resident + left
    free += free // (native_device.DEVICE_HEADROOM_SHARE - 1) + 1
    tight_field, tight = landed(free)
    # The planes' share of what is left, where the rank-3 plans and the whole batch
    # of planes each asked a state.
    assert (
        tight["transform_work"] <= (left + 2) // native_device.DEVICE_PLANE_WORK_SHARE
    )
    scale = float(np.linalg.norm(roomy_field))
    assert scale > 0
    # Two steps of four stages, each through a few transforms of the volume in another
    # order: a transform of n elements rounds within about log2(n) units in the last
    # place of its norm, and the Kerr phase here is far too small to amplify that.
    budget = 2 * 4 * 8 * np.log2(roomy_field.size) * np.finfo(float).eps
    assert float(np.linalg.norm(tight_field - roomy_field)) <= budget * scale


@pytest.mark.filterwarnings("ignore::solprop.exceptions.MaterialRangeWarning")
def test_a_small_state_holds_no_pinned_ring(accelerator_backend):
    del accelerator_backend
    simulation = _simulation(32, 2, 1, None)
    problem = simulation.translate()
    run_request = simulation.run_request()
    engine = cast(
        "Any",
        select(
            "native",
            problem,
            run_request,
            grid=simulation.grid,
            modes=simulation.modes,
            profiles=simulation.profiles,
        ),
    )
    try:
        launch(engine, problem, run_request)
        assert engine.memory_ledger()["host_crossing_ring"] == 0
    finally:
        engine.close()
