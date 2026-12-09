# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""SEP 55, phase 5: native runs a general guide with channels over part of the band.

The per-channel mask (``route.channel_mask``) on solprop-native, against the
reference: ten fixed steps beside ``numpy_ref`` on every march the route offers and
both absorber schemes (V15); the absent bins of every stage and of the history over a
run, with limits nested and not (V5, V20); the recycled first-same-as-last stage
against a fresh evaluation, with light at a limit (V6); the full-support path under
either cutoff (V1); a channel collar, which the operator carries per channel; and
the channels' edge energy (SEP 55 section 4.4).

The guide and the launches are ``test_channel_mask``'s: the parabolic graded-index
sector with four LP0m channels on the 65-bin grid of
:func:`modal_provider_cases.grin_grid`, LP0,4 cut off inside the active band, and
light at LP0,4's limit.
"""

import importlib.util
import itertools

import numpy as np
import pytest

from backends.test_channel_mask import (
    _guide,
    _problem,
    _pulse,
    channel_mask_of,
    problem_mask,
    sampling_of,
)
from general_parity import conditioning, nonlinear_scale, source_bound, ten_step_bound
from modal_provider_cases import grin_grid
from sessions.runs import bare, load_native, native_trial
from sessions.runs import run as session_run
from solprop.backends.numpy_ref import NumpyRefBackend
from solprop.backends.numpy_ref.source import _general_maps
from solprop.boundaries import DEFAULT_BOUNDARY_N, absorber
from solprop.modes.guide import edge_bands
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule, LowStorageRungeKutta, Multistep

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("solprop_native") is None,
    reason="solprop_native is not installed",
)

STEPS = 10
"""Fixed steps every run takes."""

LENGTH = 2e-4
"""The run's length, m: ten steps of 2e-5 m, inside the in-stage temporal collar's
explicit stability limit on this grid (2.2e-5 m, ``test_channel_mask._march``)."""

MARCHES = {
    "rk": None,
    "low-storage": LowStorageRungeKutta(),
    "multistep": Multistep(variable_order=False),
}
"""Every march the route offers, on a fixed schedule; a fixed order keeps Adams one
discrete march on both backends."""

ADAMS_COLLAR = 40.0
"""How much weaker the temporal collar is for the Adams march in the nonlinear scheme.

The in-stage collar's explicit limit is the march's stability interval over the
collar's largest rate: 2.2e-5 m for Runge-Kutta on this grid, and 7.0e-7 m for Adams,
whose interval is 38 times shorter. The collar's rate scales as ``boundary_N``, so a
fortieth of it holds the Adams march's ten steps of 2e-5 m inside its limit."""


def _native():
    """Return the optional wheel's backend class and its testing entry points."""
    # Optional wheel: absent from the base environment.
    from solprop_native import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        NativeBackend,
    )
    from solprop_native._core import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
        _testing,
    )

    return NativeBackend, _testing


@pytest.fixture(scope="module")
def partial():
    """Four channels; LP0,4 from its cut-off up, inside the active band."""
    return _guide(4)


def _at_limit(guide, channels):
    """Return a launch with light at the last channel's limit, masked per channel."""
    grid = grin_grid()
    sampling = sampling_of(guide)
    limit = float(sampling.omega[sampling.supports[-1]])
    state = _pulse(grid, channels, limit, 0.08 * limit, 3e3)
    return state * problem_mask(guide, grid)


def _fixed(guide, state, *, march="rk", scheme="nonlinear", **options):
    """Assemble ten fixed steps over `LENGTH`, the temporal collar on.

    The collar is the grid's default, weakened by :data:`ADAMS_COLLAR` for the Adams
    march in the nonlinear scheme.
    """
    grid = grin_grid()
    weaker = march == "multistep" and scheme == "nonlinear"
    strength = DEFAULT_BOUNDARY_N / ADAMS_COLLAR if weaker else DEFAULT_BOUNDARY_N
    arguments = {
        "absorber": absorber(grid, boundary_N=strength),
        "absorber_scheme": scheme,
        "schedule": FixedSchedule.uniform(
            0.0, LENGTH, LENGTH / STEPS, save_planes=[LENGTH]
        ),
        "save_planes": [LENGTH],
        "dz_max": LENGTH / STEPS,
        "dz_init": LENGTH / STEPS,
    } | options
    if MARCHES[march] is not None:
        arguments["integrator"] = MARCHES[march]
    return _problem(guide, state, **arguments)


def _final(backend_class, problem, request):
    """Return the run's last field on one backend."""
    backend = backend_class(problem, request, grid=grin_grid())
    try:
        return session_run(backend, problem, bare(request)).fields[-1]
    finally:
        backend.close()


@pytest.mark.parametrize("scheme", ["nonlinear", "split_step"])
@pytest.mark.parametrize("march", list(MARCHES))
def test_native_runs_a_partial_guide_as_numpy_ref_does(partial, march, scheme):
    """V15: ten steps with light at LP0,4's limit, the Kerr core and the collar on.

    The bound is the route's ten-step bound (``general_parity.ten_step_bound``, the
    native-against-reference tolerance of the route's parity rows), fixed from the
    launch's conditioning and nonlinear scale over the millimetre, which covers this
    shorter run, and compared normwise as those rows compare it.
    """
    _parity(partial, march, scheme)


@pytest.mark.gpu
@pytest.mark.parametrize("scheme", ["nonlinear", "split_step"])
@pytest.mark.parametrize("march", list(MARCHES))
def test_a_device_build_runs_a_partial_guide_as_numpy_ref_does(partial, march, scheme):
    """V15 on an accelerator build: the per-column mask in the device kernels.

    The same comparison as on the CPU, on a CUDA or HIP build of solprop-native,
    whose backend runs the marches on the device; skipped on a CPU build.
    """
    native = pytest.importorskip("solprop_native")
    if native.build_info().device_backend == "none":
        pytest.skip("the installed solprop-native build has no accelerator backend")
    _parity(partial, march, scheme)


def _parity(partial, march, scheme):
    """Run V15's comparison of native against numpy_ref on one march and scheme."""
    native_class, _ = _native()
    grid = grin_grid()
    state = _at_limit(partial, 4)
    problem, request = _fixed(partial, state, march=march, scheme=scheme)
    expected = _final(NumpyRefBackend, problem, request)
    actual = _final(native_class, problem, request)
    maps = _general_maps(problem)
    assert maps is not None
    launch = problem.initial.field0
    bound = ten_step_bound(
        nonlinear_scale(maps, launch, grid),
        source_bound(maps, grid.n_to, conditioning(maps, launch, grid)),
    )
    departure = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    assert departure <= bound, f"{departure:.3e} > {bound:.3e}"
    # The guard: the Kerr core moves the reference by far more than the bound, so the
    # comparison sees the source (the same guide without it, run on the reference).
    linear, linear_request = _fixed(
        _guide(4, kerr=False), state, march=march, scheme=scheme
    )
    moved = _final(NumpyRefBackend, linear, linear_request) - expected
    assert float(np.linalg.norm(moved) / np.linalg.norm(expected)) > 1e3 * bound
    # The absent bins are exactly zero on both, and LP0,4 carries light above its
    # limit: the run is one with light at a limit.
    absent = ~channel_mask_of(problem)
    assert np.all(actual[:, 0][absent] == 0.0)
    assert np.all(expected[:, 0][absent] == 0.0)
    present = channel_mask_of(problem)[3]
    assert np.max(np.abs(actual[3, 0, present])) > 1.0


@pytest.mark.parametrize("scheme", ["nonlinear", "split_step"])
@pytest.mark.parametrize("march", list(MARCHES))
def test_native_runs_a_channel_collar_as_numpy_ref_does(march, scheme):
    """V15 with LP0,4's channel collar (``cutoff_collar``): a rate per channel.

    The collar is folded into each channel's operator ``D`` by the translation, so the
    native operator terms, a row per column, carry it as they are; the run is held to
    the same bound, and the collar's guard is that it moves the reference.
    """
    native_class, _ = _native()
    grid = grin_grid()
    collared = _guide(4, cutoff_collar=0.05)
    state = _at_limit(collared, 4)
    problem, request = _fixed(collared, state, march=march, scheme=scheme)
    assert channel_mask_of(problem)[3].sum() < grid.active_mask.sum()
    expected = _final(NumpyRefBackend, problem, request)
    actual = _final(native_class, problem, request)
    maps = _general_maps(problem)
    assert maps is not None
    launch = problem.initial.field0
    bound = ten_step_bound(
        nonlinear_scale(maps, launch, grid),
        source_bound(maps, grid.n_to, conditioning(maps, launch, grid)),
    )
    departure = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    assert departure <= bound, f"{departure:.3e} > {bound:.3e}"
    bare_guide, bare_request = _fixed(_guide(4), state, march=march, scheme=scheme)
    moved = _final(NumpyRefBackend, bare_guide, bare_request) - expected
    assert float(np.linalg.norm(moved) / np.linalg.norm(expected)) > 1e3 * bound
    assert np.all(actual[:, 0][~channel_mask_of(problem)] == 0.0)


def _absent(problem):
    """Return the absent bins of a state, shape ``(n_modes, n_omega)``."""
    return ~channel_mask_of(problem)


def test_every_stage_of_a_native_step_is_zero_where_a_channel_is_absent(partial):
    """V5 and V6 on native's Runge-Kutta march, step by step, the stage recycled.

    Each trial's stages are read back (``stage_to_host``): every one is exactly zero
    in every absent bin, the last among them, which is the state the hard mask then
    receives combined with the others. The mask so removes nothing, and the recycled
    stage, the last one carried to the step's end, is the fresh evaluation's: the run
    that recycles it lands on the run that evaluates afresh, to the rounding of the
    stage source, the route's ten-step bound. The recycled run's evaluation count
    shows that native did reuse the stage.
    """
    native_class, testing = _native()
    grid = grin_grid()
    problem, request = _fixed(partial, _at_limit(partial, 4))
    absent = _absent(problem)
    stages = request.stepper.tableau.n_stages
    assert request.stepper.tableau.first_same_as_last

    def stepped(recycle):
        backend = native_class(problem, request, grid=grid)
        try:
            workspace = load_native(backend, problem.initial.field0)
            schedule = request.stepper.schedule
            assert schedule is not None
            seen = 0.0
            for z, end in itertools.pairwise(np.asarray(schedule.edges)):
                dz = float(end - z)
                native_trial(backend, float(z), dz)
                for stage in range(stages):
                    rows = np.asarray(testing.stage_to_host(workspace, stage))
                    seen = max(seen, float(np.max(np.abs(rows[absent]))))
                testing.finish(workspace, dz)
                if recycle:
                    testing.promote_fsal(workspace)
                else:
                    testing.clear_fsal(workspace)
            field = np.asarray(testing.field(workspace)).reshape(problem.shape)
            evaluations = backend._diagnostics()["rk_source_evaluations"]
            return field.copy(), seen, evaluations
        finally:
            backend.close()

    recycled, seen_recycled, reused = stepped(recycle=True)
    fresh, seen_fresh, unsaved = stepped(recycle=False)
    assert seen_recycled == 0.0
    assert seen_fresh == 0.0
    assert unsaved == stages * STEPS
    assert reused == (stages - 1) * STEPS + 1
    assert np.all(recycled[:, 0][absent] == 0.0)
    maps = _general_maps(problem)
    assert maps is not None
    launch = problem.initial.field0
    bound = ten_step_bound(
        nonlinear_scale(maps, launch, grid),
        source_bound(maps, grid.n_to, conditioning(maps, launch, grid)),
    )
    departure = float(np.linalg.norm(recycled - fresh) / np.linalg.norm(fresh))
    assert departure <= bound, f"{departure:.3e} > {bound:.3e}"


@pytest.mark.parametrize("scheme", ["nonlinear", "split_step"])
def test_the_native_adams_history_is_zero_where_a_channel_is_absent(partial, scheme):
    """V5 on native's Adams march: every stored derivative of the history."""
    native_class, testing = _native()
    problem, request = _fixed(
        partial, _at_limit(partial, 4), march="multistep", scheme=scheme
    )
    backend = native_class(problem, request, grid=grin_grid())
    try:
        final = session_run(backend, problem, bare(request)).fields[-1]
        store = np.asarray(testing.adams_rows_to_host(backend._workspace, "store"))
    finally:
        backend.close()
    absent = _absent(problem)
    assert np.any(store != 0.0)
    assert np.all(store[:, absent] == 0.0)
    assert np.all(final[:, 0][absent] == 0.0)


@pytest.mark.parametrize("march", list(MARCHES))
def test_supports_that_are_not_nested_stay_zero_on_native(march):
    """V20 on native: LP0,2's limit above LP0,3's; the channels present not a prefix."""
    native_class, _ = _native()
    grid = grin_grid()
    omega = grid.omega[grid.active_mask]
    guide = _guide(
        3,
        limits={"LP0,2": float(grid.omega0), "LP0,3": float(np.quantile(omega, 0.3))},
    )
    supports = sampling_of(guide).supports
    assert supports[1] > supports[2] > 0
    state = _pulse(grid, 3, float(grid.omega0), 0.3 * float(grid.omega0), 3e3)
    problem, request = _fixed(guide, state * problem_mask(guide, grid), march=march)
    final = _final(native_class, problem, request)
    absent = _absent(problem)
    assert np.all(final[:, 0][absent] == 0.0)
    for channel in (1, 2):
        assert np.max(np.abs(final[channel, 0, ~absent[channel]])) > 1.0


def _lowered(problem, request):
    """Return the problem native's workspace is handed: ``_lower``'s, field by field.

    A flat mapping from each field's dotted name (``general.channel_mask``) to its
    value, every group of ``solprop_native._core.Problem`` walked; the classes and
    methods are left out.
    """
    native_class, _ = _native()
    # Optional wheel: absent from the base environment.
    from solprop_native._lowering import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        _lower,  # pyright: ignore[reportPrivateUsage]
        _LowerPlan,  # pyright: ignore[reportPrivateUsage]
    )

    backend = native_class(problem, request, grid=grin_grid())
    try:
        lowered = _lower(problem, request, _LowerPlan(terms=backend._terms))
    finally:
        backend.close()
    fields = {}

    def walk(group, prefix):
        for name in dir(group):
            value = getattr(group, name)
            if name.startswith("_") or isinstance(value, type) or callable(value):
                continue
            if type(value).__module__.startswith("solprop_native"):
                walk(value, f"{prefix}{name}.")
            else:
                fields[f"{prefix}{name}"] = value

    walk(lowered, "")
    return fields


def test_a_full_support_guide_runs_one_path_on_native_under_either_cutoff():
    """V1 (run) on native: every row of the mask is the active band, one path.

    What native is handed is the same bit for bit (class P, a copy: both cutoffs
    translate one guide, whose supports are the whole band under either, SEP 55 V1):
    every field of the lowered problem, the channel mask's rows among them, each the
    active band. The two runs are then one discrete computation, held to the route's
    ten-step rounding bound (class R, ``general_parity.ten_step_bound``, fixed from the
    launch before the runs), not to bits: no comparison asks repeated runs to agree
    bitwise (docs/dev/testing.md section 3).
    """
    native_class, _ = _native()
    grid = grin_grid()
    state = _pulse(grid, 3, float(grid.omega0), 0.04 * float(grid.omega0), 3e3)
    cases = []
    for cutoff in ("drop", "refuse"):
        guide = _guide(3, cutoff=cutoff)
        assert sampling_of(guide).supports == (0, 0, 0)
        cases.append(_fixed(guide, state))
    lowered = [_lowered(problem, request) for problem, request in cases]
    assert lowered[0].keys() == lowered[1].keys()
    for name, value in lowered[0].items():
        other = lowered[1][name]
        if isinstance(value, np.ndarray):
            assert value.dtype == other.dtype, name
            assert np.array_equal(value, other), name
        else:
            assert value == other, name
    rows = lowered[0]["general.channel_mask"].reshape(3, grid.n_omega)
    assert np.array_equal(rows, np.broadcast_to(grid.active_mask, rows.shape))
    problem = cases[0][0]
    maps = _general_maps(problem)
    assert maps is not None
    launch = problem.initial.field0
    bound = ten_step_bound(
        nonlinear_scale(maps, launch, grid),
        source_bound(maps, grid.n_to, conditioning(maps, launch, grid)),
    )
    dropped, refused = (_final(native_class, *case) for case in cases)
    departure = float(np.linalg.norm(dropped - refused) / np.linalg.norm(refused))
    assert departure <= bound, f"{departure:.3e} > {bound:.3e}"


def test_native_evaluates_each_channel_s_edge_energy_as_numpy_ref_does(partial):
    """SEP 55 section 4.4: the edge statistic, on the launch and after the run.

    On the launch both backends read one state, so they agree to the rounding of a
    sum of ``n_omega`` positive terms, ``2 n_omega eps`` of the value. After the run
    each state is within the route's ten-step bound ``b`` of the other normwise, and
    an energy, quadratic in the field, within ``2 b + b**2`` of the reference's
    energy of the whole state: the edge energy is held there in that absolute bound.
    """
    native_class, _ = _native()
    grid = grin_grid()
    problem, request = _fixed(partial, _at_limit(partial, 4), march="rk")
    bands = edge_bands(partial, resolution=grid.d_omega)
    assert np.all(np.isinf(bands[:3])) and np.all(np.isfinite(bands[3]))
    spec = StatsSpec(
        names=("edge_energy", "physical_energy"),
        edge_bands=bands,
        edge_labels=tuple(f"LP0,{index}" for index in range(1, 5)),
    )
    request = request.for_run(stats=spec)
    planes = {}
    for backend_class in (NumpyRefBackend, native_class):
        backend = backend_class(problem, request, grid=grid)
        try:
            result = session_run(backend, problem, request)
            planes[backend_class.name] = result.all_planes()
        finally:
            backend.close()
    reference, native = planes["numpy_ref"], planes["native"]
    assert [plane.z for plane in native] == [plane.z for plane in reference]
    eps = float(np.finfo(float).eps)
    first = np.asarray(reference[0].stats["edge_energy"])
    assert first.shape == (4,)
    assert np.all(first[:3] == 0.0) and first[3] > 0.0
    np.testing.assert_allclose(
        native[0].stats["edge_energy"], first, rtol=2 * grid.n_omega * eps, atol=0.0
    )
    maps = _general_maps(problem)
    assert maps is not None
    launch = problem.initial.field0
    field = ten_step_bound(
        nonlinear_scale(maps, launch, grid),
        source_bound(maps, grid.n_to, conditioning(maps, launch, grid)),
    )
    last = np.asarray(reference[-1].stats["edge_energy"])
    total = float(np.asarray(reference[-1].stats["physical_energy"]))
    assert np.all(last[:3] == 0.0) and last[3] > 0.0
    np.testing.assert_allclose(
        native[-1].stats["edge_energy"],
        last,
        rtol=0.0,
        atol=(2 * field + field**2) * total,
    )
