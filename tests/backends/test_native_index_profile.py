# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""SEP 57, phase 3: native runs a transverse index profile on the CPU build.

The fibre of SEP 57 section 2 (``index_profile_cases``) on a radial grid and its
graded slab on a line grid, each over ten intervals of the lattice, against
``numpy_ref``: both marches on the lattice's own schedule (``RungeKutta()`` replaying
:meth:`~solprop.stepper.lattice.PlaneLattice.edges`, ``LowStorageRungeKutta()`` taking
them by default), on an envelope and a field grid, linear and with a Kerr response
(V14 on the CPU build, V7's runs). Both backends take the same steps and the same
planes, so they differ by rounding alone (class R, ``docs/dev/testing.md`` section
3); the bound is fixed below from the operation counts, before the runs.

Then on native: a profile of zero contrast is the run without one (V1, the lowered
problem compared exactly and the runs to the class R bound); saved planes, periodic
statistics counted in units, a stop resumed, and a run that fails inside a unit (V16);
and the refusals native adds. The cases are ``index_profile_parity``'s.
"""

import importlib.util
import math
import threading

import numpy as np
import pytest
from numpy.testing import assert_allclose

from bounds import assert_within
from index_profile_cases import (
    FIBRE,
    INDEX,
    RADIUS,
    SPACE,
    lattice_rates,
    measured_rates,
    mode_launch,
    unframed,
)
from index_profile_parity import (
    ENERGY,
    GRIDS,
    INTERVALS,
    KERR_PHASE,
    LENGTH,
    SPACES,
    SPACING,
    TAPER,
    class_r_bound,
    simulation,
)
from solprop.backends.memory import index_profile_memory
from solprop.boundaries import SpatialAbsorber
from solprop.constants import C
from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.exceptions import BackendError
from solprop.grid import EnvelopeGrid, LineGrid
from solprop.log import NullReporter
from solprop.output.hdf5 import open_file
from solprop.profiles import Linear
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule, PIController
from solprop.transverse_profile import PowerLawProfile

pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("solprop_native") is None,
        reason="solprop_native is not installed",
    ),
    pytest.mark.medium,
]

CASES = [
    (space, grid, march, kerr)
    for space in SPACES
    for grid in GRIDS
    for march in ("rk", "low-storage")
    for kerr in (False, True)
]


@pytest.mark.parametrize(
    ("space", "grid", "march", "kerr"),
    CASES,
    ids=[
        f"{space}-{grid}-{march}-{'kerr' if kerr else 'linear'}"
        for space, grid, march, kerr in CASES
    ],
)
def test_ten_intervals_on_the_lattice_are_the_references(space, grid, march, kerr):
    """V14 on the CPU build: the planes and the remainder, with and without Kerr."""
    chosen, times = SPACES[space], GRIDS[grid]
    outputs = {
        backend: simulation(chosen, times, march=march, kerr=kerr, backend=backend).run(
            progress="none"
        )
        for backend in ("numpy_ref", "native")
    }
    reference = outputs["numpy_ref"].plane_field(-1, convention="fft")
    native = outputs["native"].plane_field(-1, convention="fft")
    for output in outputs.values():
        assert int(np.count_nonzero(output["step_history/accepted"])) == INTERVALS
    bound = class_r_bound(chosen, times, march=march, kerr=kerr)
    margin = assert_within(native, reference, bound, what=f"{space} {grid} {march}")
    # The profile moves the run by far more than the bound: the planes and the
    # remainder are what is compared, not a beam that ignores them.
    plain = simulation(
        chosen, times, march="rk", kerr=kerr, profile=None, schedule=None
    ).run(progress="none")
    moved = np.linalg.norm(plain.plane_field(-1, convention="fft") - reference)
    assert moved > 1e3 * bound * np.linalg.norm(reference)
    assert margin < 1.0


def test_the_kerr_runs_are_nonlinear():
    """The guard of the Kerr rows: the response moves the run by far more than the
    bound (and its phase stays inside the stated :data:`KERR_PHASE`)."""
    space, grid = SPACES["line"], GRIDS["envelope"]
    linear = simulation(space, grid, kerr=False).run(progress="none")
    nonlinear = simulation(space, grid, kerr=True).run(progress="none")
    scale = math.sqrt(ENERGY[True] / ENERGY[False])
    reference = nonlinear.plane_field(-1, convention="fft")
    change = np.linalg.norm(
        reference - scale * linear.plane_field(-1, convention="fft")
    ) / np.linalg.norm(reference)
    bound = class_r_bound(space, grid, march="rk", kerr=True)
    assert 1e3 * bound < change < KERR_PHASE


def test_a_profile_of_zero_contrast_is_the_run_without_one_on_native():
    """V1 on native: the same lowered problem, and the runs to the class R bound."""
    space, grid = SPACES["radial"], GRIDS["envelope"]
    zero = simulation(
        space,
        grid,
        profile=PowerLawProfile(0.0, RADIUS),
        schedule=FixedSchedule.uniform(0.0, LENGTH, SPACING),
    )
    plain = simulation(
        space, grid, profile=None, schedule=FixedSchedule.uniform(0.0, LENGTH, SPACING)
    )
    # Structural (class P): a zero contrast lowers to no profile and no lattice.
    geometry = zero.translate().transform.geometry
    assert geometry is not None and geometry.profile is None
    assert zero.run_request().lattice is None
    assert plain.run_request().lattice is None
    ours = zero.run(progress="none").plane_field(-1, convention="fft")
    theirs = plain.run(progress="none").plane_field(-1, convention="fft")
    assert_within(ours, theirs, class_r_bound(space, grid, march="rk", kerr=False))


def _replay(save_planes, *, stats=None, backend="native"):
    space, grid = SPACES["radial"], GRIDS["envelope"]
    return simulation(
        space,
        grid,
        march="low-storage",
        save_planes=save_planes,
        stats=stats,
        backend=backend,
    )


def test_saved_planes_and_periodic_rows_on_native_count_units():
    """V16 on native: saved planes leave the end unchanged; rows every second unit."""
    planes = [4 * SPACING, 8 * SPACING, LENGTH]
    stats = StatsSpec(names=("energy",), periodic=("energy",), period=2)
    observed = _replay(planes, stats=stats).run(progress="none")
    single = _replay([LENGTH]).run(progress="none")
    reference = single.plane_field(-1)
    space, grid = SPACES["radial"], GRIDS["envelope"]
    assert_within(
        observed.plane_field(-1),
        reference,
        class_r_bound(space, grid, march="low-storage", kerr=False),
    )
    # Five units, a row every second: at the boundaries 4 and 8 intervals in.
    assert_allclose(observed["step_stats/z"], [4 * SPACING, 8 * SPACING], rtol=1e-12)
    rows = _replay([LENGTH], stats=stats, backend="numpy_ref").run(progress="none")
    assert_allclose(rows["step_stats/z"], observed["step_stats/z"], rtol=1e-12)


def test_a_stop_on_native_resumes_to_the_uninterrupted_run(tmp_path):
    """V16 on native: a stop at a saved plane, resumed, is the run not interrupted."""
    path = tmp_path / "run.h5"
    flag = threading.Event()

    class Stop(NullReporter):
        def plane(self, z, summary) -> None:
            flag.set()

    planes = [4 * SPACING, 8 * SPACING, LENGTH]
    _replay(planes).run(path, progress=Stop(), stop=flag)
    with open_file(path) as stored:
        assert 0 < stored.n_saved < 4
    _replay(planes).run(path, resume=True, progress="none")
    reference = _replay(planes).run(progress="none").plane_field(-1)
    with open_file(path) as stored:
        assert stored["z"].tolist()[-1] == LENGTH
        end = stored.plane_field(-1)
    space, grid = SPACES["radial"], GRIDS["envelope"]
    assert_within(
        end, reference, class_r_bound(space, grid, march="low-storage", kerr=False)
    )


def test_a_failure_inside_a_unit_on_native_leaves_no_checkpoint(tmp_path):
    """V16 on native: the floor inside the first unit, after its open plane.

    A floor far above the first rejection's proposal stops the run at its first
    attempt, whose unit is open: the state is not the field there, so no terminal
    checkpoint is written and the file ends at its launch.
    """
    path = tmp_path / "run.h5"
    space, grid = SPACES["radial"], GRIDS["envelope"]
    run = simulation(
        space,
        grid,
        schedule=None,
        controller=PIController(rtol=1e-15, atol=0.0),
        dz_min=0.5 * SPACING,
        dz_init=SPACING,
    )
    with pytest.raises(Exception) as caught:
        run.run(path, progress="none")
    notes = " ".join(getattr(caught.value, "__notes__", []))
    assert "inside the unit of the index profile's lattice from z = 0 m" in notes
    with open_file(path) as stored:
        assert stored.terminal_checkpoint is None
        assert stored["z"].tolist() == [0.0]


def test_native_refuses_three_in_stage_terms_on_a_low_storage_line():
    """A response, a real-space collar and the remainder on the low-storage line."""
    grid = GRIDS["envelope"]
    space = LineGrid(8 * RADIUS, 1024, collar_fraction=0.55)
    run = simulation(
        space,
        grid,
        march="low-storage",
        kerr=True,
        spatial_absorber=SpatialAbsorber(real_space=True),
    )
    geometry = run.translate().transform.geometry
    assert geometry is not None and np.any(geometry.absorber_rate)
    with pytest.raises(BackendError, match="at most two in-stage terms"):
        run.run(progress="none")


def test_a_linear_low_storage_line_runs_the_collar_beside_the_remainder():
    """Two in-stage terms, the real-space collar and the remainder, as the reference.

    A linear run's compiled responses still end with their accumulation, which is no
    response: the low-storage line folds the collar and the remainder, as `numpy_ref`.
    """
    grid = GRIDS["envelope"]
    space = LineGrid(8 * RADIUS, 1024, collar_fraction=0.55)
    fields = {}
    for backend in ("numpy_ref", "native"):
        run = simulation(
            space,
            grid,
            march="low-storage",
            backend=backend,
            spatial_absorber=SpatialAbsorber(real_space=True),
        )
        fields[backend] = run.run(progress="none").plane_field(-1, convention="fft")
    bound = class_r_bound(space, grid, march="low-storage", kerr=False)
    assert_within(fields["native"], fields["numpy_ref"], bound, what="collar, linear")


TAPER_CASES = [
    (space, march, kerr)
    for space in SPACES
    for march in ("rk", "low-storage")
    for kerr in (False, True)
]


@pytest.mark.parametrize(
    ("space", "march", "kerr"),
    TAPER_CASES,
    ids=[
        f"{space}-{march}-{'kerr' if kerr else 'linear'}"
        for space, march, kerr in TAPER_CASES
    ],
)
def test_a_taper_on_the_lattice_is_the_references(space, march, kerr):
    """V14 for a taper on the CPU build (SEP 57 section 4.7).

    Each plane's phase at its own radius and contrast, and the remainder at its
    interval's centre, composed again where the interval changes; both backends on the
    taper's lattice, which follows its local ray period.
    """
    chosen, grid = SPACES[space], GRIDS["envelope"]
    runs = {
        backend: simulation(
            chosen, grid, march=march, kerr=kerr, backend=backend, profile=TAPER
        )
        for backend in ("numpy_ref", "native")
    }
    request = runs["native"].run_request()
    assert request.profile_path is not None
    assert request.lattice is not None
    intervals = request.lattice.n_planes - 1
    outputs = {backend: run.run(progress="none") for backend, run in runs.items()}
    reference = outputs["numpy_ref"].plane_field(-1, convention="fft")
    native = outputs["native"].plane_field(-1, convention="fft")
    for output in outputs.values():
        assert int(np.count_nonzero(output["step_history/accepted"])) == intervals
    bound = class_r_bound(
        chosen, grid, march=march, kerr=kerr, intervals=intervals, taper=True
    )
    assert_within(native, reference, bound, what=f"taper {space} {march}")
    # The guard: the constant entrance profile, on its own lattice, moves the end by
    # far more than the bound, so the taper's numbers are what is compared.
    entrance = simulation(chosen, grid, march=march, kerr=kerr, backend="numpy_ref")
    constant = entrance.run(progress="none").plane_field(-1, convention="fft")
    moved = np.linalg.norm(constant - reference)
    assert moved > 1e3 * bound * np.linalg.norm(reference)


def test_a_profile_that_turns_on_from_zero_is_the_references():
    """A contrast from zero along the run: native's planes of zero contrast, too.

    The entrance plane is the uniform medium; the lattice measures the contrast's
    change against a tenth of its largest, so it stays of the order of the radius
    taper's, and both backends take it.
    """
    space, grid = SPACES["radial"], GRIDS["envelope"]
    turn_on = PowerLawProfile(Linear(0.0, 0.0088, LENGTH), 26e-6)
    runs = {
        backend: simulation(
            space,
            grid,
            march="low-storage",
            backend=backend,
            profile=turn_on,
            index_planes=None,
        )
        for backend in ("numpy_ref", "native")
    }
    request = runs["native"].run_request()
    assert request.profile_path is not None and request.lattice is not None
    assert request.profile_path.contrast[0] == 0.0
    intervals = request.lattice.n_planes - 1
    assert intervals < 400
    fields = {
        backend: run.run(progress="none").plane_field(-1, convention="fft")
        for backend, run in runs.items()
    }
    bound = class_r_bound(
        space, grid, march="low-storage", kerr=False, intervals=intervals, taper=True
    )
    assert_within(fields["native"], fields["numpy_ref"], bound, what="turn-on")


def test_native_carries_each_bound_mode_as_the_dense_lattice():
    """V3 on native: each bound radial mode's phase rate over ten intervals.

    ``test_index_profile_runs``'s V3 at 1064 nm on an envelope grid, the run native's:
    the launch of five modes of the witness's dense ``M``, each on its own bin, on the
    fibre's 200-point grid at the default spacing, against the witness's dense units.
    """
    spacing = 31e-6
    length = 10 * spacing
    grid = EnvelopeGrid.from_limits(length, 1064e-9, (1004e-9, 1124e-9), 1e-12)
    active = np.flatnonzero(grid.active_mask)
    nearest = active[np.argsort(np.abs(grid.omega[active] - grid.omega0))]
    bins = [int(index) for index in nearest[:5]]
    orders = list(range(5))
    field, guides = mode_launch(grid, bins, orders)
    run = Simulation.from_free(
        grid,
        SPACE,
        SpatialMedium(INDEX, profile=FIBRE),
        [],
        field,
        settings=SimulationSettings(
            save_planes=[length],
            backend="native",
            index_planes=spacing,
            controller=PIController(rtol=1e-10, atol=0.0),
            boundary_check=None,
        ),
        noise=None,
        absorber=False,
        frame=unframed(grid),
    ).run(progress="none")
    rates = measured_rates(run, bins, guides, orders, length)
    dense = lattice_rates(guides, orders, spacing, length)
    # As the reference's V3: the integration error at rtol 1e-10 and the basis,
    # measured at 2e-5 rad/m at worst there; 1e-4 rad/m holds it.
    assert_allclose(rates, dense, rtol=0, atol=1e-4)
    # The profile moves each mode by thousands of rad/m from k.
    k = INDEX * grid.omega[bins] / C
    assert np.all(np.abs(rates - k) > 1e3)


@pytest.mark.parametrize("space", list(SPACES))
def test_the_profiles_ledger_rows_are_the_shared_estimates(space):
    """Each backend's profile rows are ``backends.memory.index_profile_memory``'s."""
    NativeBackend = pytest.importorskip("solprop_native.backend").NativeBackend  # noqa: N806

    from solprop.backends.numpy_ref import NumpyRefBackend  # noqa: PLC0415
    from solprop.backends.numpy_ref.planes import IndexPlanes  # noqa: PLC0415

    run = simulation(SPACES[space], GRIDS["envelope"])
    problem, request = run.translate(), run.run_request()
    rows = ("index_profile_matrices", "index_profile_column_factor")
    backends = ((NativeBackend, "native"), (NumpyRefBackend, "numpy_ref"))
    for backend_class, name in backends:
        backend = backend_class(problem, request, grid=run.grid)
        try:
            ledger = backend.memory_ledger()
        finally:
            backend.close()
        expected = index_profile_memory(problem, name)
        for row in (*rows, "index_profile_buffers") if name == "native" else rows:
            assert ledger[row] == expected[row], (name, row)
    planes = IndexPlanes(problem, problem.shape[0])
    reference = index_profile_memory(problem, "numpy_ref")
    # The reference's own arrays, counted (class P: integer accounting).
    assert planes.matrix_bytes == sum(reference[row] for row in rows)
    buffers = index_profile_memory(problem, "native")["index_profile_buffers"]
    assert (buffers > 0) == (space == "radial")
    # Native's problem keeps host copies of the lowered profile too: its
    # host_problem_arrays row grows by them, radially by F^-1's n_r squared at least.
    host = {}
    for profile in (FIBRE, None):
        bare = simulation(SPACES[space], GRIDS["envelope"], profile=profile)
        backend = NativeBackend(bare.translate(), bare.run_request(), grid=bare.grid)
        try:
            host[profile is None] = backend.memory_ledger()["host_problem_arrays"]
        finally:
            backend.close()
    n_nodes = problem.shape[0]
    retained = 8 * n_nodes**2 if space == "radial" else 8 * n_nodes
    assert host[False] - host[True] >= retained
