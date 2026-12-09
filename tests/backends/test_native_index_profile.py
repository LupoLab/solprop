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
and the refusals native adds.
"""

import importlib.util
import math
import threading

import numpy as np
import pytest
from numpy.testing import assert_allclose

from bounds import UNIT_ROUNDOFF, assert_within, propagation_growth
from index_profile_cases import FIBRE, INDEX, RADIUS, unframed
from solprop.boundaries import SpatialAbsorber
from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.exceptions import BackendError
from solprop.grid import EnvelopeGrid, FieldGrid, LineGrid, RadialGrid
from solprop.log import NullReporter
from solprop.nonlinear.responses import KerrResponse
from solprop.output.hdf5 import open_file
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.stepper import FixedSchedule, LowStorageRungeKutta, PIController
from solprop.translate.index_profile import profile_lattice
from solprop.transverse_profile import PowerLawProfile

pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("solprop_native") is None,
        reason="solprop_native is not installed",
    ),
    pytest.mark.medium,
]

SPACING = 25e-6
"""The lattice's interval, m: inside the fibre's largest, ``z_p / 10``."""

INTERVALS = 10
LENGTH = INTERVALS * SPACING

SPACES = {
    # The smallest grids that resolve the guide's aperture at the band's top.
    "radial": RadialGrid(3 * RADIUS, 128, collar_fraction=0.0),
    "line": LineGrid(3 * RADIUS, 256, collar_fraction=0.0),
}

GRIDS = {
    "envelope": EnvelopeGrid.from_limits(
        LENGTH, 1064e-9, (1000e-9, 1150e-9), 0.3e-12, thg=False
    ),
    "field": FieldGrid.from_limits(LENGTH, 1064e-9, (1000e-9, 1150e-9), 0.3e-12),
}

KERR = 2.5e-22
"""The Kerr response's chi3, m^2/V^2."""

ENERGY = {False: 1e-12, True: 2e-8}
"""The launch's energy, J: a linear beam, and one whose Kerr term changes the field by
a tenth to a third of its norm over the run (measured by the test's guard)."""

KERR_PHASE = 1.0
"""The Kerr runs' nonlinear phase over the run, rad, at most: the case's stated
Lipschitz assumption (``bounds.propagation_growth``)."""

MARGIN = 4.0
"""The safety factor of the class R bound, fixed before the runs."""


def _lattice(space, length=LENGTH):
    return profile_lattice(
        FIBRE, space, z_start=0.0, save_planes=np.array([length]), spacing=SPACING
    )


def _simulation(
    space,
    grid,
    *,
    march="rk",
    kerr=False,
    backend="native",
    profile=FIBRE,
    save_planes=None,
    stats=None,
    **settings,
):
    """A ten-interval run of the 10 um beam through the fibre, on the lattice."""
    planes = [LENGTH] if save_planes is None else save_planes
    if march == "rk":
        # The lattice's own positions, as the low-storage march takes them.
        settings.setdefault(
            "schedule", FixedSchedule.from_edges(_lattice(space).edges())
        )
    else:
        settings.setdefault("integrator", LowStorageRungeKutta())
    pulse = SpatialPulse(
        GaussianPulse(wavelength=1064e-9, fwhm=100e-15, energy=ENERGY[kerr]), 10e-6
    )
    settings.setdefault("controller", PIController(rtol=1e-8, atol=0.0))
    chosen = SimulationSettings(
        save_planes=planes,
        backend=backend,
        index_planes=SPACING,
        boundary_check=None,
        stats=stats,
        **settings,
    )
    return Simulation.from_free(
        grid,
        space,
        SpatialMedium(INDEX, profile=profile),
        [KerrResponse(KERR, thg=False)] if kerr else [],
        pulse,
        settings=chosen,
        noise=None,
        absorber=False,
        frame=unframed(grid),
    )


def class_r_bound(space, grid, *, march, kerr):
    """The relative normwise budget of two runs of one march on the lattice.

    Both runs' roundings, per interval, relative to the state (``march_bounds``):

    - the linear half, ``32 u``;
    - each evaluation (seven a ``RungeKutta()`` step, four a low-storage one): the
      remainder, which reaches the step scaled by ``dz |R| <= 1``
      (:data:`~solprop.translate.index_profile.REMAINDER_STEP_LIMIT`): radially a
      gather, an ``n_r``-term product and the column factor, ``2 (2 n_r + 16) u``; on
      the line the transverse pair at Higham's ``eta = 7`` per level and the factor,
      ``2 (4 eta d + 16) u``, ``d`` the transverse depth. A Kerr evaluation adds its
      temporal round trip and the tensor's 30 roundings, ``2 (2 eta ceil(log2 n_to)
      + 30) u``, and on the line its transverse pair;
    - at most two planes an interval, each the radial pair of ``n_r``-term products,
      ``2 (4 n_r + 16) u``, or the transverse pair, and the phase's ``sin``, ``cos``
      and ``exp`` (16 roundings);
    - the Kerr runs carry an early departure by at most ``exp(Phi)``
      (:data:`KERR_PHASE`); :data:`MARGIN` over all.
    """
    eta = 7
    evaluations = 7 if march == "rk" else 4
    if isinstance(space, RadialGrid):
        remainder = 2 * (2 * space.n_r + 16)
        plane = 2 * (4 * space.n_r + 16)
        transverse = 0
    else:
        depth = math.ceil(math.log2(space.x.size)) + math.ceil(math.log2(space.y.size))
        transverse = 4 * eta * depth
        remainder = 2 * (transverse + 16)
        plane = 2 * (transverse + 16)
    source = 2 * (2 * eta * math.ceil(math.log2(grid.n_to)) + 30 + transverse)
    per_interval = 32 + evaluations * (remainder + (source if kerr else 0)) + 2 * plane
    growth = propagation_growth(KERR_PHASE / LENGTH, LENGTH) if kerr else 1.0
    return MARGIN * growth * INTERVALS * per_interval * UNIT_ROUNDOFF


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
        backend: _simulation(
            chosen, times, march=march, kerr=kerr, backend=backend
        ).run(progress="none")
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
    plain = _simulation(
        chosen, times, march="rk", kerr=kerr, profile=None, schedule=None
    ).run(progress="none")
    moved = np.linalg.norm(plain.plane_field(-1, convention="fft") - reference)
    assert moved > 1e3 * bound * np.linalg.norm(reference)
    assert margin < 1.0


def test_the_kerr_runs_are_nonlinear():
    """The guard of the Kerr rows: the response moves the run by far more than the
    bound (and its phase stays inside the stated :data:`KERR_PHASE`)."""
    space, grid = SPACES["line"], GRIDS["envelope"]
    linear = _simulation(space, grid, kerr=False).run(progress="none")
    nonlinear = _simulation(space, grid, kerr=True).run(progress="none")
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
    zero = _simulation(
        space,
        grid,
        profile=PowerLawProfile(0.0, RADIUS),
        schedule=FixedSchedule.uniform(0.0, LENGTH, SPACING),
    )
    plain = _simulation(
        space, grid, profile=None, schedule=FixedSchedule.uniform(0.0, LENGTH, SPACING)
    )
    # Structural (class P): a zero contrast lowers to no profile and no lattice.
    assert zero.translate().transform.geometry.profile is None
    assert zero.run_request().lattice is None
    assert plain.run_request().lattice is None
    ours = zero.run(progress="none").plane_field(-1, convention="fft")
    theirs = plain.run(progress="none").plane_field(-1, convention="fft")
    assert_within(ours, theirs, class_r_bound(space, grid, march="rk", kerr=False))


def _replay(save_planes, *, stats=None, backend="native"):
    space, grid = SPACES["radial"], GRIDS["envelope"]
    return _simulation(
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
    simulation = _simulation(
        space,
        grid,
        schedule=None,
        controller=PIController(rtol=1e-15, atol=0.0),
        dz_min=0.5 * SPACING,
        dz_init=SPACING,
    )
    with pytest.raises(Exception) as caught:
        simulation.run(path, progress="none")
    notes = " ".join(getattr(caught.value, "__notes__", []))
    assert "inside the unit of the index profile's lattice from z = 0 m" in notes
    with open_file(path) as stored:
        assert stored.terminal_checkpoint is None
        assert stored["z"].tolist() == [0.0]


def test_native_refuses_three_in_stage_terms_on_a_low_storage_line():
    """A response, a real-space collar and the remainder on the low-storage line."""
    grid = GRIDS["envelope"]
    space = LineGrid(8 * RADIUS, 1024, collar_fraction=0.55)
    simulation = _simulation(
        space,
        grid,
        march="low-storage",
        kerr=True,
        spatial_absorber=SpatialAbsorber(real_space=True),
    )
    assert np.any(simulation.translate().transform.geometry.absorber_rate)
    with pytest.raises(BackendError, match="at most two in-stage terms"):
        simulation.run(progress="none")
