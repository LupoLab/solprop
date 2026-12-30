# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The session methods of a crystal run: port, replaced launch and runner (SEP 62).

A replaced launch is realised on its parent's tables, and everything that belongs to a
launch must then be the new one's: the state, the budget, the account, the warning
level, the coupling record, the step bounds and the key. The standard is a simulation
built afresh with the same launch by ``Simulation.from_crystal``. The runs are ten fixed
steps of the reference backend on a type I ``o + o -> e`` one-pole crystal at 1030 nm.
"""

import dataclasses
import functools
import math
import tracemalloc
import warnings
from typing import Any, cast

import numpy as np
import pytest

from backends.crystal_runs import mixed_matching_angle
from builders import one_pole_index, uniaxial_medium
from crystal_route_cases import THRESHOLDS
from driver.test_resume import CrashError, Interrupt
from solprop import fourier
from solprop.backends.numpy_ref import workspace as workspace_module
from solprop.constants import C
from solprop.coupling import (
    CouplingModel,
    FieldPlane,
    PlaneGeometry,
    PlaneMetric,
    PlaneReference,
    couple,
    regrid,
)
from solprop.coupling.port import CrystalEntrance
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
    frame_group_delay,
)
from solprop.crystal.face import Face
from solprop.driver import Simulation, SimulationSettings
from solprop.driver import runner as runner_module
from solprop.driver.metadata import metadata_for
from solprop.driver.plane_view import PlaneView
from solprop.driver.routes import crystal_memory
from solprop.driver.routes.crystal import collar_band
from solprop.driver.routes.spatial import _is_multiple
from solprop.exceptions import (
    BoundaryWarning,
    CouplingError,
    CrystalError,
    DriverError,
    MaterialRangeWarning,
    OutputError,
    ProcessingError,
    TranslationError,
)
from solprop.grid import (
    EnvelopeGrid,
    FieldGrid,
    FreeGrid,
    LineGrid,
    PlaneWaveGrid,
    TimeGrid,
)
from solprop.log import NullReporter
from solprop.noise import NoiseRealisation
from solprop.output import MemoryOutput, open_file
from solprop.output.metadata import RunMetadata
from solprop.processing import field_plane
from solprop.processing.crystal_exit import crystal_exit
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.spatial_absorber import SpatialAbsorber
from solprop.stepper import PIController
from solprop.stepper.schedule import FixedSchedule
from solprop.translate.crystal_assembly import relaunch_crystal
from solprop.translate.crystal_envelope import moved_grid

AIR = SpatialMedium(material=1.0 + 0j)
FACE = Face(AIR, "fresnel")
LENGTH = 50e-6
"""Every run's length unless a test says otherwise, m."""


def _grid(length: float = LENGTH, window: float = 250e-15) -> FieldGrid:
    return FieldGrid.from_limits(length, 1030e-9, (450e-9, 2.2e-6), window)


GRID = _grid()
ENVELOPE = moved_grid(
    EnvelopeGrid.from_limits(LENGTH, 1030e-9, (450e-9, 2.2e-6), 250e-15, thg=True)
)
LINE = LineGrid(300e-6, 64)
CARTESIAN = FreeGrid(300e-6, 24, 300e-6, 20)
"""Coarse, but it holds the 90 um beam to the budget below."""

CASES: dict[str, tuple[TimeGrid, FreeGrid]] = {
    "line": (GRID, LINE),
    "cartesian": (GRID, CARTESIAN),
    "envelope": (ENVELOPE, LINE),
}

CUT = dataclasses.replace(THRESHOLDS, product_margin=0.45)
ORIENTATION = CrystalOrientation.from_wave_normal(mixed_matching_angle(), 0.0)
FRAME = CrystalFrame.branch("ordinary", wavelength=1030e-9)
BUDGET = 1e-2
"""The launches' budget (a test value): the Cartesian grid cuts some 1e-3 of a beam."""

SAME = 1e-13
"""What a state may differ by, relative: the parent's roots are read back from its
operator, k_z - beta1 omega, to about 1.8e-16 of themselves, over at most 1e3 rad."""

REFERENCE = PlaneReference(0.7, 1.3e-12)
"""The first plane's reference: phase, rad, and delay, s (test values)."""


def _medium() -> CrystalMedium:
    """The type I crystal: d22, d12 = d26 of 2 pm/V (test values)."""
    d = np.zeros((3, 6))
    d[1, 1] = d[0, 1] = d[1, 5] = 2e-12
    return uniaxial_medium(one_pole_index(1.7, 0.15), one_pole_index(1.5, 0.15), d)


MEDIUM = _medium()
BETA1 = frame_group_delay(
    FRAME, MEDIUM, ORIENTATION, separation_margin=CUT.separation_margin
)


def _pulse(space: PlaneWaveGrid | FreeGrid = LINE, **changes) -> GaussianPulse:
    """3e-2 J/m on a line, 3e-6 J on a Cartesian grid, 30 J/m^2 on a plane wave."""
    energy = {LineGrid: 3e-2, FreeGrid: 3e-6, PlaneWaveGrid: 30.0}[type(space)]
    given: dict[str, Any] = {"wavelength": 1030e-9, "fwhm": 60e-15, "energy": energy}
    return GaussianPulse(**(given | changes))


def _beam(space: FreeGrid = LINE, waist: float = 90e-6, **changes) -> SpatialPulse:
    return SpatialPulse(_pulse(space, **changes), waist)


def _plane(
    grid: TimeGrid = GRID,
    space: FreeGrid = LINE,
    *,
    reference: PlaneReference = REFERENCE,
    medium: SpatialMedium = AIR,
    geometry: PlaneGeometry | None = None,
    **changes,
) -> FieldPlane:
    beam = dataclasses.replace(_beam(space, **changes), jones=(1.0, 0.0))
    return FieldPlane.from_pulse(
        beam,
        grid,
        PlaneGeometry(2e-3, origin=(0.0, 0.0, 2e-3)) if geometry is None else geometry,
        space=space,
        medium=medium,
        reference=reference,
    )


def _pump(space: FreeGrid = LINE, **changes) -> CrystalLaunch:
    return CrystalLaunch.external(
        _beam(space, **changes), angle=(0.0, 0.0), polarisation="s"
    )


def _settings(length: float = LENGTH, steps: int = 10, **changes) -> SimulationSettings:
    given: dict[str, Any] = {
        "backend": "numpy_ref",
        "controller": PIController(rtol=1e-6, atol=0.0),
        "n_save": 3,
        "schedule": FixedSchedule.uniform(
            0.0, length, length / steps, save_planes=[length / 2]
        ),
        "dz_init": length / steps,
        "dz_max": length / steps,
    }
    return SimulationSettings(**(given | changes))


def _adaptive(dz_max: float) -> SimulationSettings:
    """Settings of an adaptive run, whose step bounds the launch may hold."""
    return _settings(schedule=None, dz_init=None, dz_max=dz_max)


def _fresh(
    launch: CrystalLaunch,
    grid: TimeGrid = GRID,
    space: PlaneWaveGrid | FreeGrid = LINE,
    **changes,
) -> Simulation:
    """A simulation built from the beginning."""
    given: dict[str, Any] = {
        "thresholds": CUT,
        "settings": _settings(),
        "mask_warning": None,
        "frame": FRAME,
        "launch_budget": BUDGET,
        "spatial_absorber": False,
        "boundary_check": None,
        "entrance": FACE,
    }
    return Simulation.from_crystal(
        cast("FieldGrid", grid),
        space,
        MEDIUM,
        ORIENTATION,
        launch,
        **(given | changes),
    )


def _parent(
    grid: TimeGrid = GRID, space: PlaneWaveGrid | FreeGrid = LINE, **changes
) -> Simulation:
    """The run whose launch is replaced: a labelled stand-in at 1100 nm."""
    stand_in = (
        _pulse(space, wavelength=1100e-9)
        if isinstance(space, PlaneWaveGrid)
        else _beam(space, wavelength=1100e-9)
    )
    return _fresh(CrystalLaunch.ordinary(stand_in), grid, space, **changes)


def _launches(
    grid: TimeGrid = GRID, space: FreeGrid = LINE
) -> dict[str, CrystalLaunch]:
    plane = CrystalLaunch.plane(_plane(grid, space))
    pump = _pump(space, wavelength=900e-9)
    return {"plane": plane, "external": pump, "mixed": plane + pump}


def _run(simulation: Simulation) -> MemoryOutput:
    return cast("MemoryOutput", simulation.run(progress="none"))


def _spec(simulation: Simulation) -> Any:
    assert simulation.crystal is not None
    return simulation.crystal


def _state(simulation: Simulation) -> np.ndarray:
    return _spec(simulation).launch_state.state


def _handed_over(simulation: Simulation) -> bool:
    route: Any = simulation.translate().route
    return route.tables.handed_over


def _key(simulation: Simulation) -> str:
    return simulation.metadata().configuration_hash()


def _assert_close(given: np.ndarray, expected: np.ndarray, tolerance: float) -> None:
    scale = float(np.max(np.abs(expected)))
    np.testing.assert_allclose(given, expected, rtol=0.0, atol=tolerance * scale)


def _assert_same_record(given: Any, expected: Any) -> None:
    """Two records of a collar: the same words, and numbers equal but for rounding."""
    assert given.keys() == expected.keys()
    for name, value in expected.items():
        if value is None or isinstance(value, (str, bool)):
            assert given[name] == value
        else:
            # The shares are of one launch: below 1e-20 of it they are rounding alone,
            # which one platform does not repeat of another.
            np.testing.assert_allclose(
                given[name], value, rtol=SAME, atol=1e-20, err_msg=name
            )


def _assert_same_account(given: Any, expected: Any) -> None:
    """Every number of two launches' member accounts, to the state's own agreement."""
    assert len(given) == len(expected)
    for one, other in zip(given, expected, strict=True):
        for name in one._fields:
            value, wanted = getattr(one, name), getattr(other, name)
            if isinstance(wanted, float | np.ndarray):
                size = float(np.max(np.abs(wanted)))
                # An energy is a square, and a share is a difference of order one.
                atol = 4 * SAME * max(size, 1.0 if "share" in name else other.given)
                np.testing.assert_allclose(
                    value, wanted, rtol=0.0, atol=atol, err_msg=name
                )
            else:
                assert repr(value) == repr(wanted), name


# --- A replaced launch ---------------------------------------------------------------


@pytest.mark.medium
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("kind", ["plane", "external", "mixed"])
def test_with_input_is_a_fresh_simulation(case, kind):
    grid, space = CASES[case]
    launch = _launches(grid, space)[kind]
    parent = _parent(grid, space)
    derived = parent.with_input(launch)
    fresh = _fresh(launch, grid, space)
    ours, theirs = _spec(derived), _spec(fresh)
    _assert_close(_state(derived), _state(fresh), SAME)
    np.testing.assert_array_equal(derived.translate().initial.field0, _state(derived))
    assert ours.launch is launch and derived.initial is launch
    assert ours.launch_budget == theirs.launch_budget
    _assert_same_account(ours.launch_state.members, theirs.launch_state.members)
    assert _handed_over(derived) is _handed_over(fresh) is (kind != "external")
    assert _key(derived) == _key(fresh) != _key(parent)
    given, expected = _run(derived), _run(fresh)
    for index in range(3):
        _assert_close(
            np.asarray(given.plane_field(index, "fft")),
            np.asarray(expected.plane_field(index, "fft")),
            SAME,
        )


def test_with_input_leaves_its_parent_as_it_was():
    parent = _parent()
    before = _spec(parent)
    key, record = _key(parent), parent.metadata()
    first = parent.with_input(_launches()["plane"])
    second = first.with_input(before.launch, configuration={"label": "back"})
    assert _spec(parent) is before and parent.metadata() is record
    assert _key(parent) == key and "coupling" not in record.configuration
    assert not _handed_over(parent) and _handed_over(first)
    # And back: nothing of the plane stays.
    assert not _handed_over(second)
    assert "coupling" not in second.metadata().configuration
    assert second.metadata().configuration["label"] == "back"
    _assert_close(_state(second), _state(parent), SAME)
    shared = parent.translate()
    for derived in (first, second):
        problem = derived.translate()
        assert problem.linear is shared.linear
        assert problem.responses is shared.responses
        assert problem.transform is shared.transform


def test_a_material_warning_is_raised_once_with_its_derived_runs():
    # Methane's index is qualified up to 1123 nm, inside this band.
    methane = Face(SpatialMedium("CH4", 1.0), "fresnel")
    with pytest.warns(MaterialRangeWarning, match="CH4") as raised:
        parent = _parent(entrance=methane)
        parent.input_port()
        derived = parent.with_input(_pump())
        derived.input_port()
    assert len(raised) == 1
    ours, theirs = derived._material_log, parent._material_log
    assert ours is not theirs
    assert ours.seen == theirs.seen
    assert ours.ranges == theirs.ranges != {}


def test_a_plane_wave_run_takes_another_launch():
    space = PlaneWaveGrid()
    launch = CrystalLaunch.external(_pulse(space), angle=(0.0, 0.0), polarisation="s")
    derived = _parent(GRID, space).with_input(launch)
    fresh = _fresh(launch, GRID, space)
    _assert_close(_state(derived), _state(fresh), SAME)
    assert _key(derived) == _key(fresh)


def test_the_budget_belongs_to_the_run_and_the_grid():
    # The stated budget, not the one in force, is what a new launch is judged by.
    parent = _parent(launch_budget=0.0)
    derived = parent.with_input(_pump())
    assert _spec(derived).realised_from[-2] == 0.0
    assert _spec(derived).launch_budget == _spec(parent).launch_budget > 0.0
    assert derived.configuration["launch_budget"] == _spec(derived).launch_budget
    # A beam that needs more than the budget is refused, as construction refuses it.
    with pytest.raises(TranslationError, match="budget"):
        parent.with_input(CrystalLaunch.ordinary(_beam(waist=12e-6)))


def test_a_derived_simulation_is_kept_as_realised():
    # A simulation built on the derived spec realises nothing again.
    derived = _parent().with_input(_launches()["plane"])
    spec = _spec(derived)
    again = Simulation(
        derived.grid, (), (), spec.launch, settings=derived.settings, crystal=spec
    )
    assert _spec(again).launch_state is spec.launch_state


# --- What the launch sets beside the state -------------------------------------------


def _fast() -> CrystalLaunch:
    """A second harmonic, which walks fast against the fundamental's frame."""
    return CrystalLaunch.extraordinary(_beam(wavelength=515e-9))


WIDE = _grid(2e-3)
"""A run longer than the split collar's limits below, m."""


@pytest.mark.parametrize("scheme", ["split_step", "nonlinear"])
def test_the_step_bounds_follow_the_launch(scheme):
    # The split temporal collar holds dz_max to what the launch's light walks: both ways
    # round, the derived run has the bounds, and so the key, of a fresh one.
    changes: dict[str, Any] = {"settings": _adaptive(2e-3), "absorber_scheme": scheme}
    slow, fast = _parent(WIDE, **changes), _fresh(_fast(), WIDE, **changes)
    limits = [one.run_request().stepper.dz_max for one in (slow, fast)]
    assert (limits[1] < limits[0]) is (scheme == "split_step")
    for parent, wanted in ((slow, fast), (fast, slow)):
        derived = parent.with_input(_spec(wanted).launch)
        ours, theirs = derived.run_request().stepper, wanted.run_request().stepper
        assert (ours.dz_max, ours.dz_init) == (theirs.dz_max, theirs.dz_init)
        assert _key(derived) == _key(wanted)
        given, expected = (one.translate().split_crossing for one in (derived, wanted))
        if scheme == "nonlinear":
            assert given is None and expected is None
            continue
        assert given is not None and expected is not None
        # The derived run reads its parent's roots back (SAME): rounding, no more.
        assert given.launch_limit == pytest.approx(expected.launch_limit, rel=SAME)


def test_a_fixed_step_past_the_launch_s_limit_is_refused():
    changes: dict[str, Any] = {"absorber_scheme": "split_step"}
    slow, fast = (
        one.run_request().stepper.dz_max
        for one in (
            _parent(WIDE, settings=_adaptive(2e-3), **changes),
            _fresh(_fast(), WIDE, settings=_adaptive(2e-3), **changes),
        )
    )
    step = 0.5 * (slow + fast)
    changes["settings"] = _settings(2 * step, steps=2)
    grid = _grid(2 * step)
    parent = _parent(grid, **changes)
    with pytest.raises(TranslationError) as fresh:
        _fresh(_fast(), grid, **changes).translate()
    with pytest.raises(TranslationError) as derived:
        parent.with_input(_fast())
    assert str(derived.value) == str(fresh.value)


COLLARED = LineGrid(300e-6, 128, collar_fraction=1.7)
"""The line of :data:`LINE` at half its spacing, with room for a collar."""


def _collared(waist: float = 90e-6, **changes) -> CrystalLaunch:
    return CrystalLaunch.ordinary(_beam(COLLARED, waist=waist, **changes))


def _transverse(simulation: Simulation) -> Any:
    return cast("Any", simulation.translate().route).transverse


def _check(simulation: Simulation) -> dict[str, object]:
    """The design check's record but for the time it took."""
    record = dict(_transverse(simulation).check)
    assert record.pop("wall_time") > 0.0
    return record


def test_a_transverse_collar_is_checked_for_the_new_launch():
    # A stated band, so that a fresh run has the same collar, and so the same check.
    kept: Any = {"spatial_absorber": SpatialAbsorber(real_space=True, kappa=7e4)}
    parent = _parent(GRID, COLLARED, **kept)
    derived = parent.with_input(_collared())
    fresh = _fresh(_collared(), GRID, COLLARED, **kept)
    _assert_same_record(_check(derived), _check(fresh))
    assert _check(derived)["nodes"] != _check(parent)["nodes"]
    assert _key(derived) == _key(fresh)


@pytest.mark.medium
def test_a_collar_made_for_another_launch_is_in_the_key(tmp_path):
    # The collar's band is the launch's: a derived run keeps its parent's operator.
    kept: Any = {"spatial_absorber": SpatialAbsorber(real_space=True)}
    parent = _fresh(_collared(), GRID, COLLARED, **kept)
    fresh = _fresh(_collared(60e-6), GRID, COLLARED, **kept)
    with pytest.warns(BoundaryWarning, match="spreads beyond the band"):
        derived = parent.with_input(_collared(60e-6))
    assert _transverse(derived).kappa_p == _transverse(parent).kappa_p
    assert _transverse(derived).kappa_p != _transverse(fresh).kappa_p
    assert _key(derived) != _key(fresh)
    # The same launch again has the same collar, and the same key.
    assert _key(parent.with_input(_collared())) == _key(parent)
    path = tmp_path / "run.h5"
    with pytest.raises(CrashError):
        derived.run(path, progress=Interrupt(2))
    with pytest.raises(OutputError, match="configuration"):
        fresh.run(path, resume=True, progress="none")
    # The ramp alone is no launch's, and its run records nothing.
    assert "collar_band" in fresh.metadata().configuration
    ramped = _parent(spatial_absorber=None)
    assert _transverse(ramped) is not None
    assert "collar_band" not in ramped.metadata().configuration


def test_a_collar_s_band_is_keyed_to_forty_bits():
    kept: Any = {"spatial_absorber": SpatialAbsorber(real_space=True)}
    problem = _fresh(_collared(), GRID, COLLARED, **kept).translate()
    route: Any = problem.route

    def band(edge: float) -> list[float] | None:
        design = dataclasses.replace(route.transverse, kappa_p=(edge,))
        return collar_band(
            dataclasses.replace(
                problem, route=dataclasses.replace(route, transverse=design)
            )
        )

    edge = 47140.0  # rad/m, near this collar's; exact at 40 bits
    assert band(edge) == [edge]
    # The last bit of 53 is rounded away; 1e-11 is above the 9e-13 that 40 bits keep.
    assert band(math.nextafter(edge, math.inf)) == band(math.nextafter(edge, 0.0))
    assert band(math.nextafter(edge, math.inf)) == [edge]
    assert band(edge * (1 + 1e-11)) != [edge]


def test_a_chain_of_launches_is_held_to_the_collar_s_own_band():
    kept: Any = {"spatial_absorber": SpatialAbsorber(real_space=True)}
    run = _fresh(_collared(), GRID, COLLARED, **kept)
    # Narrower than the parent's each time, a rescaled copy too; the last is wider than
    # the launch before it, but not than the one the collar was made for.
    for launch in (_collared(60e-6), _collared(62e-6), _collared(62e-6, energy=1e-9)):
        with pytest.warns(BoundaryWarning, match=r"> 4\.71e\+04 rad/m"):
            run = run.with_input(launch)
    # The same waist through the face differs by 2e-6 of the band, and is no wider.
    with warnings.catch_warnings():
        warnings.simplefilter("error", BoundaryWarning)
        run.with_input(CrystalLaunch.plane(_plane(GRID, COLLARED)))


def test_the_same_beam_as_a_field_plane_is_within_the_collar_s_band():
    # On this coarse Cartesian grid the band of one 90 um waist, read from a field plane
    # and from the beam's own constructor, differs by 0.17 % in x and 0.52 % in y.
    space = FreeGrid(300e-6, 48, 300e-6, 40, collar_fraction=1.7)
    kept: Any = {"spatial_absorber": SpatialAbsorber(real_space=True)}
    run = _fresh(CrystalLaunch.ordinary(_beam(space)), GRID, space, **kept)
    with warnings.catch_warnings():
        warnings.simplefilter("error", BoundaryWarning)
        run.with_input(CrystalLaunch.plane(_plane(GRID, space)))
    # A waist a tenth narrower has a band a tenth wider, and is still warned about.
    with pytest.warns(BoundaryWarning, match="spreads beyond the band"):
        run.with_input(CrystalLaunch.ordinary(_beam(space, waist=81e-6)))


@pytest.mark.medium
@pytest.mark.parametrize("collar", [False, True])
def test_the_record_s_shares_are_the_new_launch_s(collar):
    space = COLLARED if collar else LINE
    kept: Any = {"spatial_absorber": SpatialAbsorber(real_space=True, kappa=7e4)}
    if not collar:
        kept = {"spatial_absorber": None}

    def launch(waist: float) -> CrystalLaunch:
        return CrystalLaunch.plane(_plane(GRID, space, waist=waist))

    # A grid too coarse for 12 um holds some of that beam in the ramp, and a plane is
    # not cut to the product box, which ends below it.
    kept |= {"launch_budget": 0.5}
    parent = _fresh(launch(90e-6), GRID, space, **kept)
    fresh = _fresh(launch(12e-6), GRID, space, **kept)
    expected = cast("dict[str, Any]", fresh.metadata().transverse)["notes"]
    before = cast("dict[str, Any]", parent.metadata().transverse)["notes"]
    assert expected["ramp_band_share"] > 1e-6 > before["ramp_band_share"]
    if collar:
        assert expected["intermediate_return"] != before["intermediate_return"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BoundaryWarning)
        derived = parent.with_input(launch(12e-6)).metadata().transverse
        with parent.runner() as runner:
            output = runner.run(launch(12e-6), progress="none")
    assert output.metadata is not None
    for record in (derived, output.metadata.transverse):
        _assert_same_record(cast("dict[str, Any]", record)["notes"], expected)


def test_two_launches_are_compared_without_a_copy_of_either():
    shape = (64, 2, 512)
    rng = np.random.default_rng(5)
    old = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    other = old.copy()
    other[-1, 0, 3] += 1e-6
    new = (0.3 - 0.4j) * old
    tracemalloc.start()
    try:
        assert _is_multiple(old, new)
        assert not _is_multiple(old, other)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 0.1 * old.nbytes
    assert not _is_multiple(np.zeros(shape, complex), new)


def test_a_derived_launch_is_checked():
    # The derived problem is made by replacing leaves, which validates nothing: a sample
    # put into the state by hand is found.
    parent = _parent()
    problem, request = parent.translate(), parent.run_request()
    tables: Any = cast("Any", problem.route).tables
    state = np.array(problem.initial.field0)
    off_mask = tuple(np.argwhere(~tables.admitted)[0])
    column = int(np.flatnonzero(~tables.product_box)[0])
    off_box = (column, int(np.flatnonzero(tables.admitted[column])[0]))
    replaced = functools.partial(
        relaunch_crystal, problem, request, dz_max=LENGTH / 10, dz_init=LENGTH / 10
    )
    for where, handed_over, match in (
        (off_mask, True, "off the crystal tables' mask;"),
        (off_mask, False, "and outside their product box"),
        (off_box, False, "and outside their product box"),
    ):
        wrong = state.copy()
        wrong[where[0], 0, where[1]] = 1.0
        with pytest.raises(TranslationError, match=match):
            replaced(wrong, handed_over=handed_over)
    # Light from an earlier stage is exempt from the box alone.
    beyond = state.copy()
    beyond[off_box[0], 0, off_box[1]] = 1.0
    given = replaced(beyond, handed_over=True).problem
    assert cast("Any", given.route).tables.handed_over


# --- The record ----------------------------------------------------------------------


def test_a_derived_problem_has_its_own_record():
    parent = _parent(mask_warning=1e-3)
    launches = _launches()
    derived = [parent.with_input(launches[name]) for name in ("plane", "external")]
    kinds = []
    for simulation in (*derived, parent):
        problem, request = simulation.translate(), simulation.run_request()
        alone = metadata_for(problem, request, simulation.grid)
        own = simulation.metadata()
        np.testing.assert_equal(alone.crystal, own.crystal)
        # The origin and the parent too: they are the launch's.
        assert alone.reference == own.reference
        for entry in ("realised_launch", "coupling"):
            assert alone.configuration.get(entry) == own.configuration.get(entry)
        kinds.append(cast("dict[str, Any]", own.crystal)["launch"]["kind"])
    assert kinds == [["plane"], ["external"], ["branch"]]
    copy = dataclasses.replace(parent.translate())
    with pytest.raises(DriverError, match="was not translated by"):
        metadata_for(copy, parent.run_request(), parent.grid)


@pytest.mark.medium
def test_an_exit_through_a_derived_record_lies_on_the_run_s_axis():
    tilt = 0.1
    normal = (math.sin(tilt), 0.0, math.cos(tilt))
    place = PlaneGeometry(
        2e-3,
        origin=(1e-4, 0.0, 2e-3),
        normal=normal,
        x_axis=(math.cos(tilt), 0.0, -math.sin(tilt)),
    )
    simulation = _fresh(CrystalLaunch.plane(_plane(geometry=place)))
    problem, request = simulation.translate(), simulation.run_request()
    output = _run(simulation)
    own = output.metadata
    assert own is not None
    alone = metadata_for(problem, request, simulation.grid)
    expected = crystal_exit(output, FACE)[0]
    # The same planes, in an output whose record is the derived one.
    given = _under(output, alone)
    plane = crystal_exit(given, FACE)[0]
    assert plane.geometry == expected.geometry
    # The path goes on along the plane's normal, not the laboratory's z.
    along = np.array(place.origin) + LENGTH * np.array(normal)
    np.testing.assert_allclose(plane.geometry.origin, along, rtol=1e-12)
    assert plane.reference == expected.reference
    # A record that names the parent and not the axis cannot place the plane.
    launch = dict(cast("dict[str, Any]", own.configuration["realised_launch"]))
    del launch["axis"]
    lost = dataclasses.replace(
        own, configuration={**own.configuration, "realised_launch": launch}
    )
    with pytest.raises(ProcessingError, match="not on which axis"):
        crystal_exit(_under(output, lost), FACE)


def _under(output: MemoryOutput, metadata: RunMetadata) -> MemoryOutput:
    """The planes of an output, in one opened with another record."""
    copy = MemoryOutput()
    copy.open(metadata)
    for plane in output.planes():
        copy.save(plane)
    return copy


@pytest.mark.medium
def test_the_coupling_record_follows_a_replaced_launch(tmp_path):
    parent = _parent()
    other = PlaneReference(0.2, 1.32e-12)
    first = parent.with_input(CrystalLaunch.plane(_plane()))
    second = first.with_input(
        CrystalLaunch.plane(_plane(reference=other))
        + CrystalLaunch.plane(_plane(energy=1e-3))
    )
    for simulation, reference in ((first, REFERENCE), (second, other)):
        coupling = cast("Any", simulation.metadata().configuration["coupling"])
        member = _spec(simulation).launch.members[0].plane
        assert coupling["model"] == "crystal"
        assert coupling["origin"] == reference.clock().record()
        assert coupling["source"] == {
            "plane": member.source,
            "reference": reference.record(),
        }
        path = tmp_path / f"{reference.phase}.h5"
        simulation.run(path, progress="none")
        with open_file(path) as file:
            assert file.metadata is not None
            recorded = cast("Any", file.metadata.reference)
        assert recorded["origin"] == reference.clock().record()
        assert recorded["parent"]["plane"] == member.source
    pumped = second.with_input(_pump())
    assert "coupling" not in pumped.metadata().configuration
    assert cast("Any", pumped.metadata().reference)["parent"] is None
    for key in ("coupling", "entrance"):
        with pytest.raises(DriverError, match="recorded by the run itself"):
            parent.with_input(_pump(), configuration={key: 1})


@pytest.mark.medium
def test_a_derived_run_resumes_and_refuses_another_launch(tmp_path):
    parent = _parent()
    launches = _launches()
    whole, part = tmp_path / "whole.h5", tmp_path / "part.h5"
    parent.with_input(launches["plane"]).run(whole, progress="none")
    with pytest.raises(CrashError):
        parent.with_input(launches["plane"]).run(part, progress=Interrupt(2))
    with pytest.raises(OutputError, match="configuration"):
        parent.with_input(launches["mixed"]).run(part, resume=True, progress="none")
    # The same plane computed again, but for rounding that its digest does not absorb.
    plane = _plane()
    samples = plane.samples * (1 + 1e-9)
    again = CrystalLaunch.plane(dataclasses.replace(plane, samples=samples))
    with pytest.raises(OutputError, match="kept with solprop"):
        parent.with_input(again).run(part, resume=True, progress="none")
    parent.with_input(launches["plane"]).run(part, resume=True, progress="none")
    with open_file(whole) as one, open_file(part) as other:
        assert one.n_saved == other.n_saved == 3
        np.testing.assert_array_equal(one["field"], other["field"])


# --- The time a run's exit states ----------------------------------------------------


@pytest.mark.medium
def test_the_exit_of_a_handed_over_run_is_timed():
    # Each run adds beta1 L of delay in its own frame. The first plane's phase is in the
    # samples from the first launch on.
    planes = [_plane()]
    for frame in (FRAME, CrystalFrame.direct(6.1e-9)):
        derived = _parent(frame=frame).with_input(CrystalLaunch.plane(planes[-1]))
        planes.append(field_plane(_run(derived), exit=FACE))
    expected = REFERENCE.delay
    for plane, rate in zip(planes[1:], (BETA1, 6.1e-9), strict=True):
        expected += rate * LENGTH
        # The rounding of a sum of two terms.
        assert plane.reference.delay == pytest.approx(expected, rel=1e-12)
        assert plane.reference.phase == 0.0
        assert set(plane.reference.calibrated) == {"phase", "delay"}
    assert planes[2].geometry.z == pytest.approx(2e-3 + 2 * LENGTH, rel=1e-12)
    # The second stage's plane names the run before it.
    assert len(planes[2].provenance.lineage) == len(planes[1].provenance.lineage) + 1


@pytest.mark.medium
def test_a_live_view_reads_its_plane_through_the_exit_face():
    refused: list[str] = []
    seen: list[FieldPlane] = []

    class Watcher(NullReporter):
        def observe_plane(self, z: float, plane: PlaneView) -> None:
            with pytest.raises(ProcessingError, match="exit=Face") as raised:
                plane.field_plane()
            refused.append(str(raised.value))
            seen.append(plane.field_plane(exit=FACE))

    output = _parent().run(progress=Watcher())
    assert len(refused) == len(seen) == 3
    for index, plane in enumerate(seen):
        saved = field_plane(output, index, exit=FACE)
        np.testing.assert_array_equal(plane.samples, saved.samples)
        assert plane.geometry == saved.geometry
        assert plane.reference == saved.reference


@pytest.mark.medium
def test_a_split_run_s_exit_has_the_one_run_s_reference():
    face = Face(AIR, "reflectionless")
    pump = CrystalLaunch.ordinary(_beam())
    # The same eight steps, and no absorber: the default one's rate follows the length.
    half: Any = {"settings": _settings(steps=4), "absorber": False}
    one = _fresh(
        pump, _grid(2 * LENGTH), settings=_settings(2 * LENGTH, steps=8), absorber=False
    )
    first = field_plane(_run(_fresh(pump, entrance=None, **half)), exit=face)
    split = _fresh(CrystalLaunch.plane(first), entrance=face, **half)
    at_once = field_plane(_run(one), exit=face)
    in_two = field_plane(_run(split), exit=face)
    _assert_close(in_two.samples, at_once.samples, SAME)
    whole, halves = at_once.reference, in_two.reference
    assert whole.delay == pytest.approx(2 * BETA1 * LENGTH, rel=1e-12)
    # The rounding of a sum of two terms.
    assert halves.delay == pytest.approx(whole.delay, rel=1e-12)
    assert halves.phase == pytest.approx(whole.phase, abs=1e-12)
    assert halves.calibrated == whole.calibrated


@pytest.mark.parametrize("known", [(), ("phase",), ("delay",)])
def test_an_exit_is_calibrated_as_the_first_plane_is(known):
    loose = PlaneReference(REFERENCE.phase, REFERENCE.delay, calibrated=known)
    derived = _parent().with_input(
        CrystalLaunch.plane(_plane(reference=loose)) + _pump()
    )
    assert field_plane(_run(derived), exit=FACE).reference.calibrated == known


def _arrival(state: np.ndarray, grid: TimeGrid) -> float:
    """The centre in time of a state's power, s."""
    waves = fourier.analytic_signal(fourier.inverse(state, kind="field"))
    power = np.sum(np.abs(waves) ** 2, axis=(0, 1))
    return float(np.sum(power * grid.t) / np.sum(power))


@pytest.mark.medium
def test_an_exit_meets_light_that_bypassed_the_crystal():
    # One beam in two arms, one through 10 um of crystal and one through as much air,
    # meets itself in a second crystal: the air's arrives (beta1 - 1/c) L earlier.
    length = 10e-6
    grid = _grid(length)
    source = _plane(grid, fwhm=40e-15)
    thin = _parent(grid, settings=_settings(length))
    through = field_plane(_run(thin.with_input(CrystalLaunch.plane(source))), exit=FACE)
    beside = dataclasses.replace(
        source,
        geometry=through.geometry,
        reference=PlaneReference(REFERENCE.phase, REFERENCE.delay + length / C),
    )
    both = thin.with_input(CrystalLaunch.plane(through) + CrystalLaunch.plane(beside))
    alone = thin.with_input(CrystalLaunch.plane(through))
    apart = _state(both) - _state(alone)
    centred = _state(thin.with_input(CrystalLaunch.plane(beside)))
    early = _arrival(apart, grid) - _arrival(centred, grid)
    # Of 23 fs; the difference of two states rounds, and the pulse's tails wrap.
    assert early == pytest.approx(-(BETA1 - 1 / C) * length, rel=1e-3)


# --- The port ------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES)
def test_the_port_of_a_crystal(case):
    grid, space = CASES[case]
    port = _parent(grid, space).input_port()
    assert port.route == "cartesian" and port.models == ("crystal",)
    assert port.shape == (space.n_columns, 2, grid.n_omega)
    unit = "J" if case == "cartesian" else "J/m"
    assert port.crystal is not None
    assert (port.crystal.face, port.crystal.energy_unit) == (FACE, unit)
    assert port.geometry.normal == (0.0, 0.0, 1.0)
    assert port.geometry.x_axis == (1.0, 0.0, 0.0)
    # The entrance is the start of the run's own frame.
    assert (port.frame.phase, port.frame.delay) == (0.0, 0.0)
    # The metric is the outside medium's, so the plane's energy is measured alike.
    metric = _plane(grid, space).metric
    assert port.metric.admittance is not None and metric.admittance is not None
    np.testing.assert_array_equal(port.metric.admittance, metric.admittance)


def test_the_port_s_identity_is_the_entrance():
    port = _parent().input_port()
    assert port.identity == _parent().input_port().identity
    glass = SpatialMedium(material=1.5 + 0j)
    others = [
        _parent(entrance=entrance).input_port()
        for entrance in (Face(AIR, "reflectionless"), Face(glass, "fresnel"), None)
    ]
    # Another form of the metric, or another unit, is another port as well.
    assert port.crystal is not None
    wave = dataclasses.replace(port, crystal=CrystalEntrance(port.crystal.face, "J"))
    # A port of any other route has no such part, and its identity is what it was.
    bare = dataclasses.replace(port, crystal=None)
    assert len({one.identity for one in (port, *others, wave, bare)}) == 6
    for other in (*others, wave, bare):
        assert "crystal entrance" in cast("str", port.accepts(other))
        assert "crystal entrance" in cast("str", other.accepts(port))
    assert port.accepts(_parent().input_port()) is None


def test_couple_and_the_constructor_key_alike():
    parent = _parent()
    plane = _plane()
    bound = couple(plane, parent.input_port(), model="crystal")
    assert isinstance(bound, CrystalLaunch)
    (member,) = bound.members
    assert member.plane is not None
    assert member.plane.port == parent.input_port().identity
    assert member.plane.plane is plane
    keys = {
        _key(parent.with_input(bound)),
        _key(parent.with_input(CrystalLaunch.plane(plane))),
        _key(_fresh(bound)),
        _key(_fresh(CrystalLaunch.plane(plane))),
    }
    assert len(keys) == 1


def test_launches_of_two_ports_do_not_add():
    line = _parent()
    other = _parent(entrance=Face(AIR, "reflectionless"))
    first, second = (
        couple(_plane(), one.input_port(), model="crystal") for one in (line, other)
    )
    with pytest.raises(CrystalError, match="different input ports"):
        _ = first + second
    # One port, or none stated, is one run's.
    assert len((first + first + CrystalLaunch.plane(_plane()) + _pump()).members) == 4
    for launch in (first, _pump() + first):
        with pytest.raises(DriverError, match="another input port"):
            other.with_input(launch)
    line.with_input(_pump() + first)
    # A run built with it is held to the port as well.
    with pytest.raises(DriverError, match="another input port"):
        _fresh(first, entrance=Face(AIR, "reflectionless"))
    with pytest.raises(DriverError, match="another input port"):
        _fresh(first, entrance=None)
    _fresh(first)


def test_couple_checks_the_plane_against_the_port():
    port = _parent().input_port()
    glass = SpatialMedium(material=1.5 + 0j)
    beyond = np.array(_plane().samples)
    beyond[..., ~GRID.active_mask] = 1e-3 * np.max(np.abs(beyond))
    for plane, match in (
        (_plane(_grid(window=500e-15)), r"regrid\(plane, grid\)"),
        (_plane(space=LineGrid(280e-6, 64)), "plane's own grid"),
        (dataclasses.replace(_plane(), samples=beyond), "the run's active band"),
        (_plane(medium=glass), r"entrance=Face\(plane\.medium"),
    ):
        with pytest.raises(CouplingError, match=match):
            couple(plane, port, model="crystal")
    # The path is the first plane's own, and nothing is compared with the port's.
    turned = PlaneGeometry(
        5e-3, origin=(1e-3, 0.0, 5e-3), normal=(0.0, 0.0, -1.0), x_axis=(-1.0, 0.0, 0.0)
    )
    assert couple(_plane(geometry=turned), port, model="crystal").members
    with pytest.raises(CouplingError, match="no entrance face"):
        couple(_plane(), _parent(entrance=None).input_port(), model="crystal")


def _narrow(top: float) -> FieldGrid:
    """The runs' time samples and frequencies with a band that ends at `top`, m."""
    grid = FieldGrid.from_limits(LENGTH, 1030e-9, (450e-9, top), 250e-15)
    np.testing.assert_array_equal(grid.omega, GRID.omega)
    assert np.any(GRID.active_mask & ~grid.active_mask)
    assert not np.any(grid.active_mask & ~GRID.active_mask)
    return grid


@pytest.mark.parametrize("top", [1.5e-6, 1.2e-6, 1.1e-6])
@pytest.mark.parametrize("index", [1.0, 1.5])
def test_light_off_a_plane_s_own_band_is_not_launched(top, index):
    # The plane's grid evaluates no medium in this bin, so its energy reads zero and no
    # comparison of the media sees it; the run's band holds it.
    grid = _narrow(top)
    lit = int(np.flatnonzero(GRID.active_mask & ~grid.active_mask)[-1])
    nodes = np.zeros((LINE.n_columns, 2, grid.n_omega), complex)
    nodes[:, 0, lit] = 1e9
    plane = FieldPlane.from_samples(
        nodes,
        grid,
        PlaneGeometry(0.0),
        medium=SpatialMedium(material=index),
        space=LINE,
        exterior="zero",
    )
    match = "its own grid's active band"
    with pytest.raises(TranslationError, match=match):
        _fresh(CrystalLaunch.plane(plane))
    port = _parent().input_port()
    with pytest.raises(CouplingError, match=match):
        couple(plane, port, model="crystal")
    with pytest.raises(CouplingError, match="the plane's own active band"):
        regrid(plane, GRID)
    dark, report = regrid(plane, GRID, crop_band=True)
    assert report.band_loss == 1.0
    assert not np.any(dark.samples)


@pytest.mark.parametrize("top", [1.5e-6, 1.2e-6, 1.1e-6])
def test_a_plane_of_a_narrower_band_launches_as_one_on_the_run_s_grid(top):
    grid = _narrow(top)
    kept = np.where(grid.active_mask, _plane().samples, 0.0)
    whole = dataclasses.replace(_plane(), samples=kept)
    narrow = dataclasses.replace(_plane(grid), samples=kept)
    expected = _state(_fresh(CrystalLaunch.plane(whole)))
    port = _parent().input_port()
    moved, report = regrid(narrow, GRID)
    assert report.band_loss == 0.0
    # The energies are the same sum over the same bins.
    for energy in (narrow.energy(), moved.energy(), report.energy_out):
        assert energy == pytest.approx(whole.energy(), rel=1e-13)
    for plane in (narrow, moved):
        launches = (
            CrystalLaunch.plane(plane),
            cast("CrystalLaunch", couple(plane, port, model="crystal")),
        )
        for launch in launches:
            np.testing.assert_allclose(
                _state(_fresh(launch)),
                expected,
                rtol=0.0,
                atol=SAME * np.max(np.abs(expected)),
            )
    # Light in the common band is still held to the medium outside the face.
    glass = SpatialMedium(material=1.5 + 0j)
    other = dataclasses.replace(_plane(grid, medium=glass), samples=kept)
    with pytest.raises(TranslationError, match=r"entrance=Face\(plane\.medium"):
        _fresh(CrystalLaunch.plane(other))
    with pytest.raises(CouplingError, match=r"entrance=Face\(plane\.medium"):
        couple(other, port, model="crystal")


@pytest.mark.parametrize("known", [True, False], ids=["metric", "unknown"])
def test_the_way_out_of_light_off_a_plane_s_own_band(known):
    grid = _narrow(1.5e-6)
    lost = GRID.active_mask & ~grid.active_mask
    samples = np.where(GRID.active_mask, _plane().samples, 0.0)
    samples[0, 0, np.flatnonzero(lost)[-1]] = np.max(np.abs(samples))
    plane = dataclasses.replace(_plane(grid), samples=samples)
    if not known:
        # The face is judged by the plane's medium, not by its metric.
        metric = PlaneMetric("unknown", reason="a test")
        plane = dataclasses.replace(plane, metric=metric)
    with pytest.raises(TranslationError, match=r"regrid\(plane, grid, crop_band=True"):
        _fresh(CrystalLaunch.plane(plane))
    cropped, report = regrid(plane, GRID, crop_band=True)
    assert report.band_loss > 0.0
    whole = dataclasses.replace(_plane(), samples=np.where(lost, 0.0, samples))
    expected = _state(_fresh(CrystalLaunch.plane(whole)))
    np.testing.assert_allclose(
        _state(_fresh(CrystalLaunch.plane(cropped))),
        expected,
        rtol=0.0,
        atol=SAME * np.max(np.abs(expected)),
    )


def test_a_plane_of_unknown_exterior_is_not_launched():
    known = _plane()
    assert known.exterior == "zero"
    unknown = dataclasses.replace(known, exterior="unknown")
    port = _parent().input_port()
    match = r'outside its samples is unknown.*replace\(plane, exterior="zero"\)'
    with pytest.raises(TranslationError, match=match):
        _fresh(CrystalLaunch.plane(unknown))
    with pytest.raises(CouplingError, match=match):
        couple(unknown, port, model="crystal")
    # The control, and the message's way out.
    declared = dataclasses.replace(unknown, exterior="zero")
    expected = _state(_fresh(CrystalLaunch.plane(known)))
    for launch in (
        CrystalLaunch.plane(declared),
        cast("CrystalLaunch", couple(declared, port, model="crystal")),
    ):
        np.testing.assert_array_equal(_state(_fresh(launch)), expected)


def test_couple_names_the_moved_grid_of_an_envelope_run():
    # The route moves this grid's carrier onto its lattice, and takes no samples there.
    asked = EnvelopeGrid.from_limits(
        LENGTH, 1030e-9, (450e-9, 2.2e-6), 250e-15, thg=True
    )
    run = _parent(asked)
    assert run.grid.omega0 != asked.omega0
    plane = _plane(run.grid)
    with pytest.raises(CouplingError, match=r"moved_grid\(grid\)"):
        couple(plane, run.input_port(), model="crystal")
    with pytest.raises(DriverError, match=r"moved_grid\(grid\)"):
        run.with_input(CrystalLaunch.plane(plane))
    assert couple(plane, _parent(ENVELOPE).input_port(), model="crystal").members


def test_each_port_names_its_own_model():
    port = _parent().input_port()
    plane = _plane()
    with pytest.raises(CouplingError, match='model="crystal"'):
        couple(plane, port, model=CouplingModel("same_basis"))
    ordinary = dataclasses.replace(port, crystal=None, models=("same_basis",))
    with pytest.raises(CouplingError, match="not crystal"):
        couple(plane, ordinary, model="crystal")
    with pytest.raises(CouplingError, match=r'couple\(plane, port, model="crystal"\)'):
        CouplingModel("crystal")
    with pytest.raises(CouplingError, match="reference index"):
        dataclasses.replace(port, reference_index=None)


# --- What is refused -----------------------------------------------------------------


def test_what_a_crystal_does_not_take_is_refused_by_name():
    parent = _parent()
    pump = _pump()
    with pytest.raises(DriverError, match="takes no position"):
        parent.input_port(z=1e-5)
    with pytest.raises(DriverError, match="plane-wave crystal"):
        _parent(GRID, PlaneWaveGrid()).input_port()
    noise = NoiseRealisation(
        spectrum=np.zeros((64, 2, GRID.n_omega), dtype=complex), seed=1, model="input"
    )
    with pytest.raises(DriverError, match="noise="):
        parent.with_input(pump, noise=noise)
    with pytest.raises(DriverError, match="initial_z="):
        parent.with_input(pump, initial_z=1e-5)
    with pytest.raises(DriverError, match="input_identity"):
        parent.with_input(pump, input_identity="a pump")
    for other in (np.array(_state(parent)), _beam()):
        with pytest.raises(DriverError, match="CrystalLaunch"):
            parent.with_input(other)
    # "keep" and None are the same: a crystal run has no noise.
    assert _key(parent.with_input(pump, noise=None)) == _key(parent.with_input(pump))


# --- The runner ----------------------------------------------------------------------


@pytest.mark.medium
def test_a_crystal_launch_is_refused_by_other_runs():
    # Both by name: at the simulation, and at the problem it would replace.
    fibre = Simulation.from_gnlse(
        0.11,
        0.01,
        [0.0, 0.0, -1.183e-26],
        wavelength=835e-9,
        wavelength_limits=(500e-9, 2e-6),
        trange=1e-12,
        width=100e-15,
        peak_power=9.8,
        shape="sech",
        backend="numpy_ref",
    )
    with pytest.raises(DriverError, match="launched into a crystal"):
        fibre.with_input(_launches()["external"])
    with pytest.raises(TranslationError, match="needs a crystal problem"):
        relaunch_crystal(
            fibre.translate(),
            fibre.run_request(),
            np.zeros((1, 2, fibre.grid.n_omega), complex),
            handed_over=False,
            dz_max=1e-3,
            dz_init=1e-3,
        )


@pytest.mark.medium
def test_a_runner_runs_each_input_and_not_its_first(monkeypatch):
    built = []
    select = runner_module.select

    def counted(*given: Any, **named: Any) -> Any:
        built.append(1)
        return select(*given, **named)

    monkeypatch.setattr(runner_module, "select", counted)
    parent = _parent()
    launches = _launches()
    with parent.runner() as runner:
        for kind in ("plane", "external", "mixed"):
            labelled: Any = {"configuration": {"kind": kind}}
            given = runner.run(launches[kind], progress="none", **labelled)
            derived = parent.with_input(launches[kind], **labelled)
            expected = _run(derived)
            for index in range(3):
                np.testing.assert_array_equal(
                    cast("MemoryOutput", given).plane_field(index, "fft"),
                    expected.plane_field(index, "fft"),
                )
            metadata = given.metadata
            assert metadata is not None and metadata.crystal is not None
            assert metadata.crystal["handed_over"] is (kind != "external")
            assert metadata.configuration_hash() == _key(derived)
        assert runner.runs == 3
    assert built == [1]


def test_a_runner_warns_at_the_run_s_mask_level(monkeypatch):
    # These launches make no polarisation off the mask, so no level would log: the
    # level each saved plane is judged against is read instead.
    seen: list[float | None] = []

    def spy(shares, level, *, z):
        seen.append(level)
        return False

    monkeypatch.setattr(workspace_module, "warn_mask_share", spy)
    for level in (1e-30, None):
        seen.clear()
        with _parent(mask_warning=level).runner() as runner:
            output = runner.run(_launches()["plane"], progress="none")
        assert seen
        assert set(seen) == {level}
        assert output.metadata is not None and output.metadata.crystal is not None
        assert output.metadata.crystal["mask_warning"] == level


@pytest.mark.medium
def test_a_runner_refuses_a_launch_that_needs_other_steps():
    # One backend steps with one dz_max, and the split collar holds it to the launch.
    changes: dict[str, Any] = {"absorber_scheme": "split_step"}
    parent = _parent(WIDE, settings=_adaptive(2e-3), **changes)
    limit = parent.with_input(_fast()).run_request().stepper.dz_max
    with (
        parent.runner() as runner,
        pytest.raises(DriverError, match="dz_max at or below") as refused,
    ):
        runner.run(_fast(), progress="none")
    assert f"{limit:.3e}" in str(refused.value)
    # With a step below every launch's limit, all run on the one backend.
    assert limit > 30e-6
    with _parent(settings=_adaptive(30e-6), **changes).runner() as runner:
        assert runner.run(_fast(), progress="none").n_saved == 3


def test_a_runner_holds_a_run_to_the_memory_limit(monkeypatch):
    # The run's stage of the check, which counts the fields its output keeps.
    def refuse(*_: object, hold: object = None, **__: object) -> None:
        raise DriverError("too large" if hold else "not the run's stage")

    with _parent().runner() as runner:
        launch = _pump()
        monkeypatch.setattr(crystal_memory, "_refuse_memory", refuse)
        with pytest.raises(DriverError, match="too large"):
            runner.run(launch, progress="none")
