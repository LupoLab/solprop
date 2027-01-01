# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A crystal run launched from a field plane: account, identity and exit (SEP 62).

The runs are the reference backend on a short crystal: a type I ``o + o -> e`` one-pole
crystal at 1030 nm on a line of 64 columns. What a plane member takes, refuses and
reports (sections 4.8, 5.3 and 6.6) is read from the realised launch, on a zero-tensor
BBO or a crystal of constant index. The place and the time of its members are in
``test_crystal_lab_frame.py``.
"""

import copy
import dataclasses
import functools
import logging
import math
from typing import Any, cast

import h5py
import numpy as np
import pytest

from backends.crystal_rows import field_bound
from backends.crystal_runs import mixed_matching_angle
from builders import one_pole_index, uniaxial_medium
from crystal_route_cases import THRESHOLDS
from driver.test_resume import CrashError, Interrupt
from parity_ladder import Built
from runtime_types import unchecked
from solprop import fourier
from solprop.constants import EPS0, C
from solprop.coupling import (
    FieldPlane,
    FreeSpace,
    PlaneBasis,
    PlaneGeometry,
    PlaneMetric,
    PlaneReference,
    couple,
    regrid,
    to_cartesian,
    transport,
)
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
)
from solprop.crystal.face import Face
from solprop.crystal.launch import LaunchMember, PlaneLaunch
from solprop.driver import Simulation, SimulationSettings
from solprop.driver.routes.crystal import (
    CrystalSpec,
    launch_identity,
    launch_text,
)
from solprop.exceptions import (
    CouplingError,
    CrystalError,
    DriverError,
    TranslationError,
)
from solprop.grid import (
    EnvelopeGrid,
    FieldGrid,
    FreeGrid,
    LineGrid,
    PlaneWaveGrid,
    RadialGrid,
    TimeGrid,
)
from solprop.output import MemoryOutput
from solprop.output.metadata import RunMetadata
from solprop.physdata import Gas, bk7, fused_silica
from solprop.processing import field_plane, load_field_plane, save_field_plane
from solprop.processing.crystal_exit import crystal_exit
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialFlux, SpatialMedium
from solprop.stepper import PIController
from solprop.stepper.schedule import FixedSchedule
from solprop.translate.crystal import product_box
from solprop.translate.crystal_envelope import moved_grid
from solprop.translate.crystal_face import equal_flux_energy
from solprop.translate.crystal_launch import LaunchState, crystal_launch_state

AIR = SpatialMedium(material=1.0 + 0j)
FACE = Face(AIR, "reflectionless")

LENGTH = 100e-6
"""The one run's length, m; the split runs are each half of it."""

RTOL = 1e-8
"""The runs' step tolerance (a test value), which V11 is judged against."""

SPACE = LineGrid(300e-6, 64)

STRENGTHS = (1.7, 1.5)
"""The one-pole strengths of the ordinary and extraordinary index (pole 0.15 um)."""

CUT = dataclasses.replace(THRESHOLDS, product_margin=0.45)

ORIENTATION = CrystalOrientation.from_wave_normal(mixed_matching_angle(), 0.0)
FRAME = CrystalFrame.branch("ordinary", wavelength=1030e-9)
PUMP = CrystalLaunch.ordinary(
    SpatialPulse(GaussianPulse(wavelength=1030e-9, fwhm=60e-15, energy=3e-2), 50e-6)
)


def _grid(length: float) -> FieldGrid:
    return FieldGrid.from_limits(length, 1030e-9, (450e-9, 2.2e-6), 250e-15)


GRID = _grid(LENGTH / 2)


def _medium(*, tensor: bool = True, chi3: float | None = None) -> CrystalMedium:
    """The type I crystal: d22, d12 = d26 of 2 pm/V (test values), or no tensor.

    With a Kerr term of `chi3`, m^2/V^2, if one is given.
    """
    d = np.zeros((3, 6))
    if tensor:
        d[1, 1] = d[0, 1] = d[1, 5] = 2e-12
    return uniaxial_medium(
        one_pole_index(STRENGTHS[0], 0.15),
        one_pole_index(STRENGTHS[1], 0.15),
        d,
        chi3=chi3,
    )


def _simulation(
    launch: CrystalLaunch,
    length: float = LENGTH / 2,
    *,
    entrance: Face | None = None,
    tensor: bool = True,
    chi3: float | None = None,
    grid: TimeGrid | None = None,
    **changes,
) -> Simulation:
    given: dict[str, Any] = {
        "thresholds": CUT,
        "settings": SimulationSettings(
            backend="numpy_ref",
            controller=PIController(rtol=RTOL, atol=0.0),
            n_save=2,
        ),
        "mask_warning": None,
        "frame": FRAME,
        "absorber": False,
        "spatial_absorber": False,
        "launch_budget": 0.0,
        "entrance": entrance,
    }
    return Simulation.from_crystal(
        cast("FieldGrid", grid or _grid(length)),
        SPACE,
        _medium(tensor=tensor, chi3=chi3),
        ORIENTATION,
        launch,
        **(given | changes),
    )


def _run(simulation: Simulation) -> MemoryOutput:
    return cast("MemoryOutput", simulation.run(progress="none"))


@functools.cache
def _one(length: float, chi3: float | None = None) -> MemoryOutput:
    return _run(_simulation(PUMP, length, chi3=chi3))


@functools.cache
def _exit(chi3: float | None = None) -> FieldPlane:
    """The half run's light in air, through a reflectionless face."""
    return field_plane(_one(LENGTH / 2, chi3), exit=FACE)


def _spec(simulation: Simulation) -> CrystalSpec:
    return cast("CrystalSpec", simulation.crystal)


def _last(output: MemoryOutput) -> np.ndarray:
    return np.asarray(output.plane_field(-1, "fft"))


def _relative(given: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(given - reference) / np.linalg.norm(reference))


# --- A split run --------------------------------------------------------------------


@pytest.mark.medium
@pytest.mark.parametrize("chi3", [None, 5e-22], ids=["chi2", "chi2 and Kerr"])
def test_a_split_run_equals_one_run_within_the_step_tolerance(chi3):
    # V11. The half run's exit is coupled into an identical crystal through a
    # reflectionless face. A run holds light beyond the product box, which a cut would
    # drop; as given, the split run is the one run, the two faces cancelling to
    # rounding.
    second = _simulation(PUMP, entrance=FACE, chi3=chi3)
    simulation = second.with_input(
        couple(_exit(chi3), second.input_port(), model="crystal")
    )
    realised = _spec(simulation).launch_state
    assert realised.handed_over
    assert realised.removed_share == 0.0
    box = product_box(SPACE, CUT.product_margin)
    assert np.any(realised.state[~box] != 0.0)
    # Rounding of two transforms and two faces, and of the axial wavenumbers, which
    # with_input reads back from the operator.
    assert _relative(realised.state, _last(_one(LENGTH / 2, chi3))) < 1e-15
    split = _run(simulation)
    assert _relative(_last(split), _last(_one(LENGTH, chi3))) < RTOL
    crystal = cast("dict[str, Any]", cast("RunMetadata", split.metadata).crystal)
    assert crystal["handed_over"] is True
    assert crystal["launch"]["kind"] == ["plane"]
    after = field_plane(split, exit=FACE)
    assert after.geometry.origin == pytest.approx((0.0, 0.0, LENGTH), rel=1e-12)
    # The lone axis: the second exit is where the one run's is.
    assert after.geometry.z == pytest.approx(LENGTH, rel=1e-12)


@pytest.mark.medium
def test_a_hand_over_cut_at_the_product_box_is_another_run():
    # The premise of the test above: the light beyond the box matters. Cut there by
    # hand, the hand-over departs from the one run by the root of the share removed,
    # thousands of step tolerances. At the default margin of one half, which a run
    # without a Kerr term may have.
    changes: Any = {"thresholds": THRESHOLDS}
    first = _run(_simulation(PUMP, **changes))
    one = _last(_run(_simulation(PUMP, LENGTH, **changes)))
    whole = field_plane(first, exit=FACE)
    box = product_box(SPACE, THRESHOLDS.product_margin)
    cut = dataclasses.replace(whole, samples=whole.samples * box[:, None, None])
    simulation = _simulation(CrystalLaunch.plane(cut), entrance=FACE, **changes)
    given = _last(first)
    assert not np.any(_spec(simulation).launch_state.state[~box])
    share = float(np.sum(np.abs(given[~box]) ** 2) / np.sum(np.abs(given) ** 2))
    departure = _relative(_last(_run(simulation)), one)
    # What was cut keeps its norm to the rest of the run, but for the conversion there.
    assert departure == pytest.approx(math.sqrt(share), rel=0.05)
    # The departure measured on another implementation (SEP 62 section 4.8).
    assert departure == pytest.approx(3.87e-5, rel=0.05)
    # And the seam takes the whole state only as a hand-over.
    problem = _simulation(
        CrystalLaunch.plane(whole), entrance=FACE, **changes
    ).translate()
    route: Any = problem.route
    requested = dataclasses.replace(
        problem,
        route=dataclasses.replace(
            route, tables=dataclasses.replace(route.tables, handed_over=False)
        ),
    )
    with pytest.raises(TranslationError, match="product box"):
        requested.validate_launch(_simulation(PUMP).run_request())


@pytest.mark.medium
def test_a_stage_beside_the_laboratory_s_axis_meets_what_bypassed_it():
    # V26. A stage launched on a path 40 um off the laboratory's axis exits there,
    # and the light on the axis crosses the stage's length in air. Launched together,
    # the second lies 40 um to the other side of the first. Light along y is ordinary,
    # which does not walk off. The stage is thin, or its delay would carry the bypass
    # out of the time window.
    length = 10e-6
    beam = _signal(beam=dataclasses.replace(BEAM, jones=(0.0, 1.0)))
    aside = dataclasses.replace(
        beam, geometry=PlaneGeometry(0.0, origin=(40e-6, 0.0, 0.0))
    )
    stage = _simulation(
        CrystalLaunch.plane(aside),
        length,
        entrance=FACE,
        tensor=False,
        launch_budget=1e-6,
    )
    through = field_plane(_run(stage), exit=FACE)
    assert through.geometry.origin == pytest.approx((40e-6, 0.0, length), rel=1e-12)
    bypass, _ = transport(beam, [FreeSpace(length, AIR)])
    assert bypass.geometry.origin == pytest.approx((0.0, 0.0, length), rel=1e-12)

    def centre(state: np.ndarray) -> float:
        weight = np.sum(np.abs(np.fft.ifft(state, axis=0)) ** 2, axis=(1, 2))
        return float(weight @ SPACE.x / np.sum(weight))

    def state(launch: CrystalLaunch) -> np.ndarray:
        simulation = _simulation(launch, entrance=FACE, launch_budget=1e-6)
        return _spec(simulation).launch_state.state

    first = state(CrystalLaunch.plane(through))
    both = state(CrystalLaunch.plane(through) + CrystalLaunch.plane(bypass))
    # Rounding of the difference of two states.
    assert centre(both - first) - centre(first) == pytest.approx(-40e-6, rel=1e-9)


@pytest.mark.medium
def test_a_fresnel_split_loses_the_two_faces_transmittance():
    # Without chi2 the light stays ordinary: exit and entrance each transmit
    # 4 n / (1 + n)^2 of a bin at normal incidence, to the beam's angular spread, of
    # order (1 / k w)^2 = 1e-5.
    first = _run(_simulation(PUMP, tensor=False))
    plane, report = crystal_exit(first, Face(AIR, "fresnel"))
    simulation = _simulation(
        CrystalLaunch.plane(plane),
        entrance=Face(AIR, "fresnel"),
        tensor=False,
        launch_budget=1e-6,
    )
    account = _spec(simulation).launch_state.members[0]
    after = np.sum(account.launched, axis=0)
    peak = report.inside > 1e-3 * np.max(report.inside)
    square = (2 * math.pi * C / np.asarray(GRID.omega)[peak] * 1e6) ** 2
    index = np.sqrt(1.0 + STRENGTHS[0] * square / (square - 0.15**2))
    expected = (4 * index / (1 + index) ** 2) ** 2
    np.testing.assert_allclose(after[peak] / report.inside[peak], expected, rtol=3e-5)
    # Nothing else is lost.
    lost = np.sum(report.reflected) + account.reflected
    assert np.sum(after) + lost == pytest.approx(np.sum(report.inside), rel=1e-9)


@pytest.mark.medium
def test_an_exit_continues_the_run_s_axis():
    # The plane lies 40 um off the laboratory's axis, on axes turned by a mirror's half
    # turn; a second one beside it, 40 um back, on the laboratory's axis.
    turned: Any = {"normal": (0.0, 0.0, -1.0), "x_axis": (-1.0, 0.0, 0.0)}
    first, second = (
        dataclasses.replace(
            _exit(), geometry=PlaneGeometry(2e-3, origin=(x, 0.0, 5e-3), **turned)
        )
        for x in (40e-6, 0.0)
    )
    launch = CrystalLaunch.plane(first) + CrystalLaunch.plane(second)
    simulation = _simulation(launch, entrance=FACE)
    axis = cast("dict[str, Any]", launch_identity(_spec(simulation), GRID)["axis"])
    assert axis == {"z": 2e-3, "origin": [40e-6, 0.0, 5e-3]} | {
        name: list(value) for name, value in turned.items()
    }
    # Its place in the window, then where the exit says the window is.
    apart = _spec(simulation).launch_state.state - _simulation_state(first)
    weight = np.sum(np.abs(np.fft.ifft(apart, axis=0)) ** 2, axis=(1, 2))
    base = np.sum(np.abs(np.fft.ifft(_simulation_state(first), axis=0)) ** 2, (1, 2))
    centres = [float(one @ SPACE.x / np.sum(one)) for one in (weight, base)]
    # On axes whose x is -x of the laboratory, 40 um less is 40 um more; the walk-off
    # of the first run's second harmonic is in both.
    assert centres[0] - centres[1] == pytest.approx(40e-6, rel=1e-9)
    after = field_plane(_run(simulation), exit=FACE).geometry
    assert after.origin == pytest.approx((40e-6, 0.0, 5e-3 - LENGTH / 2), rel=1e-12)
    assert (after.normal, after.x_axis) == (turned["normal"], turned["x_axis"])
    assert after.z == pytest.approx(2e-3 + LENGTH / 2, rel=1e-12)
    assert after.held == (0.0, 0.0)


def _simulation_state(plane: FieldPlane) -> np.ndarray:
    simulation = _simulation(CrystalLaunch.plane(plane), entrance=FACE)
    return _spec(simulation).launch_state.state


@pytest.mark.medium
def test_a_handed_over_state_marches_alike_on_native():
    # V11's split run on both backends: the second crystal in ten equal steps, on
    # native and on the reference, from one launch that holds light outside the box.
    pytest.importorskip("solprop_native")
    length, steps = LENGTH / 2, 10
    step = length / steps
    fixed = SimulationSettings(
        backend="numpy_ref",
        controller=PIController(rtol=RTOL, atol=0.0),
        schedule=FixedSchedule.uniform(0.0, length, step),
        save_planes=[length],
        dz_init=step,
        dz_max=step,
    )
    parent = _simulation(PUMP, entrance=FACE, settings=fixed)
    launch = couple(_exit(), parent.input_port(), model="crystal")
    runs = {}
    for backend in ("native", "numpy_ref"):
        second = parent.with_input(launch)
        second.settings = dataclasses.replace(second.settings, backend=backend)
        assert _spec(second).launch_state.handed_over
        run = _run(second)
        record = cast("RunMetadata", run.metadata).backend
        assert record is not None and record.name == backend
        runs[backend] = _last(run)
    built = Built(parent.translate(), cast("Any", None), parent.grid)
    # The route's parity budget: the rounding of each step's transforms and sums.
    bound = field_bound(steps, built)
    assert bound < 1e-10  # a cut at the box moves the state by 4e-5
    peak = np.max(np.abs(runs["numpy_ref"]))
    assert np.max(np.abs(runs["native"] - runs["numpy_ref"])) <= bound * peak


@pytest.mark.medium
def test_a_resumed_run_is_the_unbroken_one(tmp_path):
    # The tables a resumed run is given back must say that its state is handed over, or
    # the light outside the product box is refused.
    length = LENGTH / 2
    planes = [length / 4, length / 2, 3 * length / 4]
    settings = SimulationSettings(
        backend="numpy_ref",
        controller=PIController(rtol=1e-3, atol=0.0),
        n_save=5,
        schedule=FixedSchedule.uniform(0.0, length, length / 8, save_planes=planes),
        dz_init=length / 8,
        dz_max=length / 8,
    )
    whole, part = tmp_path / "whole.h5", tmp_path / "part.h5"

    def build() -> Simulation:
        return _simulation(
            CrystalLaunch.plane(_exit()), entrance=FACE, settings=settings
        )

    build().run(whole, progress="none")
    with pytest.raises(CrashError):
        build().run(part, progress=Interrupt(2))
    build().run(part, resume=True, progress="none")
    with h5py.File(whole) as one, h5py.File(part) as other:
        for name in ("field", "z"):
            given = cast("h5py.Dataset", other[name])[()]
            np.testing.assert_array_equal(given, cast("h5py.Dataset", one[name])[()])
        for file in (one, other):
            group: Any = file["crystal"]
            assert bool(group["handed_over"][()])
            assert float(group["launch/cut"][0]) == 0.0
            assert 0.0 < float(group["launch/outside_box"][0]) < 1e-6
            assert "unless it is handed over" in str(dict(group["product_box"].attrs))


@pytest.mark.medium
def test_a_new_translation_keeps_the_hand_over():
    # The first translation takes the launch's tables; a later one builds its own.
    simulation = _simulation(CrystalLaunch.plane(_exit()), entrance=FACE)
    for _ in range(2):
        route: Any = simulation.translate().route
        assert route.tables.handed_over is True


# --- The identity key ---------------------------------------------------------------


def _key(launch: CrystalLaunch, **changes) -> str:
    entrance = changes.pop("entrance", FACE)
    simulation = _simulation(launch, entrance=entrance, launch_budget=1e-6, **changes)
    return cast("RunMetadata", simulation.metadata()).configuration_hash()


def test_a_run_without_a_plane_records_no_axis():
    simulation = _simulation(PUMP)
    identity = launch_identity(_spec(simulation), GRID)
    assert set(identity) == {"budget", "branch_shares"}
    realised = _spec(simulation).launch_state
    assert (realised.handed_over, realised.origin, realised.axis) == (False, None, None)
    assert realised.axial_mismatch == 0.0
    assert "run axis" not in str(simulation.crystal_report())


BEAM = SpatialPulse(
    GaussianPulse(wavelength=1030e-9, fwhm=60e-15, energy=1e-3),
    50e-6,
    jones=(1.0, 0.0),
)


def _signal(
    medium: SpatialMedium = AIR, beam: SpatialPulse = BEAM, **changes
) -> FieldPlane:
    """A beam's plane on the runs' grids."""
    plane = FieldPlane.from_pulse(
        beam, GRID, PlaneGeometry(0.0), space=SPACE, medium=medium
    )
    return dataclasses.replace(plane, **changes)


@pytest.mark.medium
def test_a_plane_s_identity_is_what_it_holds(tmp_path):
    # V14, exact.
    plane = _signal()
    key = _key(CrystalLaunch.plane(plane))
    assert _key(CrystalLaunch.plane(_signal())) == key
    path = tmp_path / "plane.h5"
    save_field_plane(plane, path)
    assert _key(CrystalLaunch.plane(load_field_plane(path, medium=AIR))) == key
    place = PlaneGeometry(0.0, origin=(1e-5, 0.0, 0.0))
    others = [
        dataclasses.replace(plane, samples=plane.samples * (1 + 1e-9)),
        dataclasses.replace(plane, geometry=place),
        dataclasses.replace(plane, geometry=PlaneGeometry(0.0, held=(1e-5, 0.0))),
        dataclasses.replace(plane, reference=PlaneReference(0.0, 1e-15)),
        dataclasses.replace(plane, reference=PlaneReference(0.1, 0.0)),
        dataclasses.replace(
            plane,
            provenance=dataclasses.replace(
                plane.provenance, history=("exit: fresnel face",)
            ),
        ),
    ]
    keys = [_key(CrystalLaunch.plane(other)) for other in others]
    helium = SpatialMedium("He", pressure=1.0)
    keys.append(
        _key(CrystalLaunch.plane(_signal(helium)), entrance=Face(helium, FACE.model))
    )
    assert len({key, *keys}) == 1 + len(keys)


# --- The medium ---------------------------------------------------------------------


def test_a_plane_in_another_medium_is_refused():
    # V15: argon at 1 bar is 3e-4 from the entrance's vacuum-like index.
    argon = SpatialMedium("Ar", pressure=1.0)
    plane = _signal(argon)
    with pytest.raises(
        TranslationError, match=r"1\.000e\+00 of its light.*Planar"
    ) as refused:
        _simulation(CrystalLaunch.plane(plane), entrance=FACE, launch_budget=1e-6)
    # The media in short, as the exit's report prints them.
    assert "lies in Ar at 1 bar and 293.15 K," in str(refused.value)
    assert "the entrance face, a constant index of 1:" in str(refused.value)
    # Its remedy, and the medium spelled as another object.
    for entrance in (plane.medium, SpatialMedium(Gas("Ar"), pressure=1.0)):
        _simulation(
            CrystalLaunch.plane(plane),
            entrance=Face(cast("SpatialMedium", entrance), "fresnel"),
            launch_budget=1e-6,
        )


def test_a_faint_wave_near_grazing_is_held_to_the_entrance_s_medium():
    # 9e-7 of the samples' squares, of p light that carries 1 / cos(theta) = 1e3 more,
    # which would be evanescent in the medium outside the face.
    glass = SpatialMedium(bk7())
    grid = FieldGrid.from_limits(1e-3, 1030e-9, (450e-9, 1.1e-6), 250e-15)
    bins = np.array([60, 120])  # 1.60 um and 0.80 um
    omega = np.asarray(grid.omega)[bins]
    index = np.real(glass.index(omega))
    q = index[1] * omega[1] / C * math.sqrt(1 - 1e-6)
    line = LineGrid(8 * math.pi / q, 32)
    samples = np.zeros((32, 2, grid.n_omega), complex)
    samples[0, 0, bins[0]] = 1.0
    samples[8, 0, bins[1]] = math.sqrt(9e-7)
    plane = _plane(
        samples,
        grid,
        line,
        medium=glass,
        metric=PlaneMetric.from_flux(SpatialFlux.resolve(grid, line, glass)),
    )
    share = plane.spectral_energy()[bins[1]] / plane.energy()
    assert share > 5e-4
    launch = CrystalLaunch.plane(plane)
    options = {"budget": 1e-5, "cutoff_fraction": 1.45}
    _realise(launch, grid, line, entrance=Face(glass, "fresnel"), **options)
    outside = Face(SpatialMedium(material=float(index[0])), "fresnel")
    with pytest.raises(TranslationError, match=f"which for {share:.3e} of its light"):
        _realise(launch, grid, line, entrance=outside, **options)


CONSTANT = CrystalMedium.uniaxial(
    ordinary=one_pole_index(1.7, 0.05, wavelength_range=(1e-7, 1e-4)),
    extraordinary=one_pole_index(1.5, 0.05, wavelength_range=(1e-7, 1e-4)),
    chi2=np.zeros((3, 6)),
    form="d",
    source="a test value",
    symmetry_tolerance=1e-12,
)
"""A crystal nearly without dispersion, whose index is real far into the infrared."""


def _realise(
    launch: CrystalLaunch,
    grid: TimeGrid = GRID,
    space: PlaneWaveGrid | FreeGrid = SPACE,
    *,
    entrance: Face | None = FACE,
    budget: float = 0.0,
    **changes,
) -> LaunchState:
    orientation = CrystalOrientation.from_wave_normal(0.7, 0.0)
    return crystal_launch_state(
        launch,
        grid,
        space,
        CONSTANT,
        orientation,
        frame=CrystalFrame.branch("ordinary", wavelength=grid.reference_wavelength),
        thresholds=dataclasses.replace(CUT, **changes),
        launch_budget=budget,
        entrance=entrance,
    )[0]


# Fused silica's own model absorbs beyond some micrometres, where the light is not.
@pytest.mark.filterwarnings("ignore::solprop.exceptions.MaterialRangeWarning")
def test_a_medium_is_judged_only_where_there_is_light():
    grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 5e-6), 200e-15)
    space = LineGrid(300e-6, 32)
    glass = SpatialMedium(material=fused_silica(model="recommended"))
    face = Face(glass, "reflectionless")
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    plane = FieldPlane.from_pulse(
        SpatialPulse(pulse, 60e-6, jones=(1.0, 0.0)),
        grid,
        PlaneGeometry(0.0),
        space=space,
        medium=glass,
    )
    account = _realise(CrystalLaunch.plane(plane), grid, space, entrance=face)
    assert account.members[0].given == pytest.approx(plane.energy(), rel=1e-12)
    # A twentieth of its strongest sample at 5 um, where the glass absorbs.
    samples = np.array(plane.samples)
    last = int(np.flatnonzero(grid.active_mask)[0])
    samples[0, 0, last] = 0.05 * np.max(np.abs(samples))
    lit = dataclasses.replace(plane, samples=samples)
    with pytest.raises(TranslationError, match="absorbs"):
        _realise(CrystalLaunch.plane(lit), grid, space, entrance=face)


@pytest.mark.filterwarnings("ignore::solprop.exceptions.MaterialRangeWarning")
def test_a_medium_without_an_index_in_the_dark_is_admitted():
    # BK7's formula has no real index above 8.5 um; a check that divided by its index
    # there would refuse an ordinary pulse.
    grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 10e-6), 200e-15)
    space = LineGrid(300e-6, 32)
    glass = SpatialMedium(material=bk7())
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    plane = FieldPlane.from_pulse(
        SpatialPulse(pulse, 60e-6, jones=(1.0, 0.0)),
        grid,
        PlaneGeometry(0.0),
        space=space,
        medium=glass,
        reference=PlaneReference(0.0, 0.0),
    )
    late = dataclasses.replace(
        plane, reference=PlaneReference(0.0, 5e-15), geometry=PlaneGeometry(0.0)
    )
    launch = CrystalLaunch.plane(plane) + CrystalLaunch.plane(late)
    realised = _realise(launch, grid, space, entrance=Face(glass, "fresnel"))
    assert np.all(np.isfinite(realised.state))
    assert realised.members[1].given == pytest.approx(plane.energy(), rel=1e-12)


# --- The account --------------------------------------------------------------------


def _plane(
    samples: np.ndarray, grid: TimeGrid, space: FreeGrid, **changes
) -> FieldPlane:
    """A plane in air of the given samples, V/m."""
    basis = PlaneBasis.of_space(space)
    plane = FieldPlane(
        basis.kind,
        samples,
        grid,
        "V/m",
        basis,
        PlaneReference(0.0, 0.0),
        PlaneGeometry(0.0),
        PlaneMetric.from_flux(SpatialFlux.resolve(grid, space, AIR)),
        "zero",
        AIR,
    )
    return dataclasses.replace(plane, **changes)


@pytest.mark.medium
@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
def test_the_account_closes(model):
    # Both polarisations, in every bin: what is given is launched, reflected or cut.
    mixed = dataclasses.replace(BEAM, jones=(0.6, 0.8j))
    plane = FieldPlane.from_pulse(
        mixed, GRID, PlaneGeometry(0.0), space=SPACE, medium=AIR
    )
    realised = _realise(CrystalLaunch.plane(plane), entrance=Face(AIR, model))
    account = realised.members[0]
    assert (account.kind, account.crossed, account.directions) == ("plane", True, None)
    assert account.cut == 0.0
    # The state's own energy per branch and bin, the plane's per bin.
    np.testing.assert_allclose(
        account.launched, equal_flux_energy(realised.state, GRID, SPACE), rtol=1e-12
    )
    total = np.sum(account.launched) + account.reflected + account.cut
    assert total == pytest.approx(account.given, rel=1e-12)
    assert account.given == pytest.approx(plane.energy(), rel=1e-12)
    assert account.component_energy == pytest.approx(
        plane.component_energy(), rel=1e-12
    )
    # Bin by bin, against the plane's own flux.
    flux = plane.spectral_energy()
    launched = np.sum(account.launched, axis=0)
    lit = np.flatnonzero(flux > 1e-20 * np.max(flux))
    if model == "reflectionless":
        np.testing.assert_allclose(launched[lit], flux[lit], rtol=1e-12)
        assert abs(account.reflected) < 1e-12 * account.given
        return
    assert 0.0 < account.reflected < 0.2 * account.given
    # The reflected energy, formed from the reflected fields, is one number: launched
    # one bin at a time, it is that bin's.
    for bin_ in lit[:: lit.size // 6]:
        samples = np.zeros_like(plane.samples)
        samples[..., bin_] = plane.samples[..., bin_]
        alone = _realise(
            CrystalLaunch.plane(dataclasses.replace(plane, samples=samples)),
            entrance=Face(AIR, model),
        ).members[0]
        assert launched[bin_] + alone.reflected == pytest.approx(flux[bin_], rel=1e-12)


def test_a_scalar_plane_is_polarised_along_its_x_axis():
    scalar = _signal(samples=_signal().samples[:, :1])
    both = _signal(
        samples=np.concatenate([scalar.samples, np.zeros_like(scalar.samples)], axis=1)
    )
    assert (scalar.samples.shape[1], both.samples.shape[1]) == (1, 2)
    states = [_realise(CrystalLaunch.plane(one)).state for one in (scalar, both)]
    np.testing.assert_array_equal(states[0], states[1])


BIN = int(np.argmin(np.abs(np.asarray(GRID.omega) - 2 * math.pi * C / 1030e-9)))
WAVELENGTH = 2 * math.pi * C / float(np.asarray(GRID.omega)[BIN])
CUTOFF_LINE = LineGrid(10 * WAVELENGTH, 64)
"""A line whose period is 20 wavelengths of `BIN`: column 20 is exactly at cutoff."""


def _columns(*extra: tuple[int, float, float]) -> FieldPlane:
    """Light at normal incidence, and ``(column, E_x, E_y)`` beside it, in one bin."""
    samples = np.zeros((64, 2, GRID.n_omega), dtype=complex)
    samples[0, 0, BIN] = 1.0
    for column, x, y in extra:
        samples[column, :, BIN] = x, y
    return _plane(samples, GRID, CUTOFF_LINE)


def test_light_cut_from_a_plane_is_reported():
    # Column 16 leaves at sin = 0.8, which the mask leaves out (k_z / k about 1.4 in
    # the crystal, under 1.5); 20 is at cutoff and 24 evanescent outside.
    plane = _columns((16, 0.02, 0.03), (20, 0.01, 0.02), (24, 0.03, 0.01))
    weight = 0.5 * EPS0 * C * CUTOFF_LINE.spectral_weights[0]
    weight *= fourier.energy_weights(GRID.n_omega, GRID.dt, kind="field")[BIN]
    # Axial flux per |E|^2: cos for s light (E_y on a line), 1 / cos for p.
    expected = weight * (0.02**2 / 0.6 + 0.03**2 * 0.6)
    squares = [0.02**2 + 0.03**2, 0.01**2 + 0.02**2, 0.03**2 + 0.01**2]
    norm = sum(squares) / (1.0 + sum(squares))
    launch = CrystalLaunch.plane(plane)
    realised = _realise(
        launch, GRID, CUTOFF_LINE, budget=norm * (1 + 1e-9), cutoff_fraction=1.5
    )
    account = realised.members[0]
    assert account.cut == pytest.approx(expected, rel=1e-12)
    assert account.removed_share == pytest.approx(norm, rel=1e-12)
    assert realised.removed_share == account.removed_share
    assert account.given == pytest.approx(weight + expected, rel=1e-12)
    assert np.sum(account.launched) + account.cut == pytest.approx(
        account.given, rel=1e-12
    )
    with pytest.raises(TranslationError, match="launch budget") as refused:
        _realise(
            launch, GRID, CUTOFF_LINE, budget=norm * (1 - 1e-9), cutoff_fraction=1.5
        )
    assert f"{norm:.3e}" in str(refused.value)
    evanescent = sum(squares[1:]) / (1.0 + sum(squares))
    assert f"{evanescent:.3e} is evanescent" in str(refused.value)
    # The remedy for the cut light: a mask that reaches it. The evanescent light stays.
    lower = _realise(launch, GRID, CUTOFF_LINE, budget=norm, cutoff_fraction=1.3)
    assert lower.members[0].cut == 0.0
    assert lower.members[0].removed_share == pytest.approx(evanescent, rel=1e-12)


def test_light_that_is_all_evanescent_is_refused():
    samples = np.zeros((64, 2, GRID.n_omega), dtype=complex)
    samples[24, 0, BIN] = 1.0
    with pytest.raises(TranslationError, match=r"energy of 0\.0.*only evanescent"):
        _realise(
            CrystalLaunch.plane(_plane(samples, GRID, CUTOFF_LINE)),
            GRID,
            CUTOFF_LINE,
            cutoff_fraction=1.5,
        )


@pytest.mark.filterwarnings("ignore:overflow", "ignore:invalid value")
def test_samples_that_are_not_an_energy_are_refused():
    samples = np.array(_signal().samples)
    for factor, energy in ((1e-200, "0.0"), (1e200, "inf")):
        plane = _signal(samples=samples * factor)
        with pytest.raises(TranslationError, match=f"an energy of {energy} through"):
            _realise(CrystalLaunch.plane(plane))
    samples[0, 0, BIN] = math.nan
    with pytest.raises(CouplingError, match="finite"):
        _signal(samples=samples)


# A share that warns, and one of the box's own size that does not.
@pytest.mark.parametrize(("share", "warned"), [(2e-6, True), (5e-7, False)])
def test_light_outside_the_box(share, warned, caplog):
    # Column 20 of 64 is outside a box of 0.45 of the 32. It is lit in E_y, whose flux
    # is cos(theta) = 1 to 1e-3 of E_x's at normal incidence; the share is computed.
    base = _signal()
    inside = _realise(CrystalLaunch.plane(base)).members[0]
    sine = float(SPACE.k_x[20]) / (2 * math.pi / WAVELENGTH)
    weight = 0.5 * EPS0 * C * SPACE.spectral_weights[20]
    weight *= fourier.energy_weights(GRID.n_omega, GRID.dt, kind="field")[BIN]
    weight *= math.sqrt(1.0 - sine**2)
    samples = np.array(base.samples)
    samples[20, 1, BIN] = math.sqrt(share / (1 - share) * inside.given / weight)
    beam = SpatialPulse(GaussianPulse(wavelength=1030e-9, fwhm=60e-15, energy=1), 12e-6)
    beside = CrystalLaunch.external(beam, angle=(0.0, 0.0), polarisation="s")
    launch = CrystalLaunch.plane(dataclasses.replace(base, samples=samples))
    with caplog.at_level(logging.WARNING, logger="solprop.translate.crystal_plane"):
        realised = _realise(launch, budget=0.0)
    account = realised.members[0]
    # The beam's own light there is under 1e-12 of it.
    assert account.outside_box == pytest.approx(share, rel=1e-5)
    assert np.sum(account.launched) == pytest.approx(account.given, rel=1e-12)
    assert ("outside the product box" in caplog.text) is warned
    if warned:
        assert f"{share:.3e}" in caplog.text
        assert "exit of a crystal run on the same grid, nothing needs" in caplog.text
        assert "too: see its statistic product_margin_share. Optics" in caplog.text
    # A beam from outside beside it is cut at the box, as it is without a plane.
    box = product_box(SPACE, CUT.product_margin)
    alone = _realise(beside, budget=0.1)
    both = _realise(launch + beside, budget=0.1)
    assert alone.removed_share > 1e-6
    assert np.all(alone.state[~box] == 0.0)
    np.testing.assert_array_equal(both.state[~box], realised.state[~box])


# --- What a plane is refused for, and the way out -----------------------------------


def test_planes_that_cannot_be_launched_are_refused(tmp_path):
    radial = FieldPlane.from_pulse(
        BEAM, GRID, PlaneGeometry(0.0), space=RadialGrid(300e-6, 48), medium=AIR
    )
    with pytest.raises(CrystalError, match="to_cartesian"):
        CrystalLaunch.plane(radial)
    # Its remedy, on the run's Cartesian grid: the energy, to the beam's tail at the
    # edge of the window, exp(-2 (R / w)^2) = 2e-8.
    space = FreeGrid(150e-6, 32, 150e-6, 32)
    square, _ = to_cartesian(radial, space)
    account = _realise(CrystalLaunch.plane(square), space=space).members[0]
    assert account.given == pytest.approx(radial.energy(), rel=1e-7)
    path = tmp_path / "plane.h5"
    save_field_plane(_signal(), path)
    with pytest.raises(CrystalError, match=r"load_field_plane\(path, medium="):
        CrystalLaunch.plane(load_field_plane(path))
    # A plane out of a waveguide has none either, unless its exit states it.
    with pytest.raises(CrystalError, match=r"Outcouple\(space, medium="):
        CrystalLaunch.plane(dataclasses.replace(_signal(), medium=None))
    given_back = load_field_plane(path, medium=AIR)
    np.testing.assert_array_equal(
        _realise(CrystalLaunch.plane(given_back)).state,
        _realise(CrystalLaunch.plane(_signal())).state,
    )


def test_a_launch_of_what_is_no_free_space_plane_is_refused():
    plane = _signal()
    with pytest.raises(CrystalError, match="must be a FieldPlane, got SpatialPulse"):
        # Past the test session's annotation check, as production builds it.
        unchecked(PlaneLaunch.__init__)(object.__new__(PlaneLaunch), BEAM)
    modal = FieldPlane(
        "modal",
        np.ones((1, 1, GRID.n_omega), dtype=complex),
        GRID,
        "sqrt(W)",
        PlaneBasis("modal", None),
        PlaneReference(),
        PlaneGeometry(0.0),
        PlaneMetric("identity"),
        "zero",
    )
    with pytest.raises(CrystalError, match=r"'modal' plane.*Outcouple"):
        CrystalLaunch.plane(modal)
    with pytest.raises(CrystalError, match="holds no light"):
        CrystalLaunch.plane(_signal(samples=np.zeros_like(plane.samples)))


def test_a_plane_member_holds_nothing_else():
    held = CrystalLaunch.plane(_signal()).members[0]
    with pytest.raises(CrystalError, match="must be None, got"):
        dataclasses.replace(held, beam=BEAM)
    with pytest.raises(CrystalError, match="must be a PlaneLaunch, got FieldPlane"):
        unchecked(LaunchMember.__init__)(
            object.__new__(LaunchMember), None, None, plane=_signal()
        )
    # A copied simulation shares the plane, which is large and is never written to.
    assert copy.deepcopy(held).plane is held.plane


def test_a_plane_wave_run_takes_no_plane():
    with pytest.raises(TranslationError, match="plane-wave run"):
        _realise(CrystalLaunch.plane(_signal()), GRID, PlaneWaveGrid())
    _realise(CrystalLaunch.plane(_signal()), GRID, SPACE)


def test_a_plane_needs_an_entrance():
    with pytest.raises(TranslationError, match=r"entrance=Face\("):
        _realise(CrystalLaunch.plane(_signal()), entrance=None)


def test_a_plane_on_other_grids_is_refused():
    wide = FieldGrid.from_limits(LENGTH / 2, 1030e-9, (450e-9, 2.2e-6), 500e-15)
    launch = CrystalLaunch.plane(_signal())
    with pytest.raises(TranslationError, match=r"regrid\(plane, grid\)"):
        _realise(launch, wide)
    moved, _ = regrid(_signal(), wide, truncate=True)
    _realise(CrystalLaunch.plane(moved), wide)
    with pytest.raises(TranslationError, match="the plane's own grid"):
        _realise(launch, GRID, LineGrid(300e-6, 128))
    with pytest.raises(TranslationError, match="the plane's own grid"):
        _realise(launch, GRID, FreeGrid(300e-6, 64, 300e-6, 2))


def test_light_off_the_band_is_refused_and_cleared():
    # The lattice's bins below the band, where the run evaluates no medium.
    samples = np.array(_signal().samples)
    samples[0, 0, 1] = 1e-3 * np.max(np.abs(samples))
    assert not GRID.active_mask[1]
    plane = _signal(samples=samples)
    with pytest.raises(TranslationError, match="crop_band=True"):
        _realise(CrystalLaunch.plane(plane))
    cropped, report = regrid(plane, GRID, crop_band=True)
    np.testing.assert_allclose(
        _realise(CrystalLaunch.plane(cropped)).state,
        _realise(CrystalLaunch.plane(_signal())).state,
        rtol=0.0,
        atol=1e-12 * np.max(np.abs(samples)),  # rounding of the crop
    )
    assert report is not None


@pytest.mark.medium
def test_a_plane_has_no_branch_to_default_the_frame_to():
    launch = CrystalLaunch.plane(_signal())
    with pytest.raises(DriverError, match="a launch from a field plane"):
        _simulation(launch, entrance=FACE, frame=None)
    _simulation(launch, entrance=FACE, frame=FRAME)


@pytest.mark.medium
def test_a_plane_on_a_grid_whose_carrier_moves_is_refused():
    asked = EnvelopeGrid.from_limits(LENGTH / 2, 1030e-9, (450e-9, 2.2e-6), 250e-15)
    used = moved_grid(asked)
    assert used.omega0 != asked.omega0

    def build(grid: EnvelopeGrid) -> Simulation:
        plane = FieldPlane.from_pulse(
            BEAM, grid, PlaneGeometry(0.0), space=SPACE, medium=AIR
        )
        return _simulation(
            CrystalLaunch.plane(plane), entrance=FACE, grid=grid, absorber=None
        )

    with pytest.raises(DriverError, match=r"a field plane belongs.*moved_grid"):
        build(asked)
    build(used)


def test_light_in_an_absorbing_medium_is_refused():
    absorbing = SpatialMedium(material=1.0 + 2e-4j)
    plane = _signal(absorbing)
    with pytest.raises(TranslationError, match="absorbs"):
        _realise(CrystalLaunch.plane(plane), entrance=Face(absorbing, "fresnel"))


# --- What a run says ----------------------------------------------------------------


@pytest.mark.medium
def test_the_reports_name_a_plane_s_account():
    plane = _signal()
    along = dataclasses.replace(
        plane, geometry=PlaneGeometry(0.0, origin=(0.0, 0.0, 1e-10))
    )
    one = _simulation(CrystalLaunch.plane(plane), entrance=FACE, launch_budget=1e-6)
    text = " ".join(str(one.crystal_report()).split())
    given = _spec(one).launch_state.members[0].given
    assert f"field plane, as given: {given:.4g} J/m before the face" in text
    assert "0 J/m cut at the mask, share outside the product box" in text
    assert "field planes launched as given" in text
    assert "run axis" in text
    assert "axial mismatch" not in text
    two = _simulation(
        CrystalLaunch.plane(plane) + CrystalLaunch.plane(along) + PUMP,
        entrance=FACE,
        launch_budget=1e-6,
    )
    report = two.crystal_report()
    assert report.axial_mismatch == pytest.approx(1e-10, rel=1e-6)
    text = " ".join(str(report).split())
    assert "field planes launched as given; beams rescaled" in text
    assert "1e-10 m between the field planes' path origins" in text
    text = launch_text(_spec(two).launch, "J/m", 1e-6)
    assert "beams rescaled to their requests, samples and planes as given" in text
    launched = _spec(two).launch.members[0].plane
    assert launched is not None
    assert f"samples {launched.digest.split(':')[1][:12]};" in text
    launch = cast("Any", two.metadata()).crystal["launch"]
    assert launch["kind"] == ["plane", "plane", "branch"]
    np.testing.assert_array_equal(np.isnan(launch["cut"]), [False, False, True])
    np.testing.assert_array_equal(np.isnan(launch["outside_box"]), [False, False, True])


@pytest.mark.medium
@pytest.mark.parametrize("phase", [0.0, 0.5 * math.pi, math.pi])
def test_members_of_one_colour_interfere_and_the_report_says_so(phase):
    # Two equal beams on one branch hold 2 W (1 + cos(phase)) together, not 2 W.
    pulse = GaussianPulse(wavelength=1030e-9, fwhm=60e-15, energy=1e-3, phases=(phase,))
    beam = SpatialPulse(pulse, 50e-6)
    beside = CrystalLaunch.external(beam, angle=(0.0, 0.0), polarisation="p")
    simulation = _simulation(
        CrystalLaunch.plane(_signal()) + beside, entrance=FACE, launch_budget=1e-6
    )
    report = simulation.crystal_report()
    apart = sum(float(np.sum(one.launched)) for one in report.launch_members)
    one = 1e-3  # J/m, BEAM's energy too
    # The plane's energy is set per component, the beam's in the vector flux: they
    # differ by the beam's (1 / k w)^2 = 1.1e-5.
    assert apart == pytest.approx(2 * one, rel=2e-5)
    together = 2 * one * (1 + math.cos(phase))
    assert report.launched_energy == pytest.approx(together, abs=4e-5 * one)
    text = " ".join(str(report).split())
    assert f"launched together: {report.launched_energy:.4g} J/m, where the" in text
    assert f"members' own energies add to {apart:.4g} J/m" in text


@pytest.mark.medium
def test_a_run_s_length_is_the_grid_s_not_the_plane_s_history():
    # The grid of a plane carries the length of the run that made it.
    plane = _signal()
    grid = dataclasses.replace(plane.grid, length=5e-3)
    old = dataclasses.replace(plane, grid=grid)
    for length, printed in ((None, "5 mm"), (2e-5, "20 um")):
        run_on = (
            old.grid if length is None else dataclasses.replace(grid, length=length)
        )
        one = _simulation(
            CrystalLaunch.plane(old), grid=run_on, entrance=FACE, launch_budget=1e-6
        )
        report = one.crystal_report()
        assert report.length == run_on.length
        assert f"condition number 1 run length {printed} run axis" in " ".join(
            str(report).split()
        )
        assert report.launched_energy is None
        assert "launched together" not in str(report)


@pytest.mark.medium
def test_an_exit_plane_enters_a_crystal_through_the_air_between():
    # The far field takes the same plane; its light keeps its energy on the way in.
    far, _ = transport(_exit(), [FreeSpace(5e-4, AIR)])
    simulation = _simulation(
        CrystalLaunch.plane(far), entrance=FACE, launch_budget=1e-6
    )
    account = _spec(simulation).launch_state.members[0]
    assert account.given == pytest.approx(_exit().energy(), rel=1e-12)
    assert np.sum(account.launched) == pytest.approx(account.given, rel=1e-12)
