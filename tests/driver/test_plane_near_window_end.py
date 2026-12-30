# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A field plane whose light starts where a crystal run's temporal absorber acts.

The absorber removes light at the ends of the time window, and on an envelope grid no
monitor says so. A plane that comes through plates and gaps can lie there already, so
its share is judged when the run is built, against the absorber the run has.
"""

import dataclasses
import math
import re
from typing import Any, cast

import numpy as np
import pytest

from crystal_route_cases import THRESHOLDS
from solprop.boundaries import absorber
from solprop.coupling import FieldPlane, PlaneGeometry, PlaneReference, regrid
from solprop.crystal import (
    GAUGE_RULE,
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
)
from solprop.crystal.face import Face
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import TranslationError
from solprop.grid import EnvelopeGrid, FieldGrid, LineGrid, TimeGrid
from solprop.output import MemoryOutput
from solprop.physdata import SellmeierGlass
from solprop.processing.crystal_exit import crystal_exit
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController
from solprop.translate.crystal_envelope import moved_grid

LENGTH = 20e-6
FS = 1e-15
FWHM = 37 * FS
LIMITS = (515e-9, (495e-9, 536e-9))


def _grid(kind: str, window: float = 400 * FS) -> TimeGrid:
    if kind == "field":
        return FieldGrid.from_limits(LENGTH, *LIMITS, window)
    return moved_grid(EnvelopeGrid.from_limits(LENGTH, *LIMITS, window))


FIELD, ENVELOPE = _grid("field"), _grid("envelope")
"""A window of 400 fs, the absorber beyond +-200 fs."""

both_kinds = pytest.mark.parametrize(
    "grid", [FIELD, ENVELOPE], ids=["field", "envelope"]
)

SPACE = LineGrid(300e-6, 32)
AIR = SpatialMedium(material=1.0 + 0j)
FACE = Face(AIR, "reflectionless")
BUDGET = 1e-6
"""The launch budget of a beam made here: the product box cuts 6e-8 of it."""


def _constant(index: float) -> SellmeierGlass:
    return SellmeierGlass(
        name="test",
        source="constant",
        wavelength_range=(2e-7, 5e-6),
        citation="a dispersionless index",
        poles=((index**2 - 1.0, 0.0),),
    )


MEDIUM = CrystalMedium.uniaxial(
    ordinary=_constant(1.6),
    extraordinary=_constant(1.5),
    chi2=np.zeros((3, 6)),
    form="d",
    source="no tensor",
    symmetry_tolerance=0.0,
)


def _plane(grid: TimeGrid, *pulses: tuple[float, float], delay: float = 0.0):
    """Pulses of (energy, centre in s), polarised along the ordinary wave, y."""
    planes = [
        FieldPlane.from_pulse(
            SpatialPulse(
                GaussianPulse(wavelength=515e-9, fwhm=FWHM, energy=energy, t0=centre),
                60e-6,
                jones=(0.0, 1.0),
            ),
            grid,
            PlaneGeometry(0.0),
            space=SPACE,
            medium=AIR,
            reference=PlaneReference(delay=delay),
        )
        for energy, centre in pulses
    ]
    samples = np.sum([plane.samples for plane in planes], axis=0)
    return dataclasses.replace(planes[0], samples=samples)


def _build(*planes: FieldPlane, **options: Any) -> Simulation:
    launch = CrystalLaunch.plane(planes[0])
    for plane in planes[1:]:
        launch += CrystalLaunch.plane(plane)
    return _simulation(planes[0].grid, launch, **options)


def _simulation(grid: TimeGrid, launch: CrystalLaunch, **options: Any) -> Simulation:
    return Simulation.from_crystal(
        dataclasses.replace(grid, length=LENGTH),
        SPACE,
        MEDIUM,
        CrystalOrientation.from_wave_normal(0.5, 0.0),
        launch,
        thresholds=THRESHOLDS,
        settings=SimulationSettings(
            backend="numpy_ref",
            controller=PIController(rtol=1e-6, atol=0.0),
            save_planes=[LENGTH],
            dz_init=LENGTH,
            dz_max=LENGTH,
        ),
        mask_warning=None,
        frame=CrystalFrame.branch("ordinary", wavelength=515e-9),
        spatial_absorber=False,
        entrance=FACE,
        **options,
    )


def _transmitted(plane: FieldPlane, simulation: Simulation) -> float:
    output = cast("MemoryOutput", simulation.run(progress="none"))
    return crystal_exit(output, FACE)[0].energy() / plane.energy()


def _beyond(time: float) -> float:
    """The share of a pulse later than `time` after its centre."""
    return 0.5 * math.erfc(2 * math.sqrt(math.log(2)) * time / FWHM)


def _taken(grid: TimeGrid, centre: float) -> tuple[float, float]:
    """Bounds of the share of a pulse in the absorber at the window's end.

    The edge at 200 fs falls between two samples, and the rate beyond it is zero, to
    rounding, over the first twentieth of the taper.
    """
    edge = 200 * FS - centre
    spare = 0.05 * (0.5 * grid.n_t * grid.dt - 200 * FS)
    return _beyond(edge + spare + grid.dt), _beyond(edge - grid.dt)


def _share(refused) -> float:
    found = re.search(r"([\d.e+-]+) of its energy", str(refused.value))
    assert found is not None
    return float(found[1])


@both_kinds
def test_a_pulse_at_the_window_s_end_is_refused(grid):
    # Centred 30 fs inside the end of the free window and 30 fs beyond it.
    for centre in (170 * FS, -170 * FS, 230 * FS):
        with pytest.raises(TranslationError, match="temporal absorber") as refused:
            _build(_plane(grid, (1e-6, centre)))
        least, most = _taken(grid, abs(centre))
        assert least <= _share(refused) <= most


@both_kinds
def test_a_pulse_in_the_window_keeps_its_energy(grid):
    for pulses in (
        [(1e-6, 0.0)],
        [(1e-6, 100 * FS)],
        # A pedestal of 1e-4 of the energy that reaches the end in part.
        [(1e-6, 0.0), (1e-10, 200 * FS)],
    ):
        plane = _plane(grid, *pulses)
        # What the absorber may take is at most what the rule admits in it. A field
        # grid's monitor warns of less, 1e-6.
        monitor = {"boundary_check": None} if grid.kind == "field" else {}
        simulation = _build(plane, **monitor)
        assert _transmitted(plane, simulation) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize(("satellite", "admitted"), [(3e-4, False), (3e-5, True)])
def test_a_faint_satellite_is_held_to_the_budget(satellite, admitted):
    plane = _plane(ENVELOPE, (1e-6, 0.0), (satellite * 1e-6, 235 * FS))
    if admitted:
        _build(plane)
        return
    with pytest.raises(TranslationError, match="a wider time window") as refused:
        _build(plane)
    # The pulse is centred: moving it cannot help, and is not offered.
    assert "delay=" not in str(refused.value)


@both_kinds
def test_both_ways_out_work(grid):
    late = _plane(grid, (1e-6, 200 * FS), delay=1e-12)
    with pytest.raises(TranslationError) as refused:
        _build(late)
    found = re.search(r"plane\.reference\.delay \+ (\S+),", str(refused.value))
    assert found is not None
    # The centre of what the window holds of the pulse.
    assert float(found[1]) == pytest.approx(200 * FS, abs=1 * FS)
    moved, _ = regrid(
        late, late.grid, delay=late.reference.delay + float(found[1]), truncate=True
    )
    wider, _ = regrid(late, _grid(grid.kind, 800 * FS), truncate=True)
    for plane in (moved, wider):
        # Below the share the rule admits.
        assert _transmitted(plane, _build(plane)) == pytest.approx(1.0, abs=1e-4)


def _beam(centre: float) -> SpatialPulse:
    pulse = GaussianPulse(wavelength=515e-9, fwhm=FWHM, energy=1e-6, t0=centre)
    return SpatialPulse(pulse, 60e-6)


def _second(kind: str, grid: TimeGrid) -> CrystalLaunch:
    """A pulse 120 fs before the window's centre, polarised as the planes are."""
    beam = _beam(-120 * FS)
    if kind == "plane":
        return CrystalLaunch.plane(_plane(grid, (1e-6, -120 * FS)))
    if kind == "outside":
        return CrystalLaunch.external(beam, angle=(0.0, 0.0), polarisation=(0.0, 1.0))
    if kind == "inside":
        return CrystalLaunch.ordinary(beam)
    made = _simulation(grid, CrystalLaunch.ordinary(beam), launch_budget=BUDGET).crystal
    assert made is not None
    return CrystalLaunch.sampled(
        branches=made.launch_state.state, convention="internal", gauge=GAUGE_RULE
    )


@pytest.mark.parametrize("kind", ["plane", "outside", "inside", "sampled"])
@pytest.mark.parametrize("first", [True, False], ids=["late first", "late last"])
@both_kinds
def test_beside_another_member_only_the_wider_window_is_offered(grid, kind, first):
    # Moving the origin would leave a beam or samples behind, and carry the other
    # plane into the absorber at the window's start.
    def launch(late: FieldPlane, other: CrystalLaunch) -> CrystalLaunch:
        one = CrystalLaunch.plane(late)
        return one + other if first else other + one

    late, other = _plane(grid, (1e-6, 170 * FS)), _second(kind, grid)
    with pytest.raises(TranslationError, match="temporal absorber") as refused:
        _simulation(grid, launch(late, other), launch_budget=BUDGET)
    said = str(refused.value)
    assert "regrid(plane, grid, truncate=True)" in said
    assert "delay=" not in said and "every other member" in said
    wide = _grid(grid.kind, 800 * FS)
    if kind == "plane":
        plane = other.members[0].plane
        assert plane is not None
        moved = CrystalLaunch.plane(regrid(plane.plane, wide, truncate=True)[0])
    else:
        moved = _second(kind, wide)
    advised = launch(regrid(late, wide, truncate=True)[0], moved)
    direct = launch(_plane(wide, (1e-6, 170 * FS)), _second(kind, wide))

    def exit_of(one: CrystalLaunch) -> FieldPlane:
        run = _simulation(wide, one, launch_budget=BUDGET).run(progress="none")
        return crystal_exit(cast("MemoryOutput", run), FACE)[0]

    ours, expected = exit_of(advised), exit_of(direct)
    # The part of the late pulse past the first window's end, below 1e-8 of its energy.
    scale = np.linalg.norm(expected.samples)
    assert np.linalg.norm(ours.samples - expected.samples) < 1e-4 * scale
    # Apart, the two carry the sum of their energies; coinciding, up to twice it.
    apart = CrystalLaunch.plane(_plane(wide, (1e-6, 170 * FS))), _second(kind, wide)
    alone = sum(exit_of(one).energy() for one in apart)
    assert ours.energy() == pytest.approx(alone, rel=1e-6)


def test_a_later_plane_is_judged_where_it_arrives():
    # 60 fs of delay carry a pulse at 100 fs to 160 fs; the first plane stays clear.
    first = _plane(ENVELOPE, (1e-6, 0.0))
    _build(first, _plane(ENVELOPE, (1e-6, 60 * FS), delay=60 * FS))
    # 3 % of a plane lies in the absorber already. Moved within the window it is no
    # fault of the move, but the absorber takes it all the same.
    second = _plane(ENVELOPE, (0.97e-6, 0.0), (0.03e-6, 225 * FS), delay=-2 * FS)
    with pytest.raises(TranslationError, match="temporal absorber") as refused:
        _build(first, second)
    least, most = _taken(ENVELOPE, 223 * FS)
    assert 0.03 * least <= _share(refused) <= 0.03 * most


def test_a_run_without_the_absorber_takes_the_plane():
    late = _plane(FIELD, (1e-6, 200 * FS))
    simulation = _build(late, absorber=False, boundary_check=None)
    assert _transmitted(late, simulation) == pytest.approx(1.0, abs=1e-6)  # one step
    bare = absorber(FIELD, temporal=False)
    held = _build(late, absorber=bare, boundary_check=None)
    # Settings assigned later are judged as those given.
    with pytest.raises(TranslationError, match="temporal absorber"):
        held.settings = dataclasses.replace(held.settings, absorber=absorber(FIELD))
    assert held.settings.absorber is bare


def test_the_run_s_own_input_is_replaced_by_the_same_rule():
    parent = _build(_plane(ENVELOPE, (1e-6, 0.0)))
    with pytest.raises(TranslationError, match="temporal absorber"):
        parent.with_input(CrystalLaunch.plane(_plane(ENVELOPE, (1e-6, 200 * FS))))
