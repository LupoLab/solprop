# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Whole chains from a crystal: through faces, a plate and a gap into the next run.

SEP 62 section 7: V25, two crystals with a waveplate face to face between them, V13, a
crystal's light focused into a capillary, and V30's radial beam in a crystal. Each part
has its own tests; these are of the parts together, and their references are closed
forms and quadratures written out here. Runs are on the reference backend, ten steps or
fewer.
"""

import functools
import math
from typing import Any, cast

import numpy as np
import pytest
from optmat.solid.models.registry import default_model
from scipy.integrate import quad
from scipy.special import j0, jn_zeros

from crystal_route_cases import THRESHOLDS
from solprop.constants import C
from solprop.coupling import (
    CouplingModel,
    FieldPlane,
    FreeSpace,
    LinearPlate,
    PlaneGeometry,
    ThinLens,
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
from solprop.crystal.face import Face, FaceModel
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import CouplingError
from solprop.grid import FieldGrid, FreeGrid, RadialGrid
from solprop.output import MemoryOutput
from solprop.physdata import OptmatGlass, magnesium_fluoride
from solprop.processing.crystal_exit import crystal_exit
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController
from solprop.stepper.schedule import FixedSchedule

AIR = SpatialMedium(material=1.0 + 0j)
ARGON = SpatialMedium("Ar", 3.0)
BBO_O, BBO_E = (
    OptmatGlass.from_model(default_model("BBO", axis=axis)) for axis in ("o", "e")
)
MGF2_O, MGF2_E = (magnesium_fluoride(axis=axis) for axis in ("o", "e"))


def _crystal(ordinary, extraordinary, d: np.ndarray | None = None) -> CrystalMedium:
    return CrystalMedium.uniaxial(
        ordinary=ordinary,
        extraordinary=extraordinary,
        chi2=np.zeros((3, 6)) if d is None else d,
        form="d",
        source="a test value",
        symmetry_tolerance=1e-12,
    )


def _index(model, omega: np.ndarray) -> np.ndarray:
    return np.real(model.index(omega))


def _fixed(length: float, steps: int) -> SimulationSettings:
    """Equal steps over a crystal, whose last plane is saved."""
    step = length / steps
    return SimulationSettings(
        backend="numpy_ref",
        controller=PIController(rtol=1e-6, atol=0.0),
        schedule=FixedSchedule.uniform(0.0, length, step),
        save_planes=[length],
        dz_init=step,
        dz_max=step,
    )


def _run(simulation: Simulation) -> MemoryOutput:
    return cast("MemoryOutput", simulation.run(progress="none"))


def _spec(simulation: Simulation) -> Any:
    assert simulation.crystal is not None
    return simulation.crystal


# --- V25: two crystals and a plate between them ---------------------------------------

LENGTH = 100e-6
"""Each crystal's length, m."""

WINDOW = FieldGrid.from_limits(LENGTH, 800e-9, (600e-9, 2.15e-6), 300e-15)
SPACE = FreeGrid(1.5e-3, 32, 1.5e-3, 32)
"""Three waists of the pump to each side."""

FIRST, SECOND = math.radians(20.6), math.radians(29.0)
"""The optic axis from the beam: near type I matching of 800 nm to 1300 and 2080 nm,
and another cut."""

BANDS = {
    "pump": (0.70e-6, 0.95e-6),
    "signal": (1.15e-6, 1.55e-6),
    "idler": (1.75e-6, 2.60e-6),
}
"""Wavelength limits, m: the pump extraordinary along x, the others ordinary."""


def _bbo() -> CrystalMedium:
    """BBO with d22 = -2.2 pm/V, in class 3m (a test value)."""
    d = np.zeros((3, 6))
    d[0, 5], d[1, 0], d[1, 1] = 2.2e-12, 2.2e-12, -2.2e-12
    return _crystal(BBO_O, BBO_E, d)


def _amplifier(
    launch: CrystalLaunch, theta: float, entrance: Face | None
) -> Simulation:
    return Simulation.from_crystal(
        WINDOW,
        SPACE,
        _bbo(),
        CrystalOrientation.from_wave_normal(theta, math.pi / 2),
        launch,
        thresholds=THRESHOLDS,
        settings=_fixed(LENGTH, 10),
        mask_warning=None,
        frame=CrystalFrame.branch("extraordinary", wavelength=800e-9),
        absorber=False,
        spatial_absorber=False,
        launch_budget=1e-6,
        entrance=entrance,
    )


def _beam(wavelength: float, energy: float) -> SpatialPulse:
    pulse = GaussianPulse(wavelength=wavelength, fwhm=60e-15, energy=energy)
    return SpatialPulse(pulse, 0.5e-3)


@functools.cache
def _first_crystal() -> MemoryOutput:
    """A pump of 50 GW/cm^2 and a seed, launched inside."""
    launch = CrystalLaunch.extraordinary(_beam(800e-9, 12e-6))
    launch += CrystalLaunch.ordinary(_beam(1300e-9, 0.1e-6))
    return _run(_amplifier(launch, FIRST, None))


def _transmission(omega: np.ndarray, band: str) -> np.ndarray:
    """Four bare faces at normal incidence, each ``4 n / (1 + n)^2``.

    The extraordinary index of a wave normal at theta from the optic axis is
    ``n^-2 = cos^2 / n_o^2 + sin^2 / n_e^2``; the plate's axis is along the pump's
    polarisation.
    """
    ordinary = _index(BBO_O, omega)
    if band == "pump":
        principal = _index(BBO_E, omega)
        cuts = [
            1 / np.hypot(math.cos(theta) / ordinary, math.sin(theta) / principal)
            for theta in (FIRST, SECOND)
        ]
        plate = _index(MGF2_E, omega)
    else:
        cuts, plate = [ordinary, ordinary], _index(MGF2_O, omega)
    faces = (cuts[0], plate, plate, cuts[1])
    return np.prod([4 * index / (1 + index) ** 2 for index in faces], axis=0)


@pytest.mark.medium
@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
def test_two_crystals_with_a_plate_between_them(model: FaceModel):
    # V25 in small. The plate stands face to face with both crystals.
    face = Face(AIR, model)
    leaving, out = crystal_exit(_first_crystal(), face)
    plate = LinearPlate(
        _crystal(MGF2_O, MGF2_E),
        0.5e-3,
        outside=AIR,
        face=model,
        orientation=CrystalOrientation.from_wave_normal(math.pi / 2, 0.0),
        reference="x",
    )
    arriving, crossed = transport(leaving, [plate])
    stand_in = CrystalLaunch.extraordinary(_beam(800e-9, 1e-6))
    parent = _amplifier(stand_in, SECOND, face)
    second = parent.with_input(couple(arriving, parent.input_port(), model="crystal"))
    (entered,) = _spec(second).launch_state.members

    # Every account hands its energy to the next one: sums over the grid, to rounding.
    inside = float(np.sum(out.inside))
    left = float(np.sum(out.transmitted))
    lost = float(np.sum(out.reflected) + np.sum(out.totally_reflected))
    assert left + lost == pytest.approx(inside, rel=1e-12)
    assert crossed.energy_in == pytest.approx(left, rel=1e-12)
    explained = crossed.energy_in - crossed.specified_loss - crossed.removed
    assert crossed.energy_out == pytest.approx(explained, rel=1e-12)
    assert entered.given == pytest.approx(crossed.energy_out, rel=1e-12)
    launched = float(np.sum(entered.launched))
    assert launched + entered.reflected + entered.cut == pytest.approx(
        entered.given, rel=1e-12
    )

    # What enters the second crystal of what was in the first, for each band. The
    # beams' angles change a face's transmittance by (1 / k w)^2, 4e-7 for the idler.
    omega = np.asarray(WINDOW.omega)
    after = np.sum(entered.launched, axis=0)
    wavelength = 2 * math.pi * C / np.where(omega > 0, omega, np.inf)
    for band, (low, high) in BANDS.items():
        some = (wavelength > low) & (wavelength < high)
        part = float(np.sum(out.inside[some]))
        assert part > 1e-6 * inside  # each band holds light, the idler's made here
        expected = (
            float(out.inside[some] @ _transmission(omega[some], band)) / part
            if model == "fresnel"
            else 1.0
        )
        assert np.sum(after[some]) / part == pytest.approx(expected, rel=1e-5)

    # The second run starts there and ends with the time origin carried through all.
    final = _run(second)
    behind, report = crystal_exit(final, face)
    # A parametric process keeps the energy, to the error of ten steps.
    assert np.sum(report.inside) == pytest.approx(launched, rel=1e-6)
    record = cast("Any", final.metadata).crystal
    carried = arriving.reference.delay + float(record["beta1"]) * LENGTH
    assert behind.reference.delay == pytest.approx(carried, rel=1e-12)
    assert behind.geometry.origin[2] == pytest.approx(2 * LENGTH + 0.5e-3, rel=1e-12)


# --- V30: a radial beam into a crystal ------------------------------------------------


@pytest.mark.medium
@pytest.mark.parametrize("jones", [(1.0,), (0.6, 0.8j)], ids=["scalar", "elliptical"])
def test_a_radial_beam_enters_a_crystal_through_a_cartesian_grid(jones):
    # The crystal is cut off its principal planes, so a wrong azimuth shows.
    grid = FieldGrid.from_limits(100e-6, 800e-9, (500e-9, 1.6e-6), 150e-15)
    square = FreeGrid(240e-6, 24, 240e-6, 24)
    pulse = GaussianPulse(wavelength=800e-9, fwhm=40e-15, energy=1e-6)

    def plane(space) -> FieldPlane:
        beam = SpatialPulse(pulse, 50e-6, jones=jones)
        return FieldPlane.from_pulse(
            beam, grid, PlaneGeometry(0.0), space=space, medium=AIR
        )

    def launch(given: FieldPlane) -> Any:
        simulation = Simulation.from_crystal(
            grid,
            square,
            _crystal(BBO_O, BBO_E),
            CrystalOrientation.from_wave_normal(math.radians(40.0), math.radians(30.0)),
            CrystalLaunch.plane(given),
            thresholds=THRESHOLDS,
            settings=_fixed(100e-6, 2),
            mask_warning=None,
            frame=CrystalFrame.branch("slow", wavelength=800e-9),
            absorber=False,
            spatial_absorber=False,
            launch_budget=1e-3,
            entrance=Face(AIR, "fresnel"),
        )
        return _spec(simulation).launch_state

    moved, report = to_cartesian(plane(RadialGrid(400e-6, 96)), square)
    given, reference = launch(moved), launch(plane(square))
    # The beam sampled on nodes 20 um apart folds its spectrum beyond the band's edge,
    # exp(-(pi w / 2 dx)^2) = 2e-7 of the peak; the conversion leaves that out.
    departure = np.linalg.norm(given.state - reference.state)
    assert departure < 1e-6 * np.linalg.norm(reference.state)
    assert given.members[0].given == pytest.approx(report.energy_in, rel=1e-6)


# --- V13: a crystal into a capillary --------------------------------------------------

CORE = 75e-6
"""The capillary's radius, m."""


def _through_a_crystal(turned: bool) -> tuple[FieldPlane, Any]:
    """An ordinary beam of 50 um waist behind 50 um of BBO without a tensor, in argon.

    Its polarisation is along y, or along x where the crystal is `turned` by 90 degrees
    about the beam.
    """
    orientation = CrystalOrientation.from_wave_normal(math.radians(29.2), 0.0)
    if turned:
        quarter = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        orientation = CrystalOrientation(quarter @ np.asarray(orientation.rotation))
    pulse = GaussianPulse(wavelength=800e-9, fwhm=40e-15, energy=1e-6)
    simulation = Simulation.from_crystal(
        FieldGrid.from_limits(50e-6, 800e-9, (600e-9, 1.1e-6), 200e-15),
        FreeGrid(150e-6, 32, 150e-6, 32),
        _crystal(BBO_O, BBO_E),
        orientation,
        CrystalLaunch.ordinary(SpatialPulse(pulse, 50e-6)),
        thresholds=THRESHOLDS,
        settings=_fixed(50e-6, 2),  # a linear run is exact at any step
        mask_warning=None,
        frame=CrystalFrame.branch("ordinary", wavelength=800e-9),
        absorber=False,
        spatial_absorber=False,
        launch_budget=1e-3,
    )
    return crystal_exit(_run(simulation), Face(ARGON, "reflectionless"))


def _captured(omega: float, focal: float, gap: float) -> float:
    """The share of the beam behind the crystal, a lens and a gap that is in HE11.

    The paraxial beam ``exp(-i k r^2 / 2 q)`` of the ABCD law, on the capillary's
    ``J0``: a flat face divides ``q`` by the ratio of the indices.
    """
    k0, at = omega / C, np.array([omega])
    gas, crystal = float(_index(ARGON, at)[0]), float(_index(BBO_O, at)[0])
    q = (50e-6 + 1j * crystal * k0 * 50e-6**2 / 2) * gas / crystal
    q = 1 / (1 / q - 1 / focal) + gap
    root = float(jn_zeros(0, 1)[0])

    # In units of the core radius, whose square cancels.
    def overlap(s: float) -> complex:
        beam = np.exp(-1j * gas * k0 * CORE**2 * s * s / (2 * q))
        return complex(beam * j0(root * s) * s)

    def power(s: float) -> float:
        return abs(np.exp(-1j * gas * k0 * CORE**2 * s * s / (2 * q))) ** 2 * s

    real, imaginary = (
        quad(lambda s, part=part: part(overlap(s)), 0, 1, epsabs=0.0, epsrel=1e-11)[0]
        for part in (np.real, np.imag)
    )
    mode = quad(lambda s: j0(root * s) ** 2 * s, 0, 1, epsabs=0.0)[0]
    return (real**2 + imaginary**2) / (mode * quad(power, 0, 20, epsabs=0.0)[0])


@pytest.mark.medium
def test_a_crystal_s_light_is_focused_into_a_capillary():
    # The lens that takes the waist of 50 um to half the core's radius, 37.5 um, where a
    # Gaussian beam couples 0.907 of its energy into HE11, and the distance to there.
    index = float(_index(ARGON, np.array([2 * math.pi * C / 800e-9]))[0])
    rayleigh = math.pi * 50e-6**2 * index / 800e-9
    focal = rayleigh / math.sqrt((50e-6 / 37.5e-6) ** 2 - 1)
    gap = focal / (1 + (focal / rayleigh) ** 2)
    assert (focal, gap) == pytest.approx((11.14e-3, 4.874e-3), rel=1e-3)
    path = [ThinLens(focal, model_error=0.05), FreeSpace(gap, ARGON)]
    port = Simulation.from_capillary(
        CORE,
        1e-3,
        "Ar",
        3.0,
        wavelength=800e-9,
        wavelength_limits=(700e-9, 920e-9),
        trange=400e-15,
        fwhm=40e-15,
        energy=1e-6,
        modes=1,
        n_save=2,
        noise=None,
        envelope=True,
        plasma=False,
        backend="numpy_ref",
    ).input_port()
    model = CouplingModel("scalar_paraxial", model_error=0.05)

    def onto_the_port(plane: FieldPlane) -> FieldPlane:
        return regrid(plane, port.grid, truncate=True, crop_band=True)[0]

    leaving, _ = _through_a_crystal(turned=True)
    along, _ = transport(leaving, path)
    assert along.geometry.origin == pytest.approx((0.0, 0.0, 50e-6 + gap), rel=1e-12)
    # The path's end is the capillary's entrance only once it is said to be.
    with pytest.raises(CouplingError, match=r"geometry=port\.geometry"):
        couple(onto_the_port(along), port, model=model)
    arriving, _ = transport(leaving, path, geometry=port.geometry)
    report = couple(onto_the_port(arriving), port, model=model).report
    incident, omega = np.asarray(report.incident), np.asarray(port.grid.omega)
    # What the bins left out hold, 1e-7 of the energy, is far below the tolerance.
    lit = incident > 1e-6 * np.max(incident)
    shares = np.array([_captured(one, focal, gap) for one in omega[lit]])
    expected = float(shares @ incident[lit] / np.sum(incident[lit]))
    assert expected == pytest.approx(0.907004, abs=1e-6)  # its last digit
    captured = report.captured_energy
    assert captured is not None
    # The nodes 9.4 um apart at the focus, and the paraxial lens and beam.
    assert captured / report.incident_energy == pytest.approx(expected, rel=1e-4)

    # Along y the capillary's x-polarised mode takes none of it, and the report says so.
    crossed, _ = transport(
        _through_a_crystal(turned=False)[0], path, geometry=port.geometry
    )
    missed = couple(onto_the_port(crossed), port, model=model).report
    assert missed.captured_energy is not None and missed.efficiency is not None
    assert missed.captured_energy < 1e-20 * missed.incident_energy
    assert missed.efficiency < 1e-20
    assert missed.incident_energy == pytest.approx(report.incident_energy, rel=1e-6)
