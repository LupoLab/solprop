# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A linear plate against a crystal run, and in sequence with other elements.

The rows V10, V24 and V26 of SEP 62 section 7 as far as they need more than the plate:
a crystal without a tensor, the plates of a translating-wedge interferometer, and what
the elements behind a plate make of a beam that it displaced. Everything is in the
optics convention, and a displacement is towards positive x.
"""

import functools
import math
import re
import warnings
from typing import Any, Literal

import numpy as np
import pytest

from builders import uniaxial_medium
from crystal_route_cases import THRESHOLDS
from plate_cases import (
    AIR,
    BK7,
    CALCITE,
    CALCITE_E,
    CALCITE_O,
    GLASS,
    MGF2,
    OMEGA,
    along,
    beam_centre,
    crossed,
    free_grid,
    group_index,
    in_face,
    index_at,
    pulsed,
    turned,
    with_samples,
)
from solprop.constants import C
from solprop.coupling import (
    Aperture,
    CouplingModel,
    FieldPlane,
    FreeSpace,
    LinearPlate,
    Mirror,
    PolarisationTransform,
    Recentre,
    ThinLens,
    couple,
    transport,
)
from solprop.crystal import CrystalFrame, CrystalLaunch
from solprop.crystal.face import Face, FaceModel
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import OffAxisWarning
from solprop.grid import FieldGrid, FreeGrid, LineGrid, RadialGrid
from solprop.output import MemoryOutput
from solprop.processing.crystal_exit import crystal_exit
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import FixedSchedule, PIController

Displacement = Literal["origin", "window", "recentre"]

DIAGONAL = (math.sqrt(0.5), math.sqrt(0.5))
"""Light polarised at 45 degrees to x and y."""


def crystal(medium, thickness: float, orientation, **options) -> LinearPlate:
    """A crystal plate in air with reflectionless faces, unless `options` say more."""
    fields = {"outside": AIR, "face": "reflectionless", "orientation": orientation}
    return LinearPlate(medium, thickness, **(fields | options))


def relative(a: np.ndarray, b: np.ndarray) -> float:
    """The norm of a difference over that of the second."""
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# --------------------------------------------------------- V10: against a crystal run

THICKNESS = 100e-6
CUT = along((1.0, 0.0, 1.0))
"""The optic axis at 45 degrees in the x-z plane: the extraordinary beam walks off."""
MEDIUM = uniaxial_medium(1.66, 1.49)


@functools.cache
def _crystal_run(face: FaceModel) -> MemoryOutput:
    """A beam at 45 degrees to both modes through a crystal without a tensor."""
    pulse = GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-9)
    step = THICKNESS / 2
    simulation = Simulation.from_crystal(
        FieldGrid.from_limits(THICKNESS, 800e-9, (600e-9, 1.1e-6), 300e-15),
        # The beam lies well inside the launch's product box: one that reached it would
        # be cut by the launch and not by the plate.
        FreeGrid(80e-6, 32, 80e-6, 32),
        MEDIUM,
        CUT,
        CrystalLaunch.external(
            SpatialPulse(pulse, 25e-6),
            angle=(0.0, 0.0),
            polarisation=(complex(DIAGONAL[0]), complex(DIAGONAL[1])),
        ),
        thresholds=THRESHOLDS,
        settings=SimulationSettings(
            backend="numpy_ref",
            controller=PIController(rtol=1e-6, atol=0.0),
            save_planes=[0.0, THICKNESS],
            schedule=FixedSchedule.uniform(0.0, THICKNESS, step),
            dz_init=step,
            dz_max=step,
        ),
        mask_warning=None,
        frame=CrystalFrame.branch("slow", wavelength=800e-9),
        absorber=False,
        spatial_absorber=False,
        launch_budget=1e-6,
        entrance=Face(AIR, face),
    )
    output = simulation.run(progress="none")
    assert isinstance(output, MemoryOutput)
    return output


def _field_outside(face: FaceModel, plane: int) -> FieldPlane:
    """A saved plane of the crystal run in the air behind it."""
    return crystal_exit(_crystal_run(face), Face(AIR, face), plane)[0]


@pytest.mark.medium
@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
def test_the_plate_is_a_crystal_run_without_chi2(face):
    # The light before the crystal is its plane at 0 read out again: reflectionless
    # faces crossed in and out are the identity.
    before = _field_outside("reflectionless", 0)
    behind = _field_outside(face, -1)
    for reference in ("slow", "fast"):
        plate = crystal(
            MEDIUM,
            THICKNESS,
            CUT,
            face=face,
            reference=reference,
            displacement="window",
        )
        after, _ = transport(before, [plate])
        # No phase is fitted: both planes state their own. Without a tensor the run is
        # exact, whatever its steps, so what is left is the rounding of 1.3e3 rad.
        assert relative(after.absolute(), behind.absolute()) < 1e-11
        assert after.geometry.origin == pytest.approx(behind.geometry.origin, abs=1e-15)
        assert after.energy() == pytest.approx(behind.energy(), rel=1e-12)


@pytest.mark.medium
def test_a_walk_off_in_a_crystal_run_warns_at_a_lens():
    # The extraordinary half of the light has walked off, and the run is not a part of
    # the transport: the plane brought the offset.
    behind = _field_outside("reflectionless", -1)
    lens = ThinLens(0.1, model_error=0.5)
    with pytest.warns(OffAxisWarning, match="walk-off in a preceding crystal run"):
        transport(behind, [lens])
    # tan(rho) = (n_o^2 - n_e^2) / (n_o^2 + n_e^2) at 45 degrees, for half the energy.
    tangent = (1.66**2 - 1.49**2) / (1.66**2 + 1.49**2)
    # The share of the energy, which a beam's angles change by their square.
    assert beam_centre(behind)[0] == pytest.approx(-THICKNESS * tangent / 2, rel=1e-3)
    centred, _ = transport(behind, [Recentre(), lens])
    assert centred.geometry.held == (0.0, 0.0)


# ------------------------------------------------- V24: a translating-wedge device


def _phase_and_delay(
    start: FieldPlane, out: FieldPlane, columns: np.ndarray
) -> np.ndarray:
    """The phase at the carrier and the group delay, s, of the x and the y replica.

    Each replica is read by its overlap with the x light that entered, over the columns
    with the weights `columns`. The fit is of the stored samples, since the plane's
    whole delay is many windows long, and the reference is added to it. Shape (x and y,
    phase and delay).
    """
    entered = np.asarray(start.samples)[:, 0]
    overlap = np.einsum(
        "c,cpw,cw->pw", columns, np.asarray(out.samples), np.conj(entered)
    )
    strength = columns @ np.abs(entered) ** 2
    omega = np.asarray(start.grid.omega)
    order = np.argsort(omega)
    lit = order[strength[order] > 1e-4 * np.max(strength)]
    detuning = (omega[lit] - OMEGA) / 1e13
    fits = [
        np.polynomial.polynomial.polyfit(
            detuning, np.unwrap(np.angle(one[lit])), 6, w=np.sqrt(strength[lit])
        )
        for one in overlap
    ]
    known = out.reference
    carrier = known.phase + OMEGA * known.delay
    return np.array([(fit[0] + carrier, fit[1] / 1e13 + known.delay) for fit in fits])


@pytest.mark.parametrize(
    "space", [FreeGrid(600e-6, 24, 600e-6, 24), RadialGrid(600e-6, 48)]
)
def test_the_translating_wedge_interferometer(space):
    # Plate A (axis along y), B (axis along x, scanned) and C (axis along the beam,
    # thinner as B grows). Everything is for the y replica relative to the x one.
    ordinary, extraordinary = MGF2.permittivity[0], MGF2.permittivity[2]
    n_o, n_e = index_at(ordinary), index_at(extraordinary)
    g_o, g_e = group_index(ordinary), group_index(extraordinary)
    d_a, total = 2e-3, 4e-3
    scan = np.linspace(1.5e-3, 2.5e-3, 5)
    start = pulsed(space, waist=150e-6, jones=DIAGONAL, trange=600e-15)
    everywhere = np.asarray(space.spectral_weights)
    centre = np.where(np.arange(everywhere.size) == 0, 1.0, 0.0)
    readings, errors = [], []
    for d_b in scan:
        device = [
            crystal(MGF2, d_a, in_face(math.pi / 2), reference="y"),
            crystal(MGF2, d_b, in_face(0.0), reference="y"),
            crystal(MGF2, total - d_b, along((0.0, 0.0, 1.0)), reference="y"),
        ]
        out, report = transport(start, device)
        readings.append(
            [_phase_and_delay(start, out, some) for some in (centre, everywhere)]
        )
        known = [one.diagnostics for one in report.elements]
        errors.append(sum(one.get("radial_error_estimate", 0.0) for one in known))
    # (scan, centre or beam, phase or delay), of y less x; and y's own arrival.
    moved = np.array(readings)[:, :, 1] - np.array(readings)[:, :, 0]
    arrival = np.array(readings)[:, 0, 1, 1]
    phase, delay = moved[:, 0].T
    expected = (d_a - scan) * (g_e - g_o) / C
    # 1e-6 of the largest, 20 fs; the first ring of a radial plane lies 1e-3 rad off
    # the axis, and reads 3e-10.
    np.testing.assert_allclose(delay, expected, rtol=0, atol=1e-6 * expected[0])
    known = OMEGA / C * (d_a - scan) * (n_e - n_o)
    off = np.angle(np.exp(1j * (phase - known)))
    slope = np.polyfit(scan, known + off - OMEGA * delay, 1)[0]
    assert slope == pytest.approx(-OMEGA * ((g_o - n_o) - (g_e - n_e)) / C, rel=1e-6)
    if isinstance(space, FreeGrid):
        # y is held: 1e-9 of its 43 ps, 40 as in 1e6, whatever the scan does to x.
        assert arrival[0] == pytest.approx((d_a * g_e + total * g_o) / C, rel=1e-9)
        assert np.ptp(arrival) < 1e-9 * arrival[0]
        return
    # The whole beam on rings, within the error that the plates report.
    across = np.angle(np.exp(1j * (moved[:, 1, 0] - known)))
    assert 1e-6 < max(errors) < 1e-3
    assert np.all(np.abs(across) < errors)


def test_a_polariser_behind_the_interferometer_shows_its_fringes():
    # Crossed plates of 2 and 1.5 mm: at the centre a polariser at 45 degrees passes
    # cos^2 of half the phase between the replicas, at each frequency.
    start = pulsed(LineGrid(600e-6, 48), waist=150e-6, jones=DIAGONAL, trange=600e-15)
    polariser = PolarisationTransform(np.full((2, 2), 0.5))
    first = crystal(MGF2, 2e-3, in_face(math.pi / 2))
    second = crystal(MGF2, 1.5e-3, in_face(0.0))
    out, _ = transport(start, [first, second, polariser])
    omega = np.asarray(start.grid.omega)
    entered = np.sum(np.abs(start.samples[0]) ** 2, axis=0)
    lit = entered > 1e-6 * np.max(entered)
    slow, fast = (np.real(MGF2.permittivity[axis].index(omega[lit])) for axis in (2, 0))
    half = omega[lit] / C * 0.5e-3 * (slow - fast) / 2
    passed = np.sum(np.abs(out.samples[0][:, lit]) ** 2, axis=0) / entered[lit]
    # Rounding of phases of 2e4 rad.
    np.testing.assert_allclose(passed, np.cos(half) ** 2, rtol=0, atol=1e-10)
    assert np.ptp(passed) > 0.5


def test_a_held_pump_stays_through_two_plates():
    # Light along x is the slow mode of the first plate and the fast one of the second.
    start = pulsed(
        FreeGrid(200e-6, 8, 200e-6, 8), waist=60e-6, jones=DIAGONAL, trange=1e-12
    )
    centre = np.eye(1, 64)[0]
    split = 0.5e-3 * (group_index(CALCITE_E) - group_index(CALCITE_O)) / C
    late = {}
    for reference in ("x", "slow"):
        plates = [
            crystal(MGF2, 1e-3, in_face(0.0), reference=reference),
            crystal(CALCITE, 0.5e-3, in_face(0.0), reference=reference),
        ]
        out, report = transport(start, plates)
        # In the window: the delays removed are in the plane's reference.
        read = _phase_and_delay(start, out, centre)[:, 1] - out.reference.delay
        late[reference] = read[0]
        branches = [one.diagnostics["reference_branch"] for one in report.elements]
        assert branches == ([0.0, 1.0] if reference == "x" else [0.0, 0.0])
    # The fit of the phase's slope, to 1e-3 fs; the second moves it by -303 fs.
    assert abs(late["x"]) < 1e-18
    assert late["slow"] == pytest.approx(split, abs=1e-18)
    assert split < -300e-15


# ------------------------------------------------- V26: a displaced beam in sequence

SPACE = FreeGrid(800e-6, 64, 600e-6, 32)
LINE = LineGrid(800e-6, 64)
FOLD = Mirror(1.0, -1.0, (0, 0, 1), (1, 0, 0), (0, 1, 0))
LENS = ThinLens(0.1, model_error=0.5)
QUIET: dict[str, Any] = {"model_error": 0.9, "warn_offset": False}


def tilted(displacement: Displacement, **options) -> LinearPlate:
    """1 mm of BK7 at 0.5 rad, which moves a beam by 185.76 um towards +x."""
    fields: dict[str, Any] = {"tilt": ("y", 0.5), "displacement": displacement}
    return crystal(GLASS, 1e-3, None, **(fields | options))


def ray() -> float:
    """The displacement of the plate `tilted`, m, by ray optics."""
    inside = math.asin(math.sin(0.5) / index_at(BK7))
    return 1e-3 * math.sin(0.5 - inside) / math.cos(inside)


def off_axis(plane: FieldPlane, elements) -> list[str]:
    """The texts of a transport's warnings, all of them off-axis ones."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        transport(plane, elements)
    assert all(one.category is OffAxisWarning for one in caught)
    return [str(one.message) for one in caught]


@pytest.mark.parametrize(
    "space",
    [
        pytest.param(FreeGrid(800e-6, 96, 800e-6, 96), marks=pytest.mark.medium),
        LineGrid(800e-6, 96),
    ],
)
def test_the_storages_agree_through_a_sequence(space):
    # The fold images the shift to -x, where the aperture is. Its edge is Gaussian,
    # which the grid holds to rounding wherever the nodes lie.
    edge = {"edge": 2, "kind": "supergauss", "centre": (-ray(), 0.0)}
    if isinstance(space, LineGrid):
        stop = Aperture(0.0, shape="slit", extent=300e-6, **edge, **QUIET)
        lens = ThinLens(0.1, axis="x", **QUIET)
    else:
        stop = Aperture(150e-6, **edge, **QUIET)
        lens = ThinLens(0.1, **QUIET)
    start = pulsed(space, waist=100e-6, jones=(1.0, 0.5j))
    ends = []
    for displacement in ("origin", "window"):
        sequence = [tilted(displacement), FOLD, FreeSpace(5e-3, AIR), lens, stop]
        out, _ = transport(start, sequence)
        assert (out.geometry.held[0] < -1e-4) == (displacement == "origin")
        ends.append(transport(out, [Recentre()])[0])
    held, window = ends
    # Rounding; the lens steers the beam by 1.9 mrad in both.
    assert relative(held.samples, window.samples) < 1e-12
    assert held.reference == window.reference
    assert held.geometry.oriented_as(window.geometry)


@pytest.mark.parametrize("alpha", [0.0, 0.5])
def test_a_plate_in_a_gap_leaves_the_plane_where_the_gap_ends(alpha):
    # The legs hold the outside medium alone: they and d cos(alpha) make the gap.
    gap, advance = 20e-3, 1e-3 * math.cos(alpha)
    plate = tilted("origin", tilt=("y", alpha) if alpha else None)
    first = FreeSpace(5e-3, AIR)
    rest = FreeSpace(gap - advance - 5e-3, AIR)
    start = pulsed(LINE, waist=100e-6)
    out, _ = transport(start, [first, plate, rest])
    # Rounding of a sum of lengths.
    assert out.geometry.z == pytest.approx(gap, abs=1e-15)
    assert out.geometry.origin == pytest.approx((0.0, 0.0, gap), abs=1e-15)
    # And the light: the beam arrives after the gap less the plate's advance in air,
    # and the plate's delay, which its report gives.
    between, report = transport(start, [plate])
    delay = report.elements[0].diagnostics["delay_removed"]
    assert between.geometry.z == pytest.approx(advance, abs=1e-15)
    assert out.reference.delay == pytest.approx(delay + (gap - advance) / C, rel=1e-12)


@pytest.mark.parametrize("space", [SPACE, LINE])
@pytest.mark.parametrize("displacement", ["origin", "window"])
def test_the_offset_warning_names_the_plate(displacement, space):
    lens = LENS if space is SPACE else ThinLens(0.1, model_error=0.5, axis="x")
    (message,) = off_axis(pulsed(space, waist=100e-6), [tilted(displacement), lens])
    # The radius is that of a 100 um waist, on x alone for a line.
    radius = 100.0 / math.sqrt(2 if space is SPACE else 4)
    said = re.search(r"\((\S+) of its rms radius, (\S+) µm\)", message)
    assert said is not None
    # Printed digits; the beam has spread by 2e-4 in the plate.
    assert float(said[2]) == pytest.approx(radius, rel=1e-3)
    assert float(said[1]) == pytest.approx(1e6 * ray() / radius, abs=0.01)
    assert (
        "(element 1) is centred on the optical axis, but LinearPlate(BK7, d=0.001 m, "
        "tilt=0.5 rad about (0, 1), reflectionless, reference=slow) (element 0) "
        "displaced the beam by +185.8 µm in x (" in message
    )
    assert "the lens will steer it by -1.858 mrad in x" in message
    assert "add Recentre() before the lens or use LinearPlate(..., " in message
    assert 'displacement="recentre")' in message
    assert "centre=(0.0001858, 0) m" in message


def test_the_offset_remedies_clear_the_warning():
    start = pulsed(LINE, waist=100e-6)

    def lens(**options) -> ThinLens:
        """A lens on the line."""
        return ThinLens(0.1, 0.5, axis="x", **options)

    for displacement in ("origin", "window"):
        plate = tilted(displacement)
        (message,) = off_axis(start, [plate, lens()])
        for remedy, sequence in {
            "add Recentre() before the lens": [plate, Recentre(), lens()],
            'LinearPlate(..., displacement="recentre")': [tilted("recentre"), lens()],
            "centre=(0.0001858, 0) m": [
                plate,
                lens(centre=(0.0001858, 0)),
            ],
            "warn_offset=False": [plate, lens(warn_offset=False)],
        }.items():
            assert remedy in message
            assert off_axis(start, sequence) == []


def test_the_ledger_forgets_after_recentre():
    # Behind Recentre() the first plate is no longer a cause; the second one is.
    start = pulsed(SPACE, waist=100e-6)
    plate, back = tilted("origin"), tilted("origin", tilt=("x", 0.5))
    (message,) = off_axis(start, [plate, Recentre(), back, LENS])
    assert "tilt=0.5 rad about (1, 0), reflectionless, reference=slow) (element 2)" in (
        message
    )
    assert "(element 0)" not in message
    assert "displaced the beam by -185.8 µm in y (" in message
    # Without it both are, with their sum.
    (message,) = off_axis(start, [plate, back, LENS])
    assert "(element 0) and LinearPlate(" in message
    assert "displaced the beam by +185.8 µm in x and -185.8 µm in y (" in message


def test_recentring_the_axial_ray_leaves_the_centroid_beside_it():
    # The plate puts the carrier's ray along the beam on the axis. The shift is not
    # linear in the angle, so the mean over the beam's angles lies 3.4e-6 of the
    # displacement beside it, which Recentre() takes away.
    out, report = transport(pulsed(SPACE, waist=100e-6), [tilted("recentre")])
    known = report.elements[0].diagnostics
    assert out.geometry.held == (0.0, 0.0)
    assert known["recentred_x"] == pytest.approx(-ray(), rel=1e-9)
    assert known["side_shift_x"] == 0.0
    left = beam_centre(out)[0]
    assert left / ray() == pytest.approx(3.4e-6, rel=0.1)
    # Recentre() behind the plate that keeps the shift makes the same move but for that.
    whole, one = transport(pulsed(SPACE, waist=100e-6), [tilted("origin"), Recentre()])
    assert whole.geometry.held == (0.0, 0.0)
    assert one.elements[1].diagnostics["recentred_x"] == pytest.approx(
        known["recentred_x"], rel=1e-5
    )
    centred, report = transport(out, [Recentre(), Recentre()])
    first, second = (one.diagnostics["recentred_x"] for one in report.elements)
    # What is centred is the energy's flux: the second finds it on the axis, to 1e-12 of
    # the beam's radius (measured 1e-16).
    assert abs(second) < 1e-12 * 100e-6
    # The centroid of |E|^2, which weights the light's angles (2.5e-3 rad) otherwise,
    # was moved by the same and stays 6e-16 m beside the axis.
    assert first == pytest.approx(-left, rel=1e-5)
    assert abs(beam_centre(centred)[0]) < 1e-5 * left


@pytest.mark.parametrize("reference", ["slow", "fast"])
def test_recentre_centres_the_energy_and_the_plate_its_reference(reference):
    # Calcite cut at 45 degrees: the ordinary (slow) half goes straight on, and the
    # extraordinary half walks off by 106 um towards -x.
    start = pulsed(LINE, waist=100e-6, jones=DIAGONAL, trange=1.5e-12)
    options = {"reference": reference, "displacement": "recentre"}
    plate = crystal(CALCITE, 1e-3, CUT, **options)
    out, report = transport(start, [plate])
    walk = report.elements[0].diagnostics["displacement_fast_x"]
    assert walk == pytest.approx(-106.3e-6, rel=1e-3)
    own, other = (1, 0) if reference == "slow" else (0, 1)
    # The lateral colour of the walk-off.
    assert abs(beam_centre(out, own)[0]) < 1e-4 * abs(walk)
    apart = walk if reference == "slow" else -walk
    assert beam_centre(out, other)[0] == pytest.approx(apart, rel=1e-4)
    centred, _ = transport(out, [Recentre()])
    # Half of the energy each, to the square of the beam's angles, 2.5e-3 rad.
    halves = [beam_centre(centred, one)[0] for one in (own, other)]
    np.testing.assert_allclose(halves, [-apart / 2, apart / 2], rtol=1e-4)
    # The other mode's light is what a lens then meets off the axis, so the warning does
    # not offer what has been done.
    (message,) = off_axis(start, [plate, ThinLens(0.1, 0.5, axis="x")])
    assert "where the elements before it have sent it" in message
    assert 'displacement="recentre"' not in message


# ------------------------------------------------ crossed beams of unequal energy


def _pair(share: float, apart: float) -> FieldPlane:
    """A beam at -0.05 rad and one at 0.05 rad with `share` of its energy.

    They lie at minus and plus `apart`, m.
    """
    options = {"fwhm": 60e-15, "span": (770e-9, 830e-9), "trange": 600e-15}
    beam = pulsed(LineGrid(1e-3, 512), waist=50e-6, **options)
    k_x = np.asarray(free_grid(beam).k_x)[:, None, None]
    first = turned(beam, -0.05).samples * np.exp(-1j * k_x * apart)
    second = turned(beam, 0.05).samples * np.exp(1j * k_x * apart)
    return with_samples(beam, first + math.sqrt(share) * second)


def _offset(plane: FieldPlane) -> float:
    """The energy's distance from the path axis in x, m."""
    return float(plane.geometry.held[0] + beam_centre(plane)[0])


@pytest.mark.parametrize("alpha", [0.0, 0.3])
@pytest.mark.parametrize("apart", [300e-6, -300e-6, 0.0])
def test_the_warning_is_true_of_crossed_beams(apart, alpha):
    # Each beam refracts at its own angle, so the plate moves the two by different
    # amounts, and their common centroid by neither.
    start = _pair(0.3, apart)
    tilt = ("y", alpha) if alpha else None
    plate = tilted("origin", tilt=tilt)
    lens = ThinLens(0.1, model_error=0.5, axis="x")
    behind, report = transport(start, [plate])
    offset, came = _offset(behind), _offset(start)
    side = report.elements[0].diagnostics["side_shift_x"]
    (message,) = off_axis(start, [plate, lens])
    # Whatever the cause, the place, the steer and the centre are the energy's.
    assert f"will steer it by {-1e4 * offset:+.4g} mrad in x" in message
    assert f"centre=({offset:.4g}, 0) m" in message
    if alpha:
        assert f"displaced the beam by {1e6 * side:+.4g} µm in x" in message
        assert f"its centroid is now {1e6 * offset:+.4g} µm in x off the ax" in message
        # That is the shift along the axis; the pair's is it to 17 um in 105.
        assert offset - came == pytest.approx(side, abs=20e-6)
        assert 'displacement="recentre"' not in message
    else:
        assert side == 0.0
        assert f"the beam's centroid is {1e6 * offset:+.4g} µm in x off it" in message
        brought = "from the plane's field" in message
        assert brought == (apart != 0.0)
        assert ("where the elements before it have sent it" in message) != brought
    for remedy in (
        [plate, Recentre(), lens],
        [plate, ThinLens(0.1, 0.5, axis="x", centre=(float(f"{offset:.4g}"), 0.0))],
        [plate, ThinLens(0.1, 0.5, axis="x", centre=(0.0, 0.0))],
    ):
        assert off_axis(start, remedy) == []


def test_equal_crossed_beams_draw_no_warning():
    start = crossed(pulsed(LineGrid(1e-3, 512), waist=50e-6), 0.05)
    lens = ThinLens(0.1, model_error=0.5, axis="x")
    assert off_axis(start, [tilted("origin", tilt=None), lens]) == []


# --------------------------------------------------------------- into a fibre's port


def test_couple_s_remedies_clear_its_warning():
    # 0.5 mm of glass at 0.1 rad moves the beam by 17 um before a 75 um capillary.
    argon = SpatialMedium("Ar", 3.0)
    port = Simulation.from_capillary(
        75e-6,
        1e-4,
        "Ar",
        3.0,
        modes=4,
        n_save=2,
        noise=None,
        envelope=True,
        energy=1e-6,
        fwhm=30e-15,
        wavelength=800e-9,
        wavelength_limits=(700e-9, 920e-9),
        trange=200e-15,
    ).input_port()
    start = pulsed(
        FreeGrid(150e-6, 48, 150e-6, 48), waist=37.5e-6, medium=argon, grid=port.grid
    )
    model = CouplingModel("scalar_paraxial", model_error=0.05)

    def behind(displacement: Displacement, *after) -> FieldPlane:
        """The plane behind the plate, in the port's coordinates."""
        plate = LinearPlate(
            GLASS,
            0.5e-3,
            outside=argon,
            face="reflectionless",
            tilt=("y", 0.1),
            displacement=displacement,
        )
        return transport(start, [plate, *after], geometry=port.geometry)[0]

    with pytest.warns(OffAxisWarning, match=r"held shift of \+16\.94 µm in x") as said:
        displaced = couple(behind("origin"), port, model=model)
    message = str(said[0].message)
    efficiency = {}
    for remedy, plane in {
        "Recentre()": behind("origin", Recentre()),
        'displacement="recentre"': behind("recentre"),
        'displacement="window"': behind("window"),
        "none": start,
    }.items():
        assert remedy in message or remedy in ('displacement="window"', "none")
        efficiency[remedy] = couple(plane, port, model=model).report.efficiency
    # On the axis, but for 0.5 mm of diffraction; displaced as SEP 62 section 4.8 has
    # it, 0.822166 to its last digit.
    whole = efficiency["none"]
    assert efficiency["Recentre()"] == pytest.approx(whole, abs=1e-4)
    assert efficiency['displacement="recentre"'] == pytest.approx(whole, abs=1e-4)
    assert efficiency['displacement="window"'] == pytest.approx(0.822166, abs=1e-5)
    # Held or in the window it is one beam, to the overlap's rounding.
    assert displaced.report.efficiency == pytest.approx(
        efficiency['displacement="window"'], rel=1e-12
    )
