# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A linear plate between Cartesian, line and radial planes (SEP 62 section 4.7).

The rows V8, V9, V20 and V23 of SEP 62 section 7 as the element applies them. The
references are ray traces, index models and closed forms, or the same light in a window
several times larger. Everything is in the optics convention with the physical
``kappa``, which a stored column holds as ``-k``.
"""

import dataclasses
import math
import re
import warnings

import numpy as np
import pytest
from jaxtyping import TypeCheckError

from builders import biaxial_medium, uniaxial_medium
from plate_cases import (
    AIR,
    BK7,
    CALCITE,
    CALCITE_E,
    CALCITE_O,
    GLASS,
    K0,
    MGF2,
    OMEGA,
    along,
    arrival,
    beam_centre,
    crossed,
    delayed,
    free_grid,
    glass,
    group_index,
    in_face,
    in_time,
    index_at,
    node_energy,
    on_column,
    pulsed,
    sellmeier,
    wave_column,
    waves,
    with_samples,
)
from runtime_types import TYPECHECKED
from solprop.constants import C
from solprop.coupling import (
    FieldPlane,
    FreeSpace,
    LinearPlate,
    Mirror,
    PlaneBasis,
    transport,
)
from solprop.coupling.elements import ElementReport
from solprop.crystal import optic_axes
from solprop.exceptions import (
    CouplingError,
    CrystalError,
    MaterialRangeWarning,
    RadialPlateWarning,
    WindowDelayWarning,
    WindowShiftWarning,
)
from solprop.grid import FieldGrid, FreeGrid, LineGrid, RadialGrid
from solprop.physdata import GlassIndex, fused_silica
from solprop.processing import load_field_plane, save_field_plane
from solprop.profiles import Linear
from solprop.spatial import SpatialMedium
from solprop.transverse_profile import PowerLawProfile

PLATE = LinearPlate(GLASS, 1e-3, outside=AIR, face="reflectionless")
BIAXIAL = biaxial_medium(1.5, 1.6, 1.7)
LEDGER = 1e-12
"""Rounding of a sum of up to 1e6 energies of one sign, relative to the sum."""


FILLED = (
    pytest.mark.filterwarnings("ignore::solprop.exceptions.WindowDelayWarning"),
    pytest.mark.filterwarnings("ignore::solprop.exceptions.WindowShiftWarning"),
)
"""For light that fills its window in time or space, of which any move wraps a part."""


def filled(test):
    """Mark a test whose light fills its window."""
    for mark in FILLED:
        test = mark(test)
    return test


def run(plane: FieldPlane, plate: LinearPlate) -> tuple[FieldPlane, ElementReport]:
    """Take a plane through one plate."""
    out, report = transport(plane, [plate])
    return out, report.elements[0]


def crystal(medium, thickness: float, orientation, **options) -> LinearPlate:
    """A crystal plate in air with reflectionless faces, unless `options` say more."""
    fields = {"outside": AIR, "face": "reflectionless", "orientation": orientation}
    return LinearPlate(medium, thickness, **(fields | options))


def period(plane: FieldPlane) -> float:
    """The period of the time window, s."""
    return float(plane.grid.n_t * plane.grid.dt)


def restored(plane: FieldPlane, report: ElementReport) -> np.ndarray:
    """The samples with the phase and delay that an element removed put back."""
    known = report.diagnostics
    phase = known["phase_removed"] + plane.grid.omega * known["delay_removed"]
    return np.asarray(plane.samples) * np.exp(1j * phase)


SPLIT = group_index(CALCITE_O) - group_index(CALCITE_E)
"""Calcite's group birefringence at the carrier."""


# ------------------------------------------------------------- V8: an untilted plate


@pytest.mark.parametrize(
    "space",
    [
        FreeGrid(600e-6, 32, 600e-6, 32),
        LineGrid(600e-6, 64),
        RadialGrid(600e-6, 64),
    ],
)
def test_a_plate_is_free_space_and_its_excess(space):
    # The plate is face to face: its phase K_z d is the excess over air,
    # (K_z - k_z) d, followed by d of air.
    plane, d = pulsed(space, waist=100e-6), 2e-3
    out, report = run(plane, dataclasses.replace(PLATE, thickness=d))
    omega = np.asarray(plane.grid.omega)
    band = np.any(plane.samples, axis=(0, 1))
    k = np.where(band, omega, OMEGA) / C
    index = np.real(BK7.index(k * C))
    radial = isinstance(space, RadialGrid)
    square = np.asarray(space.k_r**2 if radial else space.kperp_sq)[:, None]
    excess = np.sqrt((index * k) ** 2 - square) - np.sqrt(k**2 - square)
    ahead = with_samples(plane, plane.samples * np.exp(1j * excess * d)[:, None])
    air, gap = transport(ahead, [FreeSpace(d, AIR)])
    expected = restored(air, gap.elements[0])
    assert out.samples.shape == expected.shape
    # Phases of 2.4e4 rad round at 1e-11 (measured 2.3e-12 in a like case).
    np.testing.assert_allclose(
        restored(out, report), expected, rtol=0, atol=1e-10 * np.max(np.abs(expected))
    )
    assert out.geometry.z == air.geometry.z == d
    assert out.geometry.origin == (0.0, 0.0, d)


def test_the_removed_phase_joins_the_reference():
    plane, d = pulsed(LineGrid(200e-6, 32)), 2e-3
    out, report = run(plane, dataclasses.replace(PLATE, thickness=d))
    delay = d * group_index(BK7) / C
    known = report.diagnostics
    for key in ("delay_removed", "group_delay_slow", "group_delay_fast"):
        # The rounding of the index model's derivative and of this closed form.
        assert known[key] == pytest.approx(delay, rel=1e-10)
    assert known["round_trip_delay_slow"] == pytest.approx(2 * delay, rel=1e-10)
    assert out.reference.delay == plane.reference.delay + known["delay_removed"]
    assert out.reference.phase == plane.reference.phase + known["phase_removed"]
    # The pulse stays where it was but for its share of the third-order dispersion.
    assert abs(arrival(out)) < 1e-3 * delay
    # On the axis the whole phase is that of the index model, to rounding of 2e4 rad.
    lit = np.abs(plane.samples[0, 0]) > 0
    ratio = restored(out, report)[0, 0, lit] / plane.samples[0, 0, lit]
    omega = np.asarray(plane.grid.omega)[lit]
    expected = np.exp(1j * np.real(BK7.index(omega)) * omega / C * d)
    np.testing.assert_allclose(ratio, expected, rtol=0, atol=1e-10)


def test_a_scalar_plane_stays_scalar_where_the_plate_makes_no_other_component():
    plane = pulsed(FreeGrid(200e-6, 32, 200e-6, 32))
    assert run(plane, PLATE)[0].samples.shape[1] == 1
    both = pulsed(FreeGrid(200e-6, 32, 200e-6, 32), jones=(1.0, 0.0))
    scalar, vector = (run(one, PLATE)[0].samples for one in (plane, both))
    # The matrix is a multiple of the identity: rounding.
    np.testing.assert_allclose(
        scalar[:, 0], vector[:, 0], rtol=0, atol=1e-14 * np.max(np.abs(scalar))
    )
    fresnel = dataclasses.replace(PLATE, face="fresnel")
    assert run(plane, fresnel)[0].samples.shape[1] == 2


# --------------------------------------------------------------- V9: a tilted plate


@pytest.mark.parametrize("alpha", [0.3, 0.5236])
@pytest.mark.parametrize(
    ("axis", "towards", "line"),
    [
        ("y", (1.0, 0.0), False),
        ("y", (1.0, 0.0), True),
        ("x", (0.0, -1.0), False),
        ((1.0, 1.0), (math.sqrt(0.5), -math.sqrt(0.5)), False),
    ],
)
def test_the_beam_leaves_where_the_ray_does(axis, towards, line, alpha):
    space = LineGrid(600e-6, 64) if line else FreeGrid(600e-6, 64, 600e-6, 64)
    plane, d = pulsed(space, waist=100e-6), 1e-3
    # A ray enters at the origin, refracts to beta, meets the exit face and goes on
    # along the beam to the output plane.
    beta = math.asin(math.sin(alpha) / index_at(BK7))
    along_ray = d / math.cos(beta)
    expected = along_ray * math.sin(alpha - beta) * np.array(towards)
    tilted = dataclasses.replace(PLATE, tilt=(axis, alpha), displacement="window")
    window, report = run(plane, tilted)
    known = report.diagnostics
    place = beam_centre(window)
    # The lateral colour of a 30 fs pulse moves the centroid: 3.4e-6.
    assert np.hypot(*(place - expected)) < 1e-5 * np.hypot(*expected)
    moved = [known["displacement_slow_x"], known["displacement_slow_y"]]
    np.testing.assert_allclose(moved, expected, rtol=0, atol=1e-10 * d)
    assert window.geometry.held == (0.0, 0.0)
    held, kept = run(plane, dataclasses.replace(tilted, displacement="origin"))
    assert held.geometry.held == tuple(moved)
    assert [kept.diagnostics[f"held_shift_{one}"] for one in "xy"] == moved
    # One beam, wherever its shift is kept: the rounding of a translation.
    np.testing.assert_allclose(
        beam_centre(held) + held.geometry.held, place, rtol=0, atol=1e-12 * d
    )
    gone, realigned = run(plane, dataclasses.replace(tilted, displacement="recentre"))
    np.testing.assert_array_equal(gone.samples, held.samples)
    assert gone.geometry.held == (0.0, 0.0)
    # The move that took it away, as Recentre reports one.
    assert [-realigned.diagnostics[f"recentred_{one}"] for one in "xy"] == moved
    for one, side in ((report, moved), (kept, moved), (realigned, [0.0, 0.0])):
        assert [one.diagnostics[f"side_shift_{axis}"] for axis in "xy"] == side
    # The plane moves on by d cos(alpha), and the exit point lies d sin(alpha) aside.
    advance = d * math.cos(alpha)
    for out in (window, held, gone):
        assert out.geometry.z == pytest.approx(advance, rel=1e-15)
        assert out.geometry.origin == (0.0, 0.0, out.geometry.z)
    aside = np.array([known["translation_x"], known["translation_y"]])
    across = d * math.sin(alpha) * np.array(towards)
    np.testing.assert_allclose(aside, across, rtol=1e-15, atol=1e-15 * d)


def test_a_held_shift_adds_to_the_one_already_there():
    plane = pulsed(LineGrid(400e-6, 64))
    tilted = dataclasses.replace(PLATE, tilt=("y", 0.4))
    out, report = transport(plane, [tilted, tilted])
    one = report.elements[0].diagnostics["held_shift_x"]
    assert out.geometry.held == (2 * one, 0.0)


def test_a_waveplate_holds_no_shift():
    # Cut along its axis it has no walk-off. The solver's rounding of that, some
    # 1e-20 m, stays in the field: no shift is written down.
    plate = crystal(MGF2, 1e-3, in_face(0.0), reference="fast")
    out, report = transport(pulsed(LineGrid(400e-6, 64)), [plate])
    assert abs(report.elements[0].diagnostics["displacement_fast_x"]) < 1e-18
    assert out.geometry.held == (0.0, 0.0)
    assert report.elements[0].diagnostics["held_shift_x"] == 0.0


def test_the_delay_at_a_fixed_angle_is_the_field_s():
    # tau = d [n n_g - sin^2(alpha)] / (c n cos(beta)) in air, and the phase slope of
    # the central column.
    alpha, d = 0.6, 1e-3
    plane = pulsed(
        LineGrid(600e-6, 64), waist=100e-6, span=(780e-9, 820e-9), fwhm=80e-15
    )
    out, report = run(plane, dataclasses.replace(PLATE, tilt=("y", alpha)))
    n, sine = index_at(BK7), math.sin(alpha)
    cosine = math.sqrt(1 - (sine / n) ** 2)
    expected = d * (n * group_index(BK7) - sine**2) / (C * n * cosine)
    assert report.diagnostics["delay_removed"] == pytest.approx(expected, rel=1e-10)
    omega = np.asarray(plane.grid.omega)
    near = np.flatnonzero(np.abs(omega - OMEGA) < 0.03 * OMEGA)
    near = near[np.argsort(omega[near])]
    left = np.unwrap(np.angle(out.samples[0, 0, near] / plane.samples[0, 0, near]))
    scale = 0.03 * OMEGA
    slope = np.polyfit((omega[near] - OMEGA) / scale, left, 4)[-2] / scale
    # Nothing linear is left in the field: 1e-6 of the delay is 5 as.
    assert abs(slope) < 1e-6 * expected


def test_birefringent_delays_and_walk_off():
    # Time for the 0.6 ps between calcite's modes.
    plane = pulsed(FreeGrid(400e-6, 32, 400e-6, 32), jones=(1.0, 1.0), trange=1.6e-12)
    d = 1e-3
    _, report = run(plane, crystal(CALCITE, d, in_face(0.0)))
    for name, model in (("slow", CALCITE_O), ("fast", CALCITE_E)):
        expected = d * group_index(model) / C
        got = report.diagnostics[f"group_delay_{name}"]
        assert got == pytest.approx(expected, rel=1e-10)
    out, report = run(plane, crystal(CALCITE, d, along((1.0, 0.0, 1.0))))
    n_o, n_e = index_at(CALCITE_O), index_at(CALCITE_E)
    walk = -d * (n_o**2 - n_e**2) / (n_o**2 + n_e**2)
    known = report.diagnostics
    assert known["displacement_fast_x"] == pytest.approx(walk, rel=1e-10)
    assert abs(known["displacement_slow_x"]) < 1e-18
    # The extraordinary light is polarised along x, the ordinary along y. The pulse's
    # band and the beam's angles move the centroid by 1e-3.
    assert beam_centre(out, 0)[0] == pytest.approx(walk, rel=2e-3)
    assert abs(beam_centre(out, 1)[0]) < 1e-3 * abs(walk)


def test_a_line_reports_a_walk_off_in_y_and_does_not_apply_it():
    plane = pulsed(LineGrid(400e-6, 64), jones=(1.0, 0.3))
    plate = crystal(CALCITE, 0.2e-3, along((0.0, 1.0, 1.0)), reference="fast")
    out, report = run(plane, plate)
    known = report.diagnostics
    assert known["displacement_fast_y"] < -1e-5
    assert out.geometry.held == (0.0, 0.0)
    assert known["held_shift_y"] == known["side_shift_y"] == 0.0


# ------------------------------------------------------------------- V23: waveplates


def test_a_waveplate_at_the_central_column():
    plane = pulsed(FreeGrid(400e-6, 32, 400e-6, 32), waist=100e-6)
    n_o, n_e = (index_at(MGF2.permittivity[i]) for i in (0, 2))
    d, psi = 0.5 * 800e-9 / (n_e - n_o), math.radians(22.5)
    out, report = run(plane, crystal(MGF2, d, in_face(psi)))
    lit = np.abs(plane.samples[0, 0]) > 0
    omega = np.asarray(plane.grid.omega)[lit]
    phases = [
        np.exp(1j * d * omega / C * np.real(MGF2.permittivity[i].index(omega)))
        for i in (2, 0)
    ]
    cos, sin = math.cos(psi), math.sin(psi)
    turn = np.array([[cos, -sin], [sin, cos]])
    expected = np.einsum("ij,jk,j->ik", turn, np.array(phases), turn[0])
    got = restored(out, report)[0][:, lit] / plane.samples[0, 0, lit]
    # A phase of some 500 rad, and matrices of order one.
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-11)


def _two_faces(outer: float, inner: float) -> float:
    """The power through two faces, from each side's tangential admittance."""
    return (4 * outer * inner / (outer + inner) ** 2) ** 2


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
def test_each_mode_s_transmission(face):
    # V23: with the optic axis in the plane of incidence the modes are p, extraordinary,
    # of admittance n_e^2 / (n_e / n_o) sqrt(n_o^2 - sin^2), and s, ordinary.
    n_o, n_e, alpha = 1.66, 1.55, math.radians(40)
    plane = pulsed(LineGrid(400e-6, 64), jones=(1.0, 1.0))
    medium = uniaxial_medium(n_o, n_e)
    plate = crystal(medium, 1e-4, in_face(0.0), face=face, tilt=("y", alpha))
    known = run(plane, plate)[1].diagnostics
    cos, root = math.cos(alpha), math.sqrt(n_o**2 - math.sin(alpha) ** 2)
    slow, fast = 1.0, 1.0
    if face == "fresnel":
        slow, fast = _two_faces(cos, root), _two_faces(1 / cos, n_e * n_o / root)
    # The 2 x 2 algebra of one wave.
    assert known["transmission_slow"] == pytest.approx(slow, rel=1e-12)
    assert known["transmission_fast"] == pytest.approx(fast, rel=1e-12)
    if face == "fresnel":
        assert fast == pytest.approx(0.96859, abs=5e-6)
    # Glass that absorbs: exp(-2 d Im K_z) between its faces, s and p along y and x.
    index = 1.5 + 2e-6j
    lossy = dataclasses.replace(
        PLATE, medium=glass(index), face=face, tilt=("y", alpha)
    )
    known = run(plane, lossy)[1].diagnostics
    bulk = np.sqrt((index * K0) ** 2 - (K0 * math.sin(alpha)) ** 2)
    kept = math.exp(-2e-3 * bulk.imag)
    root = math.sqrt(1.5**2 - math.sin(alpha) ** 2)
    x_light, y_light = kept, kept
    if face == "fresnel":
        x_light *= _two_faces(1 / cos, 1.5**2 / root)
        y_light *= _two_faces(cos, root)
    assert known["transmission_slow"] == pytest.approx(x_light, rel=1e-12)
    assert known["transmission_fast"] == pytest.approx(y_light, rel=1e-12)
    # The plane loses what its central wave does, to the spread of its angles.
    assert known["absorbed"] == pytest.approx(
        (1 - kept) * (1 - known["face_loss"] / plane.energy()) * plane.energy(),
        rel=0.05,
    )


# ------------------------------------------------------ light that leaves the window

TIGHT = LineGrid(200e-6, 32)
"""A window five waists wide on each side, for counts in time."""


def one_period_of_calcite(plane: FieldPlane, **options) -> LinearPlate:
    """Calcite, its axis along x, whose modes part by the plane's time window."""
    return crystal(CALCITE, C * period(plane) / SPLIT, in_face(0.0), **options)


def test_two_plates_that_delay_past_the_window_warn():
    # 153 fs each in a window of 510 fs: the light along y ends 306 fs late, past the
    # end at 255 fs, though neither plate moves it by half the window.
    plane = pulsed(TIGHT, jones=(1.0, 1.0))
    plate = crystal(CALCITE, C * 153e-15 / SPLIT, in_face(0.0), reference="fast")
    with pytest.warns(WindowDelayWarning, match="longer time window"):
        _, report = transport(plane, [plate, plate])
    first, second = (one.diagnostics["delay_wrap_share"] for one in report.elements)
    assert first < 1e-6
    # Half of the light; what stays of a 30 fs pulse 50 fs past the end is below 1e-5.
    assert second == pytest.approx(0.5, abs=1e-4)


def test_a_late_pulse_delayed_further_warns():
    plane = delayed(pulsed(TIGHT), 200e-15)
    own = 1e-3 * group_index(BK7) / C
    with pytest.warns(WindowDelayWarning) as caught:
        _, report = run(plane, dataclasses.replace(PLATE, reference=own - 90e-15))
    # No window holds light that fills every window, and the message says so.
    assert "noise floor" in str(caught[0].message)
    # 290 fs against the end at 255 fs, for 30 fs.
    assert report.diagnostics["delay_wrap_share"] > 0.99


@pytest.mark.parametrize(
    ("axis", "angle"), [((1.0, 1.0, 0.0), 1.0), ((1.0, 0.5, 1.0), 0.6)]
)
@pytest.mark.parametrize("face", ["fresnel", "reflectionless"])
def test_the_beat_of_a_tilted_plate_s_faces_is_no_late_light(axis, angle, face):
    # Behind a tilted Fresnel face the modes are not orthogonal, and the energy passed
    # beats with frequency at their delay. They part by 0.35 of the window: the pulse
    # stays 90 fs clear of its end, and an echo at twice the parting would not.
    plane = pulsed(LineGrid(3e-3, 48), waist=600e-6, jones=(1.0, 1.0), trange=600e-15)
    plate = LinearPlate(
        CALCITE,
        1e-4,
        outside=AIR,
        face=face,
        orientation=along(axis),
        tilt=("y", angle),
    )
    thin = run(plane, plate)[1].diagnostics
    parting = abs(thin["group_delay_slow"] - thin["group_delay_fast"])
    thicker = dataclasses.replace(plate, thickness=1e-4 * 210e-15 / parting)
    with warnings.catch_warnings():
        warnings.simplefilter("error", WindowDelayWarning)
        _, report = run(plane, thicker)
    assert report.diagnostics["delay_wrap_share"] < 1e-12


@pytest.mark.parametrize(("windows", "warns"), [(1.6, True), (6.0, False)])
def test_crossed_beams_are_each_delayed_at_their_own_angle(windows, warns):
    # Two beams at 0.1526 rad in 3.5 mm of n = 1.5, referenced to the axis: each comes
    # 91 fs later, though their mean direction is the axis.
    angle, d = 0.152591, 3.5e-3
    beta = math.asin(math.sin(angle) / 1.5)
    late = 1.5 * d / C * (1 / math.cos(beta) - 1)
    beam = pulsed(
        LineGrid(800e-6, 1024),
        waist=13e-6,
        fwhm=60e-15,
        span=(770e-9, 830e-9),
        trange=windows * late,
    )
    plate = dataclasses.replace(PLATE, medium=glass(1.5), thickness=d)
    if warns:
        with pytest.warns(WindowDelayWarning):
            _, report = run(crossed(beam, angle), plate)
    else:
        _, report = run(crossed(beam, angle), plate)
        assert report.diagnostics["delay_wrap_share"] < 1e-6


def two_colours(energy: float, grid=None) -> FieldPlane:
    """800 nm, and 400 nm of `energy` relative to it, together at the middle."""
    options = {"span": (350e-9, 1100e-9), "grid": grid}
    red = pulsed(TIGHT, **options)
    blue = pulsed(TIGHT, wavelength=400e-9, **options)
    return with_samples(red, red.samples + math.sqrt(energy) * blue.samples)


@pytest.mark.parametrize("kind", ["envelope", "field"])
@pytest.mark.parametrize("energy", [1.0, 1e-5])
def test_a_second_colour_delayed_by_a_window_warns(energy, kind):
    grid = None
    if kind == "field":
        grid = FieldGrid.from_limits(0.1, 800e-9, (350e-9, 1100e-9), 400e-15)
    plane = two_colours(energy, grid)
    apart = (group_index(BK7, 2 * OMEGA) - group_index(BK7)) / C
    plate = dataclasses.replace(PLATE, thickness=period(plane) / apart)
    # It names the light that goes: at 400 nm, by a window later.
    with pytest.warns(WindowDelayWarning, match=r"near (39\d|40\d)\.?\d* nm"):
        _, report = run(plane, plate)
    share = report.diagnostics["delay_wrap_share"]
    # All of the blue; the red's own dispersion moves nothing out. The 30 fs pulse is
    # stretched to 250 fs in the glass, and a little of it stays inside.
    assert share == pytest.approx(energy / (1 + energy), rel=0.1)
    thin = dataclasses.replace(plate, thickness=0.2 * plate.thickness)
    assert run(plane, thin)[1].diagnostics["delay_wrap_share"] < 1e-9


WIDEBAND = (240e-9, 1100e-9)


def named(plane: FieldPlane, plates: list[LinearPlate]) -> tuple[float, float]:
    """The colour, nm, and the move, s, that the one warning of `plates` names."""
    with pytest.warns(WindowDelayWarning) as caught:
        transport(plane, plates)
    (one,) = caught
    found = re.search(r"near (\S+) nm, by (\S+) s", str(one.message))
    assert found is not None
    return float(found[1]), float(found[2])


@pytest.mark.parametrize("space", [TIGHT, RadialGrid(200e-6, 32)])
def test_the_warning_names_weak_light_that_leaves_not_strong_light_that_stays(space):
    # In this glass 400 nm moves by 0.24 of the window and stays, and 266 nm, with 2e-6
    # of the energy, moves by 0.8 of it and leaves.
    colours = {800e-9: 1.0, 400e-9: 0.1, 266e-9: 2e-6}
    parts = [
        math.sqrt(energy) * pulsed(space, wavelength=colour, span=WIDEBAND).samples
        for colour, energy in colours.items()
    ]
    plane = with_samples(pulsed(space, span=WIDEBAND), np.sum(parts, axis=0))
    slowest = group_index(BK7, OMEGA * 800 / 266) - group_index(BK7)
    move = 0.8 * period(plane)
    plate = dataclasses.replace(PLATE, thickness=C * move / slowest, edge_tolerance=0.1)
    colour, delay = named(plane, [plate])
    # The strongest bin of a pulse whose band is 3 nm wide.
    assert colour == pytest.approx(266, abs=2)
    # The group index over that band.
    assert delay == pytest.approx(move, rel=0.05)


@pytest.mark.parametrize("space", [TIGHT, RadialGrid(200e-6, 32)])
def test_the_warning_names_a_late_pulse_not_the_rounding_of_its_spectrum(space):
    # Late by 0.4 of the window and moved by 0.3 of it, the pulse leaves, though no
    # light of any weight moves by half the window. What a spectrum holds at 250 nm,
    # 1e-37 of its peak, moves by more.
    late = 0.3 * period(pulsed(space, span=WIDEBAND))
    plane = delayed(pulsed(space, span=WIDEBAND), late * 4 / 3)
    own = 3e-3 * group_index(BK7) / C
    plate = dataclasses.replace(
        PLATE, thickness=3e-3, reference=own - late, edge_tolerance=0.1
    )
    blue = 3e-3 * group_index(BK7, OMEGA * 800 / 250) / C
    assert blue - (own - late) > 0.5 * period(plane)
    colour, delay = named(plane, [plate])
    # The weight leans to the blue side of the pulse, 31 nm wide.
    assert colour == pytest.approx(800, abs=15)
    assert delay == pytest.approx(late, rel=0.05)


def test_a_late_pulse_brought_back_is_silent():
    # An x pulse 130 fs late, moved 230 fs ahead of the y one: more than half of the
    # window, and it ends inside at -100 fs.
    plane = delayed(pulsed(TIGHT, jones=(1.0, 1.0)), 130e-15, component=0)
    out, report = run(plane, crystal(CALCITE, C * 230e-15 / SPLIT, in_face(0.0)))
    assert report.diagnostics["delay_wrap_share"] < 1e-9
    # The third-order dispersion over the 30 fs band moves the centroid.
    assert arrival(out, 0) - arrival(out, 1) == pytest.approx(-100e-15, rel=1e-3)


def test_a_c_cut_plate_is_silent():
    # Along the axis the modes turn with the azimuth and part by nothing.
    plane = pulsed(FreeGrid(150e-6, 64, 150e-6, 64), waist=25e-6)
    _, report = run(plane, crystal(CALCITE, 1e-3, along((0.0, 0.0, 1.0))))
    known = report.diagnostics
    assert known["delay_wrap_share"] < 1e-9
    assert max(known["shift_wrap_share_x"], known["shift_wrap_share_y"]) < 1e-9
    # An axis of symmetry: nothing moves sideways, and no difference is taken.
    assert max(abs(known[f"displacement_{m}_{a}"]) for m in SLOW_FAST for a in "xy") < (
        1e-18
    )


SLOW_FAST = ("slow", "fast")


def test_a_weak_background_is_silent():
    # 1e-8 of the spectral peak on every bin: 3 mm of glass delays its blue end by
    # several windows, but too little energy to warn of.
    plane = two_colours(0.0)
    samples = np.array(plane.samples)
    band = np.any(samples, axis=(0, 1))
    samples[..., band] += 1e-4 * np.max(np.abs(samples), axis=(1, 2), keepdims=True)
    # The background fills the window's edge band too, with 1.2e-4 of the energy.
    plate = dataclasses.replace(PLATE, thickness=3e-3, edge_tolerance=1e-3)
    _, report = run(with_samples(plane, samples), plate)
    assert 1e-9 < report.diagnostics["delay_wrap_share"] < 1e-6


def test_crossed_beams_that_wrap_over_two_plates_warn():
    # Each plate moves each beam by 270 um, so both belong at +-540 um. In a window of
    # +-400 um they fold back.
    angle, d = on_column(400e-6, 0.152591), 2.641e-3
    move = d * math.tan(math.asin(math.sin(angle) / 1.5))
    # Behind the second plate the narrow window's beams lie at its edge.
    plate = dataclasses.replace(
        PLATE, medium=glass(1.5), thickness=d, edge_tolerance=1.0
    )
    thin = dataclasses.replace(plate, thickness=100e-6)

    def beams(times: int) -> FieldPlane:
        """The pair in a window `times` as wide."""
        space = LineGrid(times * 400e-6, times * 512)
        beam = pulsed(
            space, waist=13e-6, fwhm=60e-15, span=(770e-9, 830e-9), trange=1.2e-12
        )
        return crossed(beam, angle)

    with pytest.warns(WindowShiftWarning, match="wider window"):
        _, report = transport(beams(1), [plate, plate])
    first, second = (one.diagnostics["shift_wrap_share_x"] for one in report.elements)
    assert first < 1e-4
    # The beams are 70 um in radius there, 140 um past the edge.
    assert second > 0.99
    assert report.elements[1].diagnostics["wrap_share_space"] < 1e-4
    transport(beams(1), [thin, thin])
    wide, report = transport(beams(3), [plate, plate])
    assert report.elements[1].diagnostics["shift_wrap_share_x"] < 1e-9
    x = np.asarray(free_grid(wide).x)
    content = node_energy(wide)
    for half in (x > 0, x < 0):
        place = float(content[half] @ x[half] / np.sum(content[half]))
        # A beam's own spread of angles puts its centroid this far beyond its ray.
        assert abs(place) == pytest.approx(2 * move, rel=1e-3)


def test_light_that_wraps_in_space_is_refused_or_warned():
    # A shift of one window, 0.300 mm, left in the field; and two beams that change
    # places, whose mean direction does not move.
    alpha = 0.5
    beta = math.asin(math.sin(alpha) / index_at(BK7))
    d = 300e-6 * math.cos(beta) / math.sin(alpha - beta)
    plate = dataclasses.replace(
        PLATE, thickness=d, tilt=("y", alpha), displacement="window"
    )
    plane = pulsed(FreeGrid(150e-6, 32, 150e-6, 32), waist=30e-6)
    with pytest.raises(CouplingError, match=r"1\.000e\+00 past its edge"):
        run(plane, plate)
    wide = pulsed(FreeGrid(600e-6, 128, 150e-6, 32), waist=30e-6)
    out, _ = run(wide, plate)
    # The lateral colour over the band.
    assert beam_centre(out)[0] == pytest.approx(300e-6, rel=1e-4)

    swap = dataclasses.replace(PLATE, medium=glass(1.5), thickness=0.981762e-3)
    options = {"waist": 13e-6, "fwhm": 60e-15, "span": (770e-9, 830e-9)}
    narrow = crossed(pulsed(LineGrid(50e-6, 128), **options), 0.152591)
    with pytest.warns(WindowShiftWarning, match="out of the window in x"):
        _, report = run(narrow, swap)
    known = report.diagnostics
    assert known["wrap_share_space"] < 1e-4
    assert known["edge_share"] < 1e-4
    assert known["shift_wrap_share_x"] > 0.99
    assert known["shift_wrap_share_y"] == 0.0
    roomy = crossed(pulsed(LineGrid(200e-6, 512), **options), 0.152591)
    assert run(roomy, swap)[1].diagnostics["shift_wrap_share_x"] < 1e-9


UNEQUAL = 0.43
"""An angle that puts 0.826 and 0.174 of x light on the axis there and across it."""


@pytest.mark.parametrize("reference", ["slow", "fast"])
def test_the_count_in_time_follows_each_mode_with_its_own_light(reference):
    # One mode stays and the other leaves by a period: a wrong sign of the retardance
    # exchanges 0.770 and 0.230, and a wrong sign of the modes' direction 0.770 and
    # 0.206. The light lies at 0.3 rad from x and the optic axis at 0.8.
    light, axis = 0.3, 0.8
    jones = (math.cos(light), math.sin(light))
    plane = pulsed(TIGHT, jones=jones)
    plate = crystal(
        CALCITE, C * period(plane) / SPLIT, in_face(axis), reference=reference
    )
    with pytest.warns(WindowDelayWarning):
        _, report = run(plane, plate)
    wide = pulsed(TIGHT, jones=jones, trange=2.2e-12)
    out, inside = run(wide, plate)
    assert inside.diagnostics["delay_wrap_share"] < 1e-6
    power = in_time(out)
    beyond = np.abs(np.asarray(wide.grid.t)) > period(plane) / 2
    truth = float(np.sum(power[beyond]) / np.sum(power))
    share = math.cos(axis - light) ** 2
    share = {"slow": share, "fast": 1 - share}[reference]
    assert truth == pytest.approx(share, abs=1e-3)
    # The count against the same light in a window over four times as long.
    assert report.diagnostics["delay_wrap_share"] == pytest.approx(truth, abs=1e-3)


@pytest.mark.medium
@pytest.mark.parametrize("psi", [UNEQUAL, math.pi / 2 - UNEQUAL])
def test_the_count_in_space_follows_each_mode_with_its_own_light(psi):
    # Crossed beams in calcite, whose two modes refract by different angles: about one
    # leaves the window and the other stays.
    plate = crystal(CALCITE, 4.6e-3, in_face(psi), edge_tolerance=1.0)
    options = {"waist": 13e-6, "fwhm": 60e-15, "span": (770e-9, 830e-9)}
    options["trange"] = 6e-12  # the modes part by 2.7 ps
    narrow, wide = (
        crossed(
            pulsed(LineGrid(n * 410e-6, n * 512), **options),
            on_column(410e-6, 0.152591),
        )
        for n in (1, 3)
    )
    with pytest.warns(WindowShiftWarning):
        _, report = run(narrow, plate)
    out, _ = run(wide, plate)
    content = node_energy(out)
    x = np.asarray(free_grid(out).x)
    # The two nodes on the edge have half of their cells beyond it.
    edge = np.isclose(np.abs(x), 410e-6, rtol=1e-9, atol=0.0)
    beyond = np.where(edge, 0.5, np.abs(x) > 410e-6)
    truth = float(content @ beyond / np.sum(content))
    assert 0.1 < truth < 0.9
    # |E|^2 against the energy, whose ratio varies by 1 % over a beam's angles.
    assert report.diagnostics["shift_wrap_share_x"] == pytest.approx(truth, abs=2e-3)


# ---------------------------------------------------------------- the refusals (V20)


def _spatial(displacement: str) -> tuple[FieldPlane, LinearPlate]:
    """A beam and a plate that would wrap its walk-off, or its whole shift."""
    plane = pulsed(LineGrid(150e-6, 64), waist=30e-6, jones=(1.0, 1.0), trange=2.5e-12)
    if displacement == "window":
        tilted = dataclasses.replace(PLATE, tilt=("y", 0.5), displacement="window")
        return plane, tilted
    return plane, crystal(CALCITE, 1.5e-3, along((1.0, 0.0, 1.0)))


def _slow_light() -> tuple[FieldPlane, LinearPlate]:
    """A pulse a window later than the reference it is given."""
    plane = pulsed(TIGHT)
    own = 1e-3 * group_index(BK7) / C
    return plane, dataclasses.replace(PLATE, reference=own - period(plane))


def _swapped_beams() -> tuple[FieldPlane, LinearPlate]:
    """Two beams that change places through the window's edges."""
    beam = pulsed(LineGrid(50e-6, 128), waist=13e-6, fwhm=60e-15, span=(770e-9, 830e-9))
    plate = dataclasses.replace(PLATE, medium=glass(1.5), thickness=0.981762e-3)
    return crossed(beam, 0.152591), plate


def _on_an_optic_axis() -> tuple[FieldPlane, LinearPlate]:
    """A biaxial plate on its optic axis, whose modes have no displacement."""
    axis = optic_axes(BIAXIAL.principal_permittivity(np.asarray(OMEGA)))[0]
    first = np.cross(np.eye(3)[1], axis)
    first /= np.linalg.norm(first)
    # The rows are the plate's axes in the principal frame.
    frame = np.stack([first, np.cross(axis, first), axis])
    orientation = dataclasses.replace(in_face(0.0), rotation=frame)
    plane = pulsed(FreeGrid(400e-6, 32, 400e-6, 32), jones=(1.0, 1.0))
    return plane, crystal(BIAXIAL, 1e-3, orientation)


def _oblique_axes() -> tuple[FieldPlane, LinearPlate]:
    """A half-wave plate at 22.5 degrees, asked for the mode of x light."""
    return pulsed(TIGHT), crystal(MGF2, 34e-6, in_face(math.pi / 8), reference="x")


def _grazing() -> tuple[FieldPlane, LinearPlate]:
    """Light at 85 degrees on a face that does not reflect."""
    plate = dataclasses.replace(PLATE, thickness=1e-6, tilt=("y", math.radians(85)))
    return pulsed(LineGrid(2e-3, 64), waist=500e-6), plate


def _wider(plane: FieldPlane, times: int = 4) -> FieldPlane:
    """The same beams in a window `times` as wide, at the same spacing."""
    space = free_grid(plane)
    wide = LineGrid(times * space.radius_x, times * space.n_x)
    field = np.zeros((wide.n_x, *plane.samples.shape[1:]), complex)
    middle = slice((wide.n_x - space.n_x) // 2, (wide.n_x + space.n_x) // 2)
    field[middle] = np.fft.ifft(plane.samples, axis=0)
    basis = PlaneBasis.of_space(wide)
    return dataclasses.replace(plane, samples=np.fft.fft(field, axis=0), basis=basis)


def _longer(plane: FieldPlane) -> FieldPlane:
    """The same pulse in a time window three times as long."""
    return pulsed(free_grid(plane), trange=3 * period(plane))


REMEDIES = {
    "hold the shift": (
        lambda: _spatial("window"),
        "displacement='origin'",
        lambda plane, plate: (plane, dataclasses.replace(plate, displacement="origin")),
    ),
    "a wider window for the other mode": (
        lambda: _spatial("origin"),
        "wider window",
        lambda plane, plate: (_wider(plane), plate),
    ),
    "a longer window": (
        _slow_light,
        "longer time window",
        lambda plane, plate: (_longer(plane), plate),
    ),
    "a stated delay": (
        _slow_light,
        "reference=<its arrival in seconds>",
        lambda plane, plate: (
            plane,
            dataclasses.replace(plate, reference=1e-3 * group_index(BK7) / C),
        ),
    ),
    "a wider window for crossed beams": (
        _swapped_beams,
        "wider window",
        lambda plane, plate: (_wider(plane), plate),
    ),
    "a stated delay in the window": (
        _on_an_optic_axis,
        r"reference=<seconds>\) .*displacement='window'",
        lambda plane, plate: (
            plane,
            dataclasses.replace(plate, reference=1.6e-3 / C, displacement="window"),
        ),
    ),
    "the mode itself": (
        _oblique_axes,
        "'slow' or 'fast'",
        lambda plane, plate: (plane, dataclasses.replace(plate, reference="slow")),
    ),
    "faces that reflect": (
        _grazing,
        "face='fresnel'",
        lambda plane, plate: (plane, dataclasses.replace(plate, face="fresnel")),
    ),
    "a Cartesian plane": (
        lambda: (
            pulsed(RadialGrid(500e-6, 32), waist=100e-6),
            dataclasses.replace(PLATE, tilt=("y", 0.1)),
        ),
        "Cartesian",
        lambda _, plate: (pulsed(FreeGrid(500e-6, 32, 500e-6, 32), waist=1e-4), plate),
    ),
}


@pytest.mark.parametrize("case", REMEDIES)
def test_every_printed_remedy_clears_its_message(case):
    trouble, said, mend = REMEDIES[case]
    plane, plate = trouble()
    if case in ("a longer window", "a stated delay"):
        with pytest.warns(WindowDelayWarning, match=said):
            run(plane, plate)
    elif case == "a wider window for crossed beams":
        with pytest.warns(WindowShiftWarning, match=said):
            run(plane, plate)
    else:
        with pytest.raises((CouplingError, CrystalError), match=said):
            run(plane, plate)
    run(*mend(plane, plate))  # warnings are errors here


def test_a_refusal_offers_only_what_would_clear_it():
    # The whole shift is left in the field, but holding it would not make room for the
    # other mode's walk-off, which the message gives.
    plane, plate = _spatial("origin")
    n_o, n_e = index_at(CALCITE_O), index_at(CALCITE_E)
    walk = 1.5e-3 * (n_o**2 - n_e**2) / (n_o**2 + n_e**2)
    for mode in ("origin", "window", "recentre"):
        with pytest.raises(CouplingError) as refused:
            run(plane, dataclasses.replace(plate, displacement=mode))
        text = str(refused.value)
        assert "displacement=" not in text
        assert f"(-{walk * 1e6:.4g}, 0) um" in text
    # Held by the mode that walks off, the other one leaves instead.
    held = dataclasses.replace(plate, reference="fast")
    with pytest.raises(CouplingError, match=r"of which \(-.*, 0\) um is kept out"):
        run(plane, held)


def test_the_outside_medium_is_checked():
    plane = pulsed(TIGHT)
    ramped = SpatialMedium("Air", pressure=Linear(0.5, 1.0, 1e-3))
    with pytest.raises(CrystalError, match=r"outside medium .* varies along z"):
        run(plane, dataclasses.replace(PLATE, outside=ramped))
    with pytest.raises(CouplingError, match="not the plane's"):
        run(plane, dataclasses.replace(PLATE, outside=glass(1.3)))
    graded = SpatialMedium(material=1.3 + 0j, profile=PowerLawProfile(1e-3, 25e-6))
    with pytest.raises(CouplingError, match="not the plane's"):
        run(
            pulsed(TIGHT, medium=graded), dataclasses.replace(PLATE, outside=glass(1.3))
        )
    for share, refused in ((0.9e-4, False), (1.1e-4, True)):
        lossy = glass(1.3 * (1 + 1j * share))
        plate = dataclasses.replace(PLATE, outside=lossy)
        light = pulsed(TIGHT, medium=lossy)
        if refused:
            with pytest.raises(CouplingError, match="outside medium absorbs"):
                run(light, plate)
        else:
            run(light, plate)


def test_the_loss_is_weighed_by_the_angle_to_the_face():
    # 1 / cos^2(60 deg) = 4: a loss of 0.3e-4 counts as 1.2e-4.
    lossy = glass(1.0 + 0.3e-4j)
    plane = pulsed(LineGrid(800e-6, 64), waist=150e-6, medium=lossy)
    plate = dataclasses.replace(PLATE, outside=lossy, thickness=1e-5)
    run(plane, plate)
    with pytest.raises(CouplingError, match=r"1\.2\d\de-04"):
        run(plane, dataclasses.replace(plate, tilt=("y", math.pi / 3)))


STEEP = LineGrid(100e-6, 768)
"""A line that holds every wave of air and of glass of 1.5."""
THIN = {"thickness": 1e-6, "edge_tolerance": 1.0}
"""A plate for plane waves, which fill the window: they hardly move in it."""


def _p_wave(kappa: float, share: float) -> tuple[complex, complex]:
    """The field of a p wave whose flux is `share` of a unit wave's on the axis."""
    cos = math.sqrt(1 - kappa**2)
    return math.sqrt(share * cos), 0.0


def _on_grid(kappa: float) -> float:
    """The transverse wavenumber over k0 of the column nearest `kappa`."""
    return -float(STEEP.k_x[wave_column(STEEP, kappa)]) / K0


@filled
@pytest.mark.parametrize(("share", "refused"), [(1.01e-4, True), (0.99e-4, False)])
def test_light_that_meets_the_other_face_is_refused(share, refused):
    # A wave at 40 deg on the side away from the normal of a plate turned by 60 deg
    # makes 100 deg with it. The indices are equal, so nothing else is lost.
    plate = dataclasses.replace(
        PLATE, medium=glass(1.0), tilt=("y", math.pi / 3), **THIN
    )
    away = _on_grid(-math.sin(math.radians(40)))
    part = share / (1 - share)  # of the wave on the axis
    template = pulsed(STEEP)
    plane = waves(template, {0.0: (1.0, 0.0), away: _p_wave(away, part)})
    if refused:
        with pytest.raises(CouplingError, match="would meet its other face"):
            run(plane, plate)
    else:
        out, report = run(plane, plate)
        got = report.diagnostics["back_facing_share"]
        assert got == pytest.approx(share, rel=1e-9)
        assert report.removed == pytest.approx(share * plane.energy(), rel=1e-9)
        assert not np.any(out.samples[wave_column(STEEP, away)])
    towards = waves(template, {0.0: (1.0, 0.0), -away: _p_wave(away, part)})
    assert run(towards, plate)[1].diagnostics["back_facing_share"] == 0.0


@filled
def test_grazing_light_needs_faces_that_reflect():
    plane = pulsed(LineGrid(2e-3, 64), waist=500e-6)
    steep = dataclasses.replace(PLATE, thickness=1e-6, tilt=("y", math.radians(85)))
    with pytest.raises(CouplingError, match="grazes a face"):
        run(plane, steep)
    _, report = run(plane, dataclasses.replace(steep, face="fresnel"))
    assert report.diagnostics["grazing_share"] == pytest.approx(1.0, rel=1e-9)
    # From glass of 1.5 into 1.0 at 41.7 deg the wave grazes inside only: its cosine is
    # 0.75 outside and 0.066 inside. The faces pass 0.044 of s and 0.169 of p.
    dense, alpha = glass(1.5), math.radians(41.7)
    sine = 1.5 * math.sin(alpha)
    assert math.sqrt(1 - sine**2) < 0.1 < math.cos(alpha)
    plate = dataclasses.replace(
        PLATE, medium=glass(1.0), outside=dense, tilt=("y", alpha), **THIN
    )
    for light, passed in (((0.0, 1.0), 0.044), ((1.0, 0.0), 0.169)):
        plane = waves(pulsed(STEEP, medium=dense), {0.0: light})
        with pytest.raises(CouplingError, match="face='fresnel'"):
            run(plane, plate)
        _, report = run(plane, dataclasses.replace(plate, face="fresnel"))
        assert report.diagnostics["grazing_share"] == pytest.approx(1.0, rel=1e-12)
        kept = report.energy_out / report.energy_in
        assert kept == pytest.approx(passed, abs=5e-4)


@filled
def test_light_that_one_mode_alone_carries_is_refused():
    # From 1.8 into a crystal of 1.5 and 1.7: between the two critical angles one wave
    # propagates and the other does not.
    dense, medium = glass(1.8), uniaxial_medium(1.5, 1.7)
    template = pulsed(STEEP, medium=dense, span=(790e-9, 810e-9), fwhm=100e-15)
    steep = _on_grid(0.9)  # in units of k0, against a reach of 1.02
    assert steep < 1.0
    plate = crystal(medium, 1e-6, in_face(math.pi / 2), outside=dense)
    plate = dataclasses.replace(plate, edge_tolerance=1.0)
    # A tilt of 0.6 rad brings kappa / k0 = 0.9 to 1.6 along the face.
    angle = 0.6
    cos = math.sqrt(1.8**2 - steep**2)
    along_face = steep * math.cos(angle) + cos * math.sin(angle)
    assert 1.5 < along_face < 1.7
    plate = dataclasses.replace(plate, tilt=("y", -angle))
    for share in (0.9e-4, 1.1e-4):
        # The flux of light along y goes as cos(theta).
        field = math.sqrt(share * 1.8 / cos)
        plane = waves(template, {0.0: (0.0, 1.0), steep: (0.0, field)})
        if share > 1e-4:
            with pytest.raises(CouplingError, match="only one of its two waves"):
                run(plane, plate)
        else:
            _, report = run(plane, plate)
            known = report.diagnostics
            # Of the whole energy, not of the wave on the axis: 1 / (1 + share).
            assert known["masked_share"] == pytest.approx(share, rel=1e-3)
            assert known["totally_reflected"] == 0.0


@filled
@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
def test_total_reflection_is_a_loss(face):
    # Air between glass of 1.5: waves beyond 41.8 deg are reflected at the entrance.
    dense = glass(1.5)
    template = pulsed(STEEP, medium=dense, span=(770e-9, 830e-9))
    sines = np.linspace(-1.3, 1.3, 53)
    # Clear of grazing inside, which the reflectionless faces refuse.
    sines = sines[np.abs(np.abs(sines) - 1.0) > 0.03]
    rng = np.random.default_rng(62)
    fields = rng.normal(size=(sines.size, 2)) + 1j * rng.normal(size=(sines.size, 2))
    chosen = {
        _on_grid(sine): tuple(one) for sine, one in zip(sines, fields, strict=True)
    }
    plane = waves(template, chosen)
    plate = dataclasses.replace(PLATE, medium=glass(1.0), outside=dense, face=face)
    plate = dataclasses.replace(plate, **THIN)
    out, report = run(plane, plate)
    reflected = np.zeros(2)
    at = int(np.argmin(np.abs(plane.grid.omega - OMEGA)))
    k = float(plane.grid.omega[at]) / C
    for sine, (p, s) in chosen.items():
        kappa = sine * K0
        cos = math.sqrt(1 - (kappa / (1.5 * k)) ** 2)
        energy = abs(p) ** 2 / cos + abs(s) ** 2 * cos
        reflected += (energy, energy * (abs(kappa) > k))
    known = report.diagnostics
    share = known["totally_reflected"] / plane.energy()
    # Sums of some fifty terms, and each cosine's rounding.
    assert share == pytest.approx(reflected[1] / reflected[0], rel=1e-12)
    assert 0.1 < share < 0.6
    assert report.specified_loss == pytest.approx(
        known["totally_reflected"] + known["face_loss"], rel=1e-14
    )
    assert known["face_loss"] > 0.0 if face == "fresnel" else known["face_loss"] == 0.0
    assert report.removed == 0.0
    assert all(math.isfinite(value) for key, value in known.items() if "ref" not in key)
    assert np.all(np.isfinite(out.samples))
    assert abs(report.approximation_error) < LEDGER * plane.energy()


def test_a_central_wave_that_fails_says_why():
    dense = glass(1.8)
    plane = pulsed(TIGHT, medium=dense)
    tilted = dataclasses.replace(
        PLATE, medium=glass(1.0), outside=dense, tilt=("y", 0.8)
    )
    with pytest.raises(CrystalError, match="totally reflected"):
        run(plane, tilted)
    # 1.8 sin(1.05) = 1.56, between the crystal's 1.5 and 1.7.
    plate = crystal(
        uniaxial_medium(1.5, 1.7), 1e-5, in_face(math.pi / 2), outside=dense
    )
    with pytest.raises(CrystalError, match="only one of its two waves"):
        run(plane, dataclasses.replace(plate, tilt=("y", 1.05)))


@filled
def test_a_column_on_grazing_moves_no_energy():
    # A window of 80 wavelengths has a column at kappa = k0 exactly, where a p wave's
    # flux per field is 1 / cos(theta) with the cosine the rounding of zero.
    def lossy(stretch: float) -> tuple[ElementReport, int, float]:
        """A focus of half a wavelength, p light, in a window `stretch` as wide."""
        space = LineGrid(40 * 800e-9 * stretch, 256)
        template = pulsed(
            space, waist=5e-6, span=(770e-9, 830e-9), fwhm=60e-15, jones=(1.0, 0.0)
        )
        samples = np.zeros_like(template.samples)
        width = np.exp(-((np.asarray(space.k_x) * 0.4e-6 / 2) ** 2))
        samples[:, 0] = width[:, None] * template.samples[0, 0]
        at = int(np.argmin(np.abs(template.grid.omega - OMEGA)))
        plate = LinearPlate(
            glass(1.5), 1e-6, outside=AIR, face="fresnel", edge_tolerance=1.0
        )
        _, report = run(with_samples(template, samples), plate)
        cosine = np.sqrt(np.abs(1 - (np.asarray(space.k_x) / K0) ** 2))
        return report, at, float(np.min(cosine))

    report, at, cosine = lossy(1.0)
    assert cosine < 1e-7
    peak = np.max(report.spectrum_in)
    # No bin gains: rounding of its energy.
    assert np.min(report.spectrum_in - report.spectrum_out) >= -1e-13 * peak
    assert abs(report.approximation_error) < LEDGER * report.energy_in
    assert report.diagnostics["evanescent_energy"] > 0.0

    def loss(one: ElementReport) -> float:
        """The share that the carrier's bin loses."""
        return 1 - float(one.spectrum_out[at] / one.spectrum_in[at])

    # The loss of p light near grazing goes as the sum over columns of 1 / cos(theta),
    # which depends on where the last ones fall: over windows up to a spacing of the
    # columns wider it varies by as much as the commensurate one may differ.
    others = [loss(lossy(1 + step)[0]) for step in (0.003, 0.006, 0.01)]
    assert abs(loss(report) - others[-1]) < 1.5 * (max(others) - min(others))


def test_real_silica_is_admitted_where_it_is_clear():
    # Its index has Im n / Re n of 4e-3 at 5 um and 4e-5 at 160 nm. The band reaches
    # both; the light is at 800 nm.
    grid = FieldGrid.from_limits(0.1, 800e-9, (150e-9, 6e-6), 400e-15)
    silica = SpatialMedium(material=fused_silica())
    plate = dataclasses.replace(PLATE, medium=silica, thickness=20e-6)
    plane = pulsed(TIGHT, grid=grid)
    _, report = run(plane, plate)
    assert report.diagnostics["absorbed"] < 1e-9 * plane.energy()

    def mixed(wavelength: float) -> FieldPlane:
        """The pulse, and an equal one at another wavelength."""
        other = pulsed(TIGHT, grid=grid, wavelength=wavelength, fwhm=60e-15)
        return with_samples(plane, plane.samples + other.samples)

    # 160 nm leaves 20 um of silica with exp(-2 k d) = 0.90 of its energy.
    ultraviolet = mixed(160e-9)
    lossy = dataclasses.replace(plate, reference=20e-6 * 1.47 / C)
    _, report = run(ultraviolet, lossy)
    k = float(np.imag(silica.index(np.array([2 * math.pi * C / 160e-9])))[0])
    kept = math.exp(-2 * k * 2 * math.pi / 160e-9 * 20e-6)
    share = report.diagnostics["absorbed"] / ultraviolet.energy()
    # The absorption edge is steep across the pulse's band.
    assert share == pytest.approx((1 - kept) / 2, rel=0.1)
    with pytest.raises(CouplingError, match="plate's medium absorbs"):
        run(mixed(5e-6), plate)


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
@pytest.mark.parametrize("space", [LineGrid(10e-3, 64), RadialGrid(10e-3, 32)])
def test_an_opaque_plate_passes_exactly_nothing(space, face):
    # 1 m of the most absorbing glass that the faces admit: exp(-942) of the field.
    plane = pulsed(space, waist=2e-3)
    plate = dataclasses.replace(
        PLATE, medium=glass(1.5 + 1.2e-4j), thickness=1.0, face=face
    )
    out, report = run(plane, plate)
    assert not np.any(out.samples)
    assert report.energy_out == 0.0
    known = report.diagnostics
    assert known["transmission_slow"] == known["transmission_fast"] == 0.0
    # The bulk takes what the entrance lets in, (0.5 / 2.5)^2 = 0.04 less under Fresnel,
    # to the second order in the beam's angles, 1e-4 rad.
    entered = 1.0 if face == "reflectionless" else 0.96
    assert known["absorbed"] == pytest.approx(entered * report.energy_in, rel=1e-8)


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
@pytest.mark.parametrize("space", [FreeGrid(60e-6, 32, 60e-6, 32), LineGrid(60e-6, 64)])
def test_the_ledger_closes_obliquely(space, face):
    plane = pulsed(space, waist=12e-6, jones=(1.0, 0.5j))
    for plate in (
        dataclasses.replace(PLATE, thickness=20e-6),
        crystal(MGF2, 20e-6, along((0.3, 0.2, 1.0))),
        dataclasses.replace(PLATE, thickness=20e-6, medium=glass(1.5 + 1e-5j)),
    ):
        _, report = run(plane, dataclasses.replace(plate, face=face, tilt=("y", 0.5)))
        assert abs(report.approximation_error) < LEDGER * report.energy_in
        known = report.diagnostics
        named = known["face_loss"] + known["absorbed"] + known["totally_reflected"]
        assert report.specified_loss == named
        if face == "fresnel":
            assert known["face_loss"] > 0.04 * report.energy_in
        lossy = np.iscomplex(getattr(plate.medium, "material", 1.0))
        assert (known["absorbed"] > 0.0) == bool(lossy)


# ------------------------------------------------------------------------ the frame


def test_a_plate_after_a_mirror():
    # A fold about y images x: the plate behind it does to the turned plane what the
    # imaged plate does in front, axis and tilt mirrored.
    fold = Mirror(1.0, -1.0, (0, 0, 1), (1, 0, 0), (0, 1, 0))
    plane = pulsed(
        FreeGrid(400e-6, 32, 400e-6, 32), jones=(1.0, 0.6j), waist=100e-6, trange=1e-12
    )
    axis = (0.5, 0.3, 0.8)
    behind = crystal(CALCITE, 0.2e-3, along(axis), tilt=("y", 0.3))
    front = crystal(CALCITE, 0.2e-3, along((-axis[0], *axis[1:])), tilt=("y", -0.3))
    after, _ = transport(plane, [fold, behind])
    before, _ = transport(plane, [front, fold])
    # The Nyquist column of x has no image on the grid (Mirror).
    k_x = np.tile(free_grid(plane).k_x, 32)
    paired = np.abs(k_x) < 0.999 * np.max(np.abs(k_x))
    # The transfer's rounding, on phases of 3e3 rad.
    np.testing.assert_allclose(
        after.samples[paired],
        before.samples[paired],
        rtol=0,
        atol=1e-12 * np.max(np.abs(plane.samples)),
    )
    assert after.geometry.held == pytest.approx(before.geometry.held, abs=1e-18)
    # "x" is the plane's own axis: it stays the extraordinary one behind the fold.
    named = crystal(CALCITE, 1e-5, in_face(0.0), reference="x")
    _, report = transport(plane, [fold, named])
    known = report.elements[1].diagnostics
    assert known["reference_branch"] == 1.0
    assert known["reference_share"] == pytest.approx(1.0, rel=1e-12)


def test_one_plate_has_one_label():
    plane = pulsed(LineGrid(400e-6, 32))
    groups = [
        [("y", 0.3), ((0.0, 1.0), 0.3), ((0.0, 3.0), 0.3), ((-0.0, -1.0), -0.3)],
        [None, ("y", 0.0), ("x", -0.0)],
    ]
    labels = []
    for tilts in groups:
        first, *others = (
            run(plane, dataclasses.replace(PLATE, tilt=tilt)) for tilt in tilts
        )
        labels.append(first[1].element)
        for out, report in others:
            assert report.element == first[1].element
            np.testing.assert_array_equal(out.samples, first[0].samples)
    assert labels == [
        "LinearPlate(BK7, d=0.001 m, tilt=0.3 rad about (0, 1), reflectionless, "
        "reference=slow)",
        "LinearPlate(BK7, d=0.001 m, reflectionless, reference=slow)",
    ]
    assert dataclasses.replace(PLATE, tilt=("x", -0.2)).tilt == ((1.0, 0.0), -0.2)
    assert dataclasses.replace(PLATE, tilt=((-3.0, -4.0), 0.2)).tilt == (
        (0.6, 0.8),
        -0.2,
    )


def test_a_label_says_where_the_beam_was_moved():
    # Held or in the window the light is the same, and re-centred it is not.
    plane = pulsed(LineGrid(800e-6, 64), waist=100e-6)
    labels = [
        run(plane, dataclasses.replace(PLATE, tilt=("y", 0.3), displacement=one))[1]
        for one in ("origin", "window", "recentre")
    ]
    kept, window, moved = (one.element for one in labels)
    assert kept == window
    assert moved == f"{kept[:-1]}, displacement=recentre)"


def test_a_label_says_what_light_was_left_out():
    plane = pulsed(LineGrid(800e-6, 64), waist=100e-6)
    whole, floored = (
        run(plane, dataclasses.replace(PLATE, content_floor=floor))[1].element
        for floor in (0.0, 1e-5)
    )
    assert floored == f"{whole[:-1]}, content_floor=1e-05)"


def test_a_grid_referred_to_a_wavelength_beyond_the_models_is_named():
    # All the light, at 400 nm, is inside the crystal's range; the reference is not.
    ordinary, extraordinary = (
        sellmeier(name, (n * n - 1.0, 0.0), longest=6e-7)
        for name, n in (("o", 1.6), ("e", 1.5))
    )
    inside = uniaxial_medium(ordinary, extraordinary)
    plane = pulsed(TIGHT, wavelength=400e-9, span=(350e-9, 1100e-9))
    with pytest.raises(
        CrystalError, match="reference wavelength, 800 nm, is outside the range"
    ):
        run(plane, crystal(inside, 1e-4, in_face(0.0)))


def test_a_label_names_the_material_and_its_axes():
    plane = pulsed(LineGrid(400e-6, 32), trange=1e-12)
    uniaxial = crystal(CALCITE, 1e-4, along((1.0, 0.0, 1.0)), face="fresnel")
    biaxial = crystal(BIAXIAL, 1e-4, along((0.3, 0.2, 1.0)), reference=5e-13)
    argon = SpatialMedium("Ar", pressure=1.0)
    cell = dataclasses.replace(PLATE, medium=argon)
    index = dataclasses.replace(PLATE, medium=glass(1.5))
    names = [run(plane, one)[1].element for one in (uniaxial, biaxial, cell, index)]
    assert "calcite o/calcite e, optic axis (0.707107, 0, 0.707107)" in names[0]
    assert re.search(r"axis 1 \(.*\), axis 3 \(0\.28.*\), d=", names[1])
    assert "reference=5e-13 s" in names[1]
    assert names[2].startswith("LinearPlate(Ar, d=")
    assert names[3].startswith("LinearPlate(n=1.5, d=")


# ------------------------------------------------------------------------ the report

RADIAL_NAMES = ("walkoff_over_radius", "light_share")
PER_MODE = ("group_delay", "transmission", "round_trip_delay")
KEYS = {
    *(f"{name}_{mode}" for name in PER_MODE for mode in SLOW_FAST),
    *(f"displacement_{mode}_{axis}" for mode in SLOW_FAST for axis in "xy"),
    *("reference_branch", "reference_share", "delay_removed", "phase_removed"),
    *("branch_kink_delay", "branch_kink_shift", "axial_advance"),
    *(
        f"{name}_{axis}"
        for name in ("translation", "held_shift", "side_shift", "recentred")
        for axis in "xy"
    ),
    *("face_loss", "absorbed", "totally_reflected", "out_of_range_energy"),
    *("floor_energy", "evanescent_energy", "back_facing_share", "grazing_share"),
    *("masked_share", "wrap_share_space", "delay_wrap_share"),
    *("shift_wrap_share_x", "shift_wrap_share_y", "edge_share", "solved_samples"),
    *("component_energy_in", "component_energy_out"),
}
RADIAL_KEYS = {
    *("radial_error_estimate", "radial_azimuths"),
    *(f"{name}_{mode}" for name in RADIAL_NAMES for mode in SLOW_FAST),
}


@pytest.mark.parametrize("space", [FreeGrid(200e-6, 32, 200e-6, 32), TIGHT])
def test_the_report_lists_every_key(space):
    plane = pulsed(space)
    _, report = run(plane, dataclasses.replace(PLATE, tilt=("y", 0.2)))
    known = report.diagnostics
    assert set(known) == KEYS
    assert all(type(value) is float for value in known.values())
    assert known["solved_samples"] == np.count_nonzero(np.any(plane.samples, axis=1))
    # "slow" names no polarisation.
    assert [key for key in KEYS if math.isnan(known[key])] == ["reference_share"]
    assert known["reference_branch"] == 0.0
    stated = dataclasses.replace(PLATE, reference=5e-12)
    known = run(plane, stated)[1].diagnostics
    assert known["delay_removed"] == 5e-12
    assert known["phase_removed"] == 0.0
    assert math.isnan(known["reference_branch"])


def test_a_degenerate_report_equals_itself(tmp_path):
    plane, plate = _on_an_optic_axis()
    # Constant indices put both roots at 1.6 omega / c on the axis.
    plate = dataclasses.replace(plate, reference=1.6e-3 / C, displacement="window")
    (out, first), (_, second) = run(plane, plate), run(plane, plate)
    known = first.diagnostics
    # The cone's angle for indices 1.5, 1.6 and 1.7 (SEP 62 section 4.7).
    assert known["branch_kink_shift"] == pytest.approx(0.125, abs=1e-3)
    for key in KEYS:
        if key.startswith((*PER_MODE, "displacement")):
            assert math.isnan(known[key])
    # Light on the axis spreads round a cone whose axis lies between the modes' rays.
    assert math.isfinite(known["side_shift_x"])
    # NaN is not equal to itself, but one NaN object is.
    assert dict(first.diagnostics) == dict(second.diagnostics)
    # A file holds no live medium.
    metric = dataclasses.replace(out.metric, flux=None)
    bare = dataclasses.replace(out, medium=None, metric=metric)
    save_field_plane(bare, tmp_path / "plane.h5")
    back = load_field_plane(tmp_path / "plane.h5")
    assert back.provenance == out.provenance
    assert first.element in back.provenance.history[-1]


@pytest.mark.parametrize("medium", [CALCITE, BIAXIAL, GLASS])
def test_the_thread_count_changes_nothing(medium, monkeypatch):
    monkeypatch.setattr("solprop._process.PARALLEL_BYTES", 1)
    monkeypatch.setattr("solprop.coupling.plate._BLOCK", 1000)
    orientation = None if medium is GLASS else along((0.3, 0.2, 1.0))
    plate = LinearPlate(
        medium, 1e-4, outside=AIR, face="fresnel", orientation=orientation
    )
    plane = pulsed(FreeGrid(200e-6, 32, 200e-6, 32), jones=(1.0, 0.4j))
    results = []
    for threads in ("1", "4"):
        monkeypatch.setenv("SOLPROP_THREADS", threads)
        results.append(run(plane, plate))
    (one, first), (four, second) = results
    np.testing.assert_array_equal(one.samples, four.samples)
    assert dict(first.diagnostics) == dict(second.diagnostics)
    assert first.energy_out == second.energy_out


# -------------------------------------------------------------------- a radial plane

RINGS = RadialGrid(200e-6, 32)


def test_a_waveplate_on_the_first_ring():
    # The ring lies at 6e-5 rad, whose square over the 260 rad of the plate is 1e-6.
    plane = pulsed(RadialGrid(5e-3, 32), waist=1.5e-3)
    n_o, n_e = (index_at(MGF2.permittivity[i]) for i in (0, 2))
    d, psi = 0.5 * 800e-9 / (n_e - n_o), math.radians(22.5)
    plate = crystal(MGF2, d, in_face(psi))
    out, report = run(plane, plate)
    lit = np.abs(plane.samples[0, 0]) > 0
    omega = np.asarray(plane.grid.omega)[lit]
    slow, fast = (
        np.exp(1j * d * omega / C * np.real(MGF2.permittivity[i].index(omega)))
        for i in (2, 0)
    )
    cos, sin = math.cos(psi), math.sin(psi)
    expected = [cos**2 * slow + sin**2 * fast, cos * sin * (slow - fast)]
    got = restored(out, report)[0][:, lit] / plane.samples[0, 0, lit]
    np.testing.assert_allclose(got, expected, rtol=0, atol=2e-6)
    # Light along x is 85 % in one mode at 22.5 degrees, and all in it at 0.
    named = dataclasses.replace(plate, reference="x")
    with pytest.raises(CrystalError, match=r"85\.4 %"):
        run(plane, named)
    run(plane, dataclasses.replace(named, orientation=in_face(0.0)))


def test_a_radial_plane_holds_no_shift():
    plane = pulsed(RINGS)
    with pytest.raises(CouplingError, match=r"tilted plate .* Cartesian"):
        run(plane, dataclasses.replace(PLATE, tilt=("y", 0.1)))
    geometry = dataclasses.replace(plane.geometry, held=(1e-6, 0.0))
    with pytest.raises(CouplingError, match=r"held shift .* Cartesian"):
        run(dataclasses.replace(plane, geometry=geometry), PLATE)
    # An oblique cut walks the beam off by 11 um: said, and neither held nor applied.
    plate = crystal(CALCITE, 0.1e-3, along((1.0, 0.0, 1.0)), reference="fast")
    results = []
    for mode in ("origin", "window", "recentre"):
        with pytest.warns(RadialPlateWarning, match=r"walk-off 0\.\d+ rms radii"):
            results.append(run(plane, dataclasses.replace(plate, displacement=mode)))
    for out, report in results:
        assert out.geometry.held == (0.0, 0.0)
        np.testing.assert_array_equal(out.samples, results[0][0].samples)
        known = report.diagnostics
        assert abs(known["displacement_fast_x"]) > 1e-5
        for name in ("held_shift", "side_shift", "recentred"):
            assert known[f"{name}_x"] == known[f"{name}_y"] == 0.0


def test_a_radial_plane_reports_its_error():
    plane = pulsed(RINGS)
    plate = crystal(CALCITE, 0.1e-3, along((1.0, 0.0, 1.0)))
    with pytest.warns(RadialPlateWarning):
        _, report = run(plane, plate)
    known = report.diagnostics
    assert set(known) == KEYS | RADIAL_KEYS
    assert all(type(value) is float for value in known.values())
    lit = np.count_nonzero(np.any(plane.samples, axis=1))
    assert known["solved_samples"] == lit * known["radial_azimuths"]
    # The extraordinary wave, the fast one, takes the light along x. The rms radius of
    # a beam at its waist is w / sqrt(2); its spectrum is even in the pulse's band.
    moved = abs(known["displacement_fast_x"])
    walk = moved / (40e-6 / math.sqrt(2))
    assert known["walkoff_over_radius_fast"] == pytest.approx(walk, rel=1e-2)
    assert known["light_share_fast"] == pytest.approx(1.0, abs=1e-6)
    assert known["walkoff_over_radius_slow"] == 0.0
    # The error is the walk-off over the waist, to the astigmatism of the wave.
    assert known["radial_error_estimate"] == pytest.approx(moved / 40e-6, rel=5e-2)
    # A level above it is silent, and warnings are errors here.
    _, quiet = run(plane, dataclasses.replace(plate, warning_level=1.0))
    assert quiet.diagnostics["radial_error_estimate"] == known["radial_error_estimate"]
    # Glass keeps the field axisymmetric.
    _, glassy = run(plane, PLATE)
    assert glassy.diagnostics["radial_error_estimate"] < 1e-12


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
def test_the_ledger_closes_on_rings(face):
    plane = pulsed(RadialGrid(60e-6, 32), waist=12e-6, jones=(1.0, 0.5j))
    for medium, orientation in (
        (GLASS, None),
        (MGF2, along((0.3, 0.2, 1.0))),
        (glass(1.5 + 1e-5j), None),
    ):
        plate = LinearPlate(
            medium,
            20e-6,
            outside=AIR,
            face=face,
            orientation=orientation,
            warning_level=1.0,
        )
        _, report = run(plane, plate)
        assert abs(report.approximation_error) < LEDGER * report.energy_in
        known = report.diagnostics
        named = known["face_loss"] + known["absorbed"] + known["totally_reflected"]
        assert report.specified_loss == named
        assert (known["face_loss"] > 0.03 * report.energy_in) == (face == "fresnel")
        lossy = np.iscomplex(getattr(medium, "material", 1.0))
        assert (known["absorbed"] > 0.0) == bool(lossy)


@pytest.mark.parametrize("windows", [1.0, 0.0, 0.4])
def test_rings_count_the_light_that_leaves_in_time(windows):
    # As the Cartesian plane does, message and all: the beam is nearly collimated. The
    # slow mode comes that many windows after the delay removed, and the fast one the
    # rest of a window and a half before it. At 0.4 only one of the two leaves.
    light, axis = 0.3, 0.8
    jones = (math.cos(light), math.sin(light))
    said, shares = [], []
    for space in (RINGS, FreeGrid(200e-6, 32, 200e-6, 32)):
        plane = pulsed(space, jones=jones)
        d = 1.5 * C * period(plane) / SPLIT
        plate = crystal(
            CALCITE,
            d,
            in_face(axis),
            reference=d * group_index(CALCITE_O) / C - windows * period(plane),
            displacement="window",
            warning_level=1.0,
        )
        with pytest.warns(WindowDelayWarning) as caught:
            _, report = run(plane, plate)
        said.append(re.findall(r"near (\S+) nm, by (\S+) s", str(caught[0].message))[0])
        shares.append(report.diagnostics["delay_wrap_share"])
    # The two quadratures of one beam.
    assert shares[0] == pytest.approx(shares[1], abs=1e-3)
    assert float(said[0][0]) == pytest.approx(float(said[1][0]), rel=1e-2)
    assert float(said[0][1]) == pytest.approx(float(said[1][1]), rel=1e-2)


def test_rings_of_one_bin_have_no_delay_to_count():
    plane = pulsed(RINGS)
    samples = np.array(plane.samples)
    at = int(np.argmax(np.abs(samples[0, 0])))
    samples[:, :, np.arange(samples.shape[2]) != at] = 0.0
    out, report = run(with_samples(plane, samples), crystal(MGF2, 1e-5, in_face(0.0)))
    assert report.energy_out == pytest.approx(report.energy_in, rel=LEDGER)
    assert np.flatnonzero(np.any(out.samples, axis=(0, 1))).tolist() == [at]


@filled
def test_rings_drop_what_is_not_solved_and_say_how_much():
    # Every other bin holds only a y seed at 1e-14 of the energy.
    plane = pulsed(RINGS, jones=(1.0, 1e-7))
    samples = np.array(plane.samples)
    samples[:, 0, ::2] = 0.0
    plane = with_samples(plane, samples)
    plate = crystal(MGF2, 1e-5, in_face(0.0), content_floor=1e-12, warning_level=1.0)
    out, report = run(plane, plate)
    assert not np.any(out.samples[:, :, ::2])
    assert 0.0 < report.diagnostics["floor_energy"] < 1e-9 * plane.energy()
    assert report.removed == report.diagnostics["floor_energy"]


# ------------------------------------------------------------------- what is not solved


@filled
def test_a_crystal_drops_dust_outside_its_range_and_refuses_light():
    plane = pulsed(TIGHT, jones=(1.0, 1.0))
    wavelength = 2 * np.pi * C / np.asarray(plane.grid.omega)
    power = np.sum(np.abs(plane.samples) ** 2, axis=(0, 1))
    longest = 1.02 * float(wavelength[np.argmax(power)])
    short = uniaxial_medium(
        dataclasses.replace(CALCITE_O, wavelength_range=(2e-7, longest)),
        dataclasses.replace(CALCITE_E, wavelength_range=(2e-7, longest)),
    )
    plate = crystal(short, 1e-5, in_face(0.0))
    beyond = (wavelength > longest) & (power > 0)
    samples = np.array(plane.samples)
    peak = np.max(np.abs(samples))
    samples[:, :, beyond] *= 1e-8 * peak / np.max(np.abs(samples[:, :, beyond]))
    out, report = run(with_samples(plane, samples), plate)
    known = report.diagnostics
    assert not np.any(out.samples[:, :, beyond])
    assert known["out_of_range_energy"] == report.removed > 0.0
    whole, _ = run(
        with_samples(plane, samples), dataclasses.replace(plate, medium=CALCITE)
    )
    np.testing.assert_array_equal(
        out.samples[:, :, ~beyond], whole.samples[:, :, ~beyond]
    )
    samples[:, :, beyond] *= 1e4
    strong = with_samples(plane, samples)
    with pytest.raises(CrystalError, match="outside its model's range") as refused:
        run(strong, plate)
    text = str(refused.value)
    assert text.startswith(f"transport[0]: {report.element}: ")
    _, eased = run(strong, dataclasses.replace(plate, content_floor=_offered(text)))
    known = eased.diagnostics
    assert eased.removed == known["out_of_range_energy"] + known["floor_energy"]
    # The share that the refusal gave, to its four digits.
    share = float(re.findall(r"(\S+) of the energy lies", text)[0])
    assert known["out_of_range_energy"] == pytest.approx(
        share * strong.energy(), rel=1e-3
    )


def _offered(text: str) -> float:
    """The content floor that a message offers."""
    return float(re.findall(r"content_floor=([0-9.e-]+)", text)[0])


CLEAR = SpatialMedium(dataclasses.replace(BK7, wavelength_range=(1e-7, 2e-5)))
"""BK7's formula, held to be valid all over: it gives no real index past 8.5 um."""


def _with_a_far_colour(space, medium: SpatialMedium, level: float) -> FieldPlane:
    """An 800 nm pulse, and `level` of its strongest sample's energy near 9 um."""
    grid = FieldGrid.from_limits(0.1, 800e-9, (200e-9, 5e-6), 400e-15)
    plane = pulsed(space, waist=60e-6, grid=grid, medium=medium)
    samples = np.array(plane.samples)
    strength = np.sum(np.abs(samples) ** 2, axis=1)
    strength *= space.spectral_weights[:, None]
    column, peak = np.unravel_index(np.argmax(strength), strength.shape)
    far = int(np.argmin(np.abs(np.asarray(grid.omega) - 2 * np.pi * C / 9.03e-6)))
    # One wave, that of the strongest sample. What the outside medium has no index for
    # is weighed at an index of one, and the peak at its own.
    index = float(np.real(medium.index(np.asarray(grid.omega)[[peak]]))[0])
    samples[:, :, far] = 0.0
    samples[column, :, far] = np.sqrt(level * index) * samples[column, :, peak]
    return with_samples(plane, samples)


@filled
@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
@pytest.mark.parametrize("side", ["plate", "outside"])
@pytest.mark.parametrize(
    "space",
    [FreeGrid(300e-6, 24, 300e-6, 24), LineGrid(300e-6, 64), RadialGrid(300e-6, 32)],
)
def test_colours_without_a_real_index_are_dropped_or_refused(space, side, face):
    medium, outside = (CLEAR, AIR) if side == "plate" else (glass(1.3), CLEAR)
    plate = LinearPlate(medium, 1e-4, outside=outside, face=face)
    assert not np.real(CLEAR.index(np.array([2 * np.pi * C / 9.03e-6])))[0] > 0.0
    for level in (0.0, 0.95e-12):
        plane = _with_a_far_colour(space, outside, level)
        out, report = run(plane, plate)
        far = 2 * np.pi * C / np.where(plane.grid.omega > 0, plane.grid.omega, 1.0)
        assert not np.any(out.samples[:, :, (far > 8.5e-6) & (far < 1e-5)])
        dropped = report.diagnostics["out_of_range_energy"]
        assert (dropped > 0.0) == bool(level) or side == "plate"
        assert dropped < 1e-12 * plane.energy()
        # A field with no index outside carries no flux, and is not in the account.
        assert report.removed == (dropped if side == "plate" else 0.0)
        assert abs(report.approximation_error) < LEDGER * plane.energy()
    # A ring's wave is a degree or two off the axis at 9 um: 5 % is ample for that.
    for level in (1.05e-12, 1e-5):
        plane = _with_a_far_colour(space, outside, level)
        with pytest.raises(CrystalError, match=r"no real index there") as refused:
            run(plane, plate)
        text = str(refused.value)
        assert "9035 nm" in text
        assert ("the outside medium" in text) == (side == "outside")
        run(plane, dataclasses.replace(plate, content_floor=_offered(text)))


@filled
def test_no_floor_is_offered_that_would_cut_the_beam():
    # A floor of 1e-3 cuts a beam's wings so that it no longer fits its window.
    plate = LinearPlate(CLEAR, 1e-4, outside=AIR, face="fresnel")
    for level, offered in ((0.9e-4, True), (1.1e-4, False), (1.0, False)):
        plane = _with_a_far_colour(FreeGrid(300e-6, 24, 300e-6, 24), AIR, level)
        with pytest.raises(CrystalError, match="no real index there") as refused:
            run(plane, plate)
        text = str(refused.value)
        assert ("content_floor" in text) == offered
        assert ("the beam's own weak waves" in text) == offered
        if offered:
            run(plane, dataclasses.replace(plate, content_floor=_offered(text)))


@dataclasses.dataclass(frozen=True, eq=False)
class _TabulatedGlass(GlassIndex):
    """An index of 1.5 up to 860 nm, and none beyond."""

    name: str = "a table"
    source: str = "a table for a test"
    wavelength_range: tuple[float, float] = (1e-7, 2e-5)
    citation: str = "none"

    def _index_and_derivative(self, omega):
        known = omega > 2 * np.pi * C / 860e-9
        return np.where(known, 1.5 + 0j, np.nan), np.where(known, 0j, np.nan)


def test_an_index_that_is_not_a_number_is_none():
    grid = FieldGrid.from_limits(0.1, 800e-9, (400e-9, 2e-6), 400e-15)
    plane = pulsed(TIGHT, grid=grid)
    plate = LinearPlate(
        SpatialMedium(_TabulatedGlass()),
        1e-5,
        outside=AIR,
        face="fresnel",
    )
    with pytest.raises(CrystalError, match="no real index there") as refused:
        run(plane, plate)
    floor = _offered(str(refused.value))
    out, report = run(plane, dataclasses.replace(plate, content_floor=floor))
    beyond = np.abs(np.asarray(plane.grid.omega)) < 2 * np.pi * C / 860e-9
    assert not np.any(out.samples[:, :, beyond])
    assert report.diagnostics["out_of_range_energy"] > 0.0


def test_a_bin_without_an_index_does_not_repeat_the_medium_s_warnings():
    # The glass warns of its range with the band asked for in the text, so that asking
    # bin by bin would give a new warning for each of the lit bins.
    grid = FieldGrid.from_limits(0.1, 800e-9, (400e-9, 2e-6), 400e-15)
    plane = pulsed(TIGHT, grid=grid)
    glassy = SpatialMedium(_TabulatedGlass(wavelength_range=(5e-7, 8.5e-7)))
    plate = LinearPlate(glassy, 1e-5, outside=AIR, face="fresnel", content_floor=1e-3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        run(plane, plate)
    ranges = [one for one in caught if one.category is MaterialRangeWarning]
    # One for the whole band, and one each for the bins that are left.
    assert len(ranges) == len(caught) <= 3
    assert "spans" in str(ranges[0].message)


@filled
def test_a_content_floor_drops_weak_light_and_says_how_much():
    # Every other bin holds only a y seed at 1e-14 of the energy.
    plane = pulsed(TIGHT, jones=(1.0, 1e-7))
    samples = np.array(plane.samples)
    samples[:, 0, ::2] = 0.0
    plane = with_samples(plane, samples)
    plate = crystal(MGF2, 1e-4, in_face(0.0))
    seed = np.sum(np.abs(samples[:, 1, ::2]) ** 2)
    kept, report = run(plane, plate)
    # A lossless plate, to rounding.
    assert np.sum(np.abs(kept.samples[:, 1, ::2]) ** 2) == pytest.approx(seed, rel=1e-9)
    assert report.diagnostics["floor_energy"] == 0.0
    lost, report = run(plane, dataclasses.replace(plate, content_floor=1e-12))
    assert not np.any(lost.samples[:, 1, ::2])
    assert 0.0 < report.diagnostics["floor_energy"] < 1e-9 * plane.energy()
    assert report.removed == report.diagnostics["floor_energy"]


@pytest.mark.parametrize(
    "space", [FreeGrid(200e-6, 16, 200e-6, 16), TIGHT, RadialGrid(200e-6, 16)]
)
def test_an_empty_plane_passes(space):
    plane = pulsed(space)
    dark = with_samples(plane, np.zeros_like(plane.samples))
    tilt = None if isinstance(space, RadialGrid) else ("y", 0.2)
    plate = crystal(CALCITE, 1e-4, along((1.0, 0.0, 1.0)), tilt=tilt)
    for one in (plate, PLATE):
        out, report = run(dark, one)
        assert not np.any(out.samples)
        assert report.energy_out == report.diagnostics["solved_samples"] == 0.0
        assert out.geometry.z == report.diagnostics["axial_advance"]


# ---------------------------------------------------------------------- construction


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"thickness": 0.0}, "thickness"),
        ({"orientation": in_face(0.0)}, "takes no orientation"),
        ({"medium": CALCITE}, "needs its orientation"),
        ({"tilt": ((0.0, 0.0), 0.1)}, "tilt axis"),
        ({"tilt": ("y", math.pi / 2)}, "tilt angle"),
        ({"reference": math.nan}, "reference"),
        ({"reference": True}, "reference"),
        ({"content_floor": -1.0}, "content_floor"),
        ({"content_floor": 1.0}, "content_floor"),
        ({"edge_tolerance": 0.0}, "edge_tolerance"),
        ({"warning_level": 0.0}, "warning_level"),
    ],
)
def test_a_plate_that_is_none_is_refused(change, said):
    with pytest.raises((CouplingError, CrystalError), match=said):
        dataclasses.replace(PLATE, **change)


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"face": "painted"}, "face"),
        ({"tilt": ("z", 0.1)}, "tilt axis"),
        ({"reference": "ordinary"}, "reference"),
        ({"displacement": "nowhere"}, "displacement"),
    ],
)
def test_a_choice_that_is_none_is_refused(change, said):
    # The literal annotations refuse these first when the runtime checks are on.
    (name,) = change
    refusal, match = (
        (TypeCheckError, f"parameter '{name}'") if TYPECHECKED else (CrystalError, said)
    )
    with pytest.raises(refusal, match=match):
        dataclasses.replace(PLATE, **change)


def test_a_line_takes_a_tilt_about_y_only():
    plane = pulsed(TIGHT)
    # y to rounding is y, and x to rounding is x.
    for turn, name in ((math.pi / 2, "y"), (0.0, "x"), (math.pi, "x")):
        axis = (math.cos(turn), math.sin(turn))
        sign = -1.0 if turn == math.pi else 1.0
        named = dataclasses.replace(PLATE, tilt=(name, sign * 0.1))
        assert dataclasses.replace(PLATE, tilt=(axis, 0.1)).tilt == named.tilt
    run(plane, dataclasses.replace(PLATE, tilt=((math.cos(math.pi / 2), 1.0), 0.1)))
    for axis in ("x", (1.0, 1.0)):
        with pytest.raises(CouplingError, match="about y only"):
            run(plane, dataclasses.replace(PLATE, tilt=(axis, 0.1)))


@filled
def test_an_output_at_the_window_s_edge_is_refused():
    # Diffraction in 60 mm of glass spreads a 40 um beam to 0.25 mm.
    plane = pulsed(LineGrid(200e-6, 64), trange=1.2e-12)
    with pytest.raises(CouplingError, match=r"outer band.*wider window"):
        run(plane, dataclasses.replace(PLATE, thickness=60e-3, medium=glass(1.5)))
