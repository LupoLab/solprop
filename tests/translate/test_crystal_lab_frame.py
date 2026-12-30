# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Field planes launched into a crystal at their position and time (SEP 62 4.8).

The run's transverse axis is the first plane member's path axis and its time origin that
member's reference. Each plane member enters at its held shift plus its path origin's
offset, later by its reference's delay less the first's, and any other member at its
requested position and time. The crystal is a zero-tensor BBO on a line of 128 columns
or a small Cartesian grid. Positions and times are read from the stored (kernel)
amplitudes by their inverse transforms, and phases against factors written out here.
"""

import dataclasses
import functools
import math
import re

import numpy as np
import pytest
from optmat.solid.models.registry import default_model

from crystal_route_cases import THRESHOLDS
from plate_cases import BK7, GLASS, index_at
from solprop import fourier
from solprop.constants import C
from solprop.coupling import (
    Alignment,
    Attenuator,
    FieldPlane,
    FreeSpace,
    LinearPlate,
    Mirror,
    PlaneGeometry,
    PlaneReference,
    ThinLens,
    regrid,
    transport,
)
from solprop.coupling.moves import delayed_shares
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
)
from solprop.crystal.face import Face
from solprop.exceptions import TranslationError
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, TimeGrid
from solprop.physdata import OptmatGlass
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.translate.crystal_envelope import moved_grid
from solprop.translate.crystal_launch import crystal_launch_state

AIR = SpatialMedium(material=1.0 + 0j)
FACE = Face(AIR, "reflectionless")
GRID = FieldGrid.from_limits(1e-3, 800e-9, (650e-9, 1.0e-6), 1e-12)
"""A 1 ps window (collar beyond +-0.5 ps) with a period of 1.480 ps."""
ENVELOPE = moved_grid(EnvelopeGrid.from_limits(1e-3, 800e-9, (650e-9, 1.0e-6), 1e-12))
SPACE = LineGrid(1.2e-3, 128)
"""A line of period 2.4 mm, its outer band beyond 0.9 of the half-width."""
CARTESIAN = FreeGrid(600e-6, 32, 600e-6, 32)
ORIENTATION = CrystalOrientation.from_wave_normal(math.radians(29.0), 0.0)
FRAME = CrystalFrame.branch("ordinary", wavelength=800e-9)
WAIST = 150e-6
SHIFT = 185.76e-6
"""The displacement of a beam by 1 mm of BK7 at 0.5 rad, m (SEP 62 V26)."""
FS = 1e-15

ROUNDING = 1e-13
"""The relative rounding of a state formed by one transform each way."""


def _bbo(d: np.ndarray | None = None) -> CrystalMedium:
    """BBO, without a tensor unless one is given."""
    ordinary, extraordinary = (
        OptmatGlass.from_model(default_model("BBO", axis=axis)) for axis in "oe"
    )
    return CrystalMedium.uniaxial(
        ordinary=ordinary,
        extraordinary=extraordinary,
        chi2=np.zeros((3, 6)) if d is None else d,
        form="d",
        source="a test value",
        symmetry_tolerance=1e-12,
    )


BBO = _bbo()


def _pulse(**changes) -> GaussianPulse:
    base = GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-6)
    return dataclasses.replace(base, **changes)


def _signal(
    geometry: PlaneGeometry | None = None,
    reference: PlaneReference | None = None,
    *,
    grid: TimeGrid = GRID,
    space: FreeGrid = SPACE,
    beam: SpatialPulse | None = None,
) -> FieldPlane:
    """A beam's plane in air, polarised along x unless `beam` says otherwise."""
    return FieldPlane.from_pulse(
        SpatialPulse(_pulse(), WAIST, jones=(1.0, 0.0)) if beam is None else beam,
        grid,
        PlaneGeometry(0.0) if geometry is None else geometry,
        space=space,
        medium=AIR,
        reference=reference,
    )


def _at(x: float, y: float = 0.0, z: float = 0.0) -> PlaneGeometry:
    return PlaneGeometry(0.0, origin=(x, y, z))


def _held(x: float, y: float = 0.0) -> PlaneGeometry:
    return PlaneGeometry(0.0, held=(x, y))


def _pump(**changes) -> CrystalLaunch:
    """A beam from outside, on the run's axis at normal incidence."""
    return CrystalLaunch.external(
        SpatialPulse(_pulse(**changes), WAIST), angle=(0.0, 0.0), polarisation="s"
    )


def _realise(
    launch: CrystalLaunch,
    *,
    grid: TimeGrid = GRID,
    space: FreeGrid = SPACE,
    orientation: CrystalOrientation = ORIENTATION,
    entrance: Face | None = FACE,
    budget: float = 0.0,
):
    return crystal_launch_state(
        launch,
        grid,
        space,
        BBO,
        orientation,
        frame=FRAME,
        thresholds=THRESHOLDS,
        launch_budget=budget,
        entrance=entrance,
    )[0]


def _launched(*planes: FieldPlane, **run) -> np.ndarray:
    """The state of the planes' launch, in order."""
    launch = functools.reduce(
        CrystalLaunch.__add__, [CrystalLaunch.plane(plane) for plane in planes]
    )
    return _realise(launch, **run).state


def _centroid(state: np.ndarray, space: FreeGrid = SPACE) -> tuple[float, float]:
    """The centroid of ``|a|^2`` over the nodes, m."""
    cube = state.reshape(space.n_y, space.n_x, -1)
    weight = np.sum(np.abs(np.fft.ifft2(cube, axes=(0, 1))) ** 2, axis=2)
    x, y = np.sum(weight, axis=0) @ space.x, np.sum(weight, axis=1) @ space.y
    return float(x / np.sum(weight)), float(y / np.sum(weight))


def _arrival(state: np.ndarray, grid: TimeGrid = GRID) -> float:
    """The centroid of the cycle-averaged power in time, s."""
    waves = fourier.inverse(state, kind=grid.kind)
    if grid.kind == "field":
        waves = fourier.analytic_signal(np.real(waves))
    power = np.sum(np.abs(waves) ** 2, axis=(0, 1))
    return float(power @ np.asarray(grid.t) / np.sum(power))


def _relative(given: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(given - reference) / np.linalg.norm(reference))


# --- Time and phase -----------------------------------------------------------------


@pytest.mark.medium
@pytest.mark.parametrize("grid", [GRID, ENVELOPE], ids=["field", "envelope"])
def test_two_planes_meet_at_their_true_delay_and_phase(grid):
    # Equal pulses at the centre of their windows, B's written 40 fs on from A's: record
    # time t happened at t + 40 fs, so B arrives 40 fs later than A. In the kernel's
    # convention, the conjugate of the optics one, a later pulse has the factor
    # exp(-i omega tau), at the absolute frequency on both grids. Of the phases each
    # takes its own whole one, whichever is first: a crystal's light depends on it.
    later, turned, first = 40 * FS, 0.7, 0.3
    a = _signal(reference=PlaneReference(first), grid=grid)
    b = _signal(reference=PlaneReference(turned, later), grid=grid)
    bare = _launched(_signal(grid=grid), grid=grid)
    delayed = np.exp(-1j * np.asarray(grid.omega) * later)
    alone = _launched(a, grid=grid)
    assert _relative(alone, bare * np.exp(-1j * first)) < ROUNDING
    second = _launched(a, b, grid=grid) - alone
    # The centroid's error is the pulse's tail at the window's end.
    assert _arrival(alone, grid) == pytest.approx(0.0, abs=1e-3 * FS)
    assert _arrival(second, grid) == pytest.approx(later, abs=1e-3 * FS)
    # The subtraction of a state of the same size leaves its rounding.
    assert _relative(second, bare * np.exp(-1j * turned) * delayed) < ROUNDING
    # B first: it sets the origin, and A is 40 fs earlier.
    second = _launched(b, a, grid=grid) - _launched(b, grid=grid)
    assert _arrival(second, grid) == pytest.approx(-later, abs=1e-3 * FS)
    assert _relative(second, alone * np.conj(delayed)) < ROUNDING


@pytest.mark.medium
@pytest.mark.parametrize("grid", [GRID, ENVELOPE], ids=["field", "envelope"])
def test_a_pump_beside_a_late_plane_arrives_with_it(grid):
    # The run's time origin is the plane's delay, once: a pump requested at t0 = 0
    # arrives with the plane's own t = 0, and the plane's samples are turned, not moved.
    reference = PlaneReference(1.1, 300 * FS)
    late = _signal(reference=reference, grid=grid)
    both = _realise(CrystalLaunch.plane(late) + _pump(), grid=grid)
    alone = _launched(late, grid=grid)
    bare = _launched(_signal(grid=grid), grid=grid)
    assert _relative(alone, bare * np.exp(-1.1j)) < ROUNDING
    origin = PlaneReference(0.0, 300 * FS)
    assert both.origin == origin
    # The centroid's error is the pulse's tail at the window's end.
    assert _arrival(alone, grid) == pytest.approx(0.0, abs=1e-3 * FS)
    assert _arrival(both.state - alone, grid) == pytest.approx(0.0, abs=1e-3 * FS)
    delayed = _realise(CrystalLaunch.plane(late) + _pump(t0=25 * FS), grid=grid)
    arrival = _arrival(delayed.state - alone, grid)
    assert arrival == pytest.approx(25 * FS, abs=1e-3 * FS)
    # Whatever the order of the members.
    swapped = _realise(_pump(t0=25 * FS) + CrystalLaunch.plane(late), grid=grid)
    assert swapped.origin == origin
    assert _relative(swapped.state, delayed.state) < ROUNDING


@pytest.mark.medium
def test_a_plane_carries_the_phase_of_the_same_beam_from_outside():
    # The plane of a beam and the beam requested from outside are one light: the same
    # state, so its conjugation and its time origin are the kernel's.
    beam = SpatialPulse(_pulse(t0=30 * FS), WAIST)
    plane = _signal(beam=dataclasses.replace(beam, jones=(0.0, 1.0)))
    requested = CrystalLaunch.external(beam, angle=(0.0, 0.0), polarisation="s")
    # The plane's energy is set in the per-component measure, the request's in the
    # vector flux; they differ by a share (1 / k w)^2 = 7e-7 of p light, none on y.
    assert _relative(_launched(plane), _realise(requested).state) < 1e-12


def test_delayed_shares():
    # Two pulses of 3 and 1 parts of the energy, far narrower than what they pass.
    t = np.asarray(GRID.t)

    def pulse(centre: float) -> np.ndarray:
        return np.exp(-(((t - centre) / 10e-15) ** 2))

    power = 3.0 * pulse(-0.3e-12) + pulse(0.6e-12)
    # The light in the collar (beyond 0.5 ps) before, and wherever it goes.
    assert delayed_shares(power, GRID, 0.0) == pytest.approx((0.25, 0.25, 0.0))
    # 0.3 ps on: the first pulse to 0, the second to 0.9 ps, past the end at 0.74 ps.
    assert delayed_shares(power, GRID, 0.3e-12) == pytest.approx((0.25, 0.25, 0.25))
    # 0.3 ps back: the first into the collar before the window, the second out of it.
    assert delayed_shares(power, GRID, -0.3e-12) == pytest.approx((0.75, 0.25, 0.0))
    assert delayed_shares(power, GRID, -0.6e-12) == pytest.approx((0.75, 0.25, 0.75))
    # A delay of a whole period returns the record to itself, all of it wrapped.
    period = GRID.n_t * GRID.dt
    assert delayed_shares(power, GRID, period) == pytest.approx((1.0, 0.25, 1.0))
    assert delayed_shares(np.zeros(GRID.n_t), GRID, 1e-13) == (0.0, 0.0, 0.0)


def test_a_delay_of_rounding_moves_no_light():
    # Constant light, which any real delay wraps, by a delay of 1e-28 s, the rounding
    # of picosecond references.
    after, before, past = delayed_shares(np.ones(GRID.n_t), GRID, 1e-28)
    assert (after, past) == (before, 0.0)
    assert before == pytest.approx(1.0 - 1.0 / 1.4801, abs=2.0 / GRID.n_t)


@pytest.mark.parametrize("sign", [1, -1])
def test_a_time_sample_leaves_with_its_whole_step(sign):
    # As a node's cell in space: continuous light delayed by less than half a step loses
    # no sample, whose true share is that part of a step in n_t; by more, one sample.
    power = np.ones(GRID.n_t)
    before = delayed_shares(power, GRID, 0.0)[1]
    for steps, lost in ((0.001, 0), (0.499, 0), (0.501, 1), (1.499, 1), (1.501, 2)):
        after, _, past = delayed_shares(power, GRID, sign * steps * GRID.dt)
        assert past == pytest.approx(lost / GRID.n_t, abs=1e-15)  # a sum's rounding
        # What passes one end of the inner window is made up at its other end.
        assert after == pytest.approx(before, abs=1e-15)


def test_the_collar_holds_no_more_after_a_delay_than_the_unwrapped_share():
    # Why the share in the collar after a periodic delay is no test of its own: what
    # lies there was beyond the inner window before it wrapped.
    waves = fourier.analytic_signal(
        fourier.inverse(_pulse().build(GRID)[0, 0], kind="field")
    )
    spectrum = fourier.forward(waves, kind="envelope")
    collar = GRID.t_collar
    outer = (GRID.t < collar.one_low) | (GRID.t > collar.one_high)
    omega = 2.0 * math.pi * np.fft.fftfreq(GRID.n_t, GRID.dt)
    total = np.sum(np.abs(waves) ** 2)
    for delay in np.linspace(-1.6e-12, 1.6e-12, 641):
        moved = fourier.inverse(spectrum * np.exp(-1j * omega * delay), kind="envelope")
        held = np.sum(np.abs(moved[outer]) ** 2) / total
        # A sample goes with its step, whose edge lies half a step from it.
        after = max(
            delayed_shares(np.abs(waves) ** 2, GRID, delay + half)[0]
            for half in (-0.5 * GRID.dt, 0.5 * GRID.dt)
        )
        # The sums' rounding.
        assert held <= after + 1e-13


# --- Position -----------------------------------------------------------------------


@pytest.mark.medium
def test_both_storages_of_a_displacement_launch_one_state():
    # V26: a beam displaced in its window, and the same beam centred in a window held
    # there. Beside a pump on the axis they are one launch.
    beam = SpatialPulse(_pulse(), WAIST, jones=(1.0, 0.0), displacement=(SHIFT, 0.0))
    held = _signal(_held(SHIFT))
    states = [
        _realise(CrystalLaunch.plane(one) + _pump()).state
        for one in (_signal(beam=beam), held)
    ]
    assert _relative(states[1], states[0]) < ROUNDING
    offset = _centroid(_launched(held))[0] - _centroid(_realise(_pump()).state)[0]
    assert offset == pytest.approx(SHIFT, rel=1e-9)  # rounding


@pytest.mark.medium
def test_both_storages_of_a_converging_beam_launch_one_state():
    # The same behind a lens the beam met on its own axis: a curved front, displaced in
    # the window by the translation written out, or held.
    focused, _ = transport(_signal(), [ThinLens(0.5, model_error=0.5)])
    # On optics samples exp(-i kappa x), and kappa = -k.
    moved = focused.samples * np.exp(1j * SPACE.k_x * SHIFT)[:, None, None]
    held = dataclasses.replace(focused, geometry=_held(SHIFT))
    stored = dataclasses.replace(focused, samples=moved)
    assert _relative(_launched(held), _launched(stored)) < 1e-12  # rounding


TILT = 0.5
"""The plate's tilt about y, rad."""


def _plate(displacement, thickness: float = 1e-3, tilt: float = TILT) -> LinearPlate:
    """A slab of BK7 in the planes' air, which displaces a beam towards positive x."""
    return LinearPlate(
        GLASS,
        thickness,
        outside=AIR,
        face="reflectionless",
        tilt=("y", tilt),
        displacement=displacement,
    )


def _refracted() -> float:
    """The ray's displacement by the plate at the carrier, d sin(a - b) / cos(b), m."""
    inside = math.asin(math.sin(TILT) / index_at(BK7))
    return 1e-3 * math.sin(TILT - inside) / math.cos(inside)


@pytest.mark.medium
@pytest.mark.parametrize("beside", ["pump", "plane", "nothing behind a lens"])
def test_a_plate_s_storage_of_its_displacement_changes_no_launch(beside):
    # V26 with the plate itself: a beam through it, beside a pump on the axis; beside
    # the beam that crossed as long a path in the same glass, untilted; and alone,
    # behind a lens on the path's axis, which it meets displaced.
    signal = _signal()
    bypass, _ = transport(signal, [_plate("window", 1e-3 * math.cos(TILT), 0.0)])
    after = {"nothing behind a lens": [ThinLens(0.5, model_error=0.5, centre=(0, 0))]}
    found = []
    for displacement in ("origin", "window"):
        path = [_plate(displacement), *after.get(beside, [])]
        plane, _ = transport(signal, path)
        assert (plane.geometry.held == (0.0, 0.0)) is (displacement == "window")
        launch = CrystalLaunch.plane(plane)
        if beside == "pump":
            launch += _pump()
        elif beside == "plane":
            launch += CrystalLaunch.plane(bypass)
        found.append((_realise(launch, budget=1e-9).state, plane))
    (held, plane), (stored, _) = found
    # Rounding, and behind the lens that of the screen's own phases.
    assert _relative(held, stored) < (1e-12 if after.get(beside) else ROUNDING)
    if beside == "nothing behind a lens":
        return
    first = _launched(plane, budget=1e-9)
    other = held - first
    offset = _centroid(first)[0] - _centroid(other)[0]
    # The colours of a 50 fs pulse are displaced a little apart.
    assert offset == pytest.approx(_refracted(), rel=1e-5)
    assert _refracted() == pytest.approx(SHIFT, rel=1e-4)


@pytest.mark.medium
def test_a_path_origin_and_a_held_shift_add():
    base = _signal()
    both = PlaneGeometry(0.0, origin=(3e-5, 0.0, 0.0), held=(2e-5, 0.0))
    for geometry in (_at(5e-5), _held(5e-5), both):
        second = _launched(base, _signal(geometry)) - _launched(base)
        # Rounding of the difference of two states.
        assert _centroid(second)[0] == pytest.approx(5e-5, rel=1e-9)


@pytest.mark.medium
def test_the_first_plane_member_sets_the_run_s_axis():
    # B's path lies 60 um along +x of A's. The pump sits on the run's axis: on A's path
    # in A + B + pump, and 60 um from A in B + A + pump.
    offset = 60e-6
    a, b = _signal(), _signal(_at(offset))
    apart = []
    for first, second in ((a, b), (b, a)):
        planes = CrystalLaunch.plane(first) + CrystalLaunch.plane(second)
        pump = _realise(planes + _pump()).state - _realise(planes).state
        alone = _launched(first)
        member_a = alone if first is a else _realise(planes).state - alone
        apart.append(_centroid(pump)[0] - _centroid(member_a)[0])
    assert apart[0] == pytest.approx(0.0, abs=1e-12)  # rounding of a 1.2 mm axis
    assert apart[1] == pytest.approx(offset, rel=1e-9)


@pytest.mark.medium
@pytest.mark.parametrize("way", [(1.0, 0.0), (0.0, 1.0), (1.0, -0.5)])
@pytest.mark.parametrize("place", [_at, _held], ids=["origin", "held"])
def test_positions_on_a_cartesian_grid(place, way):
    # The beam goes the way it is sent, along x, y and both.
    x, y = (80e-6 * one for one in way)
    beam = SpatialPulse(_pulse(), 100e-6, jones=(1.0, 0.0))
    base = _signal(space=CARTESIAN, beam=beam)
    there = _signal(place(x, y), space=CARTESIAN, beam=beam)
    alone = _launched(base, space=CARTESIAN)
    second = _launched(base, there, space=CARTESIAN) - alone
    centre = _centroid(alone, CARTESIAN)
    found = _centroid(second, CARTESIAN)
    # Rounding, the zero coordinate's on the scale of the shift.
    assert found[0] - centre[0] == pytest.approx(x, rel=1e-9, abs=1e-14)
    assert found[1] - centre[1] == pytest.approx(y, rel=1e-9, abs=1e-14)


@pytest.mark.medium
def test_turned_axes_place_a_member_along_themselves():
    # Two planes whose x axis is the laboratory's y: an offset along y is along x here.
    def turned(y: float) -> FieldPlane:
        return _signal(PlaneGeometry(0.0, None, (0, y, 0), (0, 0, 1), (0, 1, 0)))

    second = _launched(turned(0.0), turned(5e-5)) - _launched(turned(0.0))
    assert _centroid(second)[0] == pytest.approx(5e-5, rel=1e-9)  # rounding


@pytest.mark.medium
def test_a_shift_of_rounding_size_moves_nothing():
    # 1e-12 m, the rounding of positions, counts as none, as it does at a fibre's port.
    still = _launched(_signal())
    np.testing.assert_array_equal(_launched(_signal(_held(9e-13))), still)
    assert np.any(_launched(_signal(_held(1.1e-12))) != still)


@pytest.mark.medium
def test_a_line_ignores_y():
    aside = PlaneGeometry(0.0, origin=(0.0, 3e-3, 0.0), held=(0.0, 1.0))
    state = _launched(_signal(), _signal(aside))
    np.testing.assert_array_equal(state, _launched(_signal(), _signal()))


@pytest.mark.medium
def test_a_lone_plane_s_path_origin_moves_nothing():
    # It is the run's own axis, wherever it lies.
    far = _signal(PlaneGeometry(0.3, origin=(0.2, -0.1, 5.0)))
    np.testing.assert_array_equal(_launched(far), _launched(_signal()))


@pytest.mark.medium
def test_a_mirror_turns_the_crystal_s_frame():
    # Turned back at normal incidence with s along y, a beam at +100 um along x lies at
    # -100 um along the new x axis, which is -x. By the mirror's convention its field is
    # (r_p E_p, r_s E_s) on the new axes.
    mirror = Mirror(1.0, -1.0, (0, 0, 1), (0, 0, -1), (0, 1, 0))
    jones = (0.6, 0.8j)
    beam = SpatialPulse(_pulse(), WAIST, jones=jones, displacement=(1e-4, 0.0))
    turned = transport(_signal(beam=beam), [mirror])[0]
    axes = PlaneGeometry(0.0, normal=(0, 0, -1), x_axis=(-1, 0, 0))
    assert turned.geometry.normal == axes.normal
    assert turned.geometry.x_axis == axes.x_axis
    image = dataclasses.replace(
        beam, jones=(jones[0], -jones[1]), displacement=(-1e-4, 0.0)
    )
    # A crystal cut off its principal planes, stated against the turned axes: at rest in
    # the laboratory it is this rotation of the one stated against the first plane's.
    fixed = CrystalOrientation.from_wave_normal(math.radians(150.0), 0.4, 0.3)
    frame = np.stack([axes.x_axis, axes.y_axis, axes.normal])
    seen = CrystalOrientation(frame @ np.asarray(fixed.rotation))
    given = _launched(turned, orientation=seen)
    expected = _launched(_signal(axes, beam=image), orientation=seen)
    assert _relative(given, expected) < ROUNDING
    # Stated against the first plane's axes instead it is another crystal.
    assert _relative(_launched(turned, orientation=fixed), expected) > 0.1


@pytest.mark.medium
def test_a_mirror_turns_the_sign_of_the_conversion():
    # BBO, class 3m, at theta = 29 deg, phi = 0.3 and psi = 0. In its own axes the
    # laboratory's x is -e and y is -o, for the o + o -> e coefficient d_eff = e.d:oo
    # = d31 sin(theta) - d22 cos(theta) sin(3 phi) of e = (-cos(theta) cos(phi),
    # -cos(theta) sin(phi), sin(theta)): P_x = -d_eff E_y^2, less a small walk-off. The
    # mirror keeps E_x, turns E_y, and shows a crystal at rest in the laboratory turned
    # by half a turn about y: E_x* P_x changes its sign.
    theta, phi, d22, d31 = math.radians(29.0), 0.3, 2.2e-12, 0.08e-12
    d = np.zeros((3, 6))
    d[0, 5], d[1, 0], d[1, 1] = -d22, -d22, d22
    d[0, 4] = d[1, 3] = d[2, 0] = d[2, 1] = d31
    crystal = _bbo(d)
    first = CrystalOrientation.from_wave_normal(theta, phi)
    turned = CrystalOrientation(np.diag([-1.0, 1.0, -1.0]) @ np.asarray(first.rotation))
    mirror = Mirror(1.0, -1.0, (0, 0, 1), (0, 0, -1), (0, 1, 0))
    plane = _signal(beam=SpatialPulse(_pulse(), WAIST, jones=(0.6, 0.8)))
    carrier = int(np.argmax(np.abs(plane.samples[0, 0])))
    phase = plane.samples[0, 0, carrier] / abs(plane.samples[0, 0, carrier])
    given = []
    for one, orientation in (
        (plane, first),
        (transport(plane, [mirror])[0], turned),
    ):
        realised, tables = crystal_launch_state(
            CrystalLaunch.plane(one),
            GRID,
            SPACE,
            crystal,
            orientation,
            frame=FRAME,
            thresholds=THRESHOLDS,
            entrance=FACE,
        )
        optics = fourier.spectrum_to_optics(realised.state, kind="field")[0, :, carrier]
        e_x, e_y = tables.field_map[0, :2, :, carrier] @ optics
        driven = np.asarray(crystal.d_lab(orientation))[0, 1] * e_y**2
        given.append(complex(np.conj(e_x) * driven / phase))
    d_eff = d31 * math.sin(theta) - d22 * math.cos(theta) * math.sin(3 * phi)
    assert np.sign(given[0].real) == -np.sign(d_eff)
    assert abs(given[0].imag) < 1e-12 * abs(given[0])  # rounding of three phases
    assert given[1] == pytest.approx(-given[0], rel=1e-12)


@pytest.mark.medium
def test_an_attenuated_plane_launches_its_share():
    # V29: 30 % of the energy is sqrt(0.3) of every amplitude.
    plane = _signal()
    part, _ = transport(plane, [Attenuator(0.3)])
    # One rounding of each product.
    assert _relative(_launched(part), math.sqrt(0.3) * _launched(plane)) < 1e-14


# --- What a move may not do ---------------------------------------------------------


def _lobes(
    *lobes: tuple[float, float, float],
    held: float = 0.0,
    grid: TimeGrid = GRID,
    reference: PlaneReference | None = None,
) -> FieldPlane:
    """Narrow lobes, each ``(x, energy, time)``, on one plane.

    A beam at the edge of the window cannot be requested, so each lobe is moved there
    from the centre by the periodic translation, written out.
    """
    total = 0.0
    for x, energy, time in lobes:
        beam = SpatialPulse(
            _pulse(fwhm=30e-15, energy=1e-6 * energy, t0=time), 40e-6, jones=(1.0, 0.0)
        )
        plane = _signal(grid=grid, beam=beam)
        # Optics convention, where the stored axis k is -kappa.
        total = total + plane.samples * np.exp(1j * SPACE.k_x * x)[:, None, None]
    return dataclasses.replace(
        _signal(_held(held), reference, grid=grid), samples=total
    )


@pytest.mark.parametrize("held", [0.3e-3, 0.6e-3])
def test_a_held_shift_inside_the_window_is_launched(held):
    state = _launched(_signal(_held(held)))
    assert _centroid(state)[0] == pytest.approx(held, rel=1e-9)  # rounding


@pytest.mark.parametrize("held", [2.4e-3, 5.0e-3])
def test_a_held_shift_beyond_the_window_is_refused(held):
    # One period and two periods and 0.2 mm, which would come back inside.
    with pytest.raises(TranslationError, match=r"1\.000e\+00 of its energy"):
        _launched(_signal(_held(held)))


def test_path_origins_a_whole_number_of_periods_apart_are_refused():
    with pytest.raises(TranslationError, match=r"1\.000e\+00 of its energy"):
        _launched(_signal(), _signal(_at(4.8e-3)))


def _share(refused) -> float:
    """The share of its energy that a refusal names."""
    found = re.search(r"([\d.e+-]+) of its energy", str(refused.value))
    assert found is not None
    return float(found[1])


def test_a_lobe_moved_across_the_edge_is_refused():
    # Lobes at -0.8 and +0.8 mm moved by +0.8 mm: the centroid would lie at +0.8 mm and
    # the wrapped lobe at -0.8 mm, both inside; half of the energy crossed the edge.
    plane = _lobes((-0.8e-3, 1.0, 0.0), (0.8e-3, 1.0, 0.0), held=0.8e-3)
    with pytest.raises(TranslationError, match="window") as refused:
        _launched(plane)
    assert _share(refused) == pytest.approx(0.5, abs=1e-3)  # the digits printed


@pytest.mark.parametrize(("satellite", "admitted"), [(1e-3, False), (1e-5, True)])
def test_a_weak_satellite_across_the_edge_is_held_to_the_budget(satellite, admitted):
    plane = _lobes((0.0, 1.0, 0.0), (1.0e-3, satellite, 0.0), held=0.5e-3)
    if admitted:
        _launched(plane)
        return
    with pytest.raises(TranslationError, match="window") as refused:
        _launched(plane)
    # Its own share, to its tail inside the band.
    assert _share(refused) == pytest.approx(satellite / (1 + satellite), rel=2e-3)


@pytest.mark.parametrize("right", [0.01, 0.0])
def test_light_leaving_the_edge_band_does_not_hide_light_that_wraps(right):
    # Moved by +0.48 mm, 2 % of the energy leaves the band on the left while 1 % goes
    # past the edge on the right: less lies in the band after the move than before.
    lobes = [(-1.14e-3, 0.02, 0.0), (0.0, 0.97, 0.0)]
    if right:
        lobes.append((0.94e-3, right, 0.0))
    plane = _lobes(*lobes, held=0.48e-3)
    if not right:
        _launched(plane)
        return
    with pytest.raises(TranslationError, match="past the window's edge") as refused:
        _launched(plane)
    assert _share(refused) == pytest.approx(right, rel=2e-3)  # the digits printed


def test_light_moved_into_the_edge_band_is_refused():
    # A lobe of waist 40 um at 1.11 mm: 90 um from the edge, past which 3e-6 of it
    # lies, and 30 um inside the band from 1.08 mm.
    held = 1.11e-3
    with pytest.raises(TranslationError, match="less its outer band") as refused:
        _launched(_lobes((0.0, 1.0, 0.0), held=held))
    # Each node goes with its cell, 19 um wide, against the last inner node's cell.
    x = np.asarray(SPACE.x)
    power = np.exp(-2 * (x / 40e-6) ** 2)
    edge = np.max(x[np.abs(x) <= 0.9 * 1.2e-3]) + 0.5 * (x[1] - x[0])
    expected = np.sum(power[x + held > edge]) / np.sum(power)
    # The digits printed; the vector flux and the spectrum of waists add below that.
    assert _share(refused) == pytest.approx(expected, rel=1e-3)


SHORT = FieldGrid.from_limits(1e-3, 800e-9, (650e-9, 1.0e-6), 0.9e-12)
"""A 0.9 ps window (collar beyond +-0.45 ps) with a period of 1.16 ps or more."""


@pytest.mark.medium
def test_a_pulse_delayed_across_the_window_is_refused():
    # Pulses at -0.38 and +0.38 ps delayed by 0.38 ps: the late one leaves the window.
    pair = _lobes(
        (0.0, 1.0, -0.38e-12),
        (0.0, 1.0, 0.38e-12),
        grid=SHORT,
        reference=PlaneReference(delay=0.38e-12),
    )
    first = _signal(grid=SHORT)
    with pytest.raises(TranslationError, match="time window") as refused:
        _launched(first, pair, grid=SHORT)
    assert _share(refused) == pytest.approx(0.5, abs=1e-3)  # the digits printed
    _launched(first, dataclasses.replace(pair, reference=PlaneReference()), grid=SHORT)


def test_light_moved_into_the_collar_is_refused():
    # A 30 fs pulse 0.50 ps late: beyond the inner window, 80 fs from the period's end.
    late = _lobes((0.0, 1.0, 0.0), grid=SHORT, reference=PlaneReference(delay=0.5e-12))
    with pytest.raises(TranslationError, match="less its collar") as refused:
        _launched(_signal(grid=SHORT), late, grid=SHORT)
    assert _share(refused) == pytest.approx(1.0, abs=1e-3)  # the pulse's own tail


@pytest.mark.medium
def test_light_leaving_the_collar_does_not_hide_light_that_wraps():
    # The spatial case's counterpart: 2 % leaves the collar, 1 % passes the end.
    late = PlaneReference(delay=0.3e-12)
    lobes = [(0.0, 0.02, -0.62e-12), (0.0, 0.97, 0.0)]
    _launched(_signal(), _lobes(*lobes, reference=late))
    with pytest.raises(TranslationError, match="past the window's end") as refused:
        _launched(_signal(), _lobes(*lobes, (0.0, 0.01, 0.48e-12), reference=late))
    assert _share(refused) == pytest.approx(0.01, rel=2e-3)  # the digits printed


@pytest.mark.medium
def test_a_bypass_that_would_wrap_in_time_is_refused():
    # Free space beside 1 mm of BK7 arrives 1.907 ps before the glass's output when the
    # plate is tilted, 0.366 ps in the example admitted; the window is 1 ps.
    output = _signal(reference=PlaneReference(delay=2.0e-12))
    early = PlaneReference(delay=2.0e-12 - 1.907e-12)
    with pytest.raises(TranslationError, match=r"1\.000e\+00 of its energy") as refused:
        _launched(output, _signal(reference=early))
    assert "arrives 1.907e-12 s before the first" in str(refused.value)
    with pytest.raises(TranslationError, match=r"arrives 1\.907e-12 s after the first"):
        _launched(_signal(reference=early), output)
    near = PlaneReference(delay=2.0e-12 - 0.366e-12)
    second = _launched(output, _signal(reference=near)) - _launched(output)
    assert _arrival(second) == pytest.approx(-366 * FS, abs=1e-3 * FS)


def _measured(noise: float) -> tuple[FieldPlane, np.ndarray]:
    """A plane of a beam with a measured spectrum, and its power in time.

    White noise of `noise` of the peak spectral density in every bin of the band.
    """
    active = np.asarray(GRID.active_mask)
    omega = np.asarray(GRID.omega)
    amplitude = np.where(
        active, np.exp(-(((omega - 2 * math.pi * C / 800e-9) / 5e13) ** 2)), 0.0
    )
    random = np.random.default_rng(3)
    parts = random.standard_normal((2, omega.size)) * math.sqrt(noise / 2)
    spectrum = amplitude + np.where(active, parts[0] + 1j * parts[1], 0.0)
    base = _signal()
    carrier = int(np.argmax(np.abs(base.samples[0, 0])))
    shape = base.samples[:, :, carrier] / base.samples[0, 0, carrier]
    samples = 1e-3 * shape[:, :, None] * spectrum
    waves = fourier.analytic_signal(
        fourier.inverse(fourier.spectrum_to_internal(spectrum, kind="field"),
                        kind="field")
    )  # fmt: skip
    return dataclasses.replace(base, samples=samples), np.abs(waves) ** 2


@pytest.mark.parametrize("noise", [0.0, 1e-6, 1e-3, 1e-1])
@pytest.mark.parametrize("delay", [50 * FS, -50 * FS])
def test_a_measured_pulse_goes_through(noise, delay):
    # A noise floor fills the time window, so part of it wraps; it is refused only for
    # what matters, and never for the light it already had in the collar.
    plane, power = _measured(noise)
    late = dataclasses.replace(plane, reference=PlaneReference(delay=delay))
    moved = np.asarray(GRID.t) + delay
    half = 0.5 * GRID.dt  # a sample leaves with its whole step
    past = (moved > GRID.t[-1] + half) | (moved < GRID.t[0] - half)
    share = float(np.sum(power[past]) / np.sum(power))
    if share <= 1e-4:
        assert noise <= 1e-6
        _launched(plane, late)
        return
    assert noise >= 1e-3
    with pytest.raises(TranslationError, match="time window") as refused:
        _launched(plane, late)
    assert "past the window's end" in str(refused.value)
    assert _share(refused) == pytest.approx(share, rel=1e-3)  # the digits printed


# --- One plane, one set of axes, known references -------------------------------------


def test_plane_members_on_other_axes_are_refused():
    for turned in (
        PlaneGeometry(0.0, normal=(0.0, 1.0, 0.0)),
        PlaneGeometry(0.0, x_axis=(0.0, 1.0, 0.0)),
    ):
        with pytest.raises(TranslationError, match="share their axes"):
            _launched(_signal(), _signal(turned))


def test_plane_members_on_other_planes_are_refused():
    with pytest.raises(TranslationError, match=r"1\.000e-06 m along the normal"):
        _launched(_signal(), _signal(_at(0.0, 0.0, 1e-6)))


@pytest.mark.medium
def test_the_axial_mismatch_is_reported():
    near = CrystalLaunch.plane(_signal(_at(0.0, 0.0, -1e-10)))
    base = CrystalLaunch.plane(_signal())
    # Rounding of the difference of two origins.
    assert _realise(base + near).axial_mismatch == pytest.approx(1e-10, rel=1e-6)
    assert _realise(base + _pump()).axial_mismatch == 0.0


@pytest.mark.parametrize("known", [("phase",), ("delay",), ()])
def test_plane_members_of_unknown_references_are_not_combined(known):
    loose = _signal(reference=PlaneReference(calibrated=known))
    for pair in ((_signal(), loose), (loose, _signal())):
        with pytest.raises(TranslationError, match="calibrated"):
            _launched(*pair)
    # Alone, or beside a requested member, it sets the run's time origin.
    _realise(CrystalLaunch.plane(loose) + _pump())


# --- Every refusal's remedy ---------------------------------------------------------


WIDE = LineGrid(8e-3, 512)


def _wider(grid: TimeGrid, *planes: FieldPlane) -> list[FieldPlane]:
    return [regrid(plane, grid, truncate=True)[0] for plane in planes]


LONG = FieldGrid.from_limits(1e-3, 800e-9, (650e-9, 1.0e-6), 6e-12)


@functools.cache
def _carried() -> FieldPlane:
    """The signal behind 3 mm of air, 10 ps later."""
    return transport(_signal(), [FreeSpace(3e-3, AIR)])[0]


def _declared(plane: FieldPlane, first: FieldPlane, delay: float) -> FieldPlane:
    """A beam built on its own, stated on another's plane and clock."""
    return dataclasses.replace(
        plane,
        geometry=dataclasses.replace(first.geometry, held=(0.0, 0.0)),
        reference=first.reference.clock().plus(PlaneReference(delay=delay)),
    )


REMEDIES = {
    # Named by the refusal: what is launched, what the message says, what works.
    "position": (
        lambda: _launched(_signal(), _signal(_at(4.8e-3))),
        "widen the window",
        lambda: _launched(
            *(_signal(at, space=WIDE) for at in (_at(0.0), _at(4.8e-3))), space=WIDE
        ),
    ),
    "time": (
        lambda: _launched(_signal(), _signal(reference=PlaneReference(delay=1.9e-12))),
        "a wider time window",
        lambda: _launched(
            *_wider(LONG, _signal(), _signal(reference=PlaneReference(delay=1.9e-12))),
            grid=LONG,
        ),
    ),
    "a small angle": (
        lambda: _launched(
            _signal(),
            _signal(
                PlaneGeometry(
                    0.0,
                    normal=(math.sin(0.004), 0, math.cos(0.004)),
                    x_axis=(math.cos(0.004), 0, -math.sin(0.004)),
                )
            ),
        ),
        r"Alignment\(tilt=",
        lambda: _launched(
            _signal(),
            transport(_signal(), [Alignment(tilt=(0.004, 0.0), model_error=1e-3)])[0],
        ),
    ),
    "axes": (
        lambda: _launched(
            _signal(), _signal(PlaneGeometry(0.0, normal=(0, 1, 0), x_axis=(1, 0, 0)))
        ),
        "Mirror",
        lambda: _launched(
            _signal(),
            transport(
                _signal(PlaneGeometry(0.0, normal=(0, 1, 0), x_axis=(1, 0, 0))),
                [Mirror(1.0, -1.0, (0, 1, 0), (0, 0, 1), (1, 0, 0))],
            )[0],
        ),
    ),
    "normal": (
        lambda: _launched(_signal(), _signal(_at(0, 0, 1e-5))),
        "FreeSpace",
        lambda: _launched(
            transport(_signal(), [FreeSpace(1e-5, AIR)])[0], _signal(_at(0, 0, 1e-5))
        ),
    ),
    "built on its own": (
        lambda: _launched(_carried(), _signal()),
        "built on its own",
        lambda: _launched(_carried(), _declared(_signal(), _carried(), 0.0)),
    ),
    "built on its own, on the first's plane": (
        lambda: _launched(
            _carried(),
            dataclasses.replace(_signal(), geometry=_carried().geometry),
        ),
        "built on its own",
        lambda: _launched(_carried(), _declared(_signal(), _carried(), 0.0)),
    ),
    "calibration": (
        lambda: _launched(_signal(), _signal(reference=PlaneReference(calibrated=()))),
        r"reference=PlaneReference\(phase, delay\)",
        lambda: _launched(
            _signal(),
            dataclasses.replace(
                _signal(reference=PlaneReference(calibrated=())),
                reference=PlaneReference(0.0, 0.0),
            ),
        ),
    ),
}


@pytest.mark.medium
@pytest.mark.parametrize("name", REMEDIES)
def test_every_remedy_works(name):
    refused, says, remedy = REMEDIES[name]
    with pytest.raises(TranslationError, match=says):
        refused()
    assert np.any(remedy())


@pytest.mark.medium
def test_a_beam_built_on_its_own_meets_a_carried_plane():
    # A pump built at the origin beside a signal carried 3 mm, declared on the signal's
    # plane and clock 40 fs behind it: on the axis, though the signal's beam is held
    # aside, and that much later.
    signal = _carried()
    aside = dataclasses.replace(
        signal, geometry=dataclasses.replace(signal.geometry, held=(SHIFT, 0.0))
    )
    pump = _declared(_signal(), aside, 40 * FS)
    alone = _launched(aside)
    second = _launched(aside, pump) - alone
    # The pulse's tail at the window's end, and rounding.
    assert _arrival(second) == pytest.approx(40 * FS, abs=1e-3 * FS)
    assert _centroid(second)[0] == pytest.approx(0.0, abs=1e-12)
    assert _centroid(alone)[0] == pytest.approx(SHIFT, rel=1e-9)
