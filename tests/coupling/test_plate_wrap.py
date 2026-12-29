# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The light a birefringent plate moves out of a periodic window (SEP 62 section 4.7).

The moves are closed forms written on the columns by hand. Where the answer is neither
none nor all of the light, it is read from the same field carried through the same
closed-form phases in a window four times as wide, which uses nothing of the module.
"""

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import erfc

from solprop.coupling import plate_wrap
from solprop.coupling.plate_wrap import ModeMoves, late_share, shifted_shares
from solprop.exceptions import CouplingError
from solprop.fourier import forward
from solprop.grid import FieldGrid, FreeGrid, LineGrid

K0 = 2 * math.pi / 800e-9
CALCITE = (1.6488, 1.4820)
HALF = math.sqrt(0.5)
NONE = 1e-9
"""Room about 0 and 1: the share that the count may leave out or misplace."""

Samples = Callable[[np.ndarray, np.ndarray], np.ndarray]


# ------------------------------------------------------------------------- in time


def pulse(window: float, arrival: float, n_bin: int = 121) -> np.ndarray:
    """Return the amplitudes of a 20 fs Gaussian `arrival` after the window's middle."""
    offset = 2 * math.pi / window * (np.arange(n_bin) - n_bin // 2)
    late = np.exp(1j * offset * (window / 2 + arrival))
    return np.exp(-((offset * 12e-15) ** 2) / 2) * late


def in_time(
    field: np.ndarray, window: float, delay_x: float, delay_y: float, turn: float = 0.0
) -> ModeMoves:
    """Return a column whose light along x and along y has its own constant delay, s.

    The modes are ordered by their phases, as a plate's solution orders them. The phases
    cross where they differ by `turn` (rad) at mid-band.
    """
    n_bin = field.shape[1]
    offset = 2 * math.pi / window * (np.arange(n_bin) - n_bin // 2)
    ahead = offset * (delay_x - delay_y) + turn
    return ModeMoves(
        field=field[None],
        direction=np.where(ahead >= 0, 0.0, math.pi / 2)[None],
        retardance=np.abs(ahead)[None],
        delay=np.full((1, n_bin), (delay_x + delay_y) / 2),
        shift=np.zeros((1, 2, n_bin)),
    )


def test_a_mode_that_two_plates_delay_leaves_the_window():
    # The light along x is 153 fs late already and gains 153 fs more, past the end of a
    # window of 510 fs; the light along y stays at the middle.
    window = 510e-15
    field = HALF * np.stack([pulse(window, 153e-15), pulse(window, 0.0)])
    moves = in_time(field, window, 153e-15, 0.0, turn=900.0)
    # Half the light, less the part of the late pulse still inside: 306 against 255 fs.
    inside = 0.25 * erfc((306 - 255) / 12)
    assert late_share(moves, 0.0, window) == pytest.approx(0.5 - inside, abs=NONE)


def test_a_late_pulse_brought_back_is_not_counted():
    # 130 fs late in a window of 400 fs and 230 fs earlier after the plate: a move of
    # more than half the window that ends inside it.
    window = 400e-15
    field = HALF * np.stack([pulse(window, 130e-15), pulse(window, 0.0)])
    moves = in_time(field, window, 5e-12 - 230e-15, 5e-12, turn=-300.0)
    assert late_share(moves, 5e-12, window) == pytest.approx(0.0, abs=NONE)


@pytest.mark.parametrize("turn", [0.0, 1.0, 900.0])
@pytest.mark.parametrize(
    ("parting", "share"), [(0.2, 0.0), (1.0, 0.5), (3.9, 0.5), (4.0, 0.5), (60.0, 0.5)]
)
def test_modes_part_by_any_distance_and_cross_anywhere(parting, share, turn):
    # The light along y arrives `parting` windows after the light along x. The phases
    # cross at mid-band, beside it or far from it, where the ordered modes change
    # places. Four windows bring light back to the start of a longer window of four.
    window = 500e-15
    field = HALF * np.stack([pulse(window, 0.0), pulse(window, 0.0)])
    moves = in_time(field, window, 0.0, parting * window, turn)
    assert late_share(moves, 0.0, window) == pytest.approx(share, abs=NONE)


@pytest.mark.parametrize("light", [(1.0, 0.0), (0.0, 1.0)])
def test_light_in_one_mode_is_followed_to_where_that_mode_goes(light):
    # The light along x moves by four windows, all round a longer window of four; the
    # light along y stays.
    window = 500e-15
    moves = in_time(np.outer(light, pulse(window, 0.0)), window, 4 * window, 0.0, 900.0)
    assert late_share(moves, 0.0, window) == pytest.approx(light[0], abs=NONE)


def test_two_colours_leave_by_their_own_delays():
    # Two pulses a hundred dark bins apart, the bluer a tenth of the energy; what the
    # dark bins hold is not read.
    window, n_bin = 500e-15, 341
    field = np.zeros((2, n_bin), complex)
    field[0, :121] = pulse(window, 0.0)
    field[1, 220:] = pulse(window, 0.0) / 3
    lit = np.any(field, axis=0)
    rng = np.random.default_rng(62)
    delay = np.where(np.arange(n_bin) < 170, 0.0, 1.3 * window)

    def column(dark: np.ndarray) -> ModeMoves:
        direction, retardance, delays = (
            np.where(lit, a, dark)[None] for a in (0.4, 250.0, delay)
        )
        still = np.zeros((1, 2, n_bin))
        return ModeMoves(field[None], direction, retardance, delays, still)

    for dark in (np.zeros(n_bin), 1e3 * rng.normal(size=n_bin)):
        assert late_share(column(dark), 0.0, window) == pytest.approx(0.1, abs=NONE)


def followed(field: np.ndarray, moves: np.ndarray) -> float:
    """Return the late share of light along x whose bins move by `moves` windows."""
    one = np.stack([field, 0 * field])[None] + 0j
    none = np.zeros((1, field.size))
    still = np.zeros((1, 2, field.size))
    return late_share(ModeMoves(one, none, none, moves[None], still), 0.0, 1.0)


@pytest.mark.parametrize(
    ("weak", "lumps"),
    [
        (0.0, [(496.0, 70)]),
        (0.0, [(-496.0, 70)]),
        (1.6e-3, [(496.0, 200)]),
        (1.2e-3, [(7.8, 200), (64.8, 330)]),
    ],
)
def test_light_moved_very_far_is_counted_beside_light_that_stays(weak, lumps):
    # 496 windows are whole turns of a longer window of 4 and of 16, and no length
    # keeps both 7.8 and 64.8 windows clear. A strong pulse sits at bin 70, and moves
    # only in the first case; a weak one sits at each other centre.
    bins = np.arange(401)

    def lump(centre: int) -> np.ndarray:
        return (-1.0) ** bins * np.exp(-(((bins - centre) / 12) ** 2))

    field = lump(70) + weak * np.sum([lump(centre) for _, centre in lumps], axis=0)
    moves = np.zeros(bins.size)
    for move, centre in lumps:
        moves[np.abs(bins - centre) < 62] = move
    power = field**2
    truth = np.sum(power[moves != 0]) / np.sum(power)
    # The count's own allowance, and the strong pulse's e^-53 past the moves' steps.
    assert followed(field, moves) == pytest.approx(truth, rel=1e-6, abs=NONE)


@pytest.mark.parametrize("move", [0.0, 0.45, -0.5, 0.55, 1.2, 1.3, -3.0])
def test_a_moved_pulse_is_counted_once_by_its_error_function(move):
    # 30 fs in 500 fs: exp(-t^2 / w^2) with w the reciprocal of the spectrum's width.
    bins, width = np.arange(121), 0.06
    field = np.exp(-0.5 * (2 * math.pi * width * (bins - 60)) ** 2) * (-1.0) ** bins
    truth = erfc((0.5 - abs(move)) / width) / 2
    # The window is read in cells of 1/125: the midpoint rule's error, a 24th of the
    # cell squared by the profile's slope at the end, at most 0.484 / width^2, and
    # 5 % for the next order.
    cell = 1.05 * 0.484 / 24 * (1 / 125 / width) ** 2
    assert followed(field, np.full(121, move)) == pytest.approx(truth, abs=cell)


@pytest.mark.parametrize(("slope", "loss"), [(0.6, 0.0), (3.0, 1 / 16)])
def test_a_pulse_chirped_over_many_windows_loses_at_most_what_comes_round(slope, loss):
    # The move grows by `slope` windows a bin: the pulse becomes a Gaussian 4 or 20
    # windows wide. The first fits in a longer window of 16. The second fills it, and
    # the window that is read holds at most a 16th of the light besides its own.
    bins, band = np.arange(-60, 61), 6.6
    field = np.exp(-((bins / band) ** 2) / 2) * (-1.0) ** bins
    turned = 2 * math.pi * slope * band**2
    width = math.hypot(1, turned) / (2 * math.pi * band)
    truth = erfc(0.5 / width)
    got = followed(field, slope * bins)
    # The midpoint rule in cells of 1/125 is exact to 1e-6 for so wide a pulse.
    assert truth - loss - 1e-6 < got < truth + 1e-6


def test_a_field_grids_pulse_is_counted_in_its_own_window():
    grid = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 1.4e-6), 200e-15)
    window = grid.n_t * grid.dt
    t = np.asarray(grid.t)
    wave = np.exp(-((t / 15e-15) ** 2)) * np.cos(grid.omega0 * t)
    # Conjugate of the raw transform: the phase counts from the first sample.
    record = np.conj(forward(wave, kind="field")[grid.active_mask])
    field = np.stack([record, 2 * record])
    moves = in_time(field, window, 0.75 * window, 0.2 * window, turn=40.0)
    # The first mode, a fifth of the energy, lands a quarter of a window past the end.
    assert late_share(moves, 0.0, window) == pytest.approx(0.2, abs=NONE)
    assert late_share(moves, 0.5 * window, window) == pytest.approx(0.0, abs=NONE)


# ------------------------------------------------------------------------ in space


def nodes(space: FreeGrid) -> tuple[np.ndarray, np.ndarray]:
    """Return the x and y of every node, m, x fastest."""
    return np.tile(space.x, space.n_y), np.repeat(space.y, space.n_x)


def physical(space: FreeGrid) -> tuple[np.ndarray, np.ndarray]:
    """Return the physical transverse wave vector of every column, minus the stored."""
    return -np.tile(space.k_x, space.n_y), -np.repeat(space.k_y, space.n_x)


def columns(space: FreeGrid, samples: np.ndarray) -> np.ndarray:
    """Return optics-convention column amplitudes: the stored transform's conjugate."""
    square = np.conj(samples).reshape(space.n_y, space.n_x)
    return np.conj(np.fft.fft2(square, norm="ortho")).ravel()


def beam(waist: float, at=(0.0, 0.0), tilt: float = 0.0) -> Samples:
    """Return a Gaussian beam's samples, at an angle `tilt` (rad) towards +x."""
    slope = K0 * math.sin(tilt)
    return lambda x, y: np.exp(
        -((x - at[0]) ** 2 + (y - at[1]) ** 2) / waist**2 + 1j * slope * x
    )


def in_space(
    space: FreeGrid,
    field: np.ndarray,
    phase: np.ndarray,
    shift: np.ndarray,
    slow: float | np.ndarray = 0.0,
) -> ModeMoves:
    """Return one bin's columns from the modes' phases, rad, and shifts, m.

    - ``phase``: slow and fast, (2, n_modes); ``shift``: of each along x and y.
    """
    n = space.n_columns
    return ModeMoves(
        field=field.T[:, :, None].astype(np.complex64),
        direction=np.broadcast_to(slow, n)[:, None].astype(np.float32),
        retardance=(phase[0] - phase[1])[:, None],
        delay=np.zeros((n, 1), np.float32),
        shift=np.mean(shift, axis=0).T[:, :, None].astype(np.float32),
    )


def rigid(space: FreeGrid, field: np.ndarray, move) -> ModeMoves:
    """Return a plate that moves all of a field by one shift, (x, y) in m."""
    n = space.n_columns
    shift = np.broadcast_to(np.reshape(move, (1, 2, 1)), (2, 2, n))
    return in_space(space, field, np.zeros((2, n)), shift, 0.3)


def crystal(space: FreeGrid, thickness: float, angle: float, azimuth: float = 0.0):
    """Return calcite's phases, shifts and slow direction for each column.

    The optic axis is `angle` from the normal, towards `azimuth` in the x-y plane. The
    ordinary wave obeys k^2 = (n_o k0)^2 and the extraordinary one
    k.eps.k = (n_o n_e k0)^2; each is moved along the gradient of its surface.
    Calcite's slow wave is the ordinary one, polarised across the axis and the wave
    vector.
    """
    q_x, q_y = physical(space)
    o, e = (n**2 for n in CALCITE)
    s_x, s_y = math.sin(angle) * math.cos(azimuth), math.sin(angle) * math.sin(azimuth)
    c = math.cos(angle)
    eps = o * np.eye(3) + (e - o) * np.outer((s_x, s_y, c), (s_x, s_y, c))
    k_o = np.sqrt(o * K0**2 - q_x**2 - q_y**2)
    half = (eps[0, 2] * q_x + eps[1, 2] * q_y) / eps[2, 2]
    rest = eps[0, 0] * q_x**2 + eps[1, 1] * q_y**2 + 2 * eps[0, 1] * q_x * q_y
    rest = rest - o * e * K0**2
    k_e = -half + np.sqrt(half**2 - rest / eps[2, 2])
    wave = np.stack([q_x, q_y, k_e])
    ray = eps @ wave
    shift = thickness * np.array([[q_x / k_o, q_y / k_o], ray[:2] / ray[2]])
    slow = np.arctan2(s_x * k_o - c * q_x, c * q_y - s_y * k_o)
    return thickness * np.stack([k_o, k_e]), shift, slow


def wider(space: FreeGrid) -> FreeGrid:
    """Return the same nodes in a window four times as wide on each axis."""
    return FreeGrid(
        4 * space.radius_x, 4 * space.n_x, 4 * space.radius_y, 4 * space.n_y
    )


def true_shares(
    space: FreeGrid, samples: Samples, plate, removed=(0.0, 0.0)
) -> tuple[float, float]:
    """Return the shares outside `space` after `plate` acts in a wider window."""
    wide = wider(space)
    phase, _, slow = plate(wide)
    q_x, q_y = physical(wide)
    phase = phase + q_x * removed[0] + q_y * removed[1]
    along, across = (columns(wide, one) for one in samples(*nodes(wide)))
    axes = (
        np.stack([np.cos(slow), np.sin(slow)]),
        np.stack([-np.sin(slow), np.cos(slow)]),
    )
    out = np.zeros((2, wide.n_columns), complex)
    for axis, one in zip(axes, phase, strict=True):
        out += axis * (axis[0] * along + axis[1] * across) * np.exp(1j * one)
    square = np.conj(out).reshape(2, wide.n_y, wide.n_x)
    power = np.sum(np.abs(np.fft.ifft2(square, norm="ortho")) ** 2, axis=0)
    shares = []
    for profile, axis, radius in (
        (np.sum(power, axis=0), wide.x, space.radius_x),
        (np.sum(power, axis=1), wide.y, space.radius_y),
    ):
        # The node on the edge stands for half a cell on either side.
        edge = np.isclose(np.abs(axis), radius, rtol=1e-9, atol=0.0)
        beyond = np.where(edge, 0.5, np.abs(axis) > radius)
        shares.append(float(profile @ beyond / np.sum(profile)))
    return shares[0], shares[1]


def counted(
    space: FreeGrid, samples: Samples, plate, removed=(0.0, 0.0)
) -> tuple[float, float]:
    """Return the shares the module counts for the same field and plate."""
    phase, shift, slow = plate(space)
    field = np.stack([columns(space, one) for one in samples(*nodes(space))])
    return shifted_shares(in_space(space, field, phase, shift, slow), removed, space)


def polarised(jones: tuple[float, float], *beams: Samples) -> Samples:
    """Return the two components of beams of one polarisation."""
    return lambda x, y: np.multiply.outer(jones, sum(one(x, y) for one in beams))


@pytest.mark.parametrize(("step", "share"), [(270e-6, 1.0), (100e-6, 0.0)])
def test_beams_that_cross_are_counted_apart(step, share):
    # A first plate left two beams at +-step; the second moves each outwards again.
    space, tilt = LineGrid(400e-6, 1024), 0.1526
    beams = [beam(40e-6, (a * step, 0), a * tilt) for a in (-1, 1)]
    q_x, _ = physical(space)
    along = step * q_x / (K0 * math.sin(tilt))
    shift = np.stack([np.stack([along, 0 * along])] * 2)
    field = polarised((1, 0), *beams)(*nodes(space))
    field = np.stack([columns(space, one) for one in field])
    moves = in_space(space, field, np.zeros((2, 1024)), shift)
    got = shifted_shares(moves, (0.0, 0.0), space)
    assert got == pytest.approx((share, 0.0), abs=NONE)


@pytest.mark.parametrize("waist", [25e-6, 10e-6])
def test_a_plate_cut_across_its_axis_gives_no_false_count(waist):
    # The modes are radial and azimuthal, and turn through every direction about the
    # normal: followed one by one they would jump there.
    space = FreeGrid(100e-6, 96, 100e-6, 96)
    light = polarised((1.0, 0.0), beam(waist))
    got = counted(space, light, lambda grid: crystal(grid, 1e-3, 0.0))
    # The beam ends 3 waists or more inside: 1e-13 of it leaves in a wider window.
    assert got == pytest.approx((0.0, 0.0), abs=1e-11)


def test_a_steep_beam_through_the_same_plate_is_counted():
    space = FreeGrid(70e-6, 100, 60e-6, 90)

    def plate(grid: FreeGrid):
        return crystal(grid, 1e-3, 0.0)

    light = polarised((1.0, 0.0), beam(5e-6))
    truth = true_shares(space, light, plate)
    assert min(truth) > 1e-4 and max(truth) < 1e-1
    # The spacing of the nodes on either side of the edge sets the error of both sums.
    assert counted(space, light, plate) == pytest.approx(truth, rel=0.05)


@pytest.mark.parametrize("thickness", [0.5e-3, 0.7e-3, 0.9e-3])
def test_a_beam_that_walks_off_is_counted(thickness):
    space = FreeGrid(100e-6, 128, 100e-6, 64)

    def plate(grid: FreeGrid):
        return crystal(grid, thickness, math.pi / 4)

    light = polarised((HALF, HALF), beam(20e-6))
    truth = true_shares(space, light, plate)
    got = counted(space, light, plate)
    assert truth[0] > 1e-7 > truth[1]
    # The spacing of the nodes on either side of the edge sets the error of both sums.
    assert got == pytest.approx(truth, rel=0.1, abs=NONE)


@pytest.mark.parametrize(("angle", "jones"), [(0.1, (HALF, -HALF)), (0.06, (0.0, 1.0))])
def test_a_weak_beam_across_a_strong_one_is_counted_near_an_optic_axis(angle, jones):
    # The strong beam runs near the optic axis. The weak one, a tenth of it, crosses at
    # 0.15 rad, where the modes have turned and part by more: it alone leaves.
    space = FreeGrid(200e-6, 224, 150e-6, 96)

    def plate(grid: FreeGrid):
        return crystal(grid, 2e-3, angle, math.pi / 2)

    def light(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        weak = polarised(jones, beam(25e-6, (-60e-6, 0.0), 0.15))
        return polarised((1.0, 0.0), beam(25e-6))(x, y) + 0.3 * weak(x, y)

    # Referred to the slow mode at the normal.
    _, shift, _ = plate(space)
    removed = (float(shift[0, 0, 0]), float(shift[0, 1, 0]))
    truth = true_shares(space, light, plate, removed)
    assert truth[0] > 1e-4 and truth[1] < 1e-11
    got = counted(space, light, plate, removed)
    # The spacing of the nodes on either side of the edge sets the error of both sums.
    assert got == pytest.approx(truth, rel=0.05, abs=1e-11)


@pytest.mark.parametrize("radius", [65e-6, 90e-6])
def test_a_beam_along_a_biaxial_axis_spreads_into_a_cone(radius):
    # The phases meet in a point, K = +-radius |q|, with the slow direction at half the
    # azimuth: neither mode has a shift there, and the beam becomes a ring.
    space = FreeGrid(80e-6, 160, 70e-6, 140)

    def plate(grid: FreeGrid):
        q_x, q_y = physical(grid)
        q, azimuth = np.hypot(q_x, q_y), np.arctan2(q_y, q_x)
        shift = -radius * np.stack([np.cos(azimuth), np.sin(azimuth)])
        phase = radius * np.stack([q, -q])
        return phase, np.stack([shift, -shift]), azimuth / 2

    light = polarised((1.0, 0.0), beam(12e-6))
    truth = true_shares(space, light, plate)
    assert min(truth) > 1e-5
    # The spacing of the nodes on either side of the edge sets the error of both sums.
    assert counted(space, light, plate) == pytest.approx(truth, rel=0.05)


def test_a_weak_wing_in_the_corner_is_counted_on_each_axis_it_leaves():
    space = FreeGrid(100e-6, 64, 80e-6, 48)
    x, y = nodes(space)
    main = beam(9e-6)(x, y)
    wing = 1e-3 * beam(8e-6, (70e-6, 50e-6))(x, y)
    share = float(np.sum(abs(wing) ** 2) / np.sum(abs(main + wing) ** 2))
    field = np.outer((0.6, 0.8), columns(space, main + wing))

    def shares(move: tuple[float, float], removed=(0.0, 0.0)) -> tuple[float, float]:
        return shifted_shares(rigid(space, field, move), removed, space)

    assert share == pytest.approx(7.9e-7, rel=1e-2)
    # The wing lands 20 um or more past an edge, but for 3e-7 of its light.
    assert shares((60e-6, 0.0)) == pytest.approx((share, 0.0), abs=NONE)
    assert shares((60e-6, 50e-6)) == pytest.approx((share, share), abs=NONE)
    assert shares((60e-6, 50e-6), (60e-6, 50e-6)) == pytest.approx((0, 0), abs=NONE)


@pytest.mark.parametrize("axis", [0, 1])
def test_a_positive_shift_moves_to_plus_x_and_plus_y(axis):
    # Light past the middle of the positive side leaves by a positive move only.
    space = FreeGrid(100e-6, 64, 80e-6, 48)
    at = np.zeros(2)
    at[axis] = 45e-6
    field = np.outer((1, 0), columns(space, beam(8e-6, tuple(at))(*nodes(space))))
    shift = np.zeros(2)
    shift[axis] = 90e-6
    expected = [0.0, 0.0]
    expected[axis] = 1.0
    out = shifted_shares(rigid(space, field, shift), (0.0, 0.0), space)
    back = shifted_shares(rigid(space, field, -shift), (0.0, 0.0), space)
    assert out == pytest.approx(tuple(expected), abs=1e-6)
    assert back == pytest.approx((0.0, 0.0), abs=1e-6)


@pytest.mark.parametrize("move", [0.4, 24.4])
def test_a_beam_cut_sharply_rings_past_the_window_at_any_move(move):
    # A stated limit. A field that ends between two nodes is a band-limited wave that
    # rings between them out to the window's ends and beyond, and a move by a part of a
    # cell brings the ringing onto the nodes. It falls as the square of the spacing.
    reads = []
    for n_x in (256, 512):
        space = LineGrid(300e-6, n_x)
        cut = np.where(np.abs(space.x) <= 75e-6, 1.0, 0.0)
        field = np.outer((1, 0), columns(space, cut))
        moves = rigid(space, field, (move * 600e-6 / n_x, 0.0))
        reads.append(shifted_shares(moves, (0.0, 0.0), space)[0])
    assert 1e-6 < reads[0] < 1e-4
    # The edges' distances to the window's end differ a little between the grids.
    assert reads[1] == pytest.approx(reads[0] / 4, rel=0.2)


def test_a_dark_plane_moves_nothing():
    space = LineGrid(100e-6, 16)
    dark = rigid(space, np.zeros((2, 16)), (1.0, 1.0))
    assert shifted_shares(dark, (0.0, 0.0), space) == (0.0, 0.0)
    assert late_share(dark, 0.0, 1e-12) == 0.0


def test_a_single_column_fills_the_axis():
    # One plane wave, in one bin: its record in time is a single value.
    wave = np.array([[[1.0], [0.0]]]) + 0j
    one = np.ones((1, 1))
    moves = ModeMoves(wave, 0 * one, 3 * one, 1e-12 * one, np.zeros((1, 2, 1)))
    assert late_share(moves, 1e-12, 1e-12) == pytest.approx(0.0, abs=NONE)
    assert late_share(moves, 0.0, 1e-12) == pytest.approx(1.0, abs=NONE)


# ------------------------------------------------------------------ what it is given


def walking() -> tuple[FreeGrid, ModeMoves, tuple[float, float]]:
    """Return a grid, a beam that partly leaves it along x and y, and its shares."""
    space = FreeGrid(70e-6, 40, 60e-6, 30)
    phase, shift, slow = crystal(space, 1e-3, 0.3, 0.7)
    field = np.outer((0.6, 0.8), columns(space, beam(12e-6)(*nodes(space))))
    moves = in_space(space, field, phase, shift, slow)
    shares = shifted_shares(moves, (0.0, 0.0), space)
    assert min(shares) > 1e-3
    return space, moves, shares


def test_the_mode_sign_and_order_do_not_matter():
    space, moves, shares = walking()
    turned = replace(moves, direction=moves.direction + np.float32(math.pi))
    exchanged = replace(
        moves,
        direction=moves.direction + np.float32(math.pi / 2),
        retardance=-moves.retardance,
    )
    for same in (turned, exchanged):
        got = shifted_shares(same, (0.0, 0.0), space)
        # Directions in single precision.
        assert got == pytest.approx(shares, rel=1e-5)


def test_the_count_does_not_depend_on_the_slices(monkeypatch):
    space, moves, shares = walking()
    monkeypatch.setattr(plate_wrap, "_SLICE", 1)
    monkeypatch.setattr(plate_wrap, "_TILE", 1)
    # The order of the sums over records.
    assert shifted_shares(moves, (0.0, 0.0), space) == pytest.approx(shares, rel=1e-12)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
@pytest.mark.parametrize("name", ["field", "direction", "retardance", "delay", "shift"])
def test_a_value_that_is_not_finite_is_refused(name, bad):
    # On a dark sample of a lit row, as a wave without a solution gives it: the share
    # would be undefined, and no warning level is above or below that.
    _, moves, _ = walking()
    field = moves.field.copy()
    field[7] = 0
    values = field.copy() if name == "field" else getattr(moves, name).copy()
    values[7] = bad
    with pytest.raises(CouplingError, match=rf"ModeMoves\.{name} .* evanescent"):
        replace(moves, **{"field": field, name: values})


def test_dark_samples_may_hold_any_finite_value():
    space, moves, _ = walking()
    dark = np.abs(moves.field[:, 0, 0]) < 1e-3 * np.max(np.abs(moves.field))
    assert 0 < np.sum(dark) < dark.size
    field = np.where(dark[:, None, None], 0, moves.field)
    plain = replace(moves, field=field)
    changed = {
        name: np.where(
            dark.reshape(-1, *[1] * (getattr(moves, name).ndim - 1)),
            -7e4,
            getattr(moves, name),
        )
        for name in ("direction", "retardance", "delay", "shift")
    }
    # Not read, so the same arithmetic on the same numbers.
    assert shifted_shares(replace(plain, **changed), (0.0, 0.0), space) == (
        shifted_shares(plain, (0.0, 0.0), space)
    )


def test_a_grid_with_other_columns_is_refused():
    _, moves, _ = walking()
    with pytest.raises(CouplingError, match=r"1200 columns and .* has 800"):
        shifted_shares(moves, (0.0, 0.0), FreeGrid(70e-6, 40, 60e-6, 20))
