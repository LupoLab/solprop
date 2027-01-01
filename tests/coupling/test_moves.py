# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The energy that a move carries out of a periodic window (SEP 62 section 5.5)."""

import math

import numpy as np
import pytest
from scipy.special import erf

from solprop.coupling.moves import energy_outside, share_outside_window
from solprop.exceptions import CouplingError

WINDOW = 1e-12
N_BAND = 121
# Intensity exp(-t^2 / WIDTH^2), whose spectrum ends far inside the band.
WIDTH = 60e-15
# The window is read in cells of 8 fs. Their midpoint rule is off by the square of the
# cell over 24 times the profile's slope at the edge, at most 0.484 / WIDTH^2; the next
# order adds some 2 % of that.
CELL_ERROR = 1.05 * 0.484 / 24 * (WINDOW / 125 / WIDTH) ** 2
OFFSET = 2 * math.pi / WINDOW * (np.arange(N_BAND) - N_BAND // 2)


def _pulse(arrival: float = 0.0) -> np.ndarray:
    """Return the amplitudes of a Gaussian ``arrival`` after the window's middle."""
    late = np.exp(1j * OFFSET * (WINDOW / 2 + arrival))
    return np.exp(-((OFFSET * WIDTH) ** 2) / 2) * late


def _outside(delay: float) -> float:
    """Return the share of a Gaussian at ``delay`` that is past the window's end."""
    return (1 + erf((delay - WINDOW / 2) / WIDTH)) / 2


@pytest.mark.parametrize("delay", [-0.45, 0.0, 0.3, 0.45, 0.5, 0.52, 1.0, 30.0, -1e6])
def test_a_moved_gaussian_is_outside_by_its_error_function(delay: float):
    amplitudes = _pulse()[None]
    total = np.sum(np.abs(amplitudes) ** 2)
    share = energy_outside(amplitudes, np.full((1, N_BAND), delay)) / total
    assert share == pytest.approx(_outside(abs(delay) * WINDOW), abs=CELL_ERROR)


def test_a_single_bin_fills_its_window():
    record = np.array([[2.0 + 0.0j]])
    assert energy_outside(record, np.array([[0.0]])) == pytest.approx(0.0, abs=1e-15)
    assert energy_outside(record, np.array([[1.0]])) == pytest.approx(4.0, rel=1e-12)


def test_the_parts_of_a_column_move_by_their_own_delays():
    """Two modes that part in time, on columns of which most are dark."""
    weights = np.zeros((6, 2))
    weights[0], weights[5] = (1.0, 2.0), (3.0, 0.0)
    delays = np.array([0.1, 0.52]) * WINDOW
    removed = 5e-12

    def parts(columns: slice) -> tuple[np.ndarray, np.ndarray]:
        amplitudes = np.sqrt(weights[columns])[:, :, None] * _pulse()
        moves = np.broadcast_to(delays[:, None] + removed, amplitudes.shape)
        return amplitudes, moves

    whole = share_outside_window(parts, [slice(0, 6)], removed, WINDOW)
    split = share_outside_window(
        parts, [slice(0, 2), slice(2, 4), slice(4, 6)], removed, WINDOW
    )
    assert split == pytest.approx(whole, rel=1e-13)
    # Only the second mode of the first column, 2 of 6 in energy, reaches the end.
    assert whole == pytest.approx(
        2 / 6 * _outside(0.52 * WINDOW), abs=2 / 6 * CELL_ERROR
    )


def test_a_dark_plane_moves_nothing():
    def parts(columns: slice) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros((2, 1, N_BAND), complex), np.full((2, 1, N_BAND), 1.0)

    assert share_outside_window(parts, [slice(0, 2)], 0.0, WINDOW) == 0.0


@pytest.mark.parametrize("bad", [math.nan, math.inf])
@pytest.mark.parametrize("name", ["amplitudes", "delays"])
def test_values_that_are_not_finite_are_refused(name: str, bad: float):
    """On one bin of one of two columns: the share would be undefined."""
    values = {
        "amplitudes": np.stack([_pulse(), _pulse()])[:, None],
        "delays": np.zeros((2, 1, N_BAND)),
    }
    values["amplitudes"][1, 0, 3] = 0
    values[name][1, 0, 3] = bad

    def parts(columns: slice) -> tuple[np.ndarray, np.ndarray]:
        return values["amplitudes"][columns], values["delays"][columns]

    with pytest.raises(CouplingError, match=f"{name} .* not finite"):
        share_outside_window(parts, [slice(0, 1), slice(1, 2)], 0.0, WINDOW)


def test_a_sign_flip_in_the_band_reads_light_outside():
    """The stated limit: an amplitude must be continuous in frequency."""
    smooth = _pulse()
    flipped = np.where(OFFSET > 0, -smooth, smooth)
    total = np.sum(np.abs(smooth) ** 2)
    moves = np.full((1, N_BAND), 0.1)
    assert energy_outside(smooth[None], moves) / total < 1e-12
    assert energy_outside(flipped[None], moves) / total > 1e-3
