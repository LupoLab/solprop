# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The carrier lattice of an envelope grid, and the twin grids of field/envelope parity.

The references are independent of the code under test: the carrier against
``exp(1j omega0 t_fine)`` and against a circular shift of the spectrum (``np.roll``),
the move against the requested grid's own axes, and the state map against the same
pulse built by :meth:`~solprop.pulses.GaussianPulse.build` on each grid.
"""

import dataclasses
import itertools
import math

import numpy as np
import pytest

from bounds import EPS, assert_within, fft_bound
from envelope_grids import active_bins, parity_tolerance, state_map, twin_envelope_grid
from solprop.grid import EnvelopeGrid, FieldGrid
from solprop.pulses import GaussianPulse
from solprop.translate.crystal_envelope import (
    LATTICE_TOLERANCE,
    QUALIFIED_COLLAR_FRACTION,
    carrier_lattice,
    carrier_samples,
    collar_qualifies,
    moved_grid,
)

NINE = list(
    itertools.product(
        (800e-9, 1030e-9, 616e-9),
        ((400e-9, 1000e-9), (450e-9, 3000e-9), (700e-9, 900e-9)),
    )
)
"""Reference wavelength and limits, m, of the nine grids: carriers on and off the
lattice, even and odd carrier bins, and one carrier outside its own band."""


def _grid(reference: float, limits: tuple[float, float]) -> EnvelopeGrid:
    """The requested grid of one of the nine cases."""
    return EnvelopeGrid.from_limits(1e-4, reference, limits, 1e-13, thg=True)


def _field_grid() -> FieldGrid:
    """The field grid of the twin cases: n_t 216, n_to 432, active bins 20 to 105."""
    return FieldGrid.from_limits(1e-4, 800e-9, (400e-9, 1000e-9), 1e-13, ffac=4.5)


@pytest.mark.parametrize(("reference", "limits"), NINE)
def test_lattice_of_a_moved_grid_is_integer(reference, limits):
    lattice = carrier_lattice(moved_grid(_grid(reference, limits)))
    # The moved carrier is 2 pi c / (2 pi c / (m d_omega)) over d_omega: a few
    # roundings of m.
    assert abs(lattice.mu - lattice.bin) <= 1e-12 * lattice.bin
    assert lattice.on_lattice
    assert lattice.lowest > 0
    assert lattice.highest > lattice.lowest


@pytest.mark.parametrize(("reference", "limits"), NINE)
def test_move_changes_only_the_carrier(reference, limits):
    grid = _grid(reference, limits)
    moved = moved_grid(grid)
    for name in ("t", "t_fine"):
        assert np.array_equal(getattr(moved, name), getattr(grid, name)), name
    for name in ("dt", "dt_fine", "n_t", "n_to", "length", "ffac"):
        assert getattr(moved, name) == getattr(grid, name), name
    assert moved.t_collar == grid.t_collar
    assert moved.omega_collar == grid.omega_collar
    assert abs(moved.omega0 - grid.omega0) <= 0.5 * grid.d_omega * (1 + 1e-12)
    assert moved_grid(moved) is moved

    # No lattice bin of the active band is lost: the moved coarse axis holds every
    # integer bin strictly inside (omega_min/2, 1.1 omega_max), and the active set's
    # edges sit within a bin of the requested grid's rounded ones.
    requested, kept = active_bins(grid), active_bins(moved)
    low = 0.5 * grid.omega_min / grid.d_omega
    high = grid.omega_max_window / grid.d_omega
    wanted = np.arange(math.floor(low) + 1, math.ceil(high))
    assert np.array_equal(kept, wanted)
    assert abs(int(kept[0]) - int(requested[0])) <= 1
    assert abs(int(kept[-1]) - int(requested[-1])) <= 1
    # The pulse band of the request, rounded to the lattice, stays inside.
    lattice = carrier_lattice(grid)
    offsets = np.rint((grid.omega - grid.omega0) / grid.d_omega)
    band = np.rint(lattice.mu + offsets[grid.inband_mask]).astype(int)
    assert band.size > 0
    assert np.isin(band, kept).all()


def test_move_validates_with_a_bin_at_absolute_zero():
    # validate() compares the axis with no absolute slack, so a bin at absolute zero
    # holds only if the move builds the axis by the class's own formula.
    grid = EnvelopeGrid.from_limits(1e-4, 1030e-9, (300e-9, 2e-6), 5e-14, thg=True)
    assert not carrier_lattice(grid).on_lattice
    moved = moved_grid(grid)
    lattice = carrier_lattice(moved)
    offsets = np.rint((moved.omega - moved.omega0) / moved.d_omega)
    assert (lattice.bin + offsets == 0).any()
    assert lattice.on_lattice


def test_a_grid_on_the_lattice_is_not_copied():
    grid = _grid(800e-9, (400e-9, 1000e-9))
    assert carrier_lattice(grid).on_lattice
    assert moved_grid(grid) is grid


@pytest.mark.parametrize(("reference", "limits"), NINE)
def test_carrier_is_the_integer_form(reference, limits):
    grid = moved_grid(_grid(reference, limits))
    m = carrier_lattice(grid).bin
    carrier = carrier_samples(grid)
    # The float product omega0 t has a relative rounding of about 2 EPS and a magnitude
    # up to pi m, so the float form errs by up to about 2 pi m EPS per sample.
    departure = np.max(np.abs(carrier - np.exp(1j * grid.omega0 * grid.t_fine)))
    assert departure <= 8e-15 * max(1, m)


def test_carrier_shifts_the_spectrum_by_its_bin_with_its_sign():
    rng = np.random.default_rng(20261213)
    parities = set()
    for reference, limits in NINE:
        grid = moved_grid(_grid(reference, limits))
        m = carrier_lattice(grid).bin
        parities.add(m % 2)
        x = rng.standard_normal(grid.n_to) + 1j * rng.standard_normal(grid.n_to)
        spectrum = np.fft.fft(x)
        expected = (-1.0) ** m * np.roll(spectrum, m)
        # One FFT and a pointwise product against the oracle's exact roll: the
        # repository's fixed per-transform ladder bound, set before any measurement
        # and generous by design (measured 2e-3 to 3e-3 of it).
        bound = fft_bound(grid.n_to)
        assert_within(
            np.fft.fft(x * carrier_samples(grid)),
            expected,
            bound,
            scale=np.max(np.abs(spectrum)),
            elementwise=False,
            what=f"m = {m}",
        )
    # The sign (-1)^m is invisible at even m: both parities must be among the cases.
    assert parities == {0, 1}


def test_carrier_off_the_lattice_is_the_float_form():
    grid = _grid(1030e-9, (400e-9, 1000e-9))
    lattice = carrier_lattice(grid)
    assert abs(lattice.mu - lattice.bin) > 1e3 * LATTICE_TOLERANCE
    carrier = carrier_samples(grid)
    assert np.array_equal(carrier, np.exp(1j * grid.omega0 * grid.t_fine))
    # Not periodic on the window: the integer form at the nearest bin differs.
    moved = carrier_samples(moved_grid(grid))
    assert np.max(np.abs(carrier - moved)) > 0.1


def test_default_collar_qualifies_and_a_narrow_one_does_not():
    limits = (400e-9, 1000e-9)
    assert collar_qualifies(EnvelopeGrid.from_limits(1e-4, 800e-9, limits, 1e-13))
    narrow = EnvelopeGrid.from_limits(
        1e-4, 800e-9, limits, 1e-13, thg=True, collar_fraction=0.0
    )
    assert not collar_qualifies(narrow)
    # The measured case: a request of 133.9 fs in a realised period of 167.4 fs.
    assert (
        pytest.approx((167.4 - 133.9) / 2 / 167.4, abs=1e-3)
        == QUALIFIED_COLLAR_FRACTION
    )


def test_one_narrow_side_is_enough_to_refuse():
    grid = moved_grid(_grid(1030e-9, (400e-9, 1000e-9)))
    collar = grid.t_collar
    narrow = dataclasses.replace(
        collar, one_high=collar.zero_high - 0.5 * collar.width_high
    )
    assert collar_qualifies(grid)
    assert not collar_qualifies(dataclasses.replace(grid, t_collar=narrow))


@pytest.mark.parametrize("m", [48, 49])
def test_twin_grid_shares_the_lattice(m):
    field = _field_grid()
    field_bins = active_bins(field)
    assert (field.n_t, field.n_to, field_bins[0], field_bins[-1]) == (216, 432, 20, 105)
    twin = twin_envelope_grid(field, m=m)
    assert (twin.n_t, twin.n_to) == (116, 348)
    assert twin.d_omega == field.d_omega
    assert carrier_lattice(twin).bin == m
    assert np.array_equal(active_bins(twin), field_bins)

    pulse = GaussianPulse(wavelength=800e-9, fwhm=10e-15, energy=1.0)
    built = pulse.build(twin)
    mapped = state_map(pulse.build(field), field, twin)
    # Two pulse builds, each an FFT round trip of at most 216 samples, and the map's
    # one scaling: 64 round trips' worth leaves room for the builds' own arithmetic
    # (spectral sampling and energy normalisation), which is not counted here. The
    # map's errors this guards against are of order one (the sign, a factor 2, a
    # bin), so the slack over the measured 3e-15 costs no power to detect them.
    bound = 64 * fft_bound(216)
    scale = np.max(np.abs(built))
    assert_within(mapped, built, bound, scale=scale, what=f"state map, m = {m}")
    if m % 2:
        # Without the sign the map is wrong by twice the state at odd m.
        departure = np.max(np.abs((-1.0) ** m * mapped - built)) / scale
        assert departure > 1


def test_twin_grid_sizes_follow_the_order_and_the_request():
    field = _field_grid()
    # 2h - l = 190: the smallest multiple of n_t = 116 above it is 232.
    assert twin_envelope_grid(field, order=2).n_to == 232
    given = twin_envelope_grid(field, m=48, n_t=120, n_to=360)
    assert (given.n_t, given.n_to) == (120, 360)


def test_twin_grid_refuses_a_split_active_set():
    field = FieldGrid.from_limits(1e-4, 1200e-9, (400e-9, 2400e-9), 2e-13)
    # The band's lower edge, omega_min / 2, falls on lattice bin 16 to rounding.
    edge = 0.5 * field.omega_min / field.d_omega
    assert abs(edge - 16) <= 64 * EPS * 16
    with pytest.raises(AssertionError, match="active bins differ"):
        twin_envelope_grid(field)


def test_parity_tolerance_value():
    field = _field_grid()
    tolerance = parity_tolerance(
        field, steps=8, stages=7, lipschitz=0.0, length=1e-4, r_collar=0.0
    )
    # 2 (4 * 512 * 9 + 200) unit roundoffs per stage, 56 stages: 37264 * 56 * 2**-53.
    assert tolerance == pytest.approx(2.3e-10, rel=0.05)
    assert parity_tolerance(
        field, steps=8, stages=7, lipschitz=0.0, length=1e-4, r_collar=1e-12
    ) == pytest.approx(tolerance + 4e-12, rel=1e-12)
