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
import re

import numpy as np
import pytest

from bounds import EPS, assert_within, fft_bound
from envelope_grids import active_bins, parity_tolerance, state_map, twin_envelope_grid
from solprop._ownership import is_held
from solprop.exceptions import GridError
from solprop.grid import EnvelopeGrid, FieldGrid
from solprop.pulses import GaussianPulse
from solprop.translate import crystal_envelope
from solprop.translate.crystal_assembly import kerr_support_refusal
from solprop.translate.crystal_envelope import (
    LATTICE_TOLERANCE,
    QUALIFIED_COLLAR_FRACTION,
    CarrierLattice,
    _rule_holds,
    carrier_lattice,
    carrier_samples,
    collar_qualifies,
    envelope_support_refusal,
    kerr_harmonics_on_band,
    moved_grid,
    skipped_terms,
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

    # On these nine grids the moved coarse axis holds every integer bin strictly
    # inside (omega_min/2, 1.1 omega_max). That is not a property of the move: on
    # other grids (without thg, or oversampled) the axis ends one lattice bin short of
    # that interval, as the requested axis did by a fraction of a bin, and the bin it
    # lacks lies in the spectral collar. What holds in general is checked after it:
    # the active set's edges sit within a bin of the requested grid's rounded ones,
    # and the requested in-band bins are kept.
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


def test_a_carrier_below_one_bin_is_refused_by_name():
    # A window shorter than half a carrier period: the nearest lattice bin is 0.
    grid = EnvelopeGrid.from_limits(1e-4, 1e-3, (400e-9, 1000e-9), 2e-14)
    assert carrier_lattice(grid).bin == 0
    with pytest.raises(GridError, match=r"mu = .* lattice bin 0"):
        moved_grid(grid)


def test_carrier_samples_are_held():
    for grid in (
        moved_grid(_grid(1030e-9, (400e-9, 1000e-9))),
        _grid(1030e-9, (400e-9, 1000e-9)),
    ):
        carrier = carrier_samples(grid)
        assert not carrier.flags.writeable
        assert carrier.flags.c_contiguous
        assert is_held(carrier)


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
        1e-4, 800e-9, limits, 1e-13, thg=True, collar_fraction=0.02
    )
    assert not narrow.periodic
    assert not collar_qualifies(narrow)
    # A periodic window (collar_fraction=0) has no collar: its nominal collar lies
    # outside the window, each side half of it wide, and does not qualify.
    periodic = EnvelopeGrid.from_limits(
        1e-4, 800e-9, limits, 1e-13, thg=True, collar_fraction=0.0
    )
    assert periodic.periodic
    assert periodic.t_collar.width_low > QUALIFIED_COLLAR_FRACTION * (
        periodic.n_to * periodic.dt_fine
    )
    assert not collar_qualifies(periodic)
    # A collar placed inside the window is 0.1 T less a rounding: the slack admits it.
    inside = EnvelopeGrid.from_limits(
        1e-4, 616e-9, (300e-9, 2e-6), 3e-14, thg=True, collar_placement="inside"
    )
    period = inside.n_to * inside.dt_fine
    least = min(inside.t_collar.width_low, inside.t_collar.width_high)
    assert least < QUALIFIED_COLLAR_FRACTION * period
    assert least >= QUALIFIED_COLLAR_FRACTION * period * (1 - 1e-15)
    assert collar_qualifies(inside)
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
    # The temporal window, the spectral collar and the oversampling are the field
    # grid's, so the two grids window and absorb alike.
    assert twin.t_collar == field.t_collar
    assert twin.omega_collar == field.omega_collar
    assert twin.ffac == field.ffac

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
    # Strictly above the limit: with n_t = 2h - l = 190 the default is 2 x 190.
    assert twin_envelope_grid(field, order=2, n_t=190).n_to == 380
    given = twin_envelope_grid(field, m=48, n_t=120, n_to=360)
    assert (given.n_t, given.n_to) == (120, 360)


def test_state_map_keeps_the_field_amplitude_at_dc_and_nyquist():
    field = _field_grid()
    twin = twin_envelope_grid(field, n_t=240, n_to=720)
    nyquist = field.n_t // 2
    targets = carrier_lattice(twin).bin + np.rint(
        (twin.omega - twin.omega0) / twin.d_omega
    )
    assert {0, nyquist, 30} <= set(targets.astype(int).tolist())  # premise
    t = twin.t
    k = np.arange(field.n_omega)
    offsets = targets - carrier_lattice(twin).bin
    for bin_, amplitude in ((0, 0.7), (nyquist, -0.4), (30, 1.3 - 0.2j)):
        # The real field Re(a exp(i k d_omega t)) on the centred axis: a raw forward
        # DFT stores n_t (-1)^k a, halved for an interior bin's analytic pair.
        state = np.zeros(field.n_omega, dtype=complex)
        whole = bin_ in {0, nyquist}
        state[bin_] = field.n_t * (-1.0) ** bin_ * amplitude * (1.0 if whole else 0.5)
        # One transform each, against float phases of up to about pi bin_: the
        # repository's per-transform ladder bound (measured below 1e-13).
        own = np.fft.irfft(state * (-1.0) ** k, field.n_t)
        own_expected = np.real(amplitude * np.exp(1j * bin_ * field.d_omega * field.t))
        bound = fft_bound(field.n_t)
        assert_within(own, own_expected, bound, scale=1, what=f"field bin {bin_}")
        stored = state_map(state, field, twin) * (-1.0) ** offsets
        mapped = np.real(np.fft.ifft(stored) * np.exp(1j * twin.omega0 * t))
        expected = np.real(amplitude * np.exp(1j * bin_ * field.d_omega * t))
        bound = fft_bound(twin.n_t)
        assert_within(mapped, expected, bound, scale=1, what=f"envelope, bin {bin_}")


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


# The temporal rules and the skip condition. The oracle builds the products with NumPy
# alone: the real field Re(sum_k S_k exp(i k d_omega t)) on a real grid that holds
# three times the highest bin, its exact quadratic and cubic products, and the
# kernel's envelope formulas on an envelope grid of n samples (SEP 8 Appendix C.1):
#   chi2: P_A = 1/2 Q(A, A) c + Q_s(A, A*) c*, Q(X, Y)_i = 2 d_iJ (X Y)_J (Voigt),
#   Kerr: P_A = chi3/4 [s A c^2 + G + conj(G) c*^2], s = A.A, n = A.A*,
#         G = s A* + 2 n A,
# with c = exp(+i omega0 t) on the centred axis t_n = (n - n/2) T/n. An alias moves a
# product by a multiple of n bins; the widest distance from a product's support to an
# in-band bin is 2h - l (chi2: the sum reaches 2h, the difference -(h - l)) and 3h - l
# (Kerr: the third harmonic reaches 3h, the doubly conjugated group l - 2h).

_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def _voigt(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The six Voigt products of two (3, n) fields, off-diagonal ones doubled."""
    return np.array([x[a] * y[b] * (1 if a == b else 2) for a, b in _VOIGT])


def _real_products(spectra, bins, d, chi3, n_real):
    """Exact in-band phasors of 2 d:EE + chi3 (E.E) E on a real grid of n_real.

    E(t_n) = Re(sum_k S_k exp(2 pi i k (n - n_real/2) / n_real)); the phasor of bin k
    is P_k with P(t) = Re(sum_k P_k exp(i k d_omega t)).
    """
    signs = (-1.0) ** bins
    half = np.zeros((3, n_real // 2 + 1), dtype=complex)
    half[:, bins] = 0.5 * n_real * signs * spectra
    field = np.fft.irfft(half, n_real, axis=-1)
    product = 2.0 * d @ _voigt(field, field)
    product = product + chi3 * np.sum(field * field, axis=0) * field
    return 2.0 / n_real * signs * np.fft.rfft(product, axis=-1)[:, bins]


def _envelope_products(spectra, bins, m, n, d, chi3, *, harmonics=True):
    """In-band phasors of the kernel's envelope products on n samples, carrier m."""
    offsets = bins - m
    signs = (-1.0) ** offsets
    stored = np.zeros((3, n), dtype=complex)
    stored[:, offsets % n] = n * signs * spectra
    a = np.fft.ifft(stored, axis=-1)
    carrier = np.exp(2j * np.pi * m * (np.arange(n) - n / 2) / n)
    sym = np.real(_voigt(a, np.conj(a)))  # Re(A_j A_k*), off-diagonal doubled
    out = 0.5 * (2.0 * d @ _voigt(a, a)) * carrier + (2.0 * d @ sym) * np.conj(carrier)
    if chi3:
        s = np.sum(a * a, axis=0)
        g = s * np.conj(a) + 2.0 * np.sum(np.abs(a) ** 2, axis=0) * a
        out = out + 0.25 * chi3 * g
        if harmonics:
            out = out + 0.25 * chi3 * s * a * carrier**2
            out = out + 0.25 * chi3 * np.conj(g) * np.conj(carrier) ** 2
    return signs * np.fft.fft(out, axis=-1)[:, offsets % n] / n


def _in_band_departure(lowest, highest, m, n, order, *, harmonics=True):
    """Normwise in-band departure of the envelope products from the real ones.

    Two tones, at the band's edges l and h, with random complex vectors: the pair
    the widest alias joins. Order 2 is chi2 alone (random d), order 3 Kerr alone.
    Returns the departure and the oracle's real-grid size.
    """
    rng = np.random.default_rng(1000 * lowest + highest + m)
    bins = np.arange(lowest, highest + 1)
    spectra = np.zeros((3, bins.size), dtype=complex)
    spectra[:, [0, -1]] = rng.standard_normal((3, 2)) + 1j * rng.standard_normal((3, 2))
    d = rng.standard_normal((3, 6)) if order == 2 else np.zeros((3, 6))
    chi3 = 0.7 if order == 3 else 0.0
    n_real = 8 * (3 * highest + 8)
    expected = _real_products(spectra, bins, d, chi3, n_real)
    actual = _envelope_products(spectra, bins, m, n, d, chi3, harmonics=harmonics)
    return np.linalg.norm(actual - expected) / np.linalg.norm(expected), n_real


def _oracle_bound(n_real: int) -> float:
    """Bound the oracle's rounding: four transforms (the real field and its product,
    the envelope and its products) at the repository's fixed per-transform ladder
    bound, set before any measurement and generous by design (measured 3e-16 to
    4e-14, 1e-4 to 7e-3 of it). The aliases it separates from rounding are 0.07 or
    more, so the slack costs no power to detect them."""
    return 4 * fft_bound(n_real)


ALIAS_FLOOR = 1e-2
"""The least in-band departure asserted at a rule's equality: the alias of the
edge tones lands on the band with a weight of order one (measured 0.59 to 2.3 for
the quadratic rule and 0.088 to 0.27 for the cubic one, so the floor lies a factor
8.8 below the least)."""

RULE_BANDS = [
    (20, 105, 48),  # the carrier inside the band, even bin
    (20, 105, 49),  # inside, odd
    (20, 105, 10),  # below the band, even
    (20, 105, 111),  # above the band, odd
    (7, 96, 49),  # odd 2h - l and 3h - l
]
"""(l, h, m): absolute band edges and carrier bin; every band has 3 l <= h, so the
Kerr term keeps its harmonic groups."""


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize(("lowest", "highest", "m"), RULE_BANDS)
def test_rule_at_equality_aliases_and_one_above_does_not(order, lowest, highest, m):
    limit = order * highest - lowest
    assert 3 * lowest <= highest  # premise: Kerr keeps its harmonic groups
    at, n_real = _in_band_departure(lowest, highest, m, limit, order)
    above, _ = _in_band_departure(lowest, highest, m, limit + 1, order)
    assert at > ALIAS_FLOOR, f"n = {limit}: departure {at:.2e}"
    assert above <= _oracle_bound(n_real), f"n = {limit + 1}: departure {above:.2e}"
    assert not _rule_holds(limit, lowest, highest, order)
    assert _rule_holds(limit + 1, lowest, highest, order)


@pytest.mark.parametrize(
    ("lowest", "highest"), [(20, 105), (7, 96), (40, 119), (100, 299)]
)
def test_rules_are_strict(lowest, highest):
    for order in (2, 3):
        limit = order * highest - lowest
        assert not _rule_holds(limit, lowest, highest, order)
        assert _rule_holds(limit + 1, lowest, highest, order)
        assert not _rule_holds(limit - 1, lowest, highest, order)


SKIP_BANDS = [
    (40, 119, 80),  # 3l - h = 1: skipped
    (40, 119, 81),
    (40, 119, 30),  # carrier below the band
    (40, 120, 80),  # 3l = h: the harmonics touch the band
    (40, 120, 81),
    (40, 121, 125),  # 3l < h; carrier above the band, odd
    (100, 299, 200),
    (100, 300, 201),
]


def _lattice(lowest: int, highest: int, m: int) -> CarrierLattice:
    """A carrier lattice on bin m with the active band [lowest, highest]."""
    return CarrierLattice(
        mu=float(m),
        bin=m,
        lowest=float(lowest),
        highest=float(highest),
        on_lattice=True,
    )


@pytest.mark.parametrize(("lowest", "highest", "m"), SKIP_BANDS)
def test_skipping_the_harmonic_groups_is_exact_iff_three_l_above_h(lowest, highest, m):
    off_band = 3 * lowest > highest
    assert kerr_harmonics_on_band(_lattice(lowest, highest, m)) is (not off_band)
    # On a window that holds the full cubic, the skipped groups are the departure.
    wide = 3 * highest - lowest + 1
    departure, n_real = _in_band_departure(lowest, highest, m, wide, 3, harmonics=False)
    if off_band:
        assert departure <= _oracle_bound(n_real)
        # With the groups skipped, the quadratic rule's window is enough for Kerr.
        narrow = 2 * highest - lowest + 1
        departure, _ = _in_band_departure(
            lowest, highest, m, narrow, 3, harmonics=False
        )
        assert departure <= _oracle_bound(n_real)
    else:
        assert departure > ALIAS_FLOOR


def test_harmonics_skip_condition():
    assert not kerr_harmonics_on_band(_lattice(40, 119, 80))
    assert kerr_harmonics_on_band(_lattice(40, 120, 80))
    assert kerr_harmonics_on_band(_lattice(40, 121, 80))
    # At 3l = h on the lattice, the rounding of mu (shared by both edges) does not
    # decide: 3 (l + e) > h + e for any e > 0.
    rounded = CarrierLattice(
        mu=80.00000000000001,
        bin=80,
        lowest=40.00000000000001,
        highest=120.00000000000001,
        on_lattice=True,
    )
    assert 3 * rounded.lowest > rounded.highest
    assert kerr_harmonics_on_band(rounded)
    # In absolute bins: with the offsets from the carrier the verdict would change.
    assert not kerr_harmonics_on_band(_lattice(40, 119, 30))
    assert kerr_harmonics_on_band(_lattice(40, 120, 125))

    narrow = twin_envelope_grid(
        FieldGrid.from_limits(1e-4, 800e-9, (700e-9, 900e-9), 1e-13)
    )
    lattice = carrier_lattice(narrow)
    assert lattice.highest / lattice.lowest < 3
    assert not kerr_harmonics_on_band(lattice)
    assert skipped_terms(lattice, 5e-22) == (
        "Kerr third-harmonic group",
        "Kerr doubly conjugated group",
    )
    assert skipped_terms(lattice, 0.0) == ()
    # With the groups skipped, a window between 2h - l = 96 and 3h - l = 155 runs Kerr.
    assert (round(lattice.lowest), round(lattice.highest)) == (22, 59)
    between = twin_envelope_grid(
        FieldGrid.from_limits(1e-4, 800e-9, (700e-9, 900e-9), 1e-13), n_to=104
    )
    assert envelope_support_refusal(between, 5e-22, 0.45) is None
    assert (
        skipped_terms(carrier_lattice(twin_envelope_grid(_field_grid())), 5e-22) == ()
    )


def test_rule_through_a_grid():
    field = _field_grid()
    lattice = carrier_lattice(twin_envelope_grid(field))
    assert (round(lattice.lowest), round(lattice.highest)) == (20, 105)
    # 3h - l = 295 and 2h - l = 190.
    assert (
        envelope_support_refusal(twin_envelope_grid(field, n_to=348), 5e-22, 0.45)
        is None
    )
    middle = twin_envelope_grid(field, n_to=232)
    assert envelope_support_refusal(middle, 0.0, 0.6) is None
    text = envelope_support_refusal(middle, 5e-22, 0.45)
    assert text is not None
    assert "232" in text
    assert "295" in text
    assert "EnvelopeGrid.from_limits(..., ffac=...)" in text
    # The bounds subtract l: windows above 2h - l and 3h - l but not above 2h = 210
    # and 3h = 315 pass.
    assert (
        envelope_support_refusal(twin_envelope_grid(field, n_t=200, n_to=200), 0.0, 0.6)
        is None
    )
    assert (
        envelope_support_refusal(
            twin_envelope_grid(field, n_t=150, n_to=300), 5e-22, 0.45
        )
        is None
    )
    small = twin_envelope_grid(field, n_to=116)
    text = envelope_support_refusal(small, 0.0, 0.6)
    assert text is not None
    assert "116" in text
    assert "190" in text
    assert "EnvelopeGrid.from_limits(..., ffac=...)" in text
    # The rule is applied whatever d, and the text says so rather than blaming
    # quadratic products a crystal may not have.
    assert "under the quadratic rule, which the crystal route applies whatever" in text
    assert "for the quadratic products" not in text
    assert "Kerr" not in text
    # With Kerr present the quadratic rule, applied always, refuses first and names
    # the cubic rule's bound as well.
    both = envelope_support_refusal(small, 5e-22, 0.45)
    assert both is not None
    assert both.startswith(text.split("; the grid has ffac")[0])
    assert "3 x 105 - 20 = 295" in both


def test_rule_uses_absolute_bins():
    field = _field_grid()
    grids = [twin_envelope_grid(field, m=m, n_t=120, n_to=240) for m in (48, 60)]
    lattices = [carrier_lattice(grid) for grid in grids]
    assert [lattice.bin for lattice in lattices] == [48, 60]
    # The lattice's edges carry the rounding of mu; they are the same bins.
    for name in ("lowest", "highest"):
        values = [getattr(lattice, name) for lattice in lattices]
        assert values[0] == pytest.approx(values[1], abs=1e-12 * 105)
    verdicts = [envelope_support_refusal(grid, 5e-22, 0.45) for grid in grids]
    # 2h - l = 190 < 240 <= 295 = 3h - l: the Kerr rule refuses both alike.
    assert all(verdict is not None and "295" in verdict for verdict in verdicts)
    assert verdicts[0] == verdicts[1]


def test_margin_refused_first():
    field = _field_grid()
    expected = kerr_support_refusal(field, 5e-22, 0.5)
    assert expected is not None
    assert expected.startswith("chi3 is")
    # Refused first: on a window the temporal rules refuse as well.
    small = twin_envelope_grid(field, n_to=116)
    assert envelope_support_refusal(small, 5e-22, 0.5) == expected
    text = envelope_support_refusal(small, 5e-22, 0.45)
    assert text is not None
    assert text != expected
    # Without Kerr the one-half rule does not apply.
    assert envelope_support_refusal(twin_envelope_grid(field), 0.0, 0.6) is None


def test_default_grids():
    grid = moved_grid(
        EnvelopeGrid.from_limits(1e-4, 800e-9, (400e-9, 1000e-9), 1e-13, thg=True)
    )
    lattice = carrier_lattice(grid)
    assert (grid.n_to, round(lattice.lowest), round(lattice.highest)) == (288, 20, 105)
    assert envelope_support_refusal(grid, 0.0, 0.6) is None
    text = envelope_support_refusal(grid, 5e-22, 0.45)
    assert text is not None
    assert "288" in text
    assert "295" in text

    wider = moved_grid(
        EnvelopeGrid.from_limits(
            1e-4, 800e-9, (400e-9, 1000e-9), 1e-13, thg=True, ffac=7.0
        )
    )
    lattice = carrier_lattice(wider)
    assert wider.n_to == 384
    assert 3 * round(lattice.highest) - round(lattice.lowest) == 338
    assert envelope_support_refusal(wider, 5e-22, 0.45) is None


def test_rule_off_the_lattice_uses_the_real_bins():
    limits = (400e-9, 1e-6)
    grid = EnvelopeGrid.from_limits(1e-4, 1030e-9, limits, 1e-13, thg=True)
    lattice = carrier_lattice(grid)
    assert not lattice.on_lattice
    assert grid.n_to > 3 * lattice.highest - lattice.lowest
    assert envelope_support_refusal(grid, 5e-22, 0.45) is None
    coarse = EnvelopeGrid.from_limits(1e-4, 1030e-9, limits, 1e-13, thg=True, ffac=2.0)
    lattice = carrier_lattice(coarse)
    assert not lattice.on_lattice
    limit = 2 * lattice.highest - lattice.lowest
    assert coarse.n_to == 128
    assert limit == pytest.approx(185.635, abs=1e-3)
    text = envelope_support_refusal(coarse, 0.0, 0.6)
    assert text is not None
    assert "185.635" in text


def test_no_kerr_coefficient_is_no_kerr_term():
    # A medium's chi3 of None is no Kerr term, as on the field route
    # (kerr_support_refusal): no skipped group, no margin rule, no cubic rule.
    narrow = carrier_lattice(
        twin_envelope_grid(FieldGrid.from_limits(1e-4, 800e-9, (700e-9, 900e-9), 1e-13))
    )
    assert skipped_terms(narrow, 5e-22) != ()
    assert skipped_terms(narrow, None) == ()
    field = _field_grid()
    middle = twin_envelope_grid(field, n_to=232)  # quadratic rule holds, cubic not
    assert envelope_support_refusal(middle, 5e-22, 0.45) is not None
    assert envelope_support_refusal(middle, None, 0.6) is None
    assert envelope_support_refusal(middle, None, 0.6) == envelope_support_refusal(
        middle, 0.0, 0.6
    )
    small = twin_envelope_grid(field, n_to=116)
    assert envelope_support_refusal(small, None, 0.6) == envelope_support_refusal(
        small, 0.0, 0.6
    )
    assert kerr_support_refusal(field, None, 0.6) is None


def test_kerr_harmonic_groups_are_public():
    assert "KERR_HARMONIC_GROUPS" in crystal_envelope.__all__
    assert crystal_envelope.KERR_HARMONIC_GROUPS == (
        "Kerr third-harmonic group",
        "Kerr doubly conjugated group",
    )


# --- the oversampling factor a temporal refusal names (SEP 8 sections 4.9 and 6.7) ---

_NAMED_FFAC = re.compile(
    r"; the grid has ffac = ([0-9.]+): build it with ffac of about "
    r"([0-9.]+) or more, EnvelopeGrid\.from_limits\(\.\.\., "
    r"ffac=\.\.\.\) with no dt requested$"
)


def _requested(
    reference: float,
    limits: tuple[float, float],
    trange: float,
    thg: bool,
    ffac: float | None,
    lattice: bool,
) -> EnvelopeGrid:
    """A grid from_limits builds without dt, moved onto the lattice if `lattice`."""
    grid = EnvelopeGrid.from_limits(1e-4, reference, limits, trange, thg=thg, ffac=ffac)
    return moved_grid(grid) if lattice else grid


_FFAC_SCAN = [
    *itertools.product(
        (700e-9, 800e-9, 1030e-9),
        ((400e-9, 1000e-9), (300e-9, 2000e-9), (600e-9, 1600e-9)),
        (3e-14, 1e-13),
        (False, True),
        (None, 2.0, 3.0),
        (True, False),
    ),
    # Two grids whose named factor needs the half bin the carrier may have moved: the
    # band reaches an end of the coarse axis, and the bound of omega_min / 2 or
    # 1.1 omega_max counts from the requested carrier.
    (900e-9, (300e-9, 2000e-9), 3e-14, True, 3.0, True),
    (1030e-9, (600e-9, 1600e-9), 5e-14, True, 2.0, True),
]
"""Reference, limits, window, thg, ffac and whether moved, of the scanned grids."""


@pytest.mark.parametrize("chi3", [0.0, 5e-22])
def test_a_temporal_refusal_names_an_ffac_that_admits_the_rebuilt_grid(chi3):
    # Each scanned grid that a temporal rule refuses names an ffac above its own
    # (envelope_support_refusal: the window in bins is ffac times a span that does not
    # depend on ffac, and the rebuilt band is bounded from this grid). Rebuilt with it,
    # all else as requested and moved as before, the grid is admitted. The scan covers
    # both rules, both sides of the lattice, and bands that end inside the coarse axis
    # and that reach its end, where only the span bounds the rebuilt band.
    seen = set()
    for reference, limits, trange, thg, ffac, lattice in _FFAC_SCAN:
        grid = _requested(reference, limits, trange, thg, ffac, lattice)
        text = envelope_support_refusal(grid, chi3, 0.45)
        if text is None:
            continue
        named = _NAMED_FFAC.search(text)
        assert named is not None, text
        assert float(named.group(1)) == grid.ffac
        suffices = float(named.group(2))
        assert suffices > grid.ffac
        rebuilt = _requested(reference, limits, trange, thg, suffices, lattice)
        assert envelope_support_refusal(rebuilt, chi3, 0.45) is None, (
            reference,
            limits,
            trange,
            thg,
            ffac,
            lattice,
            suffices,
        )
        found = carrier_lattice(grid)
        half = grid.n_t // 2
        offsets = (round(found.lowest - found.mu), round(found.highest - found.mu))
        seen.add(("not more than 3 x" in text, "cubic"))
        seen.add((found.on_lattice, "lattice"))
        seen.add((offsets[0] == -half or offsets[1] == half - 1, "axis end"))
    rules = {True, False} if chi3 else {False}
    assert seen == {
        *((rule, "cubic") for rule in rules),
        (True, "lattice"),
        (False, "lattice"),
        (True, "axis end"),
        (False, "axis end"),
    }


def test_the_named_ffac_holds_where_the_band_reaches_the_axis_end():
    # thg with ffac 2: the coarse axis ends below 1.1 omega_max, so the bin above the
    # band is not inactive and bounds nothing; the named factor comes from the span.
    # A factor read from that bin, 2 (2 x 96 - 19) / 96 = 3.7, leaves the rebuilt grid
    # refused.
    request = (800e-9, (400e-9, 1000e-9), 1e-13, True, 2.0, True)
    grid = _requested(*request)
    found = carrier_lattice(grid)
    assert round(found.highest - found.mu) == grid.n_t // 2 - 1  # the premise
    text = envelope_support_refusal(grid, 0.0, 0.6)
    assert text is not None
    named = _NAMED_FFAC.search(text)
    assert named is not None
    lowest, highest = round(found.lowest), round(found.highest)
    from_the_bin = math.ceil(10 * 2.0 * (2 * (highest + 1) - (lowest - 1)) / grid.n_to)
    assert (lowest, highest, grid.n_to, from_the_bin) == (20, 95, 96, 37)
    rebuilt = _requested(*request[:4], from_the_bin / 10, True)
    assert envelope_support_refusal(rebuilt, 0.0, 0.6) is not None
    suffices = float(named.group(2))
    assert (
        envelope_support_refusal(_requested(*request[:4], suffices, True), 0.0, 0.6)
        is None
    )
