# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""An envelope grid's default oversampling keeps a cubic response alias free.

A cubic response's products of an active band ``[a, b]`` reach ``[2a - b, 2b - a]``. On
the coincident coarse and fine grids of solprop 0.4 (``ffac=2``) those beyond the fine
grid's ends wrapped back into the band, so a spectrum reaching both ends of its window
created or destroyed energy. The default ``ffac`` is now 4: the fine period is at least
twice the band for every band, and the coarse grid, which holds the state, is cropped
from it unchanged.
"""

import importlib.util
import math
import warnings

import numpy as np
import pytest

from solprop.constants import C
from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.exceptions import MaterialRangeWarning
from solprop.grid import ENVELOPE_FFAC, EnvelopeGrid, RadialGrid, alias_free_ffac
from solprop.nonlinear.responses import KerrResponse
from solprop.physdata import fused_silica
from solprop.pulses import GaussianPulse
from solprop.spatial import SpatialFlux, SpatialMedium, spatial_energy
from solprop.stats import StatsSpec
from solprop.stepper import LowStorageRungeKutta
from solprop.stepper.schedule import FixedSchedule

LIMITS = [(380e-9, 4e-6), (450e-9, 2.5e-6), (700e-9, 1.3e-6), (400e-9, 2e-6)]

BACKENDS = [
    "numpy_ref",
    pytest.param(
        "native",
        marks=pytest.mark.skipif(
            importlib.util.find_spec("solprop_native") is None,
            reason="solprop-native is not installed",
        ),
    ),
]
"""Each backend's own cropped Kerr evaluation is under test, so both run the march."""


@pytest.mark.parametrize("limits", LIMITS)
def test_the_default_grid_is_alias_free_and_keeps_the_state(limits):
    old = EnvelopeGrid.from_limits(1e-3, 1.064e-6, limits, 20e-12, ffac=2.0)
    new = EnvelopeGrid.from_limits(1e-3, 1.064e-6, limits, 20e-12)
    assert new.ffac == ENVELOPE_FFAC
    # The state's bins, its time axis and its masks are those of the coincident grid.
    assert new.n_t == old.n_t and new.n_to == 2 * new.n_t
    assert np.array_equal(new.omega, old.omega)
    assert np.array_equal(new.t, old.t)
    assert np.array_equal(new.active_mask, old.active_mask)
    # The fine period is at least twice the active band; the old one was not.
    band = np.ptp(new.omega[new.active_mask]) + new.d_omega
    assert new.n_to * new.d_omega >= 2 * band
    assert old.n_to * old.d_omega < 2 * band


def _cropped_cubic_and_direct_sum(ffac):
    """Active bins' relative indices, cropped-transform cubic and direct sum on a grid.

    The spectrum is random on exactly the active bins (fixed seed, unit-scale moduli),
    zero elsewhere; the band, 400 nm to 2 um about 835 nm, is asymmetric about the
    carrier.
    """
    grid = EnvelopeGrid.from_limits(
        1.0,
        835e-9,
        (400e-9, 2e-6),
        100e-15,
        **({} if ffac is None else {"ffac": ffac}),
    )
    n_t, n_to, active = grid.n_t, grid.n_to, grid.active_mask
    rng = np.random.default_rng(20261211)
    count = int(active.sum())
    spectrum = np.zeros(n_t, dtype=complex)
    spectrum[active] = rng.uniform(0.5, 1.5, count) * np.exp(
        2j * np.pi * rng.random(count)
    )
    # The cubic as the grid's layout implies it: pad the coarse spectrum into the fine
    # bins (n_to / n_t keeps the coincident time samples, pad_scale), cube on the fine
    # periodic time grid, crop back and undo the scale. The coarse spectrum of
    # |a|^2 a is then (1/N^2) sum A_i A_j conj(A_k) with N = n_t, over i + j - k = m
    # modulo n_to.
    index = grid.crop_index
    fine = np.zeros(n_to, dtype=complex)
    fine[index] = spectrum * (n_to / n_t)
    field = np.fft.ifft(fine)
    cropped = np.fft.fft(np.abs(field) ** 2 * field)[index] * (n_t / n_to)
    # The direct sum over integer relative indices, with no wrap. On the signed axis
    # S[v - low] = A_v (length L), convolve(S, S) holds i + j at entry i + j - 2 low,
    # and convolving with conj(S)[::-1], whose entry for k is L - 1 - (k - low), puts
    # m = i + j - k at entry m - low + L - 1. The 1/N^2: the inverse transform's 1/N,
    # cubed, times the N of the unnormalised forward transform of N samples.
    relative = np.rint((grid.omega - grid.omega0) / grid.d_omega).astype(int)
    low, high = relative[active].min(), relative[active].max()
    length = high - low + 1
    axis = np.zeros(length, dtype=complex)
    axis[relative[active] - low] = spectrum[active]
    direct = np.convolve(np.convolve(axis, axis), np.conj(axis)[::-1]) / n_t**2
    return (
        relative[active],
        cropped[active],
        direct[relative[active] - low + length - 1],
    )


def test_the_default_grid_gives_the_direct_sum_cubic_on_every_active_bin():
    # The band is the active mask's: omega_min/2 < omega < 1.1 omega_max, strict at
    # the spectral collar's feet, where the field is zero. The occupied extremes a, b
    # therefore lie strictly inside the feet, b - a < B, so even P = 2B puts the
    # wrapped upper product 2b - a - P below a and the lower one 2a - b + P above b:
    # the closed-band equality case cannot reach an occupied bin.
    relative, cropped, direct = _cropped_cubic_and_direct_sum(None)
    scale = np.abs(direct).max()
    error = np.abs(cropped - direct) / scale
    # Measured 3e-16 (128 coarse and 256 fine bins, L = 103 active). Each bin sums
    # about L^2 unit products into a value of order L, the largest one here, through
    # three transforms of at most 256 points: eps * L * log2(256) is 2e-13, so 1e-12
    # bounds rounding and is eleven orders below the coincident grid's alias below.
    assert error.max() < 1e-12
    # The band's first and last bins, where a wrapped product lands when the fine
    # period is exactly twice the closed band b - a, are compared, carry a
    # non-negligible direct sum (measured 0.59 and 0.40 of the largest) and agree.
    edges = [np.argmin(relative), np.argmax(relative)]
    assert np.all(np.abs(direct[edges]) > 0.1 * scale)
    assert np.all(error[edges] < 1e-12)

    # Non-vacuity: on the coincident grid (P about 1.24 L) wrapped products land on
    # active bins. Measured 0.28 at most (0.22 and 0.28 at the two edges).
    _, cropped, direct = _cropped_cubic_and_direct_sum(2.0)
    assert np.max(np.abs(cropped - direct)) / np.abs(direct).max() > 1e-2


@pytest.mark.parametrize(
    ("reference", "limits", "trange"),
    [
        # A smooth fine size that is twice an odd number (2 * 3^6): a half-size crop
        # needs one bin more than half of it, so the fine grid is widened.
        (800e-9, (300e-9, 2e-6), 1e-12),
        # Reaches of a whole number of bins, a tie that one ulp must not break upward.
        (1.55e-6, (400e-9, 2e-6), 50e-15),
        (1.55e-6, (400e-9, 2e-6), 100e-15),
    ],
)
@pytest.mark.parametrize("fft_size", ["smooth", "pow2", "auto"])
def test_every_transform_family_crops_the_default_grid_in_half(
    reference, limits, trange, fft_size
):
    grid = EnvelopeGrid.from_limits(1.0, reference, limits, trange, fft_size=fft_size)
    assert grid.n_to == 2 * grid.n_t


@pytest.mark.parametrize("fft_size", ["smooth", "pow2", "auto"])
def test_a_window_of_a_few_samples_keeps_the_least_coarse_size(fft_size):
    # The half-size crop of the least fine grid would be two samples, fewer than a
    # transform takes.
    grid = EnvelopeGrid.from_limits(
        1.0, 800e-9, (700e-9, 900e-9), 1e-15, fft_size=fft_size
    )
    assert grid.n_t >= 4
    assert grid.n_to >= grid.n_t


@pytest.mark.parametrize("limits", LIMITS)
def test_the_least_alias_free_ffac_lies_between_two_and_four(limits):
    omega_max, omega_min = (2 * math.pi * C / one for one in limits)
    least = alias_free_ffac(omega_min, omega_max, 2 * math.pi * C / 1.064e-6)
    assert 2.0 <= least <= ENVELOPE_FFAC


def _three_lines(ffac, backend):
    """Energy history of a red, pump and blue line through 20 Kerr steps in silica."""
    length, steps = 4e-5, 20
    grid = EnvelopeGrid.from_limits(
        length,
        1.064e-6,
        (380e-9, 4e-6),
        1e-12,
        **({} if ffac is None else {"ffac": ffac}),
    )
    space = RadialGrid(200e-6, 16)
    medium = SpatialMedium(fused_silica())
    lines = ((85e12, 0.25, 0.0), (281.8e12, 1.0, 0.7), (780e12, 0.25, 1.9))
    spectrum = sum(
        np.exp(1j * phase)
        * GaussianPulse(wavelength=C / frequency, fwhm=100e-15, energy=share).build(
            grid
        )
        for frequency, share, phase in lines
    )
    beam = np.exp(-((space.k_r * 60e-6) ** 2) / 4)
    field = beam[:, None, None] * np.asarray(spectrum).reshape(-1)[None, None, :]
    flux = SpatialFlux.resolve(grid, space, medium)
    field = field * np.sqrt(1e-4 / spatial_energy(field, flux))
    settings = SimulationSettings(
        n_save=2,
        integrator=LowStorageRungeKutta(),
        schedule=FixedSchedule(np.full(steps, length / steps)),
        boundary_check=None,
        stats=StatsSpec(names=("energy",)),
        backend=backend,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)
        simulation = Simulation.from_free(
            grid,
            space,
            medium,
            [KerrResponse(2.0e-22, thg=False)],
            field,
            settings=settings,
            noise=None,
        )
        run = simulation.run()
    energy = np.asarray(run["stats/energy"])
    return energy[-1] / energy[0] - 1.0


# Medium: three twenty-step radial marches, about 1.6 s on numpy_ref.
@pytest.mark.medium
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_band_filling_kerr_march_matches_the_finer_grid_on_the_default_one(backend):
    # The products red + red - blue and pump + red - blue fall below the coincident
    # grid's bottom and wrap into the blue, adding energy; on the default grid they
    # fall outside the band, as on a grid oversampled further. The common change is
    # what leaves the band into the spectral collar.
    default, finer, coincident = (
        _three_lines(ffac, backend) for ffac in (None, 6.0, 2.0)
    )
    # Measured on numpy_ref: the default and finer runs lose 4.4e-4 of the energy and
    # differ by 2e-16, rounding; the coincident grid gains 1.7e-4 on them. 1e-9 is
    # far above twenty steps' rounding on either backend and far below the aliased
    # gain, which must exceed 5e-5, a third of it.
    assert abs(default - finer) < 1e-9
    assert coincident - finer > 5e-5
