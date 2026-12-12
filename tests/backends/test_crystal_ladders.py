# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Convergence ladders of a depleted crystal run (SEP 8 section 7, convergence).

The case is V-N4's (``test_crystal_nonlinear.py``): o + o -> o in the ``d22`` medium at
``theta = 0.4`` rad, a 150 fs pulse at 1030 nm, ``Gamma L = 1`` over 100 um (58 % of
the peak converted), on the ordinary branch's frame, on the reference backend with
its default integrator (DOPRI5) on a fixed schedule. Built with the tests' assembly
helper (``crystal_case``, which calls ``assemble_crystal``): the ladders change one
grid at a time, which ``Simulation.from_crystal`` also allows, but the helper is what
V-N4 uses.

Each ladder runs three or four levels of one resolution and compares the harmonic's
complex spectrum (branch 0, the band ``(1.5, 2.5) omega_1``) between neighbours, on
their common bins, as physical amplitudes: times ``dt`` and ``exp(-i omega t_0)``
(``t_0`` the window's first sample) in time, times ``dx`` and ``exp(-i q x_0)`` across.
``d_k`` is the norm of the ``k``-th difference over the finer level's norm. Every
ladder asserts that the differences fall at every level, that each ratio
``d_k / d_(k+1)`` lies in its bracket, and that the finest difference stands above
the runs' rounding (measured at most 4e-13 when written, between the 1.2 and 2.4 ps
windows): 1e-11.

- Step: 4, 8, 16, 32 uniform steps. DOPRI5 is fifth order: the ratio tends to
  ``2^5 = 32``. Observed 38, 40: ``2^5.25`` and ``2^5.32``, above the asymptote by
  0.3 in ``log2`` in this pre-asymptotic range. The lower bound ``2^4.5 = 22.6`` lies
  half-way between orders 4 and 5, so it separates them provided the excess stays
  below 0.5, as it does here; the upper, ``2^8``, refuses an order above ``p + 3``,
  which is not a convergence order.
- Temporal band: the top edge of the active band (``1.1 omega_max``) at
  ``2 omega_1 + k (2 / T)``, ``k = 3, 4, 5`` (``2 / T`` the harmonic's 1/e half-width
  in amplitude, ``T = fwhm / (2 sqrt(ln 2))``), on one fine ``dt`` so the bins
  coincide; compared on ``|Omega| <= 2 (2 / T)`` about the harmonic. The crystal
  route refuses a polarisation taper, so no spectral collar acts: the ladder moves a
  hard edge, where the harmonic's amplitude is ``exp(-k^2)``, and the difference
  between levels ``k`` and ``k + 1`` goes as that amplitude: a ratio
  ``exp((k + 1)^2 - k^2) = exp(2 k + 1)``, 1097 at ``k = 3``. The bracket is a
  factor 4 either side (the feedback onto the compared bins carries an
  ``O(1)`` coefficient that varies with ``k``). Observed 599 (and 797 on to
  ``k = 6``, whose difference, 2.3e-12, is too near the rounding to assert on). It
  covers where the active band's edge cuts a generated wave; it does not cover a
  spectral collar (none acts on this route) or products outside the band (third
  harmonic, difference frequency), which no level admits.
- Temporal window: 0.4, 0.8, 1.6 ps (the coarse bins of each are every other bin of
  the next). At least 10 per level; observed 2e5 (the pulse's tails at the 0.4 ps
  window's edges, 2e-6 of its peak field, set the first difference).
- Transverse spacing: a 30 um waist (1/e field radius) on a line of half-width 120 um
  in 24, 32, 48 and 64 nodes (one window, so the transverse wavenumbers coincide).
  At least 10 per level; observed 78, 589. Coarser levels are dominated by the
  product box (margin 0.5), which cuts the harmonic's transverse spectrum at
  ``q_max / 2``.
- Transverse window: half-widths 2, 4 and 8 waists at a spacing of a quarter waist.
  At least 10 per level; observed 364 (and 66 from 1 waist, not run).

The line ladders use a narrower long-wavelength edge (1300 nm) than V-N4's
(3000 nm): the degeneracy cone grows with ``q_max / omega_lo``, and at 64 nodes with
V-N4's band it reaches the optic axis. Slow tier: each test records its run times.
"""

import math
import time
from collections.abc import Sequence

import numpy as np
import pytest

from backends.crystal_runs import (
    CrystalCase,
    band,
    crystal_case,
    d22_medium,
    quasi_cw_launch,
    run_final,
)
from solprop.constants import C
from solprop.crystal import CrystalFrame, CrystalOrientation
from solprop.grid import FieldGrid, LineGrid, PlaneWaveGrid

pytestmark = pytest.mark.slow

WAVELENGTH = 1030e-9
OMEGA_1 = 2.0 * math.pi * C / WAVELENGTH
FWHM = 150e-15
LENGTH = 1e-4
FRAME = CrystalFrame.branch("ordinary", wavelength=WAVELENGTH)
COUPLING = 2e-12 / 1.66**1.5
"""V-N4's ``|C| = d22 / n_o^1.5``, m/V."""

PEAK_FIELD = C / (OMEGA_1 * COUPLING * LENGTH)
"""``Gamma L = 1``, ``Gamma = omega_1 C E_0 / c``: 1.75e9 V/m."""

SPREAD = FWHM / (2.0 * math.sqrt(math.log(2.0)))
"""``T``: the field envelope is ``exp(-t^2 / (2 T^2))``, s."""

HARMONIC_WIDTH = 2.0 / SPREAD
"""The harmonic's 1/e half-width in amplitude, ``2 / T``, rad/s."""

WAIST = 30e-6
"""The line ladders' waist, m."""

FLOOR = 1e-11
"""The finest difference must exceed this: 25 times the rounding floor measured."""

STEP_BRACKET = (2.0**4.5, 2.0**8)
"""Per halving of the step: half of DOPRI5's ``2^5`` to ``2^8``."""

SPECTRAL_LEAST = 10.0
"""Per level of a spectral resolution (band, window, spacing): at least 10."""

Spectrum = tuple[np.ndarray, np.ndarray]
"""Ascending axis values and the amplitudes on them, the axis last."""


def _run(
    space: PlaneWaveGrid | LineGrid,
    grid: FieldGrid,
    steps: int,
    *,
    waist: float | None = None,
) -> tuple[CrystalCase, np.ndarray, float]:
    case = crystal_case(
        space,
        d22_medium(),
        CrystalOrientation.from_wave_normal(0.4, 0.0),
        quasi_cw_launch(
            branch=0,
            wavelength=WAVELENGTH,
            fwhm=FWHM,
            peak_field=PEAK_FIELD,
            waist=waist,
        ),
        frame=FRAME,
        length=LENGTH,
        steps=steps,
        grid=grid,
    )
    start = time.perf_counter()
    state = run_final(case)
    return case, state, time.perf_counter() - start


def _temporal(
    case: CrystalCase, state: np.ndarray, *, half_band: float = math.inf
) -> Spectrum:
    """The plane wave's harmonic as a physical spectrum on its band, ``Omega`` limited.

    ``spectral = rfft(fine)[crop] / pad_scale`` (``quasi_cw_launch``), so the fine
    transform is the state times ``pad_scale``, and ``dt_fine`` times it, with the
    window's first sample ``t_0``, the transform ``sum e(t) exp(-i omega t) dt``
    times ``exp(i omega t_0)``.
    """
    grid = case.grid
    omega = np.asarray(grid.omega)
    keep = band(grid, 1.5 * OMEGA_1, 2.5 * OMEGA_1)
    keep &= np.abs(omega - 2.0 * OMEGA_1) <= half_band
    start = float(np.asarray(grid.t_fine)[0])
    values = (
        state[0, 0, :] * grid.pad_scale * grid.dt_fine * np.exp(-1j * omega * start)
    )
    return omega[keep], values[keep]


def _transverse(case: CrystalCase, state: np.ndarray) -> Spectrum:
    """The line's harmonic as a physical spectrum in ``q``, every bin of its band.

    The columns hold the raw transform of the nodes (``quasi_cw_launch``), so ``dx``
    and ``exp(-i q x_0)`` make it ``sum f(x) exp(-i q x) dx``.
    """
    space = case.space
    assert isinstance(space, LineGrid)
    x = np.asarray(space.x)
    spacing = float(x[1] - x[0])
    q = 2.0 * math.pi * np.fft.fftfreq(space.n_x, spacing)
    keep = band(case.grid, 1.5 * OMEGA_1, 2.5 * OMEGA_1)
    values = state[:, 0, keep] * spacing * np.exp(-1j * q * x[0])[:, None]
    order = np.argsort(q)
    return q[order], values[order].T  # the axis last


def _difference(coarse: Spectrum, fine: Spectrum) -> float:
    """``|coarse - fine| / |fine|`` on the coarse level's bins the fine one holds."""
    axis_a, values_a = coarse
    axis_b, values_b = fine
    spacing = float(axis_b[1] - axis_b[0])
    index = np.rint((axis_a - axis_b[0]) / spacing).astype(int)
    held = (index >= 0) & (index < axis_b.size)
    held[held] &= np.abs(axis_b[index[held]] - axis_a[held]) < 1e-6 * spacing
    assert np.count_nonzero(held) >= 0.9 * axis_a.size
    other = values_b[..., index[held]]
    return float(np.linalg.norm(values_a[..., held] - other) / np.linalg.norm(other))


def _assert_ladder(
    spectra: Sequence[Spectrum],
    bracket: tuple[float, float],
    name: str,
    record_property,
) -> None:
    differences = [
        _difference(spectra[k], spectra[k + 1]) for k in range(len(spectra) - 1)
    ]
    ratios = [differences[k] / differences[k + 1] for k in range(len(differences) - 1)]
    record_property(f"{name} differences", differences)
    record_property(f"{name} ratios", ratios)
    assert differences[-1] > FLOOR
    for ratio in ratios:
        assert bracket[0] <= ratio <= bracket[1]


def test_crystal_ladder_in_the_step(record_property):
    # SEP 8 section 7 (convergence): the fixed schedule's step halved three times.
    grid = FieldGrid.from_limits(LENGTH, WAVELENGTH, (450e-9, 3000e-9), 1e-12)
    spectra = []
    for steps in (4, 8, 16, 32):
        case, state, seconds = _run(PlaneWaveGrid(), grid, steps)
        record_property(f"{steps} steps s", seconds)
        spectra.append(_temporal(case, state))
    _assert_ladder(spectra, STEP_BRACKET, "step", record_property)


def test_crystal_ladder_in_the_temporal_band(record_property):
    # SEP 8 section 7: the active band's top edge moved into the harmonic's wing, on
    # one fine dt (2e-16 s, below every level's own) so that the bins coincide.
    spectra = []
    for k in (3.0, 4.0, 5.0):
        top = (2.0 * OMEGA_1 + k * HARMONIC_WIDTH) / 1.1  # the active edge is 1.1x
        grid = FieldGrid.from_limits(
            LENGTH, WAVELENGTH, (2.0 * math.pi * C / top, 3000e-9), 1e-12, dt=2e-16
        )
        assert grid.omega_max_window == pytest.approx(1.1 * top, rel=1e-12, abs=0.0)
        case, state, seconds = _run(PlaneWaveGrid(), grid, 32)
        record_property(f"band {k} s", seconds)
        spectra.append(_temporal(case, state, half_band=2.0 * HARMONIC_WIDTH))
    # exp(2 k + 1) at the first level, k = 3: a factor 4 either side (docstring).
    tail = math.exp(2.0 * 3.0 + 1.0)
    _assert_ladder(spectra, (tail / 4.0, 4.0 * tail), "band", record_property)


def test_crystal_ladder_in_the_temporal_window(record_property):
    # SEP 8 section 7: the time window doubled twice at one dt.
    spectra = []
    for window in (0.4e-12, 0.8e-12, 1.6e-12):
        grid = FieldGrid.from_limits(LENGTH, WAVELENGTH, (450e-9, 3000e-9), window)
        case, state, seconds = _run(PlaneWaveGrid(), grid, 32)
        record_property(f"window {window} s", seconds)
        spectra.append(_temporal(case, state))
    _assert_ladder(spectra, (SPECTRAL_LEAST, math.inf), "window", record_property)


def _line_grid() -> FieldGrid:
    return FieldGrid.from_limits(LENGTH, WAVELENGTH, (450e-9, 1300e-9), 0.6e-12)


def test_crystal_ladder_in_the_transverse_spacing(record_property):
    # SEP 8 section 7: a Gaussian beam on the line, its spacing refined at one window.
    grid = _line_grid()
    spectra = []
    for nodes in (24, 32, 48, 64):
        case, state, seconds = _run(LineGrid(4.0 * WAIST, nodes), grid, 32, waist=WAIST)
        record_property(f"{nodes} nodes s", seconds)
        spectra.append(_transverse(case, state))
    _assert_ladder(spectra, (SPECTRAL_LEAST, math.inf), "spacing", record_property)


def test_crystal_ladder_in_the_transverse_window(record_property):
    # SEP 8 section 7: the line's window doubled twice at one spacing (w_0 / 4).
    grid = _line_grid()
    spectra = []
    for waists in (2, 4, 8):
        line = LineGrid(waists * WAIST, 8 * waists)
        case, state, seconds = _run(line, grid, 32, waist=WAIST)
        record_property(f"{waists} waists s", seconds)
        spectra.append(_transverse(case, state))
    _assert_ladder(spectra, (SPECTRAL_LEAST, math.inf), "window", record_property)
