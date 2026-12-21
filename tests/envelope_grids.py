# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Envelope grids for parity with field grids: twins on one lattice, and the state map.

A field grid and an envelope grid on the same window share the absolute lattice
``nu = omega / d_omega``. :func:`twin_envelope_grid` builds the envelope grid that holds
the field grid's active band about a carrier on bin ``m``; :func:`state_map` carries a
field state onto it; :func:`parity_tolerance` is the rounding budget of a propagation
compared on the two (SEP 8 section 7, V-P1).

**The map.** The kernel holds raw forward DFTs on a centred time axis. A real field's
bin ``k`` of a unit analytic tone ``exp(i k d_omega t)`` stores ``n_tf (-1)^k / 2``;
the envelope of the same tone about ``m d_omega`` is the tone at offset ``j = k - m``,
stored as ``n_te (-1)^j``. So ``S_e[j] = 2 (n_te / n_tf) (-1)^m S_f[m + j]``.
"""

import math
from typing import Literal

import numpy as np

from bounds import propagation_growth, step_budget
from solprop import fourier
from solprop.constants import C
from solprop.grid import EnvelopeGrid, FieldGrid, TimeGrid, _fft_order


def carrier_offsets(grid: EnvelopeGrid) -> np.ndarray:
    """Signed integer offsets of an envelope grid's coarse bins from its carrier."""
    return np.rint((grid.omega - grid.omega0) / grid.d_omega).astype(np.int64)


def carrier_bin(grid: EnvelopeGrid) -> int:
    """The lattice bin nearest an envelope grid's carrier."""
    return round(grid.omega0 / grid.d_omega)


def active_bins(grid: TimeGrid) -> np.ndarray:
    """Sorted absolute lattice bins of the active band.

    Field grid: the indices; envelope grid: m + offsets, with m = rint(mu). These are
    the absolute bins only for an envelope grid on the lattice (a twin or a moved
    grid); off the lattice the bins are mu + offsets, not integers.
    """
    if isinstance(grid, EnvelopeGrid):
        return np.sort(carrier_bin(grid) + carrier_offsets(grid)[grid.active_mask])
    return np.flatnonzero(grid.active_mask)


def twin_envelope_grid(
    field_grid: FieldGrid,
    *,
    order: Literal[2, 3] = 3,
    m: int | None = None,
    n_t: int | None = None,
    n_to: int | None = None,
) -> EnvelopeGrid:
    """Envelope grid on the field grid's window, lattice and collars.

    m defaults to rint(field_grid.omega0 / d_omega). n_t defaults to the smallest
    multiple of 4 with n_t/2 > max(h - m, m - l). n_to defaults to the smallest multiple
    of n_t above 3h - l (order 3) or 2h - l (order 2). Built with the EnvelopeGrid
    constructor: t and t_fine centred, dt_fine = T/n_to, dt = dt_fine * n_to/n_t, axes
    by the class's formula, omega_collar and t_collar and ffac taken from the field
    grid; validate() is called.
    Raises AssertionError if active_bins differ from the field grid's.
    """
    field_bins = active_bins(field_grid)
    lowest, highest = int(field_bins[0]), int(field_bins[-1])
    period = field_grid.n_to * field_grid.dt_fine
    d_omega = 2.0 * math.pi / period
    if m is None:
        m = round(field_grid.omega0 / d_omega)
    if n_t is None:
        reach = max(highest - m, m - lowest)
        n_t = 4 * math.ceil((2 * reach + 2) / 4)
    if n_to is None:
        reach = (3 if order == 3 else 2) * highest - lowest
        n_to = n_t * (reach // n_t + 1)
    wavelength = 2.0 * math.pi * C / (m * d_omega)
    omega0 = 2.0 * math.pi * C / wavelength
    dt_fine = period / n_to
    # The class's own formula (EnvelopeGrid.from_limits); integers times d_omega fail
    # validate() where a bin sits at absolute zero.
    omega_fine = _fft_order(n_to) * (2.0 * math.pi / (n_to * dt_fine)) + omega0
    dt = dt_fine * (n_to // n_t)
    grid = EnvelopeGrid(
        length=field_grid.length,
        reference_wavelength=wavelength,
        t=(np.arange(n_t, dtype=float) - n_t / 2) * dt,
        omega=omega_fine[fourier.crop_index(n_t, n_to, kind="envelope")],
        t_fine=(np.arange(n_to, dtype=float) - n_to / 2) * dt_fine,
        omega_fine=omega_fine,
        dt=dt,
        dt_fine=dt_fine,
        ffac=field_grid.ffac,
        omega_collar=field_grid.omega_collar,
        t_collar=field_grid.t_collar,
    )
    grid.validate()
    twin_bins = active_bins(grid)
    split = sorted(set(twin_bins.tolist()) ^ set(field_bins.tolist()))
    assert np.array_equal(twin_bins, field_bins), (
        f"the twin's active bins differ from the field grid's at {split}: a band edge "
        f"falls on a lattice bin, or the twin's axis is too short"
    )
    return grid


def state_map(
    field_state: np.ndarray, field_grid: FieldGrid, envelope_grid: EnvelopeGrid
) -> np.ndarray:
    """The envelope state a field state maps to.

    2 (n_te/n_tf) (-1)^m S_f[..., m + j] for 0 < m + j < n_tf/2, zero where m + j is
    off the field axis; last axis n_omega of the envelope grid, kernel convention. At
    the field grid's DC bin (m + j = 0) and Nyquist bin (m + j = n_tf/2) the factor 2
    is 1: the real field's content there is a real cosine stored whole, not one half
    of an analytic pair, so its envelope tone has the field's amplitude.
    """
    m = carrier_bin(envelope_grid)
    target = m + carrier_offsets(envelope_grid)
    inside = (target >= 0) & (target < field_grid.n_omega)
    scale = 2.0 * envelope_grid.n_t / field_grid.n_t * (-1.0) ** m
    weight = np.where((target == 0) | (2 * target == field_grid.n_t), 0.5, 1.0)
    out = np.zeros((*field_state.shape[:-1], envelope_grid.n_omega), dtype=complex)
    out[..., inside] = scale * weight[inside] * field_state[..., target[inside]]
    return out


def parity_tolerance(
    field_grid: FieldGrid,
    *,
    steps: int,
    stages: int,
    lipschitz: float,
    length: float,
    r_collar: float,
) -> float:
    """step_budget(2*(4*512*ceil(log2 n_to_f) + 200), steps*stages,
    propagation_growth(lipschitz, length)) + 4*r_collar  (relative to max|state|)."""
    # Per stage: four transforms of n_to_f samples, each fft_bound = 512 EPS
    # ceil(log2 n) = 1024 u ceil(log2 n), and 200 EPS for the contraction, the maps and
    # the projection; step_budget counts unit roundoffs u = EPS/2, hence the factor 2.
    # The collar term is calibrated, not derived: the window and the absorber act once
    # each per run on a field of relative size r_collar, on different sample sets.
    operations = 2 * (4 * 512 * math.ceil(math.log2(field_grid.n_to)) + 200)
    growth = propagation_growth(lipschitz, length)
    return step_budget(operations, steps * stages, growth) + 4.0 * r_collar
