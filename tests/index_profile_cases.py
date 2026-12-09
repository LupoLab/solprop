# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared cases of SEP 57's tests: the fibre on a radial grid, and mode launches.

The fibre of SEP 57 section 2 (26 um core radius, Delta = 0.0088) in a medium of
constant index 1.45, so that the test witness (``tests/oracles/graded_grid.py``) and the
run see the same wavenumber exactly. Each launch puts one bound mode of the witness's
dense one-way operator on one frequency bin, each bin its own mode at its own
wavenumber; the run is linear, so the bins do not interact, and the phase a bin
advances by over the run measures that mode's propagation constant on the lattice.
"""

import numpy as np

from oracles.graded_grid import Guide, window
from solprop.constants import C
from solprop.driver import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.grid import RadialGrid, TimeGrid
from solprop.linear import Frame
from solprop.spatial import EVANESCENT_RATE, SpatialMedium
from solprop.stats import StatsSpec
from solprop.stepper import PIController
from solprop.transverse_profile import PowerLawProfile

INDEX = 1.45
RADIUS = 26e-6
CONTRAST = 0.0088
FIBRE = PowerLawProfile(CONTRAST, RADIUS)
SPACE = RadialGrid(3 * RADIUS, 200)
Z_P = np.pi * RADIUS / np.sqrt(2 * CONTRAST)
"""The self-imaging period of the parabola, 0.616 mm (SEP 57 section 4.1)."""


def unframed(grid: TimeGrid) -> Frame:
    """Return a frame that subtracts nothing: a bin advances by ``exp(-i beta z)``."""
    return Frame(omega0=grid.omega0, subtract_beta0=False, beta0=0.0, beta1=0.0)


def mode_launch(grid: TimeGrid, bins, orders):
    """Return a launch of mode ``orders[i]`` on bin ``bins[i]``, and each bin's guide.

    - Returns: the internal Hankel spectrum ``(n_r, 1, n_omega)`` in V m and, per bin,
      the witness's guide and its bound modes ``(beta, vectors)``.
    """
    hankel = SPACE.hankel
    j1 = hankel.j1
    projection = hankel.forward_scale * (j1[:, None] / j1[None, :]) * hankel.matrix
    field = np.zeros((SPACE.n_r, 1, grid.n_omega), dtype=complex)
    guides = []
    for index, order in zip(bins, orders, strict=True):
        k = float(INDEX * grid.omega[index] / C)
        # The routes' evanescent columns decay at the capped rate and advance no phase.
        guide = Guide(
            "radial",
            k,
            RADIUS,
            CONTRAST,
            n_points=SPACE.n_r,
            extent=3.0,
            evanescent_rate=EVANESCENT_RATE,
        )
        beta, vectors = guide.bound(order + 1)
        # The witness's symmetric basis carries f(r_i) / |J1(alpha_i)|.
        field[:, 0, index] = projection @ (vectors[:, order] * j1)
        guides.append((guide, beta, vectors))
    return field, guides


def measured_rates(output, bins, guides, orders, length):
    """Return each launched bin's propagation constant, unwrapped near the witness's.

    The projection of the end field on the launched mode gives the phase; the witness's
    exact one-way constant of the same mode sets the branch.
    """
    hankel = SPACE.hankel
    j1 = hankel.j1
    projection = hankel.forward_scale * (j1[:, None] / j1[None, :]) * hankel.matrix
    inverse = np.linalg.inv(projection)
    start = output.plane_field(0, convention="fft")
    end = output.plane_field(-1, convention="fft")
    rates = []
    for index, (_, beta, _), order in zip(bins, guides, orders, strict=True):
        before = (inverse @ start[:, 0, index]) / j1
        after = (inverse @ end[:, 0, index]) / j1
        amplitude = np.vdot(before, after) / np.vdot(before, before)
        rate = -np.angle(amplitude) / length
        turns = np.round((beta[order] - rate) * length / (2 * np.pi))
        rates.append(rate + turns * 2 * np.pi / length)
    return np.array(rates)


def lattice_rates(guides, orders, spacing, length, multiple=2.0):
    """Return the witness's 4A-lattice phase rates of the launched modes.

    The same launch carried by the witness's dense units over `length` and read as the
    run is (:func:`measured_rates`): near a cut-off the launched mode of ``M`` is not
    quite an eigenvector of the lattice, and the like-for-like reading compares the
    two propagations rather than an eigenvalue with a projection.
    """
    rates = []
    units = round(length / (2 * spacing))
    for (guide, beta, vectors), order in zip(guides, orders, strict=True):
        weights = window(
            guide.k_perp, guide.wavenumber, aperture=guide.aperture, multiple=multiple
        )
        unit = guide.unit(spacing, weights)
        start = vectors[:, order]
        end = np.linalg.matrix_power(unit, units) @ start
        rate = -np.angle(np.vdot(start, end) / np.vdot(start, start)) / length
        turns = np.round((beta[order] - rate) * length / (2 * np.pi))
        rates.append(rate + turns * 2 * np.pi / length)
    return np.array(rates)


def guided_run(
    grid, field, *, spacing, medium=None, rtol=1e-10, save_planes=None, **settings
):
    """Run a launch through the fibre on numpy_ref, linear, to the grid's length."""
    # The energy alone by default: the widths refuse the radiated tails' signed flux
    # once it is negative beyond rounding, which the platforms reach differently
    # (issue #988).
    settings.setdefault("stats", StatsSpec(names=("energy",)))
    chosen = SimulationSettings(
        save_planes=[grid.length] if save_planes is None else save_planes,
        backend="numpy_ref",
        index_planes=spacing,
        controller=PIController(rtol=rtol, atol=0.0),
        boundary_check=None,
        **settings,
    )
    simulation = Simulation.from_free(
        grid,
        SPACE,
        SpatialMedium(INDEX, profile=FIBRE) if medium is None else medium,
        [],
        field,
        settings=chosen,
        noise=None,
        absorber=False,
        frame=unframed(grid),
    )
    return simulation, simulation.run()
