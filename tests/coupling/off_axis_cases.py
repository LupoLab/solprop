# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Beams off the path axis, stored in the window or held beside it.

A 100 um waist, whose rms radius is 70.7 um, on a window whose spacing is 25 um in x and
37.5 um in y; the fine grids, of 16.7 um, hold a focused beam's spectrum to rounding. A
displacement of 185.76 um, that of a 1 mm BK7 plate at 0.5 rad, is not a
whole number of nodes on either axis.
"""

import dataclasses

import numpy as np

from solprop.coupling import Alignment, FieldPlane, PlaneGeometry, transport
from solprop.grid import EnvelopeGrid, FreeGrid, LineGrid, RadialGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

WAVELENGTH = 800e-9
WAIST = 100e-6
SHIFT = 185.76e-6
AIR = SpatialMedium()
SPACE = FreeGrid(800e-6, 64, 600e-6, 32)
FINE = FreeGrid(800e-6, 96, 800e-6, 96)
FINE_LINE = LineGrid(800e-6, 96)
LINE = LineGrid(800e-6, 64)
ROUND = RadialGrid(800e-6, 32)


def beam_plane(
    space: FreeGrid | RadialGrid = SPACE,
    held=(0.0, 0.0),
    *,
    at=(0.0, 0.0),
    jones=(1.0 + 0.0j,),
) -> FieldPlane:
    """Return a Gaussian beam at `at` in its window, which holds the shift `held`, m."""
    grid = EnvelopeGrid.from_limits(0.1, WAVELENGTH, (700e-9, 920e-9), 400e-15)
    pulse = GaussianPulse(wavelength=WAVELENGTH, fwhm=30e-15, energy=1e-6)
    return FieldPlane.from_pulse(
        SpatialPulse(pulse, WAIST, displacement=at, jones=jones),
        grid,
        PlaneGeometry(0.0, held=held),
        space=space,
        medium=AIR,
    )


def both_storages(space, shift, **options) -> tuple[FieldPlane, FieldPlane]:
    """Return one beam moved by `shift` (m) in its window, and holding that shift."""
    plane = beam_plane(space, **options)
    moved, _ = transport(plane, [Alignment(displacement=shift)])
    geometry = dataclasses.replace(plane.geometry, held=shift)
    return moved, dataclasses.replace(plane, geometry=geometry)


def window_centroid(plane: FieldPlane) -> tuple[float, float]:
    """Return the centroid of the squared field in the window, m."""
    space = plane.basis.space
    assert isinstance(space, FreeGrid)
    power = np.sum(np.abs(plane.node_spectra()) ** 2, axis=(1, 2))
    x, y = np.tile(space.x, space.n_y), np.repeat(space.y, space.n_x)
    return float(power @ x / power.sum()), float(power @ y / power.sum())


def relative(a: np.ndarray, b: np.ndarray) -> float:
    """Return the norm of a difference over that of the first."""
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))
