# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""
An offset launch into a graded-index fibre
==========================================

A beam launched 6 um off the axis of a parabolic graded-index fibre (26 um core
radius, index contrast 0.0088) is a launch no single azimuthal order describes: it needs
a :class:`~solprop.grid.FreeGrid`. With the fibre as a transverse index profile on the
grid's medium (:doc:`/guide/free-space/guides`), the beam's centroid swings across the
axis like a paraxial ray, with the ray period :math:`2 z_p = 2\pi a/\sqrt{2\Delta}` =
1.23 mm, while the beam itself breathes at the self-imaging period :math:`z_p`.

**What to look for.** The centroid follows :math:`x_0\cos(\pi z/z_p)`. The fluence map
at a quarter of the ray period shows the beam crossing the axis, and at half of it the
beam on the far side.

**What is approximate.** The run is linear and nearly monochromatic (a long pulse on a
narrow band), so that it shows the guide alone in seconds. A 128 by 128 grid over
+-45 um resolves the guide's aperture over this band with room to spare; at the use
case's 600 nm short limit it is the largest half-width 128 points admit.
"""

import matplotlib.pyplot as plt
import numpy as np

from solprop.driver import SimulationSettings, prop_free
from solprop.grid import EnvelopeGrid, FreeGrid
from solprop.processing.planes import fluence_map
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.stepper import LowStorageRungeKutta
from solprop.transverse_profile import PowerLawProfile

RADIUS, CONTRAST, OFFSET = 26e-6, 0.0088, 6e-6
z_p = np.pi * RADIUS / np.sqrt(2 * CONTRAST)
length = 2 * z_p
grid = EnvelopeGrid.from_limits(length, 1064e-9, (1040e-9, 1090e-9), 4e-12, thg=False)
space = FreeGrid(45e-6, 128, 45e-6, 128)
medium = SpatialMedium(1.45, profile=PowerLawProfile(CONTRAST, RADIUS))
beam = SpatialPulse(
    GaussianPulse(wavelength=1064e-9, fwhm=1e-12, energy=1e-12),
    8e-6,
    displacement=(OFFSET, 0.0),
)
run = prop_free(
    grid,
    space,
    medium,
    [],
    beam,
    settings=SimulationSettings(
        save_planes=np.linspace(length / 16, length, 16),
        integrator=LowStorageRungeKutta(),
        stats=StatsSpec(names=("energy",)),
    ),
    noise=None,
    progress="none",
)
print(run)

# %%
# The centroid
# ------------
z = np.asarray(run["z"])
centroids = []
for plane in range(z.size):
    found = fluence_map(run, plane)
    x = found.axes[1]
    centroids.append(float(np.sum(found.fluence * x[None, :]) / np.sum(found.fluence)))
centroids = np.array(centroids)
ray = OFFSET * np.cos(np.pi * z / z_p)
print(f"largest departure from the ray: {np.max(np.abs(centroids - ray)) * 1e9:.0f} nm")

fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.plot(z * 1e3, ray * 1e6, color="0.6", label="paraxial ray")
ax.plot(z * 1e3, centroids * 1e6, "o", markersize=3, label="centroid")
ax.set_xlabel("z (mm)")
ax.set_ylabel("x (um)")
ax.legend(frameon=False)
fig.tight_layout()

# %%
# The beam at a quarter and a half of the ray period
# --------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for ax, plane in zip(axes, (0, 4, 8), strict=True):
    found = fluence_map(run, plane)
    y, x = found.axes
    ax.imshow(
        found.fluence,
        extent=(x[0] * 1e6, x[-1] * 1e6, y[0] * 1e6, y[-1] * 1e6),
        origin="lower",
    )
    ax.add_patch(plt.Circle((0, 0), RADIUS * 1e6, fill=False, color="w", lw=0.6))
    ax.set_title(f"z = {z[plane] * 1e3:.2f} mm", fontsize="small")
    ax.set_xlabel("x (um)")
axes[0].set_ylabel("y (um)")
fig.tight_layout()
