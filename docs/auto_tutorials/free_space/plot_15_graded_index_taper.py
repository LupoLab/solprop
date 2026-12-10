# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""
A graded-index taper on a radial grid
=====================================

The core of a parabolic graded-index fibre narrows linearly from 26 um to 18 um over
5 mm at constant index contrast 0.0088. The profile's radius follows a
:class:`~solprop.profiles.Linear` path (:doc:`/guide/free-space/guides`): each phase
plane takes the profile at its own position, and the lattice's units shorten with the
local ray period as the core narrows.

The fundamental mode is launched at the wide end. The taper is slow beside the beat
length between the first two radial modes, so the mode follows it adiabatically: its
radius goes as the square root of the core's, and its power stays in the fundamental of
the narrow end, read by projecting the exit onto the modes of a guide of the exit's
geometry with :func:`~solprop.processing.modal.mode_amplitudes`. The light a changing
index reflects is bounded by the adiabatic certificate on the local wavenumber; for this
taper :math:`\Lambda = \tfrac14\ln[(1 - 2\Delta a_1^2/a_0^2)/(1 - 2\Delta)]`,
recorded with the run.

**What is approximate.** Linear and nearly monochromatic, so the run takes seconds. The
launch is the parabola's Gaussian, which the grid's discretisation of the wide end's
fundamental differs from slightly.
"""

import math

import matplotlib.pyplot as plt
import numpy as np

from solprop.driver import SimulationSettings, prop_free
from solprop.grid import EnvelopeGrid, RadialGrid
from solprop.modes import GradedIndexProvider, IndexMaterial, ModalGuide
from solprop.modes.graded_index import PowerLawPermittivity
from solprop.processing import mode_amplitudes
from solprop.profiles import Linear
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.stepper import LowStorageRungeKutta
from solprop.transverse_profile import PowerLawProfile

WIDE, NARROW, CONTRAST, LENGTH, INDEX = 26e-6, 18e-6, 0.0088, 5e-3, 1.45
grid = EnvelopeGrid.from_limits(LENGTH, 1064e-9, (1050e-9, 1080e-9), 1e-12, thg=False)
space = RadialGrid(3 * WIDE, 200)
taper = PowerLawProfile(CONTRAST, Linear(WIDE, NARROW, LENGTH))


def guide_of(radius):
    """Return a two-channel LP guide of a parabolic core at one radius."""
    provider = GradedIndexProvider(
        permittivity=PowerLawPermittivity(IndexMaterial(INDEX), CONTRAST),
        exterior=IndexMaterial(INDEX * math.sqrt(1 - 2 * CONTRAST)),
        radius=radius,
        family="LP",
        count=2,
        elements=48,
        extent=3 * WIDE / radius,
    )
    active = grid.omega[grid.active_mask]
    low, high = 0.99 * float(np.min(active)), 1.01 * float(np.max(active))
    return ModalGuide.from_provider(
        provider,
        np.geomspace(low, high, 33),
        nodes=provider.node_rule(low, n_r=4, n_theta=2),
    )


# %%
# The launch: the wide end's fundamental
# --------------------------------------
# The fundamental of a parabolic core is the Gaussian ``exp(-r^2 / w^2)`` with
# ``w^2 = 2 a / (k sqrt(2 Delta))``, 6.8 um here: a beam of that waist, focused at the
# entrance. The projection below says how much of it the guide's fundamental holds.
k = INDEX * 2 * math.pi / 1064e-9
waist = math.sqrt(2 * WIDE / (k * math.sqrt(2 * CONTRAST)))
beam = SpatialPulse(
    GaussianPulse(wavelength=1064e-9, fwhm=0.3e-12, energy=1e-12), waist
)
run = prop_free(
    grid,
    space,
    SpatialMedium(INDEX, profile=taper),
    [],
    beam,
    settings=SimulationSettings(
        save_planes=np.linspace(LENGTH / 8, LENGTH, 8),
        integrator=LowStorageRungeKutta(),
        stats=StatsSpec(names=("energy",)),
    ),
    noise=None,
    absorber=False,
    progress="none",
)
print(run)
lattice = run.metadata.spatial["index_lattice"]
print(f"lattice: {sum(lattice['units'])} units in {len(lattice['units'])} segments")

# %%
# The mode follows the core
# -------------------------
# The beam's second-moment radius against the square root of the core's radius.
z = np.asarray(run["z"])
hankel = space.hankel
j1 = hankel.j1
projection = hankel.forward_scale * (j1[:, None] / j1[None, :]) * hankel.matrix
inverse = np.linalg.inv(projection)
radii = []
for plane in range(z.size):
    values = inverse @ run.plane_field(plane, convention="fft")[:, 0, 0]
    intensity = space.radial_weights * np.abs(values) ** 2
    radii.append(math.sqrt(np.sum(intensity * space.r**2) / np.sum(intensity)))
core = Linear(WIDE, NARROW, LENGTH)(z)
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.plot(z * 1e3, np.array(radii) / radii[0], "o", markersize=3, label="beam radius")
ax.plot(z * 1e3, np.sqrt(core / WIDE), color="0.6", label="sqrt(a / a0)")
ax.set_xlabel("z (mm)")
ax.set_ylabel("relative radius")
ax.legend(frameon=False)
fig.tight_layout()

# %%
# The modes at either end
# -----------------------
entrance = mode_amplitudes(run, guide_of(WIDE), planes=[0])[0, :, 0, 0]
exit_ = mode_amplitudes(run, guide_of(NARROW), planes=[-1])[0, :, 0, 0]
for name, values in (("entrance", entrance), ("exit", exit_)):
    shares = np.abs(values) ** 2 / np.sum(np.abs(values) ** 2)
    print(f"{name}: LP01 {shares[0]:.6f}, LP02 {shares[1]:.2e}")
closed = 0.25 * math.log((1 - 2 * CONTRAST * NARROW**2 / WIDE**2) / (1 - 2 * CONTRAST))
recorded = run.metadata.spatial["index_variation"]
print(f"certificate's Lambda: recorded {recorded:.4e}, closed form {closed:.4e}")
