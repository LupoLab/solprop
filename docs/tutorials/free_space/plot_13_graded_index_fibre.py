# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""
A graded-index fibre on a radial grid
=====================================

The 52 um graded-index fibre of Krupa et al., doi:10.1103/PhysRevLett.116.183901: a
parabolic core of radius 26 um and index contrast 0.0088 in fused silica, pumped at
1064 nm by a centred Gaussian beam of 10 um waist. The fibre is a transverse index
profile on the medium of a :class:`~solprop.grid.RadialGrid`
(:doc:`/guide/free-space/guides`), so the beam excites every radial mode the grid
resolves, bound or not, with no mode table.

The beam images itself every :math:`z_p = \pi a/\sqrt{2\Delta}` = 0.616 mm. At high
power the periodic intensity seeds geometric parametric instability (GPI): a pair of
sidebands at :math:`\omega_0 \pm \Omega` grows where the phase mismatch
:math:`\Delta\beta(\Omega) = \beta(\omega_0+\Omega) + \beta(\omega_0-\Omega) -
2\beta(\omega_0)` of the fundamental mode equals :math:`2\pi/z_p`.

**What to look for.** The peak intensity oscillates with the self-imaging period, the
beam focusing first at :math:`z_p/2` because it is launched wider than the fundamental
mode (6.8 um). After 5 cm the anti-Stokes sideband of the first GPI pair stands out of
the noise near 690 nm, 153 THz from the pump: where the full mismatch comes nearest
to :math:`2\pi/z_p` (it never quite reaches it on this silica law), near 149 THz, and
where the general modal route puts it for the same fibre and silica law, 152 THz
(:doc:`/auto_examples/waveguides/plot_07_graded_index_channel_limits`). Keeping only the
group-velocity dispersion would put the pair at 125 THz, near the 123.5 THz Krupa et al.
measured; the full mismatch does not, so neither route reproduces the measurement on
this silica law. On the red side the Stokes light is a broad band from about 1.95 to
2.25 um, not a line: the grid carries every radial mode, where the modal route's
channels carry the Stokes sideband in its three lowest modes only.

**What is approximate.** The run is 5 cm of a pulse of 1 ps at 500 kW, ten times the
experiment's power, so that GPI grows within the gallery's budget; the window is
shortened to 6 ps. The foci then reach 1.7e12 W/cm², above silica's damage intensity:
the run shows the model, not an experiment. The grid's long limit is 2.4 um, beyond the
Stokes sideband, so its active band reaches 4.8 um, where the default silica law is
extrapolated as transparent (a warning says so); the run puts no light there.
"""

import time
import warnings

import matplotlib.pyplot as plt
import numpy as np

from solprop.constants import C
from solprop.driver import SimulationSettings, prop_free
from solprop.exceptions import MaterialRangeWarning
from solprop.grid import EnvelopeGrid, RadialGrid
from solprop.nonlinear.responses import KerrResponse
from solprop.physdata import fused_silica
from solprop.physdata.nonlinear_data import chi3_from_n2
from solprop.processing.planes import field_plane
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.transverse_profile import PowerLawProfile

started = time.perf_counter()

# %%
# The fibre and the beam
# ----------------------
RADIUS, CONTRAST, WAVELENGTH = 26e-6, 0.0088, 1064e-9
LENGTH, POWER, FWHM = 0.05, 5e5, 1e-12
fibre = PowerLawProfile(contrast=CONTRAST, radius=RADIUS)
z_p = np.pi * RADIUS / np.sqrt(2 * CONTRAST)
print(f"self-imaging period z_p = {z_p * 1e3:.3f} mm")

grid = EnvelopeGrid.from_limits(LENGTH, WAVELENGTH, (600e-9, 2.4e-6), 6e-12, thg=False)
space = RadialGrid(3 * RADIUS, 200)
medium = SpatialMedium(fused_silica(), profile=fibre)
kerr = KerrResponse(chi3_from_n2(2.7e-20, 1.45), thg=False)
beam = SpatialPulse(
    GaussianPulse(
        wavelength=WAVELENGTH,
        fwhm=FWHM,
        energy=POWER * FWHM * np.sqrt(np.pi / (4 * np.log(2))),
    ),
    10e-6,
)

# %%
# The run
# -------
# A run on a profile steps with ``RungeKutta()`` by default: the adaptive march controls
# its error and steps between the lattice's planes, ``z_p/20`` apart by default, never
# across one. The low-storage march would take one step an interval with no estimate of
# its error; it is for states too large for the adaptive march, in practice on a
# Cartesian grid (:doc:`/guide/free-space/guides`). The on-axis peak intensity is
# recorded every unit.
settings = SimulationSettings(
    n_save=11,
    stats=StatsSpec(
        names=("energy", "peak_intensity"),
        periodic=("peak_intensity",),
    ),
)
with warnings.catch_warnings():
    # The active band's foot, 4.8 um, where silica absorbs and the law is
    # extrapolated as transparent; the run puts no light there.
    warnings.simplefilter("ignore", MaterialRangeWarning)
    run = prop_free(
        grid, space, medium, [kerr], beam, settings=settings, seed=7, progress="none"
    )
print(run)

# %%
# Self-imaging
# ------------
# The periodic rows are read at the lattice's unit boundaries, where the state is the
# field. The first few millimetres show the period.
z = np.asarray(run["step_stats/z"])
peak = np.asarray(run["step_stats/peak_intensity"])
early = z < 5 * z_p
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.plot(z[early] * 1e3, peak[early] / 1e4, linewidth=0.9)
for k in range(1, 6):
    ax.axvline(k * z_p * 1e3, color="0.7", linestyle=":", linewidth=0.8)
ax.set_xlabel("z (mm)")
ax.set_ylabel("peak intensity (W/cm²)")
fig.tight_layout()

# %%
# The GPI pair
# ------------
# The full mismatch of the fundamental mode, ``beta = k sqrt(1 - eps)`` with
# ``eps = 2 sqrt(2 Delta)/(k a)`` (equation (2) of SEP 57), on the silica law of the
# run, against the grid's sidebands.
omega0 = 2 * np.pi * C / WAVELENGTH
silica = fused_silica()


def lp01(omega):
    """Return the fundamental mode's propagation constant in 1/m."""
    k = np.real(silica.index(np.asarray(omega))) * np.asarray(omega) / C
    return k * np.sqrt(1 - 2 * np.sqrt(2 * CONTRAST) / (k * RADIUS))


offsets = 2 * np.pi * np.linspace(60e12, 200e12, 4001)
mismatch = (
    lp01(omega0 + offsets) + lp01(omega0 - offsets) - 2 * lp01(np.array([omega0]))
)
crossing = offsets[np.argmin(np.abs(mismatch - 2 * np.pi / z_p))]
predicted = 2e9 * np.pi * C / np.array([omega0 + crossing, omega0 - crossing])
print(
    f"full mismatch: shift {crossing / (2e12 * np.pi):.1f} THz, "
    f"pair at {predicted[0]:.0f} and {predicted[1]:.0f} nm"
)

# The exit's energy per frequency bin (J), from the saved plane, as a density in
# wavelength: E(lambda) = E_bin / d_omega * 2 pi c / lambda^2.
plane = field_plane(run, -1)
active = grid.active_mask & (grid.omega > 0)
omega = grid.omega[active]
wavelength = 2 * np.pi * C / omega
density = plane.spectral_energy()[active] / grid.d_omega * 2 * np.pi * C / wavelength**2
order = np.argsort(wavelength)
wavelength, density = wavelength[order], density[order]
# The anti-Stokes line, and where energy conservation puts its partner.
blue = np.abs(wavelength * 1e9 - predicted[0]) < 0.08 * predicted[0]
found = float(wavelength[blue][np.argmax(density[blue])])
shift = 2 * np.pi * C / found - omega0
partner = 2e9 * np.pi * C / (omega0 - shift)
print(
    f"grid's anti-Stokes line: {found * 1e9:.0f} nm, shift "
    f"{shift / (2e12 * np.pi):.1f} THz (partner at {partner:.0f} nm); the modal "
    f"route's 152.3 THz; measured 123.5 THz, "
    f"{(shift / (2e12 * np.pi) / 123.5 - 1) * 100:.0f} % away"
)

fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.semilogy(wavelength * 1e9, density, linewidth=0.8)
for centre in predicted:
    ax.axvline(centre, color="C1", linestyle="--", linewidth=0.9)
ax.set_xlim(600, 2400)
ax.set_ylim(1e-12 * np.max(density), 10 * np.max(density))
ax.set_xlabel("wavelength (nm)")
ax.set_ylabel("energy density (J/m)")
fig.tight_layout()
print(f"done in {time.perf_counter() - started:.0f} s")
