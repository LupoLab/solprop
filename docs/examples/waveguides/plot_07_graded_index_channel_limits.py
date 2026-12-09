# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""
Seven channels, each over its own band, in a graded-index fibre
===============================================================

A graded-index fibre's mode count grows with frequency. The 52 um fibre of Krupa *et
al.* (Phys. Rev. Lett. **116**, 183901 (2016), `doi:10.1103/PhysRevLett.116.183901
<https://doi.org/10.1103/PhysRevLett.116.183901>`_) binds seven radially symmetric
``LP_0m`` modes at its 1064 nm pump, but only two at 4.2 um. A grid that holds the
first pair of geometric parametric instability (GPI) sidebands, which in this model
lie near 690 nm and 2.25 um, has an active band that reaches down to 4.2 um.

On the general modal route (:doc:`/guide/waveguides/general-modal`) each channel is
carried over its own band: from the frequency where the provider still certifies it
bound, its **limit**, up to the top of the active band. Below its limit a channel holds
no light, and its linear operator, its Kerr prefactor and its rows of the maps are
zero there (:doc:`/guide/waveguides/graded-index`). A run is therefore not limited to
the two channels that are bound across the whole band. This example runs the fibre with
all seven.

The fibre: core radius 26 um, parabolic, index contrast :math:`\Delta = 0.0088`, on the
default fused silica law, which reaches the 4.2 um foot of the active band. Malitson's
fit, used by :doc:`plot_04_graded_index_multimode`, ends at 3.71 um. The pump is a 3 ps
pulse at 1064 nm with 500 kW peak power, in a centred Gaussian beam of 10 um waist,
coupled into the channels under the vector paraxial model, over 5 cm of fibre.

**What to look for.** The limits the guide reports, and each channel's exit spectrum
ending at its own limit. The first GPI pair, against three estimates of its shift:
the leading-order one from the self-imaging period and the group-velocity dispersion,
the shift the paper measured, and the phase matching with the full dispersion of the
model's fundamental channel. The edge report: the energy each channel holds just above
its limit.

**What is approximate, and what was chosen.** The fibre is modelled with seven
``LP_0m`` channels under the provider's scalar weak-guidance approximation. A centred
beam excites only the radially symmetric modes. Raman scattering is left out, and the
pulse is far shorter than the paper's. The quadrature uses two angular nodes, exact for
fields with no azimuthal dependence. This is one noise seed, not a statistical study.
"""

# %%
# The fibre and its guide
# -----------------------
# The core law is the default silica law on the axis, scaled by the parabola. The
# cladding is the same glass scaled by ``1 - 2 Delta``, written as a small permittivity
# law of our own.

import time
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from solprop.constants import C
from solprop.coupling import CouplingModel
from solprop.driver import prop_waveguide
from solprop.grid import FieldGrid
from solprop.modes import (
    GradedIndexProvider,
    IndexMaterial,
    MaterialKerr,
    ModalGuide,
    PowerLawPermittivity,
)
from solprop.physdata import fused_silica
from solprop.processing import get_spectral_density
from solprop.processing.modal import physical_energy
from solprop.pulses import GaussianPulse, SpatialPulse

RADIUS = 26e-6
"""Core radius, m."""

DELTA = 0.0088
"""Index contrast: eps(r) = eps_axis (1 - 2 Delta (r/a)^2) in the core."""

WAVELENGTH = 1.064e-6
"""Pump wavelength, m."""

LENGTH = 0.05
"""Fibre length, m."""

WAIST = 10e-6
"""1/e field (1/e^2 intensity) radius of the incident Gaussian beam, m."""

PEAK_POWER = 5e5
"""Peak power of the whole incident beam, W."""

FWHM = 3e-12
"""Incident duration, s."""

MEASURED_SHIFT = 123.5e12
"""The first GPI sideband's frequency shift measured by Krupa et al., Hz."""

started = time.perf_counter()
silica = IndexMaterial(fused_silica())


@dataclass(frozen=True)
class ScaledPermittivity:
    """A permittivity law multiplied by a constant factor."""

    law: IndexMaterial
    factor: float

    def permittivity(self, omega):
        return self.factor * self.law.permittivity(omega)

    @property
    def omega_domain(self):
        return self.law.omega_domain

    @property
    def identity(self):
        return {"law": dict(self.law.identity), "factor": self.factor}


provider = GradedIndexProvider(
    permittivity=PowerLawPermittivity(silica, DELTA),
    exterior=ScaledPermittivity(silica, 1.0 - 2.0 * DELTA),
    radius=RADIUS,
    family="LP",
    count=7,
    elements=64,
    extent=3.0,
    core_responses=(MaterialKerr(n2=2.7e-20, at=WAVELENGTH),),
)

# %%
# The grid spans 600 nm to 2.1 um and 12 ps, so its active band reaches 4.2 um. The
# guide is solved at 385 frequencies across it, on a node rule of two Gauss points per
# radial element and two angular nodes. ``cutoff="drop"``, the default, ends each
# channel where the provider stops certifying it: below its cut-off, or where its field
# reaches the outer boundary of the solve with more than the provider's tail floor.
# Each limit lies on a knot. The printed guide gives, for each channel, its limit, the
# tail fraction there and the departure of the channels' Gram matrix from the identity
# over the first knot gap. Above 2.1 um the band is the grid's spectral collar, which
# rises from the long end: its window is 0.998 at the long GPI sideband near 2.25 um,
# so the sideband grows in a band that is nearly, but not exactly, flat.
#
# Each channel's spline is fitted over its own knots, and the guide checks it against a
# fresh solve at held-out frequencies. With the 193 knots of the full-support guides,
# ``LP_0,4`` failed that check just above its limit, where its propagation constant
# bends towards cut-off, so the knots are doubled.
#
# The build warns twice besides the support report. The interpolated basis is 1.4e-4
# from orthonormal at 1206 nm, just above ``LP_0,7``'s limit, where that channel's
# spline bends towards cut-off. That costs about this fraction of the energy that
# reaches 1206 nm, and the run puts almost none there. The silica law absorbs at the
# 4.2 um foot of the band, which the lossless solve does not represent, and the run
# puts no light there either.

grid = FieldGrid.from_limits(LENGTH, WAVELENGTH, (600e-9, 2.1e-6), 12e-12)
active = grid.omega[grid.active_mask]
low, high = 0.99 * float(active[0]), 1.01 * float(active[-1])
nodes = provider.node_rule(low, n_r=2, n_theta=2)
guide = ModalGuide.from_provider(provider, np.geomspace(low, high, 385), nodes=nodes)
print(guide)
print(f"{grid.n_omega} frequency bins, {nodes.xy.shape[0]} quadrature nodes")

labels = [label.display_label for label in guide.mode_collection.channel_labels]
limits = np.array([float(guide.sampling.omega[k]) for k in guide.sampling.supports])
for name, limit in zip(labels, limits, strict=True):
    print(f"{name}: carried from {2e6 * np.pi * C / limit:.3f} um")

# %%
# The self-imaging period. The ``LP_0m`` propagation constants at the pump are close to
# equally spaced, so the pattern repeats every ``z_p``.

centre = int(np.argmin(np.abs(grid.omega - grid.omega0)))
neff = np.array(
    [
        mode.neff(grid.omega[centre : centre + 1])[0].real
        for mode in guide.mode_collection.modes
    ]
)
beta = neff * float(grid.omega[centre]) / C
spacing = -np.diff(beta)
z_p = 2.0 * np.pi / float(np.mean(spacing))
print(f"spacings {np.array2string(spacing, precision=1)} 1/m")
print(
    f"self-imaging period z_p = {z_p * 1e3:.4f} mm "
    f"(ideal parabola {np.pi * RADIUS / np.sqrt(2 * DELTA) * 1e3:.4f} mm)"
)

# %%
# The run
# -------
# The beam is coupled into the seven channels under the vector paraxial model. At each
# frequency it is projected onto the channels present there, so a channel takes none of
# the beam below its limit. The pump's spectrum lies above every limit. Shot noise, one
# photon per bin and channel, is drawn over the whole band and then cut to each
# channel's band, so GPI grows from noise only where its channels exist. ``dz_max`` is a
# tenth of the self-imaging period. The declared model error, 0.15, admits the
# paraxial closure (the paraxial magnetic field against the provider's) at the bins
# beside the limits, where a channel nears cut-off and the paraxial field is furthest
# from the provider's.

beam = SpatialPulse(
    GaussianPulse(
        wavelength=WAVELENGTH,
        fwhm=FWHM,
        energy=PEAK_POWER * FWHM * np.sqrt(np.pi / (4.0 * np.log(2.0))),
    ),
    WAIST,
)
run = prop_waveguide(
    (),
    None,
    provider=guide,
    grid=grid,
    incident=beam,
    coupling=CouplingModel("vector_paraxial", model_error=0.15),
    wavelength=WAVELENGTH,
    noise="input",
    seed=41,
    dz_max=z_p / 10.0,
    n_save=101,
    progress="none",
)
print(run)

launch = run.metadata.configuration["launch"]
print(
    f"incident {launch.incident_energy * 1e9:.2f} nJ, "
    f"launched {launch.launched_energy * 1e9:.2f} nJ; "
    f"admission budget {launch.budget:.3e} of model_error {launch.model_error:g}"
)
field = np.asarray(run["field"])[:, :, 0, :]
per_channel = np.sum(np.abs(field) ** 2, axis=-1)
print(
    "launched shares:",
    ", ".join(
        f"{name} {share:.2e}"
        for name, share in zip(
            labels, per_channel[0] / per_channel[0].sum(), strict=True
        )
    ),
)

# %%
# Each channel over its own band
# ------------------------------
# The exit spectrum of each channel. Every channel's spectrum ends at its limit, marked
# by a dotted line in its colour: below it the channel holds exactly zero, so nothing
# is drawn there on a logarithmic scale. The long GPI sideband near 2.25 um lies below
# the limits of ``LP_0,4`` to ``LP_0,7``, so only the first three channels can carry it.

z = np.asarray(run["z"])
wavelength, densities = get_spectral_density(run, "wavelength", plane=-1)
order = np.argsort(wavelength)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for channel, name in enumerate(labels):
    (line,) = ax.semilogy(
        wavelength[order] * 1e9, densities[channel][order], linewidth=0.9, label=name
    )
    limit = 2e9 * np.pi * C / limits[channel]
    if limit < 2500.0:
        ax.axvline(limit, color=line.get_color(), linestyle=":", linewidth=0.9)
ax.set_xlim(600.0, 2500.0)
ax.set_ylim(1e-14 * np.max(densities), 10.0 * np.max(densities))
ax.set_xlabel("wavelength (nm)")
ax.set_ylabel("spectral energy density (J/m)")
ax.legend(frameon=False, fontsize="small", ncol=2)
fig.tight_layout()

exit_field = field[-1]
for channel, limit in enumerate(limits):
    absent = (grid.omega < limit) & grid.active_mask
    print(
        f"{labels[channel]}: largest |a| below its limit "
        f"{np.max(np.abs(exit_field[channel][absent]), initial=0.0):.1e}"
    )

# %%
# The GPI pair
# ------------
# GPI is four-wave mixing phase-matched by the periodic self-imaging: a pair at
# :math:`\omega_0 \pm \Omega` grows where the mismatch
#
# .. math::
#
#    \Delta\beta(\Omega) = \beta(\omega_0+\Omega) + \beta(\omega_0-\Omega)
#    - 2\beta(\omega_0)
#
# equals :math:`2\pi/z_p`. Keeping only the group-velocity dispersion,
# :math:`\Delta\beta = \beta_2\Omega^2`, gives the leading-order estimate
# :math:`\Omega_1 = \sqrt{2\pi/(z_p\beta_2)}`, with :math:`\beta_2` that of bulk
# silica at the pump. The full mismatch is evaluated on ``LP_0,1``'s own propagation
# constant.

omega0 = 2.0 * np.pi * C / WAVELENGTH
index = fused_silica()
step = omega0 * 1e-3
bulk = np.array(
    [
        np.real(index.index(np.array([w]))[0]) * w / C
        for w in (omega0 - step, omega0, omega0 + step)
    ]
)
beta2 = float((bulk[0] - 2.0 * bulk[1] + bulk[2]) / step**2)
shift = np.sqrt(2.0 * np.pi / (z_p * beta2))
print(f"silica beta2 at the pump {beta2 * 1e27:.2f} fs^2/mm")
print(f"predicted first GPI shift {shift / (2e12 * np.pi):.1f} THz")


def pair(offset):
    """Return the sideband wavelengths in nm for an angular frequency offset."""
    return [2e9 * np.pi * C / (omega0 + sign * offset) for sign in (1.0, -1.0)]


predicted = pair(shift)
measured = pair(2.0 * np.pi * MEASURED_SHIFT)
print(f"predicted pair {predicted[0]:.0f} and {predicted[1]:.0f} nm")
print(f"pair at the measured shift {measured[0]:.0f} and {measured[1]:.0f} nm")

fundamental = guide.mode_collection.modes[0]
offsets = 2.0 * np.pi * np.linspace(50e12, 200e12, 3001)


def lp01(omega):
    """Return the propagation constant of ``LP_0,1`` in 1/m."""
    return fundamental.neff(omega).real * omega / C


grating = 2.0 * np.pi / z_p
mismatch = (
    lp01(omega0 + offsets) + lp01(omega0 - offsets) - 2.0 * lp01(np.array([omega0]))
)
closest = int(np.argmin(np.abs(mismatch - grating)))
full = float(offsets[closest])
dispersive = pair(full)
print(
    f"full dispersion: the mismatch comes closest to 2 pi / z_p = {grating:.0f} 1/m "
    f"at {full / (2e12 * np.pi):.1f} THz, where it is {mismatch[closest]:.0f} 1/m; "
    f"pair {dispersive[0]:.0f} and {dispersive[1]:.0f} nm"
)
at_estimate = int(np.argmin(np.abs(offsets - shift)))
print(
    f"at {shift / (2e12 * np.pi):.1f} THz the full mismatch is "
    f"{mismatch[at_estimate] / (beta2 * shift**2):.2f} of beta2 Omega^2"
)

# %%
# The total spectral energy density at the entrance and every centimetre from 2 cm,
# with the pair at the leading-order shift (dotted), at the shift Krupa *et al.*
# measured (dashed) and where the full mismatch comes closest to :math:`2\pi/z_p`
# (dash-dotted).

fig, ax = plt.subplots(figsize=(6.4, 4.0))
for position in (0.0, 0.02, 0.03, 0.04, 0.05):
    plane = int(np.argmin(np.abs(z - position)))
    wavelength, density = get_spectral_density(
        run, "wavelength", plane=plane, modes="sum"
    )
    order = np.argsort(wavelength)
    ax.semilogy(
        wavelength[order] * 1e9,
        density[order],
        linewidth=0.9,
        label=f"z = {z[plane] * 100:.1f} cm",
    )
for line in predicted:
    ax.axvline(line, color="k", linestyle=":", linewidth=0.8)
for line in measured:
    ax.axvline(line, color="0.4", linestyle="--", linewidth=0.8)
for line in dispersive:
    ax.axvline(line, color="tab:red", linestyle="-.", linewidth=0.8)
ax.set_xlim(600.0, 2500.0)
ax.set_ylim(1e-14 * np.max(density), 10.0 * np.max(density))
ax.set_xlabel("wavelength (nm)")
ax.set_ylabel("spectral energy density (J/m)")
ax.legend(frameon=False, fontsize="small")
fig.tight_layout()

# %%
# Where the bands peak at the exit, and their shifts from the pump.

frequency = grid.omega / (2.0 * np.pi)
total = np.sum(np.abs(exit_field) ** 2, axis=0)
smooth = np.convolve(total, np.ones(5) / 5.0, mode="same")
pump_frequency = C / WAVELENGTH
peaks = {}
for name, (low_nm, high_nm) in {
    "anti-Stokes": (640.0, 800.0),
    "Stokes": (1800.0, 2500.0),
}.items():
    inside = (
        (frequency > C / (high_nm * 1e-9))
        & (frequency < C / (low_nm * 1e-9))
        & grid.active_mask
    )
    peak = float(frequency[inside][np.argmax(smooth[inside])])
    peaks[name] = abs(peak - pump_frequency)
    print(f"{name} peak {C / peak * 1e9:.0f} nm, shift {peaks[name] * 1e-12:.1f} THz")

# %%
# Why the sidebands sit where they do
# -----------------------------------
# The mismatch against the shift, with the full dispersion of ``LP_0,1`` (solid) and
# with :math:`\beta_2` alone (dotted), against :math:`2\pi/z_p` (horizontal). At these
# shifts the full dispersion bends the mismatch well below :math:`\beta_2\Omega^2`: at
# the leading-order shift it is about three quarters of it. On this model's silica law
# it never reaches :math:`2\pi/z_p`, and comes closest at its maximum, near 150 THz.
# (The notch near 170 THz is where :math:`\omega_0 - \Omega` reaches the silica law's
# absorption band at 2.7 um.)
# That is where both sidebands peak (vertical lines). The Kerr contribution to the
# phase matching, of the order of the nonlinear phase per metre at the beam's foci, is
# left out of all three estimates.
#
# So this model does not reproduce the 123.5 THz the paper measured: its sidebands sit
# about a fifth further from the pump. The difference is in the dispersion the model
# is given, not in how the channels are carried: the shift follows the phase matching
# of the model's own channel. The model's core is the default silica law scaled by the
# parabola, not the paper's doped glass, and the paper's pulses were far longer at
# lower power; which of these accounts for the measured shift is not settled here.

fig, ax = plt.subplots(figsize=(6.4, 3.6))
terahertz = offsets / (2e12 * np.pi)
ax.plot(terahertz, mismatch, label="full dispersion of LP0,1")
ax.plot(terahertz, beta2 * offsets**2, linestyle=":", label="beta2 only")
ax.axhline(grating, color="k", linewidth=0.8, label="2 pi / z_p")
ax.axvline(MEASURED_SHIFT * 1e-12, color="0.4", linestyle="--", linewidth=0.8)
for value in peaks.values():
    ax.axvline(value * 1e-12, color="tab:red", linewidth=0.8)
ax.set_ylim(0.0, 1.6 * grating)
ax.set_xlabel("shift (THz)")
ax.set_ylabel("mismatch (1/m)")
ax.legend(frameon=False, fontsize="small")
fig.tight_layout()

# %%
# The edge report
# ---------------
# The run records ``edge_energy``: the energy each channel holds in the band just above
# its limit, :math:`[\omega_m, 1.02\,\omega_m)`, at every saved plane. A channel whose
# edge band holds more than 1e-3 of the energy would bring a ``ChannelEdgeWarning``: a
# step at a limit that holds light is a model error the limit introduces. ``LP_0,1``
# and ``LP_0,2`` are carried over the whole band and report none.

planes = run.planes()
edges = np.array([np.asarray(plane.stats["edge_energy"]) for plane in planes])
energies = np.array([float(plane.stats["physical_energy"]) for plane in planes])
largest = np.max(edges / energies[:, None], axis=0)
for name, fraction in zip(labels, largest, strict=True):
    print(f"{name}: largest edge fraction {fraction:.1e}")

# %%
# The channels
# ------------
# The energy in each channel along the fibre, as a fraction of the launched energy.

fraction = per_channel / per_channel[0].sum()
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for channel, name in enumerate(labels):
    ax.semilogy(z * 100, fraction[:, channel], label=name)
ax.set_xlabel("z (cm)")
ax.set_ylabel("fraction of the launched energy")
ax.legend(frameon=False, fontsize="small", ncol=2)
fig.tight_layout()
print(
    f"physical energy: {float(physical_energy(run, plane=0)) * 1e9:.3f} nJ in, "
    f"{float(physical_energy(run, plane=-1)) * 1e9:.3f} nJ out"
)

# %%
# Runtime and reproducibility
# ---------------------------

settings = run.metadata.backend.settings
print(
    f"{time.perf_counter() - started:.0f} s; backend {run.metadata.backend.name}, "
    f"{settings.get('thread_count', 'default')} threads"
)

# %%
# Related reading
# ---------------
# :doc:`/guide/waveguides/graded-index` describes the channel limits, the launches and
# the edge report, and :doc:`plot_04_graded_index_multimode` runs a 100 um fibre whose
# four channels are bound across its whole band.
