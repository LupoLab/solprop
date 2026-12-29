# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""
An interferometer made of birefringent wedges
=============================================

A pulse polarised at 45° to the axes of a birefringent plate leaves it as two replicas,
one along x and one along y, and one of them is late. If the plate's thickness can be
changed, so can the delay. Both replicas travel along one path, so vibrations of the
optics hardly change the delay.

The translating-wedge interferometer of Brida, Manzoni and Cerullo [1]_ is built this
way, from three blocks of one crystal and a polariser:

- **A**, a plate of fixed thickness ``d_A`` with its optic axis along y;
- **B**, a pair of wedges with the optic axis along x. Sliding one wedge along the other
  changes the pair's thickness ``d_B`` and so the delay, which is zero at
  ``d_B = d_A``;
- **C**, a pair of wedges with the optic axis along the beam, where both replicas are
  ordinary. It gets thinner as B gets thicker, so the total thickness stays the same;
- a **polariser** at 45°, behind which the replicas interfere.

This tutorial scans ``d_B`` through ``d_A`` for a 15 fs pulse at 800 nm in magnesium
fluoride (MgF₂). It checks the delay and phase against closed forms, and then recovers
the pulse's spectrum from the energy behind the polariser alone.

**The wedges are modelled as plane-parallel plates.** Each pair is one
:class:`~solprop.coupling.plate.LinearPlate` whose thickness is changed from one
position to the next. Two wedges of one crystal, cut alike and with their outer faces
parallel, are such a plate if they touch. What this leaves out is the thin tilted layer
of air between two real wedges. Its refraction differs for the two replicas: it moves
them slightly apart sideways and adds a small phase and delay between them, constant
only if the gap is. Its faces also reflect some light. Also left out are errors of the
cut and the alignment. The plates here have ideal coatings (``face="reflectionless"``)
and touch each other, and echoes between faces are never part of a plate.
"""

import math

import matplotlib.pyplot as plt
import numpy as np

from solprop.constants import C
from solprop.coupling import (
    FieldPlane,
    LinearPlate,
    PlaneGeometry,
    PolarisationTransform,
    transport,
)
from solprop.crystal import CrystalMedium, CrystalOrientation
from solprop.fourier import spectrum_to_internal
from solprop.grid import EnvelopeGrid, LineGrid
from solprop.physdata import magnesium_fluoride
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

# %%
# The blocks
# ----------
# The crystal takes optmat's two index models. A plate is linear and never uses the
# nonlinear tensor, which is therefore zero. An orientation's columns are the crystal's
# principal axes in the plate's frame, x, y and the normal; the third is the optic axis.
#
# ``reference="y"`` keeps the y replica in place in the time window: each plate's delay
# and phase for y go to the plane's reference, and only the x replica moves.
ordinary, extraordinary = (magnesium_fluoride(axis=ray) for ray in ("o", "e"))
crystal = CrystalMedium.uniaxial(
    ordinary=ordinary,
    extraordinary=extraordinary,
    chi2=np.zeros((3, 6)),
    form="d",
    source="zero: the plates are linear",
    symmetry_tolerance=0.0,
)
AXIS_ALONG = {
    "x": CrystalOrientation(
        np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    ),
    "y": CrystalOrientation(
        np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    ),
    "z": CrystalOrientation(np.eye(3)),
}
air = SpatialMedium()


def block(thickness, axis):
    """One block of the device, its optic axis along x, y or the beam (z)."""
    return LinearPlate(
        crystal,
        thickness,
        outside=air,
        face="reflectionless",
        orientation=AXIS_ALONG[axis],
        reference="y",
    )


# %%
# The light and the scan
# ----------------------
# The beam is uniform along y, on a :class:`~solprop.grid.LineGrid`, where a plate is
# exact for every plane wave; its energies are per metre of y. The time window must hold
# both replicas at their furthest apart, or the plate warns (``WindowDelayWarning``)
# that light has left one end and come back at the other. Block A alone separates them
# by 80 fs; the window is 640 fs long.
#
# One fringe of the scan is the thickness that changes the phase between the replicas by
# 2π, ``wavelength / (n_e - n_o)``: 68 µm at 800 nm, and less at shorter wavelengths. A
# step must be shorter than half a fringe: here it is 25 µm, over 1.5 mm either way.
WAVELENGTH = 800e-9
OMEGA = 2 * math.pi * C / WAVELENGTH
grid = EnvelopeGrid.from_limits(0.1, WAVELENGTH, (600e-9, 1200e-9), 500e-15)
pulse = GaussianPulse(wavelength=WAVELENGTH, fwhm=15e-15, energy=1e-6)
diagonal = (math.sqrt(0.5), math.sqrt(0.5))
start = FieldPlane.from_pulse(
    SpatialPulse(pulse, 200e-6, jones=diagonal),
    grid,
    PlaneGeometry(0.0),
    space=LineGrid(800e-6, 32),
    medium=air,
)

D_A, TOTAL = 2e-3, 4e-3  # block A, and blocks B and C together, m
scan = D_A + 25e-6 * np.arange(-60, 61)
polariser = PolarisationTransform(np.full((2, 2), 0.5))  # passes (x + y) / sqrt(2)

behind_a, _ = transport(start, [block(D_A, "y")])
replicas, passed = [], []
for d_b in scan:
    pair, _ = transport(behind_a, [block(d_b, "x"), block(TOTAL - d_b, "z")])
    interfered, _ = transport(pair, [polariser])
    replicas.append(pair)
    passed.append(interfered.energy() / start.energy())
passed = np.array(passed)

# %%
# Which replica is late, and by how much
# --------------------------------------
# Write ``D = d_A - d_B``. Light along y is extraordinary in A and ordinary in B; light
# along x is ordinary in A and extraordinary in B. With the phase indices ``n`` and the
# group indices ``N``, the y replica has, relative to the x replica,
#
# .. math::
#
#    \text{the phase } \kappa(\omega)\,D,\quad
#    \kappa(\omega) = \frac{\omega}{c}\,[n_e(\omega) - n_o(\omega)],
#    \qquad\text{and the delay } \tau = \frac{d\kappa}{d\omega}\,D
#    = \frac{N_e - N_o}{c}\,D .
#
# MgF₂ has ``n_e > n_o``: with B thinner than A the delay is positive, and y arrives
# after x.
#
# The phase ``κD`` is the whole phase between the replicas. The phase difference in [1]_
# is a part of it, the slip of the carrier against the envelope: at the carrier ``ω₀``
# it is ``κ(ω₀) D - ω₀ τ``, up to the sign convention.
#
# **The sign convention matters here.** A plane's samples are in the optics convention,
# fields as ``exp(-iωt)``: a pulse that is late by τ has its spectrum multiplied by
# ``exp(+iωτ)``. NumPy's transforms use the opposite sign, and their spectrum is the
# complex conjugate of the plane's. :func:`~solprop.fourier.spectrum_to_internal`
# converts a plane's samples before an inverse FFT. Without it time runs backwards, and
# the replica that is late appears early.


def indices(omega):
    """The birefringence of the phase index, and that of the group index."""
    omega = np.atleast_1d(omega)
    phase = np.real(extraordinary.index(omega) - ordinary.index(omega))
    slope = np.real(extraordinary.dindex_domega(omega) - ordinary.dindex_domega(omega))
    return phase, phase + omega * slope


def kappa(omega):
    """The phase between the replicas per metre of D, rad/m."""
    return omega / C * indices(omega)[0]


def group_delay(omega):
    """The delay between the replicas per metre of D, s/m: the slope of kappa."""
    return indices(omega)[1] / C


order = np.argsort(grid.omega)
omega = grid.omega[order]
spectrum = start.spectral_energy()[order]
bright = spectrum > 1e-4 * spectrum.max()
detuning = (omega[bright] - OMEGA) / 1e14

# The phase of y relative to x at each frequency, over the whole beam: its value at the
# carrier (known up to a multiple of 2 pi) and its slope there, the delay.
phases, delays = [], []
for pair in replicas:
    x, y = pair.samples[:, 0], pair.samples[:, 1]
    beat = np.sum(y * np.conj(x), axis=0)[order][bright]
    fit = np.polynomial.polynomial.polyfit(
        detuning, np.unwrap(np.angle(beat)), 6, w=np.sqrt(spectrum[bright])
    )
    phases.append(fit[0])
    delays.append(fit[1] / 1e14)
difference = D_A - scan
expected = group_delay(OMEGA) * difference
error = np.angle(np.exp(1j * (np.array(phases) - kappa(OMEGA) * difference)))
print(f"one fringe is {2e6 * math.pi / kappa(OMEGA)[0]:.1f} um of thickness")
print(f"delay from {delays[0] * 1e15:+.2f} fs to {delays[-1] * 1e15:+.2f} fs")
print(f"largest error of the delay {np.abs(delays - expected).max() * 1e18:.1e} as")
print(f"largest error of the phase {np.abs(error).max():.1e} rad")

# %%
# The pulses themselves show the order. On the left are the two replicas in time with B
# 1 mm thinner than A, then with B 1 mm thicker. The time axis follows the y replica
# (``reference="y"``), whose two curves lie on top of each other, and the x replica
# moves from one side of it to the other. Both are longer than 15 fs, from the
# dispersion of 6 mm of MgF₂.
#
# In the laboratory, too, the y replica always arrives at the same time. It crosses B
# and C as an ordinary wave, and together they are always 4 mm thick: that is what C is
# for. The arrival is the delay in the plane's reference. The small errors printed above
# are the beam's divergence, which the closed forms leave out. With a beam ten times
# wider both are a hundred times smaller.
arrivals = np.array([pair.reference.delay for pair in replicas])
print(f"y takes {arrivals[0] * 1e12:.4f} ps from the first face to the last")
print(f"and that changes over the scan by {np.ptp(arrivals) * 1e18:.1e} as")
figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
for d_b, style in ((1e-3, "-"), (3e-3, "--")):
    pair = replicas[int(np.argmin(np.abs(scan - d_b)))]
    in_time = np.fft.ifft(spectrum_to_internal(pair.samples, kind="envelope"), axis=-1)
    power = np.sum(np.abs(in_time) ** 2, axis=0)
    for component, name in enumerate("xy"):
        left.plot(
            grid.t * 1e15,
            power[component] / power.max(),
            f"C{component}{style}",
            label=f"{name}, $d_B$ = {d_b * 1e3:.0f} mm",
        )
left.set(xlabel="time (fs)", ylabel="power (norm.)", xlim=(-90, 90), ylim=(0, 1.55))
left.legend(fontsize="small", ncols=2, loc="upper center")
right.plot(scan * 1e3, expected * 1e15, "k", label=r"$(d_A - d_B)(N_e - N_o)/c$")
right.plot(scan[::6] * 1e3, np.array(delays[::6]) * 1e15, "C3o", ms=4, label="run")
right.set(xlabel="$d_B$ (mm)", ylabel="delay of y after x (fs)")
right.legend(fontsize="small")
figure.tight_layout()

# %%
# The spectrum from the interferogram
# -----------------------------------
# A slow detector behind the polariser sees only energy. A frequency ω passes the
# fraction ``[1 + cos(κ(ω) D)] / 2``, so the whole pulse, of spectrum ``S(ω)`` with unit
# area, passes
#
# .. math::
#
#    P(D) = \tfrac12 + \tfrac12\int S(\omega)\cos[\kappa(\omega) D]\,d\omega .
#
# The transform of ``2 P(D) - 1`` against the *thickness* gives a density in κ. It is
# exact, whatever the dispersion of the birefringence. A density in ω then needs the
# slope of the map, its Jacobian:
#
# .. math::
#
#    S(\omega) = \frac{d\kappa}{d\omega}\;
#    \frac{1}{\pi}\int [2P(D) - 1]\cos[\kappa(\omega) D]\,dD .
#
# It is tempting to use the delay instead: label each position with
# ``τ = (N_e - N_o) D / c`` at the carrier and take a transform over τ. But the fringes
# follow the *phase*, and the delay follows the *group* index. The fringes against τ
# have the frequency ``ω (n_e - n_o) / (N_e - N_o)``, which is not ω.


def transform(rate, position):
    """The cosine transform of the interferogram at each rate, rad per unit position."""
    step = abs(position[1] - position[0])
    return np.cos(np.outer(rate, position)) @ (2 * passed - 1) * step / math.pi


def mean_wavelength(density):
    """The wavelength of a spectrum's mean frequency, nm."""
    mean = np.sum(density * omega) / np.sum(density)
    return 2e9 * math.pi * C / mean


band = (omega > 2 * math.pi * C / 1100e-9) & (omega < 2 * math.pi * C / 620e-9)
omega, launched = omega[band], spectrum[band]
launched = launched / np.sum(launched) / (omega[1] - omega[0])
calibrated = transform(kappa(omega), difference) * group_delay(omega)
plain = transform(omega, expected)
phase_step, group_step = indices(OMEGA)
print(f"launched:                    {mean_wavelength(launched):.2f} nm")
print(f"mapped with kappa(omega):    {mean_wavelength(calibrated):.2f} nm")
print(f"plain transform over delay:  {mean_wavelength(plain):.2f} nm")
print(f"800 nm (N_e - N_o) / (n_e - n_o) = {(800 * group_step / phase_step)[0]:.2f} nm")
print(
    "largest error of the mapped spectrum "
    f"{np.abs(calibrated - launched).max() / launched.max():.1e} of the peak"
)

# %%
# The mapped spectrum lies on the launched one (printed above). The plain transform puts
# the pulse in the wrong place, at 824 nm. A real device is calibrated for this reason,
# by measuring the fringes against thickness at each frequency; Brida and co-workers do
# it with a spectrometer behind the polariser [1]_.
#
# Neither spectrum depends on how long the pulse is at the detector: dispersion that
# both replicas share cancels in the interference. The left panel shows the middle of
# the scan, with the closed form of ``P(D)`` between the 25 µm steps. The scan's length
# sets the resolution. Its step sets the shortest wavelength that is not folded back:
# 591 nm for 25 µm, outside this pulse's band.
figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
fine = np.linspace(-0.6e-3, 0.6e-3, 1201)
fringes = np.cos(np.outer(fine, kappa(omega))) @ launched * (omega[1] - omega[0])
left.plot(fine * 1e3, (1 + fringes) / 2, "0.6", lw=0.8, label="closed form")
left.plot(difference * 1e3, passed, "C0o", ms=3, label="run")
left.set(xlabel="$D = d_A - d_B$ (mm)", ylabel="energy passed / launched")
left.set(xlim=(-0.6, 0.6), ylim=(-0.05, 1.3))
left.legend(fontsize="small", ncols=2, loc="upper center")
nanometres = 2e9 * math.pi * C / omega
for density, style, name in (
    (launched, "k", "launched"),
    (calibrated, "C1--", r"mapped with $\kappa(\omega)$"),
    (plain, "C3:", "plain, over the delay"),
):
    right.plot(nanometres, density / launched.max(), style, label=name)
right.set(xlabel="wavelength (nm)", ylabel="density in ω (norm.)", xlim=(650, 1000))
right.set_ylim(-0.05, 1.45)
right.legend(fontsize="small")
figure.tight_layout()

# %%
# Related reading
# ---------------
# :doc:`/guide/free-space/faces-and-plates` describes the plate, its ``reference`` and
# its limits; :doc:`/guide/workflows/coupling` the other elements of ``transport``.
#
# .. [1] D. Brida, C. Manzoni and G. Cerullo, "Phase-locked pulses for two-dimensional
#    spectroscopy by a birefringent delay line," *Optics Letters* **37**, 3027 (2012).
#    `doi:10.1364/ol.37.003027 <https://doi.org/10.1364/ol.37.003027>`_
