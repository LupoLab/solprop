# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""
Crossed-beam second-harmonic FROG
=================================

Frequency-resolved optical gating (FROG) by second-harmonic generation measures a short
pulse with a copy of itself. Two replicas cross at a small angle in a thin crystal. The
harmonic that takes one photon from each beam leaves between them, and its spectrum is
recorded as the delay between the replicas is scanned. In the ideal case the trace is

.. math::

    S(\Omega, \tau) = \left|\int E(t)\,E(t - \tau)\,e^{i\Omega t}\,dt\right|^2 .

This example makes such a trace of a chirped 800 nm pulse in BBO, with one crystal run
(:doc:`/guide/free-space/crystals`) for each delay, and compares it with the ideal
trace. Everything is on a line grid, which holds :math:`x` and is uniform along
:math:`y`: no focusing, no diffraction and no finite height in :math:`y`. Energies are
per metre of :math:`y`, in J/m, and are not pulse energies.

**What to look for.** Two things separate the trace from the ideal one, and each shows
on its own marginal (the trace summed over the other axis):

- the *crystal* phase-matches a finite band, which narrows the trace in frequency. A
  crystal half as thick does so less;
- the *crossing angle* gives each point across the beams its own delay, which blurs the
  trace in delay.

**What the trace cannot show.** It is the same at :math:`\tau` and :math:`-\tau`, so
:math:`E(t)` and :math:`E(-t)` have the same trace (Taft *et al.*, IEEE J. Select.
Topics Quantum Electron. 2, 575 (1996), `doi:10.1109/2944.571757
<https://doi.org/10.1109/2944.571757>`_). The direction of time stays open: here, the
sign of the chirp.

**What is left out.** The medium has no Kerr term. There is no noise, no pulse retrieval
and no spectrometer response. The faces are taken as perfect anti-reflection coatings.
The thresholds, tolerance and warning level are illustrative values, not
recommendations.
"""

# %%
# The pulse and the crystal
# -------------------------
# The pulse is 30 fs long before its chirp of 600 fs². Each replica arrives at 35 mrad
# to the crystal's normal, in air, one from each side: the full angle between them is 70
# mrad. The waist of 100 µm is the radius at :math:`1/e^2` of the intensity.

import logging
import math
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
from optmat.solid.models.registry import default_model
from scipy.optimize import brentq

from solprop.constants import C
from solprop.coupling import Aperture, FreeSpace, transport
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
    Face,
)
from solprop.driver import Simulation, SimulationSettings
from solprop.grid import FieldGrid, LineGrid
from solprop.physdata.glasses import OptmatGlass
from solprop.processing.crystal_exit import crystal_exit
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController

wavelength, fwhm, gdd = 800e-9, 30e-15, 600e-30  # m, s, s^2
half_angle, waist = 35e-3, 100e-6  # rad in air, m (1/e^2 intensity radius)
energy = 1e-4  # J/m in each beam, in front of the crystal
omega_0 = 2 * math.pi * C / wavelength

# %%
# The indices of BBO are optmat's (Tamošauskas *et al.*, `doi:10.1364/OME.8.001410
# <https://doi.org/10.1364/OME.8.001410>`_). The nonlinear coefficients are measured
# ones, from Shoji *et al.*, J. Opt. Soc. Am. B 16, 620 (1999),
# `doi:10.1364/JOSAB.16.000620 <https://doi.org/10.1364/JOSAB.16.000620>`_:
# :math:`d_{22}` = 2.3 pm/V for light at 852 nm, the wavelength nearest to ours, and
# :math:`d_{31}` = :math:`d_{33}` = 0.04 pm/V and :math:`d_{15}` = 0.03 pm/V at 1064 nm.
# These are magnitudes. The opposite signs of :math:`d_{22}` and :math:`d_{31}` are
# stated by Bache *et al.*, Opt. Mater. Express 3, 357 (2013), `doi:10.1364/OME.3.000357
# <https://doi.org/10.1364/OME.3.000357>`_; the sign of :math:`d_{33}` is a choice of
# ours, and has almost no effect here.
#
# One value is changed: the crystal route needs a fully symmetric tensor, so
# :math:`d_{15}` is set equal to :math:`d_{31}`.
ordinary = OptmatGlass.from_model(default_model("BBO", axis="o"))
extraordinary = OptmatGlass.from_model(default_model("BBO", axis="e"))
d22, d31, d33 = 2.3e-12, -0.04e-12, 0.04e-12  # m/V
d = np.zeros((3, 6))
d[1, 1], d[1, 0], d[0, 5] = d22, -d22, -d22  # d22, d21, d16
d[2, 0] = d[2, 1] = d31  # d31, d32
d[0, 4] = d[1, 3] = d31  # d15, d24: set equal to d31
d[2, 2] = d33
medium = CrystalMedium.uniaxial(
    ordinary=ordinary,
    extraordinary=extraordinary,
    chi2=d,
    form="d",
    source="Shoji et al., doi:10.1364/JOSAB.16.000620; d15 set equal to d31",
    symmetry_tolerance=1e-12,
)

# %%
# The cut is for type I phase matching (o + o → e) of the *crossed* harmonic at 400 nm.
# The transverse wavenumbers of the two beams cancel, so the harmonic goes along
# :math:`z` with twice the axial wavenumber of one beam. The azimuth of -90° is where
# :math:`d_{22}` and :math:`d_{31}` add.


def ordinary_k(omega):
    """Return the ordinary wavenumber, rad/m."""
    return np.real(ordinary.index(np.asarray(omega))) * omega / C


def harmonic_k(omega, theta):
    """Return the extraordinary wavenumber at theta from the optic axis, rad/m."""
    n_o = np.real(ordinary.index(np.asarray(omega)))
    n_e = np.real(extraordinary.index(np.asarray(omega)))
    return omega / C / np.sqrt((np.cos(theta) / n_o) ** 2 + (np.sin(theta) / n_e) ** 2)


def mismatch(omega, theta):
    """Return 2 k_z(omega / 2) - k(omega) for the crossed harmonic along z, rad/m."""
    k_x = omega / 2 / C * math.sin(half_angle)
    return 2 * np.sqrt(ordinary_k(omega / 2) ** 2 - k_x**2) - harmonic_k(omega, theta)


cut = brentq(lambda theta: float(mismatch(2 * omega_0, theta)), 0.3, 0.7)
print(f"cut: optic axis {math.degrees(cut):.2f} deg from the face normal")

# %%
# One run for each delay
# ----------------------
# :meth:`~solprop.crystal.launch.CrystalLaunch.external` takes the angle and the energy
# of a beam in the air in front of the crystal. Both beams are s-polarised, along
# :math:`y`, which is the ordinary wave here. The delay is shared: beam 1 comes
# :math:`\tau/2` early and beam 2 :math:`\tau/2` late.
air = SpatialMedium("Air", pressure=1.0)
coated = Face(air, "reflectionless")


def beams(delay):
    """Return the two replicas; beam 1, at +half_angle, arrives first if delay > 0."""
    launches = []
    for sign, arrival in ((1, -delay / 2), (-1, delay / 2)):
        pulse = GaussianPulse(
            wavelength=wavelength,
            fwhm=fwhm,
            phases=(0.0, 0.0, gdd),
            energy=energy,
            t0=arrival,
        )
        launches.append(
            CrystalLaunch.external(
                SpatialPulse(pulse, waist),
                angle=(sign * half_angle, 0.0),
                polarisation="s",
            )
        )
    return launches[0] + launches[1]


# %%
# The line is 0.8 mm wide with 256 columns, 3.1 µm apart, for beams of 100 µm waist. The
# columns must hold not only the beams but the harmonic that each makes by itself, at
# twice their transverse wavenumber; with ``product_margin=0.6`` it lies inside the
# product box. The spacing alone keeps the optic axis out of the cone of admitted wave
# normals, so ``cutoff_fraction`` only has to stay below the indices.
thresholds = CrystalThresholds(
    cutoff_fraction=1.5,
    separation_margin=1e-3,
    angular_margin=0.05,
    birefringence_tolerance=1e-4,
    n_band_samples=16,
    anchor_tolerance=1e-3,
    sign_bound=0.5,
    product_margin=0.6,
)


def build(length, n_columns=256):
    """Return the simulation of one crystal thickness, launched at zero delay."""
    return Simulation.from_crystal(
        FieldGrid.from_limits(length, wavelength, (330e-9, 1.2e-6), 600e-15),
        LineGrid(400e-6, n_columns),
        medium,
        CrystalOrientation.from_wave_normal(cut, -math.pi / 2),
        beams(0.0),
        entrance=coated,
        frame=CrystalFrame.branch("ordinary", wavelength=wavelength),
        thresholds=thresholds,
        settings=SimulationSettings(
            controller=PIController(rtol=1e-5, atol=0.0),
            save_planes=[0.0, length],
            dz_init=length / 20,
        ),
        mask_warning=1e-3,
    )


# %%
# Behind the crystal the light falls into three groups in transverse wavenumber
# :math:`q`. Each beam doubles itself and that harmonic goes on with its beam. The
# crossed harmonic, one photon :math:`\omega_1` from beam 1 and one :math:`\omega_2`
# from beam 2, leaves at
#
# .. math:: q = (\omega_1 - \omega_2)\sin\theta / c ,
#
# near the axis, but spread about it by the bandwidth. The trace takes the columns up to
# halfway to the other two, :math:`|q| < \omega_0\sin\theta/c`. This has to be wide
# enough: a narrow slit would cut the trace in delay (Baltuška *et al.*, IEEE J. Quantum
# Electron. 35, 459 (1999), `doi:10.1109/3.753651 <https://doi.org/10.1109/3.753651>`_,
# section X).
#
# A sign to mind: the plane's spectra are in the optics convention, but its columns keep
# the labels of the internal transform, whose sign is the opposite one. A wave
# travelling towards :math:`+x` is therefore stored at negative ``k_x``, and the
# physical :math:`q` is minus ``k_x``.
half_way = omega_0 * math.sin(half_angle) / C  # rad/m


def harmonic_bins(plane):
    """Return the mask of the bins of the second harmonic."""
    return (plane.grid.omega > 1.55 * omega_0) & (plane.grid.omega < 2.5 * omega_0)


def physical_q(plane):
    """Return each column's transverse wavenumber, rad/m, positive towards +x."""
    return -plane.basis.space.k_x


def column_energy(plane, columns):
    """Return the energy per bin, J/m, that the chosen columns carry."""
    kept = np.where(columns[:, None, None], plane.samples, 0.0)
    return plane.metric.spectral_energy(kept, plane.grid)


def leave(output):
    """Return the field in the air behind the crystal."""
    plane, _ = crystal_exit(output, coated)
    return plane


def scan(simulation, delays):
    """Return the harmonic's frequencies, the trace and its mean q at each delay."""
    trace, mean_q = [], []
    with simulation.runner() as runner:
        for delay in delays:
            plane = leave(runner.run(beams(delay), progress="none"))
            bins, q = harmonic_bins(plane), physical_q(plane)
            crossed = np.abs(q) < half_way
            trace.append(column_energy(plane, crossed)[bins])
            weight = np.sum(np.abs(plane.samples[:, :, bins]) ** 2, axis=(1, 2))
            mean_q.append(np.sum((q * weight)[crossed]) / np.sum(weight[crossed]))
    return plane.grid.omega[bins], np.array(trace), np.array(mean_q)


class _Collected(logging.Handler):
    """Keep the warnings solprop logs, such as the mask-share warning."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.records = []

    def emit(self, record):
        self.records.append(record.getMessage())


delays = np.linspace(-150e-15, 150e-15, 61)
lengths = (50e-6, 25e-6)
logged = _Collected()
logging.getLogger("solprop").addHandler(logged)
started = time.perf_counter()
traces, directions = {}, {}
with warnings.catch_warnings(record=True) as raised:
    warnings.simplefilter("always")
    for length in lengths:
        omega, traces[length], directions[length] = scan(build(length), delays)
elapsed = time.perf_counter() - started
logging.getLogger("solprop").removeHandler(logged)
print(f"{elapsed:.0f} s for {len(lengths) * len(delays)} runs")
print(f"warnings logged by solprop: {len(logged.records)}; raised: {len(raised)}")
for message in [*logged.records, *(str(item.message) for item in raised)]:
    print(f"  {message}")
for length, trace in traces.items():
    share = trace.sum(axis=1).max() / (2 * energy)
    print(f"{length * 1e6:.0f} um: crossed harmonic at most {share:.1e} of the input")

# %%
# So little is converted that the beams are not depleted, which the ideal trace assumes.
#
# One delay, looked at closely
# ----------------------------
# At a delay of 40 fs, first the order of the pulses. The trace cannot give it, but the
# two beams at the exit can: the slope of the spectral phase is the arrival time.
thick = build(lengths[0])
shown = 40e-15
thick_output = thick.with_input(beams(shown)).run(progress="none")
plane = leave(thick_output)
q, bins = physical_q(plane), harmonic_bins(plane)
fundamental = np.abs(plane.grid.omega - omega_0) < 0.2 * omega_0


def arrival(columns):
    """Return the mean arrival time, s, of the fundamental in the chosen columns."""
    spectrum = plane.samples[columns, 1][:, fundamental]  # E_y
    step = np.sum(spectrum[:, 1:] * np.conj(spectrum[:, :-1]), axis=0)
    slope = np.angle(step) / np.diff(plane.grid.omega[fundamental])
    return np.sum(slope * np.abs(step)) / np.sum(np.abs(step))


print(
    f"beam 1 (towards +x) arrives at {arrival(q > 0) * 1e15:.2f} fs, "
    f"beam 2 at {arrival(q < 0) * 1e15:.2f} fs"
)

# %%
# Then the slit. On the bench a slit some way behind the crystal picks out the crossed
# harmonic. Here it stands 20 mm away, where the beams are 0.7 mm to either side. The
# crystal's line is too narrow for that, so a gap of zero length first puts the field on
# a wider line of the same spacing. The slit is 0.7 mm wide, centred on the axis, and
# passes what the chosen columns hold.
distance = 20e-3
wider = FreeSpace(0.0, air, output=LineGrid(1.6e-3, 1024))
slit = Aperture(0.0, model_error=2e-2, shape="slit", extent=0.7e-3)
behind, _ = transport(plane, [wider, FreeSpace(distance, air), slit])
through_slit = behind.spectral_energy()[bins]
from_columns = column_energy(plane, np.abs(q) < half_way)[bins]
unlike = np.max(np.abs(through_slit - from_columns)) / from_columns.max()
print(
    f"crossed harmonic: {through_slit.sum():.4e} J/m through the slit, "
    f"{from_columns.sum():.4e} J/m in the columns; spectra differ by at most "
    f"{unlike:.1e} of the peak"
)
passed = behind.spectral_energy()[fundamental].sum()
print(f"fundamental through the slit: {passed / (2 * energy):.1e} of the input")

# %%
# And a check of the column spacing: the same delay with half as many columns again. In
# separate runs at this delay, a line twice as wide, a time window half as long again
# and a first step fifty times shorter each left the harmonic's energy the same to
# 1e-11.
finer = leave(build(lengths[0], 384).with_input(beams(shown)).run(progress="none"))
refined = column_energy(finer, np.abs(physical_q(finer)) < half_way)[bins]
print(
    f"256 against 384 columns: at most "
    f"{np.max(np.abs(refined - from_columns)) / from_columns.max():.1e} of the peak"
)

# %%
# Left, the harmonic behind the crystal at this delay, over transverse wavenumber and
# wavelength: the crossed harmonic between the dotted lines, and each beam's own.
#
# Right, the mean direction of the crossed harmonic during the scan. It moves with the
# delay because the pulse is chirped. With a positive chirp the later part of a pulse
# has the higher frequency. At a positive delay beam 1 is ahead, so at any moment
# :math:`\omega_1 > \omega_2` and the harmonic leans towards beam 1. For a Gaussian
# pulse of chirp rate :math:`b`, :math:`\omega_1 - \omega_2 = b\tau` (dashed; the factor
# just below one in the script is the blur explained further on). Unlike the trace, this
# direction changes sign with the chirp. Baltuška *et al.* describe the effect in their
# section X (Fig. 12) and note its use to measure chirp.
blur = waist * math.sin(half_angle) / (math.sqrt(2) * C)  # s, rms
half_width_squared = fwhm**2 / (4 * math.log(2))  # s^2, 1/e half-width of |E|^2
chirp_rate = gdd / (gdd**2 + half_width_squared**2)  # rad/s^2
gate_variance = (gdd**2 + half_width_squared**2) / half_width_squared  # s^2, in delay
predicted_q = (
    chirp_rate * delays * math.sin(half_angle) / C / (1 + blur**2 / gate_variance)
)
nanometres = 2 * math.pi * C / omega * 1e9
order = np.argsort(q)
density = np.sum(np.abs(plane.samples[:, :, bins]) ** 2, axis=1)[order]
figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
image = left.pcolormesh(
    q[order] * 1e-6,
    nanometres,
    10 * np.log10(np.maximum(density.T / density.max(), 1e-12)),
    vmin=-50,
    vmax=0,
    rasterized=True,
)
figure.colorbar(image, ax=left, label="energy density (dB)")
for edge in (-half_way, half_way):
    left.axvline(edge * 1e-6, color="w", ls=":")
left.set(
    xlabel="transverse wavenumber q (rad/µm)",
    ylabel="wavelength (nm)",
    xlim=(-0.75, 0.75),
    ylim=(370, 435),
    title=f"harmonic at a delay of {shown * 1e15:.0f} fs",
)
right.plot(delays * 1e15, directions[lengths[0]] * 1e-6, "C0o", ms=3, label="run")
right.plot(delays * 1e15, predicted_q * 1e-6, "k--", lw=1, label="from the chirp rate")
right.set(
    xlabel="delay (fs)", ylabel="mean q (rad/µm)", title="crossed harmonic's direction"
)
right.legend(fontsize="small")
figure.tight_layout()

# %%
# The ideal trace
# ---------------
# The definition above, from the chirped Gaussian's closed form, at the same delays and
# frequencies. With it, two predictions of what the experiment does to it.
#
# *The blur.* At the position :math:`x` the two tilted pulse fronts are apart by a
# further :math:`2x\sin\theta/c`. The crossed harmonic's energy is distributed over
# :math:`x` as the product of the two beams' intensities, :math:`\exp(-4x^2/w^2)`, so
# the delay is spread by a Gaussian of rms width
#
# .. math:: \sigma = \frac{w\sin\theta}{\sqrt 2\,c} ,
#
# with :math:`\theta` the *half* angle and :math:`w` the :math:`1/e^2` *radius*.
# Baltuška *et al.* give the effect on the measured pulse duration as :math:`\delta t =
# \alpha_0 d_f/c`, added in quadrature (their Eqs. (28) and (29)), with :math:`\alpha_0`
# also the half angle. That is the same blur when :math:`d_f` is, as in their Eq. (27),
# the full width at half maximum of the beam's intensity, :math:`\sqrt{2\ln 2}\,w`. Taft
# *et al.* use the full angle, and their Eq. (9) is larger by :math:`\sqrt 2` for the
# same diameter: their Eq. (7) weights :math:`x` with one power of
# :math:`\exp(-4\ln2\,x^2/d^2)`, which makes :math:`d` the width of the harmonic's
# profile, not of the beams'.
#
# *The filter.* The crystal weights each harmonic frequency by
# :math:`\Omega^2\,\mathrm{sinc}^2(\Delta k L/2)`, with :math:`\Delta k` that of two
# equal photons :math:`\Omega/2`. The filter of Baltuška *et al.*, their Eq. (33), has
# :math:`\Omega^3` and the dispersion of :math:`\chi^{(2)}`: their beams' waist changes
# with colour, which gives the extra :math:`\Omega`, while here all colours have one
# waist and the tensor is constant.
envelope_t = np.linspace(-400e-15, 400e-15, 1601)


def envelope(t):
    """Return the chirped pulse's complex envelope (optics convention), unscaled."""
    return np.exp(-(t**2) / (2 * (half_width_squared - 1j * gdd)))


transform = np.exp(1j * np.outer(omega - 2 * omega_0, envelope_t))


def ideal_trace(at_delays):
    """Return the ideal trace, shape (delays, frequencies), unscaled."""
    return np.array(
        [
            np.abs(
                transform
                @ (envelope(envelope_t + delay / 2) * envelope(envelope_t - delay / 2))
            )
            ** 2
            for delay in at_delays
        ]
    )


nodes, node_weights = np.polynomial.hermite.hermgauss(7)
ideal = ideal_trace(delays)
blurred = sum(
    weight * ideal_trace(delays + math.sqrt(2) * blur * node)
    for node, weight in zip(nodes, node_weights / math.sqrt(math.pi), strict=True)
)


def crystal_filter(length):
    """Return the crystal's weight at each harmonic frequency, unscaled."""
    phase = mismatch(omega, cut) * length / 2
    return omega**2 * np.sinc(phase / math.pi) ** 2


# %%
# The two traces, each divided by its own peak, and their difference.
measured = traces[lengths[0]]
panels = {
    "crystal runs, 50 µm": measured / measured.max(),
    "ideal": ideal / ideal.max(),
}
figure, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, layout="constrained")
for axis, (title, values) in zip(axes, panels.items(), strict=False):
    image = axis.pcolormesh(
        delays * 1e15, nanometres, values.T, vmin=0, vmax=1, rasterized=True
    )
    axis.set(title=title, xlabel="delay (fs)")
figure.colorbar(image, ax=axes[:2])
difference = np.subtract(*panels.values())
bound = np.abs(difference).max()
image = axes[2].pcolormesh(
    delays * 1e15,
    nanometres,
    difference.T,
    cmap="RdBu_r",
    vmin=-bound,
    vmax=bound,
    rasterized=True,
)
axes[2].set(title="runs minus ideal", xlabel="delay (fs)")
figure.colorbar(image, ax=axes[2])
_ = axes[0].set(ylabel="wavelength (nm)", ylim=(380, 422))

# %%
# The FROG error is the rms difference of two traces over all their points, both with a
# peak of one and the first scaled to fit best. Its size depends on how much empty
# surround the trace has, so compare only values on the same grid of points. Taken with
# the ideal trace it shows both effects. Taken with the ideal trace blurred and filtered
# as above, little is left.


def frog_error(reference, trace):
    """Return the rms difference after the best scaling of the reference."""
    first, second = reference / reference.max(), trace / trace.max()
    scale = np.sum(first * second) / np.sum(first**2)
    return math.sqrt(np.mean((scale * first - second) ** 2))


for length, trace in traces.items():
    explained = blurred * crystal_filter(length)
    print(
        f"{length * 1e6:.0f} um: FROG error {frog_error(ideal, trace):.5f} against the "
        f"ideal trace, {frog_error(explained, trace):.5f} with blur and filter; "
        f"asymmetry in delay {np.abs(trace - trace[::-1]).max() / trace.max():.1e}"
    )
print(f"grid of points: {len(delays)} delays, {len(omega)} frequencies")

# %%
# The symmetry in the delay is a check of the runs, not built into them. It is not
# exact: the two sides differ by 1.4e-3 of the peak with the thicker crystal and 5e-4
# with the thinner. The optic axis leans to one side, so the phase matching and the
# coupling of the crossed harmonic change a little with its direction, which moves with
# the delay.
#
# The marginals
# -------------
# Each cause on its own axis, as rms widths. On the delay marginal the blur adds to the
# ideal width in quadrature, before the scan's finite range cuts the wings. The
# dispersion of BBO, over half the crystal on average, adds a last tenth of a
# femtosecond or less through the chirp. On the frequency marginal the crystal's filter
# gives the width, and the thinner crystal comes closer to the ideal.


def rms_width(axis, marginal):
    """Return the rms width of a marginal about its mean."""
    mean = np.sum(axis * marginal) / np.sum(marginal)
    return math.sqrt(np.sum((axis - mean) ** 2 * marginal) / np.sum(marginal))


def expected_width(chirp):
    """Return the blurred delay marginal's rms width over the scan, s; chirp in s^2."""
    variance = (chirp**2 + half_width_squared**2) / half_width_squared + blur**2
    return rms_width(delays, np.exp(-(delays**2) / (2 * variance)))


step = 1e-3 * omega_0
second_difference = np.diff(ordinary_k(omega_0 + step * np.array([-1, 0, 1])), 2)
dispersion = float(second_difference[0]) / step**2  # s^2/m, at 800 nm
ideal_delay = rms_width(delays, ideal.sum(axis=1))
ideal_frequency = rms_width(omega, ideal.sum(axis=0))
print(
    f"delay marginal: ideal {ideal_delay * 1e15:.2f} fs, blur {blur * 1e15:.2f} fs, "
    f"together {expected_width(gdd) * 1e15:.2f} fs"
)
for length, trace in traces.items():
    width = rms_width(delays, trace.sum(axis=1))
    expected = expected_width(gdd + dispersion * length / 2)
    print(
        f"  {length * 1e6:.0f} um crystal: {width * 1e15:.2f} fs, "
        f"expected with its dispersion {expected * 1e15:.2f} fs"
    )
print(f"frequency marginal: ideal {ideal_frequency * 1e-12:.2f} rad/ps")
for length, trace in traces.items():
    width = rms_width(omega, trace.sum(axis=0))
    filtered = rms_width(omega, ideal.sum(axis=0) * crystal_filter(length))
    print(
        f"  {length * 1e6:.0f} um crystal: {width * 1e-12:.2f} rad/ps, "
        f"expected from the filter {filtered * 1e-12:.2f} rad/ps"
    )

# %%
# Above, the marginals, each with a peak of one. Below, what separates them from the
# ideal ones: the runs (solid) and the prediction from blur and filter (dashed). In
# delay the two crystals nearly agree, since the blur belongs to the beams; they lie a
# little above the prediction, which leaves out the crystal's dispersion. In frequency
# the thicker crystal departs more. The thinner one shows mostly the factor
# :math:`\Omega^2`, which moves the spectrum to the blue and is there in any crystal.


def unit_peak(marginal):
    """Return a marginal divided by its peak."""
    return marginal / marginal.max()


figure, axes = plt.subplots(
    2, 2, figsize=(10, 5.4), sharex="col", height_ratios=(3, 2), layout="constrained"
)
for column, (coordinate, along) in enumerate(((delays * 1e15, 1), (nanometres, 0))):
    above, below = axes[:, column]
    reference = unit_peak(ideal.sum(axis=along))
    above.plot(coordinate, reference, "k:", label="ideal")
    for (length, trace), colour in zip(traces.items(), ("C0", "C1"), strict=True):
        marginal = unit_peak(trace.sum(axis=along))
        predicted = unit_peak((blurred * crystal_filter(length)).sum(axis=along))
        above.plot(coordinate, marginal, colour, label=f"{length * 1e6:.0f} µm crystal")
        below.plot(coordinate, marginal - reference, colour)
        below.plot(coordinate, predicted - reference, "k--", lw=1)
    above.legend(fontsize="small")
axes[0, 0].set(ylabel="marginal (norm.)", title="delay marginal")
axes[0, 1].set(title="frequency marginal")
axes[1, 0].set(xlabel="delay (fs)", ylabel="minus ideal")
_ = axes[1, 1].set(xlabel="wavelength (nm)", xlim=(380, 422))

# %%
# Runtime
# -------
backend = thick_output.metadata.backend.name
print(f"{elapsed:.0f} s for both scans; backend {backend}")

# %%
# Related reading
# ---------------
# :doc:`/guide/free-space/faces-and-plates` explains launching from outside and the exit
# face; :doc:`/guide/free-space/crystals` the thresholds, none of which has a default;
# :doc:`/guide/workflows/coupling` the slit and the gaps. The
# :doc:`noncollinear amplifier </auto_examples/crystals/plot_00_noncollinear_opa>`
# crosses two beams of different colours.
