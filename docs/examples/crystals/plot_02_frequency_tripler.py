# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""
A frequency tripler: two crystals with plates between them
==========================================================

A 30 fs pulse at 800 nm is tripled to 266 nm in line, by a crystal, some plates and a
second crystal. This is the plainest chain of stages
(:doc:`/guide/free-space/crystals`, :doc:`/guide/workflows/coupling`):

.. code-block:: python

    doubled, _ = crystal_exit(first.run(), face)  # the field behind the first crystal
    arriving, _ = transport(doubled, [delay_plate, *waveplate])
    second = Simulation.from_crystal(
        replace(arriving.grid, length=75e-6),  # the second crystal's own length
        space, medium, orientation, CrystalLaunch.plane(arriving), entrance=face, ...
    )

1. **Doubling crystal**, 200 µm of BBO, type I: 800 + 800 → 400 nm. The 400 nm light
   leaves polarised at right angles to the 800 nm light, and behind it.
2. **Delay plate**, a crystal that holds back the 800 nm light more than the 400 nm.
3. **Waveplate**, half a wave at 800 nm and a full wave at 400 nm. It turns the 800 nm
   polarisation onto the 400 nm one.
4. **Tripling crystal**, 50 or 75 µm of BBO, type I: 800 + 400 → 266 nm.

The crystals and the pulse are those of Höppner *et al.*, New J. Phys. 17, 053020
(2015), `doi:10.1088/1367-2630/17/5/053020
<https://doi.org/10.1088/1367-2630/17/5/053020>`_, section 4 and Fig. 8(b).

**What to look for.** Without the delay plate the two colours miss each other in the
second crystal, and there is almost no 266 nm light. The best thickness follows from the
group indices alone.

**What is ours, not the paper's.** The paper gives no beam size and no plate
thicknesses. The beam radius here is chosen to give about the measured 400 nm energy.
The paper's delay plate is calcite or the alpha phase of BBO, for which optmat
recommends no index model. Here it is the beta phase, the one that doubles light.
Zhou *et al.*, Laser Phys. Lett. 11, 025402 (2014), `doi:10.1088/1612-2011/11/2/025402
<https://doi.org/10.1088/1612-2011/11/2/025402>`_, used a plate of it here too, cut at
29.2° like their doubling crystal. The 90° cut is ours.

The plates are linear, and the crystals have no Kerr term and no two-photon absorption
(estimated at the end). The thresholds, tolerances and warning levels are illustrative
values for this example, not recommendations.
"""

# %%
# The materials
# -------------
# The indices are optmat's: BBO from Tamošauskas *et al.*
# (`doi:10.1364/OME.8.001410 <https://doi.org/10.1364/OME.8.001410>`_), MgF₂ from Dodge
# (`doi:10.1364/AO.23.001980 <https://doi.org/10.1364/AO.23.001980>`_).
#
# BBO's tensor is the one measured by Shoji *et al.*, J. Opt. Soc. Am. B 16, 620 (1999),
# `doi:10.1364/JOSAB.16.000620 <https://doi.org/10.1364/JOSAB.16.000620>`_. Each crystal
# takes the :math:`d_{22}` measured nearest its own wavelengths: 2.3 pm/V (852 → 426 nm)
# and 2.6 pm/V (532 → 266 nm). The small coefficients were measured at 1064 nm. The
# route needs a symmetric tensor, so :math:`d_{15}` (0.03 pm/V) is set equal to
# :math:`d_{31}` (0.04 pm/V). The signs of :math:`d_{31}` and :math:`d_{22}` are
# opposite (Bache *et al.*, Opt. Mater. Express 3, 357 (2013),
# `doi:10.1364/OME.3.000357 <https://doi.org/10.1364/OME.3.000357>`_, Appendix C).

import math
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from optmat.solid.models.registry import default_model

from solprop.constants import C
from solprop.coupling import Attenuator, LinearPlate, transport
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
    Face,
    crystal_phase_matching,
)
from solprop.driver import Simulation, SimulationSettings
from solprop.fourier import spectrum_to_internal
from solprop.grid import FieldGrid, FreeGrid
from solprop.physdata.glasses import OptmatGlass, magnesium_fluoride
from solprop.processing.crystal_exit import crystal_exit
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController

air = SpatialMedium("Air", pressure=1.0)
bbo_o, bbo_e = (OptmatGlass.from_model(default_model("BBO", axis=a)) for a in "oe")
mgf2_o, mgf2_e = (magnesium_fluoride(axis=a) for a in "oe")


def uniaxial(ordinary, extraordinary, d, source):
    """Return a uniaxial crystal with the contracted tensor d, m/V."""
    return CrystalMedium.uniaxial(
        ordinary=ordinary,
        extraordinary=extraordinary,
        chi2=d,
        form="d",
        source=source,
        symmetry_tolerance=1e-15,
    )


def bbo(d22):
    """Return BBO with a given d22, m/V."""
    d31, d33 = -0.04e-12, 0.04e-12
    d = np.zeros((3, 6))  # rows x, y, z; columns xx, yy, zz, yz, xz, xy
    d[1, 1], d[1, 0], d[0, 5] = d22, -d22, -d22
    d[2, 0] = d[2, 1] = d[0, 4] = d[1, 3] = d31  # d15 = d24 set equal to d31
    d[2, 2] = d33
    source = "Shoji et al. 1999, doi:10.1364/JOSAB.16.000620, with d15 = d31"
    return uniaxial(bbo_o, bbo_e, d, source)


doubler, tripler = bbo(2.3e-12), bbo(2.6e-12)
mgf2 = uniaxial(mgf2_o, mgf2_e, np.zeros((3, 6)), "none: centre of inversion")

# %%
# The two crystals
# ----------------
# Each crystal is cut at the polar angle :math:`\theta` that phase-matches it. The
# azimuth is :math:`\phi = -90°`: with
# :math:`d_\text{eff} = d_{31}\sin\theta - d_{22}\cos\theta\sin3\phi` (without walk-off)
# it uses all of :math:`d_{22}`, and the small :math:`d_{31}` part adds to it. At
# :math:`+90°` that part subtracts.
#
# The beam is round, and the second crystal is turned by 90° about it, so the grid is
# Cartesian. The beam is wide and smooth: 24 points across six radii are enough.

omega_800 = 2 * math.pi * C / 800e-9
omega_400 = 2 * omega_800
doubling_length, tripling_length = 200e-6, 75e-6
phi = -math.pi / 2


def phase_match(medium, omega_pair, length):
    """Return the o + o -> e match: its angle theta and the three group delays."""
    (match,) = crystal_phase_matching(
        medium,
        omega_pair=omega_pair,
        branches=("ordinary", "ordinary", "extraordinary"),
        interval=(0.3, 1.0),
        phi=phi,
        length=length,
        tangential_fraction=0.1,  # illustrative
        n_scan=32,
    )
    return match


doubling = phase_match(doubler, (omega_800, omega_800), doubling_length)
tripling = phase_match(tripler, (omega_800, omega_400), tripling_length)
print(f"cuts: doubling theta {math.degrees(doubling.theta):.2f} deg, ", end="")
print(f"tripling theta {math.degrees(tripling.theta):.2f} deg")

energy, radius = 852e-6, 4.6e-3  # J in the air in front, m (1/e^2 of the intensity)
grid = FieldGrid.from_limits(doubling_length, 800e-9, (240e-9, 960e-9), 500e-15)
space = FreeGrid(3 * radius, 24, 3 * radius, 24)
thresholds = CrystalThresholds(  # illustrative values for this example
    cutoff_fraction=1.0,
    separation_margin=1e-3,
    angular_margin=0.02,
    birefringence_tolerance=1e-4,
    n_band_samples=16,
    anchor_tolerance=1e-3,
    sign_bound=0.5,
    product_margin=0.6,
)


def run_crystal(launch, medium, orientation, *, grid, space, face, rtol):
    """Run a crystal as long as its grid; return the plane behind it."""
    simulation = Simulation.from_crystal(
        grid,
        space,
        medium,
        orientation,
        launch,
        entrance=Face(air, face),
        frame=CrystalFrame.branch("ordinary", wavelength=800e-9),
        thresholds=thresholds,
        settings=SimulationSettings(
            controller=PIController(rtol=rtol, atol=0.0),
            save_planes=[0.0, grid.length],
            dz_init=grid.length / 50,
        ),
        mask_warning=1e-3,  # illustrative
        launch_budget=1e-6,
    )
    result = simulation.run(progress="none")
    return crystal_exit(result, Face(air, face))[0]


def double(*, grid=grid, space=space, face="reflectionless", rtol=1e-5):
    """Double the 800 nm pulse, polarised along y, the crystal's ordinary axis."""
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=energy)
    beam = CrystalLaunch.external(
        SpatialPulse(pulse, radius), angle=(0.0, 0.0), polarisation="s"
    )
    cut = CrystalOrientation.from_wave_normal(doubling.theta, phi)
    return run_crystal(beam, doubler, cut, grid=grid, space=space, face=face, rtol=rtol)


# %%
# The second crystal starts from the plane that ``transport`` returns. Two points are
# easy to miss, and neither gives an error. The plane's grid carries the *first*
# crystal's length, so the new one is stated with ``replace``. And behind the waveplate
# both colours lie along :math:`x`, which must now be the ordinary axis: ``psi=pi/2``
# turns the crystal about the beam.


def triple(plane, *, length=tripling_length, face="reflectionless", rtol=1e-5):
    """Mix the 800 and 400 nm light of a plane, both polarised along x."""
    return run_crystal(
        CrystalLaunch.plane(plane),
        tripler,
        CrystalOrientation.from_wave_normal(tripling.theta, phi, psi=math.pi / 2),
        grid=replace(plane.grid, length=length),
        space=plane.basis.space,
        face=face,
        rtol=rtol,
    )


# %%
# The plates
# ----------
# The **delay plate** is BBO with its optic axis in the face, along the 400 nm
# polarisation. That light is then extraordinary, and faster than the ordinary 800 nm
# light. Turned by 90° the plate would add to the delay instead. At this cut it is not
# phase-matched for doubling, and ``LinearPlate`` leaves doubling out.
#
# The **waveplate** is two MgF₂ plates with crossed axes at 45° to the light, 0.5 mm and
# 0.5 mm + 33.25 µm: a compound zero-order plate. The retardances cancel but for the
# 33.25 µm. Half a wave turns the polarisation by 90°; a full wave leaves it alone.

waveplate_thin, waveplate_step = 0.5e-3, 33.25e-6  # m


def plate(medium, thickness, psi, reference, face):
    """Return a plate with its optic axis in the face, at psi from the x axis."""
    return LinearPlate(
        medium,
        thickness,
        outside=air,
        face=face,
        orientation=CrystalOrientation.from_wave_normal(math.pi / 2, 0.0, psi),
        reference=reference,  # whose delay is removed: it keeps its place in time
    )


def delay_plate(thickness, face="reflectionless"):
    """Return the delay plate; the 800 nm light, along y, keeps its place."""
    return plate(doubler, thickness, 0.0, "y", face)


def waveplate(face="reflectionless"):
    """Return the waveplate; the same half of the 800 nm light keeps its place."""
    thick = waveplate_thin + waveplate_step
    return [
        plate(mgf2, thick, math.pi / 4, "slow", face),
        plate(mgf2, waveplate_thin, -math.pi / 4, "fast", face),
    ]


for omega in (omega_800, omega_400):
    birefringence = np.real(mgf2_e.index(omega) - mgf2_o.index(omega))
    waves = birefringence * waveplate_step * omega / (2 * math.pi * C)
    print(f"retardance at {2e9 * math.pi * C / omega:.0f} nm: {waves:.3f} waves")

# %%
# The chain
# ---------
# Everything above was preparation. The chain is one call for each stage. The delay
# plate is 0.65 mm thick; the next section says why.
#
# The ``Attenuator`` is a numerical convenience, not a part of the set-up. The first
# crystal also makes 1.5 nJ of 266 nm light. The delay plate would carry it out of the
# time window, and it would come back in at the other end (solprop warns of this).
# Taking it out leaves the result unchanged.

no_266 = Attenuator(lambda omega: np.where(omega < 2 * math.pi * C / 320e-9, 1.0, 0.0))

doubled = double()
doubled, _ = transport(doubled, [no_266])
arriving, _ = transport(doubled, [delay_plate(0.65e-3), *waveplate()])
tripled = triple(arriving)

# %%
# Three readers for what follows: the energy of one colour, its power in time along
# :math:`x` and :math:`y`, and its mean arrival time. A plane's samples are spectra in
# the optics convention; ``spectrum_to_internal`` gives NumPy's, so that later times are
# later arrivals.

BANDS = {"800 nm": (600e-9, 1.0), "400 nm": (320e-9, 600e-9), "266 nm": (0, 320e-9)}


def colour(plane, name):
    """Return which bins of a plane belong to a colour."""
    omega = plane.grid.omega
    wavelength = 2 * math.pi * C / np.where(omega > 0, omega, np.inf)
    low, high = BANDS[name]
    return (wavelength > low) & (wavelength <= high)


def energy_of(plane, name):
    """Return the energy of one colour, J."""
    return float(np.sum(plane.spectral_energy()[colour(plane, name)]))


def power(plane, name):
    """Return the power of one colour along x and y at the times of the grid, W."""
    n_t = plane.grid.n_t
    spectrum = np.zeros((*plane.samples.shape[:2], n_t), dtype=complex)
    bins = np.flatnonzero(colour(plane, name))
    internal = spectrum_to_internal(plane.samples, kind="field")
    spectrum[..., bins] = internal[..., bins]  # positive frequencies: the envelope
    shape = np.sum(np.abs(np.fft.ifft(spectrum)) ** 2, axis=0)
    return shape * energy_of(plane, name) / (shape.sum() * plane.grid.dt)


def delay_of_400(plane):
    """Return how late the 400 nm light is behind the 800 nm light, s."""
    late_400, late_800 = (
        np.average(plane.grid.t, weights=power(plane, name).sum(axis=0))
        for name in ("400 nm", "800 nm")
    )
    return late_400 - late_800


for place, plane in (("first", doubled), ("second", tripled)):
    values = (f"{energy_of(plane, n) * 1e6:.1f} uJ at {n}" for n in BANDS)
    print(f"behind the {place} crystal: {', '.join(values)}")

# %%
# How thick is the delay plate?
# -----------------------------
# In each crystal the shorter wavelength is the slower one. The best delay puts the two
# colours together in the *middle* of the tripling crystal. The 400 nm light is made all
# along the first crystal, so on average it is late by half that crystal's delay. The
# waveplate delays it further. The delay plate must undo this, and half the tripling
# crystal's delay besides.
#
# The chain has no air gaps. In a real set-up air delays the 400 nm light too, by the
# amount printed, and the plate must be thicker.


def group_delay(medium, omega, step=1e-5):
    """Return dk / domega of an index model, s/m."""
    at = omega * np.array([1 - step, 1 + step])
    return float(np.diff(np.real(medium.index(at)) * at)[0]) / (2 * step * omega * C)


in_doubler = doubling.group_delay[2] - doubling.group_delay[0]  # 400 behind 800 nm
in_tripler = tripling.group_delay[1] - tripling.group_delay[0]
in_plate = group_delay(bbo_e, omega_400) - group_delay(bbo_o, omega_800)
in_air = group_delay(air, omega_400) - group_delay(air, omega_800)
in_waveplate = (waveplate_thin + waveplate_step / 2) * sum(
    group_delay(glass, omega_400) - group_delay(glass, omega_800)
    for glass in (mgf2_o, mgf2_e)
)
ideal_delay = -in_tripler * tripling_length / 2
estimate = (in_doubler * doubling_length / 2 + in_waveplate - ideal_delay) / -in_plate
print(
    f"400 nm behind 800 nm: doubling crystal {in_doubler * 1e12:.0f} fs/mm, "
    f"tripling crystal {in_tripler * 1e12:.0f} fs/mm,\n"
    f"  delay plate {in_plate * 1e12:.0f} fs/mm, "
    f"waveplate {in_waveplate * 1e15:.0f} fs, air {in_air * 1e15:.0f} fs/m"
)
print(f"estimated best delay plate: {estimate * 1e3:.2f} mm")

# %%
# The doubling crystal is not run again: its exit plane serves every thickness.

thicknesses = np.array([0.0, 0.35, 0.45, 0.55, 0.60, 0.65, 0.70, 0.80, 0.95]) * 1e-3
planes, energies = {}, []
for thickness in thicknesses:
    delay = [delay_plate(thickness)] if thickness > 0 else []
    planes[thickness], _ = transport(doubled, [*delay, *waveplate()])
    energies.append(energy_of(triple(planes[thickness]), "266 nm"))
    print(
        f"plate {thickness * 1e3:.2f} mm: 400 nm after 800 nm by "
        f"{delay_of_400(planes[thickness]) * 1e15:6.1f} fs, "
        f"266 nm {energies[-1] * 1e6:6.2f} uJ"
    )
best = thicknesses[np.argmax(energies)]

# %%
# Left, the 266 nm energy against the delay in front of the second crystal. A negative
# delay means that the 400 nm light comes first. The dashed line is the estimate.
#
# Right, the two colours in front of the second crystal. Without the plate the 400 nm
# light arrives far behind and the pulses do not overlap. With the best plate it arrives
# just ahead.

femtoseconds = grid.t * 1e15
delays = [delay_of_400(plane) * 1e15 for plane in planes.values()]
figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
left.plot(delays, np.array(energies) * 1e6, "C4o-")
left.axvline(ideal_delay * 1e15, color="k", ls="--", lw=1, label="estimate")
left.set(xlabel="400 nm behind 800 nm (fs)", ylabel="266 nm energy (µJ)")
left.legend(fontsize="small")
for thickness, style, name in ((0.0, "--", "no plate"), (best, "-", "best plate")):
    for band, shade in (("800 nm", "C3"), ("400 nm", "C0")):
        shape = power(planes[thickness], band).sum(axis=0)
        right.plot(femtoseconds, shape / 1e9, shade, ls=style, label=f"{band}, {name}")
right.set(
    xlabel="time (fs), later to the right",
    ylabel="power at the second crystal (GW)",
    xlim=(-80, 180),
)
right.legend(fontsize="small")
figure.tight_layout()

# %%
# What the waveplate does
# -----------------------
# It turns the 800 nm light from :math:`y` to :math:`x`, the ordinary axis of the second
# crystal, and leaves the 400 nm light where it was. To see what that is worth, it is
# taken out, and the delay plate made thinner so that the colours still meet. The 800 nm
# light is then extraordinary in the second crystal, and nothing is phase-matched.

for name in ("800 nm", "400 nm"):
    before, after = (
        power(plane, name)[0].sum() / power(plane, name).sum()
        for plane in (doubled, arriving)
    )
    print(f"{name}, share along x: {before:.4f} before the plates, {after:.4f} after")
unturned, _ = transport(doubled, [delay_plate(best - in_waveplate / -in_plate)])
print(
    f"no waveplate, 400 nm after 800 nm by {delay_of_400(unturned) * 1e15:.1f} fs: "
    f"266 nm {energy_of(triple(unturned), '266 nm') * 1e6:.3f} uJ"
)

# %%
# The 266 nm pulse
# ----------------
# The 266 nm light falls behind both colours that make it, so a longer crystal gives
# more energy and a longer pulse. The estimate takes this alone: Gaussian 800 and 400 nm
# pulses, with the durations and the delay they have in front of the second crystal,
# slip past the 266 nm light, which adds up their product along the crystal.


def width(x, y):
    """Return the full width at half maximum of a single peak."""
    above = np.flatnonzero(y >= y.max() / 2)
    ends = (above[0] - 1, above[0]), (above[-1] + 1, above[-1])
    start, stop = (np.interp(y.max() / 2, y[list(e)], x[list(e)]) for e in ends)
    return abs(stop - start)


def estimated_width(plane, length):
    """Return the 266 nm duration that the group delays alone would give, s."""
    fine = np.linspace(-200e-15, 200e-15, 4001)
    exponent = np.zeros((201, fine.size))
    ahead = np.linspace(0.0, length, 201)[:, None]  # the crystal still to come
    for name, late, delay in (
        ("800 nm", 0.0, tripling.group_delay[0]),
        ("400 nm", delay_of_400(plane), tripling.group_delay[1]),
    ):
        duration = width(plane.grid.t, power(plane, name).sum(axis=0))
        slip = (tripling.group_delay[2] - delay) * ahead
        exponent += 2 * math.log(2) * ((fine - late + slip) / duration) ** 2
    return width(fine, np.exp(-exponent).sum(axis=0) ** 2)


bins = colour(tripled, "266 nm") & (grid.omega < 2 * math.pi * C / 250e-9)
nanometres = 2 * math.pi * C / grid.omega[bins] * 1e9
figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
for length, plane, shade in (
    (75e-6, tripled, "C4"),
    (50e-6, triple(arriving, length=50e-6), "C2"),
):
    shape = power(plane, "266 nm").sum(axis=0)
    # Energy per bin of omega; times omega^2 for energy per unit wavelength.
    density = plane.spectral_energy()[bins] * grid.omega[bins] ** 2
    name = f"{length * 1e6:.0f} µm"
    left.plot(femtoseconds, shape / 1e9, shade, label=name)
    right.plot(nanometres, density / density.max(), shade, label=name)
    made = energy_of(plane, "266 nm")
    print(
        f"{length * 1e6:.0f} um: {made * 1e6:.1f} uJ ({made / energy:.2%}, "
        f"no Kerr effect or two-photon absorption), "
        f"{width(grid.t, shape) * 1e15:.1f} fs "
        f"(estimate {estimated_width(arriving, length) * 1e15:.1f} fs), "
        f"{width(nanometres, density):.2f} nm wide"
    )
left.set(xlabel="time (fs), later to the right", ylabel="power (GW)", xlim=(-50, 120))
right.set(xlabel="wavelength (nm)", ylabel="energy per nm (norm.)", xlim=(258, 275))
left.legend(fontsize="small")
right.legend(fontsize="small")
figure.tight_layout()

# %%
# Bare faces
# ----------
# So far every face had an ideal coating (``"reflectionless"``). With bare faces
# (``"fresnel"``) each one reflects :math:`(n-1)^2/(n+1)^2` of the light: 4.9
# to 6.6 % at the six BBO faces and 2.5 to 2.7 % at the four of MgF₂. ``transport``
# returns an account of the plates; what it was given is what left the first crystal.

face = "fresnel"
bare, _ = transport(double(face=face), [no_266])
bare, account = transport(bare, [delay_plate(best, face), *waveplate(face)])
given, passed = np.sum(account.energy_in), np.sum(account.energy_out)
bare = triple(bare, face=face)
print(f"total energy: {energy * 1e6:.2f} uJ in front of the first crystal,")
print(f"  {given * 1e6:.2f} uJ behind it, {passed * 1e6:.2f} uJ behind the plates,")
print(f"  {np.sum(bare.spectral_energy()) * 1e6:.2f} uJ behind the second crystal")
print(
    f"266 nm: {energy_of(bare, '266 nm') * 1e6:.2f} uJ with bare faces, "
    f"{energy_of(tripled, '266 nm') * 1e6:.2f} uJ with ideal coatings"
)

# %%
# Beside the measurement
# ----------------------
# Höppner *et al.* measured 200 µJ at 400 nm, 20 µJ at 266 nm and a 266 nm spectrum
# 3.2 nm wide. The beam radius was chosen to give the measured 400 nm energy, so that
# agreement tests nothing. They name both crystals, 50 and 75 µm, without saying which
# gave the 20 µJ. With ideal coatings the run gives a little more than that from 50 µm
# and twice as much from 75 µm; with bare faces, a little less from 75 µm. These
# energies leave out the Kerr effect and two-photon absorption.
#
# Is the result set by the grid?
# ------------------------------
# The chain again with 32 points on each axis, and then with a longer time window, a
# finer time step and a tolerance ten times tighter.

finer = FreeGrid(3 * radius, 32, 3 * radius, 32)
longer = FieldGrid.from_limits(doubling_length, 800e-9, (225e-9, 1100e-9), 800e-15)
for name, options, rtol in (
    ("in space", {"space": finer}, 1e-5),
    ("in time", {"grid": longer}, 1e-6),
):
    plane, _ = transport(double(**options, rtol=rtol), [no_266])
    plane, _ = transport(plane, [delay_plate(best), *waveplate()])
    made = energy_of(triple(plane, rtol=rtol), "266 nm")
    change = made / energy_of(tripled, "266 nm") - 1
    print(f"finer {name}: 266 nm energy changes by {change:.1e}")

# %%
# What the model leaves out
# -------------------------
# **The Kerr effect.** The input's peak intensity is 80 GW/cm². The phase that the
# 800 nm light would give itself, :math:`2\pi n_2 I L/\lambda`, is then about 0.3 rad
# over the whole chain, 0.2 rad of it in the delay plate. For the 400 nm light it can be
# up to four times as much. :math:`n_2` is 5.1e-20 m²/W for BBO at 800 nm (Bache
# *et al.*, above) and 5.8e-21 m²/W for MgF₂, converted from DeSalvo *et al.*, IEEE J.
# Quantum Electron. 32, 1324 (1996), `doi:10.1109/3.511545
# <https://doi.org/10.1109/3.511545>`_.
#
# **Two-photon absorption.** BBO absorbs pairs of 264 nm photons, extraordinary, with
# 0.47 cm/GW (Isaenko *et al.*, Opt. Commun. 198, 433 (2001),
# `doi:10.1016/S0030-4018(01)01525-5 <https://doi.org/10.1016/S0030-4018(01)01525-5>`_).
# A 266 nm and a 400 nm photon can be absorbed together too, with a coefficient not
# known to us. With the same one, doubled for unlike photons, the 400 nm light at its
# peak of 30 GW/cm² would absorb about 10 % of the 266 nm light in half of the 75 µm
# crystal. That is a size to expect, not a result.

# %%
# Related reading
# ---------------
# :doc:`/guide/free-space/faces-and-plates` explains the faces, the plates with their
# ``reference`` and a shorter chain; :doc:`/guide/free-space/crystals` the crystal runs;
# :doc:`/guide/workflows/coupling` what else ``transport`` can put between two stages.
