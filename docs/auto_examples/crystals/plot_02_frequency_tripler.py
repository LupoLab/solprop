# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""
A frequency tripler: two crystals with plates between them
==========================================================

A 30 fs pulse at 800 nm is tripled to 266 nm in line. This is the plainest chain of
stages: a crystal, some plates and a second crystal
(:doc:`/guide/free-space/crystals`, :doc:`/guide/workflows/coupling`).

1. **Doubling crystal**, 200 µm of BBO, type I: 800 + 800 → 400 nm. The 400 nm light
   leaves polarised at right angles to the 800 nm light, and behind it.
2. **Delay plate**, a crystal that holds back the 800 nm light more than the 400 nm.
3. **Waveplate**, half a wave at 800 nm and a full wave at 400 nm. It turns the 800 nm
   polarisation onto the 400 nm one.
4. **Tripling crystal**, 50 or 75 µm of BBO, type I: 800 + 400 → 266 nm.

The crystals and the pulse are those of Höppner *et al.*, New J. Phys. 17, 053020
(2015), `doi:10.1088/1367-2630/17/5/053020
<https://doi.org/10.1088/1367-2630/17/5/053020>`_, section 4 and Fig. 8(b). They
measured 200 µJ at 400 nm and 20 µJ at 266 nm from 852 µJ.

**What to look for.** The 266 nm energy depends strongly on the delay plate. Without it
the two colours miss each other in the second crystal and there is almost no 266 nm
light. The best thickness follows from the group indices alone.

**What is ours, not the paper's.** The paper gives no beam size and no plate
thicknesses. The beam radius here, 4.6 mm, is chosen so that the first crystal converts
about a quarter, close to the measurement. The paper's delay plate is calcite or the
alpha phase of BBO, for which optmat recommends no index model. Here it is the usual
beta phase, the one that doubles light, cut at 90°. A plate of that BBO in this place is
published too (Zhou *et al.*, Laser Phys. Lett. 11, 025402 (2014),
`doi:10.1088/1612-2011/11/2/025402
<https://doi.org/10.1088/1612-2011/11/2/025402>`_).

**What is left out.** The plates are linear. The crystals have no Kerr term and no
two-photon absorption; both are estimated at the end, and neither is negligible for a
quantitative design. The thresholds, the controller's tolerance and the mask-warning
level are illustrative values for this example, not recommendations.
"""

# %%
# The crystals
# ------------
# The indices are optmat's: BBO from Tamošauskas *et al.*
# (`doi:10.1364/OME.8.001410 <https://doi.org/10.1364/OME.8.001410>`_), MgF₂ from Dodge
# (`doi:10.1364/AO.23.001980 <https://doi.org/10.1364/AO.23.001980>`_).
#
# BBO's tensor is the one measured by Shoji *et al.*, J. Opt. Soc. Am. B 16, 620 (1999),
# `doi:10.1364/JOSAB.16.000620 <https://doi.org/10.1364/JOSAB.16.000620>`_. The large
# coefficient, :math:`d_{22}`, was measured for doubling several wavelengths. Each
# crystal takes the nearest: 2.3 pm/V (852 → 426 nm) for the first and 2.6 pm/V
# (532 → 266 nm) for the second. The small ones were measured at 1064 nm:
# :math:`d_{31}` = 0.04, :math:`d_{15}` = 0.03 and :math:`d_{33}` = 0.04 pm/V. The
# route needs a fully symmetric tensor, so :math:`d_{15}` is set equal to
# :math:`d_{31}`. The paper gives sizes only; :math:`d_{31}` and :math:`d_{22}` have
# opposite signs (Bache *et al.*, Opt. Mater. Express 3, 357 (2013),
# `doi:10.1364/OME.3.000357 <https://doi.org/10.1364/OME.3.000357>`_, Appendix C).

import math
import time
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
    branch_coupling,
    crystal_phase_matching,
    forward_branches,
)
from solprop.driver import Simulation, SimulationSettings
from solprop.fourier import spectrum_to_internal
from solprop.grid import FieldGrid, FreeGrid
from solprop.physdata.glasses import OptmatGlass, magnesium_fluoride
from solprop.processing.crystal_exit import crystal_exit
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController


def bbo(d22):
    """Return BBO with Shoji's tensor and the given d22, m/V."""
    d31, d33 = -0.04e-12, 0.04e-12
    d = np.zeros((3, 6))  # rows x, y, z; columns xx, yy, zz, yz, xz, xy
    d[1, 1], d[1, 0], d[0, 5] = d22, -d22, -d22
    d[2, 0] = d[2, 1] = d[0, 4] = d[1, 3] = d31  # d15 = d24 set equal to d31
    d[2, 2] = d33
    return CrystalMedium.uniaxial(
        ordinary=OptmatGlass.from_model(default_model("BBO", axis="o")),
        extraordinary=OptmatGlass.from_model(default_model("BBO", axis="e")),
        chi2=d,
        form="d",
        source="Shoji et al. 1999, doi:10.1364/JOSAB.16.000620, with d15 = d31",
        symmetry_tolerance=1e-15,
    )


doubler, tripler = bbo(2.3e-12), bbo(2.6e-12)
magnesium_fluoride_plate = CrystalMedium.uniaxial(
    ordinary=magnesium_fluoride(axis="o"),
    extraordinary=magnesium_fluoride(axis="e"),
    chi2=np.zeros((3, 6)),
    form="d",
    source="none: MgF2 has a centre of inversion",
    symmetry_tolerance=1e-15,
)
air = SpatialMedium("Air", pressure=1.0)

# %%
# The cuts
# --------
# Each crystal is cut at the polar angle :math:`\theta` that phase-matches it, type I
# (o + o → e). The azimuth :math:`\phi` sets the strength,
# :math:`d_\text{eff} = d_{31}\sin\theta - d_{22}\cos\theta\sin3\phi` (without
# walk-off). Both :math:`\phi = \pm90°` use all of :math:`d_{22}`. They differ in the
# sign of the small :math:`d_{31}` part, so both are computed and the larger is taken.

omega_800 = 2 * math.pi * C / 800e-9
omega_400 = 2 * omega_800
doubling_length, tripling_length = 200e-6, 75e-6


def cut(medium, omega_pair, length, phi):
    """Return the type I match of a crystal and its coupling, m/V."""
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
    orientation = CrystalOrientation.from_wave_normal(match.theta, phi)
    fields = []
    for omega, axis in ((sum(omega_pair), 0), (omega_pair[0], 1), (omega_pair[1], 1)):
        # Here the ordinary wave is polarised along y and the extraordinary along x.
        at = np.array([omega])
        waves = forward_branches(
            medium.permittivity_lab(at, orientation),
            at,
            np.zeros(1),
            np.zeros(1),
            separation_margin=1e-3,
        ).electric[0]
        fields.append(waves[:, np.argmax(np.abs(waves[axis]))])
    coupling = branch_coupling(
        medium.d_lab(orientation), e_3=fields[0], e_1=fields[1], e_2=fields[2]
    )
    return match, coupling


cuts = {}
for name, medium, pair, length in (
    ("doubling", doubler, (omega_800, omega_800), doubling_length),
    ("tripling", tripler, (omega_800, omega_400), tripling_length),
):
    options = {
        phi: cut(medium, pair, length, phi) for phi in (math.pi / 2, -math.pi / 2)
    }
    phi = max(options, key=lambda angle: abs(options[angle][1]))
    cuts[name] = (options[phi][0], phi)
    print(
        f"{name}: theta {math.degrees(options[phi][0].theta):.2f} deg; coupling "
        + ", ".join(
            f"{c * 1e12:.3f} pm/V at phi {math.degrees(p):.0f} deg"
            for p, (_, c) in options.items()
        )
    )

# %%
# The delays, from the group indices
# ----------------------------------
# In each crystal the shorter wavelength is the slower one. The best delay puts the two
# colours together in the *middle* of the tripling crystal. The 400 nm light is made all
# along the first crystal, so on average it is late by half that crystal's delay. The
# waveplate, about 1 mm of MgF₂, delays it further. The delay plate must undo all this,
# and half the tripling crystal's delay besides.
#
# The delay plate is BBO with its optic axis in the face (:math:`\theta` = 90°), along
# the 400 nm polarisation. That light is then extraordinary, and faster than the
# ordinary 800 nm light. Turned by 90° the plate would add to the delay instead. At this
# cut nothing is phase-matched, so the plate does not double the light, and
# ``LinearPlate`` leaves that out.


def group_delay(glass, omega, step=1e-5):
    """Return dk / domega of an index model, s/m."""
    k = [
        float(np.real(glass.index(np.array(w)))) * w / C
        for w in (omega * (1 - step), omega * (1 + step))
    ]
    return (k[1] - k[0]) / (2 * step * omega)


bbo_o, bbo_e = (OptmatGlass.from_model(default_model("BBO", axis=a)) for a in "oe")
mgf2_o, mgf2_e = (magnesium_fluoride(axis=a) for a in "oe")
waveplate_thin, waveplate_step = 0.5e-3, 33.25e-6  # m
waveplate_total = 2 * waveplate_thin + waveplate_step

match = cuts["doubling"][0]
in_doubler = match.group_delay[2] - match.group_delay[0]  # s/m, 400 nm behind 800 nm
match = cuts["tripling"][0]
in_tripler = match.group_delay[1] - match.group_delay[0]
slip_800 = match.group_delay[2] - match.group_delay[0]  # 266 nm behind 800 nm
slip_400 = match.group_delay[2] - match.group_delay[1]  # 266 nm behind 400 nm
in_plate = group_delay(bbo_e, omega_400) - group_delay(bbo_o, omega_800)
in_waveplate = sum(
    group_delay(glass, omega_400) - group_delay(glass, omega_800)
    for glass in (mgf2_o, mgf2_e)
) * (waveplate_total / 2)

ideal_delay = -in_tripler * tripling_length / 2  # 400 nm after 800 nm, s
estimate = (in_doubler * doubling_length / 2 + in_waveplate - ideal_delay) / -in_plate

print("400 nm behind 800 nm:")
print(f"  doubling crystal {in_doubler * 1e12:.0f} fs/mm")
print(f"  delay plate      {in_plate * 1e12:.0f} fs/mm")
print(f"  waveplate        {in_waveplate * 1e15:.0f} fs in all")
print(f"  tripling crystal {in_tripler * 1e12:.0f} fs/mm")
print(
    f"266 nm in the tripling crystal: {slip_800 * 1e12:.0f} fs/mm behind 800 nm, "
    f"{slip_400 * 1e12:.0f} fs/mm behind 400 nm"
)
print(f"estimated best delay plate: {estimate * 1e3:.2f} mm")

# %%
# The waveplate
# -------------
# Two MgF₂ plates with crossed axes, 0.5 mm and 0.5 mm + 33.25 µm, stand for one
# compound zero-order plate. The delays between the two polarisations cancel but for the
# 33.25 µm. With the axes at 45° to the light, half a wave turns the polarisation by 90°
# and a full wave leaves it alone.

for omega, name in ((omega_800, "800 nm"), (omega_400, "400 nm")):
    at = np.array(omega)
    birefringence = float(np.real(mgf2_e.index(at) - mgf2_o.index(at)))
    waves = birefringence * waveplate_step * omega / (2 * math.pi * C)
    print(f"retardance at {name}: {waves:.3f} waves")


def plate(medium, thickness, psi, reference, face):
    """Return a plate with its optic axis in the face, at psi from the x axis."""
    return LinearPlate(
        medium,
        thickness,
        outside=air,
        face=face,
        orientation=CrystalOrientation.from_wave_normal(math.pi / 2, 0.0, psi),
        reference=reference,
    )


def plates(thickness, *, waveplate=True, face="reflectionless"):
    """Return the delay plate, of a thickness in m, and the waveplate behind it."""
    elements = []
    if thickness > 0:
        # reference="y": the 800 nm light keeps its place in the time window.
        elements.append(plate(doubler, thickness, 0.0, "y", face))
    if waveplate:
        # The half of the 800 nm light that is slow in the first plate is fast in the
        # second. It is the one that keeps its place.
        thick = waveplate_thin + waveplate_step
        elements += [
            plate(magnesium_fluoride_plate, thick, math.pi / 4, "slow", face),
            plate(magnesium_fluoride_plate, waveplate_thin, -math.pi / 4, "fast", face),
        ]
    return elements


# %%
# The two crystal runs
# --------------------
# The beam is round, and the second crystal is turned by 90° about it, so the grid is
# Cartesian. The beam is wide and smooth: 24 points across six radii are enough. The
# time window holds all three colours: 266 nm light falls behind 800 nm by 54 fs in
# 75 µm.
#
# The 852 µJ are given in the air before the first crystal. Its ordinary axis is the
# laboratory :math:`y`, so ``polarisation="s"`` (along :math:`y` for a beam along the
# axis). The 400 nm light leaves along :math:`x`.

energy, radius = 852e-6, 4.6e-3
peak_power = energy * math.sqrt(4 * math.log(2) / math.pi) / 30e-15
peak_intensity = 2 * peak_power / (math.pi * radius**2)
print(f"peak intensity {peak_intensity / 1e13:.0f} GW/cm^2")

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
    """Run one crystal of the grid's length; return its exit plane and accounts."""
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
    output = simulation.run(progress="none")
    leaving, exit_report = crystal_exit(output, Face(air, face))
    (entered,) = simulation.crystal_report().launch_members
    return leaving, entered, exit_report


def double(*, face="reflectionless", grid=grid, space=space, rtol=1e-5):
    """Run the doubling crystal on the 800 nm pulse."""
    match, phi = cuts["doubling"]
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=energy)
    return run_crystal(
        CrystalLaunch.external(
            SpatialPulse(pulse, radius), angle=(0.0, 0.0), polarisation="s"
        ),
        doubler,
        CrystalOrientation.from_wave_normal(match.theta, phi),
        grid=grid,
        space=space,
        face=face,
        rtol=rtol,
    )


# %%
# The second crystal is launched from the plane that ``transport`` returns. Three points
# are easy to miss, and none of them gives an error:
#
# - the plane's grid carries the *first* crystal's length, so the new one is stated with
#   ``replace``;
# - behind the waveplate both colours lie along :math:`x`, which must now be the
#   ordinary axis: ``psi=pi/2`` turns the crystal about the beam;
# - its cut is for 800 + 400 nm, so its angle and its frame are its own.


def triple(plane, *, length=tripling_length, face="reflectionless", rtol=1e-5):
    """Run the tripling crystal on the plane in front of it."""
    match, phi = cuts["tripling"]
    return run_crystal(
        CrystalLaunch.plane(plane),
        tripler,
        CrystalOrientation.from_wave_normal(match.theta, phi, psi=math.pi / 2),
        grid=replace(plane.grid, length=length),
        space=plane.basis.space,
        face=face,
        rtol=rtol,
    )


# %%
# Reading a plane
# ---------------
# Three small readers: the energy of one colour, its power in time along :math:`x` and
# :math:`y`, and its mean arrival time. A plane stores its spectra in the optics
# convention, the conjugate of NumPy's transform; ``spectrum_to_internal`` goes back, so
# that later times are later arrivals.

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


def arrival(plane, name):
    """Return the mean arrival time of one colour in the window, s."""
    shape = power(plane, name).sum(axis=0)
    return float(np.sum(shape * plane.grid.t) / np.sum(shape))


def delay_of_400(plane):
    """Return how late the 400 nm light is behind the 800 nm light, s."""
    return arrival(plane, "400 nm") - arrival(plane, "800 nm")


# %%
# The chain
# ---------
# The doubling crystal is run once and its exit plane is used for every delay plate. The
# chain itself is three lines: ``double``, ``transport``, ``triple``.
#
# The first crystal also makes about a nanojoule of 266 nm light. Thicker delay plates
# would carry it out of the time window, and it would come back in at the other end. The
# ``Attenuator`` takes it out first, as mirrors for 800 and 400 nm would.

started = time.perf_counter()
no_266 = Attenuator(lambda omega: np.where(omega < 2 * math.pi * C / 320e-9, 1.0, 0.0))
doubled, doubling_in, doubling_out = double()
doubled, _ = transport(doubled, [no_266])
print(f"400 nm behind the first crystal: {energy_of(doubled, '400 nm') * 1e6:.0f} uJ")
print(f"  {delay_of_400(doubled) * 1e15:.0f} fs after the 800 nm light")

thicknesses = np.array([0.0, 0.35, 0.45, 0.55, 0.60, 0.65, 0.70, 0.80, 0.95]) * 1e-3
arriving, transported, tripled = {}, {}, {}
for thickness in thicknesses:
    arriving[thickness], transported[thickness] = transport(doubled, plates(thickness))
    tripled[thickness] = triple(arriving[thickness])

delays = np.array([delay_of_400(arriving[t]) for t in thicknesses])
energies = np.array([energy_of(tripled[t][0], "266 nm") for t in thicknesses])
for thickness, delay, made in zip(thicknesses, delays, energies, strict=True):
    print(
        f"plate {thickness * 1e3:.2f} mm: 400 nm after 800 nm by "
        f"{delay * 1e15:6.1f} fs, "
        f"266 nm {made * 1e6:6.2f} uJ"
    )
best = thicknesses[np.argmax(energies)]
print(f"best of these: {best * 1e3:.2f} mm; estimate {estimate * 1e3:.2f} mm")

# %%
# The delay plate
# ---------------
# Left, the 266 nm energy against the delay between the colours in front of the second
# crystal. A negative delay means that the 400 nm light comes first. The dashed line is
# the estimate from the group indices: 400 nm ahead by half of what it loses in the
# second crystal.
#
# Right, the power of the two colours in front of the second crystal, with no delay
# plate and with the best one. Without the plate the 400 nm light arrives far behind
# and the pulses do not overlap. With it, the 400 nm light arrives just ahead.

femtoseconds = grid.t * 1e15
figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.plot(delays * 1e15, energies * 1e6, "C4o-")
left.axvline(ideal_delay * 1e15, color="k", ls="--", lw=1, label="estimate")
left.set(xlabel="400 nm behind 800 nm (fs)", ylabel="266 nm energy (µJ)")
left.legend(fontsize="small")
top = left.secondary_xaxis(
    "top",
    functions=(
        lambda fs: (delays[0] * 1e15 - fs) / (-in_plate * 1e12),
        lambda mm: delays[0] * 1e15 - mm * (-in_plate * 1e12),
    ),
)
top.set_xlabel("delay plate (mm)")
for thickness, style, name in ((0.0, "--", "no plate"), (best, "-", "best plate")):
    for band, shade in (("800 nm", "C3"), ("400 nm", "C0")):
        shape = power(arriving[thickness], band).sum(axis=0)
        right.plot(femtoseconds, shape / 1e9, shade, ls=style, label=f"{band}, {name}")
right.set(
    xlabel="time (fs), later to the right",
    ylabel="power at the second crystal (GW)",
    xlim=(-80, 180),
)
right.legend(fontsize="small")
figure.tight_layout()

# %%
# The waveplate
# -------------
# The share of each colour's energy along :math:`x`, the ordinary axis of the second
# crystal. The 800 nm light starts along :math:`y`. The waveplate turns it to within a
# fraction of a per cent and leaves the 400 nm light where it was.
#
# To see what the waveplate does for the 266 nm light, it is taken out. The delay plate
# is made thinner by what the waveplate had added, so that the colours still meet. The
# 800 nm light is then extraordinary in the second crystal, and nothing is
# phase-matched.


def share_along_x(plane, name):
    """Return the share of a colour's power that is polarised along x."""
    along_x, along_y = power(plane, name).sum(axis=1)
    return along_x / (along_x + along_y)


for name in ("800 nm", "400 nm"):
    print(
        f"{name} along x: {share_along_x(doubled, name):.4f} before the plates, "
        f"{share_along_x(arriving[best], name):.4f} after them"
    )
thinner = best - in_waveplate / -in_plate
unturned, _ = transport(doubled, plates(thinner, waveplate=False))
without, _, _ = triple(unturned)
print(
    f"no waveplate, delay plate {thinner * 1e3:.2f} mm, 400 nm after 800 nm by "
    f"{delay_of_400(unturned) * 1e15:.1f} fs: 266 nm "
    f"{energy_of(without, '266 nm') * 1e6:.3f} uJ, against "
    f"{energies.max() * 1e6:.2f} uJ"
)

# %%
# The 266 nm pulse
# ----------------
# The 266 nm light falls behind both colours that make it. A longer crystal gives more
# energy and a longer pulse. The estimate below takes this alone: Gaussian 800 and
# 400 nm pulses, with the durations and the delay they have in front of the second
# crystal, slip past the 266 nm light, which adds up their product along the crystal. It
# leaves out depletion, dispersion within each pulse and the beam's profile.


def width(x, y):
    """Return the full width at half maximum of a single peak."""
    above = np.flatnonzero(y >= y.max() / 2)
    first, last = above[0], above[-1]
    rise = np.interp(y.max() / 2, y[[first - 1, first]], x[[first - 1, first]])
    fall = np.interp(y.max() / 2, y[[last + 1, last]], x[[last + 1, last]])
    return abs(fall - rise)


def estimated_width(plane, length):
    """Return the 266 nm duration that the group delays alone would give, s."""
    fine = np.linspace(-200e-15, 200e-15, 4001)
    tau_800, tau_400 = (
        width(plane.grid.t, power(plane, name).sum(axis=0))
        for name in ("800 nm", "400 nm")
    )
    late = delay_of_400(plane)
    field = np.zeros_like(fine)
    for rest in np.linspace(0.0, length, 201):  # the crystal still ahead
        field += np.exp(
            -2 * math.log(2) * ((fine + slip_800 * rest) / tau_800) ** 2
            - 2 * math.log(2) * ((fine - late + slip_400 * rest) / tau_400) ** 2
        )
    return width(fine, field**2)


def fourier_limit(plane):
    """Return the shortest 266 nm pulse that the spectrum allows, s."""
    n_t = 16 * plane.grid.n_t
    amplitude = np.sqrt(plane.spectral_energy() * colour(plane, "266 nm"))
    shape = np.fft.fftshift(np.abs(np.fft.ifft(amplitude, n_t)) ** 2)
    return width(np.arange(n_t) * plane.grid.dt / 16, shape)


pulses = {
    75e-6: tripled[best][0],
    50e-6: triple(arriving[best], length=50e-6)[0],
}
omega = grid.omega
ultraviolet = colour(doubled, "266 nm") & (omega < 2 * math.pi * C / 250e-9)
nanometres = 2 * math.pi * C / omega[ultraviolet] * 1e9
figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
for (length, plane), shade in zip(pulses.items(), ("C4", "C2"), strict=True):
    shape = power(plane, "266 nm").sum(axis=0)
    # Energy per bin of omega; times omega^2 for energy per unit wavelength.
    density = plane.spectral_energy()[ultraviolet] * omega[ultraviolet] ** 2
    name = f"{length * 1e6:.0f} µm"
    left.plot(femtoseconds, shape / 1e9, shade, label=name)
    right.plot(nanometres, density / density.max(), shade, label=name)
    made = energy_of(plane, "266 nm")
    print(
        f"{length * 1e6:.0f} um: {made * 1e6:.1f} uJ at 266 nm, "
        f"{made / energy:.2%} of the input; duration "
        f"{width(grid.t, shape) * 1e15:.1f} fs, "
        f"{estimated_width(arriving[best], length) * 1e15:.1f} fs from the group "
        "delays, "
        f"{fourier_limit(plane) * 1e15:.1f} fs Fourier limit; spectrum "
        f"{width(nanometres, density):.2f} nm wide about "
        f"{np.sum(nanometres * density) / np.sum(density):.1f} nm"
    )
left.set(
    xlabel="time (fs), later to the right", ylabel="266 nm power (GW)", xlim=(-50, 120)
)
right.set(
    xlabel="wavelength (nm)",
    ylabel="energy per unit wavelength (norm.)",
    xlim=(258, 275),
)
left.legend(fontsize="small")
right.legend(fontsize="small")
figure.tight_layout()

# %%
# The accounts
# ------------
# Each stage says what it was given and where it went, and hands the rest on. The same
# chain is run with ideal coatings (``"reflectionless"``) and with bare faces
# (``"fresnel"``). A bare face reflects :math:`(n-1)^2/(n+1)^2` of the light, about 6 %
# for BBO and 2.5 % for MgF₂, and there are ten faces. The loss at 266 nm is larger than
# the loss of input light, since the process needs all three photons.


def accounts(name, first, carried, second):
    """Print what each stage of a chain was given and passed on, in uJ."""
    _, entered, left_crystal = first
    plane, entered_2, left_crystal_2 = second
    print(name)
    for stage, given, passed in (
        ("into the doubler", entered.given, entered.launched.sum()),
        (
            "out of the doubler",
            left_crystal.inside.sum(),
            left_crystal.transmitted.sum(),
        ),
        *(
            (step, element.energy_in, element.energy_out)
            for step, element in zip(
                ("delay plate", "waveplate, 1st half", "waveplate, 2nd half"),
                carried.elements,
                strict=True,
            )
        ),
        ("into the tripler", entered_2.given, entered_2.launched.sum()),
        (
            "out of the tripler",
            left_crystal_2.inside.sum(),
            left_crystal_2.transmitted.sum(),
        ),
    ):
        print(f"  {stage:<21}{given * 1e6:8.2f} -> {passed * 1e6:8.2f} uJ")
    print(f"  266 nm               {energy_of(plane, '266 nm') * 1e6:8.2f} uJ")


accounts(
    "ideal coatings",
    (doubled, doubling_in, doubling_out),
    transported[best],
    tripled[best],
)
bare_first = double(face="fresnel")
bare_doubled, _ = transport(bare_first[0], [no_266])
bare_arriving, bare_carried = transport(bare_doubled, plates(best, face="fresnel"))
bare_second = triple(bare_arriving, face="fresnel")
accounts("bare faces", bare_first, bare_carried, bare_second)

# %%
# Is the result set by the grid?
# ------------------------------
# The best chain again, twice. First with 32 instead of 24 points on each axis. Then
# with a longer time window, a finer time step and a tolerance ten times tighter.

finer = FreeGrid(3 * radius, 32, 3 * radius, 32)
longer = FieldGrid.from_limits(doubling_length, 800e-9, (225e-9, 1100e-9), 800e-15)
for name, options, rtol in (
    ("in space", {"space": finer}, 1e-5),
    ("in time", {"grid": longer}, 1e-6),
):
    plane, _ = transport(double(**options, rtol=rtol)[0], [no_266, *plates(best)])
    made = energy_of(triple(plane, rtol=rtol)[0], "266 nm")
    print(f"finer {name}: 266 nm energy changes by {made / energies.max() - 1:.1e}")

# %%
# Beside the measurement
# ----------------------
# Höppner *et al.* measured 200 µJ at 400 nm, 20 µJ at 266 nm (2.35 %), and a 266 nm
# spectrum 3.2 nm wide, whose Fourier limit is 32.7 fs. The run's spectra are a little
# wider. Its 266 nm energy is about twice the measured one with ideal coatings, and a
# little below it with bare faces. This is a comparison of size only: the beam radius,
# the plates and the coatings here are not theirs. Their own calculation, 9.3 %, was
# also well above their measurement.
#
# What the model leaves out
# -------------------------
# **The Kerr effect.** The peak phase that the 800 nm light would give itself is
# :math:`2\pi n_2 I L/\lambda`. It is estimated below with the input's peak intensity,
# which is an upper bound. For BBO :math:`n_2` = 5.1e-20 m²/W at 800 nm (Bache *et al.*,
# above). For MgF₂ it is 1.9e-14 esu, or 5.8e-21 m²/W (DeSalvo *et al.*, IEEE J. Quantum
# Electron. 32, 1324 (1996), `doi:10.1109/3.511545
# <https://doi.org/10.1109/3.511545>`_, measured at 1064 and 532 nm). The 400 nm light
# takes up to four times as much phase from the 800 nm light: twice for its frequency,
# and up to twice for the cross-phase. Most of it comes from the delay plate.
#
# **Two-photon absorption.** For two photons at 264 nm, extraordinary, BBO has
# 0.47 cm/GW (Isaenko *et al.*, Opt. Commun. 198, 433 (2001),
# `doi:10.1016/S0030-4018(01)01525-5
# <https://doi.org/10.1016/S0030-4018(01)01525-5>`_). One photon at 266 nm and one at
# 400 nm can be absorbed too. That coefficient is not known to us. The number printed
# takes the same one, twice for unlike photons, at the full peak intensity of the 400 nm
# light and over half the crystal. It shows the size to expect, not a result.


def peak_on_axis(plane, name):
    """Return the peak intensity of one colour at the beam's brightest point, W/m^2."""
    bins = colour(plane, name)
    fluence = np.sum(np.abs(plane.node_spectra()[..., bins]) ** 2, axis=(1, 2))
    area = fluence.sum() / fluence.max() * plane.basis.space.spatial_weights[0]
    return float(power(plane, name).sum(axis=0).max() / area)


for name, index, thick in (
    ("doubling crystal", 5.1e-20, doubling_length),
    ("delay plate", 5.1e-20, best),
    ("waveplate", 5.8e-21, waveplate_total),
    ("tripling crystal", 5.1e-20, tripling_length),
):
    phase = 2 * math.pi / 800e-9 * index * peak_intensity * thick
    print(f"Kerr phase at 800 nm, {name}: {phase:.2f} rad")
intensity_400 = peak_on_axis(arriving[best], "400 nm")
absorbed = 2 * 0.47e-11 * intensity_400 * tripling_length / 2
print(
    f"400 nm light at the second crystal: {intensity_400 / 1e13:.0f} GW/cm^2 at the "
    f"peak; two-photon loss at 266 nm of the order of {absorbed:.0%}"
)

# %%
# Runtime
# -------
elapsed = time.perf_counter() - started
print(f"{elapsed:.0f} s for all runs, on the native backend")
