# Faces and plates

Light on its way to a crystal, between two crystals and behind the last one meets
surfaces and plates: the front and back faces of each crystal, a waveplate, a delay plate, a
pane of glass. This page explains how solprop treats them, which model to take, and how to size
the grid. Four objects do the work:

| to… | use | the call, step by step |
|---|---|---|
| send a beam from the laboratory into a crystal | `CrystalLaunch.external` and `entrance=Face(...)` | [launching from outside](crystals.md#launching-from-outside-the-crystal) |
| read the field behind a crystal | `crystal_exit(output, Face(...))` | [the field outside](crystals.md#the-field-outside-the-crystal) |
| pass a waveplate, a compensator or a tilted pane | {py:class}`~solprop.coupling.plate.LinearPlate` in `transport` | [a linear plate](../workflows/coupling.md#a-linear-plate) |
| cross one surface between two glasses or gases | {py:class}`~solprop.coupling.elements.PlanarInterface` in `transport` | [the interface](../workflows/coupling.md#transporting-a-plane-between-planes) |

A complete chain, from the pump in air to the light behind the second crystal, is
[at the end](#a-chain-from-start-to-finish). The code blocks on this page build on each other,
in order.

## What a face does to a beam

A beam is a sum of plane waves, and a plane face treats each of them alone. The face keeps the
wave's frequency and its wave vector along the surface, and three things follow.

- **The direction changes, by Snell's law.** In a birefringent crystal the two polarisations
  have different indices, so one beam may continue as two, in slightly different directions. The
  index also depends on the wavelength, so the colours of one beam refract into slightly different
  directions. All of this is included.
- **Some energy is reflected**, unless the face is coated. How much depends on the
  angle and on the polarisation: **s** is light with its electric field across the plane of
  incidence, **p** light with its field in that plane.
- **Steep light may not get out.** Beyond the critical angle all of it stays inside.

A face is flat, infinitely wide and normal to the $z$ axis of the run. To tilt a crystal, tilt
the beam and turn the crystal's orientation.

## Coated or bare: the two face models

Every face is declared. There are two models:

- **`"reflectionless"`, for a coated face.** Each plane wave is refracted and keeps all its energy.
  This is the closer model for an anti-reflection coating, and the one to take when you know the
  energy inside the crystal.
- **`"fresnel"`, for a bare polished face.** Each plane wave is reflected and transmitted as
  Maxwell's equations require, so s and p, and the two waves of a crystal, lose different shares.

Both give the same directions. Neither knows the phase or the wavelength dependence of a real
coating. If yours is good at one colour and poor at another, take `"reflectionless"` and account for
the measured transmission yourself. On the way in, lower the energy you state for each beam. On a
field plane, behind an exit for example, use an
{py:class}`~solprop.coupling.elements.Attenuator`, which takes a function of the angular frequency.

This computes what a bare face costs at 1030 nm, for beams in air. A plate reports how much of each
polarisation passes its two faces, and the square root of that is one face's transmission:

```python
import math

import numpy as np
from optmat.solid.models.registry import default_model

from solprop.coupling import FieldPlane, LinearPlate, PlaneGeometry, transport
from solprop.crystal import CrystalMedium, CrystalOrientation
from solprop.grid import EnvelopeGrid, LineGrid
from solprop.physdata.glasses import OptmatGlass
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

wavelength = 1030e-9
air = SpatialMedium("Air", pressure=1.0)


def uniaxial(name, d22=0.0):
    d = np.zeros((3, 6))  # a model tensor, not a crystal's measured coefficients
    d[1, 1], d[1, 0], d[0, 5] = d22, -d22, -d22
    return CrystalMedium.uniaxial(
        ordinary=OptmatGlass.from_model(default_model(name, axis="o")),
        extraordinary=OptmatGlass.from_model(default_model(name, axis="e")),
        chi2=d,
        form="d",
        source="model tensor for illustration",
        symmetry_tolerance=1e-15,  # illustrative
    )


bbo = uniaxial("BBO", d22=2e-12)  # m/V
silica = SpatialMedium(OptmatGlass.from_model(default_model("SiO2")))
cut_23 = CrystalOrientation.from_wave_normal(math.radians(23.4), math.pi / 2)
in_face = CrystalOrientation.from_wave_normal(math.pi / 2, math.pi / 2)

probe = FieldPlane.from_pulse(
    SpatialPulse(
        GaussianPulse(wavelength=wavelength, fwhm=100e-15, energy=1e-3), 200e-6
    ),
    EnvelopeGrid.from_limits(0.1, wavelength, (950e-9, 1130e-9), 400e-15),
    PlaneGeometry(0.0),
    space=LineGrid(1e-3, 64),
    medium=air,
)
# The material, its orientation, and which of the report's two modes is s and which is p.
# A glass has no slow and fast mode: "slow" is then light along x, "fast" light along y.
cases = {
    "BBO": (bbo, cut_23, "slow", "fast"),
    "MgF2": (uniaxial("MgF2"), in_face, "fast", "slow"),
    "fused silica": (silica, None, "fast", "slow"),
}
loss = {}
for name, (medium, orientation, s, p) in cases.items():
    for degrees in (0, 30):
        plate = LinearPlate(
            medium,
            0.1e-3,
            outside=air,
            face="fresnel",
            orientation=orientation,
            tilt=("y", math.radians(degrees)),
        )
        _, report = transport(probe, [plate])
        known = report.elements[0].diagnostics
        for light, mode in (("s", s), ("p", p)):
            one_face = 1 - math.sqrt(known[f"transmission_{mode}"])
            loss[name, degrees, light] = one_face
            print(f"{name}, {degrees} deg, {light}: {100 * one_face:.2f} %")
```

| loss per bare face, in air, 1030 nm | 0°, s | 0°, p | 30°, s | 30°, p |
|---|---|---|---|---|
| β-barium borate (BBO), cut at 23.4° | 6.09 % | 5.82 % | 8.48 % | 3.94 % |
| MgF₂, optic axis in the face | 2.48 % | 2.61 % | 3.71 % | 1.58 % |
| fused silica | 3.37 % | 3.37 % | 4.94 % | 2.09 % |
| any of them, `"reflectionless"` | 0 | 0 | 0 | 0 |

In both crystals the optic axis lies in the plane of incidence, so s light is the ordinary wave
and p light the extraordinary one. At normal incidence the columns s and p then stand for those
two waves.

## Launching a crystal from outside

State the beam as you would set it up on the table: its angle in air, its polarisation, and the
energy that a meter in front of the crystal reads. The rest is as for
[every crystal run](crystals.md#stating-a-run), with its
[thresholds, none of which has a default](crystals.md#thresholds-have-no-defaults). This sends
5 mJ per metre of $y$ into 0.2 mm of BBO, at +0.1 rad (5.7°) through a bare face, to be frequency
doubled. A line grid is uniform in $y$, so every energy on it is in J/m.

```python
from solprop.constants import C
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalThresholds,
    Face,
    crystal_phase_matching,
)
from solprop.driver import Simulation, SimulationSettings
from solprop.grid import FieldGrid
from solprop.stats import StatsSpec
from solprop.stepper import PIController

omega = 2 * math.pi * C / wavelength
(match,) = crystal_phase_matching(
    bbo,
    omega_pair=(omega, omega),
    branches=("ordinary", "ordinary", "extraordinary"),
    interval=(0.3, 0.7),
    phi=math.pi / 2,
    length=0.2e-3,
    tangential_fraction=0.1,  # illustrative
    n_scan=16,
)


def crystal(grid, space, orientation, launch, cutoff_fraction):
    return Simulation.from_crystal(
        grid,
        space,
        bbo,
        orientation,
        launch,
        entrance=Face(air, "fresnel"),
        frame=CrystalFrame.branch("ordinary", wavelength=wavelength),
        thresholds=CrystalThresholds(  # illustrative values, not advice
            cutoff_fraction=cutoff_fraction,
            separation_margin=1e-3,
            angular_margin=0.05,
            birefringence_tolerance=1e-4,
            n_band_samples=16,
            anchor_tolerance=1e-3,
            sign_bound=0.5,
            product_margin=0.5,
        ),
        settings=SimulationSettings(
            controller=PIController(rtol=1e-4, atol=0.0),  # illustrative tolerance
            save_planes=[0.0, grid.length],
            stats=StatsSpec(names=("branch_energy", "product_margin_share")),
        ),
        mask_warning=None,
    )


angle = 0.1  # rad, in air
ordinary_glass = OptmatGlass.from_model(default_model("BBO", axis="o"))
index = ordinary_glass.index(np.array([omega])).real[0]
inside = math.asin(math.sin(angle) / index)  # Snell's law, for the ordinary wave
pump = GaussianPulse(wavelength=wavelength, fwhm=100e-15, energy=5e-3)  # 5 mJ/m
tilted = crystal(
    # The first argument is the length of the crystal, 0.2 mm.
    FieldGrid.from_limits(0.2e-3, wavelength, (450e-9, 1.4e-6), 500e-15),
    LineGrid(300e-6, 300),  # x from -300 to 300 um, 2 um apart
    # The refracted beam meets the optic axis at the matching angle. The half turn puts the
    # axis on the side of +x, to which the beam travels.
    CrystalOrientation.from_wave_normal(match.theta + inside, math.pi / 2, math.pi),
    CrystalLaunch.external(
        SpatialPulse(pump, 60e-6), angle=(angle, 0.0), polarisation="s"
    ),
    cutoff_fraction=1.6,
)
(account,) = tilted.crystal_report().launch_members
print(f"length {tilted.grid.length * 1e3:.1f} mm")
print(f"in front of the face {account.given * 1e3:.3f} mJ/m")
print(f"reflected            {account.reflected * 1e3:.3f} mJ/m")
print(f"in the crystal       {account.launched.sum() * 1e3:.3f} mJ/m")
print(f"inside, sin(angle) = {account.directions[0, 0, 0]:.4f}")
result = tilted.run(progress="none")
ordinary, extraordinary = result["stats/branch_energy"][-1] * 1e3
print(f"at the end: pump {ordinary:.3f}, harmonic {extraordinary:.3f} mJ/m")
```

It prints

```text
length 0.2 mm
in front of the face 5.000 mJ/m
reflected            0.308 mJ/m
in the crystal       4.692 mJ/m
inside, sin(angle) = 0.0603
at the end: pump 3.803, harmonic 0.889 mJ/m
```

The crystal is 0.2 mm long because the time grid says so: `FieldGrid.from_limits` takes the length
first, and there is no other place for it. A grid taken over from an earlier stage brings that
stage's length with it, so state the new one, `dataclasses.replace(grid, length=...)`. The
`frame` moves with the pump, the ordinary wave at 1030 nm: the pump stays where it is in the time
window, and the harmonic falls behind it by the difference of the group delays.

`from_wave_normal(theta, phi, psi)` [orients the crystal](crystals.md#stating-a-run): `theta` is the
angle from the optic axis to $z$, `phi` the azimuth about that axis, on which the strength of the
conversion depends, and `psi` a roll about $z$. The optic axis leans towards $-x$ with `psi=0` and
towards $+x$ with `psi=math.pi`.

### What to state

- **`angle`** is two tilts $(\theta_x,\theta_y)$ in rad, the axis of the beam in the outside
  medium being $(\sin\theta_x,\sin\theta_y,\cdot)$, or one angle from $z$ with the
  `azimuth` of the plane of incidence. A line grid takes a tilt in $x$ alone, and a plane
  wave takes normal incidence alone.
- **`polarisation`** is `"s"`, `"p"`, or two complex components $(x', y')$ in the beam's own
  transverse axes, which are $x$ and $y$ turned with the beam, in the optics convention
  ($e^{-i\omega t}$). Only their ratio matters: the energy is the beam's. At normal
  incidence s is along $y$ and p along $x$, unless `azimuth` says otherwise. For a tilt in
  $x$, s points along $+y$ and p towards $+x$ when $\theta_x>0$, and along $-y$ and towards
  $-x$ when $\theta_x<0$: in general s is along $\hat z\times\hat u$ and p along
  $\hat s\times\hat u$, with $\hat u$ the beam's axis. Both signs flip as a tilt passes through
  zero, so two beams crossed about $z$, both `"s"`, meet in antiphase. Where the relative
  phase of two beams matters, give two components, whose axes do not flip. With the optic
  axis in the plane of incidence, s light becomes the ordinary wave and p light the
  extraordinary one. With the axis out of that plane each feeds both waves, and the account says
  in what shares.
- **The energy** is that in front of the face, in the unit of the grid. What the grid cannot carry is
  cut first, within the [launch budget](crystals.md#the-launch), the share that may be lost. The rest
  is scaled to the energy asked for, and the face then takes its share. In a sum of pulses each pulse
  is scaled to its own energy.
- **The waist** is the beam's own, measured across its axis, not across the face. `propz` is
  the distance from the waist to the face along the axis (negative for a waist beyond the
  face, as if the outside medium went on), and `displacement` is the point where the axis
  crosses the face. The beam's own `tilt` and a two-component `jones` are refused, since
  `angle` and `polarisation` state them.
- **The arrival time**, the pulse's delay `t0`, is its timing at the waist, positive for later
  arrival. Over `propz` the run takes off the
  group delay of light at the grid's reference wavelength, as for every
  {py:class}`~solprop.pulses.SpatialPulse`, so the outside medium needs an index at that wavelength
  too when `propz` is not zero. A pulse of another colour therefore reaches the
  face later than `t0` by

  $$\Delta t=\mathtt{propz}\left(\frac{1}{v_g(\lambda)}-\frac{1}{v_g(\lambda_\text{ref})}\right),$$

  $v_g$ the group velocity in the outside medium: 17.7 fs for 515 nm against a reference of
  800 nm over 0.5 m of air at 1 bar. In vacuum, or with `propz=0`, it is zero. To have the
  pulse at the face at $t=0$, give it `t0` $=-\Delta t$; two colours that are to meet at the
  face need this each.
- **The face**, `Face(outside, model)`: the outside medium must be uniform. `SpatialMedium()` is
  vacuum. The face uses the real part of its index, so its loss must be small where the light is:
  the launch is refused when
  $|\mathrm{Im}\,n_a|/(\mathrm{Re}\,n_a\cos^2\theta)$, averaged over the energy of all the
  light from outside, exceeds 1e-4. Loss at wavelengths that hold no light does not count,
  so a real glass such as fused silica can be the outside medium. Only beams from outside and
  [field planes](crystals.md#launching-from-an-earlier-stage) cross the face, and only they need an
  `entrance`.

### The spacing and the cutoff

A beam at an angle needs a finer grid than one along $z$, and a fine grid needs a larger
`cutoff_fraction`. Set the spacing first.

**The spacing.** The beam's transverse wavenumber, $2\pi n_a\sin\theta_a/\lambda$, must lie
inside the [product box](crystals.md#margins-instead-of-padding), the fraction $f$
(`product_margin`) of the grid's largest, and so
must the beam's divergence and the blue side of its spectrum. For a Gaussian of waist $w$
at the default launch budget,

$$\Delta x<\frac{f\lambda_s}{2\,(n_a\sin\theta_a+\lambda_s/w)},$$

with $\lambda_s$ the short wavelength at which the spectrum has fallen to about 1e-10 of
its peak: a Gaussian beam has about 1e-10 of its energy beyond the transverse wavenumber
$2\pi/w$. For the example $\lambda_s$ is 987 nm and the bound 2.12 µm; the beam is
admitted at 2.21 µm and refused at 2.22 µm. A super-Gaussian has wider wings and needs a finer
grid. In a sum of pulses each is judged alone, as a share of its own energy: one that the grid cannot
hold is refused, however weak it is beside the others.

**Light the crystal makes can leave the box, and nothing warns of it.** The rule covers the light
you launch. Products of light outside the box can fold back onto the grid at a wrong angle. Ask for the
statistic `product_margin_share`, the share of each branch's energy outside the box, and read it
at every saved plane:

```python
print(result["stats/product_margin_share"][-1])  # ordinary, extraordinary
```

Here the ordinary wave has 3e-11 there and the harmonic all of its energy, 1.0, because it has twice
the pump's transverse wavenumber. A share that is large, or grows along the crystal, does not say that
the result is wrong. It says that you must check: halve the spacing and compare. With
`LineGrid(300e-6, 600)` both shares are below 1e-19, and the two energies at the end change by less than
1e-12 of themselves, so 2 µm was enough.

**The cutoff fraction.** A plane wave is kept only if its wavenumber along $z$ is more than
`cutoff_fraction`, $f_c$, times $\omega/c$, for both polarisations. The waves kept are the crystal's
*mask*. A fine grid also admits steep waves, and the run is refused if an optic axis lies among them
([the admitted cone](crystals.md#the-admitted-cone-and-the-gauges-tilt-limit)). A larger $f_c$ removes
steep waves, but it must let the beam through. Where the grid does not clear the axis by itself, $f_c$
lies between two bounds:

$$n_{hi}\cos(\theta_\text{axis}-\theta_\text{margin})<f_c<n\cos\theta,$$

with $n_{hi}$ the largest index in the grid's band, $\theta_\text{axis}$ the axis's angle from $z$,
$\theta_\text{margin}$ the `angular_margin`, and $n\cos\theta$ that of the refracted beam, the smaller
of the two branches' at every wavelength of the beam. In the example the axis lies 0.468 rad from $z$.
The construction report gives the lower bound (`cone.cutoff_to_clear`), 1.545. The upper one is 1.633,
that of the fast branch at 1030 nm: 1.63 is admitted and 1.64 refused. Take $f_c$ near the lower bound,
since a larger one also removes light generated at steeper angles. A beam can be refused for the branch
it does not use, since a plane wave is kept or removed for both together. Where only the beam's wings are cut, a larger `launch_budget` is
another remedy.

### The windows

The pulse front of a tilted beam reaches one side of its footprint later
than the other, and a beam far from its waist arrives later at its edge than on its axis.
The grids are periodic in time and in space, so what does not fit would come back at the other
end. Such a beam is refused: when the delay across the footprint, tilt and divergence
together, exceeds half the time window; when the fluence at the edge of the space window
exceeds 1e-6 of the peak; or when the beam's centre lies outside it. For a Gaussian at
its waist the delay is about $5.3\,n_aw\tan\theta_a/c$, and the time window must be at
least twice that, besides holding the pulse itself. For the example it is 106 fs. With a waist of
120 µm it is 211 fs, and is refused in a time window of 384 fs. These are the realised time windows,
`simulation.grid.t[-1] - simulation.grid.t[0]`: `from_limits` may make them longer
than the one asked for (640 fs for the example's 500 fs).

Each pulse of a sum is held to these limits, and to those below, alone: its own peak and its own
energy count, and the message says which pulse it is.

A pulse that does not arrive at the centre of the time window needs more. In the rest of this
section "the window" is the time window. For a pulse whose
delay and phases you state, such as a `GaussianPulse`: when its `t0`, its spectral phases
or the dispersion over `propz` move its light by a time step or more, the
launch is also refused if the pulse's furthest reach from the centre (its own length and
those delays, which add with their signs) and the front's delay to one side (half the
delay above) together exceed half the window. An 800 nm, 30 fs pulse with a waist of 68 µm at
0.3 rad in a window of 767 fs is admitted with `t0` = 100 fs and refused with 150 fs. The
rule does not cover a pulse at the centre whose own length nearly fills the window: leave
room for that yourself.

Measured data, a {py:class}`~solprop.pulses.TimeDataPulse` or a
{py:class}`~solprop.pulses.DataPulse`, hold a delay and a chirp of their own. These count
together with `t0`, `phases` and `propz`, and one may cancel another: a record centred at
200 fs with `t0=-200e-15` is a pulse at the centre. Only what stands out of the noise is
held to the window:

- *Refused*: the part of the pulse above a tenth of its peak power, with the front's delay
  to one side, does not fit in half the window. This holds for a pulse at the centre too.
  The message gives the `t0` that centres the pulse and names the other remedies. A spike of noise
  above a tenth of the peak counts as the pulse: cut the record to the pulse.
- *Warned about*: when more than 1e-4 of the energy lies beyond the window in fainter light, the
  launch logs one warning with the share. That light comes back at the other end of the window. If it
  is a noise floor, cut the record to the pulse, or subtract the floor and taper the dark part of a
  spectrum to zero. If it is a second pulse, widen the window. The run's own boundary check may still
  stop such a run.

Noise at wavelengths too short for the spacing lies outside the product box, and the launch can be
refused for that: remove those colours from the data. A delay inside the shape of a {py:class}`~solprop.pulses.CustomPulse`, or inside
a pulse class of your own, is not known to the run, and alone it is never refused.

The worked example on a
[crossed-beam FROG measurement](../../auto_examples/crystals/plot_01_crossed_beam_frog.rst) launches
two tilted pulses from air at each of its delays.

### Close to grazing

Light of a tightly focused, steep beam that travels along the face
or away from it counts against the launch budget. Where the beam's cone reaches grazing,
a column of the grid may fall so close to it that the sum over columns misreads the
beam's energy, and the launch is then refused. The columns lie at multiples of $2\pi$ over
the width of the space window, so only another width moves one off grazing, and a fraction of a
wavelength is enough; on a Cartesian grid change the width along the tilt. More points in
the same space window change nothing. A waist of a few wavelengths at a steep angle may be
refused at any width: it needs a smaller angle, a wider waist or a larger launch budget.
With a budget above 1e-6, the frequencies of a pulse may trade energy up to the budget, and
`removed_share` does not show it. A column on grazing itself, its cosine to the axis below 1e-6, holds
no light.

## Leaving the crystal

A run ends inside the crystal, just before its back face. `crystal_exit` takes the light through that
face and returns two things: the field outside, as a field plane that `transport` carries on, and
the account of the energy.

```python
from solprop.processing.crystal_exit import crystal_exit

outside, leaving = crystal_exit(result, Face(air, "fresnel"))
print(leaving)
print(f"path origin {outside.geometry.origin[2] * 1e3:.1f} mm")
print(f"removed delay {outside.reference.delay * 1e12:.4f} ps")
```

It prints

```text
ExitReport: light leaving a crystal through its exit face
  model:             fresnel
  inside:            4.692 mJ/m
  transmitted:       4.405 mJ/m
  reflected:         287 uJ/m
  totally reflected: 0 J/m
  component energy:  4.397 mJ/m
  grazing share:     0.000e+00 of the transmitted energy
  round trip:        2.235 ps slow, 2.199 ps fast
  pulse duration:    87.51 fs (twice the rms)
path origin 0.2 mm
removed delay 1.1176 ps
```

- **The face is stated again**, and has no default: the way in and the way out may be coated
  differently. A run says nothing of its exit, so one run can be read through either face.
- **The plane knows where and when it is.** Its path origin lies at the length run, on the $z$
  axis; walk-off is in the field, not in the origin. `reference.delay` is the delay that the run's
  moving frame took off, here the group delay of the pump over 0.2 mm.
- **Reflected light is counted and not followed**, and light beyond the critical angle stays inside
  as `totally_reflected`.
- **Refused**: a reflectionless face, when more than 1e-4 of the energy leaves within
  5.7° of grazing, where a bare face reflects much of it: take `"fresnel"`. An outside
  medium that absorbs where the light is, by the rule of the entrance. A field with more than
  $10^{-12}$ of its energy in waves off the crystal's [mask](#the-spacing-and-the-cutoff), for which
  the crystal has no modes.

## A linear plate

{py:class}`~solprop.coupling.plate.LinearPlate` stands for a waveplate, a delay plate, a
compensator or a tilted pane of glass. It is linear: a crystal's $\chi^{(2)}$ is not used, and a plate in
which the nonlinearity matters is a crystal run. On a Cartesian or line
plane every plane wave is solved exactly from face to face, with refraction, birefringence,
walk-off, dispersion and diffraction, and with the losses of bare faces under
`face="fresnel"`. A plate is infinitely wide: its edges are not modelled. Both sides must be in one
medium, `outside`.

### Where the plate stands

The plate goes from face to face and holds no air. Its output plane is square
to the path and lies $d\cos\alpha$ beyond the input plane, for a thickness $d$ and a tilt
$\alpha$; the longer path in the glass is in the phase. A plate in a gap of length $L$
therefore stands between `FreeSpace` legs that add up to $L-d\cos\alpha$. A plate mounted against
two crystals, with only a thin film of air on each side, needs no `FreeSpace` at all. Each surface is
still a face towards `outside`, so optical contact or cement is not described. A tilted
plate's output plane cuts through the glass on one side of the axis. The field on it is there
the field behind the plate, continued back, and not the one inside the glass. An
element placed so close that it would touch the real plate is not noticed.

`tilt=("y", angle)` turns the plate about the plane's $y$ axis, and a positive angle moves the beam
towards $+x$. A line plane takes that axis alone.

### Whose delay is removed

A millimetre of glass delays a pulse by picoseconds, which would carry it out of the time window.
The group delay and phase of one of the plate's two modes therefore go to the plane's
`reference`, and that mode stays where it was in the time window. The other one moves by the
difference, to earlier times if it is the faster. `reference=` says which mode stays:

- `"slow"` (the default) or `"fast"` takes the mode by its speed.
- `"x"` or `"y"` takes the mode that carries the light polarised along the plane's own $x$ or $y$
  axis. It must carry at least 90 % of it, which allows the plate's axes to stand up to 18°
  from the plane's, and is refused otherwise. Use it to keep one pulse in place through
  several plates: light along $x$ may be the slow mode of one plate and the fast mode of the
  next. The axes are the plane's, which a `Mirror` turns with the beam.
  The delay plate of the [frequency tripler](../../auto_examples/crystals/plot_02_frequency_tripler.rst)
  keeps the 800 nm light, polarised along $y$, in place with `"y"`.
- A number is a group delay in seconds, removed with no phase. It suits a pulse that the
  plate splits evenly, or a comparison at one fixed time.

The light is the same for all of them: only the split between the field and the plane's record
changes. A run launched from the plane puts the two together again, so its result does not depend on
the choice either.

### Reading the delay between two colours

Read the delay between a pump and its harmonic from the field. This function does it for a plane on
a field grid:

```python
def lag(plane):  # how much later than the pump the harmonic is, s
    spectra, blue = plane.node_spectra(), plane.grid.omega > 1.5 * omega
    times = []
    for band in (~blue, blue):
        # A plane is in the optics convention: conjugate it for NumPy's transform.
        field = np.fft.irfft(np.conj(spectra * band), n=len(plane.grid.t), axis=-1)
        power = np.fft.fftshift(np.sum(field**2, axis=(0, 1)))
        times.append(np.sum(plane.grid.t * power) / np.sum(power))
    return times[1] - times[0]


print(f"{lag(outside) * 1e15:+.1f} fs")
```

It prints `+8.4 fs` for the crystal above: positive means that the harmonic arrives later.
`node_spectra()` has the shape (nodes, polarisations, frequencies), in V/m, as a plain transform with
no factor $\Delta t$. Each arrival is the mean time of the power, in seconds from the centre of the
time window, $t=0$. The absolute time is `plane.reference.delay` later, for both colours alike.

**The plate's report does not give this delay.** Its `group_delay_slow` and `group_delay_fast` belong
to the two *polarisations* of *one* colour, the grid's reference wavelength. For the plate in the
[chain](#a-chain-from-start-to-finish) at 0.1 rad, slow minus fast is 40.8 fs. The harmonic, which has
another group delay, gains 27.6 fs on the pump there.

### Where the beam goes

A tilted plate moves the beam aside, and a birefringent one walks one mode off. `displacement=` says
what becomes of the shift of the reference mode, taken at the grid's reference wavelength; the other
mode, and other colours, keep their distance from it. A shift can be *held*: kept out of the field and
recorded in the plane as `geometry.held`, so that the beam stays centred in the space window.

| `displacement` | the beam in space | in the space window | where to read the shift | use it for |
|---|---|---|---|---|
| `"origin"` (default) | displaced | centred | `side_shift_x`, `geometry.held` | any shift, also one wider than the window |
| `"window"` | displaced | displaced | `side_shift_x` | a displacement that is meant: `couple` does not warn of it, and the window must be wide enough |
| `"recentre"` | on the axis | centred | `recentred_x` | optics realigned behind the plate |

```python
for displacement in ("origin", "window", "recentre"):
    tilted_plate = LinearPlate(
        silica,
        1e-3,
        outside=air,
        face="reflectionless",
        tilt=("y", math.radians(30)),
        displacement=displacement,
    )
    behind, _ = transport(probe, [tilted_plate])
    weight = np.sum(np.abs(behind.node_spectra()) ** 2, axis=(1, 2))
    centre = np.sum(behind.basis.space.x * weight) / np.sum(weight)
    print(
        f"{displacement}: held {behind.geometry.held[0] * 1e6:.1f} um, "
        f"in the window {centre * 1e6:.1f} um, z = {behind.geometry.z * 1e3:.3f} mm"
    )
```

It prints

```text
origin: held 181.9 um, in the window 0.0 um, z = 0.866 mm
window: held 0.0 um, in the window 181.9 um, z = 0.866 mm
recentre: held 0.0 um, in the window 0.0 um, z = 0.866 mm
```

`side_shift_x` and `recentred_x` are in the plate's report, `report.elements[i].diagnostics`; the
one that does not apply is zero. `recentred_x` is the move that put the beam back, so its sign is
opposite to the shift's, as in the report of `Recentre()`. The first two modes describe the same light, and
[the elements behind](../workflows/coupling.md#elements-act-about-the-path-axis)
treat them alike, a second crystal included. The third is a physical realignment: it moves the beam
by the ray shift of the reference mode.

The element `Recentre()` is another realignment: it moves the beam by the centroid of its energy,
whatever displaced it. For a glass plate the two differ by the spread of the shift over the beam's
angles and colours. For a 30 fs pulse at 800 nm with a waist of 100 µm, through 1 mm of BK7 at
0.5 rad, that is 0.6 nm in 186 µm on a Cartesian grid, nearly all of it from the angles, and 0.5 nm
on a line. For a birefringent plate they differ by more: after 1 mm of calcite cut at 45°, with half the light
in each mode, `"recentre"` puts the reference mode on the axis and leaves the other 106 µm
away, and `Recentre()` puts them 53 µm to either side. A lens after the first still
warns, since the energy is off the axis. Two plates that displace the beam in turn add their
shifts.

### A plate on a radial grid

A radial plane takes an untilted plate alone, and holds no shift. The field is kept
axisymmetric, by one matrix for each ring. That is exact for a glass with reflectionless
faces. For a birefringent plate it drops the walk-off and a part of the change of
retardance with angle, and the report states the error as `radial_error_estimate`. For a beam of
1 mm waist at 1030 nm it is $3\times10^{-6}$ for 3 mm of MgF₂ with its axis in the face, and
$1.4\times10^{-2}$ for 0.2 mm of BBO cut at 45°, which warns.

### What a plate refuses

Each message names what to do.

- Light that the plate cannot carry, above $10^{-4}$ of the energy in all: waves that would
  meet the other face, waves within 5.7° of grazing a reflectionless face, and those with only
  one propagating wave inside. Totally reflected light is a loss, not a refusal.
- Light at colours where the crystal's index model does not reach, or a glass has no real
  index, unless it is below $10^{-12}$ of the strongest plane wave.
- A shift that would carry more than `edge_tolerance`, $10^{-4}$, of the light round the
  space window: use a wider one, or keep the shift out of it with `displacement="origin"`.
- A beam along an optic axis of a biaxial crystal, where no mode has a delay or a shift of its
  own. Give `reference=` as a delay in seconds and `displacement="window"`.
- An `outside` that is not the plane's medium. Take the plane into it first, through a
  `PlanarInterface`.

**The content floor.** By default every plane wave that holds any light is solved.
`content_floor=1e-12` leaves out the waves below that share of the strongest one, whatever their
colour, the beam's own weak ones included. This saves time, not memory. A value above $10^{-12}$ also
raises the limit on colours outside the index model. What it drops is counted in the report's
`removed`, for all colours together. A weak colour beside a strong one suffers most: an idler
$6\times10^4$ times weaker than its pump lost $1.4\times10^{-6}$ of itself.

**Time and memory.** The plate holds the whole output and solves in blocks. A Cartesian plane of
256 × 256 nodes with 742 frequencies and two components holds 1.6 GB, peaks at an estimated 9 GB and
takes about a minute on eight threads: a plate needs some five times the plane's samples beside
them. With 185 frequencies it takes 14 s. A line of 2304 nodes with 742 frequencies takes 2 s.

## An interface between two isotropic media

`PlanarInterface(first, second, model=...)` carries a field plane from one glass or gas into
another. It has the two models above and a third, which is the default.

| `model` | what it does | use it for |
|---|---|---|
| `"normal"` (default) | gives every wave the coefficient of normal incidence, $t_E=2n_1/(n_1+n_2)$ | light close to the axis, and any radial plane |
| `"fresnel"` | gives each wave its own coefficients | a bare surface, at any angle |
| `"reflectionless"` | refracts each wave and keeps its energy | a coated surface |

For a bare surface `"fresnel"` is never the worse choice on a line or
Cartesian plane; the default is there because a radial plane needs it, and because earlier
results stay as they were. With $\theta_1$ and $\theta_2$ a wave's angles in the two media the
`"fresnel"` coefficients are

$$
t_s=\frac{2n_1\cos\theta_1}{n_1\cos\theta_1+n_2\cos\theta_2},\qquad
t_p=\frac{2n_1\cos\theta_1}{n_2\cos\theta_1+n_1\cos\theta_2}.
$$

The default passes the share $T=(n_2/n_1)|t_E|^2$ of the energy and reports $R=1-T$ as loss. The energy
of an oblique wave departs from this, and the report gives the difference as approximation error.

**How wrong the default gets.** Take a p-polarised beam of 30 µm waist from glass ($n=1.5$) into
air. On the axis both models pass 0.960 of the energy. At 10° in the glass the default passes 0.979
where 0.964 is right, and warns. Beyond about 14° it would give out more
energy than came in, 1.051 times as much at 20° and 1.441 times at Brewster's angle, 33.7°, and the
plane is refused.

- **The warning.** The report estimates the error as `oblique_departure`, a share of the
  input: how far the energy of each plane wave's s and p part departs from $1-R$, added in
  magnitude, since in a round beam the two cancel in the energy but not in the field. Above 1 % an
  {py:class}`~solprop.exceptions.ObliqueInterfaceWarning` names `model="fresnel"`. For a p beam
  from glass into air that begins near 7° in the glass. Where
  the warning begins, the estimate is within about 25 % of the true error between glass and
  air, and within about a factor of 2 at a high contrast of index.
- **The refusal.** Where the plane would also leave with
  more energy than it brought, a `CouplingError` takes the warning's place, with the ratio of the
  two energies: from glass into air for p light, and into glass at steep angles
  for s light. Light whose energy falls, s light into air or a mixture of s and p, is only warned
  of, and its error can be as large. A gain with an estimated error below 1 %, as of p light from a
  gas into vacuum, is admitted.
- **The remedy** is `model="fresnel"`, or `"reflectionless"` for a coated surface. A radial plane
  takes neither, because it cannot hold the difference between s and p: build the plane on a
  `FreeGrid` for them. The default gives energy to light that is
  evanescent in the first medium too, and where most of the estimate comes from such light, the
  warning or the refusal says so and names how to remove it:
  `FreeSpace(0.0, first, band_limit=1.57)`. If that gap refuses light in the space window's
  outer band, give it `edge_tolerance=1.0`: a gap of no length moves no light there.

On a Cartesian plane the two oblique models give a one-component beam
its second component, because a wave off the grid's axes holds s and p at once; a run
that continues the plane must then have two components too, with `jones=(1, 0)` in its own
beam. Their reports give

- `totally_reflected`, the energy in waves beyond the critical angle, part of the loss;
- `grazing_share`, the share of the transmitted energy within 5.7° of grazing
  ($\cos\theta_2<0.1$). The reflectionless model is refused above $10^{-4}$, since a real
  surface reflects most of that light, unless it is below $10^{-12}$ of the input;
- `evanescent_share`, the share of the input, by $|\mathbf E_\perp|^2$, in waves that are
  evanescent in the first medium. They carry no energy but could tunnel into a denser second
  medium, which no model here describes. Above rounding they are refused, and the gap above removes
  them; below it they are set to zero.

**Glass that absorbs.** The coefficients use the real index. A medium may absorb where there is no
light, as a real glass does at the ends of its range; it is refused where
$x/|\cos^2\theta|$, with $x=|\operatorname{Im}n|/\operatorname{Re}n$, averaged over the incident
energy exceeds $10^{-4}$. One wave counts at most $8\sqrt{x}$, about what absorption changes at
the critical angle, and at most 1. Totally reflected light counts, so a metal is refused at
any angle. This average is an estimate of what the neglected absorption would change, not a
bound. For most light it is far too high. It can be too low by a factor of about 4, for steep
p-polarised light that is totally reflected, and by up to 20 at the critical angle between
nearly equal media. An admitted plane can therefore be wrong by a few $10^{-4}$ of its energy.

## What a single pass leaves out

Light goes through each crystal and each plate once. What a bare face reflects is taken off the
energy, reported, and not followed.

- **Echoes.** Light reflected at the back face and again at the front leaves later, by a round trip,
  with the share $R^2$ of the pulse's energy. The exit account gives the round trip beside the
  pulse's length (`round_trip`, `duration`), and a plate's report gives `round_trip_delay_slow` and
  `_fast`. If the round trip is much longer than the pulse, the echo is a weak, separate pulse, and
  the main one is right without it.
- **Étalon fringes.** If the pulse is longer than the round trip, its echo overlaps it and the two
  interfere. The transmission then changes with wavelength, by about $\pm2R$ of itself, and a single
  pass gives only the mean. This is the case of a thin plate or crystal with a long pulse. Take these
  results as wrong by up to that much, or coat the faces and take `"reflectionless"`.
- **Coatings**, beyond "reflects nothing".
- **The air gap of a wedge pair.** Two wedges of one crystal with parallel outer faces act as a plate
  whose thickness their translation sets, and can be modelled as one. The thin tilted air layer
  between them, and its reflections, are left out. The tutorial on a
  [wedge interferometer](../../auto_tutorials/free_space/plot_16_wedge_interferometer.rst) scans a
  delay with such pairs, each modelled as a plate.

This puts numbers on the first two for 0.1 mm of BBO with bare faces, s light at normal
incidence:

```python
reflected = loss["BBO", 0, "s"]
thin = LinearPlate(bbo, 0.1e-3, outside=air, face="fresnel", orientation=cut_23)
_, report = transport(probe, [thin])
late = report.elements[0].diagnostics["round_trip_delay_slow"]
once = (1 - reflected) ** 2
least = ((1 - reflected) / (1 + reflected)) ** 2  # the slab's own fringes, up to 1
print(f"echo: {100 * reflected**2:.2f} % of the energy, {late * 1e12:.2f} ps late")
print(f"single pass {once:.3f}; long pulse between {least:.3f} and 1.000")
```

It prints

```text
echo: 0.37 % of the energy, 1.12 ps late
single pass 0.882; long pulse between 0.784 and 1.000
```

A 100 fs pulse is over long before its echo, and the single pass is right. A pulse of
10 ps sees the fringes.

## Which energy each account reports

Every step of a chain has an account. The first three hand their energy on to the next to rounding;
the fibre's measures it slightly differently (below):

| step | what it is given | where it goes |
|---|---|---|
| into a crystal, `crystal_report().launch_members` | `given` | `launched`, `reflected`, `cut` |
| out of a crystal, `crystal_exit` | `inside` | `transmitted`, `reflected`, `totally_reflected` |
| plates, lenses and gaps, `transport` | `energy_in` | `energy_out`, `specified_loss`, `removed`, `approximation_error` |
| into a fibre, `couple(...).report` | `incident_energy` | `captured_energy`, and what the modes do not take |

`regrid` with `truncate` or `crop_band` sits outside them: it reports what it drops itself.

**Two ways to measure.** The energy of a beam is the flux through the plane, and the exact flux
counts all three components of the field. A plane stores $E_x$ and $E_y$; a reading that uses these
two alone gives only $\cos^2\theta$ of the energy of p light, and all of that of s light
([sizes](flux.md#a-field-planes-energy-includes-the-axial-field)).

- **The exact flux**: a crystal run's `energy` and `branch_energy`; every energy in the first
  three rows of the table; `plane.energy()`. They can be compared directly.
- **Without the axial field**: every `component_energy`, given beside the exact one as a
  diagnostic, and the `energy` of a free-space run. A free-space run launched from an exit plane
  therefore reports slightly less than the plane holds when the beam is steep and p-polarised.
- **Neither**: the `incident_energy` of a coupling into a fibre weighs all angles alike. It differs
  from the plane's energy at second order in the beam's angles.

**The launch account**, a {py:class}`~solprop.translate.crystal_launch.MemberAccount`, one for each
beam in the launch's order. Energies are in the grid's unit:

| field | what it is |
|---|---|
| `given` | the energy in front of the face, as requested; for a sum of pulses that of the summed field |
| `reflected` | the energy the face reflects; zero to rounding for a reflectionless face |
| `launched` | the energy in the crystal per branch (slow, fast) and frequency bin; summed, it is `given` less `reflected` |
| `component_energy` | the energy in front of the face, without the axial field |
| `directions` | the unit wave normal of the beam's axis inside, per carrier and branch; NaN at a carrier the run does not hold |
| `removed_share` | the share of the beam cut before it was scaled to `given`; for a sum the largest of its pulses' own shares |

A field plane has two more, `cut` and `outside_box`
([an earlier stage](crystals.md#launching-from-an-earlier-stage)). For a member launched inside the
crystal, `given` is the energy inside, `reflected` is 0, and `component_energy` and `directions` are
`None`. The resolution in frequency tells which branch each colour of a broadband or two-colour
pulse enters: a crystal turned to the wrong azimuth shows here, as a pump on the wrong
branch. A file keeps the same numbers in its
[`/crystal/launch` group](../results/output.md#a-crystal-runs-record).

**The exit account**, an {py:class}`~solprop.processing.crystal_exit.ExitReport`. Its first four
rows are arrays over frequency:

| field | what it is |
|---|---|
| `inside` | the energy in the crystal just before the face, the sum of the next three |
| `transmitted` | what leaves; its sum is `outside.energy()` |
| `reflected` | what a Fresnel face reflects; zero to rounding for a reflectionless one |
| `totally_reflected` | what lies beyond the critical angle, or leaves along the face itself, all of which stays inside |
| `component_energy` | the transmitted energy, without the axial field |
| `grazing_share` | the share of the transmitted energy within 5.7° of grazing |
| `round_trip`, `duration` | the time to the front face and back, slow and fast, and the pulse's length: twice the rms width of its power, 0.85 of the full width at half maximum of a Gaussian |

**A plate's report** describes each mode at the grid's reference wavelength, on the beam's axis:
`group_delay_slow`, `displacement_slow_x`, `transmission_slow` and their like. A glass has no
modes of its own: its two delays and displacements are equal, `transmission_slow` is that of
light polarised along $x$ and `transmission_fast` that along $y$, which differ where the plate is
tilted and its faces are bare.

## A chain from start to finish

A pump makes a second harmonic in one crystal, and a second crystal is to make more. Two things
spoil it. The harmonic travels more slowly than the pump and arrives late. And the harmonic of
the second crystal adds to that of the first only if the two are in phase.

A plate between the crystals mends both. The pump is polarised along $y$ and the harmonic along $x$.
In a BBO plate with its optic axis along $x$ the pump is the slow, ordinary wave and the harmonic
the fast, extraordinary one, so the harmonic catches up. Turning the plate by some degrees then sets
the phase. The chain is a pump from air into 0.5 mm of BBO, a gap of 10 mm with the plate
in the middle, and another 0.5 mm of BBO. All faces are bare.

```python
from dataclasses import replace

from solprop.coupling import FreeSpace

length = 0.5e-3
grid = FieldGrid.from_limits(length, wavelength, (450e-9, 1.4e-6), 500e-15)
space = LineGrid(300e-6, 64)
cut = CrystalOrientation.from_wave_normal(match.theta, math.pi / 2)


def energies(plane):  # of the pump and of the harmonic, J/m
    spectrum, blue = plane.spectral_energy(), plane.grid.omega > 1.5 * omega
    return spectrum[~blue].sum(), spectrum[blue].sum()


# The first crystal, launched from air and left through its back face.
pump = GaussianPulse(wavelength=wavelength, fwhm=60e-15, energy=0.5e-3)  # 0.5 mJ/m
beam = CrystalLaunch.external(
    SpatialPulse(pump, 80e-6), angle=(0.0, 0.0), polarisation="s"
)
first = crystal(grid, space, cut, beam, cutoff_fraction=1.0)
(entering,) = first.crystal_report().launch_members
behind_first, leaving = crystal_exit(first.run(progress="none"), Face(air, "fresnel"))
print(
    f"in air {entering.given * 1e3:.4f} mJ/m, at the exit {leaving.inside.sum() * 1e3:.4f}"
)
red, blue = energies(behind_first)
print(f"behind the first crystal: pump {red * 1e3:.4f}, harmonic {blue * 1e3:.4f} mJ/m")
print(f"the harmonic is {lag(behind_first) * 1e15:+.1f} fs behind the pump")

# The plate, at two tilts, and the second crystal.
thickness, gap = 0.1e-3, 10e-3
for tilt in (0.1, 0.35):  # rad
    plate = LinearPlate(
        bbo,
        thickness,
        outside=air,
        face="fresnel",
        orientation=in_face,
        tilt=("y", tilt),
        reference="y",  # the pump keeps its place in the time window
    )
    rest = FreeSpace(gap / 2 - thickness * math.cos(tilt), air)
    arriving, ledger = transport(behind_first, [FreeSpace(gap / 2, air), plate, rest])
    # The plane's grid has the first crystal's length: state the second's.
    own = replace(arriving.grid, length=length)
    second = crystal(
        own, space, cut, CrystalLaunch.plane(arriving), cutoff_fraction=1.0
    )
    (account,) = second.crystal_report().launch_members
    final, last = crystal_exit(second.run(progress="none"), Face(air, "fresnel"))
    red, blue = energies(final)
    print(
        f"tilt {tilt} rad: lag {lag(arriving) * 1e15:+.1f} fs, "
        f"pump {red * 1e3:.4f}, harmonic {blue * 1e3:.4f} mJ/m"
    )
    # Every account closes, and hands on what the next is given.
    assert math.isclose(ledger.energy_in, leaving.transmitted.sum(), rel_tol=1e-9)
    assert math.isclose(account.given, ledger.energy_out, rel_tol=1e-9)
    inside_second = account.launched.sum() + account.reflected + account.cut
    assert math.isclose(inside_second, account.given, rel_tol=1e-9)
```

It prints

```text
in air 0.5000 mJ/m, at the exit 0.4696
behind the first crystal: pump 0.3808, harmonic 0.0602 mJ/m
the harmonic is +25.4 fs behind the pump
tilt 0.1 rad: lag -1.8 fs, pump 0.2375, harmonic 0.1065 mJ/m
tilt 0.35 rad: lag -0.7 fs, pump 0.3163, harmonic 0.0229 mJ/m
```

The plate moves the harmonic from 25 fs behind the pump to 2 fs ahead of it. The timing is nearly the
same at both tilts, and the phase is not: at 0.1 rad the second crystal adds 77 % to the harmonic,
and at 0.35 rad it turns more than half of it back into pump. On the bench the phase of the coatings adds to
this, so scan the tilt there as here. The assertions at the end of the loop check that each account
hands on what the next one is given. Twice the nodes, a time window of 800 fs or a tolerance of 1e-7
changes none of the digits printed.

The worked example of a
[frequency tripler](../../auto_examples/crystals/plot_02_frequency_tripler.rst) is a chain at full
size: 800 nm to 266 nm for 30 fs pulses, with a delay plate and a waveplate between two crystals.

To go on into a fibre, or to bring in a second beam, see
[launching from an earlier stage](crystals.md#launching-from-an-earlier-stage) and
[coupling simulations](../workflows/coupling.md#composing-simulations).

The model, its derivation and the checks behind it are
[SEP 62](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0062-faces-plates-handover.md).
