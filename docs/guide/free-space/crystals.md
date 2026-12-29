# χ⁽²⁾ crystals

A crystal run propagates light through a birefringent crystal with a second-order
(χ⁽²⁾) nonlinear tensor: second-harmonic generation (SHG), sum-frequency generation
(SFG), parametric amplification
and the cascaded phase, with walk-off, group-velocity mismatch and diffraction in one
calculation. It is built with {py:meth}`Simulation.from_crystal
<solprop.driver.simulation.Simulation.from_crystal>` on a plane wave, a line or a
Cartesian grid. On a field grid it runs on the native backend's CPU build, which the
settings choose by default, and the reference backend, `numpy_ref`, runs everything this
page describes ([Backends](#backends)). A medium may add an isotropic,
instantaneous Kerr term beside the tensor ([below](#the-kerr-term)). The model and its
derivations are
[SEP 8](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0008-quadratic-crystal-optics.md); this page states how to set
up a run, what the run reports, and the limits of the model as built. The
[type I SHG tutorial](../../auto_tutorials/free_space/plot_13_crystal_shg.rst) runs a
complete case on a line and compares the harmonic's walk-off with its closed form, and
the [noncollinear amplifier example](../../auto_examples/crystals/plot_00_noncollinear_opa.rst)
runs a parametric amplifier at full length against the collinear one.

Every threshold of the route, the controller's tolerance and the mask-warning level are
stated by the caller: **none has a default**. The launch budget has one, the rounding
level the free-space route's launch allows ([below](#the-launch)). The values in the
examples on this page are illustrative for those examples, not recommendations.

## What the route solves

At each transverse wavevector $\mathbf q$ and frequency $\omega$ a crystal has two
forward plane waves, the roots of its linear eigenproblem with forward axial flux
(SEP 8 §4.2). The state holds the two **equal-flux amplitudes** $a_j$ of those branches,
in V/m, such that branch $j$ carries the cycle-averaged axial Poynting flux
$\tfrac12\varepsilon_0c\lvert a_j\rvert^2$ (§4.4). The branches are ordered **slow
first**, the larger axial wavenumber $k_z$ before the smaller, and the laboratory
electric field of a column is $\mathbf E=F_E\,a$, its longitudinal component included.
The nonlinear polarisation is formed from that field with the crystal's tensor and
projected back onto the two forward branches (§4.3). Each branch's polarisation turns
with frequency and with $\mathbf q$, as the crystal's eigenmodes do; nothing is carried
as a fixed Jones vector.

The transverse grid sets the geometry and the measure of every energy:

| grid | columns | energies | powers |
|---|---|---|---|
| {py:class}`~solprop.grid.PlaneWaveGrid` | one, $\mathbf q=0$ | J/m² (a fluence) | W/m² |
| {py:class}`~solprop.grid.LineGrid` | $q_x$, uniform in $y$ | J/m, per metre of $y$ | W/m |
| {py:class}`~solprop.grid.FreeGrid` | $(q_x, q_y)$ | J | W |

The time axis is a field grid ({py:class}`~solprop.grid.FieldGrid`) or an envelope grid
({py:class}`~solprop.grid.EnvelopeGrid`), which needs more than a field grid does
([below](#envelope-grids)).

The run's moving frame, {py:class}`~solprop.crystal.frame.CrystalFrame`, is the group
delay per length of a branch at a wavelength, `CrystalFrame.branch(label,
wavelength=...)`, or one given directly in s/m, `CrystalFrame.direct(group_delay)`. With
`frame=None` the run takes the branch of a launch of one labelled member at the grid's
reference wavelength, as requested (an envelope grid's carrier moves, the frame does
not); a launch of laboratory fields, or of several members, is refused
until it states `frame=`. The operator advances each sample by $k_z-\beta_1\omega$, with
$\beta_1$ the frame's group delay per length, so light at that group delay stays put in
the time window and other light drifts by its difference in group delay times the
length. The window must hold that drift, the group-velocity mismatch over the crystal;
the `group_delay` of each wave of a phase match gives it.

## Stating a run

A run needs a medium, an orientation, the grids, a launch and the thresholds:

- **The medium**, {py:class}`~solprop.crystal.medium.CrystalMedium`: the three principal index
  models, each one model per axis, and the tensor in the principal frame.
  {py:meth}`~solprop.crystal.medium.CrystalMedium.uniaxial` takes the ordinary and extraordinary
  models, with the optic axis along principal axis 3; the general constructor takes three
  models for a biaxial crystal. optmat's crystal models are per ray (`axis="o"` or
  `"e"`; [materials](../media/materials.md)). The tensor is contracted, a 3 × 6 matrix in
  m/V whose columns are the products (xx, yy, zz, yz, xz, xy); `form="d"` or
  `form="chi2"` says whether it holds $d$ or $\chi^{(2)}=2d$, and `source` its
  citation. solprop ships no χ⁽²⁾ data: take a measured tensor from its cited source,
  with the frame and signs that source states (SEP 8 §5.3).
- **The orientation**, {py:class}`~solprop.crystal.medium.CrystalOrientation`:
  `from_wave_normal(theta, phi, psi)` puts the laboratory $z$ axis at polar angle `theta`
  from principal axis 3 and azimuth `phi` from axis 1; at `psi = 0` the laboratory $x$
  axis lies in the plane of $z$ and axis 3, and `psi` rolls $x$ and $y$ about $z$.
- **The launch**, {py:class}`~solprop.crystal.launch.CrystalLaunch`, below.
- **The thresholds**, {py:class}`~solprop.crystal.thresholds.CrystalThresholds`, every field stated
  ([below](#thresholds-have-no-defaults)).
- **The settings**: a stated `controller`. The backend may be left at its default,
  `"auto"`, which is the native backend; what the native backend does not run on this
  route is refused by name, and `backend="numpy_ref"` runs it
  ([Backends](#backends)). The crystal row of
  the [route defaults](../numerics/choosing-a-stepper.md#the-defaults) holds no tolerance.
  `mask_warning` (a level, or `None` for never) is a required keyword; `launch_budget`
  is optional ([below](#the-launch)).

This builds and runs type I second-harmonic generation on a plane wave, with optmat's
BBO indices (Tamošauskas *et al.*,
[doi:10.1364/OME.8.001410](https://doi.org/10.1364/OME.8.001410)) and a model tensor:

```python
import math

import numpy as np
from optmat.solid.models.registry import default_model

from solprop.constants import C
from solprop.crystal import (
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
    CrystalThresholds,
    crystal_phase_matching,
)
from solprop.driver import Simulation, SimulationSettings
from solprop.grid import FieldGrid, PlaneWaveGrid
from solprop.physdata.glasses import OptmatGlass
from solprop.pulses import GaussianPulse
from solprop.stats import StatsSpec
from solprop.stepper import PIController

ordinary = OptmatGlass.from_model(default_model("BBO", axis="o"))
extraordinary = OptmatGlass.from_model(default_model("BBO", axis="e"))

# A model tensor, not BBO's measured coefficients: d22 = 1 pm/V, d21 = d16 = -d22.
d = np.zeros((3, 6))
d[1, 1] = 1e-12
d[1, 0] = d[0, 5] = -1e-12
medium = CrystalMedium.uniaxial(
    ordinary=ordinary,
    extraordinary=extraordinary,
    chi2=d,
    form="d",
    source="model tensor for illustration, not a crystal's measured coefficients",
    symmetry_tolerance=1e-15,  # illustrative
)

wavelength, length = 800e-9, 100e-6
omega = 2 * math.pi * C / wavelength
(match,) = crystal_phase_matching(
    medium,
    omega_pair=(omega, omega),
    branches=("ordinary", "ordinary", "extraordinary"),
    interval=(0.3, 0.7),
    phi=math.pi / 2,
    length=length,
    tangential_fraction=0.1,  # illustrative
    n_scan=16,
)

thresholds = CrystalThresholds(  # illustrative values for this example, not advice
    cutoff_fraction=1.0,
    separation_margin=1e-3,
    angular_margin=0.05,
    birefringence_tolerance=1e-4,
    n_band_samples=16,
    anchor_tolerance=1e-3,
    sign_bound=0.5,
    product_margin=0.5,
)
simulation = Simulation.from_crystal(
    FieldGrid.from_limits(length, wavelength, (350e-9, 1.2e-6), 600e-15),
    PlaneWaveGrid(),
    medium,
    CrystalOrientation.from_wave_normal(match.theta, math.pi / 2),
    CrystalLaunch.ordinary(
        GaussianPulse(wavelength=wavelength, fwhm=100e-15, energy=1.0)  # 1 J/m^2
    ),
    thresholds=thresholds,
    settings=SimulationSettings(
        backend="numpy_ref",
        controller=PIController(rtol=1e-6, atol=0.0),  # illustrative tolerance
        save_planes=[0.0, length],
        stats=StatsSpec(names=("energy", "branch_energy", "mask_shares")),
    ),
    mask_warning=1e-3,  # illustrative
)
output = simulation.run(progress="none")
print(f"theta {math.degrees(match.theta):.2f} deg")
print("branch energies at the exit, J/m^2:", output["stats/branch_energy"][-1])
```

The launch sits on the ordinary branch, which is the slow one here, and the harmonic
grows on the extraordinary, fast branch. Every index model must cover the whole active
band, which reaches beyond the requested wavelengths: a frequency of the band outside a
model's range is refused by name.

### The launch

A {py:class}`~solprop.crystal.launch.CrystalLaunch` member is one beam, one sampled
field or one field plane, launched one of five ways:

- **On a branch, by label**: `CrystalLaunch.ordinary(beam)`, `.extraordinary`, `.slow`,
  `.fast`, or `.branch(label, beam)` with `"in_plane"` and `"out_of_plane"` for a biaxial
  crystal. The beam's scalar shape goes on that branch at every sample and keeps the
  branch's own polarisation. A label is turned into a root at each frequency at
  $\mathbf q=0$. In a biaxial crystal whose wave normal lies along a principal axis,
  two principal planes contain it, so a label is ambiguous; the frame names the plane by
  its normal axis (`CrystalFrame.branch(label, wavelength=..., plane_normal_axis=...)`),
  and without it the build is refused with
  {py:class}`~solprop.exceptions.PlaneNormalRequiredError`.
- **As laboratory fields**: `CrystalLaunch.fields(beam)`. The beam's two Jones components
  are the laboratory $x$ and $y$ fields inside the crystal, projected on the two branches
  at each sample by a 2 × 2 solve; a temporal pulse on the plane wave gives them as
  `jones=`. A temporal pulse is scalar, one spectrum of shape `(1, 1, n_omega)`, under
  either kind of member: one built with more polarisation components is refused, not
  cut to its first. A laboratory-field member takes no tilt.
- **From outside**, through the crystal's entrance face: `CrystalLaunch.external(beam,
  angle=..., polarisation=...)`. The angle and the energy are those of the beam in front
  of the crystal ([below](#launching-from-outside-the-crystal)).
- **As a sampled field** inside the crystal: `CrystalLaunch.sampled(...)`, an array used
  as given and never rescaled ([below](#launching-a-sampled-field)).
- **As a field plane** of an earlier stage, through the entrance face:
  `CrystalLaunch.plane(plane)`, also as given, at its true place and time
  ([below](#launching-from-an-earlier-stage)).

Members of every kind combine with `+`, and a launch of several members, or of one that is
not on a named branch, states its frame. The rest of this section is about the first two
kinds, the beams that start inside the crystal. Each is
scaled alone to its requested energy in the grid's
measure (J/m², J/m or J), read from its temporal pulse as
{py:class}`~solprop.pulses.SpatialPulse` reads it: the equal-flux energy, the
time-integrated axial flux. The beam is a temporal pulse on the plane wave and a
{py:class}`~solprop.pulses.SpatialPulse` on a line or a Cartesian grid. Its `tilt` and
`displacement` apply at the launch plane, after `propz`, as on the free-space route: a
negative `propz` puts the waist inside the crystal, carried there by each branch's own
operator, so that an extraordinary beam's waist lands displaced by its walk-off over
the distance between the waist and the launch plane. `tilt` is the internal wave-normal
angle on the member's branch, in or out of a principal plane: the transverse wavevector is
$n_j(\hat{\mathbf s})(\omega/c)\sin\theta$, with $n_j(\hat{\mathbf s})$ the branch's phase
index along the requested wave normal $\hat{\mathbf s}$, not along $z$. Such a beam starts
inside the crystal: it crosses no face, and no Fresnel factor is applied, even in a run
that has an entrance face.

**The launch budget.** The launch is built as the free-space route builds
{py:class}`~solprop.pulses.SpatialPulse`: what the grid and the mask cannot hold is
zeroed, and then each member is rescaled to its requested energy. Spectrum outside the
active band is cut and rescaled away, as on the free-space route, and not judged: a
member is rescaled to its requested energy from its in-band part, however small. A
420 nm, 30 fs pulse on a grid whose active band is 459 to 3879 nm has, as sampled on a
100 fs window, 4.9e-9 of its energy in band; construction builds it with no warning at
its full requested energy, as a spectrum peaked at the band's edge, and
`launch_removed_share` does not show it. A run with the default boundary check then
stops at the launch with a `BoundaryError`: the edge-peaked spectrum is long in time,
and 0.535 of the energy lies in the time window's guards. Put
each member's carrier inside the active band. The
transverse content off the sample mask or outside the product box is judged: its share of
the member's in-band norm may not exceed the budget in force, the larger of
`launch_budget` and the rounding share $8\,n_{\rm columns}n_\omega\epsilon$ the forming
transforms leave ({py:func}`~solprop.pulses.rounding_share`, the free-space route's own
allowance). The default, `launch_budget=0.0`, admits that rounding only; a member above
the budget is refused, with a remedy that names the transverse sampling or the mask, and
a larger budget may be stated. The
[construction report](#the-construction-report) gives the largest share as
`launch_removed_share`, and the budget in force. For a Gaussian, if the share of its
squared norm beyond the box, and beyond the window, is $\operatorname{erfc}(a)$ on each
axis, the grid needs about $2a^2/(f\pi)$ samples per axis at product margin $f$: for
example about 32 at $f=0.5$ for a share of 1e-12. On a 16-sample line no Gaussian fits
the default: a 120 µm waist on a 600 µm window leaves 2.5e-7 outside the box. The window
is checked separately: a beam whose launch-plane fluence exceeds 1e-6 of its peak at the
window's edge is refused. The launch cuts at the **active** band, which reaches beyond
the requested wavelength limits: content between a requested limit and the active
band's edge is launched, then removed in flight by the spectral collar, whose removal
`absorbed_energy` does not integrate. A 390 nm, 30 fs
pulse on a grid requested from 400 nm to 2 µm, almost wholly inside the active band, is
admitted and then kept 0.236 of its energy over 100 µm (measured as the launch was first
built). Keep the pulse's spectrum inside the
requested limits.

A `CrystalSpec` copied with `dataclasses.replace` and given to `Simulation` launches as
a fresh `Simulation.from_crystal` of its fields does: when the copy changed anything the
launch is realised from (the launch, the transverse grid, the medium, the orientation,
the frame, the thresholds, the entrance face or the launch budget), or the run is built
on another time grid, the launch is realised again, and with a medium whose ordinary wave
is the other branch, goes onto it. The frame is one of those fields: a copy keeps a defaulted frame
(the original launch's branch at the original carrier), so replace `frame` too when
changing the launch's label or the grid's carrier.

### Launching from outside the crystal

In the laboratory the beam is set up in air: its angle is measured there, and the energy
meter stands in front of the crystal. `CrystalLaunch.external` takes the beam in those
terms, and the run's `entrance`, a {py:class}`~solprop.crystal.face.Face`, takes it through
the crystal's front face. The face is plane and normal to $z$; to tilt the crystal, tilt
the beam and turn the orientation.

This doubles an 800 nm beam that arrives at 0.1 rad (5.7°), on a line grid. It goes on
from the example above, with the same crystal, wavelength and length:

```python
from dataclasses import replace

from solprop.crystal import CrystalFrame, Face
from solprop.grid import LineGrid
from solprop.pulses import SpatialPulse
from solprop.spatial import SpatialMedium

angle = -0.1  # rad, in the air in front of the crystal; towards -x
index = ordinary.index(np.array([omega])).real[0]
inside = math.asin(math.sin(angle) / index)  # Snell's law, for the ordinary wave


def outside_run(model):
    pulse = GaussianPulse(wavelength=wavelength, fwhm=50e-15, energy=1e-3)  # 1 mJ/m
    return Simulation.from_crystal(
        FieldGrid.from_limits(length, wavelength, (350e-9, 1.2e-6), 300e-15),
        LineGrid(200e-6, 270),  # x from -200 to 200 um, 1.48 um apart
        medium,
        # The optic axis leans towards -x, as the beam does: cut the crystal so that
        # the refracted beam, not the face's normal, meets it at the matching angle.
        CrystalOrientation.from_wave_normal(match.theta - inside, math.pi / 2),
        CrystalLaunch.external(
            SpatialPulse(pulse, 40e-6), angle=(angle, 0.0), polarisation="s"
        ),
        entrance=Face(SpatialMedium("Air", pressure=1.0), model),
        frame=CrystalFrame.branch("ordinary", wavelength=wavelength),
        thresholds=replace(thresholds, cutoff_fraction=1.55),  # illustrative
        settings=SimulationSettings(
            controller=PIController(rtol=1e-4, atol=0.0),  # illustrative tolerance
            save_planes=[0.0, length],
        ),
        mask_warning=None,
    )


for model in ("reflectionless", "fresnel"):
    tilted = outside_run(model)
    account = tilted.crystal_report().launch_members[0]
    slow, fast = account.launched.sum(axis=1)  # over frequency
    print(
        f"{model}: {account.given * 1e3:.4f} mJ/m before the face, "
        f"{account.reflected * 1e3:.4f} reflected, {slow * 1e3:.4f} on the slow "
        f"branch, {fast * 1e3:.4f} on the fast"
    )

# The wave normal inside, on the slow (ordinary) branch: Snell's law again.
normal = account.directions[0, 0]
print(f"{normal[0]:.5f} against {math.sin(inside):.5f}")

# The numbers quoted below.
assert abs(account.reflected / account.given - 0.0624) < 1e-4
assert abs((slow + fast + account.reflected) / account.given - 1.0) < 1e-12

tilted_output = tilted.run(progress="none")
print("branch energies at the exit, J/m:", tilted_output["stats/branch_energy"][-1])
```

It prints

```text
reflectionless: 1.0000 mJ/m before the face, 0.0000 reflected, 1.0000 on the slow branch, 0.0000 on the fast
fresnel: 1.0000 mJ/m before the face, 0.0624 reflected, 0.9376 on the slow branch, 0.0000 on the fast
-0.06013 against -0.06011
branch energies at the exit, J/m: [9.26451548e-04 1.11792355e-05]
```

The energies are per metre of $y$, as on every line grid. The two directions differ in the
last digit by the index of air, which the hand calculation leaves out. An s wave has its
field normal to the plane of incidence. Here that plane holds the optic axis, so all of the
beam becomes the ordinary wave. With the axis out of that plane s and p each feed both
branches, and the launched energies say in what shares.

For a beam from the other side, `angle=(0.1, 0.0)`, turn the crystal with it: the same
cut and half a turn about $z$, `from_wave_normal(match.theta - inside, math.pi / 2,
math.pi)` with `inside` still that of −0.1 rad. The run is then the mirror image, with the
same energies.

**Which face model.**

- `"reflectionless"` refracts each plane wave and keeps its energy: nothing is reflected.
  It is the closest model to an anti-reflection-coated face, and the one to take when the
  energy inside the crystal is what you know.
- `"fresnel"` is a bare, polished face. Each plane wave is reflected and transmitted as
  Maxwell's equations require, so s and p, and the two branches, lose different shares.
  In the example 6.24 % is reflected.

Both give the same directions inside the crystal. Neither describes a real coating, whose
phase and wavelength dependence are left out, nor light reflected back and forth between
the two faces: the reflected energy is reported and not followed further. The
run's output is the field inside the crystal at the last plane;
{py:func}`~solprop.processing.crystal_exit.crystal_exit` reads it outside, through an
exit face, on a line or Cartesian grid ([below](#the-field-outside-the-crystal)).

**What to state.**

- `angle` is two tilts $(\theta_x,\theta_y)$ in rad, the axis of the beam in the outside
  medium being $(\sin\theta_x,\sin\theta_y,\cdot)$, or one angle from $z$ with the
  `azimuth` of the plane of incidence. A line grid takes a tilt in $x$ alone, and a plane
  wave takes normal incidence alone.
- `polarisation` is `"s"`, `"p"`, or two complex components $(x', y')$ in the beam's own
  transverse axes, which are $x$ and $y$ turned with the beam, in the optics convention
  ($e^{-i\omega t}$). Only their ratio matters: the energy is the beam's. At normal
  incidence s is along $y$ and p along $x$, unless `azimuth` says otherwise.
- The beam's waist is its own, measured across its axis, not across the face. `propz` is
  the distance from the waist to the face along the axis (negative for a waist beyond the
  face, as if the outside medium went on), and `displacement` is the point where the axis
  crosses the face. The beam's own `tilt` and a two-component `jones` are refused, since
  `angle` and `polarisation` state them.
- The pulse's delay `t0` is its timing at the waist. Over `propz` the run takes off the
  group delay of light at the grid's reference wavelength, as for every
  {py:class}`~solprop.pulses.SpatialPulse`. A pulse of another colour therefore reaches the
  face later than `t0` by

  $$\Delta t=\mathtt{propz}\left(\frac{1}{v_g(\lambda)}-\frac{1}{v_g(\lambda_\text{ref})}\right),$$

  $v_g$ the group velocity in the outside medium: 17.8 fs for 515 nm against a reference of
  800 nm over 0.5 m of air at 1 bar. In vacuum, or with `propz=0`, it is zero. To have the
  pulse at the face at $t=0$, give it `t0` $=-\Delta t$; two colours that are to meet at the
  face need this each.
- The **energy** is that in front of the face, in the unit of the grid. What the grid
  cannot carry is cut first, within the launch budget, and the rest is scaled to the
  energy asked for; the face then takes its share.
- `Face(outside, model)`: the outside medium must be uniform. `SpatialMedium()` is vacuum.
  The face uses the real part of its index, so its loss must be small where the light is:
  the launch is refused when
  $|\mathrm{Im}\,n_a|/(\mathrm{Re}\,n_a\cos^2\theta)$, averaged over the energy of all the
  light from outside, exceeds 1e-4. Loss at wavelengths that hold no light does not count,
  so a real glass such as fused silica can be the outside medium. A run needs an `entrance`
  only for beams from outside and [field planes](#launching-from-an-earlier-stage), and only
  they cross it.

**Sizing the grid.** A beam at an angle needs more of the grid than one along $z$:

- *The spacing.* The beam's transverse wavenumber, $2\pi n_a\sin\theta_a/\lambda$, must lie
  inside the product box, the fraction $f$ (`product_margin`) of the grid's largest, and so
  must the beam's divergence and the blue side of its spectrum. For a Gaussian of waist $w$
  at the default launch budget,

  $$\Delta x<\frac{f\lambda_s}{2\,(n_a\sin\theta_a+\lambda_s/w)},$$

  with $\lambda_s$ the short wavelength at which the spectrum has fallen to about 1e-10 of
  its peak: a Gaussian beam has about 1e-10 of its energy beyond the transverse wavenumber
  $2\pi/w$. For the example $\lambda_s$ is 749 nm and the bound 1.58 µm; the beam is
  admitted at 1.65 µm and refused at 1.68 µm. For the same beam at 0.4 rad the bound is
  0.459 µm. A super-Gaussian has wider wings and needs a finer grid. In a pulse of several
  colours each is judged: one that the grid cannot hold is not made up from the others.
- *The cutoff fraction.* A fine grid also admits steep waves, and the run is refused if an
  optic axis lies among them, within `angular_margin`. The
  [admitted cone](#the-admitted-cone-and-the-gauges-tilt-limit) has the half-angle

  $$\theta_c=\min\!\left(\arcsin\frac{\hat q\,c}{n_{lo}\,\omega_{lo}},\ \arccos\frac{f_c}{n_{hi}}\right).$$

  The first term is the grid's and grows as $\Delta x$ falls; the second closes with
  `cutoff_fraction`, $f_c$, whatever the grid. In the example the axis lies 0.570 rad from
  $z$. The grid term alone gives 0.553 rad, which the margin of 0.05 rad takes past it;
  $f_c=1.55$ brings the cone to 0.449 rad. The cutoff must also let the beam through, so
  where the grid term does not clear the axis by itself it lies between two bounds:

  $$n_{hi}\cos(\theta_\text{axis}-\theta_\text{margin})<f_c<n\cos\theta,$$

  with $\theta_\text{axis}$ the axis's angle from $z$, $\theta_\text{margin}$ the
  `angular_margin`, and $n\cos\theta$ that of the refracted beam, the smaller of the two
  branches' at every wavelength of the beam, whichever branch the light is on. The
  construction report gives the lower bound (`cone.cutoff_to_clear`), 1.493 for the
  example. The upper one is 1.628, that of the fast branch at 800 nm, and a little less at
  the red end: 1.61 is admitted and 1.63 refused. For the same beam at 0.4 rad, with the
  crystal cut to match, 1.32 to 1.58 is admitted, 1.30 and 1.59 refused. Take $f_c$ near the lower
  bound, since a larger one also removes light generated at steeper angles. A transverse
  wave is kept or removed for both branches together, so a beam can be refused for the
  branch it does not use. Where only the beam's wings are cut, a larger `launch_budget` is
  another remedy.
- *The windows.* The pulse front of a tilted beam reaches one side of its footprint later
  than the other, and a beam far from its waist arrives later at its edge than on its axis.
  The grids are periodic, so what does not fit would come back at the other end of the
  window. Such a beam is refused: when the delay across the footprint, tilt and divergence
  together, exceeds half the time window; when the fluence at the edge of the space window
  exceeds 1e-6 of the peak; or when the beam's centre lies outside it. For a Gaussian at
  its waist the delay is about $5.3\,n_aw\tan\theta_a/c$, and the time window must be at
  least twice that, besides holding the pulse itself. With a waist of 60 µm the example's
  delay is 106 fs, refused in a window of 199 fs. At 0.4 rad and 40 µm it is 297 fs, refused
  in a window of 448 fs and admitted in one of 597 fs. These are the realised windows,
  `simulation.grid.t[-1] - simulation.grid.t[0]`: `from_limits` may make the window longer
  than the one asked for (398 fs for the example's 300 fs).

  A pulse that does not arrive at the centre of the window needs more. For a pulse whose
  delay and phases you state, such as a `GaussianPulse`: when its `t0`, its spectral phases
  or the dispersion over `propz` move its light by a time step or more, the
  launch is also refused if the pulse's furthest reach from the centre (its own length and
  those delays, which add with their signs) and the front's delay to one side (half the
  delay above) together exceed half the window. A 30 fs pulse with a waist of 68 µm at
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
    The message gives the `t0` that centres the pulse. If centring is not enough, widen the
    window, undo the chirp with `phases`, or use a smaller beam or angle, as it says. A
    spike of noise above a tenth of the peak, which a noise floor near 1e-2 of the peak can
    hold, counts as the pulse: cut the record to the pulse.
  - *Warned about*: fainter light is never refused for this. When more than 1e-4 of the
    energy lies beyond the window, the launch logs one warning with the share. That light
    comes back at the other end of the window. If it is a noise floor, cut the record to the
    pulse, or subtract the noise floor and taper the dark part of a spectrum to zero: a hard
    cut rings at its own edge. At a floor of 1e-2 of the peak no treatment tried silenced the
    warning for every record. If it is a second pulse, widen the window. The run's own boundary check may still stop such a run.

  Noise also has colours that the pulse does not. At wavelengths too short for the spacing
  they lie outside the product box, and the launch can be refused for that: remove them from
  the data. A delay inside the shape of a {py:class}`~solprop.pulses.CustomPulse`, or inside
  a pulse class of your own, is not known to the run, and alone it is never refused.
- *Close to grazing.* Light of a tightly focused, steep beam that travels along the face
  or away from it counts against the launch budget. Where the beam's cone reaches grazing,
  a column of the grid may fall so close to it that the sum over columns misreads the
  beam's energy, and the launch is then refused. The columns lie at multiples of $2\pi$ over
  the width of the window, so only another width moves one off grazing, and a fraction of a
  wavelength is enough; on a Cartesian grid change the width along the tilt. More points in
  the same window change nothing. A waist of a few wavelengths at a steep angle may be
  refused at any width: it needs a smaller angle, a wider waist or a larger launch budget.
  With a budget above 1e-6, colours may trade energy up to the budget, and `removed_share`
  does not show it.

**Reading the account.** `crystal_report().launch_members` holds one
{py:class}`~solprop.translate.crystal_launch.MemberAccount` per member, in the launch's
order, and the printed report one *launch member* row for each. Energies are in the grid's
unit:

| field | what it is |
|---|---|
| `given` | the energy in front of the face, as requested |
| `reflected` | the energy the face reflects; zero to rounding for a reflectionless face |
| `launched` | the energy in the crystal per branch (slow, fast) and frequency bin; summed, it is `given` less `reflected` |
| `component_energy` | the same field in front of the face as the free-space routes' [energy measure](flux.md) reads it. They weigh $E_x$ and $E_y$ alone, so p light reads low by $\cos^2\theta_a$: 1 % at 0.1 rad |
| `directions` | the unit wave normal of the beam's axis inside, per carrier and branch; NaN at a carrier the run does not hold |
| `removed_share` | the share of the beam cut before it was scaled to `given` |

A member launched inside the crystal has the same account: its `given` is the energy inside,
`reflected` is 0, and `component_energy` and `directions` are `None`.

The resolution in frequency tells which branch each colour of a broadband or two-colour
pulse enters. A crystal turned to the wrong azimuth shows here, as a pump on the wrong
branch. A file keeps the same numbers in its
[`/crystal/launch` group](../results/output.md#a-crystal-runs-record).

### Launching a sampled field

`CrystalLaunch.sampled` starts a run from an array inside the crystal, at the entrance
plane: another run's output, or a field computed elsewhere. It crosses no face, and it is
**never rescaled**. Give one of

- `branches=`, the equal-flux branch amplitudes, with the `gauge` they are stated in, the
  rule that fixes each branch's sign;
- `fields=`, the laboratory $E_x$ and $E_y$ in V/m, projected on the two branches.

Either has the shape `(n_columns, 2, n_omega)`, on the run's own transverse columns and
frequency bins, and `convention` says whether it is in the optics convention, as files are,
or in the kernel's (`"internal"`, which `branch_amplitudes` calls `"kernel"`). To launch
another energy, scale the array by the square root of the energy ratio. This sends half of
the first example's output into a second crystal like the first:

```python
from solprop.crystal import GAUGE_RULE
from solprop.processing.crystal import branch_amplitudes

exit_plane = branch_amplitudes(output, length)  # optics convention, V/m
second = Simulation.from_crystal(
    simulation.grid,
    PlaneWaveGrid(),
    medium,
    CrystalOrientation.from_wave_normal(match.theta, math.pi / 2),
    CrystalLaunch.sampled(
        branches=math.sqrt(0.5) * exit_plane, convention="optics", gauge=GAUGE_RULE
    ),
    frame=CrystalFrame.branch("ordinary", wavelength=wavelength),
    thresholds=thresholds,
    settings=simulation.settings,
    mask_warning=None,
)
(account,) = second.crystal_report().launch_members
print(f"{account.given:.4f} J/m^2 launched, share removed {account.removed_share:.1e}")
assert abs(account.given / output["stats/energy"][-1].sum() - 0.5) < 1e-9
```

A field computed elsewhere is transformed first. The values are unnormalised forward
transforms, over time and, on a line or Cartesian grid, across the beam, with the columns
in the order of the transverse grid's `k_x` and `k_y` (NumPy's, unshifted). In the optics
convention the spectrum is conjugated and its time origin is the centre of the window,
$t=0$; {py:func}`~solprop.fourier.spectrum_to_optics` does both
([the formula](../results/output.md#what-goes-in-and-in-which-convention)). This launches
a real field in V/m, a pulse that arrives 100 fs late, as the first crystal's ordinary
wave, which is polarised along $y$:

```python
from solprop.fourier import spectrum_to_optics

t = simulation.grid.t
delayed = t - 100e-15
e_y = 1e9 * np.exp(-2 * math.log(2) * (delayed / 50e-15) ** 2) * np.cos(omega * delayed)
fields = np.zeros((1, 2, simulation.grid.n_omega), dtype=complex)  # one column; x, y
fields[0, 1] = spectrum_to_optics(np.fft.rfft(e_y), kind="field")
from_field = Simulation.from_crystal(
    simulation.grid,
    PlaneWaveGrid(),
    medium,
    CrystalOrientation.from_wave_normal(match.theta, math.pi / 2),
    CrystalLaunch.sampled(fields=fields, convention="optics"),
    frame=CrystalFrame.branch("ordinary", wavelength=wavelength),
    thresholds=thresholds,
    settings=simulation.settings,
    mask_warning=None,
)
(account,) = from_field.crystal_report().launch_members

# By hand: n eps0 c / 2 times the integral of the squared envelope.
duration = 50e-15 * math.sqrt(math.pi / (4 * math.log(2)))
expected = 0.5 * index * 8.8541878e-12 * 299792458 * 1e9**2 * duration
print(f"{account.given:.3f} J/m^2 launched, {expected:.3f} by hand")
assert abs(account.given / expected - 1) < 1e-5
```

`np.conj(np.fft.rfft(np.fft.ifftshift(e_y)))` is the same spectrum. Given as `"internal"`,
the values are the plain transforms, without `spectrum_to_optics`.

With a transverse grid, take a real field `e` of shape `(n_y, n_x, n_t)`, sampled at the
grid's `x` and `y` (`n_y` = 1 on a line). One polarisation's columns are

```{code-block} python
across = np.fft.fft2(np.fft.rfft(e, axis=-1), axes=(0, 1))
columns = spectrum_to_optics(across.reshape(-1, grid.n_omega), kind="field")
```

The columns are flattened with $x$ running fastest, `i_x + n_x * i_y`: an array of shape
`(n_x, n_y, ...)` must be transposed first. On a square grid nothing can tell if it was
not. In both conventions, column `c` holds the plane wave that travels towards
$-(k_x,k_y)$ of the grid's own axes: the conversion changes time, not direction.

A field that is already a spectrum in the optics convention at each point, `spectrum`, takes
the inverse transform across the beam,
`n_x * n_y * np.fft.ifft2(spectrum, axes=(0, 1))`, flattened in the same way. `fft2` of it
would launch the mirror image, displaced and tilted to the other side, and that is not
refused either.

- The values are raw transform coefficients, whose scale depends on the grid. The run's grid
  must have the spacings and windows of the grid the array was made on. Only the shape can
  be checked: an array from another grid of the same shape is launched with a wrong energy,
  and nothing says so.
- An envelope grid must have its carrier on the frequency lattice already
  ([below](#the-carrier-moves-onto-the-lattice)); otherwise the run would move the carrier
  away from the samples, and the launch is refused with the grid to sample on.
- What lies off the sample mask or outside the product box is zeroed and not made up for,
  so its share is judged over every bin of the array, those outside the active band
  included. A field that filled columns beyond the product box while it propagated is
  refused at the default budget. The harmonic of a tilted beam does: its transverse
  wavenumber is twice the pump's. The output of the tilted run above has 1.2 % of its norm
  there, all of its harmonic. Run the first crystal again on a finer grid and launch that
  output: with half the spacing (`LineGrid(200e-6, 540)`) it is launched whole. Or state a
  `launch_budget` above the share, which drops that light.
- `given` in its account is the energy of the array; for `fields=`, of the part the sample
  mask admits.

### The field outside the crystal

A run ends inside the crystal, just before its back face. `crystal_exit` takes a saved
plane through that face and returns the field outside, as a
{py:class}`~solprop.coupling.plane.FieldPlane`, with an account of the energy. The exit
face is stated like the entrance: the medium behind it, and `"reflectionless"` or
`"fresnel"`. It has no default. This takes the beam of the example above along $z$, lets
it out through a bare face, and follows it to a screen 10 cm away with a 1 mm slit:

```python
from solprop.coupling import Aperture, FreeSpace, transport
from solprop.processing.crystal_exit import crystal_exit

angle = inside = 0.0  # the outside beam again, now along z
straight_output = outside_run("fresnel").run(progress="none")
air = SpatialMedium("Air", pressure=1.0)
exit_plane, leaving = crystal_exit(straight_output, Face(air, "fresnel"))
print(leaving)

screen = LineGrid(3e-3, 300)  # x from -3 to 3 mm, 20 um apart
to_screen = FreeSpace(0.1, air, output=screen, output_method="fresnel")
slit = Aperture(0.0, model_error=1e-3, shape="slit", extent=1e-3)
behind, ledger = transport(exit_plane, [to_screen, slit])

at_slit = ledger.elements[1]
second = exit_plane.grid.omega > 1.5 * omega  # the bins of the second harmonic
for name, bins, quoted in (("pump", ~second, 0.884), ("harmonic", second, 0.974)):
    share = at_slit.spectrum_out[bins].sum() / at_slit.spectrum_in[bins].sum()
    print(f"{name}: {share:.3f} of it passes the slit")
    assert abs(share - quoted) < 1e-3  # the numbers below

assert abs(leaving.transmitted.sum() / leaving.inside.sum() - 0.938) < 1e-3
```

It prints

```text
ExitReport: light leaving a crystal through its exit face
  model:             fresnel
  inside:            938.4 uJ/m
  transmitted:       880.6 uJ/m
  reflected:         57.83 uJ/m
  totally reflected: 0 J/m
  component energy:  880.6 uJ/m
  grazing share:     0.000e+00 of the transmitted energy
  round trip:        1.124 ps slow, 1.102 ps fast
  pulse duration:    42.52 fs (twice the rms)
pump: 0.884 of it passes the slit
harmonic: 0.974 of it passes the slit
```

The bare face lets 93.8 % of the light through. The slit passes more of the harmonic, which
spreads less.

**The plane.** It holds $E_x$ and $E_y$ outside, in V/m, on the run's own grids.

- Any saved plane can be read (`plane=` or `z=`), as if the crystal ended there. The last is
  the default. `field_plane(output, exit=face)` gives the plane without the account.
- It keeps its arrival time and its place: `exit_plane.reference.delay` is the delay that the
  run's moving frame removed, and `exit_plane.geometry.origin` lies at the length run, on the
  $z$ axis. Walk-off is in the field, not in the origin.
- It always has two components, so a run that takes it over on the same grid needs two:
  give that run's own beam `jones=(1, 0)`.
- A plane wave has no field plane, and is refused: run it on a line.

**The account**, an {py:class}`~solprop.processing.crystal_exit.ExitReport`. Its four
energies are arrays over frequency:

| field | what it is |
|---|---|
| `inside` | the energy in the crystal just before the face |
| `transmitted` | what leaves; its sum is `exit_plane.energy()` |
| `reflected` | what a Fresnel face reflects; zero to rounding for a reflectionless one |
| `totally_reflected` | what lies beyond the critical angle, all of which stays inside |
| `component_energy` | the transmitted energy as $E_x$ and $E_y$ alone give it, without the axial field |
| `grazing_share` | the share of the transmitted energy within 5.7° of grazing |
| `round_trip`, `duration` | the time to the front face and back, slow and fast, and the pulse's length |

`inside` is the sum of the next three. Reflected light is counted and not followed. The
last row says whether that matters: here the first echo leaves 1.1 ps after the
pulse, whose `duration` is 43 fs, so the two don't overlap. (`duration` is twice the rms width
of the intensity, 0.85 of the full width at half maximum of a Gaussian pulse, here 50 fs.)
With a pulse longer than the round trip they interfere, which a single pass does not describe.

**What is refused.** A reflectionless face, when more than 1e-4 of the energy leaves within
5.7° of grazing, where a bare face reflects much of it: take `"fresnel"`. An outside
medium that absorbs where the light is, by the rule of the entrance. A field with more than
$10^{-12}$ of its energy in waves off the crystal's mask, for which the crystal has no modes.

**Which energies are the exact flux.** The run's `energy` and `branch_energy`, the four
energies of the account, `exit_plane.energy()` and every energy of `transport` are the
exact axial flux, so they can be compared directly. `component_energy` is not: it is low by
$\sin^2\theta$ for p light. The statistics of a free-space run are not either
([where each measure is used](flux.md#a-field-planes-energy-includes-the-axial-field)): a
run launched from this plane reports slightly less than the plane holds when the beam is
steep and p-polarised.

**Going on.** {py:func}`~solprop.coupling.transport` carries the plane through lenses,
slits, mirrors and free space
([transport](../workflows/coupling.md#transporting-a-plane-between-planes)). The far-field
and aperture spectra that a crystal run refuses as statistics are read this way. A Fresnel
output plane is paraxial, in where light lands and in when it arrives. To keep the plane for
later, save it, and give its medium back when you load it. That is the medium behind the exit
face, not the crystal:

```python
from solprop.processing import load_field_plane, save_field_plane

save_field_plane(exit_plane, "crystal_exit.h5")
kept = load_field_plane("crystal_exit.h5", medium=air)
near, _ = transport(kept, [FreeSpace(1e-3, air)])  # 1 mm behind the crystal
```

The result is the same, to the last bit, as from the plane that was not saved.

### Launching from an earlier stage

`CrystalLaunch.plane` launches a field plane: the exit of another crystal, or of a fibre
brought into free space, or whatever `transport` returns. This sends the light that left the
crystal above into a second one, 1 mm of air behind it. A crystal is as long as its grid says,
and the plane's grid carries the length of the stage that made it, so state the new crystal's
with `replace` even where, as here, the two are equal:

```python
arriving, _ = transport(exit_plane, [FreeSpace(1e-3, air)])
next_stage = Simulation.from_crystal(
    replace(arriving.grid, length=length),  # this crystal's length
    LineGrid(200e-6, 270),  # the plane's own line
    medium,
    CrystalOrientation.from_wave_normal(match.theta, math.pi / 2),
    CrystalLaunch.plane(arriving),
    entrance=Face(air, "fresnel"),
    frame=CrystalFrame.branch("ordinary", wavelength=wavelength),
    thresholds=replace(thresholds, cutoff_fraction=1.55),  # as before
    settings=SimulationSettings(
        controller=PIController(rtol=1e-4, atol=0.0),  # illustrative tolerance
        save_planes=[0.0, length],
    ),
    mask_warning=None,
)
(account,) = next_stage.crystal_report().launch_members
print(
    f"{account.given * 1e6:.1f} uJ/m arrives, {account.reflected * 1e6:.1f} reflected"
)
closed = account.launched.sum() + account.reflected + account.cut
assert abs(closed / account.given - 1) < 1e-12
assert abs(account.given / leaving.transmitted.sum() - 1) < 1e-9
```

- **It is used as given.** The plane must be on the run's own time samples and transverse grid
  ({py:func}`~solprop.coupling.remap.regrid` changes the first), and in the medium outside the
  entrance face. It is never rescaled: to change its energy, put an
  {py:class}`~solprop.coupling.elements.Attenuator` before the crystal. A radial plane goes onto a
  Cartesian grid first.
- **Its axes are the run's.** The crystal's orientation is stated against the plane's own $x$,
  $y$ and normal. A {py:class}`~solprop.coupling.elements.Mirror` on the way turns them, and with them
  the sign of $d_\mathrm{eff}$ that the light meets.
- **Several beams.** Combine planes with `+`, with each other or with beams from outside:
  `CrystalLaunch.plane(signal) + CrystalLaunch.plane(pump)`. The first plane sets the run's axis
  and its time origin. Every later plane enters at its true place and time relative to the first:
  moved by its path origin and its held shift, delayed by its `reference`, with its carrier
  phase. Beams that are not planes lie where they are asked for, about the first plane's axis
  and its $t=0$. The planes must share their axes, lie on one plane to 1 nm along the normal
  (the report gives what was left as the **axial mismatch**), and be calibrated in phase and
  delay. A beam that was [built on its own](#a-beam-built-on-its-own) is stated on the first
  plane.
- **The window must hold them.** Moves in place and time are periodic, so a plane that would
  leave the window on one side and come back in on the other is refused. At most 1e-4 of its
  energy may cross the window's edge or end, and at most 1e-4, or what was there already, may
  end in the outer band or the time collar.
- **What is cut.** Light off the crystal's sample mask is cut; `cut` in the account is its
  energy, so `given` is the sum of `launched`, `reflected` and `cut`. `removed_share`, which
  `launch_budget` judges, is a share of the field's norm instead, and counts evanescent light,
  which carries no energy. Light outside the product box is *kept*, since the run that made the
  plane held it too: a crystal split in two gives the result of the whole one, if every run has
  the same absorber. The rate of the default one follows the run's own length, so give every
  stage the whole run's, `absorber=whole.settings.absorber`. `outside_box` is
  its share, and more than 1e-6 (or the launch budget, if larger) is warned about: it can fold
  back onto the grid, and needs a finer line from the first stage on.
- `crystal_exit` of such a run lies on the run's axis, further along it by the length run. Its
  `reference` is the first plane's plus what the crystal adds, so it is timed from the same
  origin as light that went round the crystal, and is calibrated if the first plane was.

(a-beam-built-on-its-own)=

**A beam built on its own.** The signal above has come some way, and its plane says so: its path
origin lies behind the first crystal and its `reference` holds the time taken. A pump made with
`PlaneGeometry(0.0)` has come no way at all, and is refused beside it, first for its place and then
for its time. State it on the signal's plane and clock, with the delay you want between them:

```python
from solprop.coupling import FieldPlane, PlaneGeometry, PlaneReference

pump = FieldPlane.from_pulse(
    SpatialPulse(
        GaussianPulse(wavelength=wavelength, fwhm=50e-15, energy=1e-4),  # 0.1 mJ/m
        60e-6,
        jones=(1.0, 0.0),
    ),
    arriving.grid,
    PlaneGeometry(0.0),
    space=LineGrid(200e-6, 270),
    medium=air,
)
delay = 20e-15  # the pump arrives 20 fs after the signal
pump = replace(
    pump,
    geometry=replace(arriving.geometry, held=(0.0, 0.0)),  # on the signal's axis
    reference=arriving.reference.plus(PlaneReference(0, delay)),
)
both = next_stage.with_input(CrystalLaunch.plane(arriving) + CrystalLaunch.plane(pump))
print(both.crystal_report())
```

The pump is then centred on the axis of the signal's path, not on a signal that is held aside, and
its samples are read along the signal's own $x$ and $y$. For a pump that follows the signal, keep
`held=arriving.geometry.held`.

**Another launch into the same crystal.** `couple(plane, port, model="crystal")` checks a plane
against the run's {py:meth}`~solprop.driver.simulation.Simulation.input_port` and returns the
same `CrystalLaunch`, bound to that port.
{py:meth}`~solprop.driver.simulation.Simulation.with_input` launches it, or any other
`CrystalLaunch`, without solving the crystal's branch tables again:

```python
from solprop.coupling import couple
from solprop.coupling.elements import Attenuator

weaker, _ = transport(arriving, [Attenuator(0.5)])
launch = couple(weaker, next_stage.input_port(), model="crystal")
half = next_stage.with_input(launch)
(weaker_account,) = half.crystal_report().launch_members
assert abs(weaker_account.given / account.given - 0.5) < 1e-12
```

- The frame, the face and the stated `launch_budget` are the first run's. The account, the record
  and the resume key are the new launch's.
- {py:meth}`~solprop.driver.simulation.Simulation.runner` takes the same launches one after
  another on [one backend](../setup/running.md#many-inputs-one-backend-the-runner).
- A split temporal collar limits the step to how fast the launched light walks off.
  `with_input` finds that limit again for each launch. A runner keeps one step limit, and refuses
  a launch that needs another: build its simulation with a `dz_max` below them all.
- A collar at the transverse grid's edge stays the first launch's, through a chain of
  `with_input` too. A launch that spreads beyond the band it was made for is warned about, and
  one it cannot absorb is refused. The band is in the resume key (`collar_band`), so such a run
  and one built afresh do not resume each other.
- A plane-wave crystal run has no input port, but takes a `CrystalLaunch` of pulses in the same
  way.

**A chain of stages** is these calls one after another: `crystal_exit`, `transport` through
plates, lenses and gaps, then the next crystal, or `couple` into a fibre. Two rules hold it
together.

- **State the geometry for a fibre, not for a crystal.** A guide or a free-space run has its
  entrance at the place its port says, so tell `transport` that the path ends there, with
  `geometry=port.geometry`. A crystal run takes its axis from the first plane it is given. Leave
  the planes as `transport` returns them: put into the port's coordinates, two beams lose the
  distance between their paths.
- **Four accounts follow the energy**, each to rounding, and what one hands on the next is given:

  | stage | what it is given | where it goes |
  |---|---|---|
  | exit face, `crystal_exit` | `inside` | `transmitted`, `reflected`, `totally_reflected` |
  | plates, lenses and gaps, `transport` | `energy_in` | `energy_out`, `specified_loss`, `removed`, `approximation_error` |
  | into a crystal, `crystal_report().launch_members` | `given` | `launched`, `reflected`, `cut` |
  | into a fibre, `couple(...).report` | `incident_energy` | `captured_energy`, and what the modes do not take |

  `regrid` with `truncate` or `crop_band` sits outside them: it reports what it drops itself. A
  polarisation that a fibre run does not carry is not captured either: an ordinary wave along $y$
  gives an efficiency of zero in a run of one polarisation along $x$, and no error.

  The accounts of a crystal's launch members are each member's own. Members of one colour on one
  branch interfere, so together they can launch anything from nothing to twice their sum: two
  equal ones launch four, two or no times the energy of one at a carrier phase of 0, $\pi/2$ or
  $\pi$ between them. The report gives the energy that the run starts with as **launched together**,
  beside the members' sum.

A crystal launch is exact at any angle. A coupling into a fibre under `scalar_paraxial` is not:
light steeper than $\theta_*$, where $1-\cos\theta_*$ is an eighth of `model_error`, counts in full
against the budget ([tilted beams](../workflows/coupling.md#the-admission-budget-and-the-report)). A
beam within the budget can still couple almost nothing, and the report's efficiency is the only
sign of it.

A beam from a radial run goes through
[`to_cartesian`](../workflows/coupling.md#a-radial-plane-on-a-cartesian-grid) before a crystal. Its
spacing there must hold the light in the *crystal's* product box as well, which ends at
`product_margin` $\times\,\pi/\Delta x$, not at $\pi/\Delta x$: watch `outside_box`.

### A beam that leaves at an angle

A crystal's grid is narrow, and a tilted beam soon walks off it. The tilted run above leaves at
0.1 rad on a line 0.4 mm wide, and a gap of 1 mm on that line is refused. The Fresnel output, on
a screen that reaches the beam, is refused at any distance: the line's 1.48 µm spacing is too
coarse for it. The crystal need not be run again: a gap of zero length puts the plane on a wider
line at the same spacing, or on a finer one, and changes nothing in the field. The new line's
spacing must stay below $\lambda/(2\sin\theta)$ for the shortest colour present: 2 µm for the
harmonic here, and 1.8 µm with the beam's own spread of angles. On a coarser line the light would
be read at another angle, and an {py:class}`~solprop.exceptions.OutputSpacingWarning` says so.

```python
from solprop.constants import C

tilted_plane, _ = crystal_exit(tilted_output, Face(air, "fresnel"))
distance, theta = 20e-3, 0.1
at = np.array([omega])
group_index = (air.index(at) + omega * air.dindex_domega(at)).real[0]
late = distance * group_index / C * (1 + theta**2 / 2)  # s, when light at theta arrives

# A wider line at the same spacing. The gap is then exact at any angle.
wider = FreeSpace(0.0, air, output=LineGrid(3e-3, 4050))
exact, _ = transport(tilted_plane, [wider, FreeSpace(distance, air, frame_delay=late)])

# A finer line, and a Fresnel screen.
finer = FreeSpace(0.0, air, output=LineGrid(200e-6, 600))
screen = LineGrid(2.4e-3, 1600)
gap = FreeSpace(distance, air, output=screen, output_method="fresnel", frame_delay=late)
paraxial, ledger = transport(tilted_plane, [finer, gap])
print(f"phase bound {ledger.elements[1].diagnostics['fresnel_phase_bound']:.0f} rad")
```

Without the `frame_delay`, light at 0.1 rad would come 0.33 ps late and leave the time window
([what the warning means](../workflows/coupling.md#transporting-a-plane-between-planes)). One
delay moves the whole beam, though, and the beam's spread of angles also spreads its arrival. At
100 mm, 6 % of the energy leaves the 0.40 ps window even with the right `frame_delay`. A window of
1.6 ps, given to the plane by `regrid` before the gap (`1200e-15` in `FieldGrid.from_limits`),
holds it all to $10^{-8}$.

**Which to take.** The wider line, as long as the grid stays affordable: it keeps the
crystal's spacing, and its half-width must leave the beam, at $L\tan\theta$, clear of the
outer tenth of the window. Further out, the Fresnel output. The nodes of its source line must
resolve the phase of the field and of the kernel together, which needs

$$\Delta x<\frac{\lambda_{\min}}{2\,[\sin\theta+(X+r)/L]},$$

with $X$ the half-width of the screen, $r$ the radius out to which the source plane holds light,
$\theta$ the steepest angle in the beam and $\lambda_{\min}$ the shortest wavelength of the time
grid's active band, in the medium:
`2 * math.pi * C / grid.omega[grid.active_mask].max()`, with `grid = exit_plane.grid`, over the
index there. Here that is 319 nm, a little below the 350 nm asked for, and the rule gives 0.7 µm.

**What the phase bound means.** `fresnel_phase_bound` is the largest phase error of the paraxial
kernel anywhere: for the shortest wavelength, from one edge of the source to the far edge of the
screen. For a tilted beam it is large, 13 rad here, while the beam is hardly changed. Most of
that phase is common to the whole beam, or a shift of it. What is left for light at
an angle $\theta$ is

- its place, short by $L(\tan\theta-\sin\theta)\approx L\theta^3/2$: 10 µm here, and 50 µm
  at 100 mm;
- its arrival, early by $3L\theta^4/8c$: 2.5 fs, and 12.5 fs;
- the beam's radius far from the crystal, smaller by the share $3\theta^2/2$: 1.5 %.

Look at these three, not at the bound. The energy is not affected, provided that the screen
holds the beam and resolves its angle, with nodes closer than $\lambda L/2X$;
`ledger.removed` shows the light beside the screen, with a warning above 1 %, and
`ledger.approximation_error` a screen that is too coarse. At 100 mm, nodes 11 µm apart read the energy
0.4 % too high, and nodes 2.8 µm apart read it right to 0.01 %. A coarse screen still gives the
right profile, but not the light's direction, so don't carry the field on from it. The screen
above, 3 µm apart, resolves the pump's angle and not the harmonic's.

### One colour or one beam

An `Attenuator` with a function of the angular frequency is a colour filter. Beams of one colour
that cross in the crystal have separated some way behind it, and a slit centred on one of them
takes it out. Position, angle and spectrum are read from the plane:

```python
from solprop.coupling import Attenuator


def read(plane):
    lit = plane.spectral_energy() > 1e-6 * plane.spectral_energy().max()
    w = plane.grid.omega[lit]  # rad/s
    x, k_x = plane.basis.space.x, plane.basis.space.k_x
    nodes = np.sum(np.abs(plane.node_spectra()[:, :, lit]) ** 2, axis=(1, 2))
    waves = np.sum(np.abs(plane.samples[:, :, lit]) ** 2, axis=1)
    # The stored k_x has the other sign.
    sine = -k_x[:, None] * C / (w * air.index(w).real)
    place = np.sum(x * nodes) / np.sum(nodes)  # m
    # In rad, towards +x if positive.
    tilt = math.asin(np.sum(sine * waves) / np.sum(waves))
    spectrum = plane.spectral_energy()[lit]  # J/m in each frequency bin
    return place, tilt, 2 * math.pi * C * np.sum(spectrum) / np.sum(w * spectrum)


colours = {
    "pump": Attenuator(lambda w: (w < 1.5 * omega).astype(float)),
    "harmonic": Attenuator(lambda w: (w > 1.5 * omega).astype(float)),
}
for name, colour in colours.items():
    alone, _ = transport(exact, [colour])
    place, tilt, mean = read(alone)
    print(f"{name}: {place * 1e3:.3f} mm, {tilt:.4f} rad, {mean * 1e9:.1f} nm")

centre = (-distance * theta, 0.0)
# A thin slit is known only to about theta^2 for light at theta: a budget above 1 %.
around = Aperture(0.0, model_error=2e-2, shape="slit", extent=1e-3, centre=centre)
one_beam, cut = transport(exact, [around])  # blocks a beam along z, or at +0.1 rad
print(f"{cut.energy_out / cut.energy_in:.6f} of the tilted beam passes")
```

It prints

```text
pump: -2.013 mm, -0.1000 rad, 800.0 nm
harmonic: -2.009 mm, -0.1000 rad, 400.0 nm
1.000000 of the tilted beam passes
```

## Thresholds have no defaults

SEP 8's Appendix E lists the tolerances, margins and bounds its rules use without giving
a value, and none has one yet. A crystal run states each; the launch budget alone has a
default, the free-space route's rounding level. The construction report prints
the cutoff fraction, angular margin, sign bound, band samples, birefringence tolerance and
launch budget beside the readings they limit; the table's last column says where each
other one shows. What each decides:

| threshold | what it decides | units | where it shows |
|---|---|---|---|
| `cutoff_fraction` | A sample whose smaller forward root is at most this fraction of $\omega/c$ is off the mask (§4.5, condition 2). It also bounds the admitted wave normals, $\arccos(f_c/n_{hi})$ | dimensionless | the cone's mask term, each branch's reach, the fraction that would clear the nearest optic axis |
| `separation_margin` | The least admitted separation of the forward from the backward roots (§4.5, condition 3) | $\omega/c$ | not printed; its effect is in the admitted share |
| `angular_margin` | How close an optic axis may come to the cone of admitted wave normals (§6.3) | rad | each axis's angle from $z$ and its clearance |
| `birefringence_tolerance` | When a principal-index difference counts as a zero of the birefringence (§6.3) | dimensionless | the least birefringence over the band samples |
| `n_band_samples` | How many frequencies the degeneracy check samples; with the active bins, they also set the cone's index bounds | count | beside the least birefringence |
| `anchor_tolerance` | When the sign rule's anchor component is too close to its threshold (§6.3) | relative | — (a refusal names the component) |
| `sign_bound` | The least cosine between a branch's field and its anchor's (§6.3) | dimensionless | the gauge's tilt limit, $\arccos b$, and the cutoff fraction $n_{hi}b$ |
| `product_margin` | The share $f$ of the largest transverse wavenumber within which a launch may put light (§5.5, §6.7); at most 2/3, and below 1/2 with a Kerr term | dimensionless | not printed; its effect is in the launch's removed share and the `product_margin_share` statistic |
| `symmetry_tolerance` (of the medium) | The largest departure from full symmetry accepted in the tensor | relative | not in the report; a tensor beyond it is refused |
| `tangential_fraction` (of phase matching) | Whether a critical point of $\Delta k$ is a tangential zero, as a fraction of $\pi/L$ (§5.4) | dimensionless | the kind of each zero |
| `mask_warning` | The level of the in-band off-mask ratio $r_2$ of the polarisation above which the run warns once, in its log, or `None` | dimensionless | not in the report; the `mask_shares` statistic |
| `launch_budget` | The share of a launch member's in-band norm (a sampled field's norm over every bin) that may be zeroed off the mask or outside the box, or, for a beam from outside, lie on no column of the grid; default 0.0, leaving the rounding share in force | dimensionless | `launch_removed_share` and the budget in force |
| the controller's `rtol`, `atol` | The step error; no tolerance is qualified on this route (SEP 8 Q9) | — | not in the report; the run's step history |

`mask_shares` ([statistics](../results/statistics-catalogue.md#the-crystal-route)) is the
reading for the mask: where the nonlinear polarisation's $\sum|\widetilde P|^2$ lands
(the quadratic part, and the cubic one too with a [Kerr term](#the-kerr-term)), as three
ratios to the part on the mask (below the band, above it, in band but off the mask) and
the on-mask part's share of the total. The first two follow the source's own physics, not
the mask. Without a Kerr term optical rectification dominates the total: for one carrier
the part below the band is twice the part on the mask. Where the cubic dominates the
source, the part on the mask does instead, about 0.9 of the total. Only $r_2$, the
in-band part off the mask over the part on it, reads the mask; it is identically zero on
a plane wave. The warning reads
$r_2$ at every saved plane once a level is stated, even when `mask_shares` is not asked
for. Nothing stops a run on it. The ratios below and above the band, and the on-mask
share of the total, count only what the run's fine time grid holds: a product beyond it
folds, on an [envelope grid](#envelope-grids) from above the window to below zero
frequency, where it is not counted, and on a field grid onto other bins. They therefore
depend on `n_to`: two grids of either kind with different fine sizes can report
different shares for the same state, and grids whose fine grids both hold the products
report the same shares. $r_2$ does not depend on this.

### What has been measured

The thresholds were measured on seven cases inside the crystal, all with model tensors,
not a crystal's measured coefficients, and optmat's BBO indices: type I second-harmonic
generation in BBO at 800 nm (30 and 100 fs) and at 1030 nm, type II SHG in BBO at 800 nm,
type I SFG of 800 and 400 nm to 267 nm in BBO, a collinear optical parametric amplifier
(OPA) in BBO pumped at 400 nm and seeded at 1.3 µm, type I SHG in a model biaxial crystal
at 1030 nm, and 8 fs SHG in BBO at 800 nm. None of the readings below is a recommended
value. The values marked *rule output* are what a rule chosen for these measurements
gives on these cases, not proposals: SEP 8's Appendix E lists the thresholds without a
rule, and the rule and its factor of 2 are choices the SEP's record states. The detail
is in the SEP's
[measurements](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0008-quadratic-crystal-optics.md?plain=1#L7458)
(its Phase 1 report).

| threshold | what was measured, on what | status |
|---|---|---|
| `cutoff_fraction` | The forward model's phase error against an exact slab reference, in the 800 nm type I case, at internal angles whose root fraction falls from 1.6 to 0.05: −2.6e-7 to −1.2e-5 rad. The window of usable wave-normal angles on all seven cases ([below](#the-admitted-cone-and-the-gauges-tilt-limit)) | open; the window narrowed |
| `separation_margin` | — | open |
| `angular_margin` | The change of the branch fields under a 1e-12 perturbation of the permittivity near an optic axis: in BBO at 800 nm 0.35, 2.4e-2 and 2.6e-6 at 1e-7, 1e-5 and 1e-3 rad from the axis; in the model biaxial crystal 2.5e-5 to 2.5e-9 over the same range. A left-eigenvector check cannot detect it | open |
| `birefringence_tolerance` | rule output 9.4e-6 on the seven cases' bands | rule output on the tested cases |
| `n_band_samples` | rule output 8; on the seven cases the least birefringence lies at a band edge, which any density finds, so the value rests on one synthetic dip | rule output on the tested cases; trivial on them |
| `anchor_tolerance` | rule output 7.1e-12: twice a computed rounding scale over 4320 orientations in two media, not a measurement | rule output |
| `sign_bound` | not measured | open |
| `product_margin` | One case, type I SHG in BBO at 1030 nm on a line, 50 µm long: the on-axis error is 1.5–2 times the harmonic's share outside the product box, and reaches 1e-6 where $f\,q_{\max}w_0$ is between about 5 and 10 | narrowed, one case |
| `tangential_fraction` | rule output 0.1; one reading, a near miss over 1 mm, changes kind between fractions 0.056 and 0.1 | rule output |
| `mask_warning` | No level can be read: in a fine line run of the 800 nm type I case the in-flight off-mask ratio stayed at or below 5e-6 | open |
| the controller's `rtol` | The error over the requested band stayed within 0.28 × rtol of the state's norm: the 800 nm type I case at rtol 1e-3 to 1e-9 and 0.27–100 GW/cm², the other six at rtol 1e-9 (0.067–1.08 GW/cm²). The whole state's error over the active bins, relative to its norm, reached 0.96 × rtol in the 800 nm type I case at 0.11 GW/cm² and rtol 1e-4. A weak band is held only relative to the whole state, and at loose tolerances is lost ([error control](#error-control)) | no value chosen |

What to watch: the launch budget. Test beams of waist 2.5 grid spacings had a removed share
of at least 4.6e-6 on a line and 1.4e-6 on a Cartesian grid, more than a budget of 1e-6
admits, and far more than the default: a narrow beam needs a wider margin or a finer
grid. (Those shares were measured as the launch was first built, when the share also
counted spectrum outside the band.) The medium's
`symmetry_tolerance` has not been measured.

## The construction report

`simulation.crystal_report()` states what construction found, each reading beside the
threshold stated for it, with units on every number:

```python
report = simulation.crystal_report(
    phase_matching={
        "omega_pair": (omega, omega),
        "branches": ("ordinary", "ordinary", "extraordinary"),
        "interval": (0.3, 0.7),
        "phi": math.pi / 2,
        "tangential_fraction": 0.1,  # illustrative
        "n_scan": 16,
    }
)
print(report)
```

- **Feedback index**, m²/W, one per forward branch, slow first: an estimate of the
  $2\omega$ self-phase the forward model omits ([below](#longitudinal-feedback)), at the
  grid's reference wavelength, the longitudinal feedback plus the backward-harmonic
  cascade; the **feedback parts** give each. An estimate at normal incidence, not an
  error bar.
- **Degeneracy cone**: a half-angle from laboratory $z$, the lesser of the grid term and
  the mask term; each optic axis's least angle from $z$ over the band samples and its
  clearance after `angular_margin`; each branch's reach under the mask; and, to clear the
  nearest axis, the cutoff fraction and the spacing that would each do it alone. The cone
  is conservative ([below](#the-admitted-cone-and-the-gauges-tilt-limit)).
- **Least birefringence** over the band samples, beside `birefringence_tolerance`. The
  degeneracy check also searches between the samples; this reading does not.
- **Admitted share**: the share of the active band's samples on the mask.
- **Entrance**, when the run has one: the face's model and the outside medium.
- **Launch**: the largest removed share of any member, and the budget in force. A beam's
  share is of its norm in the active band, and the beam was then rescaled to its requested
  energy; for a beam from outside it includes the light that no column of the grid holds.
  A sampled field's share is of the whole array's norm, over every bin, and the field was
  not rescaled, nor is a field plane. Also the largest 2 × 2 condition number of the
  projection of laboratory fields, 1 when there are none, and the run's length.
- **Run axis**, for a launch from field planes: the first plane's path origin, normal and $x$
  axis; and, with two planes or more, their **axial mismatch**.
- **Launch member**, one row for each: its energy as given, what the entrance face
  reflected, the energy on each branch, its removed share and, for a beam from outside, the
  wave normal inside per carrier and branch; for a field plane, the energy cut at the mask and
  the share outside the product box
  ([the account](#launching-from-outside-the-crystal)).
- **Launched together**, for several members: the energy the run starts with, beside the sum of
  the members' own. Members of one colour on one branch interfere, and the two then differ.
- **Kerr term**, when the medium has one: its `chi3` in m²/V² with its source, and the
  **Kerr index** the model applies to each forward branch, slow first, in m²/W
  ([below](#the-kerr-term)). This index is part of the model; the feedback index beside
  it estimates what the forward model omits.
- **Memory**: the lower bound on what the run holds that construction checked, and the
  machine's memory limit, or that the limit is unknown ([below](#memory)).
- **Phase matching**, when asked: the zeros of
  {py:func}`~solprop.crystal.phase_matching.crystal_phase_matching` over the run's length, with their
  angle `theta` from principal axis 3 at the given `phi`, whatever the run's orientation,
  each zero's kind under the tangential fraction stated; the report object's entries
  also hold each wave's walk-off and group delay, which the printed report leaves out.

The report reads the run's own branch tables. On a fresh simulation the first report
costs a full translation, in time and memory, which the run then reuses.

## Envelope grids

On an {py:class}`~solprop.grid.EnvelopeGrid` the state holds each branch's complex
envelope about one carrier $\omega_0$, on the bins $\omega_0+p\,\delta\omega$ about it,
and every frequency of the band, the harmonics and the difference frequencies included,
lies inside that one envelope (SEP 8 §4.9). The products are those of the real field:
on the fine time grid the field is $\mathbf E=\mathrm{Re}(\mathbf A\,e^{i\omega_0t})$ (in
the kernel's convention), and the χ⁽²⁾ and Kerr products keep every term the real field's
would, each with its power of the carrier, before the projection keeps the active band.
The grid stores the bins about the band, where a field grid stores every frequency
from zero up.

The first example on an envelope grid, its file, and a simulation rebuilt from that
file:

```python
from solprop.crystal import CrystalFrame
from solprop.grid import EnvelopeGrid
from solprop.output import open_file
from solprop.processing import grid_of
from solprop.processing.crystal import requested_frame_wavelength


def envelope_run(grid, frame=None):
    return Simulation.from_crystal(
        grid,
        PlaneWaveGrid(),
        medium,
        CrystalOrientation.from_wave_normal(match.theta, math.pi / 2),
        CrystalLaunch.ordinary(
            GaussianPulse(wavelength=wavelength, fwhm=100e-15, energy=1.0)  # 1 J/m^2
        ),
        thresholds=thresholds,
        settings=SimulationSettings(
            backend="numpy_ref",
            controller=PIController(rtol=1e-6, atol=0.0),  # illustrative tolerance
            save_planes=[0.0, length],
        ),
        mask_warning=1e-3,  # illustrative
        frame=frame,
    )


# thg=True samples the fine time grid finely enough for the products.
requested = EnvelopeGrid.from_limits(
    length, wavelength, (350e-9, 1.2e-6), 600e-15, thg=True
)
envelope = envelope_run(requested)
moved = envelope.crystal_report()
print(
    f"carrier moved {moved.carrier_shift / moved.bin_spacing:+.4f} bin, "
    f"to {envelope.grid.reference_wavelength * 1e9:.3f} nm"
)
envelope_output = envelope.run("envelope.h5", progress="none")
print("branch energies at the exit, J/m^2:", envelope_output["stats/branch_energy"][-1])

# Rebuilt from the file: its grid is the moved one, so pass the file's frame.
with open_file("envelope.h5") as handler:
    stored = grid_of(handler)
    record = handler.metadata.crystal
again = envelope_run(
    stored,
    CrystalFrame.branch(
        record["frame"]["label"],
        wavelength=requested_frame_wavelength(record),
        plane_normal_axis=record["frame"]["plane_normal_axis"],
    ),
)
print(f"frame of the rebuilt run: {requested_frame_wavelength(record) * 1e9:.1f} nm")
```

The carrier moves by +0.3333 of a bin, from 800 to 799.108 nm, the run's branch
energies at the exit are the field grid's to 1.3e-14 and 3.2e-14 of each, and the
rebuilt run is framed at 800 nm, as the file's run was.

### The carrier moves onto the lattice

The fine time grid's window, of length $T$, is periodic for the transforms, and the
carrier factor $e^{i\omega_0t}$ is periodic in $T$ only when $\omega_0$ is a whole
number of bins of the lattice $\delta\omega=2\pi/T$. Otherwise the carrier jumps where
the window wraps, and the products carry that jump. Construction therefore moves the
grid's carrier to the nearest lattice bin, by at most half a bin (a tie goes to the even
bin), and builds the tables, the launch, the absorber and the run on the moved grid.
The time axes and the bin spacing are unchanged; the frequency axis shifts by the move.

- **Where it shows.** `simulation.grid` is the moved grid, and the printed simulation
  shows its reference wavelength (799.1 nm above). The construction report's *carrier*
  row prints the requested and the used carrier, the shift in rad/s and in bins, and the
  used bin, or says that the carrier was not moved for a grid already on the lattice (a
  tie, half a bin from two bins, goes to the even one); the report's repr ends with the
  move; {py:class}`~solprop.driver.routes.crystal.CrystalReport` holds them as
  `requested_reference_wavelength`, `carrier_shift` (rad/s, used less requested),
  `bin_spacing` and `carrier_bin`. The file holds them in `/crystal/carrier`
  ([a crystal run's record](../results/output.md#a-crystal-runs-record)).
- **What stays at the requested carrier.** The default frame: the branch's group delay
  at the requested wavelength, so that light at the requested carrier stays put in the
  window. A frame at the moved carrier would make a pulse walk by 0.2 to 1.0 fs per mm in
  the cases measured. The launch's pulses keep their own carrier, so the launched light
  is where it was asked for.
- **An absorber you give.** An absorber passed as `absorber=` or in the settings is kept
  as it is when the carrier did not move. When it moved, its collar (the spectral rate
  less any `custom_absorber` share) is identified by the length that fits it: a collar's
  rate is one profile of the grid over that length. One that is the moved grid's collar
  is kept. A collar that `solprop.boundaries.absorber` or `no_absorber` built on the
  requested grid, or one scaled from it, is rebuilt on the moved grid at that length:
  its spectral rate is the one it has on the moved grid, bin for bin, and its temporal
  rates are kept, the time axes being the same. Copied bin by bin, the rate would be
  shifted by the move, and a bin that enters the active band would be left undamped.
  Any other absorber, a `custom_absorber` built on the requested grid among them,
  belongs to the bins of the grid it was built on and is refused, naming the remedy:
  build it on `solprop.translate.crystal_envelope.moved_grid(grid)`, the simulation's
  grid. A spectral rate of your own that is not a collar is given there with
  `custom_absorber(moved_grid(grid), rate, collar=...)`.
- **What it avoids.** On one plane-wave χ⁽²⁾ case, without collar or absorber, a
  carrier a fraction $\delta$ of a bin off the lattice added an error of about
  $(0.024\text{–}0.043)\,|1-e^{2\pi i\delta}|\,r^2$ of the state's norm, $r$ the
  envelope's relative amplitude where the window wraps, and up to 57 to 291 times the
  on-lattice error for a pulse 16 fs off the centre of a 128 fs window; on the lattice the
  run is exact to rounding against a $T$-periodic reference. The measurement and its
  limits are in SEP 8's record.

### What an envelope grid needs

Each of these is refused by name, with the parameter, before any table is built:

- **A temporal collar** of at least 0.1 of the window $T$ on each side, the collar the
  products were measured with in SEP 8's Phase 0. The default `collar_fraction` of
  `EnvelopeGrid.from_limits` gives one; the realised collar is what is checked, so a
  grid asked for with a smaller `collar_fraction` can still qualify.
- **A temporal absorber**: the default absorber has one. `absorber=False`, or an absorber
  without a temporal rate, is refused.
- **A collar long enough for that absorber**: each edge of the temporal collar must span
  at least 4 coarse samples, or the default absorber has no temporal part. Such a grid
  (an 800 nm, 700 to 900 nm, 60 fs grid with `thg=True` has 3) is refused as `grid`,
  before the absorber, with a longer time window (`trange`) as the remedy; at the same
  band 90 fs is enough.
- **Fine sampling for the products.** With $l$ and $h$ the lowest and highest active
  bins in absolute frequency, $\omega/\delta\omega$, the fine grid's `n_to` samples must
  exceed $2h-l$, and with a Kerr term whose groups at $\pm2\omega_0$ are formed (below),
  $3h-l$ too: the window stores bins modulo `n_to`, and a product nearer the band than
  that would alias onto it. `EnvelopeGrid.from_limits` at its default `ffac` is too
  coarse for most crystal runs: 87 of 108 default grids scanned were refused, the 800 nm,
  400 nm to 1 µm, 100 fs grid among them (`n_to` 128 against 210). With `thg=True`, whose
  oversampling is 6, none was refused without a Kerr term, and 15 of the 108 were refused
  with one; each was admitted at an `ffac` of 7 or less. The refusal names an `ffac` that
  admits the grid when it is built again with no `dt` requested: on 2630 refused grids,
  every one was admitted at the factor named, which was at most 1.24 times the least
  that works without a Kerr term and 1.94 times with one.
- **With a Kerr term**, `product_margin` below 1/2, as on a field grid; it is checked
  first.

Fixed steps longer than the temporal absorber's stable step are safe only while no light
reaches the collar.

The report's *temporal rules* row prints `n_to`, the band's bins and each rule's bound.

A `CrystalSpec` built by hand whose `requested_grid` is not the grid the run's grid was
moved from, or that has one on a field grid, is refused as `crystal` when settings are
assigned. The message names both reference wavelengths and then each field in which the
moved request and the run's grid differ, with its two values ("The requested grid,
moved, and the run's grid differ in: ..."; an array by its first differing sample or its
two shapes), or says "A field grid is never moved". Build the run with
`Simulation.from_crystal`, which keeps the pair.

### The Kerr term's carrier groups

The Kerr term on an envelope grid has four groups: the self and cross terms at the
carrier, the third harmonic $\tfrac14(\mathbf A\cdot\mathbf A)\mathbf A\,e^{2i\omega_0t}$, and
the doubly conjugated group at $e^{-2i\omega_0t}$, which carries the exchange between a
wave and its third harmonic and without which the term does not conserve energy
(SEP 8 Appendix C). The run forms all four. When the band spans less than a factor of 3,
$3l>h$, the two carrier groups lie wholly off it, and the run skips them; the report
names each, with its support. The [mask diagnostic](#the-sample-mask-and-its-diagnostic)
then lacks the third harmonic: its share above the band no longer shows it (on a 700 to
900 nm pair, 0.101 of the field grid's total against 6e-4 of the envelope's). Where the
doubly conjugated group reaches above zero frequency ($h\ge2l$), its share below the
band also lacks that group's part at bins 0 to $h-2l$. The report says both. The in-band
shares, which the warning reads, are unaffected.

### What is refused, and the defaults

- **Statistics.** Nine are formed: `energy`, `branch_energy`, `energy_window`,
  `spectral_flux`, `beam_spectrum`, `branch_spectrum`, `region_spectrum`, `mask_shares`
  and `product_margin_share`. The other eleven of the route
  ({py:data}`~solprop.stats.catalogue.CRYSTAL_ENVELOPE_REFUSED`: the peak powers and
  intensities, `analytic_flux`, the on-axis readings, the widths and the absorbed power
  and energy) are refused by name on an envelope grid, and a field grid forms them.
- **Defaults.** The default statistics are `energy`, `branch_energy`, `mask_shares` and
  `product_margin_share`: `peak_power_total`, `absorbed_power` and `absorbed_energy` are
  dropped. When a run takes these defaults, the report's *left out* row names the
  dropped ones; otherwise it says only that no boundary monitor runs.
- **Boundary monitor.** None runs: the default `boundary_check` is accepted and any
  other is refused, so nothing watches the time window's edges during the run. Read the
  energy statistics instead.
- **The file.** Its capability statement admits `energy` among the reductions that read
  statistics.

### The absorber and the field grid's twin

The temporal absorber multiplies each branch's envelope by its rate on the fine time
grid, the form SEP 8 §6.5 states. The same absorber on the real field would also couple,
through the rate's content near $2\omega_0$, the field's negative frequencies into the
band; the envelope form leaves that out. Both are passive, and restoring the coupling
would not make the two runs agree exactly. With the default absorber the part left out is
7e-6 to 3.3e-3 of the absorber's term, and it sets how closely an envelope run follows a
field run on the same window and lattice, by how much light reaches the collar:

- through the driver, with the default (split) scheme, over 20 µm in 40 fixed steps on
  an 800 nm, 400 nm to 1 µm, 100 fs grid: 8.4e-13 of the peak for a linear run of a
  10 fs pulse at 700 nm; with χ⁽²⁾, 2.8e-7 at 700 nm to 1.2e-5 for a 10 fs pulse at
  1100 nm (the latter also without χ⁽²⁾), the difference lying in the collars (cutting
  the absorber's rates twentyfold cut it thirteenfold);
- on a plane wave with χ⁽²⁾ and Kerr, 10 fs pulses and 40 fixed steps on the same
  band, with `absorber_scheme="nonlinear"`: 6.0e-11 for a pulse at 700 nm, well inside
  the band; for pulses at 1100 nm, 2.3e-6 for one centred in the window whose band-edge
  spectrum rings into the collar, 1.4e-4 with 1.5e-3 of its energy in the collar, and
  1.3e-3 with most of it there;
- the same four with the default split scheme, whose factor the two grids also sample
  differently: 2.7e-6, 1.2e-5, 1.0e-3 and 1.0e-2.

Keep the light away from the temporal collar.

### Memory

The memory check counts the pass's node buffers on the fine grid as complex signals,
twelve per node of the chunk (192 B per fine sample a node, against 96 B on a field
grid), and adds the carrier, 16 B per fine sample. The sum stays a lower bound, further
below the peak than on a field grid: on `numpy_ref` under the default pair, with 128
bins and `n_to` = 256, 133 kB against a traced peak of 1.41 MB on a plane wave, and
8.27 MB against 12.4 MB on a 64-column line. A refusal names a smaller `ffac` as a
remedy beside fewer columns or bins.

### Rebuilding a run from its file

The grid a file records, and {py:func}`~solprop.processing.axes.grid_of` rebuilds, is the
moved grid. Given to `from_crystal` with the default frame, it frames the run at the
moved carrier, not at the one the file's run was framed at; the configuration hash holds
the frame as requested, so resuming the file with it is refused, naming
`crystal.frame.wavelength`. Pass the file's frame, as the example above does:
`CrystalFrame.branch(record["frame"]["label"], wavelength=requested_frame_wavelength(record),
plane_normal_axis=record["frame"]["plane_normal_axis"])`.
{py:func}`~solprop.processing.crystal.requested_frame_wavelength` returns the record's
`frame/wavelength`, the frame the file's run was built with: the requested carrier when
the frame was left to its default. A run rebuilt this way records the same frame, so the
value holds over any chain of rebuilds. It returns `None` for a field grid's record, and
refuses a direct frame, which a rebuild passes as
`CrystalFrame.direct(record["frame"]["group_delay"])`. Do not use the carrier group's
`requested_reference_wavelength` as the frame: it is the reference wavelength of the grid
the run was built from, so a run rebuilt on a file's grid records that grid's own
carrier, with a shift of 0.

### Forming the field from the file

An envelope file's `/crystal/synthesis` holds the carrier `omega0` and its sign, and its
recipe forms the laboratory field at the transverse nodes as on a field grid, then sums
the envelope: $E(\mathbf r,t_n)=\mathrm{Re}\big(\mathrm{ifft}(E)[n]\,e^{i\omega_0t_n}\big)$,
the full sum over every bin with weight 1, at $t_n=(n-n_t/2)\,dt$, the bins in FFT order
about $\omega_0$ ([a crystal run's record](../results/output.md#a-crystal-runs-record)).

## Limits

### The forward model

Only the two forward branches are propagated: the nonlinear driving of the backward pair
is dropped (§4.6). Near a backward degeneracy or at grazing propagation a small tensor
alone does not make this valid; the separation margin and the cutoff fraction keep such
samples off the mask.

### Longitudinal feedback

The polarisation is evaluated on the linear field, and only the forward branches are
kept. Two fields the harmonic polarisation drives are therefore not fed back into it:
the longitudinal field $E_z=-P_z/(\varepsilon_0\varepsilon_{zz})$ and the backward
harmonic waves; the run omits the self-phase their mixing back makes (§4.6). The route
does not include the longitudinal feedback
([#1008](https://github.com/LupoLab/solprop/issues/1008)); the report estimates both:

- The **feedback index** includes the **backward-harmonic cascade**: it is the sum of
  the longitudinal part, $-2D_z^2/(\varepsilon_0c\,\varepsilon_{zz}(2\omega))$, and the
  cascade part, $-\sum_mG_m^2/(\varepsilon_0c\,(n_1+n_{2,m}))$, with $G_m$ the
  harmonic polarisation of the pump branch projected on the harmonic branch $m$; the
  report prints each part. The two have the same sign. On a model tensor of the 3m form
  in BBO the cascade part was 0.8 to 56 times the longitudinal part at the measured
  type I and type II angles; at type I phase matching of 800 nm ($\theta=29.2256°$,
  $\phi=75°$) the total is 4.155 times the longitudinal part on the slow branch.
- It is an **estimate at normal incidence**, not an error bar: for one branch carrying
  the whole pump at the reference wavelength, with the harmonic driven but not
  converted, and the backward waves in their steady state (within about a wavelength of
  the exit face they are not). It is an omitted local index, not the material's Kerr
  $n_2$, and it does not depend on whether the tensor was given as $d$ or $\chi^{(2)}$.
  It omits the cross terms between the branches, the feedback on the harmonic and
  $\mathbf q\ne0$.
- The **rectified part**, from $E_z$ at zero frequency, adds
  $2\varepsilon_{zz}(2\omega)/\varepsilon_{zz}(0)$ times the longitudinal part, with the
  same sign.
  The report evaluates it only when `static_permittivity_zz` is given: the laboratory
  $zz$ static permittivity in the run's orientation, lattice response included, which the
  optical models do not give. It assumes an open circuit at zero frequency ($D_z=0$, as
  in an isolated slab) and mixes through the optical tensor, so any ionic (electro-optic)
  part of the quasi-static response is left out.
- Against the Maxwell slab reference, on the $\chi^{(2)}_{zxx}$-only
  case of §4.6 at $\mathbf q=0$ and a phase of 1e-4 rad, the slab's phase and the phase
  the report's index predicts differ by 3.1e-6 relative, within the second-order term
  the estimate leaves out, and the route's own fundamental phase equals that of a run without the
  tensor (validation row V-N9; not covered: $\mathbf q\ne0$, the rectified field). In
  Phase 0 the omitted rate at $\chi^{(2)}=1$ pm/V and 10 GW/cm² was 1.9–2.5e-5 rad/mm for
  that case, and at most 3.0e-5 rad/mm over 300 random symmetric tensors in one uniaxial
  geometry; four times larger at $d=1$ pm/V (§4.6).
- Against the same slab less the forward coupled waves (whose own cascade the route
  keeps), on the 3m-form tensor above and on random symmetric tensors in BBO at
  $\mathbf q=0$, 800 nm and a phase of 1e-6 rad, the total agrees to 7e-5 relative or
  better once the backward waves' end transient is written out, the rest being the next
  order in the intensity; without that transient, the steady-state estimate agreed to
  1.5e-3 over 22 tensors.

### No noise

A crystal run carries no noise and refuses a noise model: optical parametric generation
from vacuum is not modelled ([#954](https://github.com/LupoLab/solprop/issues/954)).

### Symmetric tensors only

The model is a fully (Kleinman) symmetric tensor, whose interaction conserves energy. A
tensor whose departure from full symmetry exceeds `symmetry_tolerance` is refused;
`symmetrise=True` takes its symmetric part on request and records the size of what was
discarded.

### The Kerr term

A medium with `chi3` adds the isotropic, instantaneous Kerr term
$\mathbf P=\varepsilon_0\chi^{(3)}(\mathbf E\cdot\mathbf E)\mathbf E$ on the real
three-component field to the χ⁽²⁾ source (SEP 8 §4.10). It is an approximation to the
crystal's anisotropic third-order response, and the run says so: the run summary lists
an "isotropic instantaneous Kerr term (an approximation)" among its responses, and the
printed simulation, the summary's medium row and the construction report give `chi3`
with its source. `chi3` is in m²/V² and may have either sign; a negative value
defocuses. Neither a Raman response nor the anisotropic third-order tensor is modelled.

For a field transverse to its wave vector the term is the familiar nonlinear index
$n_2=3\chi^{(3)}/(4\varepsilon_0c\,n^2)$, with $n$ the wave's phase index
({py:func}`~solprop.crystal.limits.kerr_index_transverse`). An extraordinary wave's
field is tilted out of the transverse plane by the walk-off angle $\rho$, and the index
the model applies to it is larger by $1/\cos^4\rho$
({py:func}`~solprop.crystal.limits.kerr_index` takes a branch's field).

**Which value to give.** A measured $n_2$ of a χ⁽²⁾ crystal can contain the cascaded
quadratic phase, which the run already models through the tensor: give the intrinsic,
electronic value, or the cascade is counted twice. For β-BaB₂O₄ (BBO),
$\chi^{(3)}=5.0\times10^{-22}$ m²/V² (± 15 %) at 800 nm (Bache *et al.*, Opt. Mater.
Express 3, 357 (2013),
[doi:10.1364/ome.3.000357](https://doi.org/10.1364/ome.3.000357)). It is the tensor
component $c_{11}$, which governs the ordinary wave's self-phase modulation at any
angle, electronic only, from a Miller's-rule fit valid from 532 to 1064 nm; do not use
it below 400 nm. With the ordinary index 1.66 it gives $n_2=5.1\times10^{-20}$ m²/W. For
the extraordinary wave near $\theta\approx29°$ this manual estimates that the
isotropic approximation overestimates the self-phase modulation by roughly 5–20 %; that
figure is this page's estimate, not the paper's.

`chi3=None` and `chi3=0.0` both mean no Kerr term and give the same fields, but they
are different stated inputs, with different configuration hashes: a file written with
one does not resume under the other. `chi3=-0.0` is held as `0.0`.

The first example's crystal with BBO's Kerr term, on the same grid:

```python
import dataclasses

kerr_medium = CrystalMedium.uniaxial(
    ordinary=ordinary,
    extraordinary=extraordinary,
    chi2=d,
    form="d",
    source="model tensor for illustration, not a crystal's measured coefficients",
    symmetry_tolerance=1e-15,  # illustrative
    chi3=5.0e-22,  # BBO, electronic, at 800 nm
    chi3_source="Bache et al., Opt. Mater. Express 3, 357 (2013), "
    "doi:10.1364/ome.3.000357",
)
kerr_simulation = Simulation.from_crystal(
    FieldGrid.from_limits(length, wavelength, (350e-9, 1.2e-6), 600e-15),
    PlaneWaveGrid(),
    kerr_medium,
    CrystalOrientation.from_wave_normal(match.theta, math.pi / 2),
    CrystalLaunch.ordinary(
        GaussianPulse(wavelength=wavelength, fwhm=100e-15, energy=1.0)  # 1 J/m^2
    ),
    # The first example's thresholds with the margin below 1/2, as the Kerr term needs.
    thresholds=dataclasses.replace(thresholds, product_margin=0.45),
    settings=SimulationSettings(
        backend="numpy_ref",
        controller=PIController(rtol=1e-6, atol=0.0),  # illustrative tolerance
        save_planes=[0.0, length],
    ),
    mask_warning=1e-3,  # illustrative
)
slow, fast = kerr_simulation.crystal_report().kerr_index
print(f"Kerr index {slow:.3g} (ordinary, slow), {fast:.3g} (fast) m^2/W")
kerr_output = kerr_simulation.run(progress="none")
```

The ordinary branch's index is the $n_2$ above at BBO's ordinary index at 800 nm; the
extraordinary branch's differs by its index and its walk-off.

**Room for the cubic products.** A cubic product reaches further than a quadratic one,
and construction refuses, by name, a grid that lacks the room:

- in time, the fine grid's Nyquist bin must lie strictly above twice the highest
  active bin. A cubic product of the highest active bin $h$ reaches $3h$ and folds back
  to $2N-3h$, onto the band itself at $N=2h$. `FieldGrid.from_limits` meets the rule
  for `ffac` above 4.4, and the default oversampling, 6, does;
- across, `product_margin` must lie below 1/2, not at it. Three fields within
  $|q|\le f\,q_{\max}$ make a product reaching $3f\,q_{\max}$, which folds back
  into the box unless $f<1/2$. The box includes its edge and 0.5 is exact, so at
  $f=1/2$ an axis of an even number of samples holds the column at half the Nyquist
  index, whose cube folds onto the opposite edge column, inside the box. The rule
  applies on every kind, the plane wave included, where the margin is still a stated
  threshold.

The one-half rule bounds the launch and the product-margin reading, not the run. Light
the run generates can leave the box: self-focusing narrows a beam and moves its light
to larger $|\mathbf q|$. The `product_margin_share` statistic, each branch's share of
energy in the columns outside the box, reads it at every saved plane; a share that grows
along the crystal is light whose products may fold, and the check is a finer
transverse grid ([below](#margins-instead-of-padding)).

**Steps.** Where the pump's third harmonic falls on the sample mask, the Kerr term
drives it with a fast phase, its large mismatch with the pump, which an adaptive step
must follow: it can shorten the steps against the same run without the term.

**The mask reading.** The cube of one tone, $\cos^3\omega t=\tfrac34\cos\omega t+
\tfrac14\cos3\omega t$, puts a quarter of its amplitude at $3\omega$ and three quarters
at $\omega$: the third harmonic carries $(1/4)^2/(3/4)^2=1/9$ of the power at the
tone's own frequency. Where $3\omega$ lies above the band and the cubic dominates the
source, the `mask_shares` ratio above the band therefore tends to 1/9: 0.111 in runs like
the example above (θ = 0.5 rad, 100 µm) on the plane wave and on a line, with a test value
`chi3=1e-18` m²/V². At BBO's own value and 1 J/m² the quadratic source still dominates
and the ratio stays at its χ⁽²⁾ size: at the exit of the Kerr example above, 1.50e-3
without the term and 1.55e-3 with it; in the θ = 0.5 rad case, off phase matching,
1.2e-3 and 8.5e-4. The term can move the ratio either way. A level read off χ⁽²⁾ runs for that ratio does not carry over to runs
whose cubic dominates. The `mask_warning` level is not affected by it: the warning reads
only $r_2$, the in-band part off the mask, and a third harmonic above the band is not in
band.

### Margins instead of padding

The transverse products are not padded. A quadratic product of two fields within
$|q|\le f\,q_{\max}$ on each axis reaches $2f\,q_{\max}$ and folds back to land no closer
to the band than its edge when $f\le2/3$: Orszag's two-thirds rule
([doi:10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2](https://doi.org/10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2)).
That region is the **product box**, and `product_margin` is $f$, at most 2/3 (below 1/2
with a Kerr term, [above](#the-kerr-term)). The limit is strict: on an axis of $N$
samples the box also leaves out a column whose DFT index $j$ has $3|j|\ge N$, since its
product at $2j$ is stored at $2j-N$, the opposite edge. With `product_margin=2/3` on 12
columns the box holds $|j|\le3$, not 4. The rule binds only at margins within rounding of
2/3; elsewhere the margin alone decides. The launch
is held inside it (above); what the run puts outside it later is read by the
`product_margin_share` statistic, each branch's share of energy in the columns outside
the box. The [Cartesian page](cartesian.md#reading-the-risk-of-aliasing) explains why a
fold, once it lands, is ordinary light: refining the grid is the check.

### The sample mask and its diagnostic

Samples outside the active band, and samples where a branch is evanescent, below the
cutoff fraction, or too close to a backward root, are off the mask, and the state is held at zero there (§4.5). The
polarisation that would drive them is reported, not policed: `mask_shares` and the
`mask_warning` level above.

### Optic axes and zeros of birefringence

Where the two forward branches coincide, along an optic axis or where two principal
indices cross in the band, their order and labels are undefined. Construction refuses a
grid whose admitted cone of wave normals holds an optic axis within `angular_margin`, and
a band in which the birefringence vanishes within `birefringence_tolerance`, naming the
frequency and the direction. The sign rule refuses an anchor whose polarisation azimuth
lies near $\arctan(1/2)$ or $\arctan 2$ from laboratory $x$, where rounding could decide
its sign; turning the laboratory axes about $z$ with `psi` moves it away (SEP 8 Part II,
*Physics follow-ups*).

### The admitted cone and the gauge's tilt limit

The degeneracy check covers every wave normal the run admits, a cone about laboratory
$z$ of half-angle

$$\theta_c=\min\!\left(\arcsin\frac{\hat q\,c}{n_{lo}\,\omega_{lo}},\ \arccos\frac{f_c}{n_{hi}}\right),$$

with $\hat q$ the grid's largest transverse wavenumber (its corner), $\omega_{lo}$ the
lowest **active** frequency, which lies below the pulse's band, $n_{lo}$ and $n_{hi}$ the
least and greatest principal indices over the band samples and the active bins, and $f_c$
the cutoff fraction. Samples are admitted only on the active bins, so taking their indices
makes the cone hold every admitted sample, even where an index peaks between two band
samples. The bound is conservative: it pairs the smallest index with the lowest frequency. A fine
grid admits wave normals to grazing, and then the cutoff fraction alone sets the cone:
choose it as a largest wave-normal angle, with the orientation, so that the optic axes
lie outside. {py:func}`~solprop.driver.routes.crystal_cone.cutoff_fraction_for_angle` returns
$n_{hi}\cos\theta_{\max}$ for an angle and, given the orientation, refuses a fraction at
or above the least forward index at normal incidence, which would leave bins with no
sample on the mask.
The cone bounds the admitted wave normals; each branch reaches its own angle under the
mask, $\arccos(f_c/n_f)$ for the smaller root of index $n_f$ and less for the larger.

The gauge's sign rule (§6.3) adds a second limit: an in-plane branch, whose field turns
with the tilt, is refused beyond about $\arccos b$ of tilt, $b$ the `sign_bound`; a
cutoff fraction at or above $n_{hi}b$ keeps the cone inside it in principal-plane
geometry.

A model type I case, constant indices 1.66 and 1.55, its optic axis 29° from $z$, a
0.4–2 µm request on an 800 nm grid, on a 2 µm line:

```python
import dataclasses

from solprop.driver.routes.crystal_cone import cone_report, cutoff_fraction_for_angle
from solprop.exceptions import DriverError
from solprop.grid import FreeGrid, LineGrid
from solprop.physdata import SellmeierGlass
from solprop.pulses import SpatialPulse


def constant(n):
    return SellmeierGlass(
        name=f"n = {n}",
        source="constant",
        wavelength_range=(2e-7, 1e-5),
        citation="a dispersionless model index",
        poles=((n**2 - 1.0, 0.0),),
    )


model = CrystalMedium.uniaxial(
    ordinary=constant(1.66),
    extraordinary=constant(1.55),
    chi2=np.zeros((3, 6)),
    form="d",
    source="no tensor: a linear model",
    symmetry_tolerance=0.0,
)
tilted = CrystalOrientation.from_wave_normal(math.radians(29.0), 0.0)
request = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
limits = dataclasses.replace(thresholds, cutoff_fraction=0.05)  # illustrative
beam = SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-3), 15e-6)


def build(space, thresholds):
    return Simulation.from_crystal(
        request,
        space,
        model,
        tilted,
        CrystalLaunch.ordinary(beam),
        thresholds=thresholds,
        settings=SimulationSettings(
            backend="numpy_ref",
            controller=PIController(rtol=1e-6, atol=0.0),  # illustrative
        ),
        mask_warning=None,
    )


try:
    build(LineGrid(64e-6, 64), limits)
except DriverError as refusal:
    print(refusal)

for space in (LineGrid(64e-6, 64), FreeGrid(64e-6, 64, 64e-6, 64)):
    cone = cone_report(model, tilted, request, space, thresholds=limits)
    print(
        f"{type(space).__name__}: cone {math.degrees(cone.cone):.0f} deg; clear with "
        f"a spacing above {cone.spacing_to_clear[0] * 1e6:.2f} um, or "
        f"cutoff_fraction above {cone.cutoff_to_clear:.3f}"
    )

fraction = cutoff_fraction_for_angle(
    model,
    request,
    math.radians(29.0) - limits.angular_margin - 0.01,
    n_band_samples=limits.n_band_samples,
    orientation=tilted,
)
cleared = build(
    LineGrid(64e-6, 64), dataclasses.replace(limits, cutoff_fraction=fraction)
)
print(
    f"cutoff_fraction {fraction:.4f}: cone {cleared.crystal_report().cone.cone:.3f} rad"
)
```

On the 2 µm line the grid term sets a cone of 38°, past the axis at 29°, and the build is
refused with the cone, the axis and both remedies. On a square Cartesian grid of the same
spacing the corner is $\sqrt2$ further out and the cone is 61°. The run builds with a
spacing above 2.81 µm on the line or 3.98 µm on the Cartesian grid, or with a cutoff
fraction above 1.490 and below 1.632, the least forward index, on either;
`cutoff_fraction_for_angle` gives one for an angle 0.01 rad inside the margin.

`cutoff_fraction_for_angle` cannot give a cone narrower than
$\arccos(n_{s,\min}/n_{hi})$, with $n_{s,\min}$ the least forward index at normal
incidence over the band, since the mask term uses the band-wide $n_{hi}$. The usable
`max_angle` therefore runs from there to the optic axis's angle less the angular margin.
For the model case above that window is 10.5° to 26.1° ($\arccos(1.632/1.66)$, and
$29°$ less 0.05 rad). On the seven measured cases, which took an angular margin of
1e-3 rad, its lower end lay at 19.5–30°; the windows were, for example, 21.0–29.2° for
type I SHG in BBO at 800 nm, 19.5–23.4° at 1030 nm, 0.31° wide for 8 fs SHG at 800 nm,
and empty for the model biaxial crystal, whose optic axis lies 8.6° from $z$. With that
margin the model case's window is 10.5° to 28.9°; the 0.05 rad above narrows it. Inside the window the cone check passes; the window
is necessary, not sufficient, since the launch budget and the sign rule can still refuse
(in the model case above, at 10.6° the launch puts a third of its norm off the mask).

### The transverse window and walk-off

On a line or Cartesian grid the transverse window is periodic: the operator acts on the
columns' transverse wavenumbers, so light that leaves one side of the window comes back
at the other. An extraordinary wave's energy flows at the walk-off angle $\rho$ to its
wave normal, so over a length $L$ a harmonic made along the pump's path spreads up to
$L\tan\rho$ sideways, centred near $\tfrac12L\tan\rho$ when diffraction is small, as in
the [tutorial](../../auto_tutorials/free_space/plot_13_crystal_shg.rst).
Each match that {py:func}`~solprop.crystal.phase_matching.crystal_phase_matching` returns,
and so each entry of the report's `phase_matching`, holds each wave's $\rho$ as
`walk_off`. Size the window for the beam, its
diffraction and that walk over the whole crystal.

By default a line or Cartesian run carries only the safety ramp in transverse wavenumber
([Cartesian grids](cartesian.md#grid-sizing-and-the-transverse-safety-ramp)), which
removes no light that walks to the window's edge. A real-space collar,
`spatial_absorber=SpatialAbsorber()`, needs a grid built with room outside its requested
size (`collar_fraction > 0`, wide enough for the collar's band; a narrower one is refused
when the run is translated, with the fraction that would do), and the `absorbed_energy` statistic reports what it
removes. An aligned launch is refused if its own fluence reaches the window's edge, and the
boundary monitor watches only the time window's edges
([below](#reading-the-output)): nothing watches the transverse edge during the run.
Check that the beam stays clear by forming its fluence at the saved planes, as the
tutorial does, and by widening the window: `beam_radius` and `fwhm_r` are taken about the
fluence centroid, so they do not show a beam walking towards the edge.

### Error control

The adaptive controller scores one norm of the whole state over the active bins
(`PIController(region="active")`, the default; `region="band"` scores the requested band
only) and holds that norm's error to the stated tolerance: on the seven measured cases the
error over the requested band stayed within 0.28 × rtol of the state's norm. The
whole state's error over the active bins, relative to its norm, came closer to rtol: in the
800 nm type I case at 0.11 GW/cm² and rtol 1e-4 it was 0.84 × rtol, and 0.96 × rtol
with `dz_init` $=L/100$. A weak generated band that holds a fraction $r$ of the state's
norm (the square root of its share of the energy) is therefore held only to about
rtol$/r$ relative to itself. In the 800 nm type I case at $\varphi=75°$ a weak
o + o → o band held 2.7e-4 of the norm, and its own error was 35–75 times rtol at rtol
1e-6 and below.

At loose tolerances that bound is reached. With 1.7e-4 of the norm and rtol 1e-4 the
same band was wrong by about half in field, while the whole state's error stayed below
rtol and the phase-matched harmonic and the fundamental were good to parts in $10^7$.
One step size serves every bin, and a phase-mismatched band fails abruptly once the step
exceeds about two-thirds of its mismatch period $2\pi/\Delta k$ (12 µm there): the
band's step error, small beside the whole state's norm, gives the controller no reason
to refuse such steps. Keep rtol well below the norm share of any band that matters, or
hold the step under half the band's mismatch period with `dz_max` in the settings: on
that case `dz_max` $=6.2$ µm took 84 steps instead of 76 and brought the band's error
to about 1e-3.

Per-bin weights state the tolerance on a chosen band.
{py:func}`~solprop.stepper.controller.band_weights` returns them for a run's grid: 1
on every frequency bin and the weight $w$ on the bins whose vacuum wavelength
$2\pi c/\omega$ lies inside each band, given in metres with both ends included. Given to
`PIController(weights=...)`, a weight $w$ holds those bins to rtol × $w$ instead of
rtol, still relative to the whole state's norm. A weight saves no steps against the
tolerance it is equivalent to: one step sequence sets the error of every band, and with
$f$ the band's share of the squared error estimate, a weight $w$ acts as a tolerance of
rtol$/\sqrt{1-f+f/w^2}$. On the case above the harmonic bins carried nearly all of the
estimate, through the mismatched o + o → o wave rather than the phase-matched harmonic,
so a weight $w$ on them acted as a tolerance of rtol × $w$, with the same steps and the
same errors (rtol 1e-3 to 1e-7, $w$ 0.1 to 1e-3), and a weight on the fundamental
changed nothing until $w^2$ fell to its share of the estimate. That is the whole of
what was measured: one plane-wave case, χ⁽²⁾ only. A band's
ends may come in either order. The controller scores only the active bins (with
`region="band"`, only the requested band's), so a weight elsewhere has no effect: a
band with no active bin is refused, and the part of a band beyond the active band is
weighted to no effect.

```python
from solprop.stepper import band_weights

# The harmonic band, 364 to 444 nm, held 100 times tighter than the rest.
weights = band_weights(simulation.grid, [(364e-9, 444e-9)], 1e-2)  # illustrative
controller = PIController(rtol=1e-6, atol=0.0, weights=weights)  # illustrative
weighted = SimulationSettings(controller=controller)
```

The settings are then given to `Simulation.from_crystal` as `settings=weighted`. Both
backends run a weighted controller under `RungeKutta()`. `LowStorageRungeKutta()` steps
a fixed schedule and forms no error norm, so under it a controller's weights are accepted
and change nothing, on either backend. Several
bands take one weight each, `band_weights(grid, [band_1, band_2], [w_1, w_2])`; bands
may overlap only where their weights agree. A bin is a frequency, not a branch or a
transverse column: per-bin weights cannot treat the two branches at one frequency
differently, so a weak wave on one branch and a strong one on the other at the same
frequencies are tightened together: on the case above, the weight that holds the
phase-matched harmonic also holds the mismatched o + o → o wave.

The same holds for the active bins beyond the requested band: they are scored, but only
relative to the whole state. In the 8 fs case they carried 3.1e-6 of the norm, with an
error of 4.27 × rtol of the norm, 1.4e-3 relative to themselves. At loose tolerances
(rtol 1e-4 and above on the measured cases) a short run's step count is set by the
start-up ramp, not by the tolerance: the crystal route has no start-up rule, so the
first step is $L/10^4$ and the controller grows each step by at most a factor 1.1, which
takes about 73 steps to cover $L$. State `dz_init` in the settings to shorten the ramp.

### Memory

A crystal run holds dense operators. Section 6.8 of SEP 8 gives the allocation arithmetic
(state, field-map tables, the dense operator with its coefficients, the stepper's
registers and the nonlinear scratch), which
{py:func}`~solprop.crystal.memory.crystal_memory` evaluates for a grid, with the operator
at 96 B per transverse column and frequency bin, as a run holds it.
`simulation.estimate().memory` reports the backend's memory ledger, in bytes, before
running; nothing refuses a run on it.

Construction checks memory before it builds any table. It forms a lower bound on what
the run holds at one time ({py:func}`~solprop.crystal.memory.construction_memory`), in
two parts, each per transverse column and frequency bin (a sample). The first is what
the run holds once it is translated, on either backend: the field map (48 B), the sample
mask (1 B), the operator (96 B), the prefactor (64 B), the launch state the simulation
keeps and the problem's copy of it (32 B each), 273 B in all. While the launch is
realised the run holds less, the branch tables (65 B) and the launch state (32 B). Beside
them, on either backend, the run's record holds the axial wavenumbers of its crystal
group (16 B), from before the backend is built to the end of the run; the bounds below
include it. The second part is
what the backend's march holds beside them, which depends on the backend and the
integrator, and the pass's buffers at its node chunk, the nodes it transforms at once:

| Backend and integrator | What the march holds | Bound |
|---|---|---|
| `numpy_ref`, a seven-stage Runge–Kutta pair (`RungeKutta()`, the route's default) | the stepper's registers, nine state volumes (288 B), and the nonlinear pass's scratch (48 B); and at each node of the chunk the pass's twelve fine signals, `96 n_to` B | 625 B per sample and the node buffers |
| `numpy_ref`, `LowStorageRungeKutta()` | two registers (64 B) and the scratch (48 B); and the same node buffers | 401 B per sample and the node buffers |
| `native` on a CPU build, a seven-stage pair | the march's fifteen state volumes (480 B), the scratch (48 B), the pass's field map (48 B) and its column mask (2 B); and at each node of the chunk the pass's buffers and the monitor's rows, `3 ((n_to/2 + 1) 16 + 8 n_to) + 32 n_t` B | 867 B per sample and the node rows |
| `native` on a CPU build, `LowStorageRungeKutta()` with `propagator_mode="recompute"` | the march's four state volumes (128 B: the state, its two registers and the operator), the scratch (48 B), the field map (48 B) and the column mask (2 B); and the same node rows | 515 B per sample and the node rows |
| `native` on a CPU build, `LowStorageRungeKutta()` with `propagator_mode="auto"` or `"tabulate"` | as the row above, and the propagator table, one more state volume (32 B) | 547 B per sample and the node rows |

A pair of `s` stages holds `32 (s + 2)` B per sample of registers on `numpy_ref` and
`32 (s + 8)` B of march on native. Under the low-storage march the native backend's CPU
build tabulates its propagator, one table of $\exp(hD/2)$ rebuilt when the step $h$
changes, unless `propagator_mode="recompute"` is stated; the bound follows the mode.
The node chunk is the one the backend will plan, read before anything is translated
from the grid's counts and the settings' node budget: on a 64 × 64 grid with
`n_to` = 4096 the default budget takes 2048 nodes, whose rows add 128 B per sample at
1025 bins on native and 192 B on `numpy_ref`.
{py:func}`~solprop.crystal.memory.construction_memory` called with no integrator counts
the least march the backend runs, the low-storage one without a table, so on native it
returns 515 B per sample and the node rows; called without a chunk, it counts one node.

Construction refuses, by name, a run whose bound exceeds the machine's memory limit (the
least of the physical memory, the control group's limit and the SLURM allocation). The
refusal states the backend, the bound, the limit, the number of samples, the two largest
rows and the part held once translated; a bound equal to the limit is admitted. Where
the backend was left at `"auto"`, it says that `"auto"` resolves to native and gives the
reference backend's bound beside the remedy of naming `backend="numpy_ref"`. Settings
assigned to a built simulation are checked again, against the limit construction read,
since the bound moves with the backend, the integrator and the propagator mode; that refusal says that the
assigned settings are refused, and that the simulation can keep the settings it holds. Every row is an array the run
holds whole at one moment, so the check never refuses a run that would fit. It leaves
out the transients of the table build and of the steps, the transforms' plans and the
statistics; these set the peak, so an admitted run can still exceed the limit. It also
leaves out, on a GPU build, the host copies of the tables while the workspace is built
(81 B, not measured on a device).

The fields the output keeps, 32 B per sample for each saved plane whose field is held,
are counted beside the bound, and only when the run starts: construction does not know
the output, and checks the bound alone, whatever the settings keep. Before it selects a
backend, `run()` counts the output it is given for the planes the run has left (on a
resume, those after the plane it restarts from): a `MemoryOutput` (what `run()` writes
to by default) holds every kept plane to the end of the run, `32 k` B per sample for `k`
of them; a `MemoryOutput` subclass that does not take exported fields holds the plane
being written beside its `k` rows; a file, a callback, or an output class with its own
`save` is counted with one plane, the plane it is writing, where any plane left keeps
its field, and with none where none does. A scan's point is counted by what the scan's
capture holds, not by its builder's settings (which keep every field): a copy of each
plane the scan selects and the plane being written; the plane being written alone where
the scan selects none but a reduction reads the fields; and nothing where no field is
kept, as for a statistics-only scan, `run_scan`'s default. A refused scan point's
message suggests keeping fewer fields in the scan. Only `run()`, and the runs a scan
makes through it, are checked when they start: a problem run directly with
`run_problem` is not. A run whose bound fits and whose output does not is refused with
its own message: the bound, how many planes keep their field, what holds them and their
figure. Keep fewer fields (`fields="planes"` with `field_planes`, or `"none"`), or write
to a file (`run("out.h5")`), which holds one plane at a time; a run that keeps no field
is never refused for its output. The construction report's `output` row states the
planes kept and what the start of the run will count for them, in memory and in a file
or callback, or, where the run will refuse the settings' field planes (one outside the
run), why.

Measured on an arm64 macOS CPU build on a 64 × 64 grid at 1025
bins, at the automatic node chunk of 2048 nodes, a native run held its bound plus 2.5
to 2.8 B per sample above its memory after imports once its workspace was built, and
at its peak its bound plus 2.7 to 3.0 B keeping no field, plus 34.9 B keeping one plane's field
and plus 195 B keeping six, 32 B per kept plane. Measured on a line of 64 columns
and on a 37 × 42 Cartesian grid, each with 129 frequency bins: on `numpy_ref` the traced
peak of a run was 1.37 to 1.46 times the bound under a seven-stage pair and 1.23 to 1.29
times under the low-storage march; on native, what a run held at its saved planes was
1.09 (Cartesian grid) and 1.43 (line) times the bound under a seven-stage pair, and 1.12
and 1.17 times under the low-storage march. On the lines
and Cartesian grids measured earlier on `numpy_ref`, the peak resident memory of a run
was 6.7–9.2 times the translated 273 B per sample. Check the limit against the peak,
not against the bound.
When the memory query fails (the operating system refuses it, or an environment variable
it reads is malformed) or returns no positive limit, the check is skipped and the
construction report says that the limit is unknown, and why, and the run's stage is
skipped too; otherwise the report prints the bound and the limit construction checked it
against.

On a GPU build of the native backend the march's rows lie in the device's memory.
Construction then counts the 273 B per sample and the record's 16 B against the host's
limit, and the backend compares what the device would hold (578 B per sample under a
seven-stage pair; under the low-storage march 226 B recomputing its propagators, as
`"auto"` does on a device, and 258 B with `propagator_mode="tabulate"`; each with the
column mask; and the node rows above at the node chunk it chooses from the device's free
memory) with the device's free memory before it builds its workspace. A run
that would not fit is refused there by name: the refusal states both figures, the march
counted and the node chunk, and suggests fewer transverse columns or frequency bins, or
`backend='numpy_ref'`. Like the host's bound, the device's is a lower bound that leaves
out alignment, plans and statistics. On such a build the construction report's
`memory_device_march` names the march counted there (for example "low-storage march
with no propagator table"); it is `None` on a CPU build. A CUDA build runs the route;
any other GPU build refuses it ([Backends](#backends)).

A Kerr term adds no held array and does not change the bound: its cubic is formed in the
nonlinear pass's node buffers, whose peak the quadratic products already set. Its traced
memory, held or peak, was unchanged on the lines and Cartesian grids measured (within
0.14 B per column and bin), but the process's peak resident memory rose with it by 15 to
33 B per column and bin (1 to 1.5 %) on the lines and on the 16² Cartesian grid, and
not on the 32² one.

Constructing the simulation realises the launch: it builds the branch tables, about
1.2 kB per column and bin at a measured 32 × 32 × 433 size, before any estimate can be
asked for, and the first translation takes those tables rather than build them again (a
pickled copy of an untranslated simulation builds its own). Until then a constructed
simulation holds them, 65 B per column and bin beside its 32 B launch state, and only
translating it (which the construction report does) releases them; this counts when
many simulations are built before any is run. The peak resident memory, measured
one build per process with a baseline process subtracted, was about 2.4 kB per column
and bin on lines of 32–512 columns and about 1.9 kB per column and bin plus 0.14 GB on
Cartesian grids of 16² to 88² columns:
1.7–2.3 times the ledger. A step took about 1.35 µs per column and bin, on one machine
under some load from other work. These are measurements, not laws: size a large
Cartesian run from a short run of its own.

### Backends

The settings' backend is `"auto"` by default, which resolves to the native backend, as
on every route. Nothing falls back to the reference backend: a crystal run the native
backend does not take is refused by name, whether the backend was named or left at
`"auto"`, and the refusal gives `SimulationSettings(backend='numpy_ref')` as the remedy.
Where solprop-native is not installed, settings left at `"auto"` are refused when they
are built, as on every route, and name `backend="numpy_ref"`.

**The native backend's CPU build** runs a crystal run on a `FieldGrid` (a plane wave, a
line or a Cartesian grid) under a Runge–Kutta integrator (`RungeKutta()`, the route's
default) or the low-storage march (`LowStorageRungeKutta()`, fourth order on a fixed
schedule with no error estimate), and under a controller with or without weights
([error control](#error-control)). On such a run it evaluates every statistic
of the route, the default set (`stats=None`) included, and takes a `mask_warning` level
or `None`. Settings that state the controller alone are enough:

```text
settings = SimulationSettings(
    controller=PIController(rtol=1e-6, atol=0.0),  # illustrative tolerance
)
Simulation.from_crystal(grid, space, medium, orientation, launch,
                        thresholds=thresholds, settings=settings, mask_warning=1e-3)
```

The native backend steps at a fixed schedule or under the controller, with
the Kerr term, the node collar and the temporal absorber under either scheme, as the
reference does. It runs the boundary monitor of the time window's edges with the same
record, warning and stop, and under the split-step scheme the monitor's crossing limit
shortens an adaptive step and refuses a fixed step beyond it. It keeps the
`absorbed_energy` account when the statistic is asked, and writes it with the run's
outcome in the reference's form: the `execution` record of `/meta/outcome` holds
`absorbed_energy`, with `node_collar`, `temporal` and `mask_after_split` (energies in
J/m², J/m or J by kind; the last is the part of `temporal` that the mask removed after
the split steps), `start_powers` (the two in-stage absorbers' powers at the last
committed state, in J/m³, J/m² or J/m) and `interpolated`, which is always `false` on
the native backend.

Under the low-storage march the native backend takes each `propagator_mode`:
`"tabulate"` holds one table of $\exp(hD/2)$, built again when the step $h$ changes;
`"recompute"` forms the factor in each pass and holds no table; `"auto"`, the default,
tabulates on a CPU build and recomputes on a GPU build, which holds the table only
under `"tabulate"`. The two modes agree to rounding, not to the bit. The march
keeps the `absorbed_energy` account and runs the boundary monitor as the Runge–Kutta
march does. A step beyond the march's stability limit beside an in-stage absorber is
refused on both backends with one message
([choosing a stepper](../numerics/choosing-a-stepper.md)).

A resumed run continues on the native backend with its `absorbed_energy` account: the
backend restores the record the file holds at its last plane, whichever backend wrote
it ([resuming](../results/resuming.md)).

On a field grid it runs every launch on this page: through a face, from sampled branch amplitudes
and from the planes of an earlier stage. At fixed steps, tests hold such runs to the reference's
fields within 6.5e-12 to 1.25e-11 of the peak after eight steps, depending on the case
([what is validated](#what-is-validated)).

The mask-share warning is the same on both backends. With a level, the run takes the
mask diagnostic at every plane it observes, the launch plane of a fresh run included,
whether or not `mask_shares` is among the statistics, and logs one warning at the first
plane whose off-mask ratio (`mask_shares[2]`) exceeds the level. With
`mask_warning=None` the diagnostic is taken only where `mask_shares` is asked. The
diagnostic is one more evaluation of the nonlinear polarisation at each such plane.

**`backend="numpy_ref"`**, the reference backend, runs everything this page describes.
One thing needs it: an `EnvelopeGrid`.

Construction refuses an envelope grid on the native backend. For a backend left
at `"auto"` the refusal reads "backend='auto' resolves to native, which
does not run the crystal route on an EnvelopeGrid (settings copied from ones left
at 'auto' and given backend='native' read as left at 'auto'); for this run, give
SimulationSettings(backend='numpy_ref')". For `backend="native"` it reads
"backend='native' does not run the crystal route on an EnvelopeGrid. The native
backend runs a FieldGrid with integrator=RungeKutta() or LowStorageRungeKutta() under a
controller with or without weights, and every statistic of the route; for this run,
give SimulationSettings(backend='numpy_ref')". As the first says,
settings copied with `dataclasses.replace` from ones left at `"auto"` and given
`backend="native"` still read as left at `"auto"`.

**The native backend's CUDA build** (NVIDIA GPUs) runs what the CPU build runs on this
route: both marches, a controller with or without weights, the absorbers under either
scheme, every statistic, the boundary monitor, the `absorbed_energy` account and a
resumed run that continues it. An envelope grid is refused there as on the CPU build.
Before it builds its workspace the backend checks the run against the device's free
memory (the memory check above). A CUDA build has been compared with the reference backend
on one device, an NVIDIA A40, within the bounds of the route's comparison cases: runs
of fixed steps under both marches, one weighted error norm per weighted case, and
resumed starts from a record the reference wrote. An adaptive march, a resumed start
under the split-step temporal absorber and a resume from a record a CUDA run wrote
have been compared with the reference on CPU builds only.

Any other GPU build of the native backend refuses the route by name whatever the
settings, when the run starts and before any step. Today that is a HIP build (AMD
GPUs), whose crystal kernels are compiled but have never run on a device. The refusal
names the build and the two remedies: a CPU or CUDA build of solprop-native, or
`backend='numpy_ref'`.

On every backend, the multistep integrator, the polarisation taper and
`Simulation.with_mixture` are refused by name on this route, and so is every setting the route does not take, such as
`interpolate_planes`, `step_planes`, `stretch` and `interval_cap`, unless left at its
default.

### What is validated

SEP 8 §7 defines the validation rows, and the SEP's implementation record (Part II) is
where their results are kept. What has been measured so far:

- **Plane wave** (Part II, *The reference pass*): the sinc² law of undepleted SHG and SFG,
  depleted SHG against the coupled-wave equations, parametric gain, the cascaded phase
  and a mixed process with a mismatched harmonic (V-N1, V-N4 to V-N7), each with the
  measured departure and what it does not cover, such as group-velocity dispersion and
  $\mathbf q\ne0$.
- **Focused SHG without walk-off** (V-N2), line and Cartesian, through `from_crystal`:
  to 3.4e-5 against an independent pulsed paraxial reference, and to at most 3.4e-4
  against the focused-beam solutions of SEP 8 Appendix A. Not covered: off-centre focus,
  dispersive media within a band, a Cartesian run at Appendix A's $\xi=6$.
- **Focused SHG with walk-off** (V-N3), through `from_crystal`: to 4e-6 on the line and
  5.7e-5 in one Cartesian case ($\xi=1$, $B=2$) against a pulsed paraxial reference that
  includes the walk-off's coupling term, and to about 4e-3 against Boyd and Kleinman's
  $h$, a difference dominated by that coupling term, which note 2 of SEP 8 §7 (the V-N3
  set-up) does not list; on the line at $\xi=2.84$ and $B=0$ to 4 only. Not covered: $\sigma=0$
  with $B<4$, other $\xi$ with walk-off on the line, walk-off along $y$, a real dispersive
  crystal.
- **Envelope grids against field grids** (V-P1, Part II, *Envelope grids*), in two forms.
  On one window and lattice, with fixed steps, the spectral absorber only and no temporal
  absorber, the two runs agree on every active bin to 2.5e-15 to 1.3e-12 of the state,
  against budgets of 5.7e-13 to 1.1e-10 built from rounding counts, the strongest case
  converting 2.8 % with a Kerr phase of 0.15 rad in a dispersive test crystal. Through
  `from_crystal`, on different windows and lattices with the default absorbers under
  both absorber schemes, the laboratory fields agree to 5.4e-11 to 7.5e-9 of the peak
  against a sum of measured terms. Neither form tests the temporal absorber: the pulses
  stay clear of the collars (see [above](#the-absorber-and-the-field-grids-twin)).
- **The Kerr term's carrier groups on an envelope grid** (V-K2, V-K3): the energy
  exchange between a wave and its third harmonic, and the doubly conjugated group on
  the mask, against the field grid's pass and run.
- **Light handed from stage to stage** (SEP 62 §7, V11, V13, V25, V30). A crystal split in two
  gives the whole one's field to 1.4e-10, at a step tolerance of 1e-8, with and without the Kerr
  term. Two crystals with a waveplate between them, all four faces bare, transmit the product of
  the four normal-incidence transmittances to 3e-9 in each of three bands, and every account
  closes to rounding. A crystal's exit focused into a capillary couples what a quadrature of the
  paraxial beam gives, to 9e-6. These are runs on the reference backend. Not
  covered in a chain: biaxial crystals, and envelope grids.
- **The same launches on the native backend's CPU build** (SEP 62 §7, V17), against the reference:
  a beam through a bare face at an angle, sampled amplitudes on both branches and on one alone, a
  crystal's exit plane beside a beam from outside, light launched outside the
  [product box](#margins-instead-of-padding), and a plane under an in-stage
  temporal absorber. Seven cases on field grids, five on lines and two on a Cartesian grid, each of
  eight fixed steps with $\chi^{(2)}$ and Kerr terms. The guarantee is the bound the tests hold the
  field to, 6.5e-12 to 1.25e-11 of its peak after eight steps; every statistic, the
  `absorbed_energy` account and the field outside have bounds of their own. The differences
  measured, on one build and one machine, change with the run and the threads, and were at most
  6e-16 of the peak. Runs with one and four
  threads, a run resumed on the other backend, and a second launch on one backend
  ([the runner](../setup/running.md#many-inputs-one-backend-the-runner)) are held as well. Both
  backends are given the launch, the face and the tables by the same code, so their agreement says
  nothing of the physics of those; the rows above do. Not covered: these launches on a CUDA or HIP build,
  and adaptive steps in the tests.

## Reading the output

A crystal file stores the two branch amplitudes per column in the optics convention, with
the field map the run used and a synthesis recipe ([a crystal run's
record](../results/output.md#a-crystal-runs-record)). Its readers are
{py:mod}`solprop.processing.crystal`'s: `branch_amplitudes`, `laboratory_field`,
`crystal_field_map`, `rebuilt_field_map` and `crystal_statistic`, beside `grid_of`,
`nearest_plane` and `layout`, and `crystal_exit` and `field_plane` with `exit=`, which read
[the field outside](#the-field-outside-the-crystal). Every other processing and plotting
reader refuses a crystal file by name, and
`solprop.capabilities.output(handler).admitted_readers` lists the ones that read it:

```python
from solprop.capabilities import output as statement
from solprop.processing.crystal import crystal_statistic

z, energy = crystal_statistic(output, "branch_energy")  # J/m^2 here, slow first
print(sorted(statement(output).admitted_readers))
```

The statistics a crystal run admits, their units on each kind (J/m², J/m, J for
energies) and their widths about the fluence centroid are in the
[statistics catalogue](../results/statistics-catalogue.md#the-crystal-route), with
`absorbed_energy`, `absorbed_power` and the mask shares; an envelope grid forms nine of
them ([above](#what-is-refused-and-the-defaults)). The boundary monitor watches the
time window's edges only: a transverse edge is refused, as the monitor reads each column's
cycle-averaged power, which has no edge in node space. It does not run on an envelope
grid. What a live view of a running
crystal run reads is in [a crystal run's record](../results/output.md#a-crystal-runs-record).

`absorbed_energy` and the fall in `energy` over a run are not an exact balance, on
either backend. The account integrates the node collar and the temporal absorber only,
with the error of its rule. Beside that, the nonlinear stages themselves change the
energy a little: a pulse that reaches the ramp of the time window exchanges energy with
the windowed nonlinear polarisation, at third order in the field; a tensor within
`symmetry_tolerance` of full symmetry keeps what it has of its asymmetry, which need
not conserve energy; and products the grids do not resolve alias. On the run where the
difference was measured, a line with a split-step temporal absorber, its pulse launched
onto the window's ramp and a test tensor that is deliberately not symmetric, it is
5.8e-8 of the account
([backend design](../../dev/backends.md#4-native-the-compiled-cpu-and-gpu-backend-a-second-distribution),
*The account is not an energy balance of the stages*).

No reader forms the real-space field $E(x, y, t)$ of a crystal file:
`laboratory_field` returns $\mathbf E_c=F_E\,a_c$ per transverse column, and the
record's synthesis recipe ([a crystal run's record](../results/output.md#a-crystal-runs-record))
states how to form the field at the transverse nodes from it. The
[tutorial](../../auto_tutorials/free_space/plot_13_crystal_shg.rst) forms fluence
profiles that way.

A crystal run resumes as other runs do, with what is particular to it in
[resuming](../results/resuming.md): a fixed-step resume is exact, an adaptive one
restarts the controller, the `absorbed_energy` account is carried across on either
backend ([above](#backends)), and a different
mask-warning level is refused. A crystal run cannot start a new run from a saved plane by
itself; the plane's amplitudes can be [launched as a sampled
field](#launching-a-sampled-field).
An envelope run rebuilt from its file states its frame
([above](#rebuilding-a-run-from-its-file)).

The model, its derivations and the record of how the route was built and verified are
[SEP 8](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0008-quadratic-crystal-optics.md).
