# χ⁽²⁾ crystals

A crystal run propagates light through a birefringent crystal with a second-order
(χ⁽²⁾) nonlinear tensor: second-harmonic generation (SHG), sum-frequency generation
(SFG), parametric amplification
and the cascaded phase, with walk-off, group-velocity mismatch and diffraction in one
calculation. It is built with {py:meth}`Simulation.from_crystal
<solprop.driver.simulation.Simulation.from_crystal>` on a plane wave, a line or a
Cartesian grid, and runs on the reference backend. The model and its derivations are
[SEP 8](../../dev/seps/sep-0008-quadratic-crystal-optics.md); this page states how to set
up a run, what the run reports, and the limits of the model as built. The
[type I SHG tutorial](../../auto_tutorials/free_space/plot_13_crystal_shg.rst) runs a
complete case on a line and compares the harmonic's walk-off with its closed form.

Every threshold of the route, the controller's tolerance, the mask-warning level and the
launch budget are stated by the caller: **none has a default**. The values in the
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

The time axis is a field grid ({py:class}`~solprop.grid.FieldGrid`); an envelope grid is
refused, and waits for SEP 8's Phase 2.

The run's moving frame, {py:class}`~solprop.crystal.frame.CrystalFrame`, is the group
delay per length of a branch at a wavelength, `CrystalFrame.branch(label,
wavelength=...)`, or one given directly in s/m, `CrystalFrame.direct(group_delay)`. With
`frame=None` the run takes the branch of a launch of one labelled member at the grid's
reference wavelength; a launch of laboratory fields, or of several members, is refused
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
- **The settings**: `backend="numpy_ref"` and a stated `controller`; the crystal row of
  the [route defaults](../numerics/choosing-a-stepper.md#the-defaults) holds no tolerance.
  `mask_warning` (a level, or `None` for never) and `launch_budget` are required keywords.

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
    launch_budget=1e-6,  # illustrative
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

A {py:class}`~solprop.crystal.launch.CrystalLaunch` member is one beam, launched either way:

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
  `jones=`. A laboratory-field member takes no tilt.

Members combine with `+`, and a launch of several members states its frame. Each is
scaled alone to its requested energy in the grid's
measure (J/m², J/m or J), read from its temporal pulse as
{py:class}`~solprop.pulses.SpatialPulse` reads it: the equal-flux energy, the
time-integrated axial flux. The beam is a temporal pulse on the plane wave and a
{py:class}`~solprop.pulses.SpatialPulse` on a line or a Cartesian grid. Its `tilt` and
`displacement` apply at the launch plane, after `propz`, as on the free-space route: a
negative `propz` puts the waist inside the crystal, carried there by each branch's own
operator, so that an extraordinary beam's waist lands displaced by its walk-off over
the distance between the waist and the launch plane. `tilt` is the internal wave-normal
angle, applied with each branch's own $k_z$. The launch lies inside the crystal: no Fresnel factor is applied.

**The launch budget.** Content off the sample mask or outside the product box is zeroed
and **not** made up: the beam's transverse tails beyond the box, and its spectrum outside
the active band. A member whose removed share exceeds `launch_budget` is refused,
with a remedy that names the band or the transverse sampling. Each member's launched
energy is its request less its own removed share; the
[construction report](#the-construction-report) gives the largest as
`launch_removed_share`. For a Gaussian, if the share of its squared norm beyond the box,
and beyond the window, is $\operatorname{erfc}(a)$ on each axis, the grid needs about
$2a^2/(f\pi)$ samples per axis at product margin $f$: for example about 32 at $f=0.5$ for
a share of 1e-12. The window is checked separately: a beam whose launch-plane fluence
exceeds 1e-6 of its peak at the window's edge is refused. A pulse whose spectrum the
band truncates needs a budget at least as large as its leak.

## Thresholds have no defaults

SEP 8's Appendix E lists the tolerances, margins and bounds its rules use without giving
a value, and none has one yet. A crystal run states each. The construction report prints
the cutoff fraction, angular margin, sign bound, band samples, birefringence tolerance and
launch budget beside the readings they limit; the table's last column says where each
other one shows. What each decides:

| threshold | what it decides | units | where it shows |
|---|---|---|---|
| `cutoff_fraction` | A sample whose smaller forward root is at most this fraction of $\omega/c$ is off the mask (§4.5, condition 2). It also bounds the admitted wave normals, $\arccos(f_c/n_{hi})$ | dimensionless | the cone's mask term, each branch's reach, the fraction that would clear the nearest optic axis |
| `separation_margin` | The least admitted separation of the forward from the backward roots (§4.5, condition 3) | $\omega/c$ | not printed; its effect is in the admitted share |
| `angular_margin` | How close an optic axis may come to the cone of admitted wave normals (§6.3) | rad | each axis's angle from $z$ and its clearance |
| `birefringence_tolerance` | When a principal-index difference counts as a zero of the birefringence (§6.3) | dimensionless | the least birefringence over the band samples |
| `n_band_samples` | How many frequencies the degeneracy check samples; they also set the cone's index bounds | count | beside the least birefringence |
| `anchor_tolerance` | When the sign rule's anchor component is too close to its threshold (§6.3) | relative | — (a refusal names the component) |
| `sign_bound` | The least cosine between a branch's field and its anchor's (§6.3) | dimensionless | the gauge's tilt limit, $\arccos b$, and the cutoff fraction $n_{hi}b$ |
| `product_margin` | The share $f$ of the largest transverse wavenumber within which a launch may put light (§5.5, §6.7); at most 2/3 | dimensionless | not printed; its effect is in the launch's removed share and the `product_margin_share` statistic |
| `symmetry_tolerance` (of the medium) | The largest departure from full symmetry accepted in the tensor | relative | not in the report; a tensor beyond it is refused |
| `tangential_fraction` (of phase matching) | Whether a critical point of $\Delta k$ is a tangential zero, as a fraction of $\pi/L$ (§5.4) | dimensionless | the kind of each zero |
| `mask_warning` | The level of the in-band off-mask ratio $r_2$ of the polarisation above which the run warns once, in its log, or `None` | dimensionless | not in the report; the `mask_shares` statistic |
| `launch_budget` | The share of a launch member's norm that may be zeroed | dimensionless | `launch_removed_share` |
| the controller's `rtol`, `atol` | The step error; no tolerance is qualified on this route (SEP 8 Q9) | — | not in the report; the run's step history |

`mask_shares` ([statistics](../results/statistics-catalogue.md#the-crystal-route)) is the
reading for the mask: where the quadratic polarisation's $\sum|\widetilde P|^2$ lands,
as three ratios to the part on the mask (below the band, above it, in band but off the
mask) and the on-mask part's share of the total. Optical rectification dominates the
total, so only $r_2$, the in-band part off the mask over the part on it, is informative; it is identically zero on a plane wave. The warning reads
$r_2$ at every saved plane once a level is stated, even when `mask_shares` is not asked
for. Nothing stops a run on it.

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
  self-phase the forward model omits ([below](#longitudinal-feedback)), at the grid's
  reference wavelength. Never positive.
- **Degeneracy cone**: a half-angle from laboratory $z$, the lesser of the grid term and
  the mask term; each optic axis's least angle from $z$ over the band samples and its
  clearance after `angular_margin`; each branch's reach under the mask; and, to clear the
  nearest axis, the cutoff fraction and the spacing that would each do it alone. The cone
  is conservative ([below](#the-admitted-cone-and-the-gauges-tilt-limit)).
- **Least birefringence** over the band samples, beside `birefringence_tolerance`. The
  degeneracy check also searches between the samples; this reading does not.
- **Admitted share**: the share of the active band's samples on the mask.
- **Launch**: the removed share, the largest of any member, out-of-band spectrum
  included and not made up; and the largest 2 × 2 condition number of a laboratory-field
  member's projection, 1 when every member is labelled.
- **Phase matching**, when asked: the zeros of
  {py:func}`~solprop.crystal.phase_matching.crystal_phase_matching` over the run's length, with their
  angle `theta` from principal axis 3 at the given `phi`, whatever the run's orientation,
  each zero's kind under the tangential fraction stated; the report object's entries
  also hold each wave's walk-off and group delay, which the printed report leaves out.

The report reads the run's own branch tables. On a fresh simulation the first report
costs a full translation, in time and memory, which the run then reuses.

## Limits

### The forward model

Only the two forward branches are propagated: the nonlinear driving of the backward pair
is dropped (§4.6). Near a backward degeneracy or at grazing propagation a small tensor
alone does not make this valid; the separation margin and the cutoff fraction keep such
samples off the mask.

### Longitudinal feedback

The polarisation is evaluated on the linear field. The driven longitudinal field,
$E_z=-P_z/(\varepsilon_0\varepsilon_{zz})$, is not fed back into it, and the run omits the
self-phase that feedback makes (§4.6). The route does not include it
([#1008](https://github.com/LupoLab/solprop/issues/1008)); the report estimates it:

- The **feedback index** is the $2\omega$ part only: at normal incidence, for one branch
  carrying the whole pump at the reference wavelength, with the harmonic driven but not
  converted. It is an omitted local index, not the material's Kerr $n_2$, and it does
  not depend on whether the tensor was given as $d$ or $\chi^{(2)}$. It excludes the
  cross terms between the branches and the feedback on the harmonic.
- The **rectified part**, from $E_z$ at zero frequency, adds
  $2\varepsilon_{zz}(2\omega)/\varepsilon_{zz}(0)$ times the index, with the same sign.
  The report evaluates it only when `static_permittivity_zz` is given: the laboratory
  $zz$ static permittivity in the run's orientation, lattice response included, which the
  optical models do not give. It assumes an open circuit at zero frequency ($D_z=0$, as
  in an isolated slab) and mixes through the optical tensor, so an ionic (electro-optic)
  part of the quasi-static response is left out.
- Against the Maxwell slab reference, the estimate holds: on the $\chi^{(2)}_{zxx}$-only
  case of §4.6 at $\mathbf q=0$ and a phase of 1e-4 rad, the slab's phase and the phase
  the report's index predicts differ by 3.1e-6 relative, within the second-order term
  the estimate leaves out, and the route's own fundamental phase equals that of a run without the
  tensor (validation row V-N9; not covered: $\mathbf q\ne0$, the rectified field). In
  Phase 0 the omitted rate at $\chi^{(2)}=1$ pm/V and 10 GW/cm² was 1.9–2.5e-5 rad/mm for
  that case, and at most 3.0e-5 rad/mm over 300 random symmetric tensors in one uniaxial
  geometry; four times larger at $d=1$ pm/V (§4.6).

### No noise

A crystal run carries no noise and refuses a noise model: optical parametric generation
from vacuum is not modelled ([#954](https://github.com/LupoLab/solprop/issues/954)).

### Symmetric tensors only

The model is a fully (Kleinman) symmetric tensor, whose interaction conserves energy. A
tensor whose departure from full symmetry exceeds `symmetry_tolerance` is refused;
`symmetrise=True` takes its symmetric part on request and records the size of what was
discarded.

### No Kerr term

The medium's isotropic third-order term (`chi3`) is refused by `from_crystal`; it waits
for SEP 8's Phase 2. A crystal run holds χ⁽²⁾ alone.

### Margins instead of padding

The transverse products are not padded. A quadratic product of two fields within
$|q|\le f\,q_{\max}$ on each axis reaches $2f\,q_{\max}$ and folds back to land no closer
to the band than its edge when $f\le2/3$: Orszag's two-thirds rule
([doi:10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2](https://doi.org/10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2)).
That region is the **product box**, and `product_margin` is $f$, at most 2/3. The launch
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
least and greatest principal indices over the band samples, and $f_c$ the cutoff fraction.
The bound is conservative: it pairs the smallest index with the lowest frequency. A fine
grid admits wave normals to grazing, and then the cutoff fraction alone sets the cone:
choose it as a largest wave-normal angle, with the orientation, so that the optic axes
lie outside. {py:func}`~solprop.driver.routes.crystal.cutoff_fraction_for_angle` returns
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

from solprop.driver.routes.crystal import cone_report, cutoff_fraction_for_angle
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
        launch_budget=1e-6,  # illustrative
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
cleared = build(LineGrid(64e-6, 64), dataclasses.replace(limits, cutoff_fraction=fraction))
print(f"cutoff_fraction {fraction:.4f}: cone {cleared.crystal_report().cone.cone:.3f} rad")
```

On the 2 µm line the grid term sets a cone of 38°, past the axis at 29°, and the build is
refused with the cone, the axis and both remedies. On a square Cartesian grid of the same
spacing the corner is $\sqrt2$ further out and the cone is 61°. The run builds with a
spacing above 2.81 µm on the line or 3.98 µm on the Cartesian grid, or with a cutoff
fraction above 1.490 and below 1.632, the least forward index, on either; `cutoff_fraction_for_angle` gives one for an angle 0.01
rad inside the margin.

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
with the fraction that would do), and the `absorbed_energy` statistic reports what it
removes. An aligned launch is refused if its own fluence reaches the window's edge, and the
boundary monitor watches only the time window's edges
([below](#reading-the-output)): nothing watches the transverse edge during the run.
Check that the beam stays clear by forming its fluence at the saved planes, as the
tutorial does, and by widening the window: `beam_radius` and `fwhm_r` are taken about the
fluence centroid, so they do not show a beam walking towards the edge.

### Memory

A crystal run holds dense operators. Section 6.8 of SEP 8 gives the allocation arithmetic
(state, field-map tables, the dense operator with its coefficients, the stepper's
registers and the nonlinear scratch), which
{py:func}`~solprop.crystal.memory.crystal_memory` evaluates for a grid: 448 B per
transverse column and frequency bin. The process's peak resident memory, measured on
crystal runs of 576 and 1024 transverse columns by 513 frequency bins, was 0.96 and
1.48 GB: about 2.3 kB per column and bin plus 0.3 GB by a two-point fit, about five
times the arithmetic. That is a measurement on one machine, not a law: size a large
Cartesian run from a short run of its own.

### Reference backend only

The route runs on `numpy_ref`. `backend="native"`, and `"auto"` where it resolves to
native, are refused by name before any table is built; SEP 8's Phase 3 brings the route
to the native CPU backend. The multistep integrator, the polarisation taper and
`Simulation.runner()`, `input_port`, `with_input` and `with_mixture` are refused by name
on this route, and so is every setting the route does not take, such as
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
  $h$, a difference dominated by that coupling term, which the SEP's Appendix A note 2
  does not list; on the line at $\xi=2.84$ and $B=0$ to 4 only. Not covered: $\sigma=0$
  with $B<4$, other $\xi$ with walk-off on the line, walk-off along $y$, a real dispersive
  crystal.

## Reading the output

A crystal file stores the two branch amplitudes per column in the optics convention, with
the field map the run used and a synthesis recipe ([a crystal run's
record](../results/output.md#a-crystal-runs-record)). Its readers are
{py:mod}`solprop.processing.crystal`'s: `branch_amplitudes`, `laboratory_field`,
`crystal_field_map`, `rebuilt_field_map` and `crystal_statistic`, beside `grid_of`,
`nearest_plane` and `layout`. Every other processing and plotting reader refuses a crystal
file by name, and `solprop.capabilities.output(handler).admitted_readers` lists the ones
that read it:

```python
from solprop.capabilities import output as statement
from solprop.processing.crystal import crystal_statistic

z, energy = crystal_statistic(output, "branch_energy")  # J/m^2 here, slow first
print(sorted(statement(output).admitted_readers))
```

The statistics a crystal run admits, their units on each kind (J/m², J/m, J for
energies) and their widths about the fluence centroid are in the
[statistics catalogue](../results/statistics-catalogue.md#the-crystal-route), with
`absorbed_energy`, `absorbed_power` and the mask shares. The boundary monitor watches the
time window's edges only: a transverse edge is refused, as the monitor reads each column's
cycle-averaged power, which has no edge in node space. What a live view of a running
crystal run reads is in [a crystal run's record](../results/output.md#a-crystal-runs-record).

No reader forms the real-space field $E(x, y, t)$ of a crystal file:
`laboratory_field` returns $\mathbf E_c=F_E\,a_c$ per transverse column, and the
record's synthesis recipe ([a crystal run's record](../results/output.md#a-crystal-runs-record))
states how to form the field at the transverse nodes from it. The
[tutorial](../../auto_tutorials/free_space/plot_13_crystal_shg.rst) forms fluence
profiles that way.

A crystal run resumes as other runs do, with what is particular to it in
[resuming](../results/resuming.md): a fixed-step resume is exact, an adaptive one
restarts the controller, the `absorbed_energy` account is carried across, and a different
mask-warning level is refused. A crystal run cannot start a new run from a saved plane.
