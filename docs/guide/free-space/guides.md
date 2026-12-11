# Guides on a free-space grid

A free-space medium can carry a weak, continuous transverse index profile: a
graded-index fibre or slab, or a taper of one. The radial, Cartesian and line grids then
propagate every mode the grid resolves, bound or not, with no table of modes and no rule
about where a mode is cut off, and any launch the grid resolves can be made: offset,
tilted, focused or noisy. This page says how to set one up, how to size the grid and the
lattice of phase planes that carries the profile, what the run records, and when the
general modal route is the better choice. The model and its numerics are in
[the free-space model](model.md#a-transverse-index-profile).

## A fibre on a grid

```python
from solprop.grid import EnvelopeGrid, RadialGrid
from solprop.physdata import fused_silica
from solprop.spatial import SpatialMedium
from solprop.transverse_profile import PowerLawProfile

fibre = PowerLawProfile(contrast=0.0088, radius=26e-6)  # exponent 2: the parabola
medium = SpatialMedium(fused_silica(), profile=fibre)  # the axis index is the medium's
space = RadialGrid(78e-6, 200)  # or FreeGrid(...), LineGrid(...)
```

The permittivity is $\varepsilon = \varepsilon_{\rm ref}(1 - 2\Delta f)$ with the
medium's own index the reference, the value on the fibre's axis. A
{py:class}`~solprop.transverse_profile.PowerLawProfile` has
$f = \min((\rho/a)^p, 1)$ about its centre; on a
{py:class}`~solprop.grid.LineGrid` $\rho = |x - x_0|$ and the guide is a graded slab. A
{py:class}`~solprop.transverse_profile.SeparableProfile` is a sum of a few continuous
shapes, each with its gradient. The contrast $\Delta f$ may reach 0.01: the model is
scalar, as the `LP` family of {py:class}`~solprop.modes.graded_index.GradedIndexProvider` is. A
profile of zero contrast is the run without a profile, the same problem.

`PowerLawProfile.from_provider(provider, omega)` takes the profile of a
`GradedIndexProvider` whose exterior law is its axis law times $1 - 2\Delta$, so a grid
run and a modal run declare one fibre.

The profile is admitted beside a glass or a constant (possibly complex) index. A gas whose
density varies across the beam is not modelled (issue #371), and neither is a planar
grid, which already resolves its guide through slab modes.

## Sizing the grid

The grid must resolve the guide's numerical aperture with room for the remainder's
window, which reaches twice the aperture: translation refuses a grid whose largest
transverse wavenumber is less than twice $k \sqrt{2\Delta}$ at the top of the active
band (the one-half rule of [Cartesian free space](cartesian.md)). The cladding must be
on the grid: an outer radius or half-width inside the core is refused. For the fibre
above at 1064 nm, 200 radial points over three core radii resolve the bound modes;
on a Cartesian grid of the same width, 128 × 128 points.

A radial grid holds a field round about its axis: a profile centred off the axis, or a
separable shape that depends on the azimuth, is refused there and belongs on a
{py:class}`~solprop.grid.FreeGrid`.

## The lattice of phase planes

The profile's stiff part is applied as phase multiplications in real space at planes
along z. Between saved planes the planes form units of two equal intervals, and every
saved plane and the end of the run is a unit boundary, where the state is the field.
`SimulationSettings(index_planes=)` sets the largest interval; by default it is a
fortieth of the guide's shortest ray period, $z_p/20$ for a parabola, whose
self-imaging period is $z_p = \pi a/\sqrt{2\Delta}$ (0.616 mm, so 30.8 µm intervals,
for the fibre above). A spacing above $z_p/10$ is refused. The lattice is recorded with
the run, so a resume with another spacing is refused.

Measured on the fibre above against the dense one-way operator, the error of the bound
modes' propagation constants at $z_p/20$ is at most 0.42 rad/m at 1064 nm (`LP01` to
`LP07`), 0.16 rad/m at 600 nm and 0.63 rad/m for the mode nearest cut-off at 2.1 µm;
the second difference of the mode spacings, which sets how long the self-imaging stays
sharp, moves by at most 0.04 rad/m against the physical −12.2. Halving the spacing
quarters to halves the error until the model's own, 0.0002 to 0.25 rad/m, is reached.

Every step lands on a plane, so a step is never longer than an interval. The planes
change the state, so

- snapshots, stops and the periodic statistics wait for a unit boundary, and
  `StatsSpec.period` counts units;
- `interpolate_planes` and `step_planes` are refused, and so is the `"modified"` noise
  model, whose retained draw would not pass through the planes (the `"input"` model is
  admitted);
- a run that fails inside a unit is not checkpointed there: the file falls back to its
  last checkpoint or saved plane, as for a step abandoned in flight.

## The march and the memory

A run with a profile steps with `RungeKutta()` by default on every grid: an Adams
history cannot be carried across a plane, and `Multistep()` is refused.
`LowStorageRungeKutta()` replays the lattice's own intervals as its schedule when none is
given (each cut into equal steps under `dz_max` if that is shorter), four source evaluations an interval against the adaptive march's seven, and holds
four or five copies of the state against fifteen (see
[choosing a stepper](../numerics/choosing-a-stepper.md)). It is the choice where memory
decides. Measured on the fibre above with a Kerr response over ten intervals, against
the adaptive march at a tolerance of 1e-11, it errs by 5e-7 of the field at 50 kW and
9e-6 at 500 kW; the remainder alone contributes 1e-7.

Memory decides on a Cartesian grid. A radial run's state is small, about 160 MB a copy
for 400 radial points by 25 000 bins, so a radial run on a profile stays on
`RungeKutta()`, which controls its error. The low-storage march takes one step for each
interval of the lattice, an interval chosen for the guide's linear propagation (a
fortieth of the shortest ray period) and capped only where the remainder would leave the
march's stability region: it is not a step calibrated for the field. Its stiffness
indicator watches stability, not accuracy
([fixed schedules](../numerics/fixed-schedules.md#the-low-storage-march)), and the march
has no estimate of its error. That error, fourth order in the nonlinear term, shows as a
slow gain of energy that grows with the square of the power. A continuous wave of 185 kW in a 52 µm graded-index fibre, once its spectrum
filled a band from 345 nm to 8 µm, gained 0.3 % of its energy per centimetre at the
default interval, about a quarter of that at two thirds of the step and about a tenth at
half the step, with nothing in the stages near stiff: the Kerr rate times the step was
about 0.05 (#1004). On a GPU an adaptive step on that grid cost 0.17 s against 0.10 s
for a low-storage step, the ratio of their evaluations, seven to four. Neither march
steps across a plane, so the adaptive march costs at least 1.75 times the low-storage
march at the default interval, and about what it costs at half the interval; at 10 mm
it agreed with the march at a quarter of the interval to
4e-5 of the launched energy, where the march at half the interval differed by 4e-4.

A low-storage run on a profile that takes one step an interval, with a nonlinear
response, logs a warning at translation that names the interval and the cap that halves
the step. To check such a run, repeat a stretch with
`SimulationSettings(dz_max=...)` at half the interval, which takes two steps an interval
and leaves the planes where they are, or against `RungeKutta()`; or calibrate the
observable with `calibrate(..., order=4)`. A finer `index_planes` reduces this error
only because it shortens the step
([SEP 59](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0059-band-filling-fields.md), section 4.4).

## Light outside the core

A mode below its cut-off, and whatever the launch puts beyond the guide's aperture,
spreads into the cladding and reaches the edge of the grid, where it must be removed:
room, the boundary monitor and a real-space collar (SEP 40,
[transverse boundaries](../numerics/boundaries.md#the-transverse-boundary)). The collar's
design check propagates the launch through the guide, so a guided launch passes a collar
that the same launch without the guide would fail; the light the guide does not hold is
what the collar sees. Through a taper the check marches in steps of at most a fortieth
of the guide's shortest ray period, so its cost grows with the run's length in ray
periods.

The width statistics `beam_radius` and `fwhm_r` read the signed axial flux, which can be
negative in the radiating tails of a run with a profile, and then refuse the run (issue
#988): where light radiates beyond cut-off, give `stats=` without them.

## A taper

The radius and the contrast of a `PowerLawProfile` may each follow a
{py:class}`~solprop.profiles.ZProfile`:

```python
from solprop.profiles import Linear

taper = PowerLawProfile(contrast=0.0088, radius=Linear(26e-6, 18e-6, 5e-3))
```

Each plane takes the profile at its own position and the remainder at the centre of its
interval; the lattice follows the profile, its units a fortieth of the local ray period,
which shortens as the core narrows. The light a changing index reflects is bounded by the
routes' [adiabatic certificate](flux.md#the-adiabatic-certificate) applied to the local
wavenumber at every point of the grid: for a monotone radius taper from $a_0$ to $a_1$
at constant contrast it is
$\Lambda = \tfrac14 \ln[(1 - 2\Delta a_1^2/a_0^2)/(1 - 2\Delta)]$, 2.3e-3 for the taper
above, and the reflected fraction is at most $\tanh^2\Lambda$. The run records its
$\Lambda$ as `run.metadata.spatial["index_variation"]`; a taper beyond
`adiabatic_accuracy` is refused. Nothing else requires a taper to be slow: light it
couples out of the bound modes goes to the cladding and the collar.

## Reading the modes

{py:func}`~solprop.processing.modal.mode_amplitudes` projects saved planes onto the channels of
a {py:class}`~solprop.modes.guide.ModalGuide` built with `ModalGuide.from_provider`, on the
guide's own quadrature and at the output's own frequencies, so an envelope run is read
directly. A channel absent at a frequency (below its limit) has zero amplitude there.
Between a mode's true cut-off and its limit the grid holds a weakly bound mode the guide
lacks; it projects onto none.

## When to prefer the modal route

The general modal route, with a few channels whose dispersion must be exact, stays the
right one for a centred, round launch into a few modes: its cost does not grow with the
grid. A grid holds every mode and any launch, and its state grows as points times
frequencies, not channels times nodes times frequencies. Measured on the fibre above, the
grid's mode spacings and the provider's, extrapolated to infinite resolution, agree to the
lattice's error; the provider at its default 64 elements is low by an amount that grows
as the square of the mode order (issue #980).

This page describes [SEP 57](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0057-transverse-index-structure.md).
