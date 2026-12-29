# Coupling simulations

A simulated pulse is often the input to another optical component: a second capillary,
a fibre, a gas cell. Carrying only its spectrum or duration loses its wavefront, its
modal coherence and the frequency dependence of its transverse profile; carrying a bare
array leaves its basis, units, frame and energy meaning implicit.
{py:mod}`solprop.coupling` connects simulations through a **coherent field at a
reference plane** instead ([SEP 31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md)).
This page covers reading a saved plane as a field plane, moving it between temporal
grids, and coupling it into another simulation: a relaunch into the same basis, a
beam or a guide's exit into a capillary or another fibre, a guide's exit field
synthesised on a spatial grid, and transport of a spatial plane through free space,
lenses, apertures, mirrors, interfaces and spectral optics.

## A plane, and what it means

A {py:class}`~solprop.coupling.plane.FieldPlane` holds a field's native coefficients
exactly as an output stores them -- the optics-convention raw forward DFT of each
column, referenced to the centre of the time window
({py:func}`~solprop.fourier.spectrum_to_optics`), shape `(n_modes, n_pol, n_omega)` --
together with everything needed to use them:

| part | what it says |
|---|---|
| `kind`, `units`, `basis` | the representation: ordinary true-power mode coefficients $b = \sqrt{\operatorname{Re}n_{\rm eff}}\,a$ (`modal`, √W), general-modal coordinates (`general_modal`, √W), the order-zero Hankel spectrum of a radial field (`radial`, V m), the transverse DFT of a Cartesian one (`cartesian`, V/m) or the slab amplitude per y frequency of a planar one (`planar`, √(W/m)); the basis carries an identity digest |
| `grid` | the temporal grid: field or envelope layout, time samples, the absolute frequency of every bin, the carrier |
| `reference` | the affine reference of the stored spectrum (below) |
| `geometry` | the plane's position, the side of a declared index jump, its oriented right-handed transverse frame, and the shift it holds (below) |
| `metric` | how energy is measured there: the identity for true-power coefficients, a general basis's Gram, or for a spatial plane the exact axial Poynting flux from the medium's axial admittance and the transverse grid ([medium flux](../free-space/flux.md#a-field-planes-energy-includes-the-axial-field)) |
| `exterior` | whether the record is zero outside its samples or unknown there |
| `certificate` | the scoped path certificate of a run through a gas gradient: it bounds the linear background path, not the whole nonlinear run |
| `provenance` | the source run's configuration hash, the plane, its lineage and what was done to it |

The plane owns read-only copies of its arrays, so it cannot be changed through an
alias. `plane.energy()` is the physical energy crossing the plane in joules,
`plane.spectral_energy()` the energy per bin. A spatial plane's includes the axial field
component; `plane.component_energy()` leaves it out, as the source run's `stats/energy`
does.

**The held shift.** A beam can be displaced by more than its window reaches, as a thick
tilted plate displaces it. `plane.geometry.held`, `(h_x, h_y)` in metres along the plane's
own axes, records a displacement that is kept out of the samples: the point $(x, y)$ of the
window lies at $(h_x + x, h_y + y)$ from the path axis, which runs through
`geometry.origin` along the normal, so a beam centred in its window is really $h$ off the
axis. It is zero unless something sets it, as [a plate](#a-linear-plate) does:

```python
from solprop.coupling import PlaneGeometry

print(PlaneGeometry(0.0).held, PlaneGeometry(0.0, held=(1.858e-4, 0.0)).held)
```

A free-space gap keeps the shift and a mirror images it with the pattern. A lens or an
aperture [acts about the path axis](#elements-act-about-the-path-axis), so it meets the beam
where it really is, and `Recentre()` puts the beam back on the axis. `couple` moves the
field by it into the receiving run's window
([below](#a-beam-off-the-ports-axis)), so the beam enters where it is.

**The reference.** A run's spectrum is stored in its moving frame: the linear operator
removed $R(\omega,z) = \beta_0(z) + \beta_1(z)(\omega - \omega_o)$ (the
[frame](../../dev/conventions.md), with $\omega_o$ the reference frequency on an envelope
grid and zero on a field grid). The absolute optics-convention spectrum is

$$
\tilde E_{\rm abs}(\omega) = \tilde E_{\rm stored}(\omega)\,
e^{i(\phi + \omega\tau)},\qquad \phi + \omega\tau = \int_0^z R\,dz ,
$$

with ω the absolute frequency. τ is the absolute time of the record's $t = 0$ and φ a
carrier phase; `plane.absolute()` applies them. Keeping the pair as numbers, rather
than shifting the samples, means that a long path never translates a femtosecond pulse
out of its window. Each run records its frame integral, so any saved plane's reference
is rebuilt from the file alone
([provenance](../results/provenance.md#the-metadata-schema)).

## Reading a plane back

{py:func}`~solprop.processing.planes.field_plane` reads one saved plane; by default the last.
A position must name a stored plane: a nearby plane that was not saved is refused,
never substituted.

```python
from solprop.driver import Simulation
from solprop.processing import field_plane

simulation = Simulation.from_capillary(
    100e-6,
    1e-3,
    "Ar",
    1.0,
    wavelength=800e-9,
    wavelength_limits=(400e-9, 1.6e-6),
    trange=200e-15,
    fwhm=20e-15,
    energy=20e-6,
    modes=2,
    n_save=3,
    noise=None,
)
run = simulation.run(progress="none")
plane = field_plane(run)  # the exit plane
middle = field_plane(run, z=0.5e-3)  # a stored plane by position
print(plane, plane.reference.delay, plane.energy())
```

A general modal file records the identities of its E/H reference and not the
reference's arrays, so its physical fields (`plane.nodal`) and a dense basis Gram are
read with the simulation that ran it, `field_plane(run, source=simulation)`; the
identities are checked first, as {py:mod}`solprop.processing.modal` checks them. A
spatial plane's measure is rebuilt from the file's plane measure; with `source=` it
also carries the medium. A hybrid planar run's planes are refused by name, and so are
the planes of a run with the modified noise model (`noise="modified"`): its saved field
leaves the one-photon background to an auxiliary noise phase, which is not reconstructed
into a plane, so the stored samples alone would drop it in the next stage. A source run
meant for coupling uses the default `noise="input"`, whose background travels in the
saved field, or `noise=None`.

A file records no basis identity either: a plane's basis is derived when it is read
({py:meth}`~solprop.coupling.plane.PlaneBasis.of_run`, which a receiving simulation's
port uses too), so a run that is never coupled computes none. A spatial plane's is its
transverse grid, read from the file, and a general modal plane's the reference identities
the file records. An ordinary mode set's is its value at the plane, which needs the
modes: those of the `source=` simulation, or of the simulation the file's recorded recipe
rebuilds, for a run built from a recipe. That simulation is built only when the identity
is first read, which only coupling does, so reading planes for their fields builds
nothing. A plane of a run from a script read without `source=`, like `plane` above, has
no basis identity (`plane.basis.identity` is `None`); it can still be moved and saved,
but `same_basis` refuses to copy it, since there is nothing to check the port's basis
against.

## Moving a plane between grids

{py:func}`~solprop.coupling.remap.regrid` puts a plane on another temporal grid -- a longer
or finer window, a field grid instead of an envelope one, another carrier -- or into
another reference. Copying raw DFT amplitudes between grids of different size or
spacing is not this operation. The plane's analytic signal is its finite record, zero
outside its window, and each target bin receives its finite-time Fourier sum

$$
s'_m = \frac{\Delta t}{\Delta t'\,q'_m}\,e^{i\Delta\phi}
       \sum_j a_j\,e^{i\omega'_m (t_j + \Delta)},
$$

with $q = 2$ on interior bins of a field grid and 1 otherwise, and $\Delta$,
$\Delta\phi$ the change of reference, so that the absolute spectrum is unchanged. The
direct sum is the implementation; complex spectral zeros and separated bands need no
special case, since no phase is unwrapped and nothing is interpolated.

Three things are kept apart: the sign convention (a plane's samples are already in the
optics convention), the raw DFT's time origin (the window centre) and its amplitude
scaling. With $s_k$ a plane's stored spectrum, its normalised analytic spectral density
is $f_k = (\Delta t/\sqrt{2\pi})\,q_k s_k$, so that
$\Delta\omega\sum_k f_k^\dagger Q_k f_k$ is the energy in the native metric $Q$ ($q_k$
is 1 at a field grid's zero-frequency and Nyquist bins as on every envelope bin), and
copying $f$ between identical physical frequencies is the operation that raw DFT
amplitudes do not give. The analytic signal is
$a_j = N^{-1}\sum_k q_k s_k e^{-i\omega_k t_j}$ at the source's own time samples. The sum
is evaluated only on target bins inside the source lattice's own span: beyond it a sum of
samples spaced $\Delta t$ repeats with period $2\pi/\Delta t$ and returns aliases of the
record, not light. It is evaluated in bounded chunks of target bins, and its one
acceleration is the identical lattice in an unchanged reference, where the map is the
identity: the samples inside the target's band are copied and those outside it zeroed,
as the sum leaves them (checked against the direct sum by the tests). The band is not
part of the lattice, so two grids with the same `dt` and window but different
wavelength limits share a lattice and still differ in what they can hold.

```python
from solprop.coupling import regrid
from solprop.grid import FieldGrid

wider = FieldGrid.from_limits(1e-3, 800e-9, (300e-9, 2e-6), 400e-15)
moved, report = regrid(plane, wider)
print(report.method, report.band_loss, report.window_loss)
print(moved.energy() / plane.energy())  # no renormalisation, and none needed here
```

What cannot be represented is refused, and what is removed is reported. Light outside
the target's active band is removed only with `crop_band=True`, light outside its time
window only with `truncate=True`, each with its share in the
{py:class}`~solprop.coupling.remap.RegridReport`. A record whose edges carry light, or whose
exterior is unknown, is not extended into a larger window unless `truncate=True`
declares it zero outside. Nothing is ever renormalised: a conversion does not recover
clipped, aliased or absorbed light. `delay=` and `phase=` change the reference: a later
delay moves the record earlier in its window, with the absolute field unchanged.

## A radial plane on a Cartesian grid

A radial run is far cheaper than a Cartesian one, but some stages have no radial form: a
crystal, a tilted element, a beam off the axis. White light made in a plate on a radial
grid can still seed a crystal, because
{py:func}`~solprop.coupling.cartesian.to_cartesian` puts a radial plane on a
{py:class}`~solprop.grid.FreeGrid`. The two-dimensional transform of a round field depends
on $|\kappa|$ alone and is its Hankel transform, so each Cartesian column takes

$$
\tilde E(\boldsymbol\kappa)=2\pi\int_0^R E(\rho)\,J_0(|\boldsymbol\kappa|\rho)\,\rho\,d\rho
$$

with the radial grid's own nodes and weights. Nothing is interpolated or renormalised. The
temporal grid, the reference, the geometry and the medium stay, and a scalar plane stays
scalar, polarised along its x axis.

```python
from solprop.coupling import FieldPlane, PlaneGeometry, to_cartesian
from solprop.grid import EnvelopeGrid, FreeGrid, RadialGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

seed = FieldPlane.from_pulse(
    SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6), 100e-6),
    EnvelopeGrid.from_limits(1.0, 800e-9, (600e-9, 1.2e-6), 200e-15),
    PlaneGeometry(0.0),
    space=RadialGrid(600e-6, 96),
    medium=SpatialMedium(),
)
square, report = to_cartesian(seed, FreeGrid(400e-6, 32, 400e-6, 32))
print(square.kind, report.energy_out / report.energy_in)
print(report.window_loss, report.band_loss, report.source_edge)
```

Size the Cartesian grid by the light at this plane, not by the grid its run needed: the
half-width holds the beam, and the spacing is at most $\lambda/(2n\sin\theta)$ for the
steepest wave to keep, at the angle $\theta$ in a medium of index $n$. Collimate or image
the beam with `transport` on the radial plane first, and convert last. The
{py:class}`~solprop.coupling.cartesian.CartesianReport` gives the energy on both sides and
what the grid could not hold, in total and for each frequency: a weak wing of a broad
spectrum can lose most of its light within a small total. The same holds for the radial
grid itself. `report.edge_spectrum` is, for each frequency in `report.omega`, the share of
its own content near the end of the radial grid's band, and a colour with a large share is
not resolved even when the total, `source_edge`, passes. Look at the seed's own colours; a
frequency that holds only noise has a large share by nature.

A conversion is refused, with the cause named, for the first of these that fails:

- **The radial grid does not resolve the field.** More than $10^{-4}$ of the field, weighted
  by $n|E|^2$, lies above 0.9 of the radial grid's own band. No option lifts this, since no
  Cartesian grid repairs it: rerun the radial stage with more nodes. Light that a run made
  far beyond its band has already folded to smaller angles, where the test cannot tell it
  from light that belongs there, and a wave at the very end of the band vanishes at every
  node, so check a radial run by refining it.
- **The window.** More than `tolerance`, $10^{-4}$ by default, lies outside the requested
  half-widths. In a long, narrow window the light outside can fold onto a node from several
  periods, and the share is counted once for each.
- **The band.** More than `tolerance` of the energy is in waves steeper than the spacing
  holds. A larger `tolerance` leaves them out, as a sharp angular filter does, and reports
  them.
- **Grazing waves.** The flux of p-polarised light per $n|E|^2$ grows as $1/\cos\theta$, and
  the two grids' sums of it differ by more than `tolerance`. It takes a focus of about half a
  wavelength. Remove the steep and the evanescent light on the radial plane, with
  `FreeSpace(0.0, medium, band_limit=1.2)` (an angle in rad) in a window wide enough for the
  cut beam, or raise `tolerance`.
- **The norm.** $n|E|^2$, summed over each plane, changes by more than the losses allow, as
  for a field that fills the radial window up to its wall. Use more radial nodes or a wider
  radial window; if the norm falls, a finer Cartesian spacing can also be the remedy.

## Saving a plane to a file

{py:func}`~solprop.processing.plane_file.save_field_plane` writes a plane to a new HDF5
file, and {py:func}`~solprop.processing.plane_file.load_field_plane` reads it back, so one
run's exit plane can launch another later, without its results file:

```{code-block} python
from solprop.processing import load_field_plane, save_field_plane

save_field_plane(field_plane(output), "exit_plane.h5")
plane = load_field_plane("exit_plane.h5")  # couple(plane, port, model=...) as before
```

The samples, the grid and the metric's arrays come back to the last bit, with the basis
and its identity, the reference, the geometry with its held shift, the path certificate and
the provenance, so `couple` accepts or refuses the loaded plane as it would the original. An
existing file is not replaced. A file written before planes held a shift reads with none.

The file has its own schema version, 1, or 2 for a plane that holds a shift. This release
reads both (`solprop.processing.PLANE_FILE_SCHEMA` is the newest) and refuses any other by
name; releases that know of no held shift read 1 and refuse 2, so none of them loses the
shift.

A plane's live medium has no file form, so the file leaves it out. `couple` does not need
it, but `transport` does, and so does `regrid` to keep the metric on another temporal grid
(without it the metric there is `unknown`). Give it back when you load the plane:

```{code-block} python
plane = load_field_plane("exit_plane.h5", medium=SpatialMedium("Air", pressure=1.0))
focus, report = transport(plane, [ThinLens(0.1, model_error=1e-3), FreeSpace(0.1, plane.medium)])
```

A medium other than the plane's own is refused: it must give the stored metric wherever the
plane holds light. For the exit plane of a crystal run it is the medium behind the exit face
([the field outside the crystal](../free-space/crystals.md#the-field-outside-the-crystal)).
Radial, Cartesian and line planes go on from a file exactly as they do from the run.
Planar planes and runs with the modified noise model are refused as
`field_plane` refuses them. A recipe can't yet name a saved plane as its launch.

## Relaunching into the same basis

A receiving simulation describes its entrance with
{py:meth}`~solprop.driver.simulation.Simulation.input_port`: the route, the temporal lattice and
basis with their identities, the entrance plane and the frame accumulated there, the
native metric at the entrance, the reference index of its entrance medium and the
coupling models it admits. {py:func}`~solprop.coupling.coupler.couple` computes a launch
bound to that port under a declared {py:class}`~solprop.coupling.models.CouplingModel`.
The identity model, `same_basis`, launches a plane into a port of the **same** basis on
the same lattice, at an identically oriented plane in the same medium: the coefficients
are copied as they stand, and the plane's reference becomes the launched run's origin.
The launched run therefore continues the source's absolute time and carrier phase
without moving the pulse in its window.

```python
from solprop.coupling import CouplingModel, couple

second = Simulation.from_capillary(
    100e-6,
    1e-3,
    "Ar",
    1.0,
    wavelength=800e-9,
    wavelength_limits=(400e-9, 1.6e-6),
    trange=200e-15,
    fwhm=20e-15,
    energy=20e-6,
    modes=2,
    n_save=3,
    noise=None,
)
relaunch = couple(
    field_plane(run, source=simulation),  # the modes give the plane its basis
    second.input_port(),
    model=CouplingModel("same_basis"),
)
continued = second.with_input(relaunch.launch).run(progress="none")
print(field_plane(continued).reference.delay)  # the whole 2 mm path's
```

Two 1 mm capillaries relaunched this way reproduce one 2 mm capillary: the comparison
is an accuracy envelope, since the second run restarts its step controller, and the
tests hold it to the tolerance's level between the two CPU backends. The
basis of an ordinary mode set is its value at the plane -- each mode's class, label,
effective area and effective index on the active band -- so the exit of one capillary
and the entrance of an identical one of another length are the same basis, and a
different radius is not. It is evaluated when the plane is read, at the plane's own
position, so any saved plane has one, whether it was planned or saved at a natural step. A simulation can also continue from inside its own path:
`simulation.input_port(z)` is an interior entrance of a modal run.

`same_basis` also takes a declared invertible change of basis or gauge,
`CouplingModel("same_basis", basis_change=BasisChange(matrix, source, target))`, which
must carry the plane's metric onto the port's -- it relabels the same field -- and, for
a general modal plane read with its simulation, recovers the coordinates in a port of
the same guide with the flux pairing, $\mathbf a = F^{-1}\mathbf B$, refusing a field
that is not in the port's span.

{py:meth}`~solprop.driver.simulation.Simulation.with_input` refuses a launch computed for any other
port -- another basis, lattice, entrance, orientation or medium -- whatever the shapes of
the arrays. It records the coupling in `configuration["coupling"]` (the model, the port,
the inherited origin and the source plane's provenance, so a run launched from a plane
names its parent), and it draws no new noise: the launch carries the realised field of
its source, and a realisation is added only when one is given explicitly. The receiving
run keeps its ionisation tables and their ranges, as every derived run does.

## Coupling between different representations

A different guide, radius or medium is not a relaunch. Three quantities must then be
kept apart ([SEP 31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md), section 4.3): the
Hermitian E/H flux pairing $F$ of a modal basis, the Gram $G = S^\dagger MS$ of a scalar
least-squares fit in a common measure $M$, and a representation's native power metric
$Q$ -- the identity for ordinary true-power coefficients, a dense Gram for a declared
general basis, the exact axial Poynting flux, its axial field included, for a spatial
plane. They coincide only where a model establishes it, and the uncaptured energy is a
physical, nonnegative loss only in a common positive metric. The models are:

| model | what it admits | what it computes |
|---|---|---|
| `same_basis` | an identical basis, a declared basis change, a general modal plane into its own guide | the coordinates exactly; no budget |
| `scalar_paraxial` | a radial or Cartesian beam (Gaussian, analytic or sampled) into a capillary or a weakly guiding step-index fibre; a capillary's exit into another capillary of any radius and mode set; one weakly guiding step-index fibre into another | the fit $\mathbf a = G^{-1}S^\dagger M\mathbf f$ in $M_0 = Y_0\,dA/2$, $Y_0 = n_{\rm ref}\varepsilon_0c$, then $b = \sqrt{\operatorname{Re}n_{\rm eff}}\,a$ |
| `vector_paraxial` | a beam, or an ordinary guide's exit, into a general modal guide that carries its E/H at fixed nodes | $\mathbf a = F^{-1}\mathbf B$ with the incident E and the forward closure $\mathbf H_t = Y_0\hat z\times\mathbf E_t$ |

Every other pair is refused by name. The reference index $n_{\rm ref}$ is the port's:
the core gas of a capillary, the core of a fibre. The scalar profiles are the run's own:
a capillary's $HE_{1m}$ modes are $J_0(u_mr/a)$ inside the core and zero outside, and a
step-index fibre's $HE_{1m}$ modes are taken in the weak-guidance limit as $LP_{0m}$,
$J_0(Ur/a)$ inside and $J_0(U)K_0(Wr/a)/K_0(W)$ outside, frozen at the mode's declared
profile wavelength as the run's profile is
({py:class}`~solprop.coupling.models.ScalarModeBasis`). A family with angular structure
(TE, TM, EH, $HE_{nm}$ with $n \ne 1$) has no scalar profile, and its port admits
`same_basis` alone.

**Overlaps.** A spatial plane's columns are the Hankel or Fourier spectrum of its field,
so a profile's overlap is taken by Parseval in that same spectral quadrature, with the
profile's closed-form transform: the incident norm, the overlaps and the Gram all use one
measure, the orthogonal-residual identity
$\|f\|_M^2 = \mathbf a^\dagger G\mathbf a + \|f - S\mathbf a\|_M^2$ holds, and a
profile's kink at the core radius is never sampled. Two modal planes are overlapped on a
Gauss--Legendre rule broken at both core radii.

### The admission budget and the report

`model_error` is a required energy budget $\epsilon_m$ in (0, 1) for the two approximate
models: the relative energy discrepancy the approximation, its tails and its numerical
errors together may cause. It is not a coupling-efficiency floor -- a poorly captured
beam is physics -- and it is separate from numerical accuracy. A cone half-angle
follows from it, $1 - \cos\theta_* = \epsilon_m/8$, and each coupling is admitted against
these items, every one a relative energy discrepancy:

| item | what it bounds | limit |
|---|---|---|
| `angular` | $[(1 - \cos\theta_*)U_{\rm cone} + U_{\rm tail}]/U$ of the incident field, and of the worst unit field in the retained target subspace; the cone term is the cone rule's allocation, about $\epsilon_m/8$ of the cone share, not a measured defect | the total |
| `contrast` | the weak-guidance screen $\Delta = \max|n^2 - n_{\rm ref}^2|/(2n_{\rm ref}^2)$ of a solid guide; not applied to a capillary wall; a recorded pair envelope may replace it | $\epsilon_m/8$ |
| `target metric` | $G$ (or $F$) against the target's native $Q$, whitened | $\epsilon_m/8$ |
| `source metric` | the common measure $M_0$ against the source's native metric, bin by bin; for a spatial plane that is the net exact flux, in which s light at an angle $\theta$ weighs $\cos\theta$ and p light $1/\cos\theta$, so that the two cancel to leading order in a beam with equal shares of both, as a round one has, and not in any other | $\epsilon_m/8$ |
| `closure` | $2\delta + \delta^2$ of the H-closure's field error $\delta$ (vector model) | $\epsilon_m/8$ |
| `passivity` | the whitened certificate $C^\dagger Q_BC \preceq Q_A$: an apparent gain within the model's own defects is reported here, never rescaled or clipped; a larger one refuses | the total |
| `envelope` | the recorded provider-pair envelope's allowance -- for a capillary, the discrepancy evaluated for this field -- plus the incident share of any bins outside its range | the total |
| `numerical` | the source's content at its spectral edge, an analytic field's domain and resolution checks, the overlap quadrature (an amplitude error $\delta$ counted as $2\delta + \delta^2$) | the total |

The counted items must sum to at most $\epsilon_m$. The
{py:class}`~solprop.coupling.coupler.CouplingReport` carries the incident energy over the
whole plane in $M_0$, the launched energy in the target's native metric, the captured
and uncaptured energy where a common positive metric exists (`None`, with the reason,
for the vector model), every item with its scope -- this field, the whole map, or the
model -- the source plane's exterior, and the source's SEP 34 path certificate,
separately and with its scope. A zero field is a valid zero launch whose `efficiency` is
`None`. The recorded envelopes ({py:mod}`solprop.coupling.envelopes`) bound what the
approximate models omit, measured by the test suite against independent physics:

- *Capillary.* The scalar profile $J_0(u_mr/a)$ against Marcatili's leaky core field
  $J_0(u_m(1 - i\delta)r/a)$, $\delta = |\nu_n|c/(\omega a)$ with $\nu_n$ the wall
  term (Marcatili and Schmeltzer 1964). The discrepancy is the summed change of the
  power launched into each mode, $\sum_c\bigl||y_{L,c}|^2 - |y_{S,c}|^2\bigr|/P$, with
  $y = G^{-1}o$ each model's least-squares amplitudes and P the incident power: a
  beam's energy on its plane, a capillary exit's modal power. Mode m departs from its
  scalar profile by about $u_m\delta$, so the discrepancy depends on how the field
  fills the modes: a Gaussian beam that is mostly $HE_{11}$ sees little of it (about
  $5\times10^{-5}$ for a 0.5a waist into a 75 µm capillary at 800 nm), while a field
  with energy in the higher orders sees far more (several $10^{-2}$ at
  $\delta = 10^{-2}$, and $1$--$2\times10^{-2}$ at $\delta = 2.5\times10^{-3}$, for
  structured beams and capillary exits of a few modes with arbitrary complex
  amplitudes). No fixed bound covers both usefully, so this envelope is a
  {py:class}`~solprop.coupling.envelopes.FieldEnvelope`: `couple` evaluates the
  discrepancy for the field being coupled, at every bin, in closed form, and reports
  its energy-weighted value (scope `field`). A capillary exit is a finite sum of
  profiles and its discrepancy is exact -- zero into an identical capillary, which
  launches the same amplitudes under both models; a beam's leaky overlaps come from
  the Taylor series of the leaky profile in $\delta$, whose remainder is bounded. The
  test suite recomputes it by independent quadrature for centred, displaced, tilted
  and structured beams on Cartesian and radial planes and for capillary exits of
  random amplitudes. The range covers radial orders up to $HE_{1,24}$ (the highest
  order present, not the count; two polarisations of one mode are one profile),
  radius ratios 0.5--2 and $\delta \le 10^{-2}$. Why an envelope may be evaluated
  per field, and why it measures launched power, is
  [ADR-081](../../dev/decisions.md).
- *Step index.* The LP01 overlap against the full-vector flux overlap of the exact
  $HE_{11}$ fields: $3.0\times10^{-4}$ over contrasts to 0.01, V from 1.5 to 2.4 and
  radius ratios 0.7--1.43. V is checked at the profile wavelength and at every occupied
  bin, since it grows with frequency.
- *A beam into a step-index fibre.* The scalar LP01 overlap against the beam's
  full-vector coupling into the exact $HE_{11}$ pair: the flux pairing
  $\frac14\int(\mathbf E\times\mathbf h^* + \mathbf e^*\times\mathbf H)\cdot\hat z\,dA$
  with the beam's $\mathbf H$ and $E_z$ from its own plane-wave spectrum in the core
  index. The bound is not sampled over beams but maximised over every incident field
  inside the widest admitted cone (both captures are rank-two quadratic forms, so the
  largest eigenvalue of their difference bounds them all): $0.467\Delta$ at V 1.5,
  falling to $0.284\Delta$ at V 2.4 (conservative there, where the cone's edge truncates
  the widening $HE_{11}$ spectrum); at V 1.5 it is linear in $\Delta$ and independent of
  the core index and the wavelength.
  Gaussian beams of waist 0.5a--2.6a, displaced to 0.5a and tilted to half the
  acceptance angle reach $3.3\times10^{-3}$ at $\Delta = 0.01$ and V 1.5, a centred
  beam of waist 0.8a. The bound is $10^{-2}$ at contrast 0.01, scaled by the fibre's
  contrast (it is first order in $\Delta$): about $5\times10^{-3}$ for a 0.005 step.
  It holds for any beam shape, alignment and polarisation, for V from 1.5 to 2.4 (LP01
  alone); the angular item counts what lies outside the cone.

- *Vector model into a step-index guide.* The flux pairing with the incident field
  against an independent full-vector mode-matching solution of the planar entrance
  facet: the incident and reflected fields in the input medium, the fibre's forward
  guided and radiation fields, tangential $\mathbf E$ and $\mathbf H$ continuous,
  solved per azimuthal order in a large conducting cylinder on its own TE/TM basis.
  The exact amplitude differs from the model's by
  $-\tfrac14\langle\mathbf u_i, D(Y_0 + Y_f)^{-1}D\,\mathbf e_m\rangle$ with
  $D = Y_f - Y_0$ the difference of the fibre's and the medium's admittance operators,
  so the omission is second order in the index step; at weak guidance it is the local
  Fresnel estimate $-(n_{\rm cl} - n_{\rm co})^2/(8n_{\rm co})$ times the beam's
  cladding overlap with the mode, which the solution matches to a few per cent. Summed
  over an azimuthal order's guided modes the omission is a quadratic form of the
  incident field, so, as for the beam into a fibre, the bound is maximised over every
  field inside the widest admitted cone, of any shape and polarisation. At contrast
  0.05 it rises towards every cutoff, where a newborn mode's power moves into the
  cladding: the largest resolved value is $1.37\times10^{-3}$ (V = 3.905, just above
  the $HE_{12}$ cutoff), against $7.4\times10^{-4}$ at V = 1.5. A mode wholly in the
  cladding approaches the normal-incidence Fresnel ceiling $R(2-R)/(1-R) \approx
  \Delta^2/2 = 1.39\times10^{-3}$, R the core--cladding reflectance; the bound is
  twice that, $3.0\times10^{-3}$, which also covers the narrow bands just above the
  $HE_{1m}$ cutoffs that the reference cannot resolve. It bounds the energy launched
  into all guided modes together and is scaled by the squared weighted contrast over
  $0.05^2$: about $1.2\times10^{-4}$ at contrast 0.01. The beam is in the core's
  index: a beam in air meets a bulk step first (a separate planar interface), and the
  model refuses it through its source metric. The incident beam's own $\mathbf H$ closure is the
  angular item's, not the envelope's. A graded-index guide has no recorded envelope;
  its item has no value and is not counted.

A pair outside its envelope's range is refused, not extrapolated; bins of a covered pair
whose $\delta$, V or contrast leave the range carry an unbounded discrepancy, so their share of
the incident energy is added to the item in full.

**Tilted beams.** The cone above is the only limit on light at an angle, and the budget is a
share of the *incident* energy, so it says nothing of how much is coupled. A 48 µm beam into
the fundamental mode of a 75 µm capillary, under `model_error=0.01` ($\theta_*$ = 50 mrad),
is admitted at a tilt of 25 mrad with 0.29 of its budget used and couples
$4.6\times10^{-7}$ of its energy: the report's launched share is the only sign. At 45 mrad
the beam's own spread crosses the cone, and it is refused. Light all s or all p reaches the
`source metric`'s limit at the same angle $\theta_*$. `same_basis` is exact at any angle
and has no cone.

### A beam off the port's axis

A port acts about the plane's path axis, as [an element
does](#elements-act-about-the-path-axis). A Cartesian or line plane that holds a shift
(`plane.geometry.held`) is moved by it into the window before any model, once, so a
displaced beam couples alike whether the plane holds its displacement or shows it: the
amplitudes agree to rounding. A radial or modal plane that holds one is refused, since its
field cannot leave the axis.

The report prints the beam's offset from the port's axis, the centroid of its energy flux,
beside its rms radius (`report.offset` and `report.radius`, in metres; `None` for a radial or
modal plane). `couple` issues an {py:class}`~solprop.exceptions.OffAxisWarning` where the
beam's centroid lies more than a tenth of its rms radius off a guide's axis and the plane
holds a shift larger than that. It states the offset and the held shift, which may make the
offset or undo part of a displacement in the window. A displacement in the window alone may
be meant, and `same_basis` launches the beam where it is: neither warns. `Recentre()` before
the port brings the beam onto the axis in every case; a plate's `displacement="recentre"`
removes only the shift that the plate made.

The move is periodic on the grid, so it is refused where more than $10^{-4}$ of the field would
pass the window's edge and come back in at the other side, or would end in the window's outer
band or beyond, unless as much lay in that band before.

```python
import warnings

from solprop.coupling import CouplingModel, FieldPlane, PlaneGeometry, couple
from solprop.exceptions import OffAxisWarning
from solprop.grid import FreeGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

tube = Simulation.from_capillary(
    75e-6,
    1e-3,
    "Ar",
    1.0,
    wavelength=800e-9,
    wavelength_limits=(700e-9, 920e-9),
    trange=200e-15,
    fwhm=30e-15,
    energy=1e-6,
    modes=4,
    n_save=2,
    noise=None,
)
entrance = tube.input_port()
displaced = FieldPlane.from_pulse(  # a tilted plate moved this beam by 17 um
    SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6), 37.5e-6),
    entrance.grid,
    PlaneGeometry(0.0, held=(1.7e-5, 0.0)),
    space=FreeGrid(150e-6, 48, 150e-6, 48),
    medium=SpatialMedium("Ar", 1.0),
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", OffAxisWarning)  # the offset is known here
    off_axis = couple(
        displaced, entrance, model=CouplingModel("scalar_paraxial", model_error=0.05)
    )
print(off_axis.report.offset, off_axis.report.efficiency)  # 0.82; on the axis 0.999
```

### A Gaussian beam into a capillary

A beam is a field plane: {py:meth}`~solprop.coupling.plane.FieldPlane.from_pulse` builds
one from the package's {py:class}`~solprop.pulses.SpatialPulse`, and
{py:meth}`~solprop.coupling.plane.FieldPlane.from_analytic` samples any analytic field,
a callable of the node positions and the absolute angular frequency returning the
optics-convention spectrum $\tilde E(\mathbf r,\omega)$ in V s/m, with a declared
support and exterior; it records how the plane's energy changes when the window is
doubled and when the spacing is halved, and a coupling counts both as numerical error.

```python
import numpy as np

from solprop.grid import RadialGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.coupling import FieldPlane, PlaneGeometry

capillary = Simulation.from_capillary(
    75e-6,
    1e-3,
    "Ar",
    1.0,
    wavelength=800e-9,
    wavelength_limits=(400e-9, 1.6e-6),
    trange=200e-15,
    fwhm=20e-15,
    energy=20e-6,
    modes=4,
    n_save=3,
    noise=None,
)
port = capillary.input_port()
beam = SpatialPulse(
    GaussianPulse(wavelength=800e-9, fwhm=20e-15, energy=10e-6), 37.5e-6
)
incident = FieldPlane.from_pulse(
    beam,
    port.grid,
    PlaneGeometry(0.0),
    space=RadialGrid(400e-6, 256),
    medium=SpatialMedium("Ar", 1.0),
)
coupled = couple(
    incident, port, model=CouplingModel("scalar_paraxial", model_error=0.05)
)
print(coupled.report)  # incident, launched, uncaptured, the budget
entered = capillary.with_input(coupled.launch)
```

At $w/a = 0.5$ the fundamental takes about 0.906 of the incident energy and the next
radial mode 0.092. The launch carries what the modes capture: nothing is rescaled to
the requested energy. A displaced, tilted or curved beam is a Cartesian plane
(`space=FreeGrid(...)`); a radial plane cannot carry them. The
[capillary coupling tutorial](../../auto_tutorials/free_space/plot_08_radial_capillary_coupling.rst)
couples the entrance field of a beam focused through 20 mm of argon, with and without
the Kerr effect, and follows both launches through a capillary.

### A change of capillary radius

A modal plane read with its simulation, `field_plane(run, source=simulation)`, carries
the run's scalar profiles; its coefficients are coupled into another capillary's port
by direct overlap, without a transverse grid:

```python
exit_plane = field_plane(run, source=simulation)  # 100 um, two modes
wider = Simulation.from_capillary(
    120e-6,
    1e-3,
    "Ar",
    1.0,
    wavelength=800e-9,
    wavelength_limits=(400e-9, 1.6e-6),
    trange=200e-15,
    fwhm=20e-15,
    energy=20e-6,
    modes=4,
    n_save=3,
    noise=None,
)
into_wider = couple(
    exit_plane,
    wider.input_port(),
    model=CouplingModel("scalar_paraxial", model_error=0.05),
)
print(into_wider.report.efficiency)
```

The same result comes from synthesising the exit field and projecting it:
{py:class}`~solprop.coupling.outcouple.Outcouple` writes the modal field onto a radial or
Cartesian grid under an explicitly declared forward interface model. The one model is
`"matched"`, an exit into a medium of the core's own index where the transverse field is
continuous; a change of index is a separate planar interface, applied once, never an
implied Fresnel factor.

```python
from solprop.coupling import Outcouple

synthesised = Outcouple(RadialGrid(600e-6, 512)).apply(exit_plane)
through = couple(
    synthesised.plane,
    wider.input_port(),
    model=CouplingModel("scalar_paraxial", model_error=0.05),
)
difference = np.abs(through.launch.samples - into_wider.launch.samples)
print(np.max(difference) / np.max(np.abs(into_wider.launch.samples)))
```

The tests hold the two routes together to the synthesis window's numerical error.

### A solid fibre overlap

A step-index fibre's mode-averaged run carries its waveguide's profile, taken in the
weak-guidance limit; two fibres of one material pair and different radii are coupled by
the same direct overlap. The pair is admitted within the recorded envelope's range;
the contrast screen applies too, and the envelope stands in for it at a budget whose
eighth is below the contrast. Small cores are not very paraxial: the LP01 field of a
2 µm core spreads over a tenth of a radian, so such a pair needs a budget of about 0.1.
A beam enters a fibre the same way, as a radial or Cartesian plane sampled in the
core index (a plane in another medium is a change of medium, which the source-metric
item refuses: a bulk entrance face is a separate planar interface), within its own
envelope above.

```python
from solprop.modes import StepIndexMode


def fibre(radius):
    mode = StepIndexMode(
        radius, core=1.45, cladding=1.45 * np.sqrt(0.99), profile_wavelength=1064e-9
    )
    return Simulation.from_gnlse(
        None,
        1e-3,
        fibre=mode,
        n2=2.6e-20,
        wavelength=1064e-9,
        wavelength_limits=(900e-9, 1300e-9),
        trange=400e-15,
        fwhm=100e-15,
        energy=1e-12,
        n_save=2,
        noise=None,  # a 1 pJ splice: the lesson is the coupling, not the noise
    )


source_fibre, target_fibre = fibre(2.18e-6), fibre(2.57e-6)
fibre_run = source_fibre.run(progress="none")
spliced = couple(
    field_plane(fibre_run, source=source_fibre),
    target_fibre.input_port(),
    # The splice's defects sum to about 0.15, mostly the angular content of the two
    # cores across the band; the budget has to cover them.
    model=CouplingModel("scalar_paraxial", model_error=0.2),
)
print(spliced.report.efficiency)

fibre_port = target_fibre.input_port()
fibre_beam = FieldPlane.from_pulse(
    SpatialPulse(GaussianPulse(wavelength=1064e-9, fwhm=100e-15, energy=1e-12), 3e-6),
    fibre_port.grid,
    PlaneGeometry(0.0),
    space=RadialGrid(100e-6, 256),
    index=np.asarray(fibre_port.reference_index),
)
launched = couple(
    fibre_beam, fibre_port, model=CouplingModel("scalar_paraxial", model_error=0.1)
)
print(launched.report.efficiency)  # about 0.992: a 3 um waist nearly matches LP01
```

### A beam into a general modal guide

The vector model couples into a guide that solves its own E/H. Its entry point is
`Simulation.from_waveguide(provider=..., incident=SpatialPulse(...),
coupling=CouplingModel("vector_paraxial", model_error=...))`, which couples the beam
through `couple` and records the report as `configuration["launch"]`
([general modal propagation](../waveguides/general-modal.md)). A strongly guiding core
fails the contrast screen and is refused; the closure is qualified against the
provider's own H, and for a step-index guide the facet reflection the model omits is
counted through its recorded envelope (above).

## Transporting a plane between planes

{py:func}`~solprop.coupling.transport` carries a radial, Cartesian or line field
plane through an ordered sequence of linear optical elements and returns the plane at
the last element's output together with a
{py:class}`~solprop.coupling.transport.TransportReport`. A modal plane holds guide
coefficients, not a field on a transverse grid, and is refused: its exit field is
synthesised first by `Outcouple`. The plane needs its medium, so a saved plane is read
with `field_plane(run, source=simulation)`. The exit plane of a crystal run has its medium
already ([the field outside the crystal](../free-space/crystals.md#the-field-outside-the-crystal)).

| element | what it does |
|---|---|
| {py:class}`~solprop.coupling.elements.FreeSpace` | homogeneous propagation $e^{ik_zL}$ with the exact $k_z=\sqrt{(\omega n/c)^2-\kappa^2}$, on the plane's own grid or onto another output plane |
| {py:class}`~solprop.coupling.elements.ThinLens` | the paraxial phase screen $e^{-ik(\omega)r^2/2f(\omega)}$, with a constant or chromatic focal length; `axis="x"` is the cylindrical lens $e^{-ik(\omega)x^2/2f(\omega)}$, which focuses along x, and `axis="y"` the one along y |
| {py:class}`~solprop.coupling.elements.Aperture` | the edge profile $W$ of {py:func}`~solprop.spatial.aperture_profile` on a circle, or on the [other outlines](../results/statistics.md#aperture-shapes) of the in-run aperture statistics on a Cartesian plane, with their weighting; or a slit, `shape="slit", extent=D_x` |
| {py:class}`~solprop.coupling.elements.TransmissionMask` | a complex field transmission $T(x, y, \omega)$, as a function or as samples |
| {py:class}`~solprop.coupling.elements.Alignment` | a lateral displacement and a tilt of a Cartesian or line field |
| {py:class}`~solprop.coupling.off_axis.Recentre` | an ideal realignment: the beam moved onto the path axis |
| {py:class}`~solprop.coupling.elements.Attenuator` | a neutral loss: a power fraction $T(\omega)$, a number or a function, applied as $\sqrt T$ |
| {py:class}`~solprop.coupling.elements.PolarisationTransform` | a uniform Jones matrix in the plane's local axes |
| {py:class}`~solprop.coupling.elements.Mirror` | spectral p/s reflection and the change of frame |
| {py:class}`~solprop.coupling.elements.PlanarInterface` | the interface between two isotropic media: the normal-incidence coefficient, or `model="fresnel"` and `"reflectionless"` for each plane wave at its own angle |
| {py:class}`~solprop.coupling.plate.LinearPlate` | [a plate](#a-linear-plate) of a crystal or a glass, tilted or not: a waveplate, a compensator, a window |
| {py:class}`~solprop.coupling.elements.SpectralTransfer` | any {py:mod}`solprop.optics` transfer function, or a compressor's response, acting on every sample |

**Order.** The elements are applied exactly in the order given. An
{py:class}`~solprop.optics.Chain` or any other known transfer function may stand in the
sequence directly: it is one frequency-only block, its factors commute among
themselves, and it is never moved past focusing, clipping, propagation or a Jones map.
Every element reports its input and output energies in joules (the exact axial Poynting
flux, [medium flux](../free-space/flux.md#a-field-planes-energy-includes-the-axial-field)), the per-frequency spectra of both,
the declared loss, the light it removes or that misses its output plane, and the signed
approximation error that closes its ledger. Its diagnostics give the same two energies without the axial field
component, `component_energy_in` and `component_energy_out`, the reading of
`plane.component_energy()`. The report of the sequence chains them: each element's input
energy is the previous one's output, losses add in joules, and broadband efficiencies are
never multiplied. A source plane's path certificate is carried as its own item,
`report.source_certificate`, because it bounds the producing run, not the transport.

**The plane's record follows the field.** Each `FreeSpace` removes a frame term from the
whole field so that the pulse stays in its window, and adds it to the plane's
reference, so `plane.absolute()` stays exact over any distance. Pass the source
simulation's frame, `transport(plane, elements, frame=simulation.frame)`, and a gap
removes the same affine term $R L$ the run would have removed: the transported plane
then has the same stored spectrum and reference as continuing the run. Without a frame a
gap removes only the group delay $\beta_1(\omega_0)L$ of its medium, and the report says
so. A spectral element that drops its own constant phase or group delay (a grating or
prism pair, a chirped mirror's data) leaves that term of the reference uncalibrated. An
interface changes the plane's medium, a mirror turns its axes and images its held shift, and
the power metric is
resolved again in the output medium and grid. Every operation is appended to
`plane.provenance.history`. `geometry=` declares the output plane in the receiving
system's coordinates; its axes must be the ones the field arrives with, and the shift the
beam holds is kept with it.

**Free space and its output plane.** Without `output=`, the field stays on its grid,
propagated exactly in its periodic (Cartesian) or reflecting (radial) representation.
A column at angle θ moves its rays by $L\tan\theta$; content whose rays would leave the
window wraps back, which is the same as sampling the propagator's phase below its
Nyquist rate, and is refused beyond `sampling_tolerance`. `beyond_window="remove"`
declares the removal of that angular band instead, and the removed energy is reported.
Significant nonpropagating content is refused too, and any at all over a negative
distance, along which it would grow; or it is removed explicitly with `band_limit=`. A wave
within $10^{-6}$ of grazing in $\cos\theta$ is not counted there: its $k_z$ is zero to
rounding, so it neither grows nor decays. The ray test does count it, since it leaves any
window. The ray test does not see a field that has already spread into the window's outer
band (the declared collar, or the outer tenth of each half-width), where the
representation wraps or reflects it; a propagated field whose share there exceeds
`edge_tolerance` (default $10^{-4}$) is refused too, and the refusal suggests a larger
window, `beyond_window="remove"` when the removal is not yet declared, or a Fresnel
output plane. The share is reported as `edge_share` either way. An output plane of
another radius or sampling is the caller's explicit choice of method; nothing switches
between them automatically:

- `output_method="angular"` sums the propagated spectrum at the output nodes. It is
  exact and nonparaxial but lives inside the source window: a field that reaches the
  source window's edge is refused, and the refusal suggests the Fresnel route. The output's
  spacing must hold the light's angles, $\Delta x<\lambda/(2\sin\theta)$. Above $10^{-4}$
  of the energy in steeper waves it warns.
- `output_method="fresnel"` evaluates the paraxial Fresnel integral of the source
  samples at the output nodes. It reaches any observation window, including the far
  field; it reports its paraxial phase bound $k(\rho_{\max}+r_{\rm occ})^4/8L^3$ and
  refuses a kernel that would alias on the source nodes. It does not refuse a large bound:
  read `fresnel_phase_bound`, in rad. The result is paraxial in angle and in delay. Light at
  an angle θ lands at $L\sin\theta$ instead of $L\tan\theta$, and arrives
  $3L\theta^4/8c$ early. At 0.1 rad over 20 mm that is 10 µm and 2.5 fs, and at 0.05 rad
  1.3 µm and 0.16 fs. The output can miss the beam. The light that falls outside its edges is
  counted in `removed`, with its share of the energy that arrives as `output_missed_share`.
  The share comes from the source field and the kernel, not from the output's nodes, so a
  coarse screen's own error stays in the approximation error. Above 1 % an
  {py:class}`~solprop.exceptions.OutputWindowWarning` says where the light is centred and
  how wide it is, so that the output can be widened to hold it.

Both build their kernels in blocks; no transverse-by-transverse-by-frequency array is
formed.

**Light that leaves the time window.** One delay is removed from the whole field, but
light at an angle θ arrives later than light along the axis, by about $L\theta^2/2c$, and
its arrival is read modulo the time window. A beam at 0.05 rad is 417 fs late after 0.1 m.
Every gap reports `delay_wrap_share`, the share of the energy that it moves out of the time
window. Each column's own temporal profile, as it lies in the window at the gap's input, is
moved and dispersed by its delay $L\,dk_z/d\omega$, at fixed transverse wave number, less the
delay removed, and what falls outside is counted; the Fresnel output takes the delay of its
own kernel. Above $10^{-6}$ the gap issues a
{py:class}`~solprop.exceptions.WindowDelayWarning`. The remedy is a longer time window or, if
all the light is late together, a `frame_delay=` at its arrival, about
$\beta_1L(1+\theta^2/2)$. That delay moves the window with the light, and the plane's
`reference.delay` records it.
The share counts the pulse's duration, its chirp and its place in the window, so each gap of
a chain is judged on the light as it arrives there. It does not count light that had already
wrapped before the gap, which is taken where the window shows it, nor the ringing in time of
an angular band that `band_limit` or `beyond_window="remove"` cuts. A `LinearPlate` makes
the same count for the delays of its two modes. Other elements, a `SpectralTransfer` among
them, are not checked.

A `frame_delay=` far from the pulse's own delay moves the whole pulse out and warns too. So does
`transport(..., frame=...)` with a `Frame` whose `beta1` is fixed at another value. A frame for
another wavelength takes the gap medium's group delay there, which matters over long or
dispersive gaps. The spectrum stays exact, bin by bin. Where only the phase $kL$ is wanted, leave `frame_delay`
out, so that the arrival delay is removed, and read `plane.absolute()`, which restores it.

**The thin-screen certificate.** A lens, an aperture, a mask and a tilt are local
electric-field screens at each frequency. A screen is exact in the local reference
measure $U_0$, which weighs the transverse field of every plane wave by
$\operatorname{Re} n\,\varepsilon_0 c$. The energy $U$, the exact axial flux, weighs an s
wave at an angle $\theta$ by $\cos\theta$ of that and a p wave by $1/\cos\theta$. The
defect

$$
d(E)=\sum\left[(1-\cos\theta)\,U_{0,s}+\left(\frac1{\cos\theta}-1\right)U_{0,p}\right],
$$

summed over the plane waves and with an evanescent wave's whole content, bounds
$|U_0-U|$, and the screen is admitted only when
$[d(E_{\rm in})+d(E_{\rm out})]/U(E_{\rm in})$, plus the transform's round-trip and edge
error, is at most the required `model_error` $\epsilon_m$ (SEP 62 §4.2). The two terms are
added although the flux changes in opposite directions: in a round beam their difference
nearly vanishes, which says nothing of how steep the beam is. Light sent close to grazing
counts for much more when it is p-polarised, since its flux grows without limit: a phase
grating that puts $2\times10^{-4}$ of a beam at $\cos\theta=0.05$ has a defect of
$1.9\times10^{-4}$ for s light and $3.9\times10^{-3}$ for p. In an absorbing medium the two
weights are those of its complex $k_z$. The certificate,
`report.elements[i].certificate`, applies to that one field. A screen whose phase changes
by π or more between neighbouring nodes where the field is, or one with gain, is
refused. The change is judged along x and along y by the spacing of each, so a cylindrical
lens needs fine nodes only along the axis it focuses, and the refusal names the axis.
An aperture's `weighting` has the meaning it has for the in-run aperture
statistics: `"amplitude"` (the default) applies $W$ to the field, so the power goes as
$W^2$; `"quadrature"` takes $W$ as a power weight and applies $\sqrt W$. The
intensity-defined aperture of SEP 31 is the `"quadrature"` case; a hard aperture is the
same either way.

A **slit**, `Aperture(0.0, model_error=..., shape="slit", extent=D_x)`, has the full width
$D_x$ in x and no edge in y. A hard slit keeps whole nodes, so it passes the light of its
realised width, the nodes kept times the spacing: on a 10 µm grid a 15 µm slit keeps one
node and passes what a 10 µm slit would. The report gives `realised_width`, and a
{py:class}`~solprop.exceptions.SlitWidthWarning` says where it is more than 5 % off the
width asked for. The slit is half-open, $X-D_x/2\le x<X+D_x/2$, so a width of a whole
number of spacings keeps that number of nodes wherever its centre $X$ is. Refine the grid,
or use a soft edge about one grid spacing wide on a slit at least two spacings wide. A soft
slit that is narrower, or has a much sharper edge, is not resolved; the same warning says so
where its nodes pass more than 5 % more or less light than its profile. A slit that keeps no
node is refused.

**Mirrors and Jones frames.** A mirror takes its incoming and outgoing propagation
directions and an s axis perpendicular to both (at normal incidence the s axis
resolves the degeneracy). Each beam has the right-handed frame
$(\hat p, \hat s, \hat k)$ with $\hat p = \hat s\times\hat k$; the field leaves as
$(r_pE_p, r_sE_s)$ with no conjugation, and the outgoing plane's axes keep the p/s
components of the incoming ones, so the reflection appears as a mirror image of the
transverse pattern along p. In this convention a perfect conductor has $r_p=+1$,
$r_s=-1$ at any incidence; coefficients calibrated in another convention are converted
first. Two reflections restore the field and its frame.

A `Mirror` or a `PolarisationTransform` holds one Jones matrix for the whole beam, and a
wave at an angle $\theta$ to the axis has a transverse field that weighs differently in s
and in p. On a Cartesian or line plane the matrix $J$ therefore acts on amplitudes whose
squares are the flux:

$$
\mathbf E_\perp(\mathbf q_{\rm out})=S(\mathbf q_{\rm out})^{-1}JS(\mathbf q_{\rm in})\,
\mathbf E_\perp(\mathbf q_{\rm in}),\qquad
S=\frac{\hat{\mathbf q}\hat{\mathbf q}^T}{\sqrt{\cos\theta}}
+\sqrt{\cos\theta}\,\hat{\mathbf s}\hat{\mathbf s}^T
$$

in a lossless medium, with $\hat{\mathbf q}$ and $\hat{\mathbf s}$ along and across the
wave's transverse wave vector $\mathbf q$, which a mirror reverses along p. A passive
matrix then never raises the energy of any wave, and a unitary one keeps it: a half-wave
plate that turns s light at 30° into p light would otherwise gain a third. The element is
the ideal one, which treats each wave as it treats the central one; it is not a model of a
real plate or coating at that wave's own angle. It differs from $J$ on $(E_x,E_y)$ at second
order in the angle, and a multiple of the identity in a `PolarisationTransform` not at all.
A perfect conductor acts exactly as $J$ alone does, except in the last (Nyquist) column of
an axis it reverses, whose reflected direction is not on the grid; that column keeps its
energy. A radial plane takes $J$ as it is, and so do evanescent waves, which carry no flux
(in an absorbing medium, the waves with $\operatorname{Re}k_z^2\le0$, whose small flux the
package does not count). A wave within $10^{-6}$ of grazing in $\cos\theta$ counts as
evanescent, in the energies and the certificate too.

A plane of one component, polarised along x, stays so when the element makes no y field of
an x one: a retarder or a polariser along the axes, or a mirror. Its field is multiplied by
the one coefficient, $J_{xx}$, $r_p$ or $r_s$, which never raises the energy of any wave,
and the plane still launches a one-component run. The map above would add a y field of the
second order in the angle, because a wave off the grid's axes holds s and p at once; the x
field differs from that map's by $6\times10^{-7}$ at a 5 µm waist and $10^{-9}$ at 25 µm, at
800 nm. For the full map give the plane two components, `jones=(1, 0)` in its
`SpatialPulse`.

**The interface between two media.** {py:class}`~solprop.coupling.elements.PlanarInterface`
takes the plane from one isotropic medium into another, both homogeneous. Each plane wave keeps its frequency
and its transverse wave vector $\mathbf q$, so it refracts by Snell's law; the `model` says
what its amplitude does (SEP 62 §4.3 and §4.4).

- `"normal"`, the default, applies $t_E=2n_1/(n_1+n_2)$ per frequency to every wave, with
  the power transmission $T=(n_2/n_1)|t_E|^2$ and the reflected $R=|r_E|^2$ reported as
  loss; $R+T=1$. An oblique wave's departure from $T$ is reported as approximation error.
- `"fresnel"` applies to each wave its own coefficients, with $\theta_1$ and $\theta_2$ its
  angles in the two media:

  $$
  t_s=\frac{2n_1\cos\theta_1}{n_1\cos\theta_1+n_2\cos\theta_2},\qquad
  t_p=\frac{2n_1\cos\theta_1}{n_2\cos\theta_1+n_1\cos\theta_2}.
  $$

  This is exact. The reflected energy is the loss, total reflection included.
- `"reflectionless"` refracts each wave and keeps its flux, as an ideal coating would. It
  reflects only what is beyond the critical angle.

What a p-polarised beam of 30 µm waist keeps of its energy from glass ($n=1.5$) into air, by
its angle in the glass:

| `model` | 0° | 5° | 10° | 20° | 33.7° | use it for |
|---|---|---|---|---|---|---|
| `"normal"` | 0.960 | 0.965 | 0.979, warns | refused | refused | light close to the axis, and any radial plane |
| `"fresnel"` | 0.960 | 0.961 | 0.964 | 0.976 | 1.000 | a bare surface, at any angle |
| `"reflectionless"` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | a surface with a good antireflection coating |

33.7° is Brewster's angle. Steep light makes the default wrong, and in the end it would give
out more energy than came in: 1.051 times as much at 20°, and 1.441 times at 33.7°. Such a
plane is refused. For a bare surface `"fresnel"` is never the worse choice on a line or
Cartesian plane; the default is there because a radial plane needs it, and because earlier
results stay as they were. The report estimates the error as `oblique_departure`, a share of the
input: how far the energy of each plane wave's s and p part departs from $1-R$, added in
magnitude, since in a round beam the two cancel in the energy but not in the field. Where
the warning begins, the estimate is within about 25 % of the true error between glass and
air, and within about a factor of 2 at a high contrast of index. Above 1 % an
{py:class}`~solprop.exceptions.ObliqueInterfaceWarning` names `model="fresnel"`. For a p beam
from glass into air that begins near 7° in the glass. Where the plane would also leave with
more energy than it brought, a `CouplingError` takes the warning's place, with the ratio of the
two energies: from glass into air beyond about 14° for p light, and into glass at steep angles
for s light. Light whose energy falls, s light into air or a mixture of s and p, is only warned
of, and its error can be as large. A gain with an estimated error below 1 %, as of p light from a
gas into vacuum, is admitted.

The remedy is `model="fresnel"`, or `"reflectionless"` for a coated surface. A radial plane takes
neither, so build the plane on a `FreeGrid` for them. The default gives energy to light that is
evanescent in the first medium too, and where most of the estimate comes from such light, the
warning or the refusal says so and names how to remove it:
`FreeSpace(0.0, first, band_limit=1.57)`. If that gap refuses light in the window's outer
band, give it `edge_tolerance=1.0`: a gap of no length moves no light there.

The two oblique models need a Cartesian or line plane: a radial one cannot hold the
difference between s and p, and keeps the default. On a Cartesian plane a one-component beam
gains its second component, because a wave off the grid's axes holds s and p at once; a run
that continues the plane must then have two components too, with `jones=(1, 0)` in its own
beam. Their reports give

- `totally_reflected`, the energy in waves beyond the critical angle, part of the loss;
- `grazing_share`, the share of the transmitted energy within 5.7° of grazing
  ($\cos\theta_2<0.1$). The reflectionless model is refused above $10^{-4}$, since a real
  surface reflects most of that light, unless it is below $10^{-12}$ of the input;
- `evanescent_share`, the share of the input, by $|\mathbf E_\perp|^2$, in waves that are
  evanescent in the first medium. They carry no energy but could tunnel into a denser second
  medium, which no model here describes: above the rounding of the transforms they are
  refused, and `FreeSpace(0.0, first, band_limit=1.57)` removes them; below it they are set
  to zero.

The coefficients use the real index. A medium may absorb where there is no light, as a real
glass does at the ends of its range; it is refused where
$x/|\cos^2\theta|$, with $x=|\operatorname{Im}n|/\operatorname{Re}n$, averaged over the incident
energy exceeds $10^{-4}$. One wave counts at most $8\sqrt{x}$, about what absorption changes at
the critical angle, and at most 1. Totally reflected light counts, so a metal is refused at
any angle. This average is an estimate of what the neglected absorption would change, not a
bound. For most light it is far too high. It can be too low by a factor of about 4, for steep
p-polarised light that is totally reflected, and by up to 20 at the critical angle between
nearly equal media. An admitted plane can therefore be wrong by a few $10^{-4}$ of its energy.
For a beam centred on the critical angle the grid can also decide: near the limit, a line of
one width is admitted and one slightly wider is not. The output plane is in the second medium, so applying the same factor twice -- in
an element and again in a launch -- is refused.

```python
import math

from solprop.coupling import FieldPlane, PlanarInterface, PlaneGeometry, transport
from solprop.grid import EnvelopeGrid, LineGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

glass, air = SpatialMedium(1.5), SpatialMedium()
grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 600e-15)
pulse = GaussianPulse(wavelength=800e-9, fwhm=100e-15, energy=1e-3)
beam = SpatialPulse(
    pulse, 30e-6, tilt=(math.radians(20), 0.0)
)  # the angle in the glass
plane = FieldPlane.from_pulse(
    beam, grid, PlaneGeometry(0.0), space=LineGrid(120e-6, 1200), medium=glass
)
for model in ("fresnel", "reflectionless"):  # the default, "normal", refuses this beam
    outside, _ = transport(plane, [PlanarInterface(glass, air, model=model)])
    print(f"{model}: {outside.energy() / plane.energy():.3f}")
```

**Spectral optics.** {py:class}`~solprop.coupling.elements.SpectralTransfer` adapts
`Material`, `ChirpedMirror`, `GratingPair`, `PrismPair`, `TaylorPhase` and a `Chain` of
them, keeping each factor's affine-phase record (`report.calibration`). Losses are kept
per frequency; bins a transfer function sets exactly to zero are reported as removed. A
phase-only model asked for a lossy prediction needs an explicit `efficiency=`, and an
efficiency on a lossy model is refused because it would count the loss twice. A
negative material length or an inverse mirror phase is flagged as a reconstruction,
not a passive element. A callable that is not a known optics element states its
calibration with
{py:class}`~solprop.coupling.elements.SpectralCalibration`.

**Attenuators.** {py:class}`~solprop.coupling.elements.Attenuator` multiplies the field
by $\sqrt{T(\omega)}$, alike in both polarisations and at every node, with no phase or
delay; the energy it takes is reported as its specified loss. It is a neutral filter, or
one output of a beam splitter: the two outputs are two calls on the same plane, with $T$
and $1-T$.

**Line planes.** A plane on a {py:class}`~solprop.grid.LineGrid` is uniform in y, and
every energy in its reports is per metre of y, J/m
([the line](../free-space/model.md#the-line-uniform-in-y)). `FreeSpace`, `Attenuator`,
`PolarisationTransform`, `SpectralTransfer` and `PlanarInterface` act as on any plane, and
so does a `LinearPlate`, which may be tilted about y only;
the Fresnel output uses the one-dimensional kernel $\sqrt{k/2\pi iL}\,e^{ikL}
\int E\,e^{ik(x-x')^2/2L}dx'$. A `ThinLens` is the cylindrical lens along x, an `Aperture`
a slit or a half-plane in x, an `Alignment` tilts in x only, and a `Mirror` has its s
axis along x or y. What would end the uniformity in y is refused: any other aperture, a
tilt or a lens in y, and a `TransmissionMask`, whose dependence on y the line could not
see. `couple` takes a line plane only into a line run on the identical grid, and
`Outcouple` does not synthesise a guide's exit onto a line.

```python
import numpy as np

from solprop.coupling import Aperture, Attenuator, FieldPlane, FreeSpace, PlaneGeometry
from solprop.coupling import ThinLens, transport
from solprop.grid import EnvelopeGrid, LineGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
air = SpatialMedium()
sheet = SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-3), 0.5e-3)
plane = FieldPlane.from_pulse(  # 1 mJ per metre of y
    sheet, grid, PlaneGeometry(0.0), space=LineGrid(4e-3, 512), medium=air
)
slit = Aperture(
    0.0, model_error=1e-2, shape="slit", extent=1e-3, edge=0.1e-3, kind="tanh"
)
focus, report = transport(
    plane, [Attenuator(0.5), slit, ThinLens(0.5, model_error=1e-3), FreeSpace(0.5, air)]
)
print(report.energy_in, report.energy_out)  # J/m
```

**What the warnings mean.** Each comes with a result, which is not quite what was asked
for:

| warning | what has happened | what to do |
|---|---|---|
| {py:class}`~solprop.exceptions.ObliqueInterfaceWarning` | An interface with the default model has met light too steep for the coefficient of normal incidence: its error is estimated above 1 % of the energy. Where more energy would come out than went in, the plane is refused instead. The angles and arrival times are right; the energies and the shares of s and p are not. | Use `model="fresnel"`, or `"reflectionless"` for a coated surface. A radial plane takes neither: build the beam on a line or a Cartesian grid. If the message names evanescent light, remove that light first, as it says. |
| {py:class}`~solprop.exceptions.WindowDelayWarning` | A gap or a plate has delayed more than $10^{-6}$ of the energy past the end of the time window, and that light now appears at a wrong time. Energies, spectra and fluences are still right. Pulse shapes, durations and arrival times are not, nor is any later nonlinear run. | Use a longer time window: put the plane on one with `regrid` before the gap, as below, without repeating the run. If all the light is late together, a `frame_delay` at its arrival also does it, or for a plate `reference=` the arrival in seconds. If you gave a `frame_delay` or a `frame=`, check that its delay is the light's. Behind a birefringent plate the two polarisations may lie further apart than the window is long: only a longer one holds both. |
| {py:class}`~solprop.exceptions.WindowShiftWarning` | A plate has moved more than $10^{-4}$ of the energy sideways past the window's edge, and it has come back in at the other side. | Use a wider window. If the whole beam is displaced, `displacement="origin"` keeps the shift out of the window. A beam cut by a hard edge can warn with nothing amiss: its ringing alone reads up to $2\times10^{-4}$ on 128 nodes, and less on a finer grid. |
| {py:class}`~solprop.exceptions.RadialPlateWarning` | A plate on a radial plane does not keep the field axisymmetric, and the radial plane has dropped the rest: the rms error of the field is above the plate's `warning_level`, $10^{-3}$. | Use a Cartesian plane, or raise `warning_level` if the error in the message will do. |
| {py:class}`~solprop.exceptions.OffAxisWarning` | A lens, an aperture or a mask on the path axis has met a beam that lies [off it](#elements-act-about-the-path-axis), and has steered or clipped it. The result is right for that arrangement. | `Recentre()` before the element, `centre=` on the beam, or `warn_offset=False` if it is meant. |
| {py:class}`~solprop.exceptions.OutputSpacingWarning` | An angular `output=` grid is too coarse for the angle of more than $10^{-4}$ of the light, the `output_folded_share`. The field at its nodes is right, but it is read at another angle there and by every later element. A Fresnel output reports the share and does not warn, since a coarse, distant screen is ordinary use: read its profile, and don't carry the field on from it. | Use an output at least as fine as the spacing in the message. |
| {py:class}`~solprop.exceptions.OutputWindowWarning` | More than 1 % of the energy that arrives falls outside a Fresnel `output=` grid, the `output_missed_share`. The field on the grid is right, and the rest is counted as `removed`. A screen smaller than the beam on purpose warns too. | Widen the output until it holds the light, whose centre and rms radius the message gives, or turn the beam onto it with the tilt of an `Alignment`. |
| {py:class}`~solprop.exceptions.SlitWidthWarning` | A hard slit keeps whole grid points, and the width it keeps is more than 5 % off the width asked for. The energy it passes is that of the `realised_width` in its report. Or a soft slit is too narrow or too sharp for the grid, and passes more than 5 % more or less light than its profile. | Use a finer grid, a width of a whole number of spacings, or a soft edge about one spacing wide on a slit of at least two. |

A screen that is smaller than the beam on purpose needs no warning each time: filter it with
`warnings.filterwarnings("ignore", category=OutputWindowWarning)`, the class from
`solprop.exceptions`; the report still has the `output_missed_share`.

A beam at 0.05 rad over 0.1 m, with each remedy:

```python
from solprop.coupling import FieldPlane, FreeSpace, PlaneGeometry, regrid, transport
from solprop.grid import EnvelopeGrid, LineGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

air = SpatialMedium()
short = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 500e-15)
tilted = SpatialPulse(
    GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-3), 0.2e-3, tilt=(0.05, 0.0)
)
plane = FieldPlane.from_pulse(
    tilted, short, PlaneGeometry(0.0), space=LineGrid(8e-3, 2560), medium=air
)
gap = FreeSpace(0.1, air)
_, wrapped = transport(plane, [gap])  # warns
longer = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 2e-12)
moved, _ = regrid(plane, longer)
_, clear = transport(moved, [gap])  # does not
arrival = 0.1 / 299792458 * (1 + 0.05**2 / 2)  # s; beta_1 is 1/c here
late_gap = FreeSpace(0.1, air, frame_delay=arrival)
_, followed = transport(plane, [late_gap])  # nor does this
for ledger in (wrapped, clear, followed):
    print(f"{ledger.elements[0].diagnostics['delay_wrap_share']:.1e}")
```

It prints 1.0e+00, 1.3e-15 and 5.4e-12. One `frame_delay` serves one direction. Light that
leaves at several angles, as crossed beams do, needs the longer window, unless each beam is
[taken out and carried alone](../free-space/crystals.md#one-colour-or-one-beam).

If the pulse's wings reach the absorbing edges of the short window, `regrid` asks for
`truncate=True`, which takes the field to be zero beyond that window.

**Example: a Gaussian focused by a lens.**

```python
from solprop.coupling import FieldPlane, FreeSpace, PlaneGeometry, ThinLens, transport
from solprop.grid import EnvelopeGrid, RadialGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
air = SpatialMedium()
beam = SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6), 1e-3)
plane = FieldPlane.from_pulse(
    beam, grid, PlaneGeometry(0.0), space=RadialGrid(4e-3, 256), medium=air
)
small = RadialGrid(0.5e-3, 128)  # the focal plane, sampled finely
focus, report = transport(
    plane,
    [
        ThinLens(0.5, model_error=1e-3),
        FreeSpace(0.5, air, output=small, output_method="fresnel"),
    ],
)
print(focus.geometry.z, focus.energy(), report.elements[0].certificate.ratio)
```

The second-moment radius at the focus is the Fourier-plane waist
$\lambda f/\pi w_0 \approx 127$ µm to about $10^{-6}$ here (the tests hold the lens
and the free-space output to their analytic references); the focal plane carries the
launched microjoule to about $10^{-12}$ of it. The lens turns the plane waves towards the
axis, which lowers the flux of their s parts and raises that of their p parts by
$\theta^2/2$; in a round beam the two cancel. The certificate adds them, and its ratio is
$1.0\times10^{-6}$ against the budget of $10^{-3}$.

### Elements act about the path axis

A `ThinLens`, an `Aperture` or a `TransmissionMask` sits on the plane's path axis unless its
`centre=(x, y)`, in metres along the plane's own axes, puts it elsewhere, and an `Alignment`
tilts about that axis. A plane that holds a shift $\mathbf h$ (`plane.geometry.held`) has
its beam off the axis by $\mathbf h$ more than its window shows, so an element centred at
$\mathbf c$ acts at the window position $\mathbf c-\mathbf h$. Whether a displacement
is held or lies in the window therefore changes nothing behind the element: the two agree to
rounding, or for an edge to the error with which the grid samples it ($3\times10^{-7}$
for a super-Gaussian aperture of order 4 and a radius of six nodes). A line takes a centre in
x alone. A radial plane takes neither a centre nor a held shift. A mask given as samples is
tied to the window's own nodes, so it needs the axis and a plane that holds no shift.

A lens on the axis that meets a beam a distance $\mathbf a$ off it steers the beam by
$-\mathbf a/f$. This is right, and seldom meant, so `transport` issues an
{py:class}`~solprop.exceptions.OffAxisWarning` where a lens, an aperture or a mask without a
stated centre meets a beam whose energy centroid is more than a tenth of its rms radius from
the axis. That radius is $\sqrt{\langle x^2\rangle+\langle y^2\rangle}$ about the centroid
on a Cartesian plane and $\sqrt{\langle x^2\rangle}$ on a line, so an offset may warn on a
line and not on the plane that the line stands for. The check counts only the axes the
element acts on: x for `axis="x"`, a slit or a half-plane in x. The warning names the
element that displaced the beam, if one reported it. Otherwise it compares the offset with
the one the plane arrived with, and says that it came with the plane, in its field or in the
shift it holds, that the elements before made it, or, where both did, how much the plane
brought. Its figures are along the plane's own axes, which a mirror turns with the beam.
Each element warns once in a call, and an `Alignment`'s own displacement, a deliberate move,
draws no warning. The next call does not know what an earlier one did: to it, that offset
came with the plane.

- `Recentre()` before the element moves the beam's centroid onto the axis and clears the held
  shift. Its report gives the move, `recentred_x` and `recentred_y`.
- `centre=` puts the element on the beam, and any stated centre, `(0, 0)` too, draws no
  warning.
- `warn_offset=False` says that the offset is intended.

Crossed beams of unequal energy have their common centroid off the axis, and draw the warning
(energies of 1 and 0.8 at ±300 µm do): there `warn_offset=False` or `centre=(0, 0)` is the
answer, not `Recentre()`, which would move both beams.

A translation is periodic on the grid. `Recentre`, or an `Alignment`'s displacement, that
carries more than $10^{-4}$ of the field past the window's edge is refused, since that light
would come back in at the other side; the share is reported as `wrapped_share`.

```python
from solprop.coupling import FieldPlane, PlaneGeometry, Recentre, ThinLens, transport
from solprop.grid import EnvelopeGrid, LineGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 200e-15)
sheet = SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-3), 100e-6)
plane = FieldPlane.from_pulse(  # its beam is 186 um off the path axis
    sheet,
    grid,
    PlaneGeometry(0.0, held=(1.858e-4, 0.0)),
    space=LineGrid(1e-3, 128),
    medium=SpatialMedium(),
)
on_axis, report = transport(plane, [Recentre(), ThinLens(0.1, model_error=1e-2)])
print(on_axis.geometry.held, report.elements[0].diagnostics["recentred_x"])
followed, _ = transport(
    plane, [ThinLens(0.1, model_error=1e-2, centre=plane.geometry.held)]
)
```

### A linear plate

{py:class}`~solprop.coupling.plate.LinearPlate` is a waveplate, a compensator, a window or a
tilted slab, of a crystal (`CrystalMedium` with its `orientation`) or of an isotropic
`SpatialMedium`. It is linear: a crystal's $\chi^{(2)}$ is not used. On a Cartesian or line
plane every plane wave is solved exactly from face to face, with refraction, birefringence,
walk-off, dispersion and diffraction, and with the losses of bare faces under
`face="fresnel"` (SEP 62 §4.7). `tilt=("y", angle)` turns the plate about the plane's y axis,
and a positive angle moves the beam towards +x.

```python
import math

from solprop.coupling import FieldPlane, FreeSpace, LinearPlate, PlaneGeometry
from solprop.coupling import Recentre, ThinLens, transport
from solprop.grid import EnvelopeGrid, LineGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

air = SpatialMedium()
grid = EnvelopeGrid.from_limits(0.1, 800e-9, (750e-9, 850e-9), 400e-15)
sheet = SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-3), 100e-6)
plane = FieldPlane.from_pulse(
    sheet, grid, PlaneGeometry(0.0), space=LineGrid(800e-6, 64), medium=air
)
window = LinearPlate(
    SpatialMedium(1.5), 1e-3, outside=air, face="fresnel", tilt=("y", 0.5)
)
lens = ThinLens(0.1, model_error=1e-2)
rest = FreeSpace(20e-3 - 1e-3 * math.cos(0.5), air)  # 20 mm from bench to lens
after, report = transport(plane, [window, rest, Recentre(), lens])
known = report.elements[0].diagnostics
print(f"{known['side_shift_x'] * 1e6:.1f} um, {known['delay_removed'] * 1e12:.3f} ps")
print(f"{known['transmission_slow']:.3f}, {after.geometry.z * 1e3:.3f} mm")
```

It prints a shift of 183.4 µm, a delay of 4.741 ps, a transmission of 0.948 and the lens's
place, 20.000 mm.

**Distances.** The plate goes from face to face and holds no air. Its output plane is square
to the path and lies $d\cos\alpha$ beyond the input plane, for a thickness $d$ and a tilt
$\alpha$; the longer path in the glass is in the phase. A plate in a gap of length $L$
therefore stands between `FreeSpace` legs that add up to $L-d\cos\alpha$, as above. A tilted
plate's output plane cuts through the glass on one side of the axis. The field on it is there
the field behind the plate, continued back, and not the one inside the glass. An
element placed so close that it would touch the real plate is not noticed.

**`reference`: whose delay is removed.** A millimetre of glass delays a pulse by picoseconds,
so the group delay and phase of one of the plate's two modes go to the plane's reference, and
that mode stays where it was in the time window. The other one moves by the difference: 303 fs
in 0.5 mm of calcite at 800 nm.

- `"slow"` (the default) or `"fast"` takes the mode by its speed.
- `"x"` or `"y"` takes the mode that carries the light polarised along the plane's own x or y
  axis. It must carry at least 90 % of it, which allows the plate's axes to stand up to 18°
  from the plane's, and is refused otherwise. Use it to keep one pulse in place through
  several plates: light along x may be the slow mode of one plate and the fast mode of the
  next. The axes are the plane's, which a `Mirror` turns with the beam.
- A number is a group delay in seconds, removed with no phase. It suits a pulse that the
  plate splits evenly, or a comparison at one fixed time.

The light is the same for all of them: `plane.absolute()` with the plane's held shift.

**`displacement`: what becomes of the sideways shift.** A tilted plate moves the beam aside
and a birefringent one walks one mode off. The shift of the reference mode at the carrier is
handled in one of three ways; the other mode, and other colours, keep their distance from it.

| `displacement` | the beam in space | in the window | use it for |
|---|---|---|---|
| `"origin"` (default) | displaced | centred; the shift is in `geometry.held` | any shift, also one wider than the window |
| `"window"` | displaced | displaced | a displacement that is meant: `couple` does not warn of it, and the window must be wide enough |
| `"recentre"` | on the axis | centred | optics realigned behind the plate |

The first two describe the same light, and [the elements behind](#elements-act-about-the-path-axis)
treat them alike. The third is a physical realignment. It moves the beam by the ray shift of
the reference mode at the carrier, `recentred_x` in the report. The element `Recentre()` moves
it by the centroid of its energy, whatever displaced it. For a glass plate the two differ by
the spread of the shift over the colours, 0.6 nm in 186 µm for a 30 fs pulse. For a
birefringent plate they differ by more: after 1 mm of calcite cut at 45°, with half the light
in each mode, `"recentre"` puts the reference mode on the axis and leaves the other 106 µm
away, and `Recentre()` puts them 53 µm to either side. A lens after the first still
warns, since the energy is off the axis. Two plates that displace the beam in turn add their
shifts.

**Radial planes** take an untilted plate alone, and hold no shift. The field is kept
axisymmetric, by one matrix for each ring. That is exact for a glass with reflectionless
faces. For a birefringent plate it drops the walk-off and a part of the change of
retardance with angle, and the report states the error as `radial_error_estimate`: it is
$2\times10^{-6}$ for a 3 mm MgF₂ waveplate and $2\times10^{-2}$ for 0.2 mm of calcite cut
at 45°, which warns.

**What the report says of each mode.** `group_delay_slow`, `displacement_slow_x`,
`transmission_slow` and their like describe the central wave at the carrier. A glass has no
modes of its own: its two delays and displacements are equal, `transmission_slow` is that of
light polarised along x and `transmission_fast` that along y, which differ where the plate is
tilted and its faces are bare. Reflections between the faces are left out;
`round_trip_delay_slow` says how late the first would be. Totally reflected light is a loss.

**What is refused.** Each message names what to do.

- Light that the plate cannot carry, above $10^{-4}$ of the energy in all: waves that would
  meet the other face, waves within 5.7° of grazing a reflectionless face, and those with only
  one propagating wave inside.
- Light at colours where the crystal's index model does not reach, or a glass has no real
  index, unless it is below $10^{-12}$ of the strongest plane wave. `content_floor=` raises
  that limit, and drops every plane wave below it, the beam's own weak ones included.
- A shift that would carry more than `edge_tolerance`, $10^{-4}$, of the light round the
  window: use a wider window, or keep the shift out of it with `displacement="origin"`.
- A beam along an optic axis of a biaxial crystal, where no mode has a delay or a shift of its
  own. Give `reference=` as a delay in seconds and `displacement="window"`.
- An `outside` that is not the plane's medium. Take the plane into it first, through a
  `PlanarInterface`.

**Memory.** The plate holds the whole output and solves in blocks. A Cartesian plane of
256 × 256 nodes with 742 frequencies and two components holds 1.6 GB, peaks at about 9 GB and
takes about a minute on eight threads: a plate needs some five times the plane's samples beside
them. With 185 frequencies it takes 14 s. A line of 2304 nodes with 742 frequencies takes 2 s. `content_floor=1e-12` saves time, not memory: it
leaves out the plane waves below that share of the strongest one, whatever their colour. An idler
$6\times10^4$ times weaker than its pump lost $1.4\times10^{-6}$ of itself that way, in `removed`.

## Composing simulations

The blocks above compose into the calculations
[SEP 31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md) set out to support. Each is an
ordinary chain of runs and planes; nothing schedules them, and each run keeps its own
step control. The test suite runs every one of them as a short integrated case
(`tests/coupling/test_workflows.py`), asserting its energy ledger.

| calculation | composition |
|---|---|
| a capillary's output into another capillary | `field_plane(run, source=simulation)`, then `couple` into the second port by direct overlap, or `Outcouple` → `transport([FreeSpace(...)])` → `couple` across a gap |
| a nonlinear beam into a capillary | a radial (or Cartesian) gas gap with the ordinary Kerr, plasma and harmonic responses; its last plane read with `field_plane`, coupled with `scalar_paraxial` into a capillary on the same lattice |
| a solid-core fibre into another fibre | the exit plane of a step-index run coupled into another step-index run, within the recorded envelope ([a solid fibre overlap](#a-solid-fibre-overlap)) |
| a Gaussian beam into a guide | `FieldPlane.from_pulse` of a `SpatialPulse`, or `from_waveguide(incident=...)` for a general modal guide |
| an arbitrary analytic field into a guide | `FieldPlane.from_analytic`, a callable of the nodes and the absolute frequency; nonseparable fields (a waist that changes with frequency) are fine |
| an arbitrary Cartesian beam into a guide | a Cartesian plane, aligned with `Alignment` (displacement and tilt) or sampled directly; a radial plane refuses anything that would break its symmetry |
| a capillary's output at a distant plane | `Outcouple` onto a spatial grid in the exit medium, then `FreeSpace(L, medium, output=..., output_method="fresnel")` to any observation plane, the far field included |
| a crystal's output behind a lens or at a distant plane | `crystal_exit(run, Face(medium, ...))`, then `transport` ([the field outside the crystal](../free-space/crystals.md#the-field-outside-the-crystal)) |
| any field plane into a crystal, alone or beside other beams | `Simulation.from_crystal` with `CrystalLaunch.plane(plane)` and `entrance=Face(plane.medium, ...)`, on the plane's own transverse grid and `replace(plane.grid, length=...)` with the crystal's length, since the plane's grid has that of the stage that made it; into a crystal run already built, `couple(plane, port, model="crystal")` and `with_input` ([launching from an earlier stage](../free-space/crystals.md#launching-from-an-earlier-stage)) |
| a crystal's output into a free-space run on the same grids | the exit plane, `transport(plane, [], geometry=port.geometry)` to state it in the receiving run's coordinates, then `couple` with `same_basis`; the receiving run needs two polarisation components |
| SPM, a compressor and another capillary | the first capillary's exit, `Outcouple`, `SpectralTransfer` of an optics element or `Chain`, lenses, apertures and free space, then `couple` into the second capillary |

Three things to keep in mind when chaining:

- **Lattices.** `couple` needs the plane on the port's temporal lattice. Build the
  receiving run on the source's grid (`grid=` of the constructors), or move the plane
  with `regrid` first. A gap whose output carries a harmonic needs a receiving band that
  holds it: the active band is checked, and light outside it is refused unless cropped
  explicitly.
- **Planes in the receiver's coordinates.** A transported plane moves along its normal,
  so its origin is where the optics put it, and `couple` refuses a plane on another path
  than the port's, naming both origins. Pass `geometry=port.geometry` to `transport`
  to declare the last plane in the receiving run's own coordinates; its axes must be the
  ones the field arrives with. The declaration is trusted: nothing checks that the path
  ends at the port. A shift the plane holds stays with it. A modal plane, which no
  transport takes, is declared with `dataclasses.replace(plane, geometry=port.geometry)`.
- **After a mirror.** One `Mirror` leaves the plane with another normal, so
  `transport(..., geometry=port.geometry)` refuses it. A run has no place in the laboratory
  but the one its port is given: mount it along the folded beam by restating the geometry,
  `dataclasses.replace(plane, geometry=dataclasses.replace(port.geometry,
  held=plane.geometry.held))`. Every plane's axes are right-handed with the light going
  forward, and the mirror image is already in the samples, so this turns the laboratory and
  leaves the light as it is. The run's x axis then lies along the folded plane's
  (`plane.geometry.x_axis`).
- **Budgets.** Every approximate step has its own budget: a coupling's `model_error`, a
  thin screen's `model_error`, a free-space gap's `sampling_tolerance` (or
  `beyond_window="remove"`, which books the removed angular band). They are reported
  separately and never multiplied into one efficiency.

For example, a capillary's output relayed 1:1 by two lenses, compressed on the way, into
an identical capillary:

```python
from solprop.coupling import Aperture, SpectralTransfer
from solprop.optics import TaylorPhase

argon = SpatialMedium("Ar", 1.0)
receiving = Simulation.from_capillary(
    100e-6,
    1e-3,
    "Ar",
    1.0,
    wavelength=800e-9,
    wavelength_limits=(400e-9, 1.6e-6),
    trange=200e-15,
    fwhm=20e-15,
    energy=20e-6,
    modes=2,
    n_save=3,
    noise=None,
)
port = receiving.input_port()
exit_field = Outcouple(RadialGrid(1.2e-3, 512), medium=argon).apply(
    field_plane(run, source=simulation)
)
gap = FreeSpace(0.05, argon, beyond_window="remove")
relayed, ledger = transport(
    exit_field.plane,
    [
        SpectralTransfer(TaylorPhase((0.0, 0.0, -20e-30), 800e-9)),
        gap,
        ThinLens(0.05, model_error=0.05),
        gap,
        Aperture(600e-6, model_error=0.05, edge=20e-6, kind="tanh"),
        gap,
        ThinLens(0.05, model_error=0.05),
        gap,
    ],
    frame=simulation.frame,
    geometry=port.geometry,
)
second = couple(relayed, port, model=CouplingModel("scalar_paraxial", model_error=0.05))
print(ledger.specified_loss, ledger.removed, second.report.efficiency)
```

Field planes, coupling models and their budgets, and transport between planes were
proposed and carried out by [SEP 31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md).
