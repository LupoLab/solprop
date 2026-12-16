# SEP 61 — High-harmonic generation: atomic sources, a harmonic band and design tools

| | |
|---|---|
| **SEP** | 61 |
| **Title** | High-harmonic generation: atomic sources, a harmonic band and design tools |
| **Author** | John Travers |
| **Drafting agent** | Claude Fable 5.2 |
| **Status** | Draft |
| **Review status** | In review |
| **Reviewers** | GPT-6 (AI) |
| **Type** | Feature |
| **Created** | 2026-12-16 |
| **Resolution** | — |
| **Requires** | [SEP 3](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0003-optmat-materials.md) (materials from optmat); [SEP 12](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0012-tdse-nonlinear-response.md), [SEP 20](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0020-hacc-helium-tdse.md), [SEP 26](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0026-edge-free-tdse-source.md) and [SEP 49](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0049-tdse-on-native.md) (the TDSE response); [SEP 31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md) (field planes and transport); [SEP 34](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0034-medium-flux.md) (gas paths on the radial grid) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | — |
| **Manual pages** | — |

## Part I — Proposal

### 1. Abstract

This SEP adds the modelling of high-harmonic generation (HHG) in gases to solprop: the
propagation of the driving pulse through a gas target, the harmonic source of each
atom, the build-up, absorption and diffraction of the harmonic field inside the target,
and its transport to a detector, where the photon flux is reported in absolute units.
The harmonic field is carried as a second band, on compact grids of its own, beside
the driver and coupled to it through the atomic current alone, so that a run to
several hundred electronvolts does not refine the driver's grids. Two families of
source are specified. A strong-field-approximation (SFA) source is re-derived here
with the corrections the literature has established; it is fast, and its results are
documented as relative. A source from the time-dependent Schrödinger equation (TDSE),
supplied by the atomic provider that already drives solprop's capillary TDSE response,
gives the current in absolute units. It is used one-way, on a driver propagated with
rate models, and, as the main line, "TDSE-driven": the atoms whose current drives the
field are the atoms that emit the harmonics, so that ionisation, plasma, depletion,
the Kerr response and the harmonic emission come from one calculation, in free space
as well as in a capillary. The gas density may vary along the axis and, weakly, across
the beam. A set of design tools for phase matching, absorption, transmission and
optimal pressure and length, built on optmat's data, serves the design of a source
before any propagation is run. The work is in ten phases, each qualified on its own.
Success is judged by analytic limits of the harmonic propagation, by the single-atom
sources against the TDSE, by the scale invariance of the whole chain, by published
calculations, and by measured photon fluxes in the regimes the maintainers work in:
short-wavelength drivers, overdriven jets and cells, and capillaries.

### 2. Motivation and scope

#### 2.1 Use cases

The maintainers build and use HHG sources and need a model that predicts them. In
order of priority:

1. **Short-wavelength drivers.** Visible and ultraviolet drivers (343 to 515 nm) at
   intensities near $10^{15}$ W/cm² in helium and neon give bright harmonics, because
   the single-atom yield rises steeply as the wavelength falls
   [1], [2], [3]. The gas is strongly or wholly
   ionised, the Keldysh parameter is of order one, emission from ions contributes, and
   a rate model with a tunnelling formula is at the edge of its range
   [4]. This is where a TDSE source is most needed and, the pulse and the
   electron excursion being short, where it is cheapest.
2. **Overdriven generation in jets and cells** with near-infrared drivers, 1030 nm and
   shorter at first. The driver is reshaped in space and time by the plasma it makes,
   the harmonics of interest are generated transiently and often off the axis, and
   the usual phase-matching formulae do not apply [5],
   [6], [7], [8]. Longer driving wavelengths are
   of interest later and are costed in §6.5.
3. **Capillaries and hollow fibres,** where solprop's driver model is already
   strongest and the literature is thinnest.
4. **Conventional loosely focused, phase-matched generation,** as the benchmark
   against published work, not as a target in itself.

Two levels of claim are wanted, and the interface keeps them apart (§4.12):

- **Absolute.** A run whose source is the TDSE reports the photon flux and the
  conversion efficiency at a detector plane, with the absorption of the gas, of
  filters and of apertures included, and with the provider's recorded error for the
  atom stated beside the result.
- **Relative.** A run whose source is the SFA reports spectral shape, phase matching,
  beam and time structure, and the dependence on the parameters of a design. Its
  absolute scale is not claimed.

A third product stands on its own: tools that answer a designer's questions (the
cut-off, the critical ionisation, the coherence and absorption lengths, the pressure
that phase-matches a capillary, the transmission of a filter and of the gas between
the target and the detector) without a propagation.

#### 2.2 In scope

- A **harmonic band**: a second field, on its own frequency and transverse grids,
  propagated with diffraction, with the dispersion and absorption of the gas from
  optmat, and with a source; on the radial grid first.
- **Sources:** the SFA source with its corrections; the TDSE source, one-way and
  TDSE-driven; a comparison of the two at points of a run ("anchoring").
- The **TDSE response on the radial free-space route**, which today is confined to one
  mode of a capillary.
- **Gas targets:** density profiles along the axis (jets, cells, differential
  pumping), and a weak variation across the beam.
- **Multiple ionisation** in the rate-based driver, and emission from ions in the SFA
  source.
- **Capillaries,** with the modal driver and the harmonic band inside the bore.
- **The detector:** transport of the harmonic field through vacuum, residual gas,
  apertures and filters, and the absolute spectral photon flux.
- **Design tools** for phase matching, absorption and transmission, and diagnostics
  that locate, in a finished run, where a harmonic was generated.
- The **requirements on optmat and on the atomic provider,** stated here and to be
  raised as proposals in their own repositories (§6.6, §6.7).

#### 2.3 Out of scope

- **Molecules.** The sources are for atoms. An SFA source for a molecule needs
  orientation-dependent dipoles and rates, and no TDSE target for one exists.
- **Elliptical and circular polarisation,** polarisation gating and two-colour fields
  with crossed polarisations. Every source here is for a field linearly polarised
  along one axis, which is what the atomic provider solves.
- **Solids and liquids,** surface harmonics, and relativistic or non-dipole effects.
  The magnetic drift of the returning electron limits the dipole approximation for
  intense drivers beyond about 3 µm, which no phase here reaches.
- **One field for everything.** A single field from the infrared to the soft X-ray on
  one grid, with every atom driven by all of it, is the method of the self-consistent
  calculations in the literature [9], [10]. It is the
  alternative of §10.1 and is not proposed. The last phase measures what it would add.
- **A one-dimensional TDSE** inside solprop (§10.3), tabulated dipoles as the source
  (§10.4) and learned surrogates (§10.5).
- **Harmonics between the first resonance of the gas and its ionisation threshold.**
  Neither band covers that interval (§4.1), and the linear data for it do not exist
  (§3.5).
- **Enhancement cavities,** and the build-up of plasma between the pulses of a
  high-repetition-rate train. Each run is one pulse in a fresh gas.
- **Backward and reflected waves.** The model is one-way, as all of solprop is.

### 3. Context

#### 3.1 What solprop does today

solprop propagates a driving pulse with a first-order one-way equation,
$\partial_z\tilde E_m = D_m\tilde E_m + N_m[\tilde E]$, on modal and spatial routes
([the model](../../guide/free-space/model.md),
[the kernel contract](../kernel-contract.md)). What an HHG model needs from it, and
what it lacks:

- **Routes.** `prop_free` propagates on a `RadialGrid` (a dense quasi-discrete Hankel
  transform, a non-paraxial linear operator), a `FreeGrid` or a `LineGrid`;
  `prop_capillary` and `prop_waveguide` propagate modes. One frequency grid serves
  the whole run. Its active band is fixed by the wavelength limits of
  `FieldGrid.from_limits`, and a nonlinear source is cropped to that band: a response
  that contains harmonics above it loses them by construction.
- **Gas along z.** `SpatialMedium(pressure=ZProfile)` and the profiles of
  `solprop.profiles` (`PiecewiseLinear`, `PressureGradient`, `DensityPath` and
  others) describe a jet, a cell or a gradient on the radial grid, inside an
  adiabatic certificate ([SEP 34](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0034-medium-flux.md)).
  A varying path in a medium with any loss is refused (#193). The Cartesian and line
  grids need a medium constant along z (#206).
- **Gas across the beam.** Not modelled. [SEP 57](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0057-transverse-index-structure.md)
  added a transverse index profile for glasses and constant indices and set the gas
  jet aside, with design notes on #371, "waiting on a use case".
- **Rate-based response.** `KerrResponse` and `PlasmaResponse` with optmat's
  ionisation rates give the Kerr effect, the plasma current and the ionisation loss
  for first ionisation only.
- **The TDSE response.** `TDSEGasResponse` replaces the electronic response of the
  gas by the current of atoms solved by the atomic provider
  ([SEP 12](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0012-tdse-nonlinear-response.md),
  [SEP 20](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0020-hacc-helium-tdse.md),
  [SEP 49](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0049-tdse-on-native.md),
  [SEP 56](sep-0056-argon-tdcis-target.md); [guide](../../guide/media/tdse.md)).
  It runs for one linearly polarised mode of a capillary, with `Multistep()`, and is
  refused in free space and on the general modal route. Its source is
  $n_0\,g(t)\,[\,j_\mathrm{tot}-j_1\,]$, the whole current of the atom less its first
  order, with a policy for the cubic part and an edge-free gate
  ([SEP 26](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0026-edge-free-tdse-source.md)).
  The radial quadrature uses the field-scale rule of
  [SEP 19](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0019-field-scale-quadrature.md),
  which holds for one mode only. The atoms are sampled finely enough in time that
  their current already contains the plateau harmonics; the projection onto the
  active band discards them. SEP 12 says in terms that it does not claim harmonic
  propagation.
- **Coupling and transport.** `field_plane`, `FieldPlane`, `transport`, `FreeSpace`
  and the thin elements `Aperture`, `TransmissionMask`, `SpectralTransfer`, `Mirror`
  and `ThinLens` carry a field between runs and to a far field
  ([SEP 31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md),
  [guide](../../guide/workflows/coupling.md)).
- **Design tools.** `solprop.tools` has soliton, capillary, beam and phase-matching
  helpers for resonant dispersive waves and four-wave mixing
  ([guide](../../guide/workflows/design-tools.md)), and `solprop.nonlinear.ionisation`
  has the Keldysh parameter, the barrier-suppression field and the ionisation
  fraction. Nothing concerns harmonics, their absorption or their phase matching.

There is no harmonic source of any kind in the package (#279).

#### 3.2 How macroscopic HHG is modelled elsewhere

A model of HHG in a gas makes four choices: how the driver is propagated, what the
microscopic response is, how the harmonics are propagated, and how the three are
coupled. The codes and calculations in the literature fall into three groups.

**One-way chains with an SFA source** are the working method of the field. The driver
is propagated with a Kerr term, a rate-equation plasma and, often, the paraxial and
slowly-evolving-wave approximations in cylindrical symmetry; the Lewenstein dipole
[11] is evaluated at every point; and each harmonic is propagated with
absorption and diffraction, or summed in a far-field integral [12],
[13], [14], [6], [5], [15],
[8]. The two calculations that prompted this SEP are of this kind: a
three-dimensional nonadiabatic model with a corrected tunnelling rate for an overdriven
sub-millimetre target [7], and a radial field-resolved propagation with a
Lewenstein dipole and a split-step harmonic propagation for a 515 nm driver in a dense
helium jet [2]. An open program of the same design, with a
Crank–Nicolson march of both fields side by side, was published in 2025
[16].

**One-way chains with a TDSE source** replace the dipole. The first used dipoles and
rates from a single-active-electron (SAE) TDSE, tabulated against intensity
[17], [18], and a recent open code does the same with
three-dimensional SAE tables [19]; another solves a one-dimensional TDSE
at every point of the driver's grid on a cluster [20]. Groups with their
own TDSE codes couple a three-dimensional SAE response to a propagated driver for
particular studies [21], [22]. In all of these the driver
knows nothing of the quantum atom: its ionisation and its plasma come from a rate.

**Self-consistent calculations** take the polarisation and the current that drive the
field from the TDSE at every point, with no separate Kerr, plasma or rate model.
They exist for restricted settings: one transverse dimension or none, hydrogen,
millimetres at an atmosphere, and spectra cut at low harmonic orders
[23], [9], [10]. They establish three things
this SEP uses. The low harmonics act back on the driver: the third and fifth
harmonics change the ionisation and the nonlinear index [24],
[9]. The linear response must be taken out of the atomic current and
propagated by the linear operator [10], [9]. And an SAE atom
has the wrong absorption in the extreme ultraviolet [25], so the
absorption of the harmonics cannot be left to it.

No published calculation propagates a driver whose whole response is a
three-dimensional TDSE through a target of experimental size in two or three spatial
dimensions and keeps the plateau harmonics. solprop's capillary TDSE response is the
driver half of such a calculation; this SEP adds the other half and takes both to
free space.

#### 3.3 The strong-field approximation as a propagation source: a review

The Lewenstein model [11] writes the dipole of an atom as an integral over
the times at which an electron leaves the ground state, moves as a free charge in the
field and returns. It is the only source model fast enough to be evaluated at every
point of a three-dimensional grid without a large machine, and almost every published
macroscopic calculation uses it. What is known about its errors, from comparisons
with the TDSE, is this.

| Deficiency | Evidence | Remedy in the literature |
|---|---|---|
| **Absolute yield.** The plain three-step dipole is wrong in scale by one to two orders of magnitude. | The standard model overestimates the yield of hydrogen by about two orders; a form based on the Ehrenfest theorem agrees with the TDSE within a factor of two [26]. The SFA does not give the ionisation rate correctly, and its wave packet must be renormalised [14]. | The acceleration form of the recombination amplitude [26]; an ionisation step taken from a calibrated rate [27], [26], [14]. |
| **Recombination.** The plane-wave recombination dipole has the wrong dependence on photon energy, and no Cooper minimum where the atom has one. | The plane wave is the largest single error of the model [14]; squared recombination amplitudes from plane waves and from scattering states differ by up to two orders near the minima of argon and krypton [28]. | Quantitative rescattering: the returning wave packet of the SFA times the exact photorecombination dipole [29], [14]; the factorisation has an analytic basis [30]. |
| **Quantum-path weights.** The long trajectory is too strong against the short one. | In the SFA the long path dominates where the TDSE favours the short one, and plateau harmonics can be a factor of ten too weak [31]. | Select the path by phase matching or by a window on the excursion time [6]; state the limit [31], [5]. |
| **Ionisation rate at short wavelength and high field.** Tunnelling formulae fail when the Keldysh parameter is not small and above the barrier-suppression field. | For 400 nm drivers a tunnelling rate fails and a nonadiabatic rate agrees with experiment [4], [32]; above the barrier the tunnelling rate is too large and an empirical correction is used [33], [7]. | A rate valid across the Keldysh parameter, with a barrier-suppression correction and calibration to calculations. optmat's default model is of this kind. |
| **Depletion and ions.** The neutral is exhausted in an overdriven target, and ions emit. | Multi-species phase matching with emission from ions for ultraviolet drivers [3]; calculations with multiple ionisation limited in intensity and pressure "to keep the calculations feasible", with qualitative agreement only and emission from ions found negligible for neon in the near infrared [15]. | Ground-state amplitudes from the rate equations; a sum over charge states. |
| **Low orders.** Near and below the ionisation potential the neglected Coulomb potential matters. | Stated as a limitation by every code [16], [14]. | Coulomb corrections [27], [34]; none is used in propagation codes. |
| **Dressing of the ground state** and its effect on the scaling with wavelength. | A model that keeps the field dressing of the ground state reproduces the wavelength scaling of the TDSE where the standard saddle-point SFA does not [35]; the scaling is set by the sub-cycle ionisation rate [36]. | The same: a correct sub-cycle rate. |

The assessments of those who use the model agree. Gaarde, Tate and Schafer conclude
from a comparison of SFA and TDSE dipoles that "SFA-based predictions about the
generation and properties of high harmonics and attosecond pulses should be made with
caution" [31], and add that the model serves where phase matching leaves one
quantum path. A recent study of phase matching in the overdriven regime does not
expect quantitative photon fluxes from it and relies on it for the phase matching
[5]. One group holds that it cannot be used with few-cycle drivers and
uses a TDSE [21]. Beyond one active electron, a comparison of R-matrix and
SAE calculations for neon finds the spectra alike and the efficiencies different
[37].

What is available publicly as a fast source is narrower than the literature. The open
programs known to the authors of this SEP that propagate harmonics from an SFA source
use the plain Lewenstein integral with a hydrogen-like dipole and a tunnelling rate
[16]; the corrections of the table are published as methods and are not in
any of them. Luna.jl, the predecessor of solprop, has a single-atom Lewenstein dipole
that is not connected to its propagation. The published results that go furthest
towards absolute numbers do so with the quantitative rescattering theory [14]
or with a TDSE [19], [22].

The consequences for this SEP are four. First, an SFA source is worth having only
with the corrections, and they are specified together in §4.5. Second, even
corrected it is a relative model: every correction has been validated for particular
atoms, wavelengths and intensities, and the overdriven and short-wavelength regimes
of §2.1 are outside most of that evidence. Third, the package should measure the
error of its SFA source against the TDSE at the conditions of each run, which no
existing code can do (§4.7). Fourth, the main line is the TDSE.

#### 3.4 The atomic provider

The atomic provider is the optional `tdse` extra, Pyroraptor, solprop's sibling
package by the same maintainers, which is not yet published; its interface can change
in step with this SEP, as companion changes in its own repository. This section
records what solprop relies on and what the provider's manual and validation record
state today.

- **Models.** A three-dimensional SAE solver (finite-element discrete-variable radial
  basis, spherical harmonics, exterior complex scaling, velocity gauge) with model
  potentials for hydrogen, helium, neon, argon, krypton and xenon; a correlated
  helium model (the hybrid anti-symmetrised coupled-channels method, haCC
  [38], with one, five or fourteen ionic states); and a
  configuration-interaction-singles model of argon. Every model is for a field
  linearly polarised along one axis. There is no one-dimensional model and no ionic
  target.
- **The contract** (SEP 20 §5.7, SEP 49). A response plan takes the fields of a batch
  of independent atoms, in V/m on a uniform time lattice, starts every atom in its
  ground state, and returns for each the total current $j_\mathrm{tot}(t)$ on the
  same lattice: the current inside the simulation volume plus that of the electrons
  that have left it, driven on by the field. It can return the first and third
  perturbative orders of the same discrete propagation, the norm that has left, and,
  for the SAE solver, the dipole acceleration.
- **Harmonics.** The SAE solver has a documented single-atom harmonic analysis, with
  the acceleration form recommended, and recorded convergence of the complex
  harmonic spectrum for helium at 800 nm: about $10^{-3}$ at $3\times10^{14}$ W/cm²
  on its finer preset and $8\times10^{-3}$ at $10^{15}$ W/cm² on its strong-field
  preset, with the angular-momentum limit growing with the peak vector potential.
  Nothing is recorded beyond 800 nm, for neon or argon at production accuracy, or for
  the harmonic content of the haCC and argon models, which are qualified below the
  ionisation threshold only. No harmonic spectrum has been compared with another
  code's or with experiment.
- **Ionisation.** The yield of SAE helium is 35 to 41 % below a two-electron
  reference at 800 nm between $4\times10^{14}$ and $1.4\times10^{15}$ W/cm²; the
  haCC models are within 2 % (five ionic states) and 5 % (one).
- **Cost.** In large batches on one data-centre GPU a helium SAE atom costs 8 to
  14 µs per time step, which is about one second for a 68 fs window on the coarser
  preset and about eight on the strong-field one. A haCC atom with one ionic state
  costs about the same as an SAE atom in a batch of tens.

The provider's own documentation names the construction proposed here, a one-way
harmonic source from driver waveforms at physical points, as an application outside
its engine. Its needs from this SEP are in §6.7.

#### 3.5 optmat

optmat supplies every material quantity solprop uses
([SEP 3](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0003-optmat-materials.md)).
For this SEP it has:

- A complex refractive index of helium, neon, argon, krypton and xenon from the
  ultraviolet to 30 keV, built from measured photoabsorption, tabulated atomic
  scattering factors [39] and a Kramers–Kronig transform. It is not yet in
  optmat's registry or public interface, it is not vectorised, and between the first
  resonance line and the ionisation threshold, where its lines have no widths, it is
  not an absorption model.
- Scattering factors for a few elements and optical constants for a few solids
  (aluminium, silver, gold, copper, silica, silicon), with no model of a thin film,
  of an oxide layer or of a multilayer, and none of the usual filter materials beyond
  aluminium.
- Ionisation rates for first ionisation, with a default model valid across the
  Keldysh parameter, a barrier-suppression correction [33] and calibration
  to calculations; second ionisation potentials; nothing for the rates or the optical
  response of ions.
- No photorecombination dipoles.

What this SEP needs beyond that is in §6.6 and goes to optmat as its own proposal:
solprop takes no material data and no rate formula into itself (SEP 3, decisions D1
and D6).

#### 3.6 Issues and prior decisions

- **Answers #279** (no strong-field-approximation dipole response), which asks for
  this SEP and for the name of the independent single-atom reference: it is the
  atomic provider, and §7 says what can be repeated without it.
- **Takes up #371** (no transverse index structure in free space, waiting on a use
  case): the gas jet is the use case, in phase 8, with that issue's design notes.
- **Does not need #193** (a varying path with loss is refused). The harmonic band
  has its own linear operator, for which a density that varies along z is exact with
  any absorption (§4.2). The refusal stays for the driver, whose band lies below the
  absorption of the gas.
- **Needs #206** (the Cartesian and line grids need a medium constant along z) before
  a gas profile can be used on those grids in phase 8.
- **Bears on #259** (which error norm controls an observable far below the pump): the
  harmonic band is such an observable and is given its own error control (§4.4).
- **Builds on** the TDSE response (SEP 12, 20, 26, 49, 56), the field-scale rule
  (SEP 19), the gas path (SEP 34), the transport of planes (SEP 31), the far-field
  readers (SEP 23, SEP 53) and the extension procedure of the kernel contract (§10
  there), whose set of auxiliary evolving states is empty today.

### 4. Theory

Quantities are in SI and expressions in the optics Fourier convention of
[conventions.md](../conventions.md) §2,
$\tilde E(\omega)=\int E(t)\,e^{+i\omega t}\,dt$, in which a plane wave is
$e^{i(kz-\omega t)}$, a delay by $\tau$ multiplies a spectrum by $e^{+i\omega\tau}$ and
$\operatorname{Im} n>0$ is loss. The kernel holds the conjugate arrays, as everywhere in
solprop. Atomic units appear in §4.5 only, where they are announced.

#### 4.1 One field in two bands

A linearly polarised field travelling towards $+z$ in a medium whose whole response,
bound and free, is written as a current density $J$ obeys, for each transverse wave
vector and frequency, the one-way equation [40]

$$\partial_z\tilde E=i\,k_z^{(0)}\tilde E-\frac{\omega}{2\varepsilon_0c^2k_z^{(0)}}\,\tilde J,
\qquad k_z^{(0)}=\sqrt{\omega^2/c^2-k_\perp^2}.\tag{1}$$

With $\tilde J=-i\omega\varepsilon_0\chi\tilde E$ the last term is the linear
dispersion, $i(\omega/c)(n-1)\tilde E$ to first order in $n-1$. solprop's driver
equation is (1) with the linear part of the current taken into the operator and the
rest kept as the source.

The field is split by frequency, $E=E_d+E_x$. The **driver band** $\mathfrak B_d$ is
the active band of the run's frequency grid. The **harmonic band**
$\mathfrak B_x=[\omega_a,\omega_b]$ lies above it and does not touch it. The model of
this SEP is (1) projected on each band with three statements about the current:

1. **The atoms are driven by $E_d$ alone.** The current they return,
   $J[E_d]$, is nonlinear and non-perturbative in $E_d$ and has content at all
   frequencies.
2. **In $\mathfrak B_d$** the driver equation is unchanged: the rate models, or the
   TDSE response with its first order removed (SEP 12).
3. **In $\mathfrak B_x$** the source is the projection of $J[E_d]$, and the response
   of the medium to $E_x$ itself is linear, with the refractive index and absorption
   of optmat.

What this neglects, and why:

- **The nonlinear action of the harmonics on the atoms:** ionisation of the gas by
  the harmonics it has generated, recollision assisted by them, and their mixing with
  the driver. The harmonic field is smaller than the driver by the square root of the
  conversion efficiency, $10^{-3}$ at most, and these terms are of that relative
  order. Phase 10 measures them.
- **The feedback of harmonics on the driver.** The feedback found in the
  self-consistent calculations is that of the third, fifth and neighbouring harmonics
  [24], [9]. In a TDSE-driven run those lie inside $\mathfrak B_d$, whose upper edge
  is set just below the first resonance of the gas, and are part of the field the
  atoms see. The split is placed so that the known feedback is kept and only that of
  the plateau is dropped.
- **The current between the bands,** from the first resonance to the ionisation
  threshold. The atomic models do not damp the resonances there [9], optmat has no
  absorption model for the interval (§3.5), and harmonics in it are reabsorbed within
  micrometres at the pressures of interest. $\omega_a$ is the ionisation threshold by
  default and may not be set below the first resonance.
- **The atom's own linear response in $\mathfrak B_x$.** Because the atoms are not
  driven by $E_x$ their current holds none, so nothing has to be subtracted, and the
  wrong absorption of a one-electron atom [25] never enters.

#### 4.2 The equation of the harmonic band

Let $N_s(r,z,t)$ be the number density of species $s$ (the neutral atom, its ions,
the free electrons) and $a_s(\omega)$ its complex refractivity per particle, so that
$n-1=\sum_sN_sa_s$. In the harmonic band optmat supplies $a_s$; where it comes from
atomic scattering factors [39],
$a_s=-(r_e\lambda^2/2\pi)\,(f_1-if_2)$, the photoabsorption cross-section is
$\sigma_s=(2\omega/c)\operatorname{Im}a_s=2r_e\lambda f_2$, and for free electrons
$a_e=-r_e\lambda^2/2\pi=-e^2/(2\varepsilon_0m_e\omega^2)$. In the driver's retarded
time, whose frame slowness is $\beta_1(z)$, the band obeys

$$\partial_z\tilde E_x=i\big[k_z^{(0)}-\omega\beta_1\big]\tilde E_x
+i\frac{\omega}{c}\,\mathcal F\Big[\sum_sN_s\,\big(a_s\star E_x\big)\Big]
-\frac{\omega}{2\varepsilon_0c^2k_z^{(0)}}\,\tilde J_x,\tag{2}$$

where $a_s\star E_x$ is the field filtered by $a_s(\omega)$ and $\mathcal F$ is the
transform to $(k_\perp,\omega)$. The diffraction term is exact and not paraxial, at
no cost. The medium term is of first order in $n-1$; its error is a phase
$(\omega/2c)(n-1)^2$ per unit length, $4\times10^{-4}$ rad/mm for helium at 10 bar
and 13.5 nm, and is recorded in the run's error budget.

**A density that varies along z.** Write $N_s=N_0(z)\,p_s^0+\Delta N_s(r,z,t)$,
with $N_0(z)$ the gas density on the axis and $p_s^0$ the populations before the
pulse. The first part commutes with the diffraction term, and (2) has the exact
solution over a step $h$

$$\tilde E_x(z+h)=e^{\Lambda(h)}\Big[\tilde E_x(z)+\int_0^he^{-\Lambda(s)}\,
\tilde S(z+s)\,ds\Big],\qquad
\Lambda(s)=i\big[k_z^{(0)}s-\omega\!\int\!\beta_1\big]
+i\frac{\omega}{c}\sum_sp_s^0a_s\!\int_z^{z+s}\!\!N_0\,dz',\tag{3}$$

with $\tilde S$ the remaining terms. The gas enters through its column density
alone, for any profile and any absorption. The adiabatic certificate and the refusal
of a lossy varying path, which the driver's operator needs because it keeps $n$
inside the square root (#193), do not arise.

**Populations that change during the pulse, and a density that varies across the
beam,** are the remainder $\Delta N_s$. It is applied in real space and time,
$i(\omega/c)\,\mathcal F[\sum_s\Delta N_s\,(a_s\star E_x)]$, as an explicit term of
$\tilde S$. It is linear in $E_x$ and not stiff: its size is at most the inverse
absorption length. It carries two effects that matter in an overdriven target. The
absorption of the neutral gas disappears as the gas ionises, so that the fully
ionised core of a helium target is transparent, and the free electrons shift the
phase of the harmonics. The form assumes that a population changes slowly on the
scale of the memory of $a_s$, which fails only at a narrow resonance; the band's
lower limit keeps the bound resonances out, and autoionising lines are the stated
exception. The transverse term treats the variation of the density across the
harmonic beam, which is small because that beam is much narrower than a jet.

#### 4.3 The source

An atom contributes a current moment $j(t)$ (A m): $j=\dot D$ for a dipole $D(t)$
from the SFA, and the provider's total current of one atom from the TDSE. With
$N_\mathrm{at}(r,z)$ the density of emitters,

$$\tilde J_x(r,\omega,z)=\frac{i}{\omega}\,N_\mathrm{at}\;
\mathcal P_x\int g(t)\,\dot j(t)\,e^{i\omega t}\,dt,\tag{4}$$

with $\mathcal P_x$ the projection on $\mathfrak B_x$ and $g$ the gate of the atomic
window. Transforming the derivative is the edge-free rule of SEP 26 in the optics
convention: it equals the transform of $g\,j$ less that of $g'j$ over $i\omega$, the
spectrum of a current held at its final value. The current of the freed electrons
does not vanish at the end of the window; transformed as it stands, its step would
put a tail falling as $1/\omega$ across the harmonic band, far above the harmonics.
$\dot j$ vanishes with the field at both ends. Where the provider returns the total
acceleration, $\dot j$ is that; otherwise it is the spectral derivative of the
returned current.

#### 4.4 Sampling without refining the driver's grids

The driver's grids resolve the driver. The harmonic field has $10^2$ to $10^3$ times
the frequency and, where the driver's wave front is curved, that many times the
transverse phase gradient. Three devices keep the cost of the harmonic band small
and leave the driver's grids as they are.

**Time.** The atoms are driven on a lattice of spacing $\delta t_a=T/M$, with $T$ the
time window of the run, on which the driver is evaluated by exact trigonometric
interpolation of its band-limited spectrum. The harmonic band's frequencies are a
contiguous subset of the comb $2\pi k/T$, and the band is held as that many complex
amplitudes, a few thousand for 100 eV of bandwidth in a 100 fs window. The Nyquist
frequency of the atomic lattice must exceed $1.5\,\omega_b$ and the classical
cut-off at the highest intensity of the launch, $I_p+3.17\,U_p$, by the same factor.
An atom emits above any chosen band, so an **alias monitor** measures the power of
$\dot j$ in the upper third of its lattice band at every source evaluation and stops
the run above a tolerance.

**Radius.** The response of an atom is equivariant under translation in time. For any
functional $\mathcal R$ that maps the field at an atom to its current,

$$\mathcal R\big[E(\cdot-\tau)\big](\omega)=e^{i\omega\tau}\,\mathcal R[E](\omega).\tag{5}$$

This is exact for the SFA and for the TDSE. Define the **local delay** of the driver
as its phase delay at the reference frequency of the grid,
$\tau(r,z)=\arg\tilde E_d(r,\omega_0,z)/\omega_0$, unwrapped in $r$ and $z$, which
the driver's grids resolve. The source at a set of **atom nodes** $r_j$ is factored
as $\tilde J_j=e^{i\omega\tau_j}B_j$, the smooth factor $B_j(\omega)$ is interpolated
in $r$, and the source on the harmonic band's own radial nodes is
$e^{i\omega\tau(r)}B(r,\omega)$. A curved wave front is a delay
$r^2/2cR_c$ and is removed exactly: 20 rad across a 50 µm beam with $R_c=30$ mm at
13.5 nm, where the driver's own phase varies by half a radian. What remains in $B$
is the intrinsic phase of the dipole, $-\alpha_qI(r)$, with
$\alpha\approx1\times10^{-14}$ rad cm²/W for the short path,
$24\times10^{-14}$ for the long path and $14\times10^{-14}$ at the cut-off at 800 nm
[14], scaling as $\lambda^3$. The spacing of the atom nodes is checked against the
measured phase of $B$ between neighbours (one radian by default), so the count of
atoms follows the physics of the dipole and not the wave front. The harmonic band's
radial grid is a Hankel grid of $N_x$ nodes on a radius $R_x$ no larger than the
driver's, sized from $\max(\omega\,|\partial_r\tau|+|\partial_r\arg B|)$ of the
launch and watched during the run by the power in the upper fifth of its transverse
spectrum.

**Distance.** In (3) the source in the interaction picture,
$e^{-\Lambda(s)}\tilde S(z+s)$, rotates at the phase mismatch of §4.11, and a
quadrature that samples it must resolve the coherence length, micrometres for a
strongly mismatched harmonic. The same factorisation removes the rotation. With
$\tau_0(z)$ the local delay averaged over the emitting region,
$\tilde S=C\,e^{i\omega\tau_0(z)}$ and $C$ changes on the scale on which the driver's
intensity and shape change. Between two **source planes** $\tau_0$ and the column
density are taken linear in $s$ and $C$ linear (or quadratic through three planes),
and the integral in (3) is done in closed form:

$$e^{\Lambda(h)}\!\int_0^he^{-\Lambda(s)}\,\tilde S(z+s)\,ds
=e^{i\omega\tau_0(z+h)}\big[h\,\varphi_1(\lambda h)\,C_0+h^2\varphi_2(\lambda h)\,C_1\big],
\qquad\lambda=\Lambda'-i\omega\tau_0',\tag{6}$$

for $C(s)=C_0+C_1s$, with $\varphi_1(x)=(e^x-1)/x$ and
$\varphi_2(x)=(e^x-1-x)/x^2$. The imaginary part of $-\lambda$ is the local phase
mismatch for that $(k_\perp,\omega)$ and its real part the absorption coefficient
of the amplitude, half that of the intensity: (6) is the phase-matching integral of
a slab,
done exactly, and a step may span many coherence lengths while $C$ changes little.
The spacing of the source planes is controlled by the change of $C$: the difference
between the linear and quadratic forms is the error estimate, with its own
tolerance, and it bounds the driver's step from above. The driver's own error norm
does not see the harmonic band (#259) and is not asked to.

#### 4.5 The strong-field-approximation source

This section is in Hartree atomic units, with the electron's charge $-1$, the field
$\mathcal E(t)$ along the axis of polarisation and the vector potential
$A(t)=-\int^t\mathcal E\,dt'$. The dipole in SI is $D=-e\,a_0\,x$.

**The integral.** An electron in the ground state, of ionisation potential $I_p$ and
amplitude $a(t)$, coupled by $\mathbf r\cdot\boldsymbol{\mathcal E}$ to continuum
states that feel the field and not the ion, has the amplitude
$b(\mathbf v,t)=-i\int^tdt'\,a(t')\,\mathcal E(t')\,d(\mathbf p+A(t'))\,
e^{-iS(\mathbf p,t,t')}$ at velocity $\mathbf v=\mathbf p+A(t)$, with
$S=\int_{t'}^t[(\mathbf p+A)^2/2+I_p]\,dt''$ and $d(\mathbf k)=\langle\mathbf k|x|0\rangle$.
The expectation of the coordinate, with the continuum–continuum part dropped, is the
Lewenstein integral [11]. The integral over $\mathbf p$ is done by stationary phase at
$p_s=-\tau^{-1}\int_{t-\tau}^tA\,dt''$, the momentum of the electron that returns
after an excursion $\tau=t-t'$:

$$x(t)=-i\int_0^\infty d\tau\Big(\frac{2\pi}{i\tau}\Big)^{3/2}
d^*(k_r)\;\mathcal E(t-\tau)\,d(k_b)\;e^{-iS(t,\tau)}\;
\mathcal A(t,\tau)\,C_\mathrm{ion}\,W(\tau)+\mathrm{c.c.},\tag{7}$$

$$k_r=p_s+A(t),\quad k_b=p_s+A(t-\tau),\quad
S=I_p\tau+\tfrac12\!\int_{t-\tau}^tA^2\,dt''-\tfrac12p_s^2\tau.$$

With the running integrals of $A$ and $A^2$ each pair $(t,\tau)$ costs a fixed number
of operations. The integrand vanishes as $\tau^{1/2}$ at $\tau\to0$ for a dipole odd
in $k$, and no regularisation is used. The integral over $\tau$ is done numerically
and not by stationary phase: the waveforms of a propagation are arbitrary, and the
cut-off, where two stationary points merge, is then uniform. The factors
$\mathcal A$, $C_\mathrm{ion}$ and $W$ are one in the plain model.

**The model dipole** is the hydrogen-like $d(k)\propto k/(k^2+2I_p)^3$ with the
normalisation of the 1s state, for every gas. It fixes the shape of the wave packet
that returns. Its absolute scale and its dependence on photon energy are then
replaced by the three corrections that follow.

**Depletion.** $\mathcal A(t,\tau)=p_Z(t-\tau)\exp[-\tfrac12\int_{t-\tau}^tw_Z\,dt'']$
for an emitter of charge $Z$: its population when the electron leaves, times the
decay of the amplitude of its ground state until the electron returns, with $w_Z$ its
ionisation rate. For the neutral this is $\sqrt{p_0(t)\,p_0(t-\tau)}$, the product of
amplitudes, not of populations.

**The ionisation step.** The rate at which (7) removes electrons from the ground
state is not the atom's: it lacks the Coulomb correction to the tunnelling exponent's
prefactor and it knows nothing of the barrier-suppression regime [14], [26], [27].
$C_\mathrm{ion}(|\mathcal E(t-\tau)|)=\sqrt{w_\mathrm{cal}/w_\mathrm{SFA}}$
renormalises each ionisation event: $w_\mathrm{cal}$ is optmat's calibrated rate for
the field at the time of birth and $w_\mathrm{SFA}$ the quasi-static rate of the
model itself, tabulated once per gas from (7)'s own ionisation amplitude. This is the
normalisation of the returning wave packet in the quantitative rescattering theory
[14], applied half-cycle by half-cycle so that it follows a field that changes from
one cycle to the next. It is an approximation of this SEP, exact only where the rate
correction varies slowly with the field, and its error at Keldysh parameters above
one is an open question (Q5) that the anchoring of §4.7 measures.

**Recombination.** The spectrum of (7) is multiplied by
$Q(\omega)=d_\mathrm{rec}(\omega)/d(k_\omega)$, $k_\omega=\sqrt{2(\omega-I_p)}$: the
ratio of the atom's complex photorecombination dipole to the model's. This is the
quantitative rescattering factorisation [29], [14], [30]. It restores the Cooper
minimum of argon and the fall of the plateau towards high energy, which a plane wave
gets wrong by up to two orders [28]. $d_\mathrm{rec}$ comes from optmat (§6.6): its
magnitude from the measured partial photoionisation cross-section by detailed
balance, its phase from calculation. Where optmat has none the acceleration form of
the model dipole is used [26] and the run records the weaker choice. $Q$ is tapered
to one below $I_p$.

**The excursion window** $W(\tau/T_\mathrm{loc})$ selects quantum paths, with
$T_\mathrm{loc}$ the period at the centroid of the driver's spectrum at that node,
not the nominal period of the launch. Three settings are defined: all returns to a
stated number of periods; the first return, flat to one period; and the short path,
flat to 0.70 periods and zero at 0.85, which keeps the cut-off, whose excursion is
0.65 periods. The long path is over-weighted by the model [31], so the short-path
window is the default for a design calculation and the first-return window the
choice when the divergent, long-path emission is itself of interest.

**Ions.** The source is the sum of (7) over the charge states present, each with its
ionisation potential, its population and its rate from the rate equations of §4.9,
and with the dipole of the hydrogen-like ion of that potential. An open-shell ion is
treated as its statistical average. Emission from ions is the cut-off extension of
ultraviolet-driven sources [3].

**Range.** The corrected model is expected to hold for the plateau and the cut-off
above the ionisation potential, at Keldysh parameters below about one and fields
below about twice the barrier-suppression field, for one dominant quantum path.
Each limit is checked at translation and reported as a warning with the measured
value. Outside them the source still runs, and its results are labelled unqualified.

#### 4.6 The TDSE source

At a source plane the driver's waveform at each atom node is handed to the atomic
provider as one row of a batch. Each atom starts in its ground state and sees the
whole pulse, so nothing is carried from plane to plane. The provider returns the
total current of one atom on the atomic lattice (§3.4), and (4) makes the source of
it. For an atom with a p valence shell the provider's model fixes how the magnetic
sublevels are summed and counted. No scale factor is applied to a harmonic source:
the `remainder_scale` of the driver's response has no counterpart here, and a model
whose yield is known to be low is reported as such, with its calibration evidence,
not corrected.

In a **one-way** run the driver is propagated with the rate models and the atoms are
spectators of it. The ionisation that shaped the driver is then not the ionisation of
the atoms that emit. The run compares the two at every plane, the norm that has left
each atom against the ionised fraction of the rate equations at the same node, and
reports the ratio; beyond a tolerance it warns that the driver and the source
disagree about the plasma. Planes are independent in a one-way run and can be
evaluated in any order and on several devices.

#### 4.7 Anchoring an SFA run to the TDSE

At chosen nodes and planes of an SFA run the TDSE source is evaluated on the same
waveforms and the complex ratio
$\rho(\omega)=\tilde J^\mathrm{TDSE}/\tilde J^\mathrm{SFA}$ is formed. Its summary
is reported with the run: the ratio of the powers in bands of photon energy, the
spread of $\arg\rho$ within each band, and their variation over the nodes. A ratio
that is flat in modulus and phase over the emitting region means that the SFA run
has the right phase matching and a known scale; a ratio that varies means it does
not, and says where. This is the measurement asked for in §3.3. Optionally the ratio,
smoothed in photon energy and interpolated between the anchors in the local peak
intensity, multiplies the SFA source. That use is admitted only with the short-path
window, because the two models weight the paths differently and their ratio is not
smooth where two paths interfere, and its result is labelled "anchored", not
absolute.

#### 4.8 TDSE-driven propagation in free space

The TDSE response of a capillary mode (SEP 12, SEP 19) evaluates atoms at a few radii
of one mode shape. On the radial grid every node has its own waveform, and the
response is evaluated node by node, with three rules that bound the cost.

- **The active region.** Atoms are solved at the nodes where the peak field of the
  current plane exceeds a threshold $E_\mathrm{act}$. Elsewhere the nonlinear
  response is the cubic term that the response's Kerr policy implies: optmat's, or
  the model's own measured coefficient for a policy that keeps the model's cubic
  part. $E_\mathrm{act}$ is set at translation so that the remainder of the atom
  beyond that cubic term, measured on a ladder of field scales, is below a tolerance
  of the cubic term itself. The active region is a small part of the grid: a beam of
  30 µm radius on a grid of 2 µm spacing has 20 to 40 active nodes.
- **One evaluation serves both bands.** The current of each atom gives the driver's
  source, $N_\mathrm{at}\,\mathcal P_d\,[\,j_\mathrm{tot}-j_1\,]$ with the cubic
  policy, exactly as in SEP 12, and the harmonic source (4). The harmonic band costs
  no further atomic work.
- **One evaluation per step.** The response is admitted with `Multistep()` alone, as
  in the capillary, and the source planes of §4.4 are its accepted steps.

The first-order current $j_1$ is subtracted in the driver band only, where the atoms
are driven. The model is then self-consistent for the driver in the sense of §3.2:
the ionisation, the plasma current, the loss, the Kerr response beyond the cubic
policy and the depletion of the emitters are the atom's. It is one-way for the
plateau harmonics, in the sense of §4.1.

#### 4.9 Multiple ionisation in the rate-based driver

For a driver propagated with rate models the populations of the charge states at
each node obey $\dot p_Z=w_{Z-1}p_{Z-1}-w_Zp_Z$, with $w_Z$ the rate of the ion of
charge $Z$ from optmat for the field at that time, and the electron density is
$N_e=N_\mathrm{at}\sum_ZZ\,p_Z$. The plasma current and the ionisation loss of
`PlasmaResponse` take $N_e$ and the sum of the losses of the stages; the cubic
response is that of the neutral weighted by $p_0$, plus that of the ions where optmat
has it. The populations feed the SFA source (§4.5) and the harmonic band's
time-dependent index (§4.2). The first stage alone is today's model, and a run
without the higher stages is unchanged.

#### 4.10 The detector plane

At the end of the target the harmonic band is a `FieldPlane` and is carried on by
`transport`: through vacuum to the far field; through a column of residual gas,
which multiplies the spectrum by $\exp[i(\omega/c)\,a\int N\,dz]$; through an
aperture; through a filter, whose complex transmission is that of a thin film of
optmat's material with its oxide layers; and off a mirror with optmat's reflectance.
The spectral fluence of a real field in vacuum is

$$F(r,\omega)=\frac{\varepsilon_0c}{\pi}\,\big|\tilde E_x(r,\omega)\big|^2,\qquad
\omega>0,\tag{8}$$

in J m⁻² per rad/s. The photon number per pulse and unit angular frequency is
$\hbar^{-1}\omega^{-1}\!\int F\,dA$ over the detector's area, the photon flux that
times the repetition rate, and the conversion efficiency the energy of a harmonic,
or of a stated bandwidth, over the energy of the launched driver.

#### 4.11 Phase matching: formulae and diagnostics

**The mismatch.** For the harmonic of order $q$ of a carrier $\omega_0$ the phase of
the source advances as $q$ times the driver's phase plus the dipole phase, and the
free harmonic as its own wave number. Their difference on the axis is

$$\Delta k=\underbrace{q\frac{\omega_0}{c}\,N_0\,(1-\eta)\,\Delta a}_{\text{neutral gas}}
\;-\;\underbrace{q\frac{\omega_0}{c}\,N_0\,\eta\,\frac{r_e\lambda_0^2}{2\pi}
\Big(1-\frac1{q^2}\Big)}_{\text{plasma}}
\;+\;\underbrace{q\,\partial_z\phi_g}_{\text{geometry}}
\;-\;\underbrace{\alpha_q\,\partial_zI}_{\text{dipole}},\tag{9}$$

with $\Delta a=a(\omega_0)-\operatorname{Re}a(q\omega_0)$ the difference of the
refractivities per atom, $\eta$ the ionised fraction and $\phi_g$ the geometric
phase of the driver: $-\arctan(z/z_R)$ for a Gaussian focus and
$-u_{11}^2c\,z/(2\omega_0a^2)$ for the lowest mode of a capillary of bore radius $a$.
The coherence length is $\pi/|\Delta k|$ and the absorption length
$L_\mathrm{abs}=1/(N_0\sigma)$. The first two terms cancel at the **critical
ionisation**

$$\eta_c=\Big[1+\frac{r_e\lambda_0^2}{2\pi\,\Delta a}\Big(1-\frac1{q^2}\Big)\Big]^{-1},\tag{10}$$

and in a capillary the three first terms cancel at the density
$N_0\,[(1-\eta)\Delta a-\eta\,(1-q^{-2})\,r_e\lambda_0^2/2\pi]
=u_{11}^2\lambda_0^2/(8\pi^2a^2)$ [41], [42].

**Build-up in one dimension.** The field of the harmonic at the end of a target of
length $L$ is

$$E_q(L)\propto\int_0^LN_0(z)\,d_q(z)\,
\exp\Big[i\!\int_0^z\!\Delta k\,dz'-\frac12\!\int_z^L\!N_0\sigma\,dz'\Big]dz,\tag{11}$$

with $d_q$ the amplitude of the atomic source at the local intensity. For a uniform
medium and constant $\Delta k$ this is the formula of Constant et al. [43], with its
conditions $L>3L_\mathrm{abs}$ and $L_\mathrm{coh}>5L_\mathrm{abs}$ for half of the
asymptotic yield; with a density, a mismatch and an absorption linear in $z$ it is
the extension of Major and Varjú [44]; and the analysis of Weissenbilder et al. [45]
is (9) to (11) for a Gaussian focus with the ionisation at the peak of the pulse.
The tools of §5.5 evaluate (9) to (11) for any `ZProfile`, with optmat's
refractivities and rates and no fitted constant.

**Diagnostics of a finished run.** A propagation makes the approximations of (9)
unnecessary. From (2), the power of the harmonic band changes as

$$\partial_z\big|\tilde E_x\big|^2=
-2\operatorname{Re}\Big[\tilde E_x^*\,\frac{\omega\,\tilde J_x}{2\varepsilon_0c^2k_z^{(0)}}\Big]
-\frac{2\omega}{c}\operatorname{Im}(n)\,\big|\tilde E_x\big|^2,\tag{12}$$

for each $(k_\perp,\omega)$. The first term, the **gain density**, is positive where
the source adds to the field and negative where it takes from it. Integrated over
$z$ with the absorption it is the yield exactly, so its map over $(r,z)$ and photon
energy shows where a harmonic was made and where it was lost. The phase of the
source against that of the field it drives gives the local mismatch and the
coherence length directly, with no model of the dipole phase or of the reshaped
driver: this is how the phase matching of the overdriven regime has been analysed in
the calculations that prompted this SEP [2], [5].

**Scale invariance.** The paraxial equations of the driver and of the harmonic
field, with a response that is local in space, are unchanged when every transverse
length is multiplied by a factor $s$, every length along the axis by $s^2$ and every
density by $s^{-2}$, with the launched energy multiplied by $s^2$; the harmonic
energy then scales as $s^2$ and the efficiency is invariant [46]. This holds for
every source of this SEP and is the strongest test of the whole chain (§7).

#### 4.12 What each mode may claim

| Mode | Driver response | Harmonic source | Claim |
|---|---|---|---|
| Design tools | none | formula (11) | Trends and the orders of magnitude of lengths and pressures |
| SFA | rate models | SFA (§4.5) | Relative: shape, phase matching, beam and time structure, parameter dependence |
| SFA, anchored | rate models | SFA times the measured ratio (§4.7) | The above, with a scale measured at the anchors; labelled "anchored" |
| TDSE, one-way | rate models | atoms (§4.6) | Absolute source on a driver whose plasma is a rate's; the disagreement is reported |
| TDSE-driven | atoms | the same atoms | Absolute, with the provider's recorded error for the atom and the budget of §7.4 |
| Harmonic feedback | atoms driven by both bands | the same atoms | Research status (phase 10) |

"Absolute" means that no quantity in the chain is scaled to data and that each
approximation has a recorded bound: the one-way split (§4.1), the first-order medium
term (§4.2), the sampling monitors (§4.4), the provider's convergence record for the
atom, and the uncertainty of optmat's refractivities.

### 5. Proposed interface

The names below are proposals; phase 2 fixes them. Everything new is in one
subpackage, `solprop.hhg`, with the design tools re-exported from `solprop.tools`.
Lengths and wavelengths are in metres, as everywhere; a harmonic is named by its
wavelength, and the readers return angular frequency and photon energy in joules,
with `constants.EV` for those who think in electronvolts.

#### 5.1 A run

The entry points `prop_free` and `prop_capillary`, and the `Simulation` constructors
behind them, gain one keyword, `harmonics`.

```text
from solprop import hhg

jet = PiecewiseLinear.from_stages(...)                 # pressure along z, bar
band = hhg.HarmonicBand(wavelength_limits=(8e-9, 50e-9))
out = prop_free(
    grid, RadialGrid(radius=400e-6, n_r=256),
    SpatialMedium("He", pressure=jet),
    [KerrResponse(), PlasmaResponse(stages=2)],
    pulse,
    settings=settings,
    harmonics=hhg.Harmonics(band, source=hhg.SFASource()),
)
h = out.harmonics
h.claim                                                 # "relative"
h.energy(wavelength_limits=(13.3e-9, 13.7e-9))          # J against z: the build-up
plane = h.field_plane()                                 # the band at the exit
```

A TDSE-driven run names the response once and takes the harmonic source from it:

```text
response = TDSEGasResponse(target="helium", model="sae", basis=..., ...)
out = prop_free(grid, space, medium, [response], pulse, settings=settings,
                harmonics=hhg.Harmonics(band, source=hhg.ResponseSource()))
```

#### 5.2 The records

- **`hhg.HarmonicBand(wavelength_limits, *, radius=None, n_r=None, guard=1.5)`**.
  The band's shortest and longest wavelengths. The long limit may not exceed the
  wavelength of the ionisation threshold of the gas unless stated, and never that of
  its first resonance. `radius` and `n_r` are the band's radial grid; left as `None`
  they are sized from the launch (§4.4) and recorded. `guard` is the factor by which
  the Nyquist frequency of the atomic lattice exceeds the band.
- **`hhg.Harmonics(band, source, *, sampling=None, populations="auto",
  anchoring=None, planes=None)`**. `source` is one of the three below, or
  `"deferred"`, which saves the source planes of the driver and computes nothing
  (§5.3). `populations` switches the time-dependent index of §4.2: `"auto"` turns it
  on when the ionised fraction passes 1 % anywhere. `planes` names the positions at
  which the band is saved, as `field_planes` does for the driver.
- **`hhg.SourceSampling(node_phase=1.0, plane_rtol=1e-3, alias_tolerance=1e-6,
  max_plane_spacing=None)`**. The monitors of §4.4: the largest phase step of the
  factored source between atom nodes, in radians; the tolerance of the source-plane
  controller; the share of power admitted in the upper third of the atomic band.
- **`hhg.SFASource(*, recombination="tabulated", ionisation="calibrated",
  excursion="short", charge_states=1)`**. `recombination` is `"tabulated"`
  (optmat's dipole, §4.5), `"acceleration"` or `"model"`; `ionisation` is
  `"calibrated"` or `"model"`; `excursion` is `"short"`, `"first_return"` or a
  number of periods. `SFASource(recombination="model", ionisation="model",
  excursion=1.25)` is the plain Lewenstein source of the published codes, kept for
  comparison with them.
- **`hhg.TDSESource(target, *, model, basis, max_atomic_step, calibration,
  atomic_window="auto", execution=None)`**. Atoms as spectators of a rate-based
  driver (§4.6). The fields are those of `TDSEGasResponse` with the same meanings;
  there is no Kerr policy and no scale.
- **`hhg.ResponseSource()`**. The harmonic source of the run's own
  `TDSEGasResponse` (§4.8). Refused when the run has none.
- **`hhg.Anchoring(source, *, nodes=3, planes=5, apply=False)`**. A `TDSESource`
  evaluated at that many nodes of that many planes of an SFA run (§4.7).
- **`PlasmaResponse(stages=1)`**. The number of ionisation stages of §4.9, limited to
  those optmat has rates for.
- **`TDSESampling(active_tolerance=1e-3)`**. The tolerance that sets the active
  region of §4.8 on a spatial grid. It has no effect in a capillary.

#### 5.3 Deferred sources

`hhg.generate(out, source, *, anchoring=None, execution=None, output=None)` computes
the harmonic band of a finished run that was made with `source="deferred"`, from its
saved source planes, with any one-way source. Several sources can then be compared
on one driver, and the planes of a `TDSESource` can be spread over several devices or
nodes. A `ResponseSource` cannot be deferred.

#### 5.4 Results and the detector

`out.harmonics` holds the band, its grids, the saved planes and the statistics of
every source plane: the energy in the band and on the axis, the monitors, and the
anchors.

- `field_plane(z=None)` returns the band as a `FieldPlane`, which `transport` and
  every element of SEP 31 accept.
- `energy(...)`, `spectrum(...)` and `beam(...)` give the build-up along z, the
  spectral fluence (8) and the near-field profile.
- `gain(...)` and `mismatch(...)` give the gain density (12) and the local phase
  mismatch on $(r,z)$ for a band of wavelengths.
- `budget` lists the recorded error terms of §7.4; `claim` is one of `"relative"`,
  `"anchored"`, `"absolute"` and `"research"` (§4.12).

For the path to the detector:

- `hhg.GasPath(gas, *, column=None, pressure=None, length=None)` and
  `hhg.Filter(material, thickness, *, oxide=None)` are transport elements;
- `hhg.photon_number(plane, *, wavelength_limits)`,
  `hhg.photon_flux(plane, *, repetition_rate, wavelength, bandwidth)`,
  `hhg.conversion_efficiency(plane, launched_energy, ...)` and
  `hhg.temporal_profile(plane, *, wavelength_limits)` read a plane. They refuse to
  return absolute numbers for a plane whose claim is `"relative"` unless
  `relative=True` is passed, and then return values normalised to their maximum.

#### 5.5 Design tools

Functions of `solprop.tools`, in the style of `capillary_params`: they take a gas,
SI quantities and keywords, and return a frozen record or an array. None runs a
propagation.

| Function | Returns |
|---|---|
| `hhg_params(gas, pressure, *, wavelength, intensity, fwhm, harmonic_wavelength, ...)` | One record: ponderomotive energy, Keldysh parameter, cut-off, barrier-suppression intensity, ionised fraction at the peak and after the pulse, critical ionisation, refractivities, absorption cross-section and length, each term of (9), coherence length, dipole-phase coefficients |
| `xuv_index`, `absorption_length`, `gas_transmission` | The complex index, $L_\mathrm{abs}$ and the transmission of a column or of a `ZProfile` |
| `filter_transmission(material, thickness, wavelength, *, oxide=None)` | The transmission of a foil |
| `critical_ionisation`, `critical_intensity` | (10), and the peak intensity at which a pulse of given duration reaches it [47] |
| `phase_mismatch`, `coherence_length` | (9), term by term, on the axis of a focus or in a capillary mode |
| `phase_matching_pressure(radius, gas, *, wavelength, harmonic_wavelength, ionisation)` | The capillary pressure at which (9) vanishes [41] |
| `harmonic_buildup(profile, gas, *, ...)` | (11) along a `ZProfile`: amplitude and yield against z |
| `optimal_target(gas, *, ...)` | The pressure and length, or pressure and focus position, that maximise (11), as a map |
| `scale_target(..., factor)` | The scaled set of parameters of §4.11 [46] |
| `dipole_phase(gas, *, wavelength, intensity, harmonic_wavelength, path)` | $\alpha_q$ from the classical action of the model of §4.5 |

#### 5.6 Composition and refusals

- **Routes.** The harmonic band exists on the radial grid (phases 2 to 7), inside a
  capillary bore with a modal driver (phase 6), and on the Cartesian and line grids
  with an SFA source (phase 8). Elsewhere `harmonics` is refused by name.
- **Steppers.** With a `TDSEGasResponse`, `Multistep()` only, as today. With rate
  models any stepper; the source planes are then the accepted steps thinned or
  bounded by the plane controller.
- **Backends.** `numpy_ref` and native CPU, at parity, for a phase to be final.
  Device builds are a later step for the SFA kernel; the atomic provider chooses its
  own device through `TDSEExecution`, as today.
- **Scans, resume and snapshots** work as for any run: the harmonic band is part of
  the state that a snapshot holds.
- **Refused:** a band that reaches below the first resonance of the gas; an atomic
  lattice whose Nyquist frequency is below the guard; a `TDSESource` for a model
  with no harmonic qualification in the provider's record, unless
  `calibration` marks it unqualified, when a `TDSEUnqualifiedModelWarning` is
  raised instead; `populations` with a gas whose ions optmat lacks; a mixture as the
  emitting gas (the buffer gas of a mixture may absorb, and does); a field that is
  not linearly polarised; an envelope grid.

### 6. Implementation strategies

#### 6.1 Structure

The work belongs to three layers (architecture.md §3). **Physics:** the records of
§5, the SFA model, the design tools and the readers. **Translation:** the band's
grids, the tables of $a_s(\omega)$, the plans of the SFA kernel and of the atomic
provider, the monitors. **Backends:** the harmonic march, the SFA kernel and the
interpolation of §4.4.

One object is central: the **source plane**, the driver's field at the atom nodes of
one position, with its local delays, its populations and its position. Everything
downstream consumes source planes and nothing else: the SFA kernel, the atomic
provider's plan, the anchoring, and the harmonic march. Two options follow for how
the planes are produced and used.

- **Option A, in the march.** The harmonic band is an auxiliary evolving state of
  the driver's march, advanced at each accepted step.
- **Option B, after the march.** The driver saves source planes and a separate
  march integrates the band.

Both are needed: B is the only form that lets several sources share a driver and
spreads a one-way TDSE over devices, and A is the only form in which the TDSE-driven
source exists, since the atoms are solved inside the driver's step. The recommended
design is one harmonic march that consumes a stream of source planes and does not
know where they come from. In A the stream is the driver's accepted steps, in
process; in B it is a file. The march, the monitors and the results are then one
implementation, verified once.

#### 6.2 The kernel contract

Three additions, each through the extension procedure of the kernel contract (§10
there) with its frozen tables:

1. **An auxiliary evolving state,** the first of its kind: the harmonic band's
   spectrum on its grids, advanced by (3) and (6), saved in snapshots and planes.
2. **A source-plane event** of the march: at an accepted step the backend hands out
   the driver's field at the atom nodes. The TDSE response already does this for a
   capillary's quadrature nodes; the event generalises it and gives it a controller
   that can bound the step.
3. **The TDSE source on the spatial route** (`SpatialRoute` with a TDSE source,
   refused today), with the active region and the cubic closure outside it.

The SFA kernel is a response that produces a source for the auxiliary state and
none for the driver. It is the "memory response of the fused time-domain column" the
roadmap foresaw, with one difference: its lattice is the atomic lattice of §4.4, not
the driver's.

#### 6.3 Backends

`numpy_ref` first for every phase: it is the oracle, and nothing here is hard in
NumPy. On native CPU three kernels are new: the SFA integral, a double loop over $t$
and $\tau$ with running integrals, threaded over atom nodes and vectorised over
$\tau$; the delay-factored interpolation; and the harmonic march, which reuses the
dense Hankel transform. The provider's worker process and handshake (SEP 49) are
used as they are, with larger batches. The SFA integral is a good candidate for a
device kernel, and the phases leave that to a later step.

#### 6.4 Expected cost

The figures are estimates from operation counts and from the provider's performance
record (§3.4). None is measured in solprop.

| Part | Count | Estimate |
|---|---|---|
| Harmonic march | a few Hankel transforms of $N_x\times N_\omega$ per plane; $200\times4000$ | Under a second a plane on one core; negligible in every mode |
| SFA source | $N_t\times N_\tau$ per atom; $10^4\times300$ for 800 nm to 150 eV in a 100 fs window | About 0.1 s an atom on one core; $3\times10^4$ atoms (100 nodes, 300 planes) in minutes on a workstation |
| TDSE source, helium SAE | one batch of 20 to 60 atoms per plane | 1 s (coarser preset) to 8 s (strong-field preset) an atom on one data-centre GPU; 200 planes of 40 atoms in 2 to 18 hours |
| TDSE-driven | the same atoms, already paid for | The cost of the driver's TDSE response on the radial grid, as the line above |

The design target, set with the maintainers, is that a flagship TDSE-driven helium
run fits **one data-centre GPU for about a day**, and that an SFA run takes minutes
to an hour on a workstation. Memory is not a constraint: the band is tens of
megabytes and the provider's tables a few gigabytes for a hundred atoms.

#### 6.5 Longer driving wavelengths

At fixed intensity and pulse duration the cut-off grows as $\lambda^2$, the
excursion as $\lambda$ and the dipole phase as $\lambda^3$. For the SFA source the
samples in $t$ and in $\tau$ grow as $\lambda^2$ and $\lambda^3$, so an atom costs
about 60 times more at 1.8 µm than at 800 nm; the atom nodes grow with the dipole
phase, by up to an order of magnitude for the long path and little for the short.
An SFA run at 1.8 µm therefore remains a workstation calculation. For the TDSE the
number of angular momenta grows with the peak vector potential, the provider has no
recorded convergence beyond 800 nm, and whether its absorbing boundary keeps the
radial box fixed as the quiver radius grows is not established. The phases therefore
qualify 400 to 1030 nm and leave 1.5 µm and beyond to the provider's qualification
(§6.7, R4), after which nothing in solprop changes.

#### 6.6 What this SEP needs from optmat

To be raised as one optmat proposal, coupled to this SEP (optmat's
`docs/wanted.md` procedure). solprop adds no data and no rate formula of its own.

- **O1. A registry-grade complex index of the rare gases** from the first resonance
  to the soft X-ray, as a refractivity per atom, vectorised over $10^4$
  frequencies, with its uncertainty and an explicit statement of where it is not an
  absorption model. Needed by phase 1.
- **O2. Thin films:** the optical constants of the usual filter materials
  (aluminium with its oxide, zirconium, tin, indium, titanium, silicon, silicon
  nitride, beryllium, carbon and polymers), the transmission of a film with surface
  layers, and the reflectance of a mirror at grazing incidence. Needed by phase 2.
- **O3. Higher ionisation stages:** the ionisation potentials and rate models of the
  ions of helium, neon and argon, with the same calibration policy as the first
  stage. Needed by phase 4.
- **O4. The optics of ions:** the refractivity and photoabsorption of the same ions
  in the harmonic band (hydrogen-like He⁺ exactly), and their polarisability and
  cubic response at the driver. Needed by phase 4.
- **O5. Photorecombination dipoles:** the complex dipole of the valence shell of
  helium, neon, argon, krypton and xenon against photon energy, its magnitude tied to
  measured partial cross-sections. Needed by phase 3; without it the SFA source runs
  with the acceleration form.

#### 6.7 What this SEP needs from the atomic provider

To be raised as proposals in the provider's repository, in step with the phases.

- **R1. A qualified harmonic output of the response plan** for SAE helium: the total
  current or the total acceleration of each row on the atomic lattice, with recorded
  convergence of the complex spectrum in the harmonic band (not of the current as a
  whole, whose error is dominated by the fundamental), for 400, 515, 800 and
  1030 nm, in presets indexed by wavelength and peak vector potential. Needed by
  phase 5.
- **R2. Batches of tens to hundreds of rows** in one call on a device, which the
  provider's record shows but solprop has not used. Needed by phase 5.
- **R3. Neon and argon:** SAE presets with the sublevel sum and the electron count
  stated, or the argon configuration-interaction model qualified in the harmonic
  band, including the Cooper minimum. Needed for those gases in phases 5 to 7.
- **R4. Wavelengths beyond 1030 nm,** to 1.8 µm first. Needed by §6.5 only.
- **R5. The harmonic content of the correlated helium model,** whose ionisation is
  right to a few per cent where the SAE atom's is not: a closed total current, or an
  acceleration-form observable, qualified above the threshold. Wanted for the
  absolute claim of phase 7 in helium.
- **R6. Ionic targets,** He⁺ first. Needed by phase 9.
- **R7. A first-order response valid above the ionisation threshold.** Needed by
  phase 10 only.

#### 6.8 Cost in code and dependencies

**Estimates, to compare at Final.** About 4500 lines of source in Python and 3000 in
native code, 6500 of tests and 2500 of documentation, over the ten phases; phases 1
to 3 are about two fifths of it. The estimate is rough: nothing has been prototyped
inside the package.

**Dependencies.** None new. The atomic provider stays optional, and phases 1 to 4
do not use it.

### 7. Verification and validation

No test runs a full-length propagation. Analytic cases run on a few planes; chain
tests on targets a few steps long; comparisons with publications and experiments
are worked examples and recorded benchmarks, run outside the test suite.

#### 7.1 The harmonic band

| # | Case | Compared | Tolerance set by |
|---|---|---|---|
| V1 | A Gaussian harmonic beam diffracting in vacuum | Field against the closed form | Rounding, and the Hankel grid's aperture |
| V2 | Two density profiles of equal column, with absorption | Exit field | Rounding: (3) depends on the column alone |
| V3 | A prescribed plane-wave source with constant $\Delta k$ and absorption | Yield against the formula of [43], with steps of many coherence lengths | Rounding for constant amplitude; second and third order in the plane spacing for a varying one |
| V4 | The $q$-th power of a focused Gaussian beam as source | Far field and yield against the one-dimensional phase-matching integral with the Gouy phase | Quadrature of the reference |
| V5 | Any run | The $z$-integral of the gain density (12) against the change of the band's energy | The plane controller's tolerance |
| V6 | A population stepped in time | Transmission before and after against $e^{-N\sigma L}$ of each state | The slow-population assumption, stated |

#### 7.2 The sources

| # | Case | Compared | Tolerance set by |
|---|---|---|---|
| V7 | A waveform delayed by $\tau$; a waveform with its sign reversed | (5): the spectrum times $e^{i\omega\tau}$; the current with its sign reversed | Rounding (SFA); the provider's recorded tolerance (TDSE) |
| V8 | The SFA integral for a short pulse | Against direct integration over momentum without stationary phase, and for a monochromatic field against the series of [11] | The stationary-phase error, reported |
| V9 | Cut-off and dipole phase | The cut-off law of [11]; $\alpha_q$ for the short path, the long path and the cut-off against [48], [49], [14] | 5 % of the published values |
| V10 | The ionisation step | The model's own rate table against a direct evaluation; the depletion of a corrected source against optmat's rate | 1 % |
| V11 | SFA against the TDSE for helium, 400 to 1030 nm, $10^{14}$ to $10^{15}$ W/cm² | Power in bands of the plateau and cut-off; emission time against photon energy; the scaling with wavelength [1], [35] | Recorded, not asserted: this table is the stated range of the SFA source |
| V12 | Recombination | The Cooper minimum of argon in the corrected spectrum against optmat's cross-section and [28] | Position within the data's resolution |
| V13 | The TDSE source | Change of the source between the provider's presets; the alias monitor on an under-sampled lattice | The provider's record (R1) |

#### 7.3 The chain

| # | Case | Compared | Tolerance set by |
|---|---|---|---|
| V14 | A driver with a curved wave front and a steep dipole phase | The source on $N$, $2N$ and all atom nodes, with and without the delay factor | `node_phase`; the undelayed form must fail, to show the test has power |
| V15 | Scale invariance: two short targets with $s=1$ and $s=2$ | Efficiency and normalised spectra, for the SFA and for the TDSE source [46], [50] | The paraxial error of the smaller target |
| V16 | A wide beam in a uniform target | The band's yield against `harmonic_buildup` (11) | The plane-wave limit |
| V17 | Published design numbers | Critical ionisation, absorption cross-sections and the intensity window of [45] for argon and neon; the capillary pressures of [41], [42]; the formulae of [51] | The differences between optmat's data and each paper's, itemised |
| V18 | Published calculations | The neon-jet examples of the open program [16], on its published inputs, with the plain source of §5.2; an argon case of [19] | A comparison with the differences explained; no tolerance |
| V19 | Published measurements | Absolute flux of a visible-driven helium jet [2]; absorption-limited generation [52], [43]; the pressure curve of a capillary [42]; saturation with length in an overdriven target [7] | Reported with the budget of §7.4 |
| V20 | TDSE-driven on the radial grid | All nodes active against the default active region; the weak-field limit against a Kerr run with the same cubic term; the energy lost by the driver against the atoms' ionisation | `active_tolerance`; rounding; the provider's norm record |
| V21 | One-way against TDSE-driven where the rate model is good | Harmonic spectra and the ratio of §4.6 | Recorded |
| V22 | Every kernel | `numpy_ref` against native | Rounding-level parity, by the rules of SEP 25 |
| V23 | A capillary | The band in the bore against the band in free space for the same driver field; per-node atoms against the field-scale nodes | The bore's Fresnel number; `node_phase` |

Benchmarks are recorded on short windows by the rules of
[benchmarking.md](../benchmarking.md): the SFA kernel per atom, the harmonic march
per plane, and a source plane of forty atoms end to end.

#### 7.4 The error budget of an absolute result

Each term is computed or looked up by the run and listed in `out.harmonics.budget`:
the one-way split (bounded by the conversion efficiency, measured in phase 10); the
first-order medium term (§4.2); the three sampling monitors (§4.4); the active
region (§4.8); the provider's recorded convergence and its model error for the atom
(the ionisation yield above all); the uncertainty of optmat's refractivities and of
the filter data; and the linear polarisation and symmetry assumed. A result is
labelled absolute only when every term is present.

### 8. Documentation

- **A new guide chapter,** `docs/guide/hhg/`: the model and its two bands; the
  sources and what each may claim; gas targets; the detector and photon flux; the
  design tools; a page on validity that carries the tables of V11 and §7.4.
- **Extended pages:** [the TDSE response](../../guide/media/tdse.md) (free space,
  the active region), [the free-space model](../../guide/free-space/model.md),
  [design tools](../../guide/workflows/design-tools.md),
  [coupling](../../guide/workflows/coupling.md) (the detector elements), the
  [kernel contract](../kernel-contract.md), and the Luna differences page.
- **Worked examples** in the gallery: a design study with the tools alone; an SFA
  run of a jet with its gain map; an anchored run; a capillary; and, as long
  tutorials outside the gallery's time budget, the TDSE-driven flagship and the
  comparison with a measured flux.
- Docstrings for every public name of §5, with units and ranges.

### 9. Compatibility and impact

- **Additive.** No default changes and no existing run changes: without `harmonics`
  nothing new executes, and `PlasmaResponse(stages=1)` is today's model.
- **A refusal lifted.** `TDSEGasResponse` becomes admissible on the radial grid. Its
  capillary behaviour is unchanged.
- **Output schema.** A new group for the harmonic band, its planes, statistics and
  budget, and a new version of the TDSE descriptor for the active region. Files
  without the group read as before.
- **Kernel contract.** The three additions of §6.2, with the frozen tables.
- **Validated results.** None is affected.
- **Luna.jl.** Luna has a single-atom SFA dipole that is not coupled to propagation.
  The differences page records that solprop's source uses the product of amplitudes
  for depletion, a window on the local period, the corrections of §4.5 and the
  current form (4), so that its plain mode is the comparable one.
- **Dependencies between repositories.** Phases 1 to 4 need optmat releases (§6.6);
  phases 5 to 7, 9 and 10 need provider changes (§6.7). A phase does not start until
  what it needs is released or, for the provider, on its main branch.

### 10. Alternatives considered

1. **One field on one grid, every atom driven by all of it** [9], [10], [53]. This
   is the complete model. Its cost is set by the harmonics: steps of a fraction of
   the shortest coherence length, a transverse grid that resolves the harmonics'
   phase fronts, an atom at every node of that grid at every step, and the linear
   response of the atom subtracted across the whole spectrum with resonances damped
   by hand [9]. For a target of experimental size in two transverse dimensions
   that is two to three orders of magnitude more atomic work than §4.8. The split of
   §4.1 keeps the feedback that those calculations found to matter. Phase 10
   measures the rest.
2. **Harmonics on the driver's grids, one-way.** Widening the driver's frequency
   grid to the soft X-ray is arithmetically possible, but the driver's linear
   operator, absorber, error norm and plasma rules are built for the driver's band,
   the refusal of a lossy varying path (#193) would have to be solved first, and the
   radial grid would be sized by the harmonics. The second band costs less code and
   far less run time.
3. **A one-dimensional TDSE** as a fast source [20]. A soft-core atom is perhaps ten
   times cheaper than the provider's three-dimensional helium atom on the same
   hardware, not thousands: it needs the same time steps and a long grid. Its
   ionisation rate must be tuned to a three-dimensional reference, its wave packet
   does not spread transversely, so that long excursions are over-weighted, and its
   validity is limited in intensity and pulse duration. It would add a second atomic
   solver and a calibration procedure to solprop for less accuracy than the
   provider's and less speed than the SFA. The maintainers decided against it for
   this SEP.
4. **Tabulated dipoles** against intensity [17], [18], [19]. Fast and accurate where
   the dipole is a function of the local intensity: long pulses and gentle
   propagation. In the overdriven and few-cycle regimes of §2.1 the waveform at
   each point is reshaped, and the intensity does not describe it [19]. A cache of
   sources keyed by waveform is a possible later optimisation of the TDSE source
   and is not designed here.
5. **Learned surrogates.** Not considered until the TDSE-driven mode can generate
   the training data and the error of a surrogate can be stated.
6. **A far-field integral without near-field propagation of the harmonics** [20].
   Correct when the absorption and dispersion of the harmonics are uniform and
   stationary. The march of §4.2 costs almost nothing and carries the
   time-dependent, non-uniform medium of an overdriven target.
7. **One slowly varying envelope per harmonic** [17], [19]. It needs separated
   harmonics, which a few-cycle driver, a continuum or a blue-shifted driver do not
   give.
8. **Quantum orbits** in place of the numerical integral over the excursion time
   [54], [36]. Faster, and natural for selecting paths, but it needs complex saddle
   points and a uniform approximation at every cut-off of an arbitrary waveform, and
   root-finding that fails quietly. The numerical integral is robust and fast
   enough (§6.4).
9. **A Crank–Nicolson march on a uniform radial grid** [16], [19], as most published
   codes use. solprop's Hankel grids give the exact diffraction operator and the far
   field for free.
10. **The harmonic source as an entry of the `responses` list.** A response acts on
    the driver; the harmonic source does not, and in the TDSE-driven mode it is not
    a separate object at all. A keyword keeps the two roles apart.
11. **A separate package.** The TDSE-driven mode lives inside the driver's march and
    cannot be outside it; the rest shares its grids, its transport and its tools.

### 11. Phases

Each phase is mergeable on its own, on `numpy_ref` and native CPU, with its tests and
its manual page.

1. **Design tools.** The functions of §5.5 on optmat's harmonic-band index (O1).
   Verifies V17 and the tool half of V16. Decides Q1.
2. **The harmonic band.** Its grids, the march of §4.2 and §4.4 with prescribed
   sources, the kernel-contract additions 1 and 2, the output group, the detector
   elements and readers (O2), the diagnostics of §4.11. Verifies V1 to V5, V16 and
   V22. Decides Q2 and Q3.
3. **The SFA source,** one-way on the radial grid, in the march and deferred, with
   gas profiles along z: the integral, the corrections (O5), the delay-factored
   interpolation and its monitors. Verifies V7 to V10, V12, V14, V15 (SFA) and V18.
   Decides Q4 and Q5. Closes #279.
4. **Multiple ionisation and ions** in the rate-based driver and the SFA source,
   and the time-dependent index (O3, O4). Verifies V6 and the ion parts of V10.
5. **The one-way TDSE source and anchoring** (R1, R2). Verifies V7 (TDSE), V11, V13
   and V15 (TDSE). Decides Q6 and Q7. First absolute numbers, for helium.
6. **Capillaries.** The harmonic band in the bore with the modal driver: the SFA
   source, and the harmonic source of the existing capillary TDSE response.
   Verifies V23 and the capillary part of V19. This is the first TDSE-driven
   result, at the smallest cost in new code.
7. **TDSE-driven propagation in free space.** The TDSE response on the radial grid
   with the active region, contract addition 3, and `ResponseSource`. Verifies
   V20, V21 and the flagship of V19. Decides Q8 and Q9.
8. **Gas across the beam, and other grids.** The transverse density term of §4.2
   for both bands, taking up #371; the harmonic band on the Cartesian and line
   grids with the SFA source (needs #206). Decides Q10.
9. **Ions in the TDSE** (R6): He⁺ as a second emitter weighted by its population.
   Research status until validated.
10. **Harmonic feedback** (R7): atoms driven by both bands, with the atom's linear
    response in the harmonic band replaced by optmat's. Research status. Its
    deliverable is a measurement of the terms dropped in §4.1, and a recommendation.

Phases 6 and 7 are independent of each other and may be taken in either order;
phase 8 depends only on phase 3.

### 12. Open questions

- **Q1 (phase 1).** Whether optmat's harmonic-band index is ready for the registry as
  it stands or phase 1 must wait for O1; and the form in which its uncertainty is
  carried into a result.
- **Q2 (phase 2).** The default radius and node count of the band's radial grid, and
  whether the band may use a grid narrower than the driver's without an absorbing
  collar of its own.
- **Q3 (phase 2).** The order of the amplitude model in (6), linear or quadratic,
  and the default tolerance of the plane controller.
- **Q4 (phase 3).** The default excursion window, and whether the first-return
  window should carry a stated correction of the long path's weight.
- **Q5 (phase 3).** The ionisation-step correction $C_\mathrm{ion}$ at Keldysh
  parameters above one: whether a correction evaluated at the real time of birth is
  adequate for 343 to 515 nm drivers, or the corrected model should be confined to
  smaller parameters there. V11 decides.
- **Q6 (phase 5).** Which helium model carries the absolute claim: the SAE atom,
  whose harmonics are qualified and whose ionisation is 35 to 41 % low, or the
  correlated model, whose ionisation is right and whose harmonics are not yet
  qualified (R5). And whether an SAE result is reported with a stated ionisation
  bias or refused as absolute.
- **Q7 (phase 5).** Whether applying the anchoring ratio is admitted at all, or the
  ratio is a report only.
- **Q8 (phase 7).** The cubic closure outside the active region for a response
  whose policy keeps the model's own cubic term, and the seam between the regions.
- **Q9 (phase 7).** Whether the driver band of a TDSE-driven run should be widened
  towards the first resonance by default, to keep more of the low harmonics'
  feedback, and what that costs on the driver's grid.
- **Q10 (phase 8).** Whether the transverse density term is this SEP's phase or a
  SEP of its own, as SEP 57 left it; and which jets are far enough from axial
  symmetry to need the Cartesian grid.
- **Q11 (before acceptance).** The citations of this draft marked in the list of
  §13 as read from the publisher's copy before the library's verified copy existed
  are to be checked against the verified copies.
- **Q12 (before acceptance).** The numbering and scope of the optmat and provider
  proposals of §6.6 and §6.7, and which of them must be accepted before this SEP
  is.
- **Q13 (phase 6).** Whether harmonics that reach the wall of a capillary are
  absorbed, as proposed, or reflected at grazing incidence with optmat's
  reflectance.
- **Q14 (any phase).** Molecular gases and elliptical polarisation are excluded
  here; whether either is wanted next decides what is asked of the provider after
  R7.

### 13. References

References marked † were read for this draft from the publisher's or the author's
copy before a verified library copy existed (Q11).

1. Tate et al., *Phys. Rev. Lett.* **98**, 013901 (2007).
   doi:10.1103/physrevlett.98.013901
2. † Karst et al., "Visible light drives bright extreme-ultraviolet high harmonics,"
   *Nat. Commun.* **17** (2026). doi:10.1038/s41467-026-79615-1
3. Popmintchev et al., *Science* **350**, 1225 (2015). doi:10.1126/science.aac9755
4. Gkortsas et al., *Phys. Rev. A* **84**, 013427 (2011). doi:10.1103/physreva.84.013427
5. Schötz et al., *Phys. Rev. X* **10**, 041011 (2020). doi:10.1103/physrevx.10.041011
6. Johnson et al., *Sci. Adv.* **4**, eaar3761 (2018). doi:10.1126/sciadv.aar3761
7. † Azzolin et al., "Engineering high-order harmonic generation through gas confinement
   at sub-millimeter lengths," *J. Phys. Photonics* **8**, 015057 (2026).
   doi:10.1088/2515-7647/ae4080
8. † Major et al., "Effect of plasma-core-induced self-guiding on phase matching of
   high-order harmonic generation in gases," *J. Opt. Soc. Am. B* **36**, 1594 (2019).
   doi:10.1364/josab.36.001594
9. † Berti et al., "Ab initio calculations of laser-atom interactions revealing
   harmonics feedback during macroscopic propagation," *Phys. Rev. A* **99**, 061401
   (2019). doi:10.1103/physreva.99.061401
10. † Richter et al., "Simulation of spatiotemporal light dynamics based on the
    time-dependent Schrödinger equation," *Opt. Express* (2023). doi:10.1364/oe.499406
11. Lewenstein et al., *Phys. Rev. A* **49**, 2117 (1994). doi:10.1103/physreva.49.2117
12. † Priori et al., *Phys. Rev. A* **61**, 063801 (2000).
    doi:10.1103/physreva.61.063801
13. Tosa et al., *Phys. Rev. A* **79**, 043828 (2009). doi:10.1103/physreva.79.043828
14. Le et al., *J. Phys. B: At. Mol. Opt. Phys.* **49**, 053001 (2016).
    doi:10.1088/0953-4075/49/5/053001
15. Major et al., *Phys. Rev. A* **107**, 023514 (2023). doi:10.1103/physreva.107.023514
16. † Schröder et al., "Open-source simulation program for extreme ultraviolet and soft
    x-ray sources based on high-harmonic generation," *Opt. Express* **33**, 48214
    (2025). doi:10.1364/oe.578336
17. L'Huillier et al., *J. Phys. B: At. Mol. Opt. Phys.* **24**, 3315 (1991).
    doi:10.1088/0953-4075/24/15/004
18. † L'Huillier et al., "Calculations of high-order harmonic-generation processes in
    xenon at 1064 nm," *Phys. Rev. A* **46**, 2778 (1992). doi:10.1103/physreva.46.2778
19. Pouyez et al., arXiv:2610.35440 (2026). doi:10.48550/arxiv.2610.35440
20. Vábek et al., *Comput. Phys. Commun.* **330**, 110417 (2027).
    doi:10.1016/j.cpc.2026.110417
21. Vismarra et al., *Light Sci. Appl.* **13** (2024). doi:10.1038/s41377-024-01564-5
22. Westerberg et al., arXiv:2502.20058 (2025). doi:10.48550/arxiv.2502.20058
23. † Kolesik et al., "Space-time resolved simulation of femtosecond nonlinear
    light-matter interactions using a holistic quantum atomic model," *Opt. Express*
    **20**, 16113 (2012). doi:10.1364/oe.20.016113
24. † Béjot et al., "Harmonic generation and nonlinear propagation: when secondary
    radiations have primary consequences," *Phys. Rev. Lett.* **112**, 203902 (2014).
    doi:10.1103/physrevlett.112.203902
25. † Birulia, Khokhlova and Strelkov, "Macroscopic effects in generation of attosecond
    XUV pulses via high-order frequency mixing in gases and plasma," *New J. Phys.*
    (2024). doi:10.1088/1367-2630/ad2130
26. Gordon and Kärtner, *Phys. Rev. Lett.* **95**, 223901 (2005).
    doi:10.1103/physrevlett.95.223901
27. † Ivanov, Brabec and Burnett, "Coulomb corrections and polarization effects in
    high-intensity high-harmonic emission," *Phys. Rev. A* **54**, 742 (1996).
    doi:10.1103/physreva.54.742
28. † Bhardwaj et al., "Recombination-amplitude calculations of noble gases, in both
    length and acceleration forms, beyond the strong-field approximation," *Phys. Rev.
    A* **88**, 053405 (2013). doi:10.1103/physreva.88.053405
29. † Le et al., "Quantitative rescattering theory for high-order harmonic generation
    from molecules," *Phys. Rev. A* **80**, 013401 (2009).
    doi:10.1103/physreva.80.013401
30. † Frolov et al., "Analytic description of the high-energy plateau in harmonic
    generation by atoms: can the harmonic power increase with increasing laser
    wavelengths?," *Phys. Rev. Lett.* **102**, 243901 (2009).
    doi:10.1103/physrevlett.102.243901
31. Gaarde et al., *J. Phys. B: At. Mol. Opt. Phys.* **41**, 132001 (2008).
    doi:10.1088/0953-4075/41/13/132001
32. Yudin and Ivanov, *Phys. Rev. A* **64**, 013409 (2001).
    doi:10.1103/physreva.64.013409
33. Tong and Lin, *J. Phys. B: At. Mol. Opt. Phys.* **38**, 2593 (2005).
    doi:10.1088/0953-4075/38/15/001
34. † Smirnova and Ivanov, "Multielectron high harmonic generation: simple man on a
    complex plane," arXiv:1304.2413 (2013). doi:10.48550/arxiv.1304.2413
35. Pérez-Hernández et al., *Opt. Express* **17**, 9891 (2009). doi:10.1364/oe.17.009891
36. Austin and Biegert, *Phys. Rev. A* **86**, 023813 (2012).
    doi:10.1103/physreva.86.023813
37. Finger et al., *Phys. Rev. A* **106**, 063113 (2022).
    doi:10.1103/physreva.106.063113
38. Chundayil et al., *Comput. Phys. Commun.* **303**, 109279 (2024).
    doi:10.1016/j.cpc.2024.109279
39. Henke et al., *At. Data Nucl. Data Tables* **54**, 181 (1993).
    doi:10.1006/adnd.1993.1013
40. Kolesik and Moloney, *Phys. Rev. E* **70**, 036604 (2004).
    doi:10.1103/physreve.70.036604
41. Durfee et al., *Phys. Rev. Lett.* **83**, 2187 (1999).
    doi:10.1103/physrevlett.83.2187
42. Rundquist et al., *Science* **280**, 1412 (1998). doi:10.1126/science.280.5368.1412
43. Constant et al., *Phys. Rev. Lett.* **82**, 1668 (1999).
    doi:10.1103/physrevlett.82.1668
44. Major and Varjú, *J. Phys. B: At. Mol. Opt. Phys.* **54**, 224002 (2021).
    doi:10.1088/1361-6455/ac3fbe
45. Weissenbilder et al., *Nat. Rev. Phys.* **4**, 713 (2022).
    doi:10.1038/s42254-022-00522-7
46. Heyl et al., *Optica* **3**, 75 (2016). doi:10.1364/optica.3.000075
47. † Minneker et al., "Critical laser intensity of phase-matched high-order harmonic
    generation in noble gases," *Photonics* (2022). doi:10.3390/photonics10010024
48. Lewenstein et al., *Phys. Rev. A* **52**, 4747 (1995). doi:10.1103/physreva.52.4747
49. Balcou et al., *Phys. Rev. A* **55**, 3204 (1997). doi:10.1103/physreva.55.3204
50. Heyl et al., *J. Phys. B: At. Mol. Opt. Phys.* **50**, 013001 (2016).
    doi:10.1088/1361-6455/50/1/013001
51. † Hareli et al., "Phase matching and quasi-phase matching of high-order harmonic
    generation—a tutorial," *J. Phys. B: At. Mol. Opt. Phys.* (2020).
    doi:10.1088/1361-6455/abb937
52. Rothhardt et al., *New J. Phys.* **16**, 033022 (2014).
    doi:10.1088/1367-2630/16/3/033022
53. † Christov, Murnane and Kapteyn, "Generation and propagation of attosecond x-ray
    pulses in gaseous media," *Phys. Rev. A* **57**, R2285 (1998).
    doi:10.1103/physreva.57.r2285
54. † Amini et al., "Symphony on strong field approximation," *Rep. Prog. Phys.* (2019).
    doi:10.1088/1361-6633/ab2bb1

## Part II — Implementation record

*One report per phase, appended on the SEP's branch when the phase is complete (SEP 0
§8).*

## Part III — History

- 2026-12-16: Drafted.
- 2026-12-16: Tracking issue [#1032](https://github.com/LupoLab/solprop/issues/1032).
- 2026-12-16 — GPT-6 (AI) reviewed Part I at `d635372b` for PR #1033.

### AI review — 2026-12-16

The separate harmonic band and a common march for live and saved sources are worth
pursuing. I would keep the proposal in Draft. The first test I would run is a
prescribed complex source with a curved phase, followed by the same test with a
changing medium. These isolate the two hardest parts of the march without any
uncertainty from the atomic model.

R1–R7 block acceptance in my assessment. The remaining points give the priority
and the phase in which I would resolve them. I checked the equations, the existing
solprop contracts and small manufactured examples. I did not run an atomic solver
or independently verify the provider's performance figures or the full bibliography.
Q11 and Q12 remain open.

#### R1. Which sign will the current implementation use?

**Blocking · §§4.3, 4.6, 7.2 (V7, V13).** Equation (4) has the right sign. Its
expansion in the next sentence has the internal FFT sign. With the stated optics
transform and zero endpoint values of $gj$, integration by parts gives

$$
\frac{i}{\omega}\mathcal F[g\dot j]
=\mathcal F[gj]+\frac{\mathcal F[g'j]}{i\omega}.
$$

For $j=1$ and $g=\sin^2(\pi t)$ on $[0,1]$, the first Fourier coefficient must
vanish. I get zero to rounding with the plus sign and $-1/2$ with the minus sign
on 1024 equally spaced samples. Please specify the current-only path using the
analytic gate derivative as in SEP 26. A periodic spectral derivative of a current
with unequal endpoints introduces a jump before gating. Test a constant, a smooth
rise to a nonzero final current and a supplied acceleration against the same
complex answer. Also measure leakage from a purely linear atom. Even a band-limited
$j_1$ can contribute to (4) after multiplication by a finite gate.

#### R2. The plane error estimate can vanish while the field is wrong

**Blocking · §4.4, §5.2, §7.1 (V3, V4), Q3.** Equation (6) checks out for its
affine assumptions, with $C_1$ the slope. The two estimates share the same phase
approximation. Take $\Lambda=0$, $C=1$ and
$\omega\tau_0(s)=2\pi\sin^2(\pi s/h)$ repeated every step. All plane delays are
zero, both estimates give $h$, and the exact integral is
$-hJ_0(\pi)=0.30424218\,h$. I reproduced this by direct quadrature. Even the
midpoint phasor is one. A small phase excursion at the driver frequency can
produce this error at a high harmonic.

Please control the phase independently, including curvature of the integrated
density and frame, with interior driver samples or a bound on the unwrapped phase
error at $\omega_b$. Split at known profile breaks. How is the complex field
error scaled near a cancellation? Test this case and a chirped mismatch on three
spacings, including a dark output. A common delay also leaves the relative phase
of two emitting rings in $C$.

#### R3. How is the field-dependent part of the source advanced?

**Blocking · §§4.2, 4.4, 5.2, 6.1, 7.1 (V2, V6).** Write the residual source as
$S_J(z)+M(z)E_x$. A linear interpolant through its two endpoint values in (6)
needs $E_x(z+h)$ to compute the second one. The description calls this explicit.
Which predictor, iteration or separate update supplies it, and what limits its
step? A purely real refractivity gives zero inverse absorption length and a
nonzero $M$. Even the scalar split $E'=-aE+aE$ can have arbitrarily large
individual terms while the exact field is constant.

Please give a stability and convergence test for that cancellation and for pure
phase modulation. Specify the time lattice, padding and projection for the
population product, which generates frequencies outside the stored band. Test
against a resolved time-domain calculation with a smooth population change.
V2's equal-column identity applies to the homogeneous background propagator.
An emitting sheet behind an absorber and one in front of it give different exits.

#### R4. Equation (12) cannot locate generation for the proposed medium

**Blocking · §§4.2, 4.11, 5.4, 7.1 (V5).** A spatially varying density couples
transverse columns and a changing population couples frequencies. The residual
term in a bin's balance is $2\operatorname{Re}[E_x^*(ME_x)]$. For example, let
$M$ be $i$ times the matrix that exchanges two columns. At $E_x=(1,i)$ their
squared magnitudes change at rates $(-2,2)$ with no emission or absorption.
Equation (12) predicts zero for each. In real space even vacuum diffraction
moves energy between radii.

Please separate work by the emitting current, material exchange and transport.
Derive the integrated balance in the chosen flux metric, with boundary losses,
and define the quantity plotted locally. Which source data survive for
`gain` and `mismatch`? A source–field phase difference alone is also insufficient
for the mismatch. With a constant source magnitude, no loss and zero input,
the accumulated field in the rotating frame is proportional to
$e^{i\Delta k z/2}\,2\sin(\Delta k z/2)/\Delta k$. The relative phase
slope before the first zero is $\Delta k/2$. Test the inferred mismatch against
this known $\Delta k$ and mask the zeros.

#### R5. Which waveform and which trial own a TDSE source plane?

**Blocking · §§4.4, 4.8, 5.6, 6.1–6.2, 9.** The single call in the default
Adams PEC trial evaluates the **predictor** (`workspace.lab_source` in
`backends/numpy_ref/multistep.py`). The saved accepted endpoint is the corrected
field. Pairing the cached current with delays and populations of that endpoint
mixes two different waveforms. Evaluating there again changes the call budget.

I would retain the predictor waveform identity, delays and current together,
then measure the harmonic error against an extra corrected-field evaluation in a
qualification run. When can a failed harmonic estimate veto a step? An event
sent only after irrevocable acceptance is too late. Define the joint acceptance
point, startup and last interval, disposal of rejected samples, charging of all
calls, and the history needed for restart, including the phase branch and pending
quadrature data. Force a harmonic-only rejection, retry and take a snapshot
at the next accepted boundary. Compare the resumed complex field, source-plane
sequence and call ledger with uninterrupted execution.

#### R6. Where do the time-resolved populations come from?

**Blocking · §§3.4, 4.2, 4.6, 4.8–4.9, 5.2, 6.7, 7.3 (V20, V21).**
`translate.tdse.TDSEResult` has no contract for $p_Z(r,t)$.
`translate.tdse_source.TDSE_UNAVAILABLE_STATISTICS` explicitly excludes the
rate-model electron densities. Norm that has crossed a finite surface has a
flight time and depends on the surface. It cannot by itself give instantaneous
neutral depletion or distinguish charge states. Nor does the final ionised
fraction determine the work done on the atom, which can include excitation and
electron kinetic energy.

Please name the population owner for each mode, including the one-way run when
the two estimates disagree, and extend the provider requirements or restrict the
admitted model accordingly. Define when `"auto"` decides, including a late
threshold crossing and the effect on earlier planes. Check charge and population
balance, sensitivity to the observation radius and a work integral against an
independent energy balance. Compare final yields at a defined time with a floor
for zero ionisation. For phase 9, how is an ion born during the pulse prevented
from radiating as though it had seen the entire earlier field?

#### R7. What evidence authorises an absolute flux?

**Blocking · §§2.1, 4.1, 4.12, 5.1–5.4, 7.4, 11, Q6.** Conversion efficiency is
an integrated energy ratio. It bounds neither the local field ratio at a
particular atom nor the sensitivity of that atom. For example, the linearisation
$J[E_d+E_x]=J[E_d]+J'[E_d]E_x+\cdots$ contains a term of the same order in
$E_x$ as the retained linear propagation. The omitted part depends on the
difference between the driven and field-free responses. Phase 10 measures this
effect, yet phase 5 promises absolute results. The driver can also use an
empirical `remainder_scale` even when the harmonic current is unscaled.

Please distinguish an SI prediction from a prediction with a qualified error
budget. Define a decision table covering missing bounds, out-of-range atomic
presets, a scaled driver, anchoring and research runs. I would withhold the
qualified claim until the relevant comparisons exist. Carry that status through
export, transport, regridding and reload. The example currently returns joules
for a relative SFA run, and the detector guard mentions only `"relative"`. Test
that a filter cannot promote an anchored result and that a relative pressure
scan retains a common normalisation across points.

#### R8. Choose one angular approximation for propagation and detection

**High · §§4.1–4.2, 4.10, 5.4, 7.1, phase 2.** Put $k=\omega/c$,
$b=\sqrt{k^2-k_\perp^2}$ and $\delta=n-1$. The derivative of the uniform-medium
axial wavenumber at $\delta=0$ is $k^2/b$. Equation (2) uses $k$. It misses
$k\delta(\sec\theta-1)$ at first order off axis. On axis the exact forward
wavenumber is $kn$, so the quoted quadratic error needs its reference model
identified. Similarly, (8) gives the paraxial fluence. A tilted vacuum column
carries the axial factor $\cos\theta$ (conventions §4, `SpatialFlux`).

Please either bound the angular approximation over admitted columns or use
the corresponding obliquity and admittance consistently. Define the treatment
of grazing and evanescent columns. How does a compact slice of the frequency
comb become a `FieldPlane`, which requires a complete `TimeGrid` and a centred
raw DFT? Test one tilted column and one delayed pulse on two atomic lattices
through export and vacuum transport. Check absolute phase, energy and photon
number, including the time-step conversion in (8). The line route also needs
a per-unit-width result or a stated width.

#### R9. Check the band split for the priority ultraviolet case

**High · §§2.1, 2.3, 4.1–4.2, 5.1–5.2, 5.6, Q9.** At 343 nm in neon, H5
is at 68.6 nm (18.07 eV), above a ground-state resonance at 74.37 nm and
below the 21.56 eV threshold ([NIST Ne I lines](https://physics.nist.gov/PhysRefData/Handbook/Tables/neontable3.htm),
[ionisation energy](https://physics.nist.gov/PhysRefData/Handbook/Tables/neontable1.htm)).
The proposed split therefore omits one of the orders invoked to justify it.
Also, the 8–50 nm helium example includes the
[He II resonance near 30.38 nm](https://physics.nist.gov/PhysRefData/Handbook/Tables/heliumtable4.htm)
and straddles the [He⁺ ionisation edge](https://physics.nist.gov/PhysRefData/Handbook/Tables/heliumtable1.htm).
Depleting the neutral need not make the gas transparent.

Please specify allowed intervals for every absorbing species, including ions and
buffers, and check actual active bins including the driver's collar. Reconcile
the below-threshold override with §2.3 and missing line widths. Which low orders
remain in the driver for each target? Include 343 nm in the qualification plan
or explicitly mark that use case as extrapolation.

#### R10. The sampling monitors can miss a folded signal

**High · §§4.4, 5.2, 7.2–7.3 (V7, V13, V14), phases 2–3.** Sample a cosine
with 86 cycles in $T$ at 96 points. I measured a peak at bin 10 and a power
fraction of about $10^{-28}$ in the upper third. At 192 points the peak is at
86. Likewise $B(r)=\exp(2\pi i r/\Delta r)$ has zero measured phase step on a
uniform mesh of pitch $\Delta r$. Neither monitor bounds the error. Focusing
inside the gas can also raise the cut-off beyond the launch estimate.

Please add independent refinement checks of the **complex in-band source**,
including an off-grid atom, and recheck the cut-off for the local field and
each emitter. How is $\tau$ obtained if $\omega_0$ is off the DFT comb or its
amplitude crosses zero? A one-cycle unwrap error changes the interpolated
factor for noninteger orders. Test a spectral null, a radial node and a
fractional delay. For V7 distinguish translation of the entire gated problem
from sliding a pulse through a fixed taper. Only the former has the symmetry
of (5), and fractional shifts still have discretisation error.

#### R11. What can a deferred run actually refine?

**High · §§4.4, 5.3, 5.6, 6.1–6.2, phase 3.** An unknown future source cannot
set the accepted driver steps, choose the atom nodes or certify their spacing
while the driver runs. Two possible source histories can agree at every stored
plane and differ by the error in R2. Interpolating those same samples cannot
detect it.

Please specify the minimum saved field representation and metadata, how to
request an independently finer sample in radius or distance, and when
`generate` must refuse or report insufficient resolution. Compare live and
deferred results on a common prescribed grid, then require a detectable failure
when an intentionally sparse file cannot resolve a second source. Define which
layer owns the file and readers, consistent with architecture §3, and how an
out-of-order batch is put back in physical order before phase unwrapping.

#### R12. Define an independent test of the ionisation correction

**High · §§4.5, 5.2, 7.2 (V8–V11), Q5, phase 3.** Equation (7) gives the
returning dipole. It does not define the irreversible rate $w_\mathrm{SFA}$.
With $p_Z$ and $w_Z$ supplied by the rate equations, the depletion in V10
would pass unchanged if $C_\mathrm{ion}$ were set to one or doubled.

Please specify how the continuum amplitude gives the reference rate, including
normalisation, the static limit and the limiting product at a field zero or
when the denominator underflows. Give a test that fails when the correction
is disabled, keeping depletion fixed. Compare corrected and uncorrected complex
emission on the same waveforms with all other corrections held fixed. Which
observable and tolerance decide Q5? V11 currently records results only, in
phase 5, after phase 3 is meant to decide. I would leave this correction
experimental until that comparison.

#### R13. Fix the phase convention and support of the recombination ratio

**High · §§4.5, 4.7, 6.6 (O5), V12, phases 3 and 5.** Equation (7) uses
$d^*(k_r)$ for return but $Q$ divides by the ionisation matrix element $d$.
Which continuum normalisation, direction, conjugation and scattering phase
does optmat supply? An angle-integrated partial cross-section alone does not
fix the directional complex amplitude required here (see [29]). These choices
matter when adding charge states coherently. Also $d(k_\omega)=0$ at the
threshold, precisely the default lower edge. A taper below it does not
define that bin.

Please require identity for a like-for-like model dipole and test a known
complex phase, the exact threshold and both sides of a minimum. Define a
support mask for the anchor ratio near zeros and a held-out check before
applying it. Two waveforms of equal peak intensity can have quite different
return histories. Should an explicitly requested table ever select the
acceleration model when the table is missing?

#### R14. Reconcile multiple ionisation with the unchanged driver

**High · §§4.9, 5.1–5.2, 9, phase 4.** The current reference Kerr pass in
`backends/numpy_ref/passes/responses.py` takes the stage density, independently
of the plasma scan. Weighting the neutral cubic by $p_0(t)$ changes even a
one-stage calculation. Conversely, setting the second rate to zero should
recover a well-defined first-stage limit. What happens to the neutral linear
dispersion already in the driver when an ion replaces it?

Please make the depletion policy explicit, specify how `stages` and
`charge_states` relate, and test the zero-second-rate limit both with and
without depletion. For equal constant rates $w$ and an initially neutral
two-stage system, $p_0=e^{-wt}$, $p_1=wt\,e^{-wt}$ and
$p_2=1-p_0-p_1$ give a check of positivity, electron count and ionisation work.
Include a regression for a legacy run with substantial depletion.

#### R15. Qualify the spatial shortcuts against the harmonic observable

**High · §§4.4, 4.8, 7.3 (V20, V23), Q8, Q13, phases 6–7.** A remainder small
relative to the cubic driver source can be the entire plateau signal. A hard
cut at $E_\mathrm{act}$ can also insert a radial edge as a node crosses it.
In a capillary, SEP 19 controls a projection onto the driver mode. A good value
of that one integral does not determine a radial field for every harmonic
Hankel column.

What source is assigned to inactive nodes? Compare complex near and far fields
and flux through a small aperture against all nodes active or a dense bore
sampling, while sweeping the active boundary across a node. Include a case
with an off-axis emitting annulus. State a separate harmonic tolerance and
what happens to the one-call cost if the driver quadrature fails it. For V23,
specify the wall boundary and test an incident field that actually reaches it.

#### R16. Give the design tools and the propagation independent reference cases

**Medium · §§4.11, 5.5, 7.1–7.3 (V1, V4, V16, V17), phases 1–2.** In (11)
let $u=L/L_\mathrm{abs}$ and $v=L_\mathrm{coh}/L_\mathrm{abs}$. For a constant
source the yield relative to the perfectly matched, infinite-medium limit is

$$
\frac{1+e^{-u}-2e^{-u/2}\cos(\pi u/v)}{1+(2\pi/v)^2}.
$$

At $u=3.1$, $v=5.1$ both quoted inequalities hold but this gives 0.4711.
Please identify the reference maximum and treat those guidelines as approximate.
Also define the result of `phase_matching_pressure` at and above critical
ionisation when (9) has no finite positive solution.

For V4 the on-axis far field needs a transverse integral. For example, raising
$E_d=D^{-1}\exp[-r^2/(w_0^2D)]$, $D=1+iz/z_R$, to power $q$ and integrating
over the plane gives $(\pi w_0^2/q)D^{1-q}$. Using only the axial driver gives
$D^{-q}$ and a different Gouy phase. Please specify that reference and include
the paraxial approximation error in V1 if using the Gaussian closed form.

#### R17. Which evidence is required to finish each phase?

**Medium · §§3.6, 6.4–6.8, 7, 9, 11–12.** Phase 1 promises the filter tool
before O2, and phase 2 assigns V5 and V22 before the changing medium and
most kernels exist. Phases 8–10 have no assigned verification cases.
Please identify which tests recur as the physics changes, and give each
later phase its own acceptance criterion. Which public single-atom reference
provides a complex spectrum for a short test of #279 without the optional
provider? For phase 10 specify how the feedback
comparison avoids counting the population-dependent response twice and what
observable decides whether the one-way approximation was adequate.

I would also measure the cost of one attempted step, including startup and
retries in the run total, before committing to the day-long target. The
$200\times4000$ complex band alone is 12.8 MB per plane in binary64, or
2.56 GB for 200 retained planes before any source records. Which fields and
histories are streamed, and what is the peak working set? Please distinguish
independent qualification from separate merges under SEP 0 and include the
docstring estimate in §6.8.

### Additional AI review — 2026-12-16 — GPT-6

I reviewed Part I at `d635372b` and checked the review added in `ad185af2`.
I agree with retaining Draft status. R18–R25 add questions and independent
checks to R1–R17. The numerical examples use prescribed fields and rates.
I spot-checked [2], [14], [24], [26] and [43]. Q11 remains open.

#### R18. Which frequency sets the plasma response during ionisation?

**High · §§4.2, 4.9, V6, phase 4.** Take an on-axis probe at $\Omega$ and
modulate $N_e$ at $\nu$. At the sideband $\omega=\Omega+\nu$, equation (2)
filters the probe first, multiplies by the density, then differentiates the
product. Its electron term is proportional to $\omega/\Omega^2$. The
[field-plasma current](../../guide/media/field-plasma.md) instead obeys
$\dot J_e=e^2N_e E_x/m_e$. Substituting in (1) gives $1/\omega$ with the
same constants. The ratio is $(\omega/\Omega)^2$, even with no resonance.

V6 checks transmission before and after the change, where these operators
agree. Can the free electrons use the current law directly? Otherwise,
please bound the error over the population bandwidth during the pulse.
Test both complex sidebands against the current law, varying $\nu$ and
keeping both sidebands inside the band.

#### R19. Does a lossless transverse grating conserve axial energy?

**High · §§4.1–4.2, 4.10–4.11, V5, phase 8.** Combining R4 and R8 gives
a further test. In R4’s two orthonormal modes take the relative vacuum
admittance $Y=\operatorname{diag}(1,0.8)$, corresponding to two different
propagation angles. The squared-amplitude rates $(-2,2)$ now give

$$
\frac{d}{dz}(E^\dagger YE)=-2+0.8\times2=-0.4
$$

per unit length, despite a real, stationary index and no boundary loss.
The angular factor from (1) replaces $M$ by $Y^{-1}M$ and gives zero.
Please test the integrated flux as well as the individual bins. If the
paraxial medium term is retained, which angular restriction and error
allowance cover this drift in the detector yield?

#### R20. How will V5 integrate gain across a long step?

**High · §§4.4, 4.11, 5.4, V3, V5, phase 2.** Even with the balance in
R4 settled, sampling the gain at source planes can miss all of it. Take
the lossless, zero-seed slab with interaction-picture source
$S=e^{i\Delta k z}$ and step $h=\pi/|\Delta k|$. The exact gain
$2\sin(\Delta k z)/\Delta k$ vanishes at both endpoints, yet the increase
in $|E|^2$ is $4/\Delta k^2$. Equation (6) is exact here and its
amplitude estimator has no reason to shorten the step.

Please specify what is integrated within each interval and retained for
`gain`. Check the accumulated source work independently against the field
increment for this step and for a lossy slab. Reconstructing work solely
from the endpoint energy difference would make V5 pass by construction.

#### R21. Can the rate correction amplify an arbitrarily weak birth field?

**High · §4.5, R12, Q5, V10–V11, phase 3.** If the quasi-static denominator
has a tunnelling exponential while the finite-frequency numerator falls
as a power, the ratio can overwhelm the factor $\mathcal E(t-\tau)$ in
(7) near every zero crossing, even for a pulse with a small Keldysh
parameter at its peak. This can happen well before arithmetic underflow.

As a sensitivity check I used optmat 0.10.0’s
`gas.ionisation_rates.ionisation_rate_model` for helium and took the square
root of the ratio of `instantaneous_rate` at 515 nm to the same model at
infinite wavelength. It grew from $1.0\times10^9$ to $1.4\times10^{24}$
as the field fell from $10^{10}$ to $5\times10^9$ V/m. The static rate
here is only a proxy for the unspecified $w_\mathrm{SFA}$.
Please derive the weak-field asymptote of the full birth factor for the
proposed rate pair. How does applying it at each real sample relate to
the continuum amplitude in [14], §2.5.1, and the return-time sum in [26],
Eqs. (11)–(12)? Test convergence with a field zero on and between samples.

#### R22. Separate excursion quadrature error from stationary-phase error

**Medium · §§4.5, 6.3, V8, phase 3.** The integrand vanishes at zero
excursion but generally has an unbounded first derivative there. V8’s
momentum integral also changes the physical approximation. Can we first
test (7) itself with a known one-dimensional integrand?

In the atomic units of §4.5 take $\mathcal E=1$, $I_p=1/2$, $A=-t$,
$d(k)=k/(1+k^2)^3$ and unit corrections on $0\le\tau\le1$.
Then $k_b=-k_r=\tau/2$ and $S=\tau/2+\tau^3/24$. Dividing the real
integrand including its conjugate by $(2\pi)^{3/2}/2$ gives

$$
f(\tau)=\frac{\sqrt{\tau}\cos(\pi/4+\tau/2+\tau^3/24)}
                   {(1+\tau^2/4)^6}.
$$

Adaptive quadrature gave 0.197107729590391 for the integral. On 64, 128
and 256 uniform panels I measured absolute trapezoid errors of
$2.93\times10^{-4}$, $1.03\times10^{-4}$ and $3.62\times10^{-5}$,
consistent with order $3/2$. After $\tau=u^2$ the errors fell by a
factor of four per doubling. Please state the endpoint rule and verify
its order. Adding a constant to $A$ supplies a separate cancellation
test for the running integrals.

#### R23. Which lattice does the shared atomic call return?

**High · §§3.4, 4.4, 4.8, 6.1–6.3, 6.7, phases 5–7.** Today
`translate.tdse.refine_response_grid` refines the driver’s fine grid,
`TDSEDescriptor.samples` equals `grid.n_to` and `max_atomic_step` can
subdivide an interval without adding returned samples. A converged
atomic integration can therefore return a current too coarse for (4).
Does the shared call refine that grid or introduce a separate output
lattice? Please specify how the drive, gate, total current and discrete
shadows move between the two grids, including cropping before any
decimation. Keep live plan ownership in the driver as in the
[binding contract](../kernel-contract.md#optional-tdse-source-binding).
Test an unchanged coarse driver and two atomic spacings with a known
line above the old fine Nyquist frequency. Check the harmonic amplitude
and phase and the absence of a folded line in the driver.

#### R24. When can an applied anchor change earlier planes?

**Medium · §§4.7, 5.2–5.3, 6.1, Q7, phase 5.** Suppose the first
emitting plane has an intensity bracketed by two anchors, one evaluated
near the target exit. Its corrected source depends on a ratio unavailable
when the live march passes that plane. A later complex correction cannot
in general be applied to the accumulated field, since other planes have
different weights and phases.

If Q7 admits `apply=True`, will it require a preliminary pass, replay
from saved planes or an explicitly causal interpolation policy? Please
compare with a calculation that has every anchor before integration,
including reversed evaluation order and restart before the last anchor.

#### R25. Which plane is the experimental flux referred to?

**Medium · §§4.10, 7.3–7.4, V19, phase 7.** In [2], Methods, Eq. (1),
the authors infer generated flux from camera counts by dividing out the
filter transmission, grazing-plate reflectivity, grating efficiency and
detector response. Comparing that number with a prediction after the
same losses would count them twice. Please identify the comparison
plane, angular acceptance, bandwidth and repetition rate for V19.
Can the validation report the inferred source flux and the corresponding
detector signal separately, with the paper’s 21% experimental uncertainty
kept separate from the calculation’s budget?
