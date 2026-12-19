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
| **Requires** | [SEP 3](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0003-optmat-materials.md) (materials from optmat); [SEP 12](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0012-tdse-nonlinear-response.md), [SEP 20](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0020-hacc-helium-tdse.md), [SEP 26](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0026-edge-free-tdse-source.md) and [SEP 49](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0049-tdse-on-native.md) (the TDSE response); [SEP 56](sep-0056-argon-tdcis-target.md) (the drive band, the complement policy and the band rule of the argon target) and SEP 60 (the freed-electron current after the atomic window; accepted in pull request [#1026](https://github.com/LupoLab/solprop/pull/1026) and not yet on `main`), for the phases that use the TDSE response; [SEP 31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md) (field planes and transport); [SEP 34](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0034-medium-flux.md) (gas paths on the radial grid) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | — |
| **Manual pages** | — |

## Part I — Proposal

### 1. Abstract

This SEP adds the modelling of high-harmonic generation (HHG) in gases to solprop: the
propagation of the driving pulse through a gas target, the harmonic source of each
atom, the build-up, absorption and diffraction of the harmonic field inside the target,
and its transport to a detector, where the photon flux is reported. A run is three
passes. The driver is propagated and its field recorded; the atomic sources are
evaluated from the record, every atom independent of the others; and the harmonic
field is integrated as a second band, on compact grids of its own, so that a run to
several hundred electronvolts does not refine the driver's grids. Two families of
source are specified. A strong-field-approximation (SFA) source, with the corrections
the literature has established, is fast, and its results are relative. A source from
the time-dependent Schrödinger equation (TDSE), supplied by the atomic provider that
already drives solprop's capillary TDSE response, gives the current in SI units with
nothing fitted. It is used one-way, on a driver propagated with rate models, where
all the atoms of a run are solved at once on as many devices as are to hand, and, as
the main line, "TDSE-driven": the atoms whose current drives the field are the atoms
that emit the harmonics, so that ionisation, plasma, depletion, the Kerr response and
the harmonic emission come from one calculation, in free space as well as in a
capillary. Every result says what it may claim: relative, in SI units with an error
budget that names its open terms, or qualified; the last waits for a measurement
that this SEP defines. The gas density may vary along the axis and, weakly, across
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
   shorter at first. The driver is reshaped in space and time by the plasma it makes.
   The harmonics of interest are then generated transiently and often off the axis
   [5], [6], [7], or along the length over which the plasma holds the intensity
   steady [8], and the phase matching has to be read from the propagated field and
   not from the formulae for an undisturbed beam. Longer driving wavelengths are
   of interest later and are costed in §6.5.
3. **Capillaries and hollow fibres,** where solprop's driver model is already
   strongest and the literature is thinnest.
4. **Conventional loosely focused, phase-matched generation,** as the benchmark
   against published work, not as a target in itself.

Three levels of claim are wanted, and the interface keeps them apart (§4.12):

- **In SI units.** A run whose source is the TDSE reports the photon flux and the
  conversion efficiency at a detector plane in SI units, with nothing scaled to
  data, with the absorption of the gas, of filters and of apertures included, and
  with a budget that lists each approximation, its measured or recorded bound, and
  the bounds that are still open.
- **Qualified.** The same, with every term of the budget bounded by a named
  comparison. This is the goal for the cases above, and it needs a measurement
  (§4.1) that comes late in the work.
- **Relative.** A run whose source is the SFA reports spectral shape, phase matching,
  beam and time structure, and the dependence on the parameters of a design. Its
  scale is not claimed.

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
- A **recorded driver,** from which the sources of a one-way run are evaluated
  afterwards, all atoms at once, on one device or many, and as often as wanted.
- The **TDSE response on the radial free-space route**, which today is confined to one
  mode of a capillary.
- **Gas targets:** density profiles along the axis (jets, cells, differential
  pumping).
- **Multiple ionisation** in the rate-based driver, and emission from ions in the SFA
  source.
- **Capillaries,** with the modal driver and the harmonic band inside the bore.
- **The detector:** transport of the harmonic field through vacuum, residual gas,
  apertures and filters, and the spectral photon flux in SI units.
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
- **One field for everything.** A single field for the driver and all its harmonics
  on one grid, with every atom driven by all of it, is the method of the
  self-consistent calculations in the literature [9], [10], [53]. It is the
  alternative of §10.1 and is not proposed. The last phase measures what it would add.
- **A one-dimensional TDSE** inside solprop (§10.3), tabulated dipoles as the source
  (§10.4) and learned surrogates (§10.5).
- **Harmonics between the first resonance of the gas and its ionisation threshold.**
  Neither band covers that interval (§4.1), and the linear data for it do not exist
  (§3.5).
- **Drivers in the deep and vacuum ultraviolet,** 140 to 300 nm (Q16), and a TDSE
  for ions of charge above one (§3.7).
- **A gas density that varies across the beam.** It changes the driver's equation
  for every free-space run, not only for harmonics, and is left to a proposal of
  its own (#371). The equation of the harmonic band is written for it (§4.2) and
  takes the same density when that proposal has added it to the driver.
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
  Two additions are in progress and are taken as given here (§3.6). For argon,
  SEP 56 adds a complement policy for the cubic part, a drive band that
  low-passes the field handed to the atom, and a rule that keeps that field away
  from the model's first line. SEP 60 adds to the source, after the atomic
  window, the current of the electrons that have left the atom, driven on by the
  field, with the escaped norm that the provider reports as its coefficient.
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

**One-way chains with an SFA source** are the working method of the field. The driver is
propagated with a rate-equation plasma, in most codes a Kerr term, and often the
paraxial and slowly-evolving-wave approximations in cylindrical symmetry; the Lewenstein
dipole [11] is evaluated at every point; and each harmonic is propagated with absorption
and diffraction, or summed in a far-field integral [12], [13], [14], [6], [5], [15],
[8]. The two calculations that prompted this SEP are of this kind: a three-dimensional
nonadiabatic model with a corrected tunnelling rate for an overdriven sub-millimetre
target [7], and a radially symmetric propagation of the driver with an SFA dipole and a
split-step harmonic propagation for a 516 nm driver in a dense helium jet [2]. An open
program of the same design, with a Crank–Nicolson march of both fields side by side, was
published in 2025 [16].

**One-way chains with a TDSE source** replace the dipole. The first used dipoles and
rates from a single-active-electron (SAE) TDSE as functions of the local intensity
[17], [18], and a recent open code does the same with
three-dimensional SAE tables [19]; another solves a one-dimensional TDSE
at every point of the driver's grid on a cluster [20]. Groups with their
own TDSE codes couple a three-dimensional SAE response to a propagated driver for
particular studies [21], [22]. In all of these the driver
knows nothing of the quantum atom: its ionisation and its plasma come from a rate.

**Self-consistent calculations** take the polarisation and the current that drive the
field from a quantum model of the atom at every point, with no separate Kerr, plasma
or rate model. They exist for restricted settings. Two solve a TDSE for hydrogen at
an atmosphere: one with no transverse dimension, over 5 mm, with the spectrum cut at
the twelfth harmonic [9]; the other with one transverse dimension [10]. A third
resolves the transverse dimensions for a xenon jet and its harmonics near the
threshold, with a one-dimensional model atom whose response has a closed form [23].
Three things that this SEP uses come from these and from the works beside them. The
low harmonics act back on the driver: in a single atom, and in an experiment with
two beams, a third harmonic of a hundredth of the driver's intensity, or less of the
fifth or the seventh, changes the ionisation and the nonlinear index [24], and in a
propagation the harmonics up to the ninth change the ionisation [9]. The linear
response must be taken out of the atomic current and propagated by the linear
operator [10], [23]. And an SAE atom has the wrong absorption in the extreme
ultraviolet [25], so the absorption of the harmonics cannot be left to it.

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
| **Absolute yield.** The plain three-step dipole is wrong in scale by one to two orders of magnitude. | The standard model overestimates the yield of hydrogen by about two orders; a form based on the Ehrenfest theorem agrees with the TDSE within a factor of two [26]. The SFA does not give the ionisation rate correctly, and its wave packet must be renormalised [14]. | The acceleration form of the recombination amplitude [26]; an ionisation step with a Coulomb factor [27], or taken from a rate [26], [14]. |
| **Recombination.** The plane-wave recombination dipole has the wrong dependence on photon energy, and no Cooper minimum where the atom has one. | The plane wave is the largest single error of the model [14]; squared recombination amplitudes from plane waves and from scattering states differ by almost two orders near the measured minima of argon and krypton [28]. | Quantitative rescattering: the returning wave packet of the SFA times the exact photorecombination dipole [29], [14]; an analytic factorisation of the same kind is derived for the harmonics near the cut-off [30]. |
| **Quantum-path weights.** The long trajectory is too strong against the short one. | In the SFA the long path dominates where the TDSE favours the short one, and plateau harmonics can be a factor of ten too weak [31]. | Select the path by phase matching or by a window on the excursion time [6]; state the limit [31], [5]. |
| **Ionisation rate at short wavelength and high field.** Tunnelling formulae fail when the Keldysh parameter is not small and above the barrier-suppression field. | For 400 nm drivers a tunnelling rate fails and a nonadiabatic rate agrees with experiment [4], [32]; above the barrier the tunnelling rate is too large and an empirical correction is used [33], [7]. | A rate valid across the Keldysh parameter, with a barrier-suppression correction and calibration to calculations. optmat's default model is of this kind. |
| **Depletion and ions.** The neutral is exhausted in an overdriven target, and ions emit. | Multi-species phase matching with emission from ions for ultraviolet drivers [3]; calculations with multiple ionisation limited in intensity and pressure "to keep the calculations feasible", with qualitative agreement only and emission from ions found negligible for neon in the near infrared [15]. | Ground-state amplitudes from the rate equations; a sum over charge states. |
| **Low orders.** Near and below the ionisation potential the neglected Coulomb potential matters. | Stated as a limitation by every code [16], [14]. | A Coulomb correction of the action, which accounts for the harmonics near the threshold [27]; Coulomb factors for the ionisation step, valid above a lowest order [34]. None is used in propagation codes. |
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
[16], to which that program can add a nonadiabatic correction of the rate; the other
corrections of the table are published as methods and are not in any of them. Luna.jl,
the predecessor of solprop, has a single-atom Lewenstein dipole that is not connected to
its propagation. The published results that go furthest towards absolute numbers do so
with the quantitative rescattering theory [14] or with a TDSE [19], [22].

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
  for the SAE solver, the dipole acceleration. The lattice is the run's fine time
  grid, refined by a power of two; a shorter atomic step subdivides the integration
  and returns no more samples. The response also returns, against time, the
  escaped norm and the radius it refers to: the norm beyond the box for the SAE
  solver, and for the correlated models the norm beyond the sphere outside which
  their total current treats the electrons as free, which lies well inside the
  box. SEP 60 has solprop's binding read it and record it with every evaluation.
  That norm lags the ionisation by the time an electron takes to reach the
  sphere; no norm at a radius of the caller's choice and no population of the
  bound states is returned.
- **Harmonics.** The SAE solver has a documented single-atom harmonic analysis, with
  the acceleration form recommended, and recorded convergence of the complex
  harmonic spectrum for helium at 800 nm: about $10^{-3}$ at $3\times10^{14}$ W/cm²
  on its finer preset and $8\times10^{-3}$ at $10^{15}$ W/cm² on its strong-field
  preset, with the angular-momentum limit growing with the peak vector potential.
  Nothing is recorded beyond 800 nm, for neon or argon at production accuracy, or for
  the harmonic content of the haCC and argon models: their presets are qualified for
  the current as a whole and a driver whose spectrum lies below the ionisation
  threshold, and no convergence of them is recorded above about 14 eV; the one
  measurement there, of the correlated helium model, found a dependence on the
  atomic window (§6.7, P5). A p shell is run as
  one row for each magnetic sublevel and the signals are added with their weights,
  so that complex spectra add. The argon potential is that of [33], for which
  published calculations give a Cooper minimum of the recombination dipole near
  42 eV [29]. A one-electron argon atom is also wrong in scale below the minimum:
  a calculation made for the provider's proposal on neon and argon finds the
  photoionisation cross-section of this potential, and of the other published
  one-electron potential of argon, between a tenth and a half of optmat's
  measured cross-section from 25 to 40 eV. No harmonic spectrum
  has been compared with another code's or with experiment.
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

- A complex refractive index of helium, neon, argon, krypton and xenon above the
  first resonance, in its public interface and manual (version 0.10.0). It is built
  from the discrete lines, the measured photoabsorption continuum and tabulated
  atomic scattering factors [39], constrained to the static polarisability, and it
  accepts arrays: $10^4$ wavelengths take half a second. It is not in optmat's
  registry of models. Its uncertainty and the intervals in which it is not a model
  are stated in prose and not in the interface; between the first resonance line
  and the ionisation threshold, where its lines have no widths, it is not an
  absorption model. As released it has two defects inside the band
  ([optmat issue 62](https://github.com/LupoLab/optmat/issues/62)): neon's
  absorption is zero from its ionisation energy, 21.56 eV, to 21.6 eV, where the
  measured continuum starts, and helium's has a dip about 4 eV wide near 60 eV,
  made by interpolating through a measured point that lies in the window of a
  narrow autoionising resonance. OEP 10 reports a third, smaller one that is not
  yet in that issue: helium's series of lines stops at $n=60$, a few
  millielectronvolts below the threshold, which leaves the real part just above
  the threshold too high, by about 0.005 atomic units at 25.3 eV, the seventh
  harmonic of 343 nm.
- Scattering factors for a few elements and optical constants for a few solids
  (aluminium, silver, gold, copper, silica, silicon), with no model of a thin film,
  of an oxide layer or of a multilayer, and none of the usual filter materials beyond
  aluminium.
- Ionisation rates for first ionisation, with a default model valid across the
  Keldysh parameter, a barrier-suppression correction [33] and calibration
  to calculations; second ionisation potentials; and, as data, the static
  polarisabilities of He⁺, Ne⁺ and Ar⁺ [56], the one-electron potentials and
  barrier-suppression constants of Ne⁺ and Ar⁺ [33] and one-electron static
  rates of Ar⁺ [64]. It has no rate model for an
  ion and no optical response of one beyond those static values (§3.7).
- No photorecombination dipoles.

What this SEP needs beyond that is in §6.6 and goes to optmat as its own proposal:
solprop takes no material data and no rate formula into itself (SEP 3, decisions D1
and D6).

#### 3.6 Issues and prior decisions

- **Answers #279** (no strong-field-approximation dipole response), which asks for
  this SEP and for the name of the independent single-atom reference: it is the
  atomic provider, and §7 says what can be repeated without it.
- **Gives #371 its use case** (no transverse index structure in free space, waiting
  on one): the gas jet. The term itself is left to a proposal of its own (§2.3),
  which the harmonic band of this SEP is written to use.
- **Does not need #193** (a varying path with loss is refused). The harmonic band
  has its own linear operator, for which a density that varies along z is exact with
  any absorption (§4.2). The refusal stays for the driver, whose band lies below the
  absorption of the gas.
- **Needs #206** (the Cartesian and line grids need a medium constant along z) before
  a gas profile can be used on those grids in phase 8.
- **Bears on #259** (which error norm controls an observable far below the pump): the
  harmonic band is such an observable. It has its own error controls, and the
  driver's phase error times the harmonic order is a term of its budget (§4.4).
- **Takes from SEP 56** (the argon TDCIS target, in progress) three things as they
  are, for every run of this SEP whose driver uses that response: the complement
  policy (§4.8); the drive band, which decides what field the atom sees (§4.1); and
  the band rule, which refuses a run that drives the atom within about 1 eV of the
  model's first line, at 11.94 eV, unless it is overridden. The line is the
  model's and not the gas's, and solprop holds it in a table of its own. The
  rule, and not a default of this SEP, sets how far the driver band of such a run
  reaches (§4.1, Q9).
- **Takes from SEP 60** (the freed-electron current after the atomic window,
  accepted on 2026-12-15 and in progress) the driver's source of a TDSE-driven
  run with a window (§4.8), and the escaped norm in the record of an evaluation,
  which the comparison of §4.6 reads. That SEP measured the need: for a 25 fs
  pulse at 800 nm the source of a 60 fs window differs from that of a window
  covering the pulse by 11 to 12 % over the active band when the current is held
  after the window, and by 0.1 to 0.5 % with the term. The term belongs to the
  driver band and is no part of the harmonic source (§4.3).
- **Shares code with both.** Their open pull requests change the declaration, the
  translation, the source assembly, the binding and the archive of the TDSE
  response. SEP 56 raised the version of the TDSE descriptor to 6 and SEP 60
  raises it to 7. The phases of this SEP that touch that route (5 to 7, 9 and 10)
  start from a `main` that holds both, and the descriptor version of §9 follows
  theirs.
- **Builds on** the TDSE response (SEP 12, 20, 26, 49, 56), the field-scale rule
  (SEP 19), the gas path (SEP 34), the transport of planes (SEP 31), the far-field
  readers (SEP 23, SEP 53) and the extension procedure of the kernel contract (§10
  there), whose set of auxiliary evolving states is empty today and stays empty (§6.2).

#### 3.7 What is published for ions

The overdriven cases of §2.1 ionise the gas more than once, and at the intensities
that do so the ions emit as well [3]. What can be built for them depends on what is
published. The survey below was made for this SEP in the maintainers' library and by
a search of the literature; it lists what was found, not all that exists.

| | He⁺ | Ne⁺, Ar⁺ | Ar²⁺ to Ar⁶⁺ |
|---|---|---|---|
| Ionisation rate | Exact, from hydrogen by scaling | Tunnelling formulae with a static correction fitted to one-electron calculations: for Ar⁺ two published fits that disagree below the barrier [33], [64]; for Ne⁺ one, untested [33] | Tunnelling formulae with spectroscopic ionisation energies; nothing calibrated |
| One-electron potential | The Coulomb potential | Tabulated [33] | None tabulated |
| Many-electron calculation | Not needed | Time-dependent R-matrix calculations, for Ar⁺ [57], [58] | None found |
| Polarisability at the driver | Exact at every frequency | Static [56]; Ar⁺ at 270 nm [3]; the cubic response against wavelength [55] | At 270 nm, without Ar⁴⁺ [3]; the cubic response against wavelength [55] |
| Index and absorption in the harmonic band | Exact | Photoionisation of Ar⁺ calculated [57], of Ne⁺ measured [61] | An opacity code [3] |

**He⁺ and He²⁺.** He²⁺ has no electron and is only the end of the rate equations.
He⁺ is hydrogen with every length divided by $Z=2$ and every time by $Z^2$, the
field multiplied by $Z^3$ and every frequency by $Z^2$. Its rate, its
polarisability, $\alpha_\mathrm{H}(\omega/Z^2)/Z^4$ and so 9/32 atomic units in the
static limit, its photoionisation and its solution of the TDSE all follow from
hydrogen's. The scaling also sets the cost. He⁺ in a driver of wavelength $\lambda$
and intensity $I$ is hydrogen at $4\lambda$ and $I/64$: at 343 nm and $10^{16}$ W/cm²
it is hydrogen at 1.37 µm and $1.6\times10^{14}$ W/cm², and at 800 nm hydrogen at
3.2 µm. For drivers longer than about 260 nm the ion is a long-wavelength problem
for the provider (§6.5).

**Ne⁺ and Ar⁺.** Tong and Lin tabulate a one-electron potential and a
barrier-suppression constant for both ions [33]. For Ar⁺ the constant does not
stand up to a direct test: OEP 11 compares it with the static rates of one
electron of Ar⁺ that [64] tabulates in the same potential, and finds the rate
formed with it between 0.5 and 0.65 of those rates at the two tabulated fields
below the barrier-suppression field, which is where the second ionisation of
argon begins to matter. The correction fitted in [64] follows its own table, and
nothing independent tests it. For Ne⁺ there is the constant of [33] alone.
Whether one electron is enough is another matter. Ar²⁺ has three terms of its ground configuration within about 4 eV,
each a threshold of Ar⁺ [58]. R-matrix calculations find the harmonic yield of Ar⁺
a hundred times greater for $M_L=1$ than for $M_L=0$, and its Cooper minimum at
55 eV in photoionisation and at 60 eV in the harmonic spectrum [57]. An ion made by
tunnelling is aligned: the tunnelling formulae favour the orbital along the field
by the factor $2\kappa^3/F$, ten or more at the fields of interest, so the hole is
mostly there, which is $M_L=0$. The weights of the sublevels of the ion are
therefore not statistical and come from the first ionisation step. Nor are they
constant: spin–orbit coupling moves the hole, so that the probability of finding
a hole made along the field still there falls from 1 to 1/9 and returns, with
the period of the fine-structure splitting, 23.3 fs in Ar⁺ and 42.7 fs in Ne⁺,
a motion calculated for neon in [62]; its average over a period is 5/9. A pulse
shorter than the period sees the ion as it was made, and a longer one sees the
motion. For $M=0$ at
390 nm, the channels of the ¹D threshold dominate the spectrum, and interference
between the channels of the three thresholds changes single harmonics by up to two
orders of magnitude [58]; a one-electron ion has one channel. The calculations
of [57] and [58] are the benchmark for a one-electron Ar⁺ (V40): [57] for the
sublevels and the minimum, [58] for the thresholds. Time-dependent
configuration interaction with single excitations is restricted to closed shells
[57], which excludes Ar⁺ to Ar⁵⁺, and no coupled-channels calculation of a
rare-gas ion was found.

**Ar²⁺ to Ar⁶⁺.** The one published treatment takes the potential form of [33] with
the charge of the ion and fits its parameters to the ground-state energy of each
ion [3]. The parameters are not printed. It gives the populations and the spectra
of single ions, and states that a macroscopic model of harmonic generation in a gas
of several ionising species was beyond the computing of its day. No calibrated rate
exists for these stages. Measured yields of Ar⁺ to Ar⁶⁺ across a focus agree fairly
well with the tunnelling formula [59], and the appearance intensities of the charge
states of the five rare gases at 1053 nm are described by the suppression of the
barrier [60]. Both test a rate model (V42).

**Polarisabilities at the driver.** Multiconfiguration calculations give 12.06,
7.18, 5.01, 3.03, 2.46 and 2.21 atomic units at 270 nm for Ar, Ar⁺, Ar²⁺, Ar³⁺,
Ar⁵⁺ and Ar⁶⁺ [3]. That is one wavelength, without Ar⁴⁺, and one component of the
tensor where an open-shell ion needs the mean over its sublevels; and the value
for Ar³⁺ lies below the static value of a coupled-cluster calculation, 3.55
atomic units, which no dispersion below the first line allows (OEP 11). The cubic
response is better known: its dispersion is calculated for He⁺ and for neon, argon
and krypton to the sixth stage, and it falls by a factor of about six from Ar to
Ar⁺ [55]. The authors of [55] note that no optical property of these ions, linear
or nonlinear, had been measured. How much the linear values matter depends on the
driver. Against the polarisability $-e^2/m_e\omega^2$ of the electron it set free,
that of Ar⁺ is 21 % at 270 nm, 13 % at 343 nm, 5 % at 515 nm, 2 % at 800 nm and
1.3 % at 1030 nm, and that of He⁺ is below 1 % throughout. What a propagation
gains when an atom becomes an ion is the difference from the neutral, which for
argon is −13 %, −8 %, −3 %, −1.4 % and −0.8 % of the electron's at the same
wavelengths. For the drivers of this SEP the static value [56] and two sum rules
are enough: below the first line of an ion they bound its polarisability between
two curves, which fix that of Ar⁺ to 6 % at 270 nm and to 0.4 % at 1030 nm
(OEP 11). The values at 270 nm are then a check and not an input, and an ion
with no published static value, of which Ar⁴⁺ is one, has no model.

**The harmonic band.** No index of an ion has been measured. The photoionisation of
ions is measured in merged beams; a review of 2006 lists He⁺, Ne⁺, Ne³⁺ and Ne⁴⁺
and reports no measurement for an ion of argon at that date [61]. A later
experiment on Ar⁺ is cited in [58]; it and other later measurements were not read
for this SEP. The absorption of the argon ions in [3]
is from an opacity code with screened hydrogenic levels, and mattered little there
because the coherence length was far below the absorption length.

**What follows.** He⁺ can be treated completely. Ne⁺ and Ar⁺ have a rate, a
potential and a benchmark. The higher stages of argon can enter the rate equations
and the SFA source, with uncalibrated rates and a relative claim, and no more: a
TDSE for them needs potentials that would have to be made and validated first,
which is not proposed here. The needs of §6.6 and §6.7 are graded accordingly.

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
dispersion, $i(\omega/c)(n-1)\tilde E$ on the axis and to first order in $n-1$.
solprop's driver equation is (1) with the linear part of the current taken into the
operator and the rest kept as the source.

The field is split by frequency, $E=E_d+E_x$. The **driver band** $\mathfrak B_d$ is
the active band of the run's frequency grid. The **harmonic band**
$\mathfrak B_x=[\omega_a,\omega_b]$ lies above it and does not touch it. The model of
this SEP is (1) projected on each band with three statements about the current:

1. **The atoms are driven by $E_d$ alone.** The current they return,
   $J[E_d]$, is nonlinear and non-perturbative in $E_d$ and has content at all
   frequencies. Where the driver's response declares a drive band (SEP 56),
   $E_d$ in this statement is the field after that band: the atoms see nothing
   above its stop, whatever the grid holds there.
2. **In $\mathfrak B_d$** the driver equation is unchanged: the rate models, or the
   TDSE response with its first order removed (SEP 12).
3. **In $\mathfrak B_x$** the source is the projection of $J[E_d]$, and the response
   of the medium to $E_x$ itself is linear, with the refractive index and absorption
   of optmat for the species present at each time.

Write the current of an atom in both fields as
$J[E_d+E_x]=J[E_d]+J'[E_d]\,E_x+\dots$ The model keeps the first term exactly and
the second with $J'[0]$, the response of the undriven species. What that neglects,
and what bounds each part (the bounds are the entries of the budget of §7.4):

- **The terms of second and higher order in the harmonic field:** ionisation of the
  gas by the harmonics it has generated, and their mixing with one another. They are
  small by the ratio $|E_x|/|E_d|$ at the atom, which the run measures at every
  source plane and reports. An integrated conversion efficiency does not bound a
  local field ratio and is not used as a bound. The fraction of the gas that the
  harmonics ionise is computed as well, from the photon fluence of the band and
  optmat's cross-sections at every source plane, and listed beside the fraction
  ionised by the driver.
- **The change of an atom's linear response to the harmonics while the driver acts
  on it,** $(J'[E_d]-J'[0])\,E_x$. This term is of first order in $E_x$, like the
  propagation that is kept, and is not small by any field ratio. Part of it is kept:
  the loss of absorbers as the gas ionises enters through the populations (§4.2).
  The rest, the dressing of the continuum by the driver and the sidebands of a
  harmonic at $\omega\pm2\omega_0$, is dropped. Nothing a run computes bounds it.
  Phase 10 measures it in three steps that are kept apart (§11): on single atoms
  driven by the driver and a weak probe in the harmonic band; in the band, with the
  driver's record held fixed; and in the driver, propagated again with the harmonic
  field acting on its atoms. A comparison at a fixed driver cannot show a change of
  the driver, so the second step does not stand for the third. Until the first
  exists no result of this SEP is called qualified (§4.12).
- **The feedback of harmonics on the driver.** The feedback found in the
  literature is that of the low harmonics, from the third to the ninth
  [24], [9]. In a TDSE-driven run the driver band reaches up to a margin below the
  first resonance of the gas, and the orders inside it are part of the field the
  atoms see. Which orders those are depends on the gas and the wavelength, and the
  table below gives them for the cases of §2.1. The resonance that counts is the
  atomic model's, which need not be the gas's, and where the response has a rule
  of its own that rule sets the reach (below, for argon TDCIS).
- **The current between the bands,** from the first resonance to the ionisation
  threshold. The atomic models do not damp the resonances there [9], optmat has no
  absorption model for the interval (§3.5), and a harmonic in it is reabsorbed within
  micrometres at the pressures of interest. Neither band covers it, and
  $\omega_a$ is never below the threshold. An order that falls in the interval is
  neither propagated nor fed back, and the run names it. No part of this SEP
  computes the field of such an order, so no phase of it can bound what that field
  does to the atoms. Phase 10 measures a sensitivity, the strength of a field at
  that frequency that would change the harmonic source by the tolerance of the
  budget, and the term stays open until the interval has a linear model (Q16).
- **The atom's own linear response in $\mathfrak B_x$.** Because the atoms are not
  driven by $E_x$ their current holds none, so nothing has to be subtracted, and the
  wrong absorption of a one-electron atom [25] never enters.

| Gas (first resonance, threshold) | Driver | Last order in $\mathfrak B_d$ | Orders in the interval | First order in $\mathfrak B_x$ |
|---|---|---|---|---|
| Helium (21.2 eV, 24.6 eV) | 343 nm | 5 | none | 7 |
| | 400 nm | 5 | 7 | 9 |
| | 515 nm | 7 | 9 | 11 |
| | 800 nm | 13 | 15 | 17 |
| | 1030 nm | 17 | 19 | 21 |
| Neon (16.7 eV, 21.6 eV) | 343 nm | 3 | 5 | 7 |
| | 515 nm | 5 | 7 | 9 |
| | 800 nm | 9 | 11, 13 | 15 |
| | 1030 nm | 13 | 15, 17 | 19 |
| Argon (11.6 eV, 15.8 eV) | 343 nm | 3 | none | 5 |
| | 515 nm | 3 | 5 | 7 |
| | 800 nm | 7 | 9 | 11 |
| | 1030 nm | 9 | 11, 13 | 15 |

The table is for orientation; a run takes the line positions and thresholds from
optmat. It shows that the split is clean for helium at 343 nm and for argon at
343 nm, and that for the other short-wavelength cases one low order lies in the
interval: the fifth harmonic of 343 nm in neon, the seventh of 400 nm in helium,
at 21.70 eV, and the ninth and seventh of 515 nm in helium and neon, the latter
on the 73.6 nm line of neon. For those cases the
action of that order on the driver is outside the model, the run says so, and the
result is an extrapolation of the split that no phase of this SEP closes. The
400 nm row matters because the provider's atomic benchmark of the correlated
helium model is there (§6.7, P5): a comparison of single atoms is untouched by
the interval, and a propagated run at 400 nm is not `qualified` whatever that
comparison finds (§4.12). An
order of the driver band within 1 eV of the first resonance is reported as well,
because the response there depends on where the atomic model puts the line: the
seventeenth of 1030 nm in helium, at 20.46 eV, and in argon the third of 343 nm,
the seventh of 800 nm and the ninth of 1030 nm, which all lie at 10.83 to
10.85 eV.

**With argon TDCIS as the driver's response the table does not hold as it
stands.** The table places the driver band by the lines of the gas. That model's
first line is at 11.94 eV, where argon's are at 11.62 and 11.83 eV, and SEP 56
refuses a run whose atom is driven within about 1 eV of it (its sections 4.4
and 5): near the line the step of the driver collapses, and with a cubic
replacement the source there is not the model's response. Its runs, at 800 nm,
meet the rule with a drive band that stops at 9.96 eV (124.5 nm), and its record
gives the provider's argon preset as qualified for the part of the current that
the complement's source keeps between 0.4 and 10.9 eV, up to
$2\times10^{14}$ W/cm². Under that band the last order the atom sees is lower
than the table's in three of its four argon rows:

| Driver | Last order in $\mathfrak B_d$ by the table | Last order the atom sees | Orders neither seen by the atom nor in $\mathfrak B_x$ |
|---|---|---|---|
| 343 nm | 3 | 1 | 3 |
| 515 nm | 3 | 3 | 5 |
| 800 nm | 7 | 5 | 7, 9 |
| 1030 nm | 9 | 7 | 9, 11, 13 |

The order at 10.84 eV is the one lost in three of the rows. It lies 1.10 eV
below the model's line, at the edge of the rule's margin, so a drive that kept
the whole of that order with the width of a short pulse would be refused. Argon
at 343 nm is therefore clean by the lines of the gas and not with this response:
its third harmonic is in the uncovered interval, which for this response begins
at the stop of the drive band and not at the first resonance. The run reports
the orders of the last column as it reports an order between the bands, and the
same limit on its claim applies (§4.12). Two further limits come with the
response. The rows other than 800 nm take the same stop for the band and have no
run or qualification behind them. And the preset's limit of $2\times10^{14}$
W/cm² lies below the intensities of overdriven generation in argon (§2.1), so a
driver of that kind with this response is outside the preset's validity whatever
its band.
A rate-driven run has no atom in its driver and is not touched by any of this,
and nor is a run with a one-electron argon, for which no such rule exists;
whether one is needed there is part of Q9.

#### 4.2 The equation of the harmonic band

Let $N_b(r,z,t)$ be the number density of a bound species $b$ (the neutral atom, an
ion, a buffer gas) and $a_b(\omega)$ half its complex susceptibility per particle,
which is its refractivity per particle to first order: $n-1=\sum_bN_ba_b$. For a
polarisability $\alpha_b$ in SI units, C m²/V, which is how optmat's registry
gives it, $a_b=\alpha_b/2\varepsilon_0$; the conversion is made once, at
translation. In the
harmonic band optmat supplies $a_b$; where it comes from atomic scattering factors
[39], $a_b=-(r_e\lambda^2/2\pi)\,(f_1-if_2)$ and the photoabsorption cross-section is
$\sigma_b=(2\omega/c)\operatorname{Im}a_b=2r_e\lambda f_2$. The polarisation of the
bound species is $\varepsilon_0N_b(t)\,(2a_b\star E_x)(t)$, the response of the
particles present at time $t$, and the current of the free electrons, of density
$N_e(r,z,t)$, obeys $\partial_tJ_e=e^2N_eE_x/m_e$, the law of solprop's plasma
response. Putting both currents into (1), in the driver's retarded time with frame
slowness $\beta_1(z)$,

$$\partial_z\tilde E_x=i\big[k_z^{(0)}-\omega\beta_1\big]\tilde E_x
+\frac{i\,\omega^2}{c^2k_z^{(0)}}\,\mathcal F\Big[\sum_bN_b\,\big(a_b\star E_x\big)\Big]
-\frac{i\,e^2}{2\varepsilon_0m_ec^2k_z^{(0)}}\,\mathcal F\big[N_e\,E_x\big]
-\frac{\omega}{2\varepsilon_0c^2k_z^{(0)}}\,\tilde J_x,\tag{2}$$

where $a_b\star E_x$ is the field filtered by $a_b(\omega)$, $\mathcal F$ is the
transform to $(k_\perp,\omega)$, and $\omega$ and $k_z^{(0)}$ outside a transform are
those of the bin the term is written to. For a stationary electron density the third
term is $i(\omega^2/c^2k_z^{(0)})\,N_ea_e$ with
$a_e=-r_e\lambda^2/2\pi=-e^2/(2\varepsilon_0m_e\omega^2)$. The order of the
operations matters when a density changes during the pulse: a bound species filters
the field and is then multiplied by its density, and the free electrons are
multiplied by their density and then take the factor of the bin they arrive in. For
a probe at $\Omega$ and a density modulated at $\nu$ the two orders differ at the
sideband $\Omega+\nu$ by the factor $(1+\nu/\Omega)^2$, and only the second is the
plasma current law.

Three statements fix the approximations of (2).

- **Diffraction is exact and not paraxial,** and every medium term carries the
  obliquity factor $\omega/(c\,k_z^{(0)})=1/\cos\theta$ that (1) gives it. With it
  the axial energy flux (§4.10) is conserved by a lossless medium, uniform or not;
  without it a real, stationary index that varies across the beam changes the flux
  at first order in the refractivity.
- **The medium terms are of first order in the susceptibility.** Against the exact
  one-way wave number of a uniform medium,
  $\sqrt{(\omega/c)^2(1+\chi)-k_\perp^2}$, the error is a phase
  $(\omega/2c)(n-1)^2/\cos^3\theta$ per unit length: $4\times10^{-4}$ rad/mm for
  helium at 10 bar and 13.5 nm on the axis. It is recorded in the budget.
- **The band's grid holds propagating columns only.** Its largest transverse wave
  number is far below $\omega_a/c$; a grid on which $\cos\theta$ would fall below
  0.95 is refused, and no evanescent or grazing column exists in the band.

**A density that varies along z.** Write $N_b=N_0(z)\,p_b^0+\Delta N_b(r,z,t)$,
with $N_0(z)$ the gas density on the axis and $p_b^0$ the populations before the
pulse. The first part commutes with the diffraction term, and (2) has the exact
solution over a step $h$

$$\tilde E_x(z+h)=e^{\Lambda(h)}\Big[\tilde E_x(z)+\int_0^he^{-\Lambda(s)}\,
\tilde S(z+s)\,ds\Big],\qquad
\Lambda(s)=i\big[k_z^{(0)}s-\omega\!\int\!\beta_1\big]
+\frac{i\,\omega^2}{c^2k_z^{(0)}}\sum_bp_b^0a_b\!\int_z^{z+s}\!\!N_0\,dz',\tag{3}$$

with $\tilde S$ the remaining terms. The gas enters the homogeneous propagator
through its column density alone, for any profile and any absorption. The adiabatic
certificate and the refusal of a lossy varying path, which the driver's operator
needs because it keeps $n$ inside the square root (#193), do not arise. The
statement is about the propagator: a source behind an absorber and the same source
in front of it give different fields at the exit, through the integral.

**Populations that change during the pulse, and a density that varies across the
beam,** are the remainder: the terms of (2) in $\Delta N_b$ and in $N_e$. Together
they are a bounded linear operator on the band, and its action on the field is not
part of a source that can be interpolated between planes, because it needs the
field it acts on. It is divided once more. For each interval the populations and
the electron density are averaged over radius and time, with the intensity of the
band at the start of the interval as the weight (that of the source where the
field is still zero). The averages are numbers. Their terms are diagonal in
$(k_\perp,\omega)$, commute with everything in $\Lambda$ and are added to it:
$p_b^0$ in (3) becomes the average $\bar p_b$ of the interval, and the average
electron density joins the sum with $a_e$. What is left, $M(z)$, is the departure
from the averages. The step is a symmetric splitting of $M$ alone,

$$\tilde E_x(z+h)=e^{\frac h2M(z+h)}\Big\{e^{\Lambda(h)}\Big[e^{\frac h2M(z)}\tilde E_x(z)
+\int_0^he^{-\Lambda(s)}\,\tilde S_J(z+s)\,ds\Big]\Big\},$$

with $\tilde S_J$ the atomic source alone. A cancellation that is uniform, the
absorption of a neutral gas taken out again as it ionises everywhere, is then
inside $\Lambda$ and exact at any size of the two terms. The error of the
splitting comes from $M$ and the source together, and applying the exponentials
on sub-steps does not reduce it. For $\Lambda=-as$, $M=a$ and a constant source
the exact field after one step from zero is $h$, and the step above gives
$h\cdot2\sinh(ah/2)/(ah)$: $1+(ah)^2/24$ for a small step, and 14.8 at $ah=10$.
Four rules follow.

- **Every step is bounded, by a norm of the operator.** $M$ is not a multiplication
  by one symbol. A bound species filters the field at the frequency it arrives
  with and is then multiplied by its density, and the free electrons are
  multiplied by their density and take the factor of the bin they arrive in, so a
  sum of the responses weighted by the densities, taken at one time and one
  frequency, can vanish while the operator does not. For
  $a_0=-2A/\omega^2$, $a_1=a_e=-A/\omega^2$ and departures
  $\Delta N_1=\Delta N_e=-\Delta N_0=d(t)$ that sum is zero at every time and
  frequency, and the element of $M$ from $\Omega$ to $\omega$ is
  $\tilde d(\omega-\Omega)\,A\,(\Omega^{-2}-\omega^{-2})$ times the common factor.
  The bound is therefore a sum over the terms of (2), each the product of the
  norms of its factors, with no cancellation between terms:

  $$\lVert M\rVert\le\frac{1}{\cos\theta_\mathrm{min}}\Big[\frac{\omega_b}{c}\sum_b
  \max_{\Omega\in\mathfrak B_x}|a_b(\Omega)|\;\max_{r,t}|\Delta N_b|
  +r_e\lambda_a\,\max_{r,t}|\Delta N_e|\Big],$$

  with $\Delta N$ the departures from the averages of the interval,
  $\lambda_a=2\pi c/\omega_a$ the longest wavelength of the band and
  $\cos\theta_\mathrm{min}$ the smallest obliquity of its grid, at least 0.95.
  The factors are those of (2): a filter by $a_b$, a multiplication by a density,
  and the multiplier $\omega^2/c^2k_z^{(0)}$ or $e^2/2\varepsilon_0m_ec^2k_z^{(0)}$
  of the bin written to, each at its largest in the band. The transverse
  transforms are unitary on the band's lattice and the projection on the band does
  not increase a norm, so the sum bounds the projected operator. It is known
  before the step. An interval
  on which $\lVert M\rVert h$ exceeds `split_tolerance` (0.2 by default, an error
  of $2\times10^{-3}$ of the step's contribution in the example) is divided as a
  whole: the averages, the integral of the source by (6) and both exponentials are
  formed again on each part, at no atomic cost. No interval relies on a check made
  on another. The bound gives no credit to a cancellation that is not uniform, so
  it divides more often than a sharper one would; V26 compares it with the norm of
  a small operator assembled explicitly.
- **The columns that $M$ couples stay in step.** The splitting applies $M$ as if
  the columns it couples kept their relative phase over the interval. Two
  flux-normalised columns with $h\Lambda=\operatorname{diag}(0,4\pi i)$ and a
  stationary lossless coupling $hM=0.1\,i\,\sigma_x$ pass the bound above; the
  step, and the same step in two halves, both transfer an amplitude
  $\sin0.1=0.0998$ and conserve the flux, and the exact transfer is
  $0.1\,|\sin r|/r=1.27\times10^{-5}$ with $r=\sqrt{(2\pi)^2+0.1^2}$. A repetition
  at half the step and the balance of the flux are both blind to it. For a phase
  separation $\delta$ between two coupled columns the step transfers
  $\lVert M\rVert h$ where the exact transfer is
  $\lVert M\rVert h\,\operatorname{sinc}(\delta/2)$, a relative error of
  $\delta^2/24$ for a small separation. The separation is known from $\Lambda$
  before the step, at no atomic cost: it is the largest difference of
  $\Lambda(h)$, in modulus, between two columns $(k_\perp,\omega)$ that lie within
  the transverse bandwidth of the densities and the bandwidth kept of the
  populations of one another. An interval on which it exceeds
  `split_phase_tolerance` (0.5 by default, 1 % of the transfer) is divided as a
  whole, independently of the first rule.
- **Nothing overflows.** The exponentials of $M$ are applied by a truncated Taylor
  series whose remainder is below rounding at the bound of the first rule.
  $e^{-\Lambda(s)}$ is
  never formed: the integral is evaluated as $e^{\Lambda(h)-\Lambda(s)}\tilde S_J$,
  which decays, however thick the absorber.
- **The constant is measured.** Check intervals are repeated at half the step, with
  a source in them and with a field at their start, and the difference is the
  entry of the splitting in the budget (§4.4). It measures the first rule's
  remainder and not the second's, which the example shows it cannot see.

A real and stationary $M$ conserves the flux to the truncation. A real $M$ that
changes in time does not: it moves energy between frequencies, and the balance (12)
carries that exchange as work of the medium (§4.11).

The product of a density and the field is formed on the band's own time lattice,
the envelope of the band about its centre frequency, padded on both sides by the
bandwidth kept of the populations, and projected back on the band. What the product
puts outside the band is dropped and its power recorded. The remainder carries two
effects that matter in an overdriven target: the absorption and dispersion of the
neutral gas are replaced by those of its ions as the gas ionises, and the free
electrons shift the phase of the harmonics. Ionised helium is not transparent:
He⁺ has its Lyman lines from 40.8 eV and absorbs in its continuum above 54.4 eV,
inside a typical band. The form for the bound species assumes that a population
changes slowly on the scale of the memory of $a_b$, which fails at a narrow line.

**Where the linear data do not hold.** Each species has intervals for which optmat
declares no model: between its first resonance and its threshold, and at the lines
of an ion. The band is checked bin by bin against those intervals for every species
whose population passes a floor anywhere in the run, a buffer gas included. Bins
inside one are propagated with the background index of that species, marked in the
output, and masked by the readers. The driver's active band and its collar are
checked in the same way against the interval between the bands.

Masking a bin does not confine its error when a population changes in time. In (2)
the field is filtered by $a_b$ and then multiplied by $N_b(t)$, so the field of an
excluded bin at $\Omega$ arrives at $\Omega+\nu$ with the amplitude
$\tilde N_b(\nu)\,a_b(\Omega)\,\tilde E_x(\Omega)$, for every $\nu$ in the spectrum
of the population: the Lyman lines of He⁺ in a band of helium that is being
ionised are the case in point. The true response of an excluded bin is not known,
and no sweep of substitutes that is blind to the phase bounds what it sends
elsewhere. In the model of two bins over a unit length, $A'=\kappa A+1$ for the
excluded bin and $B'=i\Delta B+\epsilon\kappa A$ for an admitted one, with
$\Delta=2\pi\cdot37$, the admitted bin ends at
$B/\epsilon=(e^\kappa-1)/(\kappa-i\Delta)$. That is zero with no response and for
every disperser $\kappa=2\pi i\,10^n$, and at most $1/\Delta=0.0043$ in modulus
for every absorber; at $\kappa=i\Delta$, where the excluded bin is phase matched
to the sideband, it is one. A family raised by decades settles and misses the
largest value by a factor of 230. Three statements replace the claim of a bound.

- **Reach is exact.** An admitted bin can receive from an excluded bin only if
  the two lie within the bandwidth kept of the populations of each other and the
  excluded bin carries a source or a field. A bin out of reach of every excluded
  bin is untouched, up to the part of the populations' spectrum that was dropped,
  whose norm is recorded. With stationary populations no bin is in reach.
- **Within reach the run measures a sensitivity.** The band, whose integration
  costs little, is integrated with a family of substitutes in the excluded bins:
  the background, no response, an absorber and a disperser each raised by
  decades, and, for each pair of an excluded and an admitted bin in reach, the
  substitute whose wave number is that of the pair's phase matching, which in the
  two-bin model above is the largest case for any response that does not amplify
  ($|\varphi_1(x)|\le1$ for $\operatorname{Re}x\le0$). The largest difference in
  each admitted bin is carried with the bin as a sensitivity. A bin in which it
  exceeds the tolerance of the budget is marked as coupled to excluded data and
  treated by the readers as an excluded bin is.
- **A sensitivity closes no term.** A bin in reach is `qualified` (§4.12) only
  where the excluded response has a stated admissible range and the family covers
  it: for the lines of an ion whose positions and strengths optmat gives, the
  one open quantity is the width of each line, from its natural width to the
  width of a bin. The family is then run over that range, on widths close enough
  that the difference changes by less than the tolerance from one to the next,
  and the largest difference is the bound. Where the excluded interval has no
  data, as between the first resonance and the threshold of a neutral, there is
  no such range, and a bin in reach of it stays unqualified whatever the
  sensitivity.

**Who owns the populations** is fixed for each mode in §4.6, §4.8 and §4.9.

#### 4.3 The source

An atom contributes a current moment $j(t)$ (A m): $j=\dot D$ for a dipole $D(t)$
from the SFA, and the provider's total current of one atom from the TDSE, counted
for a p shell as §4.6 says. With
$N_\mathrm{at}(r,z)$ the density of emitters,

$$\tilde J_x(r,\omega,z)=\frac{i}{\omega}\,N_\mathrm{at}\;
\mathcal P_x\int g(t)\,\dot j(t)\,e^{i\omega t}\,dt,\tag{4}$$

with $\mathcal P_x$ the projection on $\mathfrak B_x$ and $g$ the gate of the atomic
window. This is the edge-free rule of SEP 26, which is written there in the internal
convention; in the optics convention, with $g\,j$ zero at both ends of the window,
integration by parts gives

$$\frac{i}{\omega}\,\mathcal F[g\,\dot j]=\mathcal F[g\,j]+\frac{\mathcal F[g'j]}{i\omega}.$$

The current of the freed electrons does not vanish at the end of the window.
Transformed as it stands, $\mathcal F[g\,j]$ carries the spectrum of the gate
across the harmonic band, far above the harmonics; the second term removes it,
because $\dot j$ of a free electron follows the field and has no content in the
band.

For the same reason the continuation of SEP 60 is no part of (4). That term goes
on driving the escaped electrons after the window in the driver's source: it is
$(e^2/m_e)$ times the escaped norm, held after the window at its last value, the
field handed to the atom and a weight made of the two gates. A constant norm
times a field of the driver band has no content in $\mathfrak B_x$, so nothing
is lost by leaving it out, and adding it would bring only the spectrum of its
weight into the band. The harmonic projection is therefore formed from the rows
of the atomic call and never from the driver's assembled source.

- **Where the provider returns the total acceleration,** $\dot j$ is that and (4)
  is used as written. This is the observable that the harmonic band asks of the
  provider (§6.7, P1).
- **Where it returns the current alone,** (4) has two discretisations: the
  right-hand side above with the analytic derivative of the gate, as SEP 26 has it
  for the driver, and the left-hand side with a spectral derivative of the samples.
  For a gate that is a trigonometric polynomial they are the same numbers, because
  the product rule holds exactly on the lattice. Neither is safe by construction.
  The sampled current is not periodic, its values at the two ends of the lattice
  differ, and what it holds above the Nyquist frequency folds through the gate into
  the band: for $j=3t^2-2t^3$ on $[0,1)$ with $g=\sin^2\pi t$ on 256 samples both
  forms give the twentieth bin eight times its value, and both converge as the
  inverse square of the number of samples. The requirements are therefore on the
  gate and on a measurement. The ramps of the gate vanish with at least three
  derivatives at both ends and are resolved by the lattice; the error of the path
  is measured against a supplied acceleration and on the finer lattice of §4.4
  (V24); and phase 5 fixes the discretisation by that test. The acceleration, which
  needs none of this, is asked of the provider for that reason (§6.7, P1).

  A current that was itself made by integrating an acceleration on the returned
  lattice carries the response of that quadrature as well. The provider's SAE
  solver forms its current so, with a piecewise-cubic rule whose interior weights
  are $(-1,13,13,-1)\,\delta t/24$. A tone that advances by the phase $x$ per
  sample is returned multiplied by
  $x\,[13\cos(x/2)-\cos(3x/2)]/[24\sin(x/2)]$: 0.756 at three samples a period,
  which is the upper edge of the band at the default guard, 0.982 at six, and
  within $10^{-3}$ of one only beyond twelve. The comparison on a lattice of half
  the spacing (§4.4) measures this error where it is made, and a tone near the
  upper edge of the band is part of the qualification of either observable (V13).
- **For the SFA** the dipole and its derivatives vanish at both ends of the window
  and $\tilde J_x=-i\omega\,N_\mathrm{at}\,\mathcal P_x\tilde D$.

The first-order current $j_1$ of the atom is confined to the driver band, but its
product with a gate of finite length is not, and its leakage is compared with
harmonics many orders below it. Where the provider returns $j_1$, as it does for the
driver's source, (4) is formed from $j-j_1$ in the harmonic band as well: the
physical content of $j_1$ there is zero, and the subtraction removes the largest
leaking term. In every case the leakage of a purely linear atom through the gate is
measured (V24) and bounded in the budget.

#### 4.4 Sampling without refining the driver's grids

The driver's grids resolve the driver. The harmonic field has $10^2$ to $10^3$ times
the frequency and, where the driver's wave front is curved, that many times the
transverse phase gradient. The harmonic band is therefore not a state of the
driver's march. A run is three passes (§6.1): the driver is propagated and its field
recorded; sources are evaluated at **source planes** chosen from the record; and the
band is integrated from the sources. Nothing flows back from the second and third
passes to the first, so they can choose their own samples, and refine them, with the
whole driver known. Three factorisations keep the number of atoms small, and each
is controlled by a measured error, not by a monitor of a spectral tail.

**Time.** The atoms of a source plane are driven on a lattice of spacing
$\delta t_a=T/M$, with $T$ the time window of the run, on which the driver is
evaluated by exact trigonometric interpolation of its band-limited spectrum. The
harmonic band's frequencies are a contiguous subset of the comb $2\pi k/T$, and the
band is held as that many complex amplitudes, a few thousand for 100 eV of bandwidth
in a 100 fs window. $M$ is chosen plane by plane from the field of that plane: the
Nyquist frequency must exceed, by the factor `guard`, the upper edge of the band and
the classical cut-off $I_p+3.17\,U_p$ of every emitter at the largest field of the
plane, so that a beam that reaches its focus inside the target is covered where it
is strongest. An atom emits above any band, and the power in the upper third of the
lattice's spectrum does not bound what has folded: a line at 86 cycles of the window
sampled at 96 points appears at bin 10 and leaves $10^{-28}$ of its power in the
upper third. The bound is a comparison. On **check planes** (the first, the last,
the plane of highest field and every `check_every`-th) the atom in the strongest
field is evaluated again on a lattice of half the spacing, and the difference of the
two complex sources inside the band, over the norm of the source, must be below
`lattice_tolerance`.

The comb has the spacing $2\pi/T$, and it holds a field without aliasing only if
all that reaches a plane fits into one window. In the driver's frame a
contribution from the position $z'$ in the column $k_\perp$ arrives at $z$ with
the delay $\partial_\omega\operatorname{Im}[\Lambda(z)-\Lambda(z')]$: the slip of
the harmonics against the frame, the longer path of an oblique column and the
dispersion of the gas. Two equal contributions one window apart have the factor
$1+e^{i\omega T}=2$ at every bin of the comb, four times the energy of one, where
the true sum over a band of whole fringes is twice; and no refinement of the
atomic lattice at a fixed $T$ shows it. Before the band is integrated, the spread
of the arrival times over the source planes, the columns and the bins that carry
a source is computed from $\Lambda$, which needs no atom, and added to the
duration of the emission. Where the sum exceeds the share `window_fill` of $T$
(0.8 by default) the band is held on a comb of spacing $2\pi/mT$, with the
smallest power of two $m$ that restores the margin. The atoms are still driven in the
window $T$: their gated currents vanish at its ends, so the finer comb is their
exact transform and only the march grows, by the factor $m$. A band that would
need $m$ above `max_window_factor` is refused. In a jet the spread is attoseconds
to femtoseconds and $m=1$; along a metre of capillary it can reach a picosecond.

The finer comb is the transform of the gated trace, and it cannot be made from
the trace's values on the coarser comb inside the band. On 256 samples the gated
trace $\cos(2\pi\,16\,t/T)\sin^4(\pi t/T)$ has a transform that vanishes on the
bins 20 to 25 of the comb $2\pi/T$, as a trace of zeros does, and is not zero at
the half-bins between them. The comb is therefore fixed before any trace is
discarded. In a one-way run and in a replay the whole record of the driver exists
before the first atom is solved: $m$ is computed then, with the length of the
atomic gate standing for the duration of the emission, and every source plane is
formed on that comb. In the shared construction (§4.8) the currents are projected
while the driver is still marching, before the spread is known. Their projections
are kept on the comb of `max_window_factor`, of which every comb of a smaller
power of two is an exact subset, and the comb of the band is chosen from them
when the record is complete. A stored projection carries its comb. Where a file
holds projections on a coarser comb than a band needs, those rows are replayed
and charged to the ledger as replays (§4.8); they are never interpolated in
frequency.

**Radius.** The response of an atom is equivariant under translation in time and
odd under reversal of the field. For any functional $\mathcal R$ that maps the field
at an atom to its current, and $s=\pm1$,

$$\mathcal R\big[s\,E(\cdot-\tau)\big](\omega)=s\,e^{i\omega\tau}\,\mathcal R[E](\omega).\tag{5}$$

This is exact for the SFA and for the TDSE of an atom. The source at a set of
**atom nodes** $r_j$ is factored as $\tilde J_j=s_j\,e^{i\omega\tau_j}B_j$, the
factor $B_j(\omega)$ is interpolated in $r$ by a cubic, and the source on the
harmonic band's own radial nodes is $s(r)\,e^{i\omega\tau(r)}B(r,\omega)$. The
factorisation is exact for any $\tau$ and $s$. They are chosen to make $B$ smooth
in $r$ and in $z$, and they are defined on one chain of references, so that a shift
of the whole beam in time is a delay and never a rotation left in $B$.

- **The reference waveform** of a position is the driver's waveform at its
  reference node: the axis, or the node of greatest fluence where the fluence on
  the axis is below a tenth of that. Where the reference node changes, both nodes
  are measured at that position and the chain continues without a jump.
- **The common delay** $\tau_c(z)$ is zero at the first position of the record and
  grows by increments, each the shift that maximises the correlation of the
  reference waveform of one position with that of the position before it. An
  increment is kept below an eighth of the local period: where two accepted steps
  of the driver are further apart than that, the record is evaluated between them
  (§5.3) until they are not. No sign is taken here. A change of the
  carrier-envelope phase by $\pi$ through a focus is then half a period of delay,
  reached continuously. What a delay cannot express, the slip of the envelope
  against the carrier, stays in $B$ as a slow change, which the control of the
  source planes measures.
- **The relative delay** $\tau_r(r,z)$ and the sign $s(r,z)$ are those that
  maximise the modulus of the correlation of the waveform at $(r,z)$ with the
  reference waveform of the same position, and $s$ is the sign of that
  correlation. They are followed outwards from the reference node, each node
  searched within a quarter of the local period of its neighbour's value, and
  compared with the position before. For a pulse of few cycles a reversal and a
  shift of half a period are different waveforms, and the correlation chooses
  between them. Neither choice is an error, since the factorisation holds for
  both, and the check atoms below measure the smoothness of $B$ that results.
- **The delay** of (5) is the sum, $\tau=\tau_c+\tau_r$.

A correlation of the whole waveform exists when one frequency component has a
zero, does not need the reference frequency to lie on the comb, and turns a node
of the beam, where the field changes sign, into a change of $s$. Because every
increment is far below half a period the chain cannot slip by a period, which
would make $B$ jump at every frequency that is not a multiple of the driver's.
The trial fields of a multistep driver are placed on the same chain (§4.8).

The common delay is not a refinement. In the driver's frame the carrier slips
against the envelope with the plasma and the focus, by a few radians of the
driver's phase across a jet and so by a hundred radians of a harmonic of order
forty: that rotation is the phase matching. A delay taken against the axis of
each plane alone is zero on the axis by construction and leaves the rotation in
$B$. A source translated as a whole by $\delta(z)$, with $\omega\,\delta=2\pi z/h$,
then has the sample one at every plane a distance $h$ apart, and the integral of
those samples is $h$ per interval where the true one is zero. With $\tau_c$
carrying the ramp, $B$ is constant and (6) below gives the zero,
$\varphi_1(2\pi i)=0$.

A curved wave front is a delay $r^2/2cR_c$ and is removed
exactly: 20 rad across a 50 µm beam with $R_c=30$ mm at 13.5 nm, where the driver's
own phase varies by half a radian. What remains in $B$ is the intrinsic phase of the
dipole, $-\alpha_qI(r)$, with $\alpha\approx1\times10^{-14}$ rad cm²/W for the short
path, $24\times10^{-14}$ for the long path and $14\times10^{-14}$ at the cut-off at
800 nm [14], scaling as $\lambda^3$. The nodes are placed from that estimate, and
the interpolation is then measured: on the check planes atoms are evaluated at
radii between the nodes, and the difference between their sources and the
interpolant, in the norm of the band weighted by $r\,dr$, must be below
`node_tolerance`. Where it is not, nodes are added on that plane and its neighbours.
A phase step between neighbouring nodes is not used as the test, since a factor
that turns by a whole number of cycles per node shows none. The count of atoms
follows the physics of the dipole and not the wave front.

The atoms of a plane are those nodes at which the source in the band can exceed
`emitter_tolerance` of its largest value on the plane. The set is found from the
field, not from a radius, so that an emitting annulus is a set like any other, and
it is closed by one node beyond its edge whose source is computed and must be below
the tolerance. Outside the set the source is zero.

The harmonic band's radial grid is a Hankel grid of $N_x$ nodes on a radius $R_x$ no
larger than the driver's. It is sized after the sources exist, from the largest
$\omega\,|\partial_r\tau|+|\partial_r\arg B|$ found on any source plane, and the
harmonic march, which costs little, is repeated on a grid of half as many nodes
again as a convergence check of the whole band.

**Distance.** In (3) the source in the interaction picture,
$e^{-\Lambda(s)}\tilde S_J(z+s)$, rotates at the phase mismatch of §4.11, and a
quadrature that samples it must resolve the coherence length, micrometres for a
strongly mismatched harmonic. Two kinds of position are distinguished. **Driver
samples** $z_m$ are the accepted steps of the driver, at which the record holds its
field and therefore $\tau(r,z_m)$ and $s(r,z_m)$ at no atomic cost. **Source
planes** are the subset at which atoms are evaluated. Between source planes
$B(r,\omega,z)$ is interpolated node by node, and at every driver sample the source
is rebuilt as $s\,e^{i\omega\tau_r(r,z_m)}B$, the common delay left out, and
transformed to $(k_\perp,\omega)$, which costs one Hankel transform. Relative
delays are applied node by node before the transform, so that two rings whose
delays change at different rates keep their relative phase. On each interval
between driver samples the transformed source is written
$\tilde S_J=C\,e^{i\omega\tau_c(z+s)}$, with $\tau_c$ the common delay and
$C$ linear in $s$, and the exponent $\Psi(s)=\Lambda(s)-i\omega\tau_c(z+s)$ is
replaced by the straight line through its two ends, where it is exact. $\Psi$ has
four parts: the diffraction term, which is linear already; the integral of the
slowness $\beta_1$ of the frame; the column term, which is complex, with the
column density from the profile and the averages of §4.2; and the common delay.
The integral is then closed:

$$e^{\Lambda(h)}\!\int_0^he^{-\Lambda(s)}\,\tilde S_J(z+s)\,ds
=e^{i\omega\tau_c(z+h)}\big[h\,\varphi_1(\lambda h)\,C_0+h^2\varphi_2(\lambda h)\,C_1\big],
\qquad\lambda=\frac{\Psi(h)-\Psi(0)}{h},\tag{6}$$

for $C(s)=C_0+C_1s$, with $\varphi_1(x)=(e^x-1)/x$ and
$\varphi_2(x)=(e^x-1-x)/x^2$. The imaginary part of $-\lambda$ is the local phase
mismatch for that $(k_\perp,\omega)$ and its real part the absorption coefficient
of the amplitude, half that of the intensity: (6) is the phase-matching integral of
a slab, done exactly, and an interval may span many coherence lengths.

Equation (6) is exact for its assumptions and says nothing about whether they hold.
A source of constant amplitude whose delay swings by one period of the harmonic
between two samples and returns, $\omega\tau_c=2\pi\sin^2(\pi s/h)$, has the same
values at both ends and at the middle as a constant, and its integral is
$-J_0(\pi)\,h=0.304\,h$ and not $h$. Five controls are therefore independent of one
another, each with its own tolerance (§5.2).

1. **The atomic factor.** Source planes are added by bisection. An interval between
   two planes is accepted when $B$ computed at the driver sample nearest its middle
   agrees with the interpolant through the neighbouring planes, in the norm of the
   band, to `plane_tolerance`; the computed plane then joins the set. The test
   compares an interpolant with atoms that it did not use.
2. **The exponent.** The straight line of (6) stands for $\Psi$, and the error of
   the integral is at most the largest departure of $\Psi$ from that line times
   $\int|\tilde S_J|$. The departure is a complex number without units, radians in
   its imaginary part and nepers in its real part, and its modulus is tested, so
   that an absorber is controlled as a phase is. For $\Psi=-(s/h)^2$ and a constant
   source the integral is $0.5381\,h$. One interval gives $0.6321\,h$, with a
   departure of 0.25; 4, 8 and 16 parts give errors of 1.0 %, 0.26 % and 0.065 %,
   with departures of 0.016, 0.0039 and 0.00098. Each part of $\Psi$ is measured:
   the column term and the integral of $\beta_1$ from the profile, at the bin where
   the departure is largest, and the common delay at $\omega_b$, from the record at
   the middle of the interval. An interval is divided until the modulus of the sum
   is below `phase_tolerance`, and always at the breaks of the profile and at a
   phase plane of the driver's march (§5.3). Structure of the delay inside one
   driver step can come from two places only. The gas density is a known function
   and is never interpolated. The driver's own phase is resolved to the driver's
   tolerance, and an error $\delta\phi$ of the driver's phase is an error $q\,\delta\phi$ of the phase of
   harmonic $q$: the accumulated estimate of the driver's phase error, times the
   highest order of the band, is an entry of the budget, and a driver whose
   tolerance leaves it above `phase_tolerance` is reported as too loose for the
   band (#259 asks which norm controls such an observable; this is the answer for
   this one).
3. **The amplitude within an interval.** The difference between (6) with $C$
   linear and with $C$ quadratic through three driver samples, which needs no atoms.
4. **The remainder of the medium.** Every interval is bounded by `split_tolerance`
   and by `split_phase_tolerance` before it is taken (§4.2), and check intervals
   repeated at half the step measure what the first bound leaves.
5. **The relative delays within an interval.** Controls 2 and 3 see the common
   delay and the summed amplitude $C$, and a ring whose own delay turns inside an
   interval escapes both. Two rings of equal weight in one column, one at rest
   and the other with a relative delay that grows by two periods of the harmonic
   over the interval, give $C(s)=1+e^{4\pi is/h}$: two at both ends and at the
   middle, so the linear and the quadratic forms of control 3 agree, and the
   integral is $h$ where they give $2h$, four times the energy. At order 41 that
   ramp is a twentieth of a period of the driver. The relative delay
   $\tau_r(r,z)$ of every emitting node is therefore evaluated from the record at
   the ends and the middle of each interval, which needs no atom, and the
   interval is divided until the advance of $\omega_b\tau_r$ across it, unwrapped
   and at every such node, is below `phase_tolerance` in the error it leaves in a
   linear $C$, which is an eighth of its square. A delay is followed as a time on
   the driver's scale (above), so its advance is known without a wrap however
   many periods of the harmonic it spans.

Every tolerance is relative to the scale $\int|\tilde S_J|\,dz$ accumulated for
each frequency, the size the field would have if every contribution added in
phase, and not to the field itself. A harmonic that has cancelled is then
integrated to the same absolute accuracy as a bright one, and where the estimate of
the error exceeds the field the readers mark the bin as below the error floor.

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
\mathcal A(t,\tau)\,W(\tau)+\mathrm{c.c.},\tag{7}$$

$$k_r=p_s+A(t),\quad k_b=p_s+A(t-\tau),\quad
S=I_p\tau+\tfrac12\!\int_{t-\tau}^tA^2\,dt''-\tfrac12p_s^2\tau.$$

With the running integrals of $A$ and $A^2$ each pair $(t,\tau)$ costs a fixed number
of operations. Adding a constant to $A$ leaves $k_r$, $k_b$ and $S$ unchanged, which
tests the cancellations of those integrals. The integral over $\tau$ is done
numerically and not by stationary phase: the waveforms of a propagation are
arbitrary, and the cut-off, where two stationary points merge, is then uniform. The
integrand vanishes as $\tau^{1/2}$ at $\tau\to0$ for a dipole odd in $k$, so that no
regularisation is needed, but its derivative is unbounded there and the trapezoidal
rule is of order $3/2$ only. Correcting a fixed number of panels at that end does
not help, because the error of the next panel still falls as the power $3/2$ of
the spacing. The integrand is therefore written $\tau^{1/2}G(t,\tau)$, with $G$
smooth and its value at $\tau=0$ taken from the limit, and every panel uses the
product rule: the exact integral of $\tau^{1/2}$ against the piecewise-linear
interpolant of $G$. The weights depend on the lattice alone, and the cost is that
of the trapezoidal rule. On the integrand of V34 the errors on 64, 128 and 256
panels are $6.0\times10^{-6}$, $1.5\times10^{-6}$ and $3.7\times10^{-7}$, of second
order, and V34 asserts the order. The factors $\mathcal A$ and $W$ are one in the plain model.

**The model dipole** is the hydrogen-like $d(k)=i\,\hat d(k)$,
$\hat d(k)=2^{7/2}(2I_p)^{5/4}\,k/[\pi\,(k^2+2I_p)^3]$, the 1s state against a plane
wave in the phase convention of [11], for every gas. $\hat d$ is real and odd. The
other convention for the plane wave gives $d=-i\,\hat d$. Neither (7) nor (13)
depends on the choice, since both hold the product $d^*(k_r)\,d(k_b)$; the
recombination factor below does, and is formed in one convention. The dipole fixes
the shape
of the wave packet that returns. Its dependence on photon energy is replaced by
the recombination factor below.

**Depletion.** $\mathcal A(t,\tau)=p_Z(t-\tau)\exp[-\tfrac12\int_{t-\tau}^tw_Z\,dt'']$
for an emitter of charge $Z$: its population when the electron leaves, times the
decay of the amplitude of its ground state until the electron returns, with $w_Z$ its
ionisation rate. For the neutral this is $\sqrt{p_0(t)\,p_0(t-\tau)}$, the product of
amplitudes, not of populations. The populations and rates are those of the rate
equations of §4.9 on the same waveform.

**The ionisation step.** The rate at which (7) removes electrons from the ground
state is not the atom's: it lacks the Coulomb correction to the prefactor of the
tunnelling exponent [27] and knows nothing of the barrier-suppression regime, and
the SFA's rates have to be rescaled to be used [14], [26]. The first draft of this
SEP multiplied the integrand of (7), at each real time of birth, by the square root
of the ratio of a calibrated rate to the model's own. That is withdrawn. The
tunnelling exponent of (7) arises from the oscillating integral, not from the size
of its integrand at a real time, and a ratio of a rate with a multiphoton tail to a
tunnelling exponential grows without bound as the field falls towards each of its
zeros: with optmat's default model for helium at 515 nm it passes $10^9$ at a field
a ninth of the peak field of $10^{15}$ W/cm².

The rate enters instead where the published models put it, at the classical time of
birth of each returning trajectory [26], [27]. Doing the integral over the time of
birth first, at fixed momentum, replaces the factor
$-i\!\int\!d\tau\,\mathcal E(t-\tau)\,d(k_b)$ of (7) by a sum over the real
excursions $\tau_n(t)$ of the electrons that were born at rest and are back at the
origin at $t$, the roots of $k_b(t,\tau)=0$:

$$x(t)=\sum_n\Big(\frac{2\pi}{i\tau_n}\Big)^{3/2}\hat d(k_{r,n})\;
f\big(\mathcal E(t-\tau_n)\big)\;e^{-iS(t,\tau_n)}\;\mathcal A(t,\tau_n)\,W(\tau_n)
+\mathrm{c.c.},\qquad
f(\mathcal E)=-\frac{(2I_p)^{1/4}}{|\mathcal E|}\sqrt{\frac{w(|\mathcal E|)}{\pi}},\tag{13}$$

with $k_{r,n}=A(t)-A(t-\tau_n)$, $w$ the ionisation rate in the field at the time of
birth, the real function $\hat d$ of the model dipole, and the principal branch of
the power, whose phase is $-3\pi/4$.

The phase of (13) is derived and not fitted. About a time of birth $t_n$ the
momentum at birth is $k_b=-\mathcal E\,u$, with $u$ the time from $t_n$, and the
factor of (7) that is integrated over the time of birth is
$-i\!\int\!du\,\mathcal E\,d(-\mathcal Eu)\,e^{i(I_pu+\mathcal E^2u^3/6)}$. For
$d=\pm i\,\hat d$ this is $\mp i$ times a real positive function of the field, so
that its product with $d^*(k_r)=\mp i\,\hat d(k_r)$ is $-\hat d(k_r)$ times that
function in either convention; and its modulus tends to $|f|$, with the static rate of the SFA
itself, as the field falls, which is Eq. (11) of [26]. Written with $d^*$, (13) is
$\pm i\,(2\pi/i\tau)^{3/2}\,d^*f$. With the upper sign, the convention of [11],
that is Eq. (8) of [26] with its factor $e^{-i\pi/4}$. That paper writes the force
on the electron as $+E$ and the velocity as $\mathbf p-\mathbf A$, so its field
and vector potential are minus those of this section and its return velocity
$A(\bar t_n)-A(t)$ is $k_{r,n}$; and its $f$ is real, which leaves the factor $i$
of the integral over the time of birth in the prefactor. The derivation was
checked for this proposal by doing that integral by quadrature in place of $f$.
For hydrogen in three-cycle pulses the sum over returns and (7) agree as complex
spectra, in bands of the plateau and the cut-off, within 14 % in modulus and
0.45 rad in phase at a Keldysh parameter of 0.7, and within 3 % and 0.2 rad at
0.4. V35 repeats the comparison and asserts the phase.

The roots are found on the lattice of $\tau$
from the changes of sign of $k_b$, which the running integrals give, and refined by
interpolation; no complex saddle point is sought, and the transform to frequency is
numerical, so that the cut-off is again uniform. The birth factor $f$ is bounded:
it vanishes with the field for any rate that falls faster than
$\mathcal E^2$, a tunnelling exponential or a multiphoton law of two or more
photons, and no rate of the model is divided by. Roots appear and disappear in
pairs where the field at birth is zero, with zero weight. $w$ is optmat's rate
(SEP 3): the form is derived in the quasi-static regime, and [26] confines itself to
Keldysh parameters well below one, where it reports agreement with the TDSE for
hydrogen to a factor of two in the plateau.

The source therefore has two **forms**. `"integral"` is (7), with the ionisation of
the model itself; with $\mathcal A=W=1$ and no recombination factor it is the plain
Lewenstein source of the published codes. `"returns"` is (13) with optmat's rate.
The second is experimental until it has been compared with the TDSE over the range
of §2.1 (V11, V35, Q5), and the first is the default until then.

**Recombination.** The spectrum of either form is multiplied by
$Q(\omega)=D_\mathrm{rec}(\omega)/D_\mathrm{pw}(\omega)$,
$k_\omega=\sqrt{2(\omega-I_p)}$: the ratio of the atom's recombination amplitude to
the model's. This is the
quantitative rescattering factorisation [29], [14]; [30] derives a factorisation of
the same kind analytically for the harmonics near the cut-off. It restores the
Cooper minimum of argon, near which the squared amplitude of a plane wave is wrong
by almost two orders [28].
$D_\mathrm{rec}(\omega)=\langle0|x|\psi^{(+)}_{k_\omega\hat z}\rangle$ is the
amplitude for an electron that returns along the axis of polarisation with
momentum $k_\omega$ to recombine into the ground state. The state is the
scattering state with outgoing-wave boundary conditions, which is a plane wave of
that momentum before it meets the ion [29]. The amplitude equals the
photoionisation amplitude for emission in the opposite direction and, by parity,
that for emission in the same direction up to a sign, $-1$ for an s shell and $+1$
for a p shell: it has the same modulus, the same scattering phases and the same
group delay as the photoionisation amplitude. Only the complex conjugate of that
amplitude, which some papers print, has the phases and the delay reversed. It
is normalised per unit momentum like the plane wave it replaces, and is for the
magnetic sublevel $m=0$ of a p shell.
$D_\mathrm{pw}(\omega)=\langle0|x|k_\omega\hat z\rangle=+i\,\hat d(k_\omega)$ is
the same matrix element of the model, with the plane wave
$e^{i\mathbf k\cdot\mathbf r}/(2\pi)^{3/2}$; optmat supplies it beside the table,
so that the ratio is formed in the table's convention whatever sign $d$ carries in
(7). Both amplitudes are taken for return along $+\hat z$ and the one factor
multiplies the whole spectrum: the change of sign of the emission between
successive half-cycles follows from the inversion symmetry of the atom and is the
model's, whichever step of the model carries it. The constant phase of $Q$ differs
between an s shell and a p shell and matters only where species or charge states
add coherently. An angle-integrated cross-section does not
fix that amplitude where two partial waves contribute, as they do for neon and
argon, so optmat supplies it with the modulus fixed by the measured partial
cross-section and asymmetry parameter together and the phase of a one-electron
calculation in a stated potential (§6.6, O5). For helium one partial wave
contributes and the
cross-section fixes the modulus exactly. The phase includes the Coulomb phase of
the ion's charge, which is what makes the sum over charge states coherent. With the
model's own dipole in place of the table $Q$ is one identically (V36).

$Q$ is defined at photon energies above the threshold by a margin
(`threshold_margin`, 0.5 eV by default): $k_\omega$ and the model dipole vanish at
the threshold, and the Coulomb phase diverges there. Bins of the band below the
margin carry no SFA source. `recombination="tabulated"` asks for optmat's
recommended table. Where optmat has none for the gas, or the table does not
cover a bin of the band or a charge state that emits, the run is refused and
does not fall back. A calculated table is a comparison: it is used only when
the run names it, with its potential (§5.2), and its identity goes into the
result. As the companion proposal stands no gas has a recommended table at its
second phase (§6.6, O5), so until one exists a run with a factor $Q$ is a run on
a named comparison table.

`"acceleration"` is the acceleration form of the model [26], a separate setting
that the user chooses. It is not a factor on the spectrum. In (7) and in (13) the
return factor $\hat d(k_r)$ is replaced, at the return momentum of each term, by
$-\hat a(k_r)$, where $\hat a$ is the matrix element of the force of the model
potential $-\kappa/r$, $\kappa=\sqrt{2I_p}$, between the plane wave and the 1s
state,

$$\hat a(k)=\frac{\sqrt2\,\kappa^{5/2}}{\pi}
\Big[\frac1k-\frac{\kappa}{k^2}\arctan\frac k\kappa\Big],$$

and the result is the acceleration $\ddot x(t)$, which (4) takes as $\dot j$
without a derivative. This is Eqs. (10) and (12) of [26], with the force element
taken at each return velocity. A ratio $\hat a(k_\omega)/\hat d(k_\omega)$ applied
to the spectrum is a different approximation where returns of different velocity
contribute to one frequency, and is not used: in the hydrogen pulses above the two
differ by 5 to 18 % in modulus. The acceleration form lowers the amplitude of the
plateau by a factor of three to five against the dipole form in those pulses,
which is the overestimate of the yield that [26] attributes to the dipole form.

**The excursion window** $W(\tau/T_\mathrm{loc})$ selects quantum paths, with
$T_\mathrm{loc}$ the period at the centroid of the driver's spectrum at that node,
not the nominal period of the launch. Three settings are defined: all returns to a
stated number of periods; the first return, flat to one period; and the short path,
flat to 0.70 periods and zero at 0.85, which keeps the cut-off, whose excursion is
0.65 periods. The long path is over-weighted by the model [31], so the short-path
window is the default for a design calculation and the first-return window the
choice when the divergent, long-path emission is itself of interest.

**Ions.** The source is the sum of (7) or (13) over the charge states present, each
with its ionisation potential, its population and its rate from the rate equations
of §4.9, and with the dipole of the hydrogen-like ion of that potential. Emission
from ions is the cut-off extension of ultraviolet-driven sources [3].

The model has no sublevels, and an ion made by the field is not a statistical
mixture of them: the hole is mostly in the orbital along the field, and the
many-electron calculations for Ar⁺ find yields a hundred times apart for its
sublevels (§3.7). The weight of the emission of an open-shell ion against that of
the neutral is therefore not controlled by this source, and the claim `relative`
does not cover it, since it is a ratio inside one spectrum. The run reports, for
each bin, the share of the source power that comes from each charge state. A bin
in which an open-shell ion contributes more than a tenth is marked, and the
budget carries the entry until a TDSE of the ion has set the weight (V40). He⁺
has one electron and is exempt.

**Range.** The model is expected to hold for the plateau and the cut-off above the
ionisation potential, at Keldysh parameters below about one and fields below about
twice the barrier-suppression field, for one dominant quantum path. Each limit is
checked at translation and reported as a warning with the measured value. Outside
them the source still runs, and its results are labelled unqualified.

#### 4.6 The TDSE source

At a source plane the driver's waveform at each atom node is handed to the atomic
provider as one row of a batch. Each atom starts in its ground state and sees the
whole pulse, so nothing is carried from plane to plane. The provider returns the
total current of one atom on the atomic lattice (§3.4), and (4) makes the source of
it. No scale factor is applied to a harmonic source:
the `remainder_scale` of the driver's response has no counterpart here, and a model
whose yield is known to be low is reported as such, with its calibration evidence,
not corrected.

**The count of a p shell.** For neon and argon the one-electron models are run
one row for each magnetic sublevel, and the provider returns their weighted mean,
$\bar a=(a_0+2a_1)/3$ for the acceleration and the like for the current: the
response per effective electron. Its record names the shell's six electrons and
applies no count. That mean is a definition and not the current of an atom.
solprop forms the current of one atom from it, once, where the rows of a plane
are translated into the $j$ of (4): in the independent-electron convention each
of the six spin-orbitals of the shell is counted once, $j=6\,\bar j=2\,(j_0+2j_1)$.
The six is the occupancy of the determinant that the one-electron model stands
for. It is not a calibration against data, and the rule above is untouched by it.
Both numbers are kept in the source plane and in the result, the returned mean
and the counted current, with the convention named
(`count="independent-electron"`, `electrons=6`), so that neither can be applied
twice. At a fixed linear propagation the count multiplies the field by 6 and the
flux by 36. A model that returns the current of all its electrons, the correlated
helium model or a configuration-interaction argon, says so in its record and
takes no factor, and a response whose record says neither is refused. The driver
band of a TDSE-driven run keeps the counting policy of its own response (SEP 12),
which is not this one, and the run lists the difference.

The count is a model, and the evidence that exists is against it for ionisation:
by the provider's record, six independent electrons overstate the yield of its
many-electron argon model. A result formed with it is therefore `si` at most,
with the count listed as an open term of the budget, until a many-electron
reference has measured the ratio of amplitudes band by band and the mapping from
the returned populations to the charge of the atom (§4.12). Three numbers that
the one row offers are not to be confused: the mean probability $\bar p$ that an
orbital has lost its electron, which is what the provider returns; the expected
number of electrons lost by the atom of this convention, $6\bar p$; and the
probability that the atom has lost any, $1-\prod_i(1-p_i)$. For $\bar p=0.2$ in
every orbital they are 0.2, 1.2 and 0.74.

In a **one-way** run the driver is propagated with the rate models and the atoms are
spectators of it. No atom depends on any other, in the plane or along the target:
once the driver is recorded, every atom of every plane can be solved at once. This
is the cheapest way to a current in SI units. The provider's device throughput is
best in large batches (§3.4), the planes spread over as many devices as are to hand
in any order, and a second atomic model or a finer preset is a second pass over the
same record (§5.3). The bisection of §4.4 then runs in rounds, each round one batch.

The price is that the ionisation that shaped the driver is not the ionisation of
the atoms that emit. **The populations of a one-way run are those of the rate
equations** (§4.9) on the recorded waveform, for the depletion of the emitters seen
by the band's medium and for the electrons: they are the populations of the driver
that was propagated, and the atoms are not asked for any. The run compares the two
descriptions at every plane. At the end of the atomic window, when the field is
off, it takes at each node the expected number of free electrons per original
atom in each description: $\eta_r=\sum_ZZ\,p_Z$ from the rate equations, which
is the $N_e/N_\mathrm{at}$ of §4.9, and $\eta_a$ from the atom. It forms the
largest $|\eta_a-\eta_r|$ on the
plane over the largest of either on the plane. An ionised fraction $1-p_0$ is not
that number once a second stage is open: with $p_2=1$ in the rate equations and
a one-electron row that has lost its whole norm, both ionised fractions are one
and the electron densities differ by a factor of two. What $\eta_a$ is follows
from the provider's record of the row: the escaped norm at the end of the window
for a model of one active electron, which can supply one electron and no more;
$6\bar p$ for a p shell in the independent-electron convention above; the model's
own yields by charge where it resolves them. Where the atomic model cannot hold
a stage that the rate equations populate above the floor, the comparison is made
and fails by that stage, which the report names. Where the record gives no
mapping from the returned populations to a charge, the comparison is recorded as
unavailable on that plane, and the result cannot be qualified through it. The
measure is a difference of
electron densities, which is what acts on the driver: a node where the rate model
gives $10^{-7}$ and the atom $10^{-2}$ counts in full and is not left out because
one of the two is small. The ratio $\eta_a/\eta_r$ is reported as well, for the
nodes where both exceed a floor of $10^{-6}$, with the number of nodes at which
only one does. A plane on which neither exceeds the floor at any node is reported
as not tested, not as passed; both descriptions then agree that its plasma is
negligible. Beyond a tolerance the run warns that the driver and the source
disagree about the plasma, and the result cannot be qualified (§4.12). The
comparison is of yields at the end of the window. The atom's yield is read from
the escaped norm that SEP 60 put in the record of an evaluation, with the radius
it refers to, and no second record is made for it. Three properties of that norm
carry over. It counts electrons beyond a sphere, so electrons freed late in the
window that have not reached the sphere are missing from it; SEP 60's measure of
its rise through the trailing taper of the gate is reported with the comparison,
and a plane on which it exceeds that SEP's warning threshold is recorded as not
settled, not as passed. Its radius differs between models, the box of the
one-electron solver and a much smaller sphere in the correlated ones, and the
comparison names it. And the binding admits values down to $-10^{-7}$, because
the norm of the provider's argon TDCIS model grows by a few $10^{-9}$ over a
window with or without a field (SEP 60's record of its phase 2); that allowance
is below the floor of $10^{-6}$ used here. Two histories with one final
yield pass it alike, and what the history of the ionisation does to the band is a
separate entry of the budget, which only a population against time from the atoms
bounds (P8).

#### 4.7 Anchoring an SFA run to the TDSE

At chosen nodes and planes of an SFA run the TDSE source is evaluated on the same
waveforms. The comparison is made in bands of photon energy, not bin by bin, since
between the harmonics of a long pulse both sources pass through zero: for each band
the least-squares complex factor
$\rho=\langle\tilde J^\mathrm{SFA},\tilde J^\mathrm{TDSE}\rangle/
\langle\tilde J^\mathrm{SFA},\tilde J^\mathrm{SFA}\rangle$ and the coherence
$|\langle\tilde J^\mathrm{SFA},\tilde J^\mathrm{TDSE}\rangle|^2$ over the product of
the two norms. Bands whose coherence or whose SFA power is below a floor are masked.
The summary reported with the run is the modulus and phase of $\rho$ by band, the
coherence, and their variation over the anchors. A factor that is flat over the
emitting region with a coherence near one means that the SFA run has the right
phase matching and a known scale; one that varies means it does not, and says where.
This is the measurement asked for in §3.3.

Optionally the factor multiplies the SFA source. It is then interpolated between
anchors in position, over the planes and nodes of the run, where neighbouring
waveforms are alike; the peak intensity is not the key, because two waveforms of
one peak intensity can have different histories of return. Three conditions hold.
The short-path window only, because the two models weight the paths differently and
their ratio is not smooth where two paths interfere. A held-out test: each anchor in
turn is predicted from the others, and the factor is applied only if the predicted
TDSE source agrees with the computed one to a stated tolerance. And every anchor is
computed before the band is integrated, which the passes of §6.1 make the rule, so
that no plane is integrated with a factor that a later anchor would change, in any
order of evaluation. The result is labelled "anchored" (§4.12).

#### 4.8 TDSE-driven propagation in free space

The TDSE response of a capillary mode (SEP 12, SEP 19) evaluates atoms at a few radii
of one mode shape. On the radial grid every node has its own waveform, and the
response is evaluated node by node.

- **The active set and the spectators.** Two sets of nodes are kept apart. The
  **active set** is the driver's: the nodes where the remainder of the atom beyond
  the cubic term of the response's Kerr policy, measured on a ladder of field
  scales at translation, exceeds `active_tolerance` of that cubic term. It is
  decided from the driver's field alone and does not know whether a band was asked
  for. At its nodes the driver's source is the atom's; elsewhere it is the cubic
  term (optmat's, or the model's own measured coefficient for a policy that keeps
  the model's cubic part). At the edge of the set the two descriptions agree to
  the tolerance by construction, so a node that enters or leaves it changes the
  source by no more. The **emitters** are the harmonic band's (§4.4). The two
  criteria are independent, because a remainder that is negligible beside the
  cubic source of the driver can be the whole of the plateau. An emitter outside
  the active set is a **spectator**: its row is evaluated, in the driver's batch or
  in a replay, its current goes to the harmonic projection alone, and the driver's
  source at that node stays the cubic term. The driver, its sequence of steps and
  its ledger of calls and active rows are therefore the same for any band and for
  none, and spectator rows are counted under their own heading. A beam of 30 µm
  radius on a grid of 2 µm spacing has 20 to 40 rows.
- **One evaluation per trial, as today.** The response is admitted with
  `Multistep()` alone. Its default scheme evaluates the source once per trial, on
  the *predicted* field at the end of the step, and makes no evaluation on the
  corrected field that is accepted.
- **The driver's source** is $N_\mathrm{at}\,\mathcal P_d\,[\,j_\mathrm{tot}-j_1\,]$
  with the cubic policy, as in SEP 12 and in the two proposals that extend it.
  With an atomic window it carries the continuation of SEP 60 at every node of
  the active set, under that SEP's setting and default; the term is formed node
  by node from the node's own escaped norm and field, so the radial grid adds
  nothing to it. A run of this SEP records the setting, and a windowed
  TDSE-driven run without the term is reported as such and is not `qualified`
  (§4.12) unless a longer window has been shown to give the same band, because
  the plasma that acts on the trailing part of its driver is then missing. The term does not follow ionisation after the window, and an
  overdriven driver is the case in which that matters most: the diagnostics of
  SEP 60, the field after the window against the field inside it and the rise of
  the norm through the taper, are reported with the driver record and decide
  whether the window was long enough. For argon TDCIS the policy is the
  complement of SEP 56, which keeps the model's third order in the atom's
  current and adds a declared share of optmat's Kerr term. Outside the active
  set the source is then optmat's whole Kerr term, as that SEP has it outside
  the atomic window and beyond the drive band, and the criterion above compares
  the atom's current less its first order with the share of that term which the
  declared ratio assigns to the model. The model's third order departs from that share away from the pump
  (SEP 56, section 4.7), so the difference at the edge of the set holds that
  departure as well as the higher orders, and `active_tolerance` is on their
  sum.
- **The drive band.** Where the response declares one (SEP 56), every row of the
  call is driven by the field after it: the rows of the active set, the
  spectators, and the rows of a replay, which applies the same band to the
  accepted field. A source plane records the band with the waveform it came
  from. The harmonics of such a row are those of the filtered field, which is
  statement 1 of §4.1.
- **The lattice.** The atoms are driven and their currents returned on the run's
  fine time grid, refined by the factor of `TDSESampling`; an atomic step shorter
  than that subdivides the integration and returns no more samples. In a run with
  a harmonic band the refinement must put the Nyquist frequency of the returned
  lattice above the guard of §4.4, and translation refuses one that does not and
  names the factor needed.
- **Two observables from one evaluation.** A shared run asks one atomic call for
  two things. The driver band needs the current and its first order as the
  driver's policy uses them today. The harmonic band needs the total
  acceleration (§4.3), and its first order where the subtraction of §4.3 is
  made. Samples returned at a stride of the atomic integration are not filtered,
  and a guard above the band does not undo what has folded into them: a
  component at the sampling frequency of the returned lattice less a frequency of
  the driver lands on the driver itself. The requirement on the provider (P1) is
  therefore of three parts: a harmonic observable that was band-limited before it
  was thinned to the returned lattice, with its filter recorded and its first
  order passed through the same filter; a current for the driver that is either
  shown free of folded content in the driver's band, to a recorded bound, or
  made so by the same means; and one statement of which samples are valid, since
  a band-limiting filter leaves the last samples of a row without their full
  support. The gate $g$ of (4) is taken to close inside the valid samples for
  both bands, and both bands are cut from rows of that one call. How the provider
  meets this is its design. Its proposal offers two forms: a plan with no band
  limit on a lattice that resolves what the atom emits, whose outputs are those
  of today, and a band-limited plan that forms the current from the band-limited
  acceleration and records the response of that construction, which the driver
  band divides out or carries in its budget. It no longer returns a band-limited
  acceleration beside an unfiltered current. Where a preset cannot, the shared construction is not
  offered for it: the harmonic atoms are replayed with a plan of their own, or,
  where the provider returns a current alone, the source is formed by the
  current path of §4.3 on a lattice whose Nyquist frequency covers what the atom
  emits, with the measured error of that path; a run that asked for `"shared"`
  with such a preset is refused at translation and told so.

The harmonic source has two constructions, and the second is the measure of the
first.

- **Shared.** The harmonic observable that the driver's call returned is projected
  on the harmonic band, on the comb that §4.4 fixes for a shared run, and recorded
  with the identity of the waveform that
  produced it: the predicted field of that trial, its delays and signs. Records
  of rejected trials are discarded. The source of the plane at the accepted
  position is the recorded factor $B$ with the delay and sign of the *accepted*
  field, by (5): the two fields differ by the predictor's error, the greater part
  of whose effect on a harmonic is a shift of delay, and the shift is applied
  exactly. Both delays are measured on the one chain of §4.4, the predicted
  waveform against the accepted reference of the step before, so that a shift of
  the whole predicted beam is in their difference and is not left in $B$.
  Spectators that the prediction of the emitters missed are replayed. No atomic
  call is added, and no harmonic estimate can veto a step of the
  driver. The source planes are the accepted steps, and the plane at the launch is
  the evaluation that starts the multistep history.
- **Replay.** The driver's field is recorded as in any run, and the harmonic atoms
  are solved in the source pass on the accepted field, at the nodes, on the lattice
  and with the preset that the harmonic band needs, exactly as in a one-way run.
  The driver is the self-consistent one; only the harmonic atoms are solved twice.
  Replay is the reference construction: it is independent of the stepper, it can
  place planes between the driver's steps, add nodes and repeat with a finer preset
  (§5.3), and it runs in parallel.

A shared run replays its check planes. The difference between the shared and the
replayed source on them is an entry of the budget, and where it exceeds
`plane_tolerance`, or where the controls of §4.4 ask for planes or nodes that the
driver did not evaluate, the source pass replays those too. The atomic calls of a
replay are charged to the ledger under their own heading, and the driver's own
budget of calls is unchanged.

**The populations of a TDSE-driven run** are the atoms', and the atoms do not yet
supply them: the provider's response carries no population resolved in time, and
the norm that has left a finite volume is delayed by a time of flight, depends on
the volume, and is not a population of the neutral. Two sources are admitted. Where
the provider returns the norm inside a stated radius against time, with its
sensitivity to that radius (§6.7, P8), that is used and the sensitivity enters the
budget. Otherwise the time dependence is that of the rate equations on the same
waveform multiplied by a real factor, chosen at each node so that the ionised
fraction at the end of the window is the atom's. The factor is on the field and
not on the result, so that it exists wherever the atom ionises at all, also where
the rate model gives nothing. The factors and their range are reported, and a
result that uses them lists the history of its populations as a fitted and open
term of the budget. A single-active-electron
atom has two species only, the neutral and its first ion. In both cases the band is
integrated a second time with stationary populations, and the difference is the
recorded size of the effect.

The model is then self-consistent for the driver in the sense of §3.2: the
ionisation, the plasma current, the loss, the Kerr response beyond the cubic policy
and the depletion of the emitters are the atom's. It is one-way for the plateau
harmonics, in the sense of §4.1.

**In a capillary** the atoms of the driver are those of the field-scale rule (SEP
19), a few radii that give the projection on the driver's mode. That one integral
does not give the source at every radius of the bore. Since the waveform at radius
$r$ is the waveform on the axis times a real scale, $B$ is interpolated in the
scale, and the interpolation is measured with check atoms as in §4.4. The dipole
phase across the bore is tens of radians for the long path, so the harmonic band
needs more scales than the driver. The added rows are evaluated in the driver's
batch, or in a replay, and take no part in the driver's quadrature, whose result is
unchanged.

#### 4.9 Multiple ionisation in the rate-based driver

For a driver propagated with rate models the populations of the charge states at
each node obey $\dot p_Z=w_{Z-1}p_{Z-1}-w_Zp_Z$, with $w_Z$ the rate of the ion of
charge $Z$ from optmat for the field at that time, and the electron density is
$N_e=N_\mathrm{at}\sum_ZZ\,p_Z$. With `PlasmaResponse(stages=k)` the plasma current
and the ionisation loss take $N_e$ and the sum of the losses of the $k$ stages. With
the rate of the second stage set to zero the equations are those of one stage, and
`stages=1` is today's model to the last bit.

Today the cubic response and the linear dispersion of the driver are those of the
whole gas density at every time: neither is reduced as the gas ionises. Changing
that changes a run with one stage as well, so it is a separate, explicit policy,
`KerrResponse(depletion=True)`, off by default. With it the cubic response is that
of the neutral weighted by $p_0(t)$ plus that of the ions where optmat has it, and
the driver gains the linear polarisation of the missing bound electrons,
$N_\mathrm{at}\sum_Zp_Z(t)\,\big[(\alpha_Z-\alpha_0)\star E\big](t)$, with $\alpha_Z$
the polarisability of each ion from optmat (O4) in SI units, C m²/V, as its
registry gives it; no $\varepsilon_0$ multiplies it, and in the notation of (2)
$a_Z=\alpha_Z/2\varepsilon_0$. The field is filtered by the difference of the
polarisabilities over the driver's band first and the result is multiplied by
the population, the order of the bound species in (2). The second term is small beside the
plasma term for helium in the near infrared, 0.4 % at 800 nm, and is not for argon
with an ultraviolet driver, 8 % of it at 343 nm and 13 % at 270 nm, with the
sign of the plasma term. In a TDSE-driven run both
effects are in the atom's current and the policy has no meaning.

**The alignment of an open-shell ion** is an input of the rate of the stage above
it (§3.7, O3), and it enters the loss as well as the rate. The energy that an
ionisation event takes from the driver is the ionisation energy of the channel it
leaves the next ion in, and the shares of those channels change with the
alignment, so the rate $w$ and the energy drain $L=\sum_cI_c\,\Gamma_c$ of a
stage are two numbers for each orientation of the hole, not one number and a
fixed energy. optmat is asked for both for each orientation (O3). For a mixture
the two rates and the two drains are combined separately with the alignment, and
the energy per event is their quotient where the rate is not zero. The default
alignment is optmat's average over the spin–orbit period. For Ar⁺ at a field of
0.100 atomic units optmat's estimate of the rate, relative to its average, runs
from 0.29 as the ion is made to 1.72 half a period later (0.24, 0.83 and 1.43 of
the statistical rate). The ion as made is one end of that range and the average
lies inside it, so a comparison of those two never reaches the other end, which
a pulse that ionises in two bursts half a period apart does. A run reports the
populations for the ion as made, for the average and for the ion half a period
later, the two ends of optmat's stated interval. The difference between the
first two alone is a sensitivity. The entry of the budget is closed only by the
two ends, or by
cohorts of ions followed from their time of birth with their own alignment and
their own survival, which this SEP does not build and which a second stage that
depletes the ion appreciably needs: the ions that survive are not a fair sample
of those that were made.

The populations feed the SFA source (§4.5) and the medium of the harmonic band
(§4.2). An SFA source with emitters up to charge $Z$ needs the rate of the stage
above each of them, so `charge_states` may not exceed `stages`.

#### 4.10 The detector plane

The energy that crosses a plane is measured with the axial flux of
[conventions.md](../conventions.md) §4, as for every spatial plane in solprop: a
column of transverse wave number $k_\perp$ carries the factor
$\cos\theta=c\operatorname{Re}k_z^{(0)}/\omega$. For a real field in vacuum the
energy per unit angular frequency is

$$U(\omega)=\frac{\varepsilon_0c}{\pi}\int\!\frac{d^2k_\perp}{(2\pi)^2}\;
\cos\theta\;\big|\tilde E_x(k_\perp,\omega)\big|^2,\qquad\omega>0,\tag{8}$$

in J per rad/s, with $\tilde E_x(k_\perp,\omega)$ the transverse transform of the
spectrum. The photon number per pulse and unit angular frequency is
$U/\hbar\omega$, restricted to the columns a detector accepts; the photon flux is
that times the repetition rate; and the conversion efficiency is the energy of a
harmonic, or of a stated bandwidth, over the energy of the launched driver. The
local quantity $(\varepsilon_0c/\pi)|\tilde E_x(r,\omega)|^2$ is the paraxial
fluence. It is offered for maps of a beam, exceeds the flux by terms of order
$\theta^2$, and is not what the photon numbers are computed from. On a line grid
every energy is per unit length of the unresolved direction, and the readers say
so in the units they return.

At the end of the target the harmonic band becomes a `FieldPlane`. A field plane
holds the centred spectrum on every bin of a complete time grid, and the band is a
slice of a comb. The band is therefore exported on an envelope grid whose bins are
bins of the comb: no value is resampled, and the
plane's time step is that of the envelope, not of the atomic lattice (Q2). An
envelope grid of solprop has an even number $N\ge4$ of bins at
$\omega_0+k\,\Delta\omega$, $-N/2\le k<N/2$, held in the order of the transform,
and a slice of a comb is not one as it stands: it may have one bin or five, and
the arithmetic middle of six bins lies half a bin from any of them. The rule is
fixed here. The slice of $n$ bins, from $\omega_a$ upwards, is extended with bins
of zero amplitude above its upper edge to $N$, the smallest even number that is
at least $n$ and at least four. The carrier $\omega_0$ is the bin $N/2$ counted
from zero at the lowest, a bin of the comb. The $N$ bins are permuted into the
order of the transform, $k=0,\dots,N/2-1,-N/2,\dots,-1$. The spacing is that of
the band's comb, $\Delta\omega=2\pi/mT$, so the plane's time window is $mT$ and
its step $mT/N$. The added bins are recorded with the plane as holding no data,
since the band says nothing about them, and the readers leave them out. A slice
is never centred on a frequency between two bins, which would move every
absolute frequency by half a bin. The
plane is carried on by `transport`: through vacuum to the far field; through a
column of residual gas, which multiplies each column of transverse wave number by
$\exp[i(\omega^2/c^2k_z^{(0)})\,a\int N\,dz]$, the stationary limit of (2) with its
obliquity factor; through an aperture; through a filter, whose
complex transmission is that of a thin film of optmat's material with its oxide
layers; and off a mirror with optmat's reflectance. The plane carries the claim of
the run that made it (§4.12) through every one of these, and through every
existing path that returns an energy (§5.4).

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
=u_{11}^2\lambda_0^2/(8\pi^2a^2)$ [41], [42]. The bracket is positive only below the
critical ionisation. At and above it no pressure phase-matches the mode, and the
tool returns no number and says why.

**Build-up in one dimension.** The field of the harmonic at the end of a target of
length $L$ is

$$E_q(L)\propto\int_0^LN_0(z)\,d_q(z)\,
\exp\Big[i\!\int_0^z\!\Delta k\,dz'-\frac12\!\int_z^L\!N_0\sigma\,dz'\Big]dz,\tag{11}$$

with $d_q$ the amplitude of the atomic source at the local intensity. For a uniform
medium and constant $\Delta k$ this is the formula of Constant et al. [43]. With
$u=L/L_\mathrm{abs}$ and $v=L_\mathrm{coh}/L_\mathrm{abs}$ the yield, relative to
that of a perfectly matched medium of infinite length, is

$$\frac{1+e^{-u}-2\,e^{-u/2}\cos(\pi u/v)}{1+(2\pi/v)^2},\tag{14}$$

and the familiar conditions $L>3L_\mathrm{abs}$ and $L_\mathrm{coh}>5L_\mathrm{abs}$
are a rule of thumb: at $u=3$, $v=5$ the value is 0.46. With a density, a mismatch
and an absorption linear in $z$ (11) is the extension of Major and Varjú [44]; and
the analysis of Weissenbilder et al. [45] is (9) to (11) for a Gaussian focus with
the ionisation at the peak of the pulse. The tools of §5.5 evaluate (9) to (11) for
any `ZProfile`, with optmat's refractivities and rates and no fitted constant.

**The energy balance of a finished run.** A propagation makes the approximations of
(9) unnecessary. Equation (1) holds for the whole current, whatever produced it, so
that with the flux of (8) the obliquity factors cancel and, for each frequency,

$$\partial_zU(\omega)=\int\!d^2r\,\big[g_J+g_M\big]-b(\omega),\qquad
g_J=-\frac1\pi\operatorname{Re}\big[\tilde E_x^*\tilde J_x\big],\quad
g_M=-\frac1\pi\operatorname{Re}\big[\tilde E_x^*\tilde J_M\big],\tag{12}$$

with every quantity at $(r,\omega,z)$, $\tilde J_M$ the current of the medium, bound
and free, that (2) contains, and $b$ the flux absorbed at the edge of the band's
grid. This is Poynting's theorem for the band. $g_J$ is the **work of the atomic
source** on the field, positive where the source adds to the field and negative
where it takes from it; $g_M$ is the work of the medium, which is absorption where
the medium is stationary and also carries the exchange between frequencies where a
population changes in time. A real, stationary index does no work at any point,
uniform or not. A real index that changes in time does: two frequencies coupled by
a modulation, $\partial_zE_1=ib\,\omega_1E_2$ and $\partial_zE_2=ib\,\omega_2E_1$,
gain energy at the rate $2b(\omega_2-\omega_1)$ where $E=(1,i)$, though nothing
is absorbed. The balance is exact for each frequency, because it does not
assume that the medium is diagonal in frequency or in transverse wave number.

Two cautions go with the map of $g_J$ over $(r,z)$. It shows where work was done
on the field, not where the photons that reach the detector came from: diffraction
carries energy between radii, and later absorption removes some of it. And it
cannot be sampled at planes. In a slab without loss, with a source
$e^{i\Delta kz}$ and no field at its entrance, the energy is
$4\sin^2(\Delta kz/2)/\Delta k^2$. The work density vanishes at the ends of every
interval of length $\pi/|\Delta k|$, and across successive intervals the energy
changes by $+4/\Delta k^2$ and $-4/\Delta k^2$ in turn, back to zero after each
pair. The work is
accumulated inside each interval of (6), from the closed forms of the field and the
source in that interval, at Gauss nodes that resolve its rotation, with no further
evaluation of a source. The totals for each frequency are always accumulated; the
map over radius needs transforms at those nodes and is made on request.

**The local mismatch** is read from the source and from the propagator, not from the
field:

$$\Delta k(r,\omega,z)=\partial_z\arg\tilde J_x(r,\omega,z)-\operatorname{Re}\kappa(\omega,z),$$

with $\kappa$ the wave number of the free band on the axis in the same frame, from
(2), and the phase of the source from its delay and its factor,
$\omega\,\partial_z\tau+\partial_z\arg B$. It needs no model of the dipole phase or
of the reshaped driver, and the coherence length is $\pi/|\Delta k|$. The phase of
the source against that of the accumulated field is not the mismatch: for a
constant source and no loss the field is proportional to
$e^{i\Delta kz/2}\sin(\Delta kz/2)$ and the relative phase turns at half the rate.
Where the source is below a floor the readers mask the value. Maps of emission and
of coherence length of this kind are how the phase matching in a reshaped driver
has been analysed in the calculations that prompted this SEP [2], [5].

**Scale invariance.** The paraxial equations of the driver and of the harmonic
field, with a response that is local in space, are unchanged when every transverse
length is multiplied by a factor $s$, every length along the axis by $s^2$ and every
density by $s^{-2}$, with the launched energy multiplied by $s^2$; the harmonic
energy then scales as $s^2$ and the efficiency is invariant [46]. This holds for
every source of this SEP and is the strongest test of the whole chain (§7).

#### 4.12 What each mode may claim

A result carries one of five claims. The claim belongs to the harmonic field, is
written into every plane and file made from it, and survives transport, filters,
regridding and reloading. No element can raise it, and a quantity made from two
planes takes the weaker.

| Claim | Meaning |
|---|---|
| `relative` | The numbers are in the units of the model. They may be compared between runs with the same gas, source and source settings, and nothing is claimed of their scale. |
| `anchored` | A relative result multiplied by a ratio to the TDSE measured in the run (§4.7). |
| `si` | Every quantity is in SI units, and the harmonic source is the current of the atomic model as computed, with no factor applied. The error budget of §7.4 is incomplete: at least one of its terms is unbounded, fitted, or outside the range in which it was qualified, and the result lists which. A driver whose response was scaled to data is such a term. |
| `qualified` | `si`, and every term of the budget is present and bounded by a named comparison, within the range of that comparison. |
| `research` | The run uses a phase of research status (9 or 10). |

| Mode | Driver response | Harmonic source | Claim |
|---|---|---|---|
| Design tools | none | formula (11) | Trends and the orders of magnitude of lengths and pressures |
| SFA | rate models | SFA (§4.5) | `relative` |
| SFA, factor applied | rate models | SFA times the measured factor | `anchored` |
| TDSE, one-way | rate models | atoms (§4.6) | `si`; `qualified` under the conditions below |
| TDSE-driven | atoms | the same atoms | `si`; `qualified` under the conditions below |
| Ions in the TDSE, harmonic feedback | | | `research` |

A TDSE result is `qualified` only when all of these hold; any that fails leaves it
`si` with the reason recorded.

- The atomic preset lies inside the provider's recorded qualification of the
  *harmonic* spectrum for that gas, wavelength and peak vector potential. A preset
  that the response's `calibration` marks unqualified gives `si` and a warning.
- The error of the atomic model itself, as distinct from its numerics, is bounded
  by a named reference at the wavelength of the run, for the pulse form and over
  the range of peak intensity of that reference, and in the bins that the
  reference scored. The run reports the share of the band's source that comes
  from atoms whose peak field lies outside that range, and the share must be
  below the tolerance of the budget.
- The current is that of one atom by the model's own account. A source counted
  in the independent-electron convention (§4.6) is `si` until a many-electron
  reference has measured the count and the mapping of its populations to a
  charge.
- The dressed-response term of §4.1 has a measured bound for the conditions of the
  run, which does not exist before phase 10, made on the model, the preset and
  the observable of the run, with the matched pair of outputs that (15) needs
  (§6.7, P7).
- No order lies in the interval between the bands. No phase of this SEP lifts this
  condition (§4.1). Where the driver's response has a drive band, the interval
  begins at the stop of that band, and an order above it that is not in
  $\mathfrak B_x$ counts.
- In a TDSE-driven run with an atomic window, the driver's source carries the
  continuation of SEP 60 with that SEP's diagnostics of the window below their
  warning thresholds, or the run has been repeated with a longer window and the
  band agrees within the tolerance of the budget (§4.8).
- The driver is not scaled, and neither are the populations: a `remainder_scale`
  other than one, any empirical calibration of the driver's response, or a history
  of the populations from a scaled rate model (§4.8) leaves the result `si`, with
  the fitted term named.
- In a one-way run the comparison of §4.6 between the atoms' ionisation and the
  rate model's is within its tolerance on every plane that it tests.
- The owner of the populations is qualified: the provider's population against
  time with its recorded sensitivity, or the measured effect of the populations on
  the result is below a tolerance.
- Every control of §4.4 has passed, the driver's phase error is within the band's
  tolerance, and no reported bin is marked as outside the linear data, as coupled
  to excluded data or in reach of excluded data without a bound (§4.2), or below
  the error floor.
- optmat's uncertainty for each refractivity, cross-section and filter is present.

Phases 5 to 7 therefore deliver `si` results. The first `qualified` result needs
phase 10's measurement and, for helium, the harmonic output of the correlated
model (P5): a result from the SAE atom, whose ionisation is 35 to 41 % low,
states that bias and stays `si`, because in an overdriven target the ionisation
sets the plasma and with it the phase matching. This SEP does not promise a
`qualified` result earlier.

**The first target.** Two cases are kept apart. The provider's *atomic benchmark*
of the correlated helium model is near 400 nm, where the record of its
two-electron solver is: it compares single atoms and no order of a
propagation enters it. It cannot qualify a propagated run at 400 nm, because the
seventh harmonic there, at 21.70 eV, lies between the bands (§4.1). The first
propagated result that this SEP aims to call `qualified` is helium at 343 nm,
where the fifth harmonic is at 18.07 eV and the seventh at 25.30 eV, on either
side of the interval. It is called here **the 343 nm qualification case**: the
pulse form of the 400 nm benchmark, twelve cycles, at peak intensities of
$2\times10^{14}$ and $5\times10^{14}$ W/cm², scored in the part of the band of
the seventh harmonic that lies above the threshold and in the bands of the ninth
and the eleventh, up to the upper limit of the provider's error measure. By the
provider's proposal the interval scored at both intensities, and so the interval
of a claim, runs from the threshold, 24.6 eV, to 41.0 eV. Those
numbers are a proposal that the provider's maintainers confirm. A run is
`qualified` on it only when all of the following exist, and is `si` with the
missing item named when one does not:

- the provider's comparison of the correlated model with its two-electron solver
  on that case, which the provider makes whether or not the 400 nm comparison
  closes, and which leaves the claim open if its reference does not converge
  there (P5);
- the convergence record of the preset scored on the same bins, the part of the
  seventh harmonic's band above the threshold included, with the bins that were
  tested in the record (P1, P5);
- the dressed-response measurement of V41 on the same preset, pulse, lattice and
  interval of the spectrum, with matched full and first-order outputs (P7);
- a run launched with that pulse form whose emitters lie between the two peak
  intensities, by the share rule above, and every other condition of this
  section.

The measurement of [2] that V19 uses was driven at 516 nm, where the ninth
harmonic of helium is at 21.63 eV, inside the interval. That comparison is kept
and is `si` at most, with the order named.

### 5. Proposed interface

The names below are proposals; phase 2 fixes them. Everything new is in one
subpackage, `solprop.hhg`, with the design tools re-exported from `solprop.tools`.
Lengths and wavelengths are in metres, as everywhere; a harmonic is named by its
wavelength, and the readers return angular frequency and photon energy in joules,
with `constants.EV` for those who think in electronvolts.

#### 5.1 A run

The entry points `prop_free` and `prop_capillary`, and the `Simulation` constructors
behind them, gain one keyword, `harmonics`. With it the call runs the three passes
of §6.1 one after another and returns when the band is integrated.

```text
from solprop import hhg

jet = PiecewiseLinear.from_stages(...)                 # pressure along z, bar
band = hhg.HarmonicBand(wavelength_limits=(8e-9, 48e-9))
out = prop_free(
    grid, RadialGrid(radius=400e-6, n_r=256),
    SpatialMedium("He", pressure=jet),
    [KerrResponse(), PlasmaResponse(stages=2)],
    pulse,
    settings=settings,
    harmonics=hhg.Harmonics(
        band, source=hhg.SFASource(recombination="acceleration")),
)
h = out.harmonics
h.claim                                                 # "relative"
h.energy(wavelength_limits=(13.3e-9, 13.7e-9))          # model units against z
plane = h.field_plane()                                 # the band at the exit
```

The example names its recombination setting. The band reaches from 25.8 to
155 eV and the readout is at 91.8 eV, and no table of optmat covers that for
helium: the default, `recombination="tabulated"`, would be refused at
translation with the bins it lacks (§5.2), and a run does not fall back to
another setting on its own.

A one-way TDSE run names the atoms, and a TDSE-driven run names the response once
and takes the harmonic source from it:

```text
atoms = hhg.TDSESource("helium", model="sae", basis=..., ...)
out = prop_free(grid, space, medium, [KerrResponse(), PlasmaResponse()], pulse,
                settings=settings, harmonics=hhg.Harmonics(band, source=atoms))

response = TDSEGasResponse(target="helium", model="sae", basis=..., ...)
out = prop_free(grid, space, medium, [response], pulse, settings=settings,
                harmonics=hhg.Harmonics(band, source=hhg.ResponseSource()))
out.harmonics.claim                                     # "si"
out.harmonics.budget                                    # the terms, and which are open
```

#### 5.2 The records

- **`hhg.HarmonicBand(wavelength_limits, *, radius=None, n_r=None, guard=1.5)`**.
  The band's shortest and longest wavelengths. The long limit may not exceed the
  wavelength of the ionisation threshold of the gas. `radius` and `n_r` are the
  band's radial grid; left as `None` they are sized from the sources (§4.4) and
  recorded. `guard` is the factor by which the Nyquist frequency of the atomic
  lattice exceeds the band and the local cut-off.
- **`hhg.Harmonics(band, source=None, *, sampling=None, populations="auto",
  anchoring=None, planes=None, maps=False)`**. `source` is one of the three below.
  With `None` the run records the driver and computes no band (§5.3).
  `populations` switches the time-dependent medium of §4.2: `"auto"` turns it on
  for the whole run when the ionised fraction passes 1 % anywhere in the driver's
  record, which is known before the band is integrated. `planes` names the
  positions at which the band is saved; the default is the exit alone. `maps` asks
  for the work density over radius (§4.11).
- **`hhg.SourceSampling(node_tolerance=1e-2, plane_tolerance=1e-2,
  phase_tolerance=0.05, split_tolerance=0.2, split_phase_tolerance=0.5,
  lattice_tolerance=1e-3, emitter_tolerance=1e-4, check_every=8,
  max_plane_spacing=None, window_fill=0.8, max_window_factor=8)`**. The controls
  of §4.4: the relative error of the radial
  interpolation, of the interpolation between source planes and of the atomic
  lattice, measured on check atoms; the largest departure of the complex exponent
  from a straight line inside an interval, a modulus in radians and nepers, which
  also limits the advance of a relative delay inside an interval; the
  largest norm of the split remainder over an interval and the largest phase
  separation of two columns that the remainder couples (§4.2); the level that
  closes the set of emitters; how often a plane is a check plane; and the share of
  the band's time window that the emission and its spread of arrival times may
  fill, with the largest factor, a power of two, by which the window may be
  lengthened to keep it.
  The defaults are placeholders for phase 2 and 3 to set (Q3).
- **`hhg.SFASource(*, form="integral", recombination="tabulated",
  excursion="short", charge_states=1, threshold_margin=0.5 * EV)`**. `form` is
  `"integral"` (7) or `"returns"` (13), the second experimental until phase 5.
  `recombination` is `"tabulated"` (optmat's recommended amplitude),
  `hhg.Recombination(source="calculated", potential="tong_2005")` (a comparison
  table of optmat, named by the source record of its potential, in optmat's own
  two strings), `"acceleration"` (the force element at each return, §4.5) or
  `"model"`. `"tabulated"` means the recommended table and nothing else: it never
  selects a comparison table, and where optmat has two calculated tables for a
  gas a `Recombination` without a potential is refused as ambiguous. Whatever is
  selected is checked at translation, for each emitting charge state and each
  bin of the band above the threshold margin, against the table's interval and
  its gaps; a bin without support refuses the run, with the charge state, the
  bins and the table's identity in the message, and the identity of the table
  and of its potential is recorded with the result.
  `excursion` is `"short"`, `"first_return"`
  or a number of periods. `SFASource(recombination="model", excursion=1.25)` is the
  plain Lewenstein source of the published codes, kept for comparison with them.
- **`hhg.TDSESource(target, *, model, basis, max_atomic_step, calibration,
  atomic_window="auto", execution=None)`**. Atoms as spectators of a rate-based
  driver (§4.6). The fields are those of `TDSEGasResponse` with the same meanings;
  there is no Kerr policy and no scale. The count of a p shell is not a setting:
  it follows from the provider's record of what the rows are (§4.6) and is
  written into the result.
- **`hhg.ResponseSource(*, construction="shared")`**. The harmonic source of the
  run's own `TDSEGasResponse` (§4.8): `"shared"`, with its check planes replayed,
  or `"replay"`. Refused when the run has no such response.
- **`hhg.Anchoring(source, *, nodes=3, planes=5, apply=False)`**. A `TDSESource`
  evaluated at that many nodes of that many planes of an SFA run (§4.7).
- **`PlasmaResponse(stages=1)`** and **`KerrResponse(depletion=False)`**. The
  number of ionisation stages and the depletion policy of §4.9. The defaults are
  today's model.
- **`TDSESampling(..., active_tolerance=1e-3)`**. The tolerance of the driver's
  part of the active set of §4.8 on a spatial grid. It has no effect in a
  capillary.

#### 5.3 A recorded driver, and what can be made from it

Every run with `harmonics` writes the **driver record**: the driver's field inside
the target at every accepted step, with its positions, frame, medium, grids and
tolerance, the dense-output data that let the field be evaluated between steps,
and an identity. A record is not thinned unless asked, and one that has been says
so. Where the driver's march has a lattice of phase planes (SEP 57) the field
jumps at each of them: the record holds both sides of every plane, an interval of
§4.4 ends there, and nothing is interpolated across one.

The record needs a field between steps, and not every stepper has one.

| Stepper | Between steps | With `harmonics` |
|---|---|---|
| `Multistep()`, the default | The interpolant of its history, as for interpolated save planes today | Admitted; the only stepper of a TDSE-driven run |
| `RungeKutta()` with the Dormand–Prince pair | Its continuous extension | Admitted |
| `RungeKutta()` with any other pair | None | Refused, with a message that names the two above |
| The low-storage march | None, and no error estimate: it replays a schedule | Refused |

A stepper of the last two rows is admitted when it gains a continuous extension of
its own, which is that stepper's business and not this SEP's. A finer schedule
does not stand in for one: a field known only at planes cannot show what its delay
did between them (§4.4).

`hhg.generate(out, source, *, band=None, sampling=None, anchoring=None,
execution=None, output=None)` runs the source pass and the harmonic march on the
record of a finished run, with any one-way source. `band` is the band of the run
unless another is given, and a new band is checked against the record as the
first was: its guard against the lattice of any recorded current, and its
controls against the steps of the record. It is the same code that `prop_free` runs
in process, so a band generated from a record equals the band of the run that made
it to rounding. Its uses:

- several sources on one driver: the two SFA forms, an SFA source and a TDSE
  source, two atomic models or two presets;
- a one-way TDSE source spread over several devices or nodes of a cluster, all
  planes at once (§4.6);
- on the record of a TDSE-driven run, a replay with a finer preset, more nodes or
  a wider band, without propagating the driver again.

Because the record holds the field and not a set of chosen samples, `generate` can
evaluate the driver at any radius, exactly, and at any position between two steps,
to the order of the dense output, and the controls of §4.4 ask for what they need.
What it cannot do is go beyond the record. Where a control cannot be met from it,
because the record was thinned or the driver's tolerance was too loose for the
band, `generate` stops and reports which control failed and where; it does not
return a band that it could not verify. Batches may be evaluated in any order: the
delays and signs come from the record, in the order of $z$, before any atom is
dispatched, and the results are put back in that order by the index each carries.

#### 5.4 Results and the detector

`out.harmonics` holds the band, its grids, the saved planes and the statistics of
every source plane: the energy in the band and on the axis, the measured errors of
the controls, the ratio of field strengths of §4.1, and the anchors.

- `field_plane(z=None)` returns the band as a `FieldPlane` on an envelope grid
  (§4.10), which `transport` and every element of SEP 31 accept.
- `energy(...)`, `spectrum(...)` and `beam(...)` give the build-up along z, the
  energy per unit frequency (8) and the near-field profile.
- `work(...)` and `mismatch(...)` give the balance (12), by frequency along z and,
  with `maps`, over $(r,z)$, and the local phase mismatch.
- `budget` lists the terms of §7.4 with their values and which are open; `claim`
  is one of `"relative"`, `"anchored"`, `"si"`, `"qualified"` and `"research"`
  (§4.12).

For the path to the detector:

- `hhg.GasPath(gas, *, column=None, pressure=None, length=None)` and
  `hhg.Filter(material, thickness, *, oxide)` are transport elements, with the
  thickness of the oxide on each face a required statement, zero included,
  because the transmission of an aluminium foil depends on it and optmat gives
  no default;
- `hhg.photon_number(plane, *, wavelength_limits, acceptance=None)`,
  `hhg.photon_flux(plane, *, repetition_rate, wavelength, bandwidth)`,
  `hhg.conversion_efficiency(plane, launched_energy, ...)` and
  `hhg.temporal_profile(plane, *, wavelength_limits)` read a plane.

Every reader that returns a dimensional quantity of the harmonic field, those of
`out.harmonics` included, consults the claim. For a `relative` plane it returns a
value typed as relative, in the units of the model, and refuses a conversion to
photons or joules. Relative values are not divided by the maximum of the run, so
the points of a scan keep one common normalisation. An `anchored` value is
returned in SI and labelled.

The readers of this SEP are not the only way to a number in joules. Today
`FieldPlane.energy()` and `FieldPlane.spectral_energy()` return plain SI
quantities, `transport` builds its report of energies from the plane's samples
even for an empty list of elements, and the remapping of a plane to another
geometry calls the plane's energy to check itself. A relative plane that reached
any of them would come back with an energy that looks absolute. Refusing every
such call would break the ledger of `transport` and the check of the remapping,
which need a balance and not a unit. The rule is therefore the following, and an
SI plane behaves exactly as it does today.

- The claim is a field of the plane. It is part of the plane's identity, is
  written and read with it, is required when a plane is constructed from the
  band, and is inherited by every plane made from another: by an element of
  `transport`, by remapping, by regridding and by reconstruction from a file. A
  plane written before this SEP has no such field and is read as SI, which every
  such plane is.
- `energy()` and `spectral_energy()` of a plane whose claim is `relative` return
  a relative quantity: a value that carries the claim, combines with other
  relative quantities of the same run, gives a plain number as a ratio, and
  raises where a plain number of joules is asked of it. `photon_number`,
  `photon_flux` and `conversion_efficiency` refuse such a plane by name.
- The ledger of `transport` and the check of the remapping are kept in the
  plane's own units, through one internal balance that does not ask for a unit,
  and every energy field of their reports is typed by the claim of the plane:
  the energy in and out, the specified loss, the part removed and the
  approximation error of a relative plane are relative quantities.

#### 5.5 Design tools

Functions of `solprop.tools`, in the style of `capillary_params`: they take a gas,
SI quantities and keywords, and return a frozen record or an array. None runs a
propagation.

| Function | Returns |
|---|---|
| `hhg_params(gas, pressure, *, wavelength, intensity, fwhm, harmonic_wavelength, ...)` | One record: ponderomotive energy, Keldysh parameter, cut-off, barrier-suppression intensity, ionised fraction at the peak and after the pulse, critical ionisation, refractivities, absorption cross-section and length, each term of (9), coherence length, dipole-phase coefficients, and the orders that fall in each band and between them (§4.1) |
| `xuv_index`, `absorption_length`, `gas_transmission` | The complex index, $L_\mathrm{abs}$ and the transmission of a column or of a `ZProfile` |
| `filter_transmission(material, thickness, wavelength, *, oxide)` | The transmission of a foil (phase 2, with optmat's thin films) |
| `critical_ionisation`, `critical_intensity` | (10), and the peak intensity at which a pulse of given duration reaches it [47] |
| `phase_mismatch`, `coherence_length` | (9), term by term, on the axis of a focus or in a capillary mode |
| `phase_matching_pressure(radius, gas, *, wavelength, harmonic_wavelength, ionisation)` | The capillary pressure at which (9) vanishes [41]; no number at or above the critical ionisation |
| `harmonic_buildup(profile, gas, *, ...)` | (11) along a `ZProfile`: amplitude and yield against z, and (14) for a uniform target |
| `optimal_target(gas, *, ...)` | The pressure and length, or pressure and focus position, that maximise (11), as a map |
| `scale_target(..., factor)` | The scaled set of parameters of §4.11 [46] |
| `dipole_phase(gas, *, wavelength, intensity, harmonic_wavelength, path)` | $\alpha_q$ from the classical action of the model of §4.5 |

#### 5.6 Composition and refusals

- **Routes.** The harmonic band exists on the radial grid (phases 2 to 7), inside a
  capillary bore with a modal driver (phase 6), and on the Cartesian and line grids
  with an SFA source (phase 8). Elsewhere `harmonics` is refused by name.
- **Steppers.** With a `TDSEGasResponse`, `Multistep()` only, as today. With rate
  models the two steppers that have a field between steps (§5.3). The band never
  bounds or vetoes a step of the driver; a
  driver whose tolerance is too loose for the band is reported after the fact
  (§4.4), and `max_plane_spacing` is the one setting that limits its step.
- **Backends.** `numpy_ref` and native CPU, at parity, for a phase to be final.
  Device builds are a later step for the SFA kernel; the atomic provider chooses its
  own device through `TDSEExecution`, as today.
- **The driver's TDSE response.** Its own settings and refusals stand, and this
  SEP adds none to them: the Kerr policy, the drive band and the band rule of
  argon TDCIS (SEP 56) and the continuation after the atomic window (SEP 60).
  A harmonic band never changes them, and a run that the response refuses is
  refused with a band as without one. The band records the settings that decide
  what its atoms saw: the drive band, the window and the continuation.
- **Scans, resume and snapshots.** The driver resumes as any run does and appends
  to its record. The source planes are results in the output, each complete or
  absent, and a resumed source pass computes those that are missing. The band is
  integrated when every source plane and every anchor exists.
- **Refused:** a band that reaches below the ionisation threshold of the gas; a
  band grid with columns beyond the angle of §4.2; a response lattice whose Nyquist
  frequency is below the guard; `recombination="tabulated"` for a gas with no
  recommended table, or for a band or a charge state that the table selected does
  not cover, bin by bin (§5.2); a calculated table asked for without its
  potential where optmat has two; a response whose record does not say whether
  its rows are per effective electron or per atom (§4.6); `"shared"` with a
  preset that cannot supply both observables from one call (§4.8);
  `charge_states` above `stages`; a `TDSESource` for a model with no
  harmonic qualification in the provider's record, unless `calibration` marks it
  unqualified, when a `TDSEUnqualifiedModelWarning` is raised instead and the
  claim stays `si`; `populations` with a gas whose ions optmat lacks; a mixture as
  the emitting gas (the buffer gas of a mixture may absorb, and does); a field that
  is not linearly polarised; an envelope grid for the driver.

### 6. Implementation strategies

#### 6.1 Structure

The work belongs to five layers (architecture.md §3). **Physics:** the records of
§5, the SFA model and the design tools. **Translation:** the band's grids, the
tables of $a_b(\omega)$, the plans of the SFA kernel and of the atomic provider, the
choice of planes and nodes. **Backends:** the harmonic march, the SFA kernel and the
interpolations of §4.4. **Driver:** the three passes, the writers of the driver
record and of the source planes, `generate`. **Processing:** the readers of §5.4.

A run is three passes, and the second and third never act on the first.

1. **The driver** is propagated as any run and writes the driver record (§5.3). A
   TDSE-driven run also writes, for each accepted step, the harmonic projection of
   the currents its response computed (§4.8).
2. **The source pass** chooses source planes and atom nodes from the record and
   evaluates the atoms, in rounds: a first set, then the planes and nodes that the
   controls of §4.4 ask for. Each round is one batch of independent atoms. Its
   product is the **source plane**: the factor $B$ at the atom nodes of one
   position, with the identity of the waveforms behind it.
3. **The harmonic march** integrates the band from the source planes, the delays
   of the record and the medium, and accumulates the balance of §4.11.

This is the chain of the published calculations (§3.2), made of the passes they
use. The first draft of this SEP made the harmonic band an evolving state of the
driver's march, advanced at every accepted step. That is given up (§10.12): it
bought nothing, since no information flows back to the driver, and it cost a
controller that would have had to bound or veto the driver's steps, an
interpolation of a source that included the field being advanced, and a state to
carry through rejected trials and restarts. With separate passes the driver's
march is as it is today, the second pass can refine wherever the third finds an
error, an anchor exists before it is used, and one implementation serves a run in
process and a run from a file.

The passes may overlap in time, the source pass following the driver as steps are
accepted. The result does not depend on it.

#### 6.2 The kernel contract

The harmonic band adds no auxiliary evolving state: the set that the kernel
contract foresees stays empty. Three additions are made through its extension
procedure (§10 there), with its frozen tables:

1. **The driver record:** the observation of the field at every accepted step in a
   stated interval, with what the dense output needs. Save planes, landed on or
   interpolated from the multistep history, exist today; the addition is the
   observation at every accepted step, the dense-output data of the two steppers
   that have them (§5.3), and both sides of a phase plane.
2. **The TDSE source on the spatial route** (`SpatialRoute` with a TDSE source,
   refused today), with the active set and the cubic term outside it. The live
   atomic plans stay with the driver, constructed and closed outside the backend,
   as the binding contract has them.
3. **The harmonic projection of an accepted trial:** in a TDSE-driven run the
   backend hands the driver, with each accepted step, the projection on the
   harmonic band, on the comb that §4.4 fixes for a shared run, of the harmonic
   observable of that step's one evaluation (§4.8), labelled with the
   purpose of the evaluation (predictor or start-up). Rejected trials hand out
   nothing. Spectator rows (§4.8) ride in the same batch and are handed to the
   driver alone: they do not enter the backend's source. No call is added, and the
   ledger of the driver's rows is unchanged.

The harmonic march and the SFA kernel are backend engines of their own, with
`numpy_ref` and native implementations, and are not responses of the driver's
kernel. The SFA kernel is close to the "memory response of the fused time-domain
column" the roadmap foresaw, with two differences: its lattice is the atomic
lattice of §4.4, and it produces no source for the driver.

#### 6.3 Backends

`numpy_ref` first for every phase: it is the oracle, and nothing here is hard in
NumPy. On native CPU three kernels are new: the SFA integral, a double loop over $t$
and $\tau$ with running integrals, threaded over atom nodes and vectorised over
$\tau$, with the search for returns of (13) on the same lattice; the delay-factored
interpolation; and the harmonic march, which reuses the dense Hankel transform. The
provider's worker process and handshake (SEP 49) are
used as they are, with larger batches. The SFA integral is a good candidate for a
device kernel, and the phases leave that to a later step.

#### 6.4 Expected cost

The figures are estimates from operation counts and from the provider's performance
record (§3.4). None is measured in solprop.

| Part | Count | Estimate |
|---|---|---|
| Harmonic march | a few Hankel transforms of $N_x\times N_\omega$ per driver sample, more with a changing medium; $200\times4000$ | Seconds a sample on one core; small in every mode |
| SFA source | $N_t\times N_\tau$ per atom; $1.1\times10^4\times300$ for 800 nm to 150 eV in a 100 fs window (a spacing of 9 as, for a Nyquist frequency of 225 eV at the default guard) | About 0.1 s an atom on one core; $3\times10^4$ atoms (100 nodes, 300 planes) in minutes on a workstation |
| TDSE source, one-way, helium SAE | all atoms of all planes, in batches of hundreds | 1 s (coarser preset) to 8 s (strong-field preset) an atom on one data-centre GPU: $8\times10^3$ atoms (200 planes of 40) in 2 to 18 GPU-hours, divided by the number of devices |
| TDSE-driven, shared | the driver's atoms, already paid for, and the replay of the check planes | The driver's TDSE response on the radial grid, plus about an eighth |
| TDSE-driven, replay | the harmonic atoms again | The line of the one-way source, in parallel, after the driver |

The design target, set with the maintainers, is that a flagship TDSE-driven helium
run fits **one data-centre GPU for about a day**, and that an SFA run takes minutes
to an hour on a workstation. The target is not yet a measurement. A step of the
driver costs one atomic evaluation of every active node, a rejected trial costs the
same, and the multistep history starts at first order after every restart. The
first deliverable of phase 7 is the measured cost of one attempted step and of the
start-up and rejections of a short target, and the target is confirmed or revised
on it before the rest of the phase is built.

**Memory and files.** A band of $200\times4000$ complex numbers is 12.8 MB, and
the march holds one such state and the sources of three planes. Bands are saved at
the positions named in `planes`, the exit by default, and not at every source
plane: 200 retained bands would be 2.6 GB. The per-plane statistics and the
balance by frequency are kilobytes a plane. A source plane of 40 nodes is 2.6 MB
and is streamed to the output; a shared projection kept on the comb of
`max_window_factor` (§4.4) is eight times that. The driver record is the driver's field inside the
target at every accepted step, megabytes a step for the radii the band uses, and
is streamed. The peak working set is under a gigabyte besides the provider's own
tables, a few gigabytes for a hundred atoms.

#### 6.5 Longer driving wavelengths

At fixed intensity and pulse duration the cut-off grows as $\lambda^2$, the
excursion as $\lambda$ and the dipole phase as $\lambda^3$. For the SFA source the
samples in $t$ and in $\tau$ grow as $\lambda^2$ and $\lambda^3$, so an atom costs
about 60 times more at 1.8 µm than at 800 nm; the atom nodes grow with the dipole
phase, by up to an order of magnitude for the long path and little for the short.
An SFA run at 1.8 µm therefore remains a workstation calculation. For the TDSE the
number of angular momenta grows with the peak vector potential, the provider has no
recorded convergence beyond 800 nm, and that its absorbing boundary keeps the
radial box fixed as the quiver radius grows is recorded for one case only, a
boundary at 0.54 of the quiver radius, on a basis that was not converged. The
phases therefore
qualify 343 to 1030 nm and leave 1.5 µm and beyond to the provider's qualification
(§6.7, P4), after which nothing in solprop changes.

#### 6.6 What this SEP needs from optmat

Drafted as three proposals in optmat, by its own proposal process, coupled to this
SEP: OEP 10 for O1 and O2, the harmonic-band index and thin films; OEP 11 for O3
and O4, ions; and OEP 12 for O5, recombination amplitudes. Their tracking issues
are optmat [56](https://github.com/LupoLab/optmat/issues/56),
[57](https://github.com/LupoLab/optmat/issues/57) and
[58](https://github.com/LupoLab/optmat/issues/58). solprop adds no data and no
rate formula of its own.

- **O1. The complex index of the rare gases in optmat's registry.** The index
  exists and is public (§3.5). What is asked is its entry in the registry of
  models, as a refractivity per atom, with its uncertainty, the positions of the
  first resonance and the threshold, and the intervals in which it is not a model,
  all in the interface and not in prose, and with the defects of §3.5
  corrected. Phase 1 is built on the index as released, states those
  defects with its results, and is not Final until this is.
- **O2. Thin films:** the optical constants of the usual filter materials
  (aluminium with its oxide, zirconium, tin, indium, titanium, silicon, silicon
  nitride, beryllium, carbon and polymers), the transmission of a film with surface
  layers, and the reflectance of a mirror at grazing incidence. Needed by phase 2.
  OEP 10 delivers the optics of a stack with sharp interfaces first, on the
  materials optmat holds, with the sensitivity of the result to each thickness
  and index and an uncertainty where every input has one. Each further material
  waits for a named source of its optical constants, and roughness for its
  primary sources. The oxide of an aluminium foil has no default there.
- **O3. Higher ionisation stages,** graded as §3.7 finds the data: the ionisation
  energies of helium, neon and argon to the sixth stage, with the terms of the
  residual ion; the rate of He⁺ from hydrogen's by scaling; the rate of Ar⁺ with
  the static correction fitted in [64], which has no independent test, the
  constant of [33] for that ion being contradicted below the barrier (§3.7); the
  rate of Ne⁺ with the constant of [33], which nothing in hand tests; both with
  the calibration policy of the first stage; and for the higher stages the tunnelling formulae with a wider,
  stated uncertainty, compared with the measured yields of [59] and [60]. The
  alignment of an ion is an input of its rate: by angular momentum alone, the
  electron left along the field in a newly made Ne⁺ or Ar⁺ cannot leave the next
  ion in its ground term [63], and the alignment moves with the spin–orbit period
  (§3.7). OEP 11 takes it as a constant or as a function of the time since the
  ion was made, and by its own leading-order estimate, which no calculation in
  hand validates, Ar⁺ ionises at 0.2 to 0.4 of the statistical rate as made and
  at about three quarters of it averaged over a period, and above it half a
  period later. For each orientation of the hole solprop needs the rate and the
  energy drain of the stage, or the rates of its channels, since the shares of
  the residual terms and so the energy per event change with the alignment
  (§4.9); and the two ends of the alignment interval, not the ion as made and
  the average alone. The rates of the stages
  after the second are untested there and are asked for by name. Needed by
  phase 4.
- **O4. The optics of ions,** in the same three grades, each polarisability in SI
  units, C m²/V, as optmat's registry gives every model (§4.9 converts it once).
  He⁺ exactly, at the driver
  and in the harmonic band, with its lines. Ne⁺ and Ar⁺: the polarisability at the
  driver from the published static value [56] and the band of §3.7, with the
  ultraviolet values of [3] as a check, the cubic response of [55], and a
  calculated photoabsorption in the harmonic band with the lines or the intervals
  excluded around them. The higher ions: the same band where a static value is
  published (Ar²⁺, Ar³⁺ and three ions of neon), an uncertainty on each, and no
  model otherwise. No calculation of the higher ions' absorption in the harmonic
  band has been named, and OEP 11 does not deliver it: a run with those ions as
  absorbers of the band says so. A measured or calculated absorption over an
  interval fixes the absorptive part there and not the dispersive part, which
  strength outside the interval changes: solprop uses the complex response of an
  ion in a coherent sum only where optmat states it as complex, with the
  completion and its uncertainty, and otherwise takes the absorption alone and
  marks the bins. Needed by phase 4.
- **O5. Recombination amplitudes:** for the valence shell of helium, neon, argon,
  krypton and xenon, the amplitude along the axis of §4.5 against photon energy,
  for the outgoing-wave state, in a stated normalisation and phase convention,
  with the plane-wave amplitude of the model in the same convention. OEP 12 fixes
  the modulus by the measured partial cross-section and asymmetry parameter,
  through an identity that needs no inversion, because the minimum of a
  one-electron amplitude of argon moves by about 10 eV with the potential. It
  takes the phase from a one-electron calculation in a stated potential and
  states the two uncertainties apart. The phase of a recommended table has to
  pass a gate at the threshold, against the measured quantum defects, to within
  0.05 rad. The one helium potential in hand does not: its p wave reaches the
  threshold at $+0.100$ rad where the measured singlet series gives $-0.038$ rad,
  0.138 rad apart, as three independent calculations find, because a local
  potential has no exchange and lies between the singlet and the triplet. The
  gate stands. After that proposal's second phase, therefore, no gas has a
  recommended table: helium has its calculated table as comparison data only,
  until a phase that passes is found. When a recommended table of helium exists
  its modulus is supported up to 59 eV, the last smooth sample below the first
  autoionising resonance, and not to the resonance itself. Neon
  and argon wait for measured partial cross-sections and asymmetry parameters
  above the s thresholds, and their amplitude too is the calculated one. A
  comparison table is selected by naming it and its potential, in the two
  strings that optmat uses, and never by default (§5.2); the table states its
  interval and its gaps, which solprop checks bin by bin.
  Needed by phase 3; without a recommended table the SFA source runs with a
  setting the user names.

#### 6.7 What this SEP needs from the atomic provider

Drafted as five proposals in the provider's repository, by its own proposal
process and in step with the phases: REP 7 for P1, P2 and P8, the harmonic output
of the response plan; REP 8 for P5; REP 9 for P3; REP 10 for P4 and P6; and REP 11
for P7. This SEP is accepted when the first
optmat proposal and the first provider proposal are drafted and numbered. Neither
has to be accepted first, and each phase waits only for what it names (§11).

- **P1. A qualified harmonic output of the response plan** for SAE helium: the total
  acceleration of each row on the returned lattice. That is the observable, and
  the lattice is the one the rows are returned on, not the finer steps of the
  atomic integration. The qualification is the recorded convergence of the complex
  spectrum of the acceleration in the harmonic band (not of the current as a
  whole, whose error is dominated by the fundamental), for 343, 400, 515, 800 and
  1030 nm, in presets indexed by wavelength and peak vector potential; a tone near
  the upper edge of the band, returned with its amplitude and phase; and a
  returned lattice free of content folded from the finer steps. A current made by
  a quadrature on the returned lattice is not that observable (§4.3): where a
  model has nothing else, the response of the quadrature is stated and the guard
  is raised to suit it. Three further items follow from the use made of it.
  The error measure scores a band of a harmonic on the part of it that lies
  above the threshold, and does not drop the band because its lower edge is
  below: at 343 nm the seventh harmonic is the first above the threshold of
  helium and its band begins below it. The record names the bins that were
  tested, and a case in which no band is resolved says so and is not a pass.
  A filter that meets its bound tone by tone does not bound the spectrum of a
  gated row, since a gate moves a folded component of the filter's transition
  band into the passband: the record gives the interval of the returned row over
  which the gated spectrum was compared with the unthinned one, and the end
  samples that are not valid. And for a shared run the same call supplies the
  driver's current, free of folded content to a recorded bound and with the
  response of its construction stated, beside the band-limited acceleration,
  with one statement of the valid samples (§4.8). Needed by phase 5.
- **P2. Batches of hundreds to thousands of rows** in one call and over several
  devices, which the provider's record shows in part and solprop has not used.
  Needed by phase 5.
- **P3. Neon and argon:** SAE presets that return the mean over the sublevels per
  effective electron, with the weights and the shell's electron number in the
  record and no count applied, which solprop counts once (§4.6); or the argon
  configuration-interaction model qualified in the harmonic
  band, including the Cooper minimum, which the provider's argon potential is
  expected to misplace (§3.4): the proposal measures it, adds a second potential,
  and decides the argon source by a stated comparison with single-atom
  calculations in the same potential and with harmonic spectra measured at
  comparable wavelengths. A preset of a one-electron argon atom states the ratio
  of its cross-section to the measured one (§3.4), which is a model error that
  no convergence record bounds: such a result is `si` with that term listed.
  The record keeps apart the three numbers of §4.6, the mean loss of an orbital,
  the expected number of electrons lost and the probability of any loss, and a
  `qualified` result waits for a many-electron reference of the amplitude and
  of the charge, which exists for argon as a planned measurement and for neon
  not at all.
  Needed for those gases in phases 5 to 7.
- **P4. Wavelengths beyond 1030 nm,** to 1.8 µm first, for helium. Neon and argon
  beyond 1030 nm are in no proposal yet. Needed by §6.5 only.
- **P5. The harmonic content of the correlated helium model,** whose ionisation is
  right to a few per cent where the SAE atom's is not. The model returns a closed
  total current. Above the threshold it has no convergence record, and the one
  measurement the provider holds there, on a 25 fs pulse, found a result that
  depended on the atomic window, by more the shorter the emitted wavelength.
  What is asked is that record, a diagnosis
  of that result, and an acceleration that is the rate of the model's own closed
  current. How far the force of the nucleus evaluated on the model's state
  differs from that rate in the harmonic band, with ionic states frozen, is not
  known and is to be measured. The provider's atomic benchmark of the model
  itself is near 400 nm, against its two-electron solver, where that solver's
  own record is. That benchmark cannot qualify a propagated run, since the seventh
  harmonic of 400 nm lies between the bands (§4.1). What is asked in addition is
  the same comparison on the 343 nm qualification case of §4.12, named with its
  pulse, its two intensities, the ladders of its reference and the bins it
  scores, made whether or not the 400 nm comparison closes; if its reference
  does not converge there the claim stays open and the result is `si`. Elsewhere
  a preset carries converged numerics and the spread between one and five ionic
  states, and the result is `si`. Two things are asked for the feedback
  measurement of phase 10: the matched pair of P7 on the 343 nm preset, for
  whichever observable the provider's comparison of its two forms selects; and a
  statement of how much of the response of the ion the model holds. With one
  ionic state it holds none, and with several it holds a part while the outer
  electron is inside the model's outer radius and drops it when that electron
  leaves, so the term can be neither kept whole nor switched off whole in (15).
  Needed for a
  qualified result in helium, which the SAE atom does not carry (§4.12); it is
  next in priority after P1.
- **P6. Ionic targets.** He⁺ first: it is the provider's hydrogen under the scaling
  of §3.7, at four times the driver's wavelength. Hydrogen has no strong-field
  record at any wavelength, so its qualification is part of this need, and for
  drivers longer than about 260 nm it is the problem of P4. Then Ne⁺ and Ar⁺ in the one-electron potentials of [33], with
  the weights of the sublevels as an input and a comparison with the published
  many-electron spectra of Ar⁺ [57], [58]. Ions of higher charge are not asked for.
  The proposal admits Ar⁺ only if the one-photon cross-section of its potential
  has its minimum within 5 eV of the many-electron 55 eV [57]; its own calculation
  puts the minimum near 40 eV, so a refusal is the expected outcome, and Ne⁺ stays
  at research status either way. The provider returns one row for each sublevel
  and combining them is the consumer's model (§3.7). Whether a row started at the
  birth of an ion is free of the transient of a sudden start is measured there
  before any preset: removing the first-order response does not remove it.
  Needed by phase 9.
- **P7. The first-order response above the ionisation threshold,** and rows
  driven by a field with content in the harmonic band. The provider's first
  perturbative order is exact for its discrete propagation at any frequency, and
  a plan accepts any field; neither is qualified above the threshold. A field on
  the band's lattice cannot be handed to the present plan, which forms the vector
  potential from cubics through the samples: at three samples a period the
  driving component is low by 0.24. What is asked is the qualification, and a
  field supplied on a lattice finer than the returned one by a whole-number
  stride (48 samples a period leave $4.5\times10^{-6}$), with a record for each
  row of how well that lattice resolved the field. solprop refines its band to
  that lattice with its own transform, which is exact for a band-limited field.
  The provider's proposal qualifies hydrogen and one-electron helium; neon,
  argon and the correlated helium model follow as conditional last phases of
  the proposals that own those models. The need is a capability of each model
  and observable, and solprop checks it for each before phase 10 uses it: for a
  drive with content above the threshold, the full output and the first-order
  output through one linear map, which is the same observable, filter, gate,
  lattice, end mask and projection. A band-limited acceleration and an
  unfiltered first-order current are not such a pair. Two tests decide: with the
  driver off, the full output less its first order vanishes to the stated error;
  and with the driver on, the difference agrees with a calculation at a smaller
  probe. The probe is given to the provider as an explicit reference waveform in
  field units, and what comes back is per unit of a dimensionless scale that
  multiplies that waveform, with the waveform's scale and direction in the
  record; a zero reference is refused. A model that cannot deliver the pair
  leaves V41 open for that model, and with it the claim `qualified`. For the
  first target this is the correlated helium model on the 343 nm preset
  (§4.12). Needed by phase 10 and by the
  single-atom measurement V41.
- **P8. A population against time:** for each row the norm inside a stated radius
  on the returned lattice, with its definition and its recorded sensitivity to
  the radius, and the ionised norm at the end of the window. The response returns
  the norm outside its boundary only (§3.4). Needed by phase 7;
  until then the scaled rate shape of §4.8 is used.

#### 6.8 Cost in code and dependencies

**Estimates, to compare at Final.** About 5000 lines of source in Python and 3000 in
native code, of which about 1200 are docstrings, 8000 of tests and 2500 of
documentation, over the ten phases; phases 1 to 3 are about two fifths of it. The
estimate is rough: nothing has been prototyped inside the package. The review of
this proposal added about a fifth to the tests.

**Dependencies.** None new. The atomic provider stays optional, and phases 1 to 4
do not use it.

### 7. Verification and validation

No test runs a full-length propagation. Analytic cases run on a few planes; chain
tests on targets a few steps long; comparisons with publications and experiments
are worked examples and recorded benchmarks, run outside the test suite. A case
that needs the atomic provider has a twin on a manufactured provider with a known
current, which runs everywhere.

#### 7.1 The harmonic band

| # | Case | Compared | Tolerance set by |
|---|---|---|---|
| V1 | A Gaussian harmonic beam diffracting in vacuum | Field against the angular-spectrum integral done by quadrature, and against the paraxial closed form with its error stated | Rounding, and the Hankel grid's aperture |
| V2 | Two density profiles of equal column, with absorption, and no source; then an emitting sheet behind the absorber and in front of it | Exit field: equal in the first pair, and the known ratio in the second | Rounding: the propagator of (3) depends on the column alone, the integral does not |
| V3 | A prescribed plane-wave source with constant $\Delta k$ and absorption; then an absorption that rises along the interval, $\Lambda=-(s/h)^2$, with a constant source | Yield against (14), with intervals of many coherence lengths; the field against $0.5380795\,h$ on 1, 2, 4, 8 and 16 parts | Rounding for a constant amplitude and a linear exponent; second and third order in the spacing for a varying amplitude; second order in the number of parts for the ramp, which the control of the exponent must divide unasked |
| V4 | The $q$-th power of a focused Gaussian beam as source | Far field on the axis against the transverse integral of the source, $(\pi w_0^2/q)\,D^{1-q}$ with $D=1+iz/z_R$, integrated along z; not the axial value $D^{-q}$ alone | Quadrature of the reference |
| V5 | Every run, and the cases of V27 | The accumulated work of the source and of the medium, and the edge loss, against the change of the flux (12); the work accumulated inside the intervals, not from the energies at their ends | The tolerances of §4.4 |
| V6 | A population stepped in time | Transmission before and after against $e^{-N\sigma L}$ of each state | The slow-population assumption, stated |
| V24 | The gate: a constant current, a smooth rise to a non-zero final current, and the same with a supplied acceleration; a purely linear atom | One complex answer from all three; the leakage of the linear atom into the band against the smallest source of interest | The order of the gate's ramps; this case fixes the discretisation of the current-only path |
| V25 | The phase controls: a constant source whose delay swings by $2\pi\sin^2(\pi s/h)$ of harmonic phase inside each interval; a source translated as a whole by a delay that grows by one harmonic period per interval; the same with a delay that passes a quarter of the driver's period between two samples; a few-cycle pulse reversed, and one delayed by half a period; a frequency between two orders; a reference node that goes dark; a chirped mismatch on three spacings; a source arranged to cancel at the exit; two rings of equal weight in one column, one at rest and one whose relative delay grows by two periods of the harmonic across each interval, with the common delay constant | The field against $-J_0(\pi)\,h$ per interval; zero per interval for the ramp, with $B$ constant and the ramp in the common delay; the chain unbroken, by evaluations between the samples; the two waveforms told apart; $B$ continuous at the frequency between orders; the chain continued through the dark node; quadrature; the reported error floor for the dark output; $h$ per interval for the two rings, and not $2h$ | `phase_tolerance`; an integration with the phase control off, or with the delay taken against the axis of each plane, must fail; the two rings must fail with the control of the common delay alone and pass with the control of the relative delays, at no atomic call |
| V26 | The remainder of the medium: a background absorption cancelled by the remainder, over the whole beam and over half of it, at optical depths per step of 0.1, 1 and 10, with a source and with a field at the entrance; a real, stationary remainder; a smooth population change against a time-domain calculation that resolves the carrier; an electron density modulated at $\nu$; two frequencies coupled by a modulated real index; a population modulated beside an excluded bin; a neutral, an ion and free electrons with $a_0=-2A/\omega^2$, $a_1=a_e=-A/\omega^2$ and departures $d(t)$, $d(t)$ and $-d(t)$, whose weighted responses cancel at every time and frequency; the two bins $A'=\kappa A+1$, $B'=i\Delta B+\epsilon\kappa A$ with $\Delta=2\pi\cdot37$, over the family of substitutes and at $\kappa=i\Delta$ | The field against $h$ per step for the whole beam, exact, and within `split_tolerance` for half, with no overflow and the work of (12) closed; the flux; the field; both sidebands against the current law, with $\nu$ varied and the sidebands inside the band; the exchange $2b(\omega_2-\omega_1)$ in the balance (12); the sideband $\tilde N(\nu)\,a(\Omega)\,\tilde E(\Omega)$ within the reported sensitivity, with the substitute, the width of the mask and the bandwidth kept of the population varied; the element $\tilde d(\omega-\Omega)\,A\,(\Omega^{-2}-\omega^{-2})$ of the operator, and the bound of §4.2 against the norm of the operator assembled as a small matrix, which it must not fall below; $B/\epsilon=(e^\kappa-1)/(\kappa-i\Delta)$, at most 0.0043 over the decades and one at the phase-matched member, with the admitted bin reported as in reach and not as bounded | Rounding for the first two; the splitting's order for the others; pass or fail for the last two, which a bound taken from the frozen sum and a family without the phase-matched member must fail |
| V27 | The balance: a lossless index grating across the beam, two columns of unequal angle; the same two columns with $h\Lambda=\operatorname{diag}(0,i\delta)$ and $hM=0.1\,i\,\sigma_x$, for $\delta$ from zero through $4\pi$; the lossless slab from a dark entrance, marched through four intervals of $\pi/\lvert\Delta k\rvert$ in one run; a lossy slab | The total flux, constant for the grating; the complex amplitude of each column against the exact propagator of the two modes, $0.1\,\lvert\sin r\rvert/r$ in the second column with $r=\sqrt{(\delta/2)^2+0.1^2}$, which is $1.27\times10^{-5}$ at $\delta=4\pi$; the accumulated work, $+4/\Delta k^2$ and $-4/\Delta k^2$ in turn and zero after each pair, and against the closed form | Rounding; the test of the grating must fail without the obliquity factor, and that of the slab with a work summed without its sign; `split_phase_tolerance` for the two columns, which must fail with that control off, where the step and the step in two halves agree on 0.0998 and the flux is conserved |
| V28 | The mismatch reader on a prescribed source of known $\Delta k$ | The value read, with its mask at the zeros of the source | Rounding |

#### 7.2 The sources

| # | Case | Compared | Tolerance set by |
|---|---|---|---|
| V7 | A whole atomic problem translated by $\tau$, window, gate and field together; the field reversed; a pulse slid through a fixed gate | (5) for the first two: the spectrum times $e^{i\omega\tau}$ for a shift of whole samples, and the current reversed. The third is not a symmetry and measures the gate | Rounding (SFA, whole samples); the lattice's interpolation error for a fractional shift; the provider's recorded tolerance (TDSE) |
| V8 | The stationary-phase step of the SFA integral, for a short pulse | Against direct integration over momentum, and for a monochromatic field against the series of [11] | The stationary-phase error, reported |
| V9 | Cut-off and dipole phase | The cut-off law of [11]; $\alpha_q$ for the short path, the long path and the cut-off against [48], [49], [14] | 5 % of the published values |
| V10 | Depletion; two charge states that emit | The amplitude factor of §4.5 against a direct solution of the rate equations; the yield of a depleted source against the product of amplitudes; the share of each charge state by bin, and the mark on the bins where an open-shell ion passes a tenth | Rounding |
| V11 | SFA, both forms, against the TDSE for helium, 343 to 1030 nm, $10^{14}$ to $10^{15}$ W/cm² | Power in bands of the plateau and cut-off; emission time against photon energy; the scaling with wavelength [1], [35]; each correction switched alone, the others fixed | Recorded, not asserted: this table is the stated range of the SFA source. It decides Q5 by the rule stated there |
| V12 | Recombination, in two parts that are kept apart. The identity: a manufactured returning packet that is flat in energy, multiplied by the factor of argon's calculated table in the potential of [33], selected by name (`source="calculated"`, `potential="tong_2005"`); then the same with a packet of known slope. The physics: the Cooper minimum of argon in a corrected spectrum of the SFA source | For the flat packet, the complex spectrum against the table bin by bin, and the minimum at the table's own; for the sloped packet, the minimum displaced from the table's by the amount the slope gives, $S'=W'\lvert D\rvert^2$ at a minimum of $\lvert D\rvert^2$ that is not zero, which a test that asserts coincidence must fail. For the spectrum: its minimum beside the minimum of the amplitude that made it, in the same spectral density (the same dipole puts its minimum 2.6 eV apart in two normalisations), beside that of the second calculated table, and beside optmat's total cross-section, whose minimum is at 50.0 eV and includes the 3s shell. The one-electron amplitudes of [28], with their minimum at 44 eV in the length form and at 86 eV in the acceleration form, are a further comparison | Rounding for the identity. The minima are reported as results of the model, each with its potential, shell, spectral density and the resolution of its extraction, and none is asserted to coincide with another |
| V13 | The TDSE source | Change of the source between the provider's presets; the complex source in the band on the returned lattice against a lattice of half the spacing; a tone at 0.9 of the upper edge of the band, through the acceleration and through a current made by quadrature on the returned lattice | The provider's record (P1); `lattice_tolerance`; the tone exact through the acceleration, and through the current reduced by the factor of §4.3, which the comparison at half the spacing must report |
| V34 | The quadrature of (7) on a known integrand: $\mathcal E=1$, $I_p=\tfrac12$, $A=-t$, $d=k/(1+k^2)^3$ on $0\le\tau\le1$, for which the integrand is $\sqrt\tau\cos(\pi/4+\tau/2+\tau^3/24)/(1+\tau^2/4)^6$; a constant added to $A$ | The integral, 0.197107729590391, on 64, 128 and 256 panels; the invariance | Order two observed between each pair of lattices, with errors near $6.0\times10^{-6}$, $1.5\times10^{-6}$ and $3.7\times10^{-7}$; a rule that corrects a fixed number of panels has order 3/2 and must fail; rounding for the invariance at constants up to $10^3$ atomic units |
| V35 | The return form (13) | With the integral over the time of birth done by quadrature in place of $f$, against (7) as complex spectra in bands, as the Keldysh parameter falls; the same with the static rate of the model itself; the dipole against $\sqrt w$ with the depletion held fixed (a doubled rate gives $\sqrt2$); the acceleration form against a sum of the force element over the classical returns of a monochromatic field, written independently, as a complex spectrum; hydrogen in the one-cycle pulse of [26], of amplitude 0.18 and frequency 0.057 atomic units, with the acceleration form, the static rate that paper used, supplied as a table, and every return of the cycle, against the TDSE; a field zero on a sample and between two | The phase, within the asymptotic error and falling with it; the asymptotic order; rounding; rounding; a factor of two in the plateau, the agreement [26] reports; convergence with the lattice |
| V36 | The recombination factor | $Q=1$ for the model's own dipole; a table with a known complex phase; the bins at and beside the threshold margin; both sides of a minimum; the calculated table's asymmetry parameter for neon and argon against the measured one, which is a test of the calculation and not of a table whose modulus was fixed by that measurement; a registry that holds comparison tables only, with the default setting, with a table named and its potential, with a table named without its potential where two exist, and with a band that passes the end of the table or crosses a gap; the first example of §5.1 as written | Rounding; the data's uncertainty; a refusal for the default, a run for the named table with its identity in the result, a refusal as ambiguous, and a refusal that names the charge state and the bins; the example runs |

#### 7.3 The chain

| # | Case | Compared | Tolerance set by |
|---|---|---|---|
| V14 | A driver with a curved wave front and a steep dipole phase | The source on $N$, $2N$ and all atom nodes, with and without the delay factor | `node_tolerance`; the undelayed form must fail, to show the test has power |
| V15 | Scale invariance: two short targets with $s=1$ and $s=2$ | Efficiency and normalised spectra, for the SFA and for the TDSE source [46], [50] | The paraxial error of the smaller target |
| V16 | A wide beam in a uniform target | The band's yield against `harmonic_buildup` (11) | The plane-wave limit |
| V17 | Published design numbers | Critical ionisation, absorption cross-sections and the intensity window of [45] for argon and neon; the capillary pressures of [41], [42]; the formulae of [51]; (14) at the limits of [43] | The differences between optmat's data and each paper's, itemised |
| V18 | Published calculations | The neon-jet examples of the open program [16], on its published inputs, with the plain source of §5.2; an argon case of [19]; the calculated yield against length of [7] for neon at 800 nm, which that paper follows to 2.7 mm at constant density | A comparison with the differences explained; no tolerance |
| V19 | Published measurements | The helium jet of [2], driven at 516 nm, where the ninth harmonic lies between the bands (§4.12): the flux at 13.5 nm and its curve against backing pressure; absorption-limited generation [52], [43]; the pressure curve of a capillary [42]; the spectra and cut-offs that [7] measured from its 0.9 mm target | Reported with the budget of §7.4, on the rules below |
| V20 | TDSE-driven on the radial grid | All nodes active against the default active set; the weak-field limit against a Kerr run with the same cubic term; the energy lost by the driver over a step against the work $\int E\,j\,dt$ of its atoms; one driver run with no band, and with each of two bands that share no bin and need different spectators | `active_tolerance`; rounding; the driver's tolerance; the driver's record, its sequence of steps and its ledger of calls and active rows equal bit for bit in the three runs |
| V21 | One-way against TDSE-driven where the rate model is good; then manufactured atoms: a rate model that gives $10^{-7}$ where the atom gives $10^{-2}$; a plane with no node above the floor; a rate model that gives nothing where the atom ionises; two histories of different onset and one final yield; a rate run of two stages that ends with $p_2=1$ against a one-electron row that has lost its whole norm; a row whose record gives no mapping to a charge | Harmonic spectra and the comparison of §4.6; a failure counted in full; a plane reported as not tested; a field factor that exists; equal comparisons, different bands, and the history listed as open; free electrons per atom of 2 against 1, a failure that names the missing stage, where the ionised fractions agree at one; the comparison recorded as unavailable and the result not qualified | Recorded; pass or fail for the manufactured cases |
| V22 | Every kernel, in the phase that adds it | `numpy_ref` against native | Rounding-level parity, by the rules of SEP 25 |
| V23 | A capillary | The band in the bore against the band in free space for the same driver field, on a field that does not reach the wall and on one that does; atoms at every node against the field-scale interpolation; a wall that reflects with a prescribed amplitude and a phase that is varied | The bore's Fresnel number; `node_tolerance`; the flux incident on the wall against the flux the absorbing edge removes; the range of the collected flux over the phase, which is the uncertainty of Q13 and is not bounded from below by the absorber |
| V29 | The controls have power: a line folded by the lattice (86 cycles on 96 samples); a factor $B$ that turns by a whole cycle per node; a driver with a spectral zero at the reference frequency, with a node of the beam, and with a delay of a fraction of a sample | Each must be caught by the check atoms, or handled by the delay and sign, and each is missed by the spectral-tail and phase-step monitors it replaces | Pass or fail |
| V30 | The record: a run in process against `generate` on its file; a file thinned until a control cannot be met; batches returned out of order; a driver interrupted and resumed, and a source pass interrupted before its last anchor; a stepper with no field between steps; a march with a phase plane; `generate` with a wider band; a shared run whose arrival spread forces $m=2$, uninterrupted and resumed from its file; a file whose projections are on the comb of $m=1$ and a band that needs $m=2$; the gated trace $\cos(2\pi\,16\,t/T)\sin^4(\pi t/T)$ on 256 samples | Equal bands; a refusal that names the control and the place; equal bands; equal bands, plane sequences and call ledgers; a refusal at translation that names the admitted steppers; both sides in the record and an interval that ends at the plane; the wider band against a run that asked for it; the complex spectrum of the band against a direct transform of the gated rows on the comb $2\pi/2T$, in both runs; those rows replayed and charged, none interpolated in frequency; zero on the bins 20 to 25 of the comb $2\pi/T$ and not at the half-bins between | Rounding |
| V31 | Claims: a relative plane through a filter and a reload; an anchored plane through a filter; a pressure scan of a relative source; a relative plane through each path that returns an energy today: `energy()` and `spectral_energy()` of the plane, `transport` with no element and with a lossy element, a remapping to another geometry, every energy field of the reports, and all of them again after a reload; an SI plane through the same | The claim unchanged; no conversion to photons for the relative plane; one normalisation across the scan; a relative quantity at every one, a refusal where a number of joules is asked, and the ledger of `transport` closed in the plane's own units; plain joules for the SI plane, bit for bit as today | Pass or fail |
| V32 | Export: a tilted column and a delayed pulse, from two atomic lattices, through `field_plane` and vacuum transport; two emitting sheets whose contributions arrive a stated delay apart, up to and beyond the window, with a constant and with a changing absorber between them; a divergent beam through a column of gas; slices of one, five and six bins of the comb, exported, written, read and exported again | Absolute phase, energy and photon number; the energy in a band of whole fringes, twice that of one sheet and not four times, with the window lengthened unasked or the run refused; the transmission of each column, with its obliquity; the absolute frequency of every bin, the phase of a known delay and the integrated flux, with the carrier on a bin of the comb and the added bins marked as holding no data | Rounding; the time step of the envelope grid is the conversion under test; `window_fill` |
| V33 | The rate equations: two stages with equal constant rates $w$; the second rate set to zero; a run of today's model with strong depletion; a constant probe in a gas held fully singly ionised, and in the neutral gas, with the depletion policy; two bursts of ionisation half a spin–orbit period apart, with the alignment as made, averaged and at the two ends of optmat's interval, and with cohorts followed from their births | $p_0=e^{-wt}$, $p_1=wt\,e^{-wt}$, $p_2=1-p_0-p_1$, with positivity, the electron count and the ionisation work; one stage, with and without the depletion policy; the stored result of today, bit for bit; the polarisation $N_\mathrm{at}(\alpha_1-\alpha_0)E$ with the polarisabilities read from optmat's registry in C m²/V, and no change for the neutral; the populations and the energy lost, the latter from the drain of each orientation and not from one energy per event, with the two-burst result outside the interval spanned by the ion as made and the average | Rounding; recorded for the two bursts, which show that the first two alignments are a sensitivity and the ends a range |
| V37 | The shared construction: against a replay of every plane; a predictor whose field is the accepted field shifted in time as a whole; an unchanged driver on two refinements of the lattice with a line above the Nyquist frequency of the coarser; a manufactured atom that emits a tone at the sampling frequency of the returned lattice less a frequency of the driver | The harmonic source and field; the shared source equal to the replayed one, the shift being a delay; the amplitude and phase of the line, and no folded line in the driver's band; the driver's band and the harmonic band each against a reference on a finer lattice, with the tone absent from the driver's current to the recorded bound and both bands gated inside the valid samples | Recorded as the budget term; the lattice's interpolation error; `lattice_tolerance`; the provider's recorded bound, and a refusal of `"shared"` for a preset that cannot meet it |
| V38 | The active set and the spectators: the edge of the active set swept across a node; an emitting annulus; a node that the band alone needs | Near and far field and the flux through a small aperture against all nodes active; at the spectator, the driver's source equal to the cubic term and the current present in the band | `emitter_tolerance` and `active_tolerance`; rounding |
| V39 | Gas across the beam (with the proposal of §2.3, not a phase of this SEP): a weak wedge of density; a periodic density | The deflection of the harmonic beam against the wedge's gradient of column; the total flux | Rounding |
| V40 | Ions in the TDSE (phase 9): He⁺ against the provider's hydrogen under the scaling of a hydrogen-like ion; the number of times of birth; Ar⁺ in the one-electron potential, sublevel by sublevel, against the published many-electron spectra [57], [58] | The current; the convergence of the ion's emission; the position of the Cooper minimum and the ratio of the yields of the sublevels | The provider's tolerance; recorded; recorded, and it decides whether a one-electron Ar⁺ is admitted |
| V41 | The dressed response (phase 10): single atoms driven by the driver and a weak probe in the harmonic band, the probe a normalised copy of the local harmonic waveform, at two amplitudes and both signs, against the driver alone; the same with the driver off; two probes of equal norm whose two components have opposite relative phase, on a manufactured atom whose change of current is the difference of the two components; a manufactured atom whose freed electrons obey the current law with a prescribed density; a weak probe delayed until after the ionisation, with the model's outer radius and the delay varied across the time at which the freed electron leaves it; all of the single-atom steps on the correlated helium model for the 343 nm qualification case of §4.12, on its preset, pulse, lattice and interval; then the band with the current (15) against the band without, on one driver record; then the driver propagated again | The part of the output odd in the probe, and linear in its amplitude, against the response of the undriven species weighted by the populations, with the even part as the second order, formed from a matched pair of full and first-order outputs (P7); zero for the full output less its first order with the driver off, to the stated error; zero for the first of the two probes and not for the second, so that a response measured along one waveform is not used along another; the plasma phase of the band, present once; the response of the ion that is left, present once and not twice or not at all; the change of the band; the change of the driver's record | Recorded: the first is the bound of §4.1, the others the measurements of phase 10. For a model that cannot supply the matched pair, or whose share of the ion's response is not bounded, the case is recorded as open for that model and no result of it is `qualified` |
| V42 | The rates of ions (phase 4), the first in two parts. The scaling: the rate formula with an ionisation energy of exactly four times hydrogen's and the same scaled structure coefficient, against four times hydrogen's rate at an eighth of the field and a quarter of the frequency. The model as shipped: He⁺ from optmat's registry, with its tabulated ionisation energy, against the same over a range of fields. Then the rate equations against the measured yields of Ar⁺ to Ar⁶⁺ across a focus [59] and the appearance intensities of [60] | The rate; the deviation that optmat documents for its shipped model, 0.25 % at a field of 0.3 atomic units and more below, which a test at rounding would fail for a correct implementation; the yields and the intensities | Rounding for the scaling on ideal inputs; optmat's documented deviation for the shipped model; recorded beside the uncertainty of the measurements. None of this is the scaling of the one-electron TDSE, which is V40 |
| V43 | The count of a p shell (phase 5): a shell whose sublevel rows are identical, returned as the mean per effective electron; a provider that returns the current of all its electrons; a response whose record says neither; a mean loss of 0.2 in every orbital | The source six times the returned mean, the field six times and the flux 36 times at a fixed linear propagation, with both numbers and the convention in the result and the claim `si` with the count listed as open; no factor; a refusal; the three numbers 0.2, 1.2 and $1-0.8^6=0.738$, each under its own name, and the comparison of §4.6 made on the second | Rounding; pass or fail. The factor is applied once: forming the source twice from one plane must give the same field |

Benchmarks are recorded on short windows by the rules of
[benchmarking.md](../benchmarking.md): the SFA kernel per atom, the harmonic march
per driver sample, and a source plane of forty atoms end to end.

**Comparisons with measurements (V19).** A published flux is usually the flux at
the source, inferred from the detector's counts by dividing out the beamline. The
authors of [2] divide their camera counts by the responsivity, the exposure, the
grating efficiency, the filter transmission and the reflectivity of their
grazing-incidence plates, and state a relative uncertainty of 21 % for the result.
Comparing such a number with a calculation carried through the same filter would
count the filter twice. Each comparison therefore states its plane: the calculated
flux at the exit of the target within the stated angular acceptance, bandwidth and
repetition rate against the published source flux; and, separately, the calculated
signal after the modelled beamline against the published signal where that is
given. The experimental uncertainty and the budget of the calculation are reported
side by side and are not combined.

A comparison also inherits what a paper assumed about its target. In [2] the
density in the jet is not measured: it is the ideal-gas value at the backing
pressure divided by 4.4, for the expansion and the losses in the supply line, on a
profile from a flow calculation. The benchmark records that assumption, repeats
the run over a stated range of the factor and reports the sensitivity of the flux
to it. It also keeps two comparisons apart: the calculated flux, with no factor
applied, against the measured flux; and the calculated spectrum against the
measured one in shape, each normalised, which is all that a published simulation
scaled to a measured harmonic can show. The yield against length of [7] is a
calculation and stands under V18; what [7] measured is the spectrum from a target
of 0.9 mm.

**Without the atomic provider.** The SFA source is tested against the analytic
cases above, against direct integration over momentum, against the published
program [16], and against complex spectra of the provider for a few waveforms of
hydrogen and helium that are stored with the tests, with the script and the
provider version that made them. This is the reference that #279 asks for.

#### 7.4 The error budget

Each term is computed or looked up by the run and listed in `out.harmonics.budget`
with its value, how it was bounded, and whether it is open.

| Term | Bounded by |
|---|---|
| Higher orders in the harmonic field | The measured ratio of field strengths at the atoms (§4.1) |
| Ionisation by the harmonics | The fraction computed from the photon fluence of the band, beside the driver's (§4.1) |
| The dressed response | V41, for the conditions of the run; open before phase 10 |
| The action of the harmonic field on the driver | The estimate and the repeated driver of phase 10 (§11); open before it |
| Orders between the bands | None lies there; otherwise open, with the sensitivity of V41, and closed by no phase of this SEP |
| The first-order medium terms | The phase of §4.2 over the length of the target |
| Bins outside the linear data | Listed; a result that reports one is not qualified |
| Coupling out of excluded bins | Exact for a bin out of reach. In reach: a sensitivity over the family of substitutes, the phase-matched one included, which closes the term only where the excluded response has a stated range that the family covers (§4.2) |
| The atomic lattice, the atom nodes, the source planes | The measured errors of the check atoms and of the bisection (§4.4) |
| The exponent inside an interval; the relative delays; the splitting | The measured departures and advances; the bound on the norm of the remainder and on the phase separation of the columns it couples, on every interval (§4.2, §4.4) |
| The time window | The spread of arrival times against the window (§4.4) |
| The driver's phase | The driver's accumulated error estimate times the highest order of the band, and a run at a tighter tolerance |
| The gate | The leakage measured in V24 for the gate of the run |
| The emitters and the active set | The source at the node beyond the edge (§4.4, §4.8) |
| Shared against replayed sources | The measured difference on the check planes (§4.8) |
| The populations | The owner of §4.6 or §4.8, and the band recomputed with stationary populations; their history, open without a population against time from the atoms |
| One-way plasma consistency | The difference of §4.6, plane by plane, and the planes not tested |
| The atom | The provider's recorded convergence of the harmonic spectrum on the bins it names, and its model error against a named reference at the run's wavelength, pulse form and range of intensity, with the share of the source from atoms outside that range (§4.12); the ionisation yield above all |
| The count of a p shell | The independent-electron convention, named; open until a many-electron reference has measured the amplitude and the charge (§4.6) |
| Fitted terms: a scaled driver, a scaled rate history | Named; either leaves the result `si` |
| Open-shell ions in the SFA source | Their share by bin; the weight is open until V40 (§4.5) |
| The alignment of an ion in the rate of the next stage | The populations at the two ends of optmat's interval, or cohorts; the ion as made against the average is a sensitivity and closes nothing (§4.9) |
| The wall of a capillary | The flux incident on it, and the range of the collected flux over the wall's reflection (V23) |
| optmat's data | The uncertainty of each refractivity, cross-section and filter; for an ion, whether the response is stated as complex or as an absorption alone (§6.6, O4) |
| Symmetry and polarisation | Assumed, and stated |

The claim follows from the table by the rules of §4.12.

### 8. Documentation

- **A new guide chapter,** `docs/guide/hhg/`: the model and its two bands; the
  sources and what each may claim; gas targets; the detector and photon flux; the
  design tools; a page on validity that carries the tables of V11 and §7.4.
- **Extended pages:** [the TDSE response](../../guide/media/tdse.md) (free space,
  the active set, the shared and replayed sources),
  [the free-space model](../../guide/free-space/model.md),
  [design tools](../../guide/workflows/design-tools.md),
  [coupling](../../guide/workflows/coupling.md) (the detector elements), the
  [kernel contract](../kernel-contract.md), and the Luna differences page.
- **Worked examples** in the gallery: a design study with the tools alone; an SFA
  run of a jet with its map of work and mismatch; an anchored run; a capillary; a
  one-way TDSE run generated from a recorded driver; and, as long tutorials outside
  the gallery's time budget, the TDSE-driven flagship and the comparison with a
  measured flux.
- Docstrings for every public name of §5, with units and ranges.

### 9. Compatibility and impact

- **Additive.** No default changes and no existing run changes: without `harmonics`
  nothing new executes, `PlasmaResponse(stages=1)` is today's model bit for bit, and
  the depletion of the cubic response is off unless asked for (§4.9).
- **A refusal lifted.** `TDSEGasResponse` becomes admissible on the radial grid. Its
  capillary behaviour is unchanged.
- **Output schema.** New groups for the driver record, the source planes and the
  harmonic band with its planes, statistics and budget; a claim on every field
  plane made from a band; and a new version of the TDSE descriptor for the active
  set. That version is the one after SEP 60's: SEP 56 made the descriptor version
  6 and SEP 60 makes it 7. Files without the groups read as before.
- **Field planes.** The plane gains the claim as a field of its identity, and its
  energy methods, the report of `transport` and the check of the remapping
  return relative quantities for a relative plane (§5.4). A plane without the
  field is SI and every existing call on it returns what it returns today.
- **Kernel contract.** The three additions of §6.2, with the frozen tables. No
  auxiliary evolving state is added.
- **Validated results.** None is affected.
- **Luna.jl.** Luna has a single-atom SFA dipole that is not coupled to propagation.
  The differences page records that solprop's source uses the product of amplitudes
  for depletion, a window on the local period, the recombination factor of §4.5 and
  the current form (4), so that its plain mode is the comparable one.
- **Dependencies between repositories.** Phases 1 to 4 need optmat releases (§6.6);
  phases 5 to 7, 9 and 10 need provider changes (§6.7). A phase does not start until
  what it needs is released or, for the provider, on its main branch. Phase 1 is
  the exception: it starts on optmat's index as released and is Final when O1 is.
- **Dependencies inside solprop.** Phases 5 to 7, 9 and 10 change modules that
  the open pull requests of SEP 56 and SEP 60 also change (§3.6), and start from
  a `main` that holds both. Phases 1 to 4 do not touch the TDSE route and do not
  wait.

### 10. Alternatives considered

1. **One field on one grid, every atom driven by all of it** [9], [10], [53]. This is
   the complete model. Its cost is set by the harmonics: steps of a fraction of the
   shortest coherence length, a transverse grid that resolves the harmonics' phase
   fronts, an atom at every node of that grid at every step, and the linear response of
   the atom taken out across the whole spectrum [10], with the field at the resonances
   filtered by hand where the atom does not damp them [9]. For a target of experimental
   size in two transverse dimensions that is two to three orders of magnitude more
   atomic work than §4.8. The split of §4.1 keeps the feedback that those calculations
   found to matter. Phase 10 measures the rest.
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
9. **A Crank–Nicolson march on a radial grid of points** [16], [19], as most published
   codes use. solprop's Hankel grids give the exact diffraction operator and the far
   field for free.
10. **The harmonic source as an entry of the `responses` list.** A response acts on
    the driver; the harmonic source does not, and in the TDSE-driven mode it is not
    a separate object at all. A keyword keeps the two roles apart.
11. **A separate package.** The TDSE-driven mode lives inside the driver's march and
    cannot be outside it; the rest shares its grids, its transport and its tools.
12. **The harmonic band as an evolving state of the driver's march,** advanced at
    each accepted step, with a controller that bounds the step. This was the design
    of the first draft and was given up in review. No information flows from the
    band to the driver, so the coupling bought nothing. It cost a harmonic error
    estimate that would have had to veto steps already taken, an interpolated
    source that contained the field being advanced, a source tied to a predictor's
    waveform, and a state to carry through rejected trials and restarts. Separate
    passes (§6.1) do the same work with the driver's march as it is.
13. **The ionisation step corrected at each real time of birth** by the ratio of a
    calibrated rate to the model's own. Withdrawn (§4.5): the ratio is unbounded
    near the zeros of the field.

### 11. Phases

Every phase is qualified and reported on its own, on `numpy_ref` and native CPU,
with its tests and its manual page. All of them are made on the SEP's one branch
and reach `main` in its one pull request (SEP 0 §6); "on its own" means that the
evidence of a phase does not wait for a later one, not that it merges separately.
V5 (the balance) and V22 (parity) recur in every phase that adds a term or a
kernel, V30 (the record) in every phase that adds a pass, and V31 (the claims) in
every phase that adds a reader.

1. **Design tools.** The functions of §5.5 on optmat's harmonic-band index (O1),
   without the filter tool. Verifies V17 and the tool half of V16. It starts on the
   index as optmat has released it, and is Final when O1 is released.
2. **The harmonic band.** Its grids, the march of §4.2 and §4.4 with prescribed
   sources and a prescribed medium, the driver record, the balance and the readers,
   the export, the detector elements and the filter tool (O2). Verifies V1 to V5,
   V16, V22, V24 on a manufactured current, V25, V26 with prescribed populations,
   V27, V28, V30 to V32. Decides Q2 and Q3.
3. **The SFA source,** one-way on the radial grid, with gas profiles along z: the
   integral form, the recombination factor (O5; on a named comparison table
   while optmat has no recommended one), the delay-factored interpolation
   and its controls, and the return form as an experimental setting. Verifies V7
   to V10, V12, V14, V15 (SFA), V18, V29, V34, V36 and the parts of V35 that need
   no TDSE. Decides Q4. Closes #279.
4. **Multiple ionisation and ions** in the rate-based driver and the SFA source,
   the depletion policy and the time-dependent medium (O3, O4). The rates above
   Ne⁺ and Ar⁺ are uncalibrated (§3.7), and a result that depends on one says so in
   its budget. The alignment of the hole enters the rate of the second stage as
   optmat's declared input, with the rate and the energy drain of each
   orientation; the default is its average over the spin–orbit
   period, and a run reports the populations for the ion as made, for the
   average and at the two ends of optmat's interval. The first two are a
   sensitivity and the ends are the range (§4.9). Verifies V6, V33,
   V42 and V26 with the populations of the rate equations.
5. **The one-way TDSE source and anchoring** (P1, P2). Verifies V7 (TDSE), V11,
   V13, V15 (TDSE), V24 on the provider's currents, the rest of V35, and V43
   on a manufactured provider. Decides
   Q5 and Q7. First results in SI units, for helium, with the claim `si`. The
   same holds for neon and argon when their presets exist (P3), in the
   independent-electron convention of §4.6.
6. **Capillaries.** The harmonic band in the bore with the modal driver: the SFA
   source, and the harmonic source of the existing capillary TDSE response, shared
   and replayed. Verifies V23, V37 and the capillary part of V19. This is the first
   TDSE-driven result, at the smallest cost in new code. The driver is that of
   SEP 60, with the continuation as that SEP's default has it for the model, and
   the phase reports the band with the term on and off for one case.
7. **TDSE-driven propagation in free space.** First the measured cost of a step
   (§6.4); then the TDSE response on the radial grid with the active set, contract
   additions 2 and 3, `ResponseSource` and the populations (P8). Verifies V20,
   V21, V37, V38 and the flagship of V19. Decides Q8 and Q9. The continuation of
   SEP 60 is carried at every node of the active set (§4.8), and the drive band
   and the band rule of SEP 56 apply to argon TDCIS on this grid as in a
   capillary.
8. **Other grids.** The harmonic band on the Cartesian and line grids with the SFA
   source (needs #206). Verifies V27 on those grids. A gas density that varies
   across the beam is not part of this SEP (§2.3). When the proposal that adds it
   to the driver exists, the remainder of §4.2 takes the same density, and V39 is
   the test of the band's half.
9. **Ions in the TDSE** (P6): He⁺ as a second emitter, then Ne⁺ and Ar⁺ in
   one-electron potentials if V40 admits them. An ion born during the
   pulse has not radiated before its birth, and an ion solved from the start of the
   window and weighted by its population afterwards would count electrons that left
   it before it existed. The phase solves the ion from several times of birth and
   weights each solution by the population born in its interval; the simple
   weighting is admitted only where the population changes little within a period.
   Verifies V40. Research status until validated.
10. **Harmonic feedback** (P7). Three measurements, in this order, each reported on
    its own. Research status.

    *Single atoms* (V41). This step may be brought forward to any time after phase
    5 and is what the claim `qualified` waits for. An atom is driven by a recorded
    waveform of the driver with and without a weak probe in the harmonic band, at
    two amplitudes and both signs. The part of the change of its current that is
    odd in the probe and linear in its amplitude is the dressed linear response,
    formed from the total acceleration on the returned lattice (§4.3);
    the even part is the second order; and the change of its current in the driver
    band, per unit of probe, is the action of a harmonic field on the driver's
    source. A probe at an order between the bands gives the sensitivity of §4.1
    and no more, since no field is computed for that order.

    What is measured is a derivative along the probe, and a driven atom mixes
    frequencies and phases, so the derivative along one waveform says nothing of
    another: if a component of the change is the difference of two components of
    the probe, a probe with the two in phase measures zero and one of the same
    norm with them opposed does not. The probe at an atom is therefore a
    normalised copy of the complex waveform of the harmonic field at that atom, as
    the run computed it, handed to the provider as an explicit reference waveform
    (P7). The provider's result is per unit of the scale that multiplies that
    reference, and solprop restores the scale of the local field once. A response
    measured at one atom is used at another only where their local waveforms
    agree to a stated tolerance; otherwise the pair is run again there.

    The measurement needs, for each model and observable, the full output and
    the first-order output through one linear map (P7). A model that cannot
    supply the pair above the threshold, on the preset of the run, has no result
    here. For the first target the model is the correlated helium model and the
    case is the 343 nm qualification case (§4.12).

    *The band at a fixed driver.* On one driver record the band is integrated with
    the atoms driven by both fields, plane by plane, and compared with the band
    without. The current of the medium is then

    $$\tilde J_M^\mathrm{fb}=\tilde J_\mathrm{opt}
    \big[N_\mathrm{at}\,a_0;\;N_Z(t)\,a_Z,\ Z\ge1\big]
    +N_\mathrm{at}\,\mathcal P_x\big(j[E_d+E_x]-j[E_d]-j_1^{(0)}[E_x]\big),\tag{15}$$

    in which $\tilde J_\mathrm{opt}$ is the bound current of (2) with optmat's
    response, for the neutral at its density before the pulse and for the ions with
    their populations, and $j_1^{(0)}[E_x]$ is the first-order response of the same
    atom to $E_x$ with no driver (P7). The first order is linear in the whole
    field, so the bracket is the difference of two rows, each less its own first
    order, and no third run is made. Each response is counted once. The
    field-free response of the neutral is optmat's, and the atom's own is taken
    out. The loss of that response as the neutral ionises, the response of the
    freed electrons, those that have left the provider's volume and are still
    driven included, and the dressing are the atom's, in the bracket; the terms of
    (2) in $\Delta N_0$ and in $N_e$ are therefore both switched off. The ions keep
    optmat's response, which a one-electron atom does not have. A model that
    holds the electrons of the ion is not the opposite case. The provider's
    correlated helium model holds no response of the ion with one ionic state.
    With several it holds a part of it while the outer electron is inside the
    model's outer radius and drops it when that electron leaves, so that
    switching the term off loses the ions left behind and keeping it counts
    twice what the model still holds. Until the provider states that partition
    and bounds what is left (P5), such a model is outside the claim of this
    step in any regime where the ions respond in the band: for helium, where
    the population of He⁺ passes the floor and the band reaches its lines from
    40.8 eV. A weak probe delayed until after the ionisation, with the outer
    radius and the delay varied across the time at which the electron leaves,
    must find the response of the ion once (V41); the plasma test below cannot
    show it. The
    depletion in the bracket carries the atom's own cross-section, whose ratio to
    optmat's is measured in the first step and recorded. A manufactured atom whose
    freed electrons obey the current law with a prescribed density must give the
    plasma phase of (2) once (V41). The observable is the change of the complex
    field of the band at the exit, in energy and in the far field on the axis,
    against the tolerance of the budget.

    *The driver.* The first step gives the change of the driver's source per unit
    of the local harmonic waveform, and a run gives that waveform at every atom.
    Their product, against the driver's own source, is computed without a
    propagation, for the atoms whose waveform is the one the response was
    measured along, and is an entry of the budget. Where it exceeds the tolerance the driver is
    propagated again, its atoms driven by its own field and by the band of the
    pass before, which is known at every plane, and the change of the driver's
    record is the measure. One repetition is the deliverable; whether to iterate
    further is left to its result.

    What stays open after this phase is the field of an order between the bands
    (§4.1). The deliverable is the three measurements and a recommendation.

Phases 6 and 7 are independent of each other and may be taken in either order;
phase 8 depends only on phase 3.

The first `qualified` result is not the product of one phase. It is helium at
343 nm (§4.12) and needs phase 5 or phase 7 for the run, the single-atom step of
phase 10 for the dressed response, and three things of the provider on the
343 nm qualification case: the convergence record that scores the seventh
harmonic above the threshold (P1), the comparison of the correlated model with
the two-electron solver (P5), and the matched pair of outputs above the
threshold on the correlated model (P7). Each is conditional in the provider's
proposals, on a reference that converges or on a method that qualifies, and
where one is missing the result stays `si` and says which. The 400 nm benchmark
is needed by none of the phases; it is the provider's evidence that its
reference can be trusted.

### 12. Open questions

- **Q1 (decided, 2026-12-18).** Phase 1 starts on optmat's harmonic-band index as
  released, which is public and accepts arrays (§3.5), and is Final when O1 is
  released. The uncertainty of the index is carried into a result as an entry of
  its own in the budget and is not combined with the others.
- **Q2 (phase 2).** The default radius and node count of the band's radial grid, and
  whether the band may use a grid narrower than the driver's without an absorbing
  collar of its own. And whether `transport` and the elements of SEP 31 take a
  spatial plane on an envelope grid as they stand, or the export of §4.10 needs an
  extension of the plane: the plane and `transport` carry an envelope layout of
  the time grid today, and no element was found to refuse one. Two things are
  settled since: the slice of the comb becomes an envelope grid by the rule of
  §4.10, and the plane is extended by the claim and by typed energies (§5.4).
  V32 and V31 test both.
- **Q3 (phase 2).** The order of the amplitude model in (6), linear or quadratic,
  and the defaults of the tolerances of `SourceSampling`.
- **Q4 (phase 3).** The default excursion window, and whether the first-return
  window should carry a stated correction of the long path's weight.
- **Q5 (phase 5).** Whether the return form (13) with optmat's rate becomes the
  default SFA source. It does if, in V11, the ratio of the SFA to the TDSE power in
  the plateau varies over the ladder of intensity by less with (13) than with (7)
  at each wavelength, and within a factor of two at Keldysh parameters below
  two-thirds; otherwise (7) stays the default and (13) stays experimental with its
  measured range. Whether it has any use at 343 to 515 nm, where the Keldysh
  parameter is of order one and [26] makes no claim, is part of the answer.
- **Q6 (decided, 2026-12-18).** The correlated helium model carries the first
  qualified result, through P5. A result from the SAE atom is reported in SI units
  with its ionisation bias stated and stays `si` (§4.12). The target was fixed
  on 2026-12-19: 400 nm stays the provider's atomic benchmark, where the model
  can be compared with a two-electron solution, and
  the first propagated result to be called `qualified` is helium at 343 nm. A
  run at 400 nm cannot be, since its seventh harmonic lies between the bands.
  The comparison at 343 nm, the scored bins and the driven probe on the same
  preset are named needs (P1, P5, P7, §4.12); the numbers of the case are a
  proposal for the provider's maintainers to confirm.
- **Q7 (phase 5).** Whether applying the anchoring factor is admitted at all, or the
  factor is a report only.
- **Q8 (phase 7).** The cubic term outside the active set for a response whose
  policy keeps the model's own cubic term.
- **Q9 (phase 7).** How far below the first resonance the driver band of a
  TDSE-driven run ends by default, and what its orders near the resonance cost on
  the driver's grid. One part is decided (2026-12-18): a case with an order between
  the bands, which includes helium at 400 and 515 nm and neon at 343 nm, runs with a
  warning that names the order and is never `qualified` under this SEP (§4.1,
  §4.12). It is not refused. A second part is decided elsewhere: for argon TDCIS
  the reach is set by the band rule and the drive band of SEP 56, with the
  model's line at 11.94 eV, and this SEP sets no default for it (§4.1). What
  stays open is the default for the other models, helium's above all, and
  whether a one-electron argon needs a rule of the same kind about its own
  line.
- **Q10 (decided, 2026-12-18).** The transverse density term is a proposal of its
  own and not a phase of this SEP (§2.3, phase 8). Which jets are far enough from
  axial symmetry to need the Cartesian grid goes with that proposal.
- **Q11 (done, 2026-12-18).** The citations first read from the publisher's or the
  author's copy have been checked against the library's verified copies, and the
  text corrected where a paper says less than was attributed to it. For [29] and
  [34] the verified copy is a preprint.
- **Q12 (decided, 2026-12-18).** Three optmat proposals and five provider
  proposals, grouped as §6.6 and §6.7 say. This SEP is accepted when the first of
  each is drafted and numbered; none has to be accepted first. They are OEP 10, 11
  and 12 in optmat and REP 7 to 11 in the provider's repository.
- **Q13 (decided, 2026-12-18).** Harmonics that reach the wall of a capillary are
  absorbed, as proposed. At the grazing angles of a harmonic beam in a bore the
  reflectance of glass is high, and an absorbing wall is not a lower bound of what
  a detector collects: the field is coherent, and a reflected part can cancel the
  direct one (a direct amplitude of one and a reflected one of minus a half leave
  a quarter of the direct signal). The run therefore reports the flux incident on
  the wall, which is what the absorber removes, and V23 gives the range of the
  collected flux when the wall reflects with a phase that is varied. A model of
  the reflecting wall is added later only if that range proves large in the cases
  of §2.1.
- **Q14 (decided, 2026-12-18).** Neither molecular gases nor elliptical polarisation
  is wanted next. The next work on harmonics after this SEP is the tunable
  ultraviolet driver of Q16, and nothing is asked of the provider for the other
  two.
- **Q15 (deferred, 2026-12-18, to the report of phase 5).** Whether a one-way run
  should be iterated: the yields of its atoms against the local waveform correct
  the rate model, and the driver is
  propagated again. Each iteration is as parallel as the first, and it may bring a
  one-way run close to a TDSE-driven one at a fraction of the sequential cost, or
  fail to converge where the plasma reshapes the driver. It is not designed here,
  and V21 will show whether it is worth designing.
- **Q16 (after phase 7).** Drivers of 140 to 300 nm, tunable, such as resonant
  dispersive-wave emission in a gas-filled hollow fibre provides. The maintainers
  want them and this SEP does not reach them; the reasons are a list of what a
  later proposal must settle.
  - A tunable driver sweeps its orders through the interval between the first
    resonance and the threshold, which §2.3 excludes. In helium the third harmonic
    lies there for drivers of 151 to 175 nm and the fifth for 252 to 292 nm; in
    argon the third does for 236 to 320 nm. A linear model of that interval, with
    the widths of its lines, comes first.
  - The Keldysh parameter of helium exceeds one below $1.5\times10^{15}$ W/cm² at
    300 nm and below $7\times10^{15}$ W/cm² at 140 nm. The tunnelling rates and both
    forms of the SFA source are then outside their range, and the atoms must be
    solved.
  - The polarisability of a free electron falls to 9.4 atomic units in magnitude at
    140 nm, below that of neutral argon and near that of Ar⁺. The dispersion of the
    atoms and ions then decides the phase matching, as [3] found at 270 nm, and the
    single values of §3.7 no longer suffice.
  - The atoms themselves become cheap: the quiver radius and the number of angular
    momenta are small, and He⁺ under a driver of 140 to 300 nm is hydrogen at 560
    to 1200 nm. Helium with its ion, TDSE-driven, is the place to begin.
- **Q17 (phase 2).** The default of `split_phase_tolerance`, and how the columns
  that the remainder couples are found from the bandwidths of the densities
  without testing every pair (§4.2). And, for a bin in reach of the lines of an
  ion, whether the range of the line's width is the right admissible range, and
  how finely the family must sample it.
- **Q18 (phase 4).** Whether cohorts of ions, followed from their births with
  their own alignment and survival, are built. Without them the alignment term
  of the budget is closed by the two ends of optmat's interval alone, which is
  wide, and a second stage that depletes the ion appreciably is not covered at
  all (§4.9). The two-burst case of V33 measures what they would change.
- **Q19 (with the provider's proposals).** The numbers of the 343 nm
  qualification case of §4.12, the pulse form, the two intensities and the
  scored bins, are a proposal. They are fixed where the provider's proposal on
  the correlated helium model fixes them, and this text follows.

### 13. References

The citations were checked against verified copies (Q11); for [29] and [34] that
copy is a preprint.

1. Tate et al., *Phys. Rev. Lett.* **98**, 013901 (2007).
   doi:10.1103/physrevlett.98.013901
2. Karst et al., "Visible light drives bright extreme-ultraviolet high harmonics,"
   *Nat. Commun.* **17** (2026). doi:10.1038/s41467-026-79615-1
3. Popmintchev et al., *Science* **350**, 1225 (2015). doi:10.1126/science.aac9755
4. Gkortsas et al., *Phys. Rev. A* **84**, 013427 (2011). doi:10.1103/physreva.84.013427
5. Schötz et al., *Phys. Rev. X* **10**, 041011 (2020). doi:10.1103/physrevx.10.041011
6. Johnson et al., *Sci. Adv.* **4**, eaar3761 (2018). doi:10.1126/sciadv.aar3761
7. Azzolin et al., "Engineering high-order harmonic generation through gas confinement
   at sub-millimeter lengths," *J. Phys. Photonics* **8**, 015057 (2026).
   doi:10.1088/2515-7647/ae4080
8. Major et al., "Effect of plasma-core-induced self-guiding on phase matching of
   high-order harmonic generation in gases," *J. Opt. Soc. Am. B* **36**, 1594 (2019).
   doi:10.1364/josab.36.001594
9. Berti et al., "Ab initio calculations of laser-atom interactions revealing
   harmonics feedback during macroscopic propagation," *Phys. Rev. A* **99**, 061401
   (2019). doi:10.1103/physreva.99.061401
10. Richter et al., "Simulation of spatiotemporal light dynamics based on the
    time-dependent Schrödinger equation," *Opt. Express* (2023). doi:10.1364/oe.499406
11. Lewenstein et al., *Phys. Rev. A* **49**, 2117 (1994). doi:10.1103/physreva.49.2117
12. Priori et al., *Phys. Rev. A* **61**, 063801 (2000).
    doi:10.1103/physreva.61.063801
13. Tosa et al., *Phys. Rev. A* **79**, 043828 (2009). doi:10.1103/physreva.79.043828
14. Le et al., *J. Phys. B: At. Mol. Opt. Phys.* **49**, 053001 (2016).
    doi:10.1088/0953-4075/49/5/053001
15. Major et al., *Phys. Rev. A* **107**, 023514 (2023). doi:10.1103/physreva.107.023514
16. Schröder et al., "Open-source simulation program for extreme ultraviolet and soft
    x-ray sources based on high-harmonic generation," *Opt. Express* **33**, 48214
    (2025). doi:10.1364/oe.578336
17. L'Huillier et al., *J. Phys. B: At. Mol. Opt. Phys.* **24**, 3315 (1991).
    doi:10.1088/0953-4075/24/15/004
18. L'Huillier et al., "Calculations of high-order harmonic-generation processes in
    xenon at 1064 nm," *Phys. Rev. A* **46**, 2778 (1992). doi:10.1103/physreva.46.2778
19. Pouyez et al., arXiv:2610.35440 (2026). doi:10.48550/arxiv.2610.35440
20. Vábek et al., *Comput. Phys. Commun.* **330**, 110417 (2027).
    doi:10.1016/j.cpc.2026.110417
21. Vismarra et al., *Light Sci. Appl.* **13** (2024). doi:10.1038/s41377-024-01564-5
22. Westerberg et al., arXiv:2502.20058 (2025). doi:10.48550/arxiv.2502.20058
23. Kolesik et al., "Space-time resolved simulation of femtosecond nonlinear
    light-matter interactions using a holistic quantum atomic model," *Opt. Express*
    **20**, 16113 (2012). doi:10.1364/oe.20.016113
24. Béjot et al., "Harmonic generation and nonlinear propagation: when secondary
    radiations have primary consequences," *Phys. Rev. Lett.* **112**, 203902 (2014).
    doi:10.1103/physrevlett.112.203902
25. Birulia, Khokhlova and Strelkov, "Macroscopic effects in generation of attosecond
    XUV pulses via high-order frequency mixing in gases and plasma," *New J. Phys.*
    (2024). doi:10.1088/1367-2630/ad2130
26. Gordon and Kärtner, *Phys. Rev. Lett.* **95**, 223901 (2005).
    doi:10.1103/physrevlett.95.223901
27. Ivanov, Brabec and Burnett, "Coulomb corrections and polarization effects in
    high-intensity high-harmonic emission," *Phys. Rev. A* **54**, 742 (1996).
    doi:10.1103/physreva.54.742
28. Bhardwaj et al., "Recombination-amplitude calculations of noble gases, in both
    length and acceleration forms, beyond the strong-field approximation," *Phys. Rev.
    A* **88**, 053405 (2013). doi:10.1103/physreva.88.053405
29. Le et al., "Quantitative rescattering theory for high-order harmonic generation
    from molecules," *Phys. Rev. A* **80**, 013401 (2009).
    doi:10.1103/physreva.80.013401
30. Frolov et al., "Analytic description of the high-energy plateau in harmonic
    generation by atoms: can the harmonic power increase with increasing laser
    wavelengths?," *Phys. Rev. Lett.* **102**, 243901 (2009).
    doi:10.1103/physrevlett.102.243901
31. Gaarde et al., *J. Phys. B: At. Mol. Opt. Phys.* **41**, 132001 (2008).
    doi:10.1088/0953-4075/41/13/132001
32. Yudin and Ivanov, *Phys. Rev. A* **64**, 013409 (2001).
    doi:10.1103/physreva.64.013409
33. Tong and Lin, *J. Phys. B: At. Mol. Opt. Phys.* **38**, 2593 (2005).
    doi:10.1088/0953-4075/38/15/001
34. Smirnova and Ivanov, "Multielectron high harmonic generation: simple man on a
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
47. Minneker et al., "Critical laser intensity of phase-matched high-order harmonic
    generation in noble gases," *Photonics* (2022). doi:10.3390/photonics10010024
48. Lewenstein et al., *Phys. Rev. A* **52**, 4747 (1995). doi:10.1103/physreva.52.4747
49. Balcou et al., *Phys. Rev. A* **55**, 3204 (1997). doi:10.1103/physreva.55.3204
50. Heyl et al., *J. Phys. B: At. Mol. Opt. Phys.* **50**, 013001 (2016).
    doi:10.1088/1361-6455/50/1/013001
51. Hareli et al., "Phase matching and quasi-phase matching of high-order harmonic
    generation—a tutorial," *J. Phys. B: At. Mol. Opt. Phys.* (2020).
    doi:10.1088/1361-6455/abb937
52. Rothhardt et al., *New J. Phys.* **16**, 033022 (2014).
    doi:10.1088/1367-2630/16/3/033022
53. Christov, Murnane and Kapteyn, "Generation and propagation of attosecond x-ray
    pulses in gaseous media," *Phys. Rev. A* **57**, R2285 (1998).
    doi:10.1103/physreva.57.r2285
54. Amini et al., "Symphony on strong field approximation," *Rep. Prog. Phys.* (2019).
    doi:10.1088/1361-6633/ab2bb1
55. Tarazkar et al., *Phys. Rev. A* **94**, 012514 (2016).
    doi:10.1103/physreva.94.012514
56. Wang et al., *Eur. Phys. J. D* **75** (2021). doi:10.1140/epjd/s10053-021-00054-2
57. Hassouneh et al., *Phys. Rev. A* **98**, 043419 (2018).
    doi:10.1103/physreva.98.043419
58. Brown and van der Hart, "Influence of multiple ionization thresholds on harmonic
    generation from Ar⁺," *Phys. Rev. A* **86**, 063416 (2012).
    doi:10.1103/physreva.86.063416
59. Schultze et al., *New J. Phys.* **13**, 033001 (2011).
    doi:10.1088/1367-2630/13/3/033001
60. Augst et al., *Phys. Rev. Lett.* **63**, 2212 (1989).
    doi:10.1103/physrevlett.63.2212
61. Kjeldsen, "Photoionization cross sections of atomic ions from merged-beam
    experiments," *J. Phys. B: At. Mol. Opt. Phys.* **39**, R325 (2006).
    doi:10.1088/0953-4075/39/21/r01
62. Rohringer and Santra, "Multichannel coherence in strong-field ionization,"
    *Phys. Rev. A* **79**, 053402 (2009). doi:10.1103/physreva.79.053402
63. Brown and van der Hart, "Enhanced harmonic generation from Ar⁺ aligned with
    M=1," *Phys. Rev. A* **88**, 033419 (2013). doi:10.1103/physreva.88.033419
64. Zhang, Lan and Lu, "Empirical formula for over-barrier strong-field ionization,"
    *Phys. Rev. A* **90**, 043410 (2014). doi:10.1103/physreva.90.043410

## Part II — Implementation record

*One report per phase, appended on the SEP's branch when the phase is complete (SEP 0
§8).*

## Part III — History

- 2026-12-16: Drafted.
- 2026-12-16: Tracking issue [#1032](https://github.com/LupoLab/solprop/issues/1032).
- 2026-12-16 — GPT-6 (AI) reviewed Part I at `d635372b` for PR #1033.
- 2026-12-16: Revised after review (R1–R25 and the automated review of PR #1033).
  The run becomes three passes and the harmonic band is no longer a state of the
  driver's march; the ionisation correction of the SFA source is replaced by the
  return-time form; a claim `si` is separated from `qualified`. The answers are
  in *Response to review* below.
- 2026-12-17: Added §3.7, a survey of what is published for ions, at a maintainer's
  request. O3, O4 and P6 are graded by it; phases 4 and 9 and V40 follow; V42,
  Q16 (drivers of 140 to 300 nm) and references [55] to [61] are new. This
  revision does not answer R26–R40.
- 2026-12-18: Revised after the review of the revision (R26–R40) and ten further
  comments of the automated review of PR #1033. The delay gains a common part
  followed along the record; the uniform part of the remainder joins the
  propagator and every forced step is bounded; the return form (13) has a derived
  phase; the driver's active set no longer depends on the band; phase 10 is three
  separate measurements. The answers are in *Response to review — 2026-12-18*
  below.
- 2026-12-18: Open questions decided by a maintainer. Phase 1 starts on optmat's
  released index and is Final with O1 (Q1); the correlated helium model carries
  the first qualified result and the SAE atom stays `si` (Q6); a case with an
  order between the bands runs with a warning and is never qualified (Q9, in
  part); gas across the beam leaves this SEP for a proposal of its own, and phase
  8 is the other grids (Q10); the optmat and provider proposals are grouped, and
  the first of each is drafted before acceptance (Q12); the capillary wall absorbs
  (Q13); neither molecules nor elliptical polarisation is next (Q14); the
  iterated one-way run waits for phase 5 (Q15). §3.5 is corrected: optmat's
  harmonic-band index is public and vectorised.
- 2026-12-18: Citations checked against the library's verified copies (Q11).
  Corrected: the settings of the self-consistent calculations [9], [10], [23]; what
  [24], [27], [30] and [34] establish; the driver models of [2] and [12]; the
  regime of [8]; the option of [16]; the method and the findings of [58]; the
  minima of [28] in V12.
- 2026-12-18: Companion proposals drafted: OEP 10, 11 and 12 in optmat and REP 7 to
  11 in the provider's repository (§6.6, §6.7, Q12). Their drafting corrected this
  text in six places. The recombination amplitude is taken with the outgoing-wave
  scattering state, not the incoming-wave one, and the ratio $Q$ is formed against
  the model's plane-wave amplitude in the table's convention, since $Q$ does
  depend on the sign of the model dipole (§4.6). The provider's response does
  return the norm that has left its volume against time (§3.4, P8). The correlated
  helium model has a closed total current already; what it lacks is a record above
  the threshold and an acceleration of its own (P5). The first perturbative order
  exists at every frequency and lacks qualification, and the band's lattice needs
  a band-limited route into the provider (P7, phase 10). Hydrogen has no
  strong-field record, so He⁺ is not only a long-wavelength problem (P6). And the
  provider's argon potential is expected to put the Cooper minimum near 42 eV
  (§3.4, P3).
- 2026-12-18: The eight companion proposals were each reviewed by a fresh-context
  instance of the drafting model and revised; their Part III records the
  findings. This text is corrected where it repeated what those reviews found
  wrong or where a proposal changed what it delivers.
  - *Recombination* (§4.5, O5, V12, V36). The photoionisation amplitude has the
    same scattering phases and group delay as the recombination amplitude, not
    the opposite ones. The recommended table takes its modulus from the measured
    cross-section and asymmetry parameter with no inversion, and with the data
    in hand exists for helium only.
  - *The gas index and films* (§3.5, O1, O2, §5.4). The released index has two
    defects in the band, now stated. The oxide thickness of a filter is a
    required argument. Films come with sharp interfaces first.
  - *Ions* (§3.7, §4.9, O3, O4, phase 4). The hole of a newly made Ne⁺ or Ar⁺
    moves with the spin–orbit period [62]; the channel result is that of [63].
    The polarisability of an ion comes from its static value and two sum rules,
    not from the values at 270 nm, and Ar⁴⁺ has no model. The bound term of
    argon beside the plasma term at 343 nm is 8 %, not a fifth.
  - *The provider* (§3.4, §6.5, §6.7, Q6, phase 10). One-electron argon is low in
    scale below the Cooper minimum (P3). The correlated helium model has one
    measurement above the threshold, which depended on the atomic window, and
    its own error is bounded near 400 nm only (P5, Q6). Ar⁺ is expected to be
    refused, and a sudden start is not cured by removing the first order (P6).
    The cubic field rule is low by 0.24 at three samples a period, not by more
    than half, and the field route is a finer field lattice, not a second
    interpolant (P7).
  - References [62] and [63] are added. A cross-reference in §6.7 is corrected.
- 2026-12-19 — GPT-6 (AI) reviewed Part I at `54634ff4`, together with the eight
  companion proposals, as nineteen comments on PR #1033 (R41–R59 below).
- 2026-12-19: Three points decided by a maintainer in the threads of that review.
  400 nm stays the provider's atomic benchmark and the first propagated result to
  be called `qualified` is helium at 343 nm (Q6, §4.12). A one-electron neon or
  argon source is reported in the independent-electron convention, counted once
  by solprop, and needs separate evidence to be qualified (§4.6). The threshold
  gate on the phase of optmat's recombination tables stays, so helium has
  comparison data only until a phase passes it (O5).
- 2026-12-19: Revised after that review. The bound of a split step is a norm of
  the operator and no longer the modulus of a frozen sum, and a second bound
  limits the phase separation of the columns the remainder couples (§4.2). The
  sweep over substitutes in excluded bins is a sensitivity and closes a term only
  over a stated range (§4.2). The relative delay of every emitting node is
  controlled inside an interval (§4.4). The comb of the band is fixed before any
  trace is discarded (§4.4). The comparison of one-way plasma is made on free
  electrons per atom (§4.6). The ionic polarisability enters in SI units with no
  $\varepsilon_0$ (§4.9). The alignment of an ion carries a rate and an energy
  drain for each orientation, and the ion as made against the average is a
  sensitivity (§4.9). The export has a stated rule for the carrier and for short
  and odd slices (§4.10), and the claim reaches every existing path that returns
  an energy (§5.4). The first example names an available recombination setting
  (§5.1). P1, P3, P5 and P7 name what the 343 nm case, the shared construction
  and the subtraction of (15) need; V12, V42 and nine other cases are reworked;
  V43 and Q17 to Q19 are new. The stated range of the provider's qualification
  in §6.5 is corrected to begin at 343 nm. The answers are in *Response to
  review — 2026-12-19* below.
- 2026-12-19: The companion proposals were revised against the same review, and
  four of their results change statements here. OEP 11 compared the
  barrier-suppression constant of [33] for Ar⁺ with the one-electron static
  rates of [64] and found it contradicted below the barrier, so §3.5, §3.7 and
  O3 no longer give that constant as the rate model of Ar⁺; [64] is added.
  OEP 12 found that the phase calculated for helium fails its gate on the
  threshold phase, so no gas has a recommended table after its second phase
  (O5). OEP 10 found a third defect of the released index for helium, at the
  threshold (§3.5, O1). The provider's proposals name the 343 nm qualification
  case and what each must deliver for it (§4.12).
- 2026-12-19: Checked against SEP 56 and SEP 60, which are in progress and which
  the draft had not taken into account; the maintainer asked for the check. No
  review point is answered by it. SEP 60 was not named anywhere: it is now
  required for the phases that use the TDSE response, the driver's source of a
  windowed TDSE-driven run carries its term (§4.8), the term is stated to be no
  part of the harmonic source (§4.3), and a windowed run without it is not
  `qualified` unless a longer window gives the same band (§4.12, a condition
  proposed by the drafting agent). The statement of §3.4 that the provider
  returns no norm inside its box was out of date; the escaped norm of SEP 60's
  record is the one the comparison of §4.6 reads. From SEP 56: the drive band
  decides what field the atoms see (§4.1, §4.8); the complement policy is named
  for the active set (§4.8); and the band rule, with the model's line at
  11.94 eV, sets the reach of the driver band for argon TDCIS, which lowers the
  last order the atom sees in three of the four argon rows of §4.1 and takes
  argon at 343 nm out of the clean cases for that response (§4.1, §4.12, Q9).
  One slip of the draft was found on the way: the list of orders within 1 eV of
  the first resonance left out the third harmonic of 343 nm and the ninth of
  1030 nm in argon, which lie at the energy of the seventh of 800 nm. §3.6, §5.6
  and §9 record the shared modules, the order of the descriptor versions (6, 7,
  then this SEP's) and that phases 5 to 7, 9 and 10 start after both proposals'
  pull requests are merged.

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

### Response to review — 2026-12-16

By the drafting agent (Claude Fable 5.2), to R1–R25 above and to the eleven comments
of the automated review of pull request #1033, which are listed at the end. Part I
was revised in the same commit; section numbers below are those of the revised
text.

**What was checked before answering.** Every numerical example of the reviews was
recomputed independently: the sign test of R1, $-J_0(\pi)$ of R2, the exchange of
R4 and its drift under unequal admittances (R19), the folded line of R10, 0.4711
of R16 and its Gaussian integral, the sideband ratio of R18, $4/\Delta k^2$ of
R20, the rate ratios $1.0\times10^9$ and $1.4\times10^{24}$ of R21 with optmat
0.10.0, and the integral and trapezoidal errors of R22. All reproduce. The
statements about the code were checked in the tree at `0c901bbf`: the multistep
scheme evaluates the source on the predicted field only; the TDSE result carries no
population against time; the cubic response takes the stage density with no
population; the response lattice is the run's refined fine grid; planes are measured
with the axial admittance; SEP 26 is written in the internal convention with the
analytic gate derivative. All hold. One recommendation did not survive its own
example (R1, the current-only path) and is answered there.

**Two changes of design** answer several points at once.

- *The harmonic band is no longer a state of the driver's march.* A run is three
  passes: the driver, with its field recorded; the sources; the harmonic march
  (§4.4, §6.1). Nothing flows back to the driver, so nothing was gained by
  advancing the band inside its steps, and R2, R3, R5, R11 and R24 each found a
  cost of doing so.
- *The ionisation correction applied at each real time of birth is withdrawn*
  (R12, R21) and replaced by the published return-time form (13), as an
  experimental setting.

The provider's needs are renumbered P1 to P8, so that "R" means a review point
throughout.

**R1. Taken; the recommended current-only path is not prescribed.** The expansion
under (4) had the internal sign; it is corrected and written out (§4.3). On the
current-only path the review asks for the analytic gate derivative in place of a
spectral derivative. For a gate that is a trigonometric polynomial the two are the
same numbers on the lattice, and for the automated review's example
($j=3t^2-2t^3$, $g=\sin^2\pi t$, 256 samples) both give the twentieth bin eight
times its value: relative error 8.99 in each, falling as the inverse square of the
number of samples. With a flat-top gate whose ramps are once differentiable the
spectral derivative was the more accurate of the two in the same test (0.08
against 2.2 at 256 samples), because the gate-derivative form is a difference of
two larger terms. The cause is the folding of a sampled current that is not
periodic, and the remedy is a gate of stated smoothness and a measured error.
§4.3 now requires both, asks the provider for the acceleration (P1), and leaves
the choice of discretisation to V24, which holds the three currents of the review
to one answer. The leakage of a linear atom is measured there too, and $j_1$ is
subtracted in the harmonic band where the provider returns it.

**R2. Taken.** §4.4, *Distance*, is rewritten. Atoms are evaluated at source
planes; delays are taken from the driver's record at every accepted step, node by
node, before the transform, so two rings keep their relative phase; the column
density is exact from the profile and intervals are split at its breaks. Four
controls are independent: the atomic factor by bisection against atoms the
interpolant did not use, the phase by its departure from a straight line at
$\omega_b$, the amplitude, and the splitting. Every tolerance is relative to
$\int|\tilde S_J|dz$, so a dark output is integrated to the same absolute accuracy
and marked. The driver's own phase error times the harmonic order is a budget
term. The review's example and its variants are V25. One limit is stated and not
removed: structure of the delay inside a driver step is resolved only as far as
the driver resolves its own phase.

**R3. Taken.** The field-dependent terms are not in the interpolated source. The
step is a symmetric splitting between the background propagator with the atomic
source and the exponential of the remainder, applied by a Taylor series on bounded
sub-steps (§4.2). Both factors are exponentials, so the cancellation of the review
is stable at any size, and a real remainder conserves the flux. The time lattice,
padding and projection of the population product are specified. V2 is restated for
the propagator and gains the emitting sheet; V26 has the cancellation, the phase
modulation and the comparison in time.

**R4. Taken.** (12) is replaced by the balance in the axial-flux metric with the
work of the actual medium current, which is exact for each frequency whatever the
medium couples (§4.11). The map is described as the work done on the field, with
the transport between radii stated. `gain` becomes `work`. The mismatch is read
from the phase of the source and the free wave number, not from the field, with
the review's $\Delta k/2$ noted and the zeros masked; V28 tests it. What is
retained: totals by frequency always, the map over radius on request.

**R5. Taken.** No joint acceptance exists any more. In the shared construction the
recorded current keeps the identity of the predictor waveform, as recommended, and
the source of the accepted plane takes the delay and sign of the accepted field
through (5), which removes the part of the predictor's error that a harmonic
amplifies. Replay, an evaluation on the accepted field in the source pass, is the
reference, and a shared run replays its check planes; the difference is a budget
term (§4.8, V37). Rejected trials hand out nothing, start-up evaluations are
labelled, replay calls have their own heading in the ledger, and source planes are
results that are complete or absent, so a restart carries no pending quadrature
(§5.6, V30).

**R6. Taken.** The owner of the populations is named for each mode. Rate-based
driver and one-way TDSE: the rate equations, which are the populations of the
driver that was propagated; the comparison with the atoms is at the end of the
window with a floor (§4.6). TDSE-driven: the provider's norm inside a stated
radius with its sensitivity, a new requirement (P8), or until then the rate shape
scaled to the atom's final yield, with the band recomputed with stationary
populations as the measure (§4.8). `"auto"` is decided for the whole run before
the band is integrated. V20's balance is against the work integral of the atoms,
not the ionised fraction. The ion born during the pulse is answered in phase 9:
several times of birth.

**R7. Taken.** Five claims replace four: `si` is separated from `qualified`, with
a decision table (§4.12). The dressed-response term is identified as first order
in the harmonic field and unbounded by anything a run computes (§4.1); the
conversion efficiency is removed as a bound; the measured local field ratio bounds
the higher orders only. No result is `qualified` before the single-atom
measurement V41, and phases 5 to 7 are stated to deliver `si`. A scaled driver
leaves a result `si`. The claim is carried by planes and files; readers consult it;
relative values keep one normalisation across a scan; the example no longer
returns joules for an SFA run (§5.1, §5.4, V31).

**R8. Taken.** The medium terms carry the obliquity factor that (1) gives them,
the quadratic error is stated against the exact one-way wave number of a uniform
medium, and columns beyond a stated angle are refused (§4.2). Energies and photon
numbers use the axial flux of conventions §4, with the paraxial fluence kept for
maps only (§4.10). The band is exported as a field plane on an envelope grid whose
bins are the band's; whether transport takes such a plane as it stands is Q2. V1
uses a non-paraxial reference, V32 is the export test, and line-grid results are
per unit length.

**R9. Taken.** The claim that the low orders lie in the driver band was wrong for
the priority case and is replaced by a table of where each order falls for helium,
neon and argon at four wavelengths (§4.1). An order between the bands is named by
the run and keeps a result from being qualified. The override of the lower limit is
removed, so §2.3 and §5.2 agree. Species have excluded intervals, ions and buffers
included, checked bin by bin and masked; the statement that ionised helium is
transparent is corrected. 343 nm joins the provider's qualification (P1). The
default margin of the driver band below the resonance is Q9.

**R10. Taken.** The spectral-tail and phase-step monitors are no longer bounds.
Check atoms on a lattice of half the spacing and at radii between the nodes
measure the error of the complex source in the band; the lattice is chosen plane by
plane from the local field and every emitter; the delay is defined by correlation
of the waveform, with a sign for a node of the beam, and (5) includes the reversal
(§4.4). V29 holds the review's cases and requires that the old monitors miss them;
V7 separates the symmetry from the sliding pulse.

**R11. Taken.** A record holds the driver's field, not chosen samples, so a later
pass can evaluate it at any radius and between steps; what it holds, and when
`generate` must refuse, is §5.3. The writers belong to the driver layer and the
readers to processing. Order is restored by index before any phase is tracked.
V30 has the comparison, the sparse file and the batches out of order.

**R12. Taken.** The independent test asked for is V35: with the depletion fixed,
doubling the rate multiplies the dipole by $\sqrt2$; with the model's own static
rate the return form meets the stationary-phase limit of the integral; and
hydrogen in the pulse of [26] is held to the factor of two that paper reports. V10
is now the depletion alone. Q5 moves to phase 5 with a stated rule, and the form
is experimental until then, as recommended.

**R13. Taken.** The factor is the ratio of recombination amplitudes in one stated
convention, with conjugation, normalisation, direction and the Coulomb phase fixed
(§4.5). O5 asks optmat for partial-wave dipoles and phases, checked against
asymmetry parameters, since a cross-section does not fix the amplitude for neon
and argon. The threshold bin is excluded by a margin and no taper is used. The
anchor ratio is formed by bands with a coherence and a mask, interpolated in
position, and applied only after a held-out test (§4.7). A requested table that is
missing is refused. V36.

**R14. Taken.** Depletion of the cubic response, and the linear polarisation of
the missing bound electrons, are one explicit policy, off by default, so a
one-stage run is today's bit for bit. `charge_states` may not exceed `stages`. V33
has the analytic two-stage case, the zero-second-rate limit and the regression
(§4.9).

**R15. Taken.** The active set is the union of a driver criterion and a harmonic
one; emitters are a set found from the field, closed by a computed node, so an
annulus is covered; a capillary interpolates in the field scale with check atoms,
and rows added for the band take no part in the driver's quadrature (§4.4, §4.8).
V38 and V23, the latter with a field that reaches the wall. The wall itself stays
Q13, now with the note that an absorber is a lower bound.

**R16. Taken.** (14) is written out, the two conditions are called a rule of
thumb with the value at their limit, the pressure tool returns no number at or
above critical ionisation, V4 uses the transverse integral and V1 a non-paraxial
reference.

**R17. Taken.** The filter tool moves to phase 2; the recurring cases are named;
phases 8 to 10 have V39 to V41; phase 10 says what is switched off to avoid
counting the populations twice and which observable decides. The reference without
the provider is stated (§7.3). The cost of one attempted step is the first
deliverable of phase 7, and §6.4 has the memory and what is streamed. Phases are
qualified separately and merged together, as SEP 0 has it, and §6.8 counts the
docstrings.

**R18. Taken.** Free electrons use the current law: the density multiplies the
field and the factor is that of the bin written to (§4.2). V26 has both sidebands.

**R19. Taken.** With the obliquity factor the lossless grating conserves the
total flux; V27 tests it and requires failure without the factor.

**R20. Taken.** The work is accumulated inside each interval from the closed
forms, at nodes that resolve the rotation, and V5 compares it with the flux
without using the energies at the ends (§4.11, V27).

**R21. Taken; the construction is withdrawn.** The ratio is unbounded as the
review shows, and the reason is that the tunnelling exponent of (7) comes from the
oscillating integral and not from its integrand at a real time. In [26] the rate
is applied at the classical time of birth inside a sum over returns (its Eqs. (8),
(11) and (12)), and [14] §2.5 speaks of rescaling the SFA's rates as a whole; a
factor on each real sample is neither. (13) is the form of [26]. Its birth factor
$\sqrt w/|\mathcal E|$ falls with the field for the rate pair of the review
($9.6\times10^{-5}$ at the peak field of $10^{15}$ W/cm², $1.6\times10^{-10}$ at
$10^{10}$ V/m, in SI), and V35 tests a zero on and between samples.

**R22. Taken.** The first panels use a product rule for $\tau^{1/2}$; V34 is the
review's integrand, whose value and errors were reproduced, and the constant added
to $A$; V8 keeps the stationary-phase error separate.

**R23. Taken.** There is one lattice, the run's refined fine grid; a band needs a
refinement that clears the guard, checked at translation; both bands are cut from
one transform and nothing is decimated (§4.8). The plans stay with the driver
(§6.2). The provider is asked for a returned lattice free of folded content (P1).
V37 has the two refinements and the line.

**R24. Taken.** Every anchor is computed before the band is integrated (§4.7),
which the passes make the rule. V30 includes the interrupted source pass. Whether
the factor is applied at all remains Q7.

**R25. Taken.** §7.3 states the plane of each comparison and keeps the
experimental uncertainty apart from the calculation's budget. The 21 % and the
division of the counts by the beamline were confirmed in the library's copy of
[2].

**The automated review of pull request #1033** made eleven comments, each on a
matter above: the edge-term sign (R1), the angular factor of the medium (R8), mode
coupling in the balance (R4), the phase between planes (R2), the periodic
derivative (R1), the legacy cubic response (R14), the conversion-efficiency bound
(R7), the recombination factor at the threshold (R13), the free-electron response
(R18), the axial flux at the detector (R8), and sampling against the local cut-off
(R10). Each is answered on the pull request with a pointer to the section revised.

**Not changed.** Q11 and Q12 remain open before acceptance. The citations marked †
have not been re-read against verified copies in this revision, apart from [2],
which was read in the library's verified copy for R25. [14] and [26], on which the
revised §4.5 relies, were read there as well.

### AI review of the revision — 2026-12-16 — GPT-6

I reviewed Part I at `50a078a4` and the responses to R1–R25. Replaying the
accepted field gives a useful check on the shared atomic calculation. I
would keep the SEP in Draft until R26–R29, Q11 and Q12 are resolved.
The other points name the phases or tests they affect. I checked the
solprop contracts, the provider's current quadrature and selected passages of
[2], [7] and [26]. The numerical checks below use prescribed inputs. They do
not establish atomic accuracy or close Q11.

#### R26. Which delay carries the common phase along the target?

**Blocking · §§4.4, 4.8, 4.11, V25, V37.** The correlation reference is the
axis of the same plane. On axis a waveform correlates with itself at zero
delay, so $\tau_0(z)$ in (6) is identically zero. A timing shift common to the
beam remains entirely in $B$. The same problem arises when the predictor and
corrector differ by a common delay. Their radial delays agree, so the shared
construction applies no correction.

Take a constant transverse profile translated by $\delta(z)$ in retarded time,
with $\omega\delta(z)=2\pi z/h$ at a chosen harmonic and $\Lambda=0$ there.
On driver samples spaced by $h$ every source phasor is one, the relative
delays vanish even at the midpoints, and the exact integral over each step is
zero. The driver phase changes by only $2\pi/q$ per step.

Please track a common delay against a reference shared across planes and
trials, plus the relative radial delay. How is the reference continued when
the axis is dark? Test the ramp and a common predictor shift. For a broadband
pulse a sign and a half-cycle shift are inequivalent, so also cross the
quarter-period limit in §4.4 and check continuity at noninteger orders.

#### R27. What is held constant in (6) for a gas gradient?

**Blocking · §§4.2, 4.4, V2, V3, V25.** An exact column at the end of the
interval determines its homogeneous propagator. The source integral in (6)
needs a constant $\lambda$ throughout. For a linear ramp of absorption, take
$\Lambda(s)=-(s/h)^2$, $C=1$ and zero delay. Direct quadrature gives

$$
h\int_0^1 e^{u^2-1}\,du=0.53807951\,h.
$$

Using the secant of the exact exponent in (6) gives
$(1-e^{-1})h=0.63212056\,h$. The phase error is zero.

Please specify the approximation to the **complex** exponent inside each
subinterval, including the integral of the frame slowness. If using secants,
control both optical depth and phase in dimensionless units and test
convergence on this ramp. A tolerance in radians and a relative tolerance on
the field need different scales. Which check covers the curvature of
$\int\beta_1\,dz$?

#### R28. Test cancellation with emission present

**Blocking · §§4.2, 4.4, V5, V26.** Set $\Lambda(s)=-as$, $M=a>0$,
$S_J=1$ and $E_x(0)=0$. This describes exact cancellation of background
absorption in an emitting region. The exact result is $h$. The proposed
symmetric step gives

$$
e^{ah/2}h\varphi_1(-ah)=h\,\frac{2\sinh(ah/2)}{ah}.
$$

At $ah=10$ I get $14.84064\,h$. With no emission V26 passes for precisely
the same coefficients. Subdividing only the application of each exponential
leaves this error unchanged. Large positive intermediate exponents can also
overflow before the cancellation.

Please combine the commuting cancellation with the source propagator where
possible, or limit and refine the **whole forced step** using the sizes of the
split terms. Test several optical depths with a source, including a nonzero
seed, and verify the work integral for the same split. How is a large local
error caught between check intervals?

#### R29. Can the phase 10 comparison isolate the physics it is meant to test?

**Blocking · §§4.1–4.2, 4.12, 6.1, 7.4, 11, V41.** The three passes use a
finished driver. A comparison on that fixed driver can measure the effect of
a probe on the harmonic source. It cannot measure the change of the driver
caused by that probe. Neither of the two bands contains an order in the gap,
so driving the atom with both still omits that order. Which calculation could
then qualify its omission, for example H5 of 343 nm in neon?

Please separate those comparisons. Specify whether phase 10 repropagates the
driver, how the probe used for a missing order is obtained, and which terms
remain open without a model for its propagation. Write the current subtraction
explicitly. The provider's total current already includes the response of
escaped electrons to the applied field. Switching off only the neutral
remainder appears to retain the explicit $N_eE_x$ drive as well. A manufactured
atom with a known free-electron response should give that plasma phase exactly
once. Finally, a local field ratio alone cannot bound a nonlinear response
coefficient. Vary the probe amplitude and sign to separate linear and higher
orders and propagate their effect to the reported observable.

#### R30. Can an excluded frequency affect a reported one?

**High · §§4.2, 4.12, 7.4, V26, phases 2 and 4.** The mask acts on the
readers. With a changing population, a field at an excluded bin $\Omega$
produces a term proportional to
$\tilde N_b(\nu)a_b(\Omega)\tilde E_x(\Omega)$ at an admitted bin
$\Omega+\nu$. Changing the substitute index inside the mask therefore
changes an unmasked answer at first order. Even with zero initial field in
the excluded bin, two successive couplings can return amplitude to the band
of interest. Projection at the outer edges has a similar issue.

What limits this error before a bin is called qualified? Please vary the
substitute response, mask width and simulated bandwidth in a sideband test
and compare the retained complex field. Where the influence cannot be
bounded, carry that uncertainty to the affected bins and integrated readers.

#### R31. Does the time window resolve interference between distant emitters?

**High · §§4.4, 4.10, 7.4, V32, phase 2.** Halving the atomic spacing at
fixed $T$ leaves the frequency spacing unchanged. Two identical contributions
arriving $T$ apart have multiplier $1+e^{i\omega T}=2$ at every stored bin.
For a flat single-source spectrum over a whole number of fringes, the
sampled energy is four times the single-source energy. The integrated answer
is twice that energy. I get factors four and two on the $T$ and $2T$ combs
respectively. All the atomic refinements at fixed $T$ agree.

Please check the spread of retarded arrival times, including propagation
from each emitting plane, angular delay and dispersion. Give the band a
longer window or refuse an unresolved record. Test two emitting sheets with
a known delay and repeat with a changing absorber, where a wrapped pulse
can meet the wrong population.

#### R32. How many panels get the endpoint rule in (7)?

**High · §4.5, V34, phase 3.** A fixed number of corrected panels still
leaves a leading error of order $h^{3/2}$. For example, the trapezoid error
on $[4h,5h]$ for $\sqrt{\tau}$ scales as $h^{3/2}$ and the neighbouring
errors have the same sign. I integrated the first four panels of V34 to
numerical precision after $\tau=u^2$ and used trapezoids on the rest.

| Panels | Absolute error |
|---|---|
| 64 | $3.0861\times10^{-5}$ |
| 128 | $1.1029\times10^{-5}$ |
| 256 | $3.8574\times10^{-6}$ |

The orders are 1.48 and 1.52. Please specify a corrected interval of fixed
physical extent, a product rule throughout, or an endpoint correction derived
for the whole sum. Check the observed order on V34 before using the lattice
comparison to estimate the error of (7).

#### R33. Fix the complex return amplitude before comparing yields

**High · §§4.3, 4.5, V35, Q5, phases 3 and 5.** On the principal branch
the spreading factor in (13) has phase $-3\pi/4$. In [26], Eq. (8) has
$-\pi/4$ before the recombination matrix element and birth amplitude, and
the return velocity uses the opposite ordering of the two vector potentials.
Please show the conversion, including the phase of the 1s matrix element,
the sign of the charge and the branch of the power. What independent complex
reference fixes the phase? Comparing plateau yields cannot do so.

For `recombination="acceleration"`, [26], Eqs. (10)–(12) insert a force
matrix element in the return sum. Please specify whether that is evaluated
at each $k_{r,n}$ or via a spectral ratio at $k_\omega$, and how an
acceleration becomes the current of (4). These operations need not agree for
a finite pulse. Test a complex spectrum against the explicitly evaluated
force sum. Which rate and window reproduce [26] before switching to optmat's
rate and the short-path window?

#### R34. Resolve the provider's current integration as well as Nyquist

**High · §§3.4, 4.3–4.4, 6.7 (P1), V13, V24, V37.** The SAE plasma
quadrature in the provider's `plasma.hpp` integrates acceleration on each
interior interval using weights $(-1,13,13,-1)\delta t/24$. For a complex
tone with $x=\omega\delta t$, dividing that increment by the exact integral
over the interval gives

$$
R(x)=\frac{x[13\cos(x/2)-\cos(3x/2)]}{24\sin(x/2)}.
$$

I checked the stencil directly. At the limiting guard of 1.5 (three samples
per period) $R=0.75575$, and at six samples it is 0.98247. This error exists
with no folded content and away from either gate edge. It matters if the
returned current is integrated on that lattice. Which lattice and observable
does P1 qualify?

Please put a tone near the upper edge through the actual current construction
and compare with the total acceleration including escaped electrons. Keep
this separate from the gate test. Also reconcile the cost example in §6.4
with the guard. In 100 fs, 10,000 samples give a Nyquist energy of 206.8 eV,
below the 225 eV required for 150 eV even before a larger local cut-off.

#### R35. Check signed work over successive intervals

**High · §§4.2, 4.11, V26–V27, phase 2.** With the zero-seed slab of R20,
$|E(z)|^2=4\sin^2(\Delta k z/2)/\Delta k^2$. On consecutive intervals
of length $\pi/|\Delta k|$ starting at zero the work is alternately
$+4/\Delta k^2$ and $-4/\Delta k^2$. Two intervals give zero. Please test
both signs in one march. A positive increment on every interval would reward
an implementation that loses the accumulated field's phase.

Also limit the zero-work test to a stationary lossless medium. For two
on-axis frequencies $\omega_1,\omega_2$ coupled by a real population
modulation and a real constant $a_b$, (2) gives
$E'_1=i b\omega_1 E_2$, $E'_2=i b\omega_2 E_1$ for the coupling, with
$b$ real. At $E=(1,i)$ the sum of squared amplitudes changes at rate
$2b(\omega_2-\omega_1)$. V26 should check this exchange against (12).

#### R36. Which drivers can supply the promised record?

**High · §§4.4, 5.3, 5.6, 6.2, V30, phase 2.** The phase control needs a
field between accepted steps. `stepper.tableau.continuous_extension` returns
`None` for TSIT5, and `StepperSettings._check_low_storage` explicitly has
neither dense output nor an error estimate for the low-storage march. A
record of its endpoints cannot generally supply the midpoint or the driver's
accumulated phase error. A transverse phase plane also has two sides.

Please give an admission rule per stepper and route. Which cases need extra
recorded stages, a new propagation on a finer schedule, or refusal at setup?
Include one such case in V30, together with a supported dense record. How
does the wider-band replay of §5.3 specify the new band when `generate` has
no band argument?

#### R37. Can asking for a different harmonic band change the driver?

**High · §§4.8, 5.3, 6.1, V20, V37–V38, phase 7.** The active set is the union
of the driver's nodes and the harmonic emitters. At a node needed only by the
harmonics, does the driver still use the cubic closure? If it takes the full
current there, changing the requested band changes the driver's right-hand
side. The final emitter set is itself refined in the second pass.

Please distinguish the rows evaluated from those used for the driver. Keep
the driver decision independent of later emitter tests and replay missing
rows as needed. Compare the driver, step sequence and call accounting with
two disjoint bands on the same driver lattice, then generate each band from
one common record. Include a node needed only by one band.

#### R38. What qualifies the population comparison near zero?

**High · §§4.6, 4.8, 4.12, V21, phases 5–7.** A node with rate fraction
$10^{-7}$ and TDSE fraction $10^{-2}$ is omitted by the requirement that
both exceed $10^{-6}$. What happens if no node survives? The scaled rate
history also needs a policy for a zero final rate yield and nonzero atomic
yield. A stationary rerun measures the effect of removing the time dependence.
Two differently timed histories with the same endpoint can still change
transmission during emission.

Please compare absolute differences where a ratio is ill-conditioned, flag
one-sided failures and missing comparisons, and test two onset times with
identical final yields. Which cases must remain `si`? Reconcile the definition
of `si` as having no fitted scale with the explicit admission of a scaled
driver in §4.12.

#### R39. Which validation data are independent measurements?

**Medium · §§3.2, 7.3, V18–V19, Q11.** In Fig. 3 of [7] the neon yield
against length is simulated out to 2.7 mm. The experiment used a 0.9 mm
target. Please put that curve under V18 and name the measured quantity
used for V19. In [2] the reported pump is 516 nm, the Methods reduce the
density inferred from backing pressure by a factor of 4.4, and Fig. 1
normalises the simulated spectrum to the measured HH37. Please record the
density assumption and its sensitivity, and compare the unscaled prediction
with the measured flux separately from the normalised spectral shape.

#### R40. Is an absorbing wall a lower bound for a coherent signal?

**Medium · §7.3, V23, Q13, phase 6.** At a detector, a direct amplitude of
one and a reflected amplitude of $-1/2$ give intensity $1/4$. Removing the
reflection gives one. A reflected wave can also interfere with emission
further down the bore. Which integral, if any, has the claimed lower bound?
Please distinguish the loss of incident flux at the wall from uncertainty
in collected flux, and vary the reflection phase in a case where the direct
and reflected fields overlap.

### Response to review — 2026-12-18

By the drafting agent (Claude Fable 5.2), to R26–R40 above and to ten further
comments of the automated review of pull request #1033, listed at the end. Part I
was revised in the same commit; section numbers are those of the revised text.

**What was checked before answering.** Every numerical example was recomputed
independently and reproduces: the secant value $0.63212\,h$ against
$0.53808\,h$ (R27); $2\sinh(5)/10=14.84$ (R28); the factor four against two for
sheets a window apart (R31); the errors $3.09\times10^{-5}$, $1.10\times10^{-5}$
and $3.86\times10^{-6}$ and the orders 1.48 and 1.52 for four corrected panels
(R32); the response 0.7557 and 0.9825 of the four-point rule and the Nyquist
frequency of 206.8 eV (R34); the alternating work and the exchange rate
$2b(\omega_2-\omega_1)$ (R35); and the 23 % of the automated review's column of
gas. The statements about the code were checked in solprop's tree at `d6a4e8c1`
(a continuous extension exists for the Dormand–Prince pair alone; the
low-storage march replays a schedule and refuses interpolated planes) and in the
provider's (its currents are the piecewise-cubic integrals of its accelerations
on the history lattice). The statements about [2], [7], [11] and [26] were read
in the library's verified copies; one could not be confirmed and is named under
R39.

**R26. Taken.** The review is right, and the fault was in the definition: a delay
measured against the axis of the same plane is zero on the axis, so the rotation
that is the phase matching sat in $B$. §4.4 now defines the delay on one chain:
a reference waveform for each position, with a rule for a dark axis; a common
delay $\tau_c(z)$ accumulated from one position to the next, in increments kept
below an eighth of a period by evaluating the record between steps; and a
relative delay and sign against the reference of the same position. (6) is
written with $\tau_c$, and for the review's ramp it gives the exact zero. The
trial fields of the shared construction are placed on the same chain, so a shift
common to the predicted beam is a delay (§4.8). No sign is taken in the common
part, and the relative part chooses between a reversal and a half-period shift
by the correlation, which differ for a short pulse. V25 has the ramp, a delay
that passes a quarter of a period between samples, the reversed and the delayed
few-cycle pulse, a frequency between two orders and a dark reference node, and
must fail with the old definition; V37 has the predictor shifted as a whole.

**R27. Taken.** §4.4 states the approximation: the complex exponent
$\Psi=\Lambda-i\omega\tau_c$ is replaced by the straight line through its exact
values at the ends of each interval, and $\lambda$ of (6) is that slope. The
control is on the modulus of the departure of $\Psi$ from the line, radians and
nepers alike, so the review's absorber is divided as a phase would be: 4, 8 and
16 parts give 1.0 %, 0.26 % and 0.065 %. The integral of the frame's slowness is
one of the four named parts of $\Psi$ and is covered by the same control. V3 has
the ramp.

**R28. Taken, both ways the review offers.** The part of the remainder that is
uniform, the weighted average of the populations and of the electron density
over radius and time, commutes with the propagator and is moved into $\Lambda$,
interval by interval (§4.2). The review's example is then exact at any optical
depth. What remains is bounded on every interval, $\lVert M\rVert h\le$
`split_tolerance`, by dividing the whole forced step, source integral included;
the norm is known before the step, so no interval relies on a check made on
another. $e^{-\Lambda(s)}$ is never formed. The claim that the splitting was
stable at any size of the two terms is withdrawn. V26 has the cancellation over
the whole beam and over half of it, at three optical depths, with a source and
with a seed, and closes the work integral.

**R29. Taken.** Phase 10 is three measurements kept apart (§11, §4.1): single
atoms with a probe at two amplitudes and both signs, which separates the linear
from the second order; the band at a fixed driver; and the driver, first by an
estimate that needs no propagation and, where that exceeds the tolerance,
propagated again with the band of the pass before acting on its atoms. The
current of the feedback mode is written out as (15), and each response is
assigned once: the terms of (2) in $\Delta N_0$ and in $N_e$ are both off,
because the atom's current holds the freed electrons, those outside the
provider's volume included. A manufactured atom tests that the plasma phase
appears once (V41). For an order between the bands the answer is that no probe
field can be obtained: nothing in this SEP computes it. Phase 10 measures a
sensitivity and the term stays open; §4.12 and §7.4 no longer say that phase 10
closes it, and such a case cannot be `qualified` under this SEP.

**R30. Taken.** §4.2 states the transfer, $\tilde N_b(\nu)\,a_b(\Omega)\,\tilde
E_x(\Omega)$ at $\Omega+\nu$. The band is integrated with a family of
substitutes in the excluded bins, from no response to absorbers and dispersers
raised until the result stops changing, and the spread is carried to each
admitted bin; a bin above the tolerance is marked as coupled to excluded data
and treated as excluded, in the readers and in §4.12. This is a measured
sensitivity with an argument for why it saturates, not a proof of a bound, and
the text says so. V26 has the sideband test with the substitute, the mask and
the bandwidth varied.

**R31. Taken.** §4.4 computes the spread of arrival times from $\Lambda$ over
planes, columns and bins, adds the duration of the emission, and compares it
with the window. Beyond `window_fill` the band is held on a comb $m$ times
finer, which is exact for the gated currents and costs only the march; beyond
`max_window_factor` it is refused. V32 has the two sheets, with a constant and
with a changing absorber.

**R32. Taken.** Of the three remedies the product rule on every panel was
chosen, after measuring them on the integrand of V34: a corrected interval of
fixed extent and the substitution $\tau=u^2$ both give second order with errors
near $2\times10^{-5}$, $5\times10^{-6}$ and $1.2\times10^{-6}$, and the product
rule throughout gives $6.0\times10^{-6}$, $1.5\times10^{-6}$ and
$3.7\times10^{-7}$ at the cost of the trapezoidal rule (§4.5). V34 asserts the
observed order and that the fixed-panel rule fails.

**R33. Taken; (13) was wrong by a quarter turn.** As printed, with $d^*$ and the
principal branch, (13) differed from the integral (7) by a factor $\mp i$, the
sign depending on the phase convention of the plane wave. (13) is now written
with the real function $\hat d$, for which no convention enters, and §4.5 gives
the derivation: the integral over the time of birth is $\mp i$ times a real
function, whose product with $d^*$ is real. With the convention of [11] for the
dipole the result is Eq. (8) of [26] with its $e^{-i\pi/4}$; the opposite
ordering of the return velocity there is the opposite sign of its field. The
independent complex reference asked for exists: with the integral over the time
of birth done by quadrature, the sum over returns and (7) agree within 14 % and
0.45 rad at a Keldysh parameter of 0.7 and within 3 % and 0.2 rad at 0.4, and
V35 repeats this. `recombination="acceleration"` is now specified: the force
element $\hat a$ of the model potential, in closed form, at each return momentum,
in (7) and in (13), giving the acceleration that (4) takes directly. The spectral
ratio is not used; the two differ by 5 to 18 % in the test pulses. V35 names the
field, the frequency, the pulse, the rate and the returns that reproduce [26],
and adds an independent sum over classical returns for the acceleration form.
The library flags a disagreement between its readings of the pages of [26] that
carry Eqs. (4) to (12), so the signs there were not relied on: the phase rests
on the derivation from (7) and its numerical check.

**R34. Taken.** P1 asks for the total acceleration on the returned lattice and
no longer for "the acceleration or the current": the provider's current is its
acceleration passed through the four-point rule, and at the upper edge of the
band, three samples a period at the default guard, that rule returns 0.756.
§4.3 gives the response and says what follows; a current is admitted only with
the response of its quadrature stated and the guard raised, twelve samples a
period for $10^{-3}$. V13 has the tone near the upper edge through both
observables. The example of §6.4 is corrected to $1.1\times10^4$ samples.

**R35. Taken.** §4.11 gives the energy $4\sin^2(\Delta kz/2)/\Delta k^2$ and the
alternating increments; V27 marches four intervals in one run and must fail for
a work summed without its sign. The statement that a real remainder conserves
the flux is limited to a stationary one (§4.2), §4.11 has the review's exchange,
and V26 checks it against (12).

**R36. Taken, by refusal.** §5.3 has the table: `Multistep()` and the
Dormand–Prince pair are admitted, and any other pair and the low-storage march
are refused with `harmonics`, as interpolated planes are refused for them today.
Recorded stages and a finer schedule were considered and not taken: the first is
a continuous extension by another name and belongs to the stepper, and the
second cannot show what a delay did between planes. The record holds both sides
of a phase plane and no interval or interpolation crosses one. `generate` gains
`band=`. V30 has the three cases.

**R37. Taken.** The union is given up. The active set is the driver's, decided
from the driver's field alone; an emitter outside it is a spectator, whose row
is evaluated and whose current goes to the band only, while the driver's source
there stays the cubic term (§4.8, §6.2). The driver, its steps and its ledger of
calls and active rows are the same for any band and for none, which V20 tests
bit for bit with two disjoint bands; V38 has the node that the band alone needs,
and missed spectators are replayed.

**R38. Taken.** The comparison is the largest difference of ionised fractions on
a plane over the largest fraction on it, so a one-sided disagreement counts in
full; the ratio is still reported where it is defined, with the count of
one-sided nodes; a plane with nothing above the floor is reported as not tested
(§4.6). The scaled history of a TDSE-driven run is made by a factor on the
field, which exists where the rate model gives nothing (§4.8). Equal final
yields do not test a history, and the text says so: the history is its own
budget entry, open without P8. `si` no longer says that nothing is fitted: it
says that the harmonic source is unscaled, and a scaled driver or a scaled
history is a named term that keeps the result from `qualified` (§4.12). V21 has
the four manufactured cases.

**R39. Taken, with one statement unconfirmed.** In the library's copy [7] follows
its calculated yield to 2.7 mm and measures from a 0.9 mm target: the length
curve moves to V18 and V19 names the measured spectra and cut-offs. In [2] the
pump is 516 nm and the density is the backing-pressure value divided by 4.4,
both confirmed; V19 and §7.3 record the assumption, ask for its sensitivity and
keep the unscaled flux apart from the normalised shape. That the simulated
spectrum of Fig. 1 of [2] is normalised to the measured HH37 I could not confirm
from the text the library returned, only from a description of the figure, which
is not a source. §7.3 is therefore worded for any published simulation scaled to
a measured harmonic, and the point should be read from the paper when the
benchmark is made. Q11 stands.

**R40. Taken.** Q13 no longer calls the absorber a lower bound and carries the
review's example. The run reports the flux incident on the wall, and, apart from
it, the range of the collected flux as the reflection phase is varied (V23,
§7.4).

**On the status.** I agree that the SEP stays a draft: Q11 and Q12 are open, and
R26 to R29 are answered here but not yet reviewed.

**The automated review of pull request #1033** made ten further comments on
`d6a4e8c1`. Eight repeat points above and are answered there: the common delay
(R26), the forced step (R28), the coupling out of excluded bins (R30), the
arrival delays (R31), the endpoint rule (R32), the sign of the slab's work (R35),
the electron response counted twice in the feedback mode (R29) and the one-sided
ionisation (R38). Two are new.

- *The residual-gas transfer dropped the obliquity factor.* Taken: §4.10 applies
  the column to each transverse wave number with the factor of (2), and V32 has a
  divergent beam through a column of gas. The 23 % of the comment is right at the
  angle limit of §4.2; at the milliradians of a harmonic beam the error was
  $10^{-6}$, but the formula was wrong.
- *The SFA source treated an open-shell ion as a statistical average, against
  §3.7.* Taken as an approximation that is now stated and reported, not removed:
  the model has no sublevels to weight. §4.5 says that the weight of such an
  ion's emission against the neutral's is not controlled and that `relative` does
  not cover a ratio inside one spectrum; the run reports the share of each charge
  state by bin and marks the bins where an open-shell ion passes a tenth; and the
  budget carries the entry until V40 has set the weight (§7.4, V10).

### AI review of the second revision — 2026-12-19 — GPT-6

GPT-6 (Codex) reviewed Part I at `54634ff4` together with OEP 10 to 12 and REP 7
to 11, and posted the review as a summary and nineteen comments on pull request
#1033. The drafting agent records it here in summary; the comments themselves
are in the pull request. The findings continue the numbering of the earlier
reviews, R41 for the first comment to R59 for the nineteenth.

The summary asks that the proposal stay in Draft while three groups of items are
resolved. *Qualification:* a maintainer has fixed 400 nm as the atomic benchmark
and 343 nm as the first end-to-end target, which needs a matched two-electron
comparison, coverage of the seventh harmonic and a driven probe on the correlated
model; neon and argon are reported in the independent-electron convention with
separate evidence for qualification; the phase gate of OEP 12 stays. *Propagation
error:* four counterexamples are to become verification cases, a frozen symbol
that vanishes with a sideband present, a grating that step halving and the flux
both miss, a resonance that the sweep over excluded bins misses, and two rings
whose delay gives four times the energy. *Interfaces:* the provider's
observables, the conversions of populations and of SI quantities, the spectrum
that is kept and the propagation of the claim are to be agreed before the storage
and backend contracts are frozen. The reviewer states the evidence: analytic
counterexamples, numerical checks on the proposed inputs, inspection of the code
and short atomic controls, with no full propagation and no part of the proposed
qualification run.

#### R41. Separate the 400 nm benchmark from the first end-to-end qualification

**High · §4.1, §4.12, P5, Q6, V19, V41.** At 400 nm the seventh harmonic of
helium is at 21.697 eV, between the resonance and the threshold, so a run there
fails the condition of §4.12 whatever the two-electron comparison finds. The
target is 343 nm, where the reference, the scoring of the seventh harmonic and
the driven probe are all conditional or missing in the provider's proposals.

#### R42. Apply the neon and argon reporting convention exactly once

**High · §4.6, P3.** The provider returns the mean over the sublevels per
effective electron, and §4.6 assumed a current per atom at that boundary. The
text should say where solprop forms $2(a_0+2a_1)$, record both conventions and
keep the occupancy apart from an empirical calibration.

#### R43. Compare electron densities when several stages are open

**High · §4.6, §4.9, V21.** The ionised fraction $1-p_0$ is not the number of
free electrons per atom: with $p_2=1$ in the rate run and a one-electron row
that has lost everything, both fractions are one and the densities differ by two.

#### R44. A frozen symbol can vanish while the operator transfers a sideband

**High · §4.2, V26.** With $a_0=-2A/\omega^2$, $a_1=a_e=-A/\omega^2$ and
$\Delta N_1=\Delta N_e=-\Delta N_0=d(t)$ the frozen sum cancels at every time and
frequency while the element from $\Omega$ to $\omega$ is
$\tilde d(\omega-\Omega)A(\Omega^{-2}-\omega^{-2})$. The bound of the split step
should be an induced norm of the projected operator.

#### R45. Step halving and flux conservation can both miss a splitting resonance

**High · §4.2, V27.** For two columns with $h\Lambda=\operatorname{diag}(0,4\pi i)$
and $hM=0.1i\sigma_x$ one step and two half steps agree, conserve the flux and
transfer 0.0998, where the exact transfer is $1.27\times10^{-5}$. The phase
separation of coupled columns needs a control of its own.

#### R46. The decade sweep does not bound excluded-bin leakage

**High · §4.2, V26.** In a two-bin model the sweep by decades gives at most
0.0043 and the phase-matched response gives one. The sweep is a sensitivity
unless an admissible range and a bound over it are established.

#### R47. Resolve relative delays along z before the Hankel sum

**High · §4.4, V25.** Two rings in one column, one with a relative delay that
ramps by two periods of the harmonic per interval, give a summed amplitude equal
to two at both ends and the middle and an integral of $h$, not $2h$: four times
the energy, with only the common-delay control enabled.

#### R48. Specify two observables for the shared TDSE path

**High · §4.3, §4.8, P1, V37.** The provider's proposal filters the acceleration
and returns the current from unfiltered samples, which may hold folded content
that a guard cannot undo; the last samples of a filtered row are flagged. The
text should say how one evaluation supplies the driver's current and the matched
harmonic observable with a common gate, or what is replayed or refused.

#### R49. A saved band projection is insufficient when the window grows

**High · §4.4, §4.8, V30, V32.** A projection on bins of $2\pi/T$ does not give
the bins of $2\pi/mT$ between them: $\cos(2\pi16t/T)\sin^4(\pi t/T)$ on 256
samples vanishes on the bins 20 to 25 and not at the half-bins.

#### R50. Use the SI polarizability supplied by OEP 11

**High · §4.9, V33.** With optmat's quantity in C m²/V the correction is
$N_\mathrm{at}\sum p_Z[(\alpha_Z-\alpha_0)\star E]$; the $\varepsilon_0$ in the
displayed expression is wrong in size and in dimension.

#### R51. The two proposed alignment runs miss the other extreme

**Medium · §4.9, phase 4, V33.** By optmat's estimate the rate of Ar⁺ at 0.100
atomic units is 0.24 of the statistical rate as made, 0.83 averaged and 1.43 half
a period later. Two bursts half a period apart lie outside the range of the two
runs proposed, depletion changes which cohorts survive, and the driver needs the
energy loss of each orientation.

#### R52. The first SFA example cannot produce the advertised 13.5 nm output

**High · §5.1, §5.2, O5.** The example's band is 25.8 to 155 eV with a readout at
91.8 eV and the default tabulated recombination, where the planned helium table
ends at 60.15 eV and its candidate phase misses the threshold gate by 0.138 rad.
A default lookup must never select a comparison phase.

#### R53. Test the recombination identity separately from the physical minimum

**High · V12.** The amplitude on the axis, the total photoabsorption and the
emitted spectrum need not share a minimum: for $S=W|D|^2$, $S'=W'|D|^2$ at a
minimum of $|D|^2$ that is not zero. A correct implementation can fail the
criterion as written.

#### R54. Split exact hydrogenic scaling from the physical rate check

**Medium · V42.** The rounding identity holds for an ionisation energy of exactly
four times hydrogen's. With the tabulated energy optmat reports 0.25 % at 0.3
atomic units and more below, so a registry lookup fails the test as written.

#### R55. Require matching full and first-order outputs for (15)

**High · phase 10, P7, V41.** The identity of two rows holds when both
subtractions use one linear map. A filtered acceleration and an unfiltered
first-order current are not a matched pair, and the provider's correlated model
does not yet offer one above the threshold.

#### R56. A correlated model can cover only part of the ionic current

**High · phase 10, (15), V41.** With several ionic states the correlated model
holds a response of the ion while the outer electron is inside its outer radius
and drops it afterwards, so switching the ionic term off loses it and keeping it
counts it twice.

#### R57. A probe derivative is directional

**High · phase 10, P7, V41.** The provider returns the derivative along the
probe's waveform. If a component of the change is $E_1-E_2$, the probe $(1,1)$
measures zero and $(1,-1)$ of the same norm does not, so a result multiplied by
the local field's magnitude can miss the feedback.

#### R58. Define how an arbitrary comb slice becomes an existing envelope grid

**Medium · §4.10, V32.** solprop's time grid needs an even length of at least
four with bins in the order of the transform about the carrier. A slice may have
one or five bins, and the arithmetic middle of six is half a bin from any of
them.

#### R59. Close the existing joule-returning paths on a relative plane

**High · §5.4, V31.** `FieldPlane.energy()` and `spectral_energy()` return plain
SI quantities, `transport` with no element builds its own report of energies and
the remapping calls the plane's energy, so a relative result can leave with an
energy that looks absolute; refusing every call would break the diagnostics.

### Response to review — 2026-12-19

By the drafting agent (Claude Fable 5.2), to R41–R59 above. Part I was revised in
the same commit; section numbers are those of the revised text. The answers were
also posted under the comments of the pull request.

**What was checked before answering.** The five manufactured examples were
recomputed with a short script and reproduce: the frozen sum zero at both
frequencies with the element $\tilde d\,A(\Omega^{-2}-\omega^{-2})$ (R44); a
transfer of 0.09983 for one step and for two half steps, with the flux conserved
to rounding, against $1.2663\times10^{-5}$ exact (R45); zero for the dispersers
$2\pi i\,10^n$, at most 0.00430 for absorbers and one at $\kappa=i\Delta$ (R46);
an integral of $h$ against $2h$ from both the linear and the quadratic form, a
factor of four in energy (R47); and bins 20 to 25 at rounding with half-bins of
0.043 to 0.0015 after padding to $2T$ (R49). The units of R50 were checked
against optmat's proposal, which gives the polarisability in C m²/V. The figures
of R51 and R54 were read in optmat's proposal on ions. The statements about the
code of R58 and R59 were read in solprop's tree: the time grid refuses an odd
length or one below four and checks the order of the transform about the
carrier; the two energy methods of the plane return joules; `transport` with no
element reports the spatial energy of the state; and the remapping calls the
plane's energy on both sides. The threshold phase of R52 was recomputed
independently, $+0.1003$ rad against $-0.038$ rad for the singlet series. The
statements about the provider's proposals (R48, R55, R56) were read in those
proposals as they stood; nothing was run on the provider's engine.

**R41. Taken.** This was an inconsistency of the last revision: Q6 placed the
first qualified result near 400 nm, and Q9 with §4.12 excludes any case with an
order between the bands, which helium at 400 nm is. §4.1 has the 400 nm row.
§4.12 separates the atomic benchmark from the first target and defines the
343 nm qualification case with the four things a `qualified` run needs. Two
conditions are new: the error of the model is bounded by a named reference at
the run's wavelength, pulse form and range of intensity, and the run reports the
share of its source from atoms outside that range. P1, P5 and P7 name the
provider's three parts, the paragraph after the phases states the dependencies,
Q6 records the decision, and V19 notes that the measurement at 516 nm has its
ninth harmonic in the interval. The numbers of the case are a proposal (Q19).

**R42. Taken.** §4.6 says where the count is applied: once, where the rows of a
plane become the $j$ of (4), as $6\bar j=2(j_0+2j_1)$, with the returned mean and
the counted current both kept and the convention named. The six is an occupancy
and is stated as distinct from the calibration that the SEP forbids. A provider
that returns the current of all its electrons takes no factor, and a record that
says neither is refused. The result is `si` at most (§4.12, §7.4). V43 has the
review's three cases and the three population numbers.

**R43. Taken.** The comparison of §4.6 is on the expected number of free
electrons per atom, $\sum_ZZp_Z$ against the atom's, and the text says what the
atom's number is for each kind of record. A stage that the atomic model cannot
hold fails the comparison by name, and a record with no mapping to a charge
makes it unavailable and blocks qualification. V21 has the two-stage case.

**R44. Taken.** The first rule of §4.2 bounds the operator by a sum over the
terms of (2), each the product of the largest multiplier, the largest filter and
the largest departure of a density, with no cancellation between terms. The
same bound sets the Taylor remainder. It is conservative, and the text says so.
V26 has the cancelling case and compares the bound with a matrix assembled
explicitly.

**R45. Taken.** A second rule bounds the phase separation of the columns that
the remainder couples, from $\Lambda$ and before the step, with a tolerance of
its own, `split_phase_tolerance`. The text states that the repetition at half
the step measures the first rule's remainder and cannot see this one. V27 tests
complex column amplitudes against the exact two-mode propagator through and off
the resonance and must fail with the control off. Which columns count as coupled
is Q17.

**R46. Taken.** The claim that the effect saturates is withdrawn. Three
statements replace it: a bin out of reach of every excluded bin is untouched,
which is exact; within reach the family, now with the phase-matched member for
each pair, gives a sensitivity; and a sensitivity closes the term only where the
excluded response has a stated range that the family covers, which is proposed
for the lines of an ion and does not exist for the interval of a neutral. §4.12
and §7.4 follow. No general bound is claimed. V26 has the two-bin model.

**R47. Taken.** §4.4 has a fifth control: the relative delay of every emitting
node is evaluated from the record at the ends and the middle of each interval,
at no atomic cost, and the interval is divided until the advance of the phase is
within the tolerance. V25 has the two rings and must fail with the common-delay
control alone.

**R48. Taken in part.** §4.8 states the requirement and its outcomes: one call
supplies the driver's current, with a recorded bound on folded content and the
response of its construction stated, and a harmonic observable band-limited before thinning, with its first
order through the same filter and one statement of the valid samples inside
which the gate closes for both bands. A preset that cannot is replayed, or uses
the current path of §4.3 on a sufficient lattice, and `"shared"` is refused for
it. P1 asks for it, and V37 has the folded tone with each band checked against a
finer reference. The mechanism is the provider's and is not designed here, which
is the part not taken; §4.8 records the two forms its proposal now offers.

**R49. Taken.** The comb is fixed before any trace is discarded. One-way runs
and replays compute $m$ from the complete record before the first atom. Shared
projections are kept on the comb of `max_window_factor`, and $m$ is a power of
two so that every coarser comb is an exact subset. A file with projections on
too coarse a comb has those rows replayed and charged. V30 has the forced
$m=2$, the restart and the review's trace.

**R50. Taken.** The expression of §4.9 was wrong by $\varepsilon_0$. It is
$N_\mathrm{at}\sum_Zp_Z[(\alpha_Z-\alpha_0)\star E]$ with the polarisability in
C m²/V, the conversion $a_b=\alpha_b/2\varepsilon_0$ is stated once in §4.2, and
the order is filter first, population second. V33 has the fully ionised probe
and the neutral limit. The percentages quoted beside the plasma term did not use
the faulty expression and stand.

**R51. Taken.** §4.9 has a paragraph on alignment: the ion as made is one end of
optmat's interval, the average lies inside it, and the other end is half a
period later, so the two runs first proposed are a sensitivity. A run reports
both ends as well. The driver takes a rate and an energy drain for each
orientation and combines them separately (O3). Cohorts with their own alignment
and survival are named as what a depleting second stage needs and are not built
here (Q18). V33 has the two bursts.

**R52. Taken.** The example names `recombination="acceleration"`, and the text
says why the default would be refused. §5.2 gives the selector for a comparison
table, in optmat's two strings, with a check for each charge state and each bin
and a refusal that names them; `"tabulated"` never selects a comparison table.
O5 records that the gate stands and that no gas has a recommended table at that
proposal's second phase. V36 has the registry with comparison tables only.

**R53. Taken.** V12 is two tests. The identity is asserted on a manufactured
flat packet, with a sloped packet of known displacement as the control that a
test of coincidence must fail, on argon's calculated table in the potential of
[33], selected by name. The physical minima are reported beside one another as
results of the model, each with its potential, shell, density and resolution.

**R54. Taken.** V42 is split: the scaling at rounding on ideal inputs, and the
shipped model against the deviation that optmat documents, over a range of
fields, with a note that neither is V40.

**R55. Taken.** P7 is a capability of each model and observable, checked before
phase 10 uses it: the full and the first-order output through one linear map,
with the driver-off test and the small-probe limit. A model that cannot supply
the pair leaves V41 open for that model. §4.12 requires the measurement on the
model, preset and observable of the run, and for the first target that is the
correlated helium model on the 343 nm preset.

**R56. Taken.** The binary switch is removed. Phase 10 states what the
correlated model holds of the ion's response with one and with several ionic
states, excludes it from the feedback claim wherever the ions respond in the
band until the provider has stated and bounded the partition (P5), and names the
delayed weak probe (V41).

**R57. Taken.** The probe at an atom is a normalised copy of the local complex
waveform of the harmonic field, given to the provider as an explicit reference,
with the scale restored once; a response measured at one atom is used at another
only where the waveforms agree to a tolerance. The product of the third step is
restricted in the same way. V41 has the two probes of opposite relative phase.

**R58. Taken.** §4.10 fixes the rule: the slice is extended with empty bins
above its upper edge to the smallest even length of at least four, the carrier
is the bin $N/2$ of the comb, the bins are permuted into the order of the
transform, and the window is $mT$. The added bins are recorded as holding no
data. V32 has slices of one, five and six bins through export and reload.

**R59. Taken.** §5.4 makes the claim a field of the plane's identity, inherited
by every derived plane and persisted. The two energy methods return a relative
quantity for a relative plane, the photon readers refuse it, and the ledger of
`transport` and the check of the remapping keep an internal balance in the
plane's own units with every energy field of their reports typed by the claim.
An SI plane is unchanged. V31 runs every path, with an SI plane as the control,
and §9 records the change to the plane.

**On the status.** The SEP stays a draft. The first target now depends on three
conditional items of the provider's proposals, and the names and numbers that
those proposals and optmat's supply are open until they are reconciled with this
text (Q19, and the selectors of §5.2).
