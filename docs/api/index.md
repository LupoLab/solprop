# API reference

One page per public module, class and function, generated from the docstrings. The
[user guide](../guide/index.md) explains how the objects fit together; this reference
describes their arguments, defaults, units, return values and errors. Quantities are in SI units unless a docstring says otherwise.

**Stability.** solprop is at 0.x: a minor release may change the API, and every such
change is listed under "Changed (breaking)" in the [changelog](../changelog.md).
{mod}`solprop.translate`, {mod}`solprop.backends`, the internals of
{mod}`solprop.output` and {mod}`solprop.service` (the front end's service) are for developers
and change without notice.

For interactive work, {mod}`solprop.sol` gathers the names a session needs behind one
import (`import solprop.sol as sol`; see [the interactive namespace](../guide/workflows/interactive.md)).
In scripts and library code, import from the home modules listed below.

## Find an interface by task

**Setting up and running a simulation**

| module | what it holds |
|---|---|
| {mod}`solprop.driver` | the entry points `prop_gnlse`, `prop_capillary`, `prop_waveguide`, `prop_free` and `prop_planar`, the `Simulation` object behind them (`Simulation.translate()` and `Simulation.run_request()` give the problem and the run request a backend is selected with), `Simulation.from_crystal`, which builds a χ⁽²⁾ crystal run (SEP 8) on a plane wave, a line or a Cartesian grid as `Simulation.from_free` builds a free-space one, on the settings' backend (`native`, which the default `"auto"` resolves to, for a field-grid run; `numpy_ref` for any run) and with no keyword interface, and `Simulation.crystal_report()`, what its construction found (the estimate of the omitted 2ω self-phase, the longitudinal feedback plus the backward-harmonic cascade, with both parts, the admitted cone, the least principal-index difference over the band, the share of band samples on the mask, the launch's removed share and largest condition number and, on request, the phase-matching angles), with `cutoff_fraction_for_angle` and `cone_report` (in {mod}`solprop.driver.routes.crystal_cone`, and in `solprop.sol`), the cutoff fraction that sets the crystal's degeneracy cone to a chosen angle and the cone a grid admits against the crystal's optic axes (a `ConeReport`); `crystal_port` and `crystal_with_input` (in {mod}`solprop.driver.routes.crystal_session`, SEP 62), which are `Simulation.input_port()` and `Simulation.with_input()` of a crystal run; and `run_problem`, the loop over save planes that takes a translated problem, a constructed backend, an output handler and a `Start` (`solprop.backends.session.Start.entrance(problem)` for a fresh run), which the run loads into the backend, for a batch runner of your own |
| {mod}`solprop.grid` | time and frequency grids (`FieldGrid`, `EnvelopeGrid`) and the free-space transverse grids (`RadialGrid`, `FreeGrid`, `LineGrid`), and `PlaneWaveGrid`, the plane-wave case: one transverse column at zero wavevector, per unit area |
| {mod}`solprop.pulses` | initial pulses: `GaussianPulse`, `SechPulse`, `CustomPulse`, `DataPulse`, `TimeDataPulse`, `load_spectrum` (a measured spectrum and phase from a text file), and spatial and planar pulses |
| {mod}`solprop.profiles` | quantities that vary along z: radius, pressure and temperature profiles such as `PiecewiseLinear` and `PressureGradient` |
| {mod}`solprop.gasflow` | the steady gas flow of a pressure gradient: `steady_fill`, choked ends, `flow_report` |
| {mod}`solprop.boundaries` | absorbing boundaries in time and frequency |
| {mod}`solprop.spatial_absorber` | the transverse boundary of a free-space run: `SpatialAbsorber`, a real-space collar beside the default safety ramp, and the design translation resolves it into ([the transverse boundary](../guide/numerics/boundaries.md#the-transverse-boundary)) |
| {mod}`solprop.monitor`, {mod}`solprop.transverse_monitor` | the boundary monitor: `BoundaryCheck`, the policy every `prop_*` takes as `boundary_check`, the monitor of the time window's edges, and `TransverseEdge`, which watches a free-space grid's outer edge ([watching the window's edges](../guide/numerics/boundaries.md#watching-the-windows-edges)) |
| {mod}`solprop.stepper` | the Runge–Kutta tableaux, the low-call Adams methods (`multistep`), the step-size controller with `band_weights`, its per-band norm weights (also in `solprop.sol`), fixed step schedules (`FixedSchedule`) and the stepper section a run request carries (`StepperSettings`) |
| {mod}`solprop.noise` | shot-noise realisations |
| {mod}`solprop.recipe` | recipes: a run written as TOML (`Recipe`, with `check`, `build`, `run`, `save` and `to_python`), values pinned to a design target (`solprop.recipe.pins`, `Recipe.resolve`, `Recipe.pin_roots`), the parameter metadata a front end reads (`parameters`), and the quantity parser and formatter (`solprop.recipe.quantity`) ([recipes and the command line](../guide/setup/recipes.md)) |
| {mod}`solprop.capabilities` | what solprop can do: `route` (a route's keywords, their values and the combination rules its builder enforces), `species` (a built-in gas's ionisation models and Raman response) and `output` (what a results file can derive: `admits` answers for its operations, where `energy`, `peak_power` and `peak_intensity` are statistics a file may admit even where the processing reader of that name refuses it, and `refused_readers` and, on a crystal file, `admitted_readers` say which readers read it) ([what a route and a species admit](../guide/setup/recipes.md#what-a-route-and-a-species-admit)) |
| {mod}`solprop.calibration` | calibrating the native backend to its machine: `calibrate`, and `profile`, `export_profile`, `import_profile` and `clear` for the stored profile ([calibration](../guide/performance/calibration.md)) |
| {mod}`solprop.driver.defaults` | the route defaults in one table (`ROUTE_DEFAULTS`): integrators, tolerances, noise and collar schemes, and the functions that resolve them; the crystal route's row holds no tolerance and refuses noise, so a crystal run states its controller |
| {mod}`solprop.driver.scan`, {mod}`solprop.driver.executors` | parameter scans and where their points run ([scans and executors](scans.md)) |

**The physics**

| module | what it holds |
|---|---|
| {mod}`solprop.modes` | waveguide modes: Marcatili capillary modes and the `CoherentWall`, antiresonant, rectangular, slab and [tabulated](tabulated.md) modes, the step-index and graded-index providers, `ModalGuide` for the general modal route, and the derived quantities of any mode (`beta2`, `zdw`, `aeff`, `db_per_m`, … from {mod}`solprop.modes.base`, also exported by `solprop.modes`) |
| {mod}`solprop.nonlinear` | the nonlinear responses — Kerr, Raman, plasma and ionisation — and the mode-averaged GNLSE |
| {mod}`solprop.nonlinear.tdse` | frozen helium TDSE physics, calibration, sampling and execution declarations, the haCC basis, the atomic window and the consistency policy ([the TDSE response](../guide/media/tdse.md#declaring-a-response)) |
| {mod}`solprop.driver.tdse` | atomic preset resolution (`basis_from_preset`, the haCC `hacc_preset` and `hacc_basis`, the argon `tdcis_preset`); its binding interfaces are for developers |
| {mod}`solprop.driver.tdse_consistency` | the haCC weak-field consistency check (`check_consistency`, `ConsistencyResult`), its cache and the cubic evidence extraction ([the consistency check](../guide/media/tdse.md#the-weak-field-consistency-check)) |
| {mod}`solprop.crystal` | the plane-wave physics of birefringent χ⁽²⁾ crystals (SEP 8): their nonlinear tensor, medium and orientation, forward branches with their sample mask, gauge and polarisation labels, analytic limits (χ⁽²⁾ mixing and the Kerr term's index, self-phase and cross-phase), phase matching, the estimate of the omitted 2ω self-phase (the longitudinal feedback and the backward-harmonic cascade), the branches' magnetic field and axial Poynting flux, the thresholds and moving frame of a run, the launch (`CrystalLaunch`: beams on branches, laboratory fields, beams from outside, sampled fields and field planes), the plane face between an isotropic medium and a crystal under a reflectionless or a Fresnel model (`Face`, and its 2 × 2 maps per plane wave in `solprop.crystal.face`; SEP 62), a linear plate of a crystal or a glass per plane wave (`PlateSolver` in `solprop.crystal.plate`: its Jones matrix, and each mode's delay and displacement), and the memory model |
| {mod}`solprop.spatial` | bulk media and free-space (radial, Cartesian, line) propagation, with the spatial measures of a beam |
| {mod}`solprop.transverse_profile` | a weak transverse index profile of a free-space medium: `PowerLawProfile` (a graded-index fibre or slab) and `SeparableProfile` |
| {mod}`solprop.adiabatic` | the real-index path certificate for a medium that varies along z: `AdiabaticAccuracy` and its admission record |
| {mod}`solprop.linear` | the linear operator: dispersion, loss and the moving frame |
| {mod}`solprop.physdata` | material data: gases and mixtures ([species data](species.md)), glasses and metals, refractive indices, nonlinear, Raman, ionisation and transport data |
| {mod}`solprop.polarisation` | Jones optics and the description of transverse polarisation |
| {mod}`solprop.fourier`, {mod}`solprop.hankel` | the Fourier conventions and transforms, and the radial (Hankel) transform |
| {mod}`solprop.constants` | physical constants in SI units |

**Reading and using the results**

| module | what it holds |
|---|---|
| {mod}`solprop.output` | the in-memory and HDF5 output handlers, `CallbackOutput` for a run reduced plane by plane, the run's metadata record, `open_file` and resuming a run, live snapshots (`SnapshotController`, `read_snapshot`, `restore_snapshot`; [the output page](../guide/results/output.md)), and the raw TDSE response archive (`TDSEArchive`, `open_tdse_archive`; [the TDSE response](../guide/media/tdse.md#the-raw-response-archive)) |
| {mod}`solprop.processing` | post-processing of a saved run: fields, spectra, pulse metrics, coherence, compression, the physical fields of a general modal run, `field_plane`, a saved plane read back for coupling, with `save_field_plane` and `load_field_plane` to keep it in a file, and `fluence_map`, a saved plane's fluence on its axes |
| {mod}`solprop.processing.crystal` | reading a χ⁽²⁾ crystal run's file (SEP 8): its stored field map (`crystal_field_map`), the map rebuilt from the recorded permittivity as a check (`rebuilt_field_map`), the laboratory fields of a saved plane (`laboratory_field`), its branch amplitudes in either convention (`branch_amplitudes`), a recorded statistic against z (`crystal_statistic`) and the wavelength an envelope run's frame was built at, to pass when rebuilding from the file's grid (`requested_frame_wavelength`); every other reader refuses a crystal file ([the output page](../guide/results/output.md)) |
| {mod}`solprop.processing.crystal_exit` | a saved plane of a crystal run read outside the crystal, through its exit face (SEP 62): `crystal_exit`, which gives the field plane, and its energy account `ExitReport`; `field_plane(output, exit=)` gives the plane alone |
| {mod}`solprop.coupling` | coupling simulations through a field plane: `FieldPlane` (from a run, a `SpatialPulse`, an analytic field or arrays), `regrid`, `to_cartesian`, a radial plane on a Cartesian grid, `InputPort`, `couple` under a `CouplingModel` with its `CouplingReport`, the scalar profiles `ScalarModeBasis`, the recorded pair envelopes and `Outcouple`; `transport` through the linear elements `FreeSpace`, `ThinLens`, `Aperture`, `TransmissionMask`, `Alignment`, `Recentre`, `PolarisationTransform`, `Attenuator`, `Mirror`, `PlanarInterface`, `SpectralTransfer` and the plate `LinearPlate` ([coupling simulations](../guide/workflows/coupling.md); [the transport report](transport.md)) |
| {mod}`solprop.stats` | the statistics recorded at the saved planes, and `StatsSpec` to choose them |
| {mod}`solprop.plotting` | the standard figures: propagation maps, slices, spectrograms, statistics; and the cross-section of a guide or grid ({mod}`solprop.plotting.geometry`: `outline`, `draw`, `thumbnail` and the `Palette`; [cross-section drawings](../guide/results/plotting.md#cross-section-drawings)) |
| {mod}`solprop.optics` | linear optics applied to a pulse outside a propagation: materials, chirped mirrors, grating and prism pairs |
| {mod}`solprop.tools` | design calculators: soliton numbers, dispersive-wave phase matching, nonlinear lengths |

**Session, logging and errors**

| module | what it holds |
|---|---|
| {mod}`solprop.sol` | the interactive namespace |
| {mod}`solprop.log`, {mod}`solprop.driver.summary` | logging and progress reporting (`configure_logging`), and the summary a run shows before its first step |
| {mod}`solprop.exceptions` | every error and warning solprop raises, under `SolpropError` and `SolpropWarning` |
| {mod}`solprop.cli` | the `solprop` command: run, resume, check and export a recipe, launch a scan, and calibrate the native backend |
| {mod}`solprop.scan` | the command-line launcher of a scan script |

**Internals.** {mod}`solprop.translate` turns the physics objects into the kernel problem
a backend executes, and {mod}`solprop.backends` holds the in-tree reference backend (`numpy_ref`),
and the registry that selects a backend by name. They
are documented for developers and backend authors rather than for everyday use; the
design behind both is in the [developer documentation](../dev/index.md).

```{toctree}
:hidden:

species
tabulated
scans
transport
```

## Complete generated reference

```{eval-rst}
.. autosummary::
   :toctree: generated
   :recursive:

   solprop
```

## The loss keywords and the evanescent floor

Every gas-filled hollow mode — the capillary's `MarcatiliMode`, the rectangular
`RectMode`, the planar `SlabMode`, the antiresonant `VincettiMode` and the tabulated
hollow modes — takes its loss in one vocabulary, shared with `prop_capillary`, the
`ModeCollection` factories and the capillary design tools:

- `loss_scale` (default `1.0`) multiplies the model's own loss: `1.0` is the model,
  `0.0` lossless. It must be finite and non-negative.
- `alpha` (default `None`) replaces the model's loss by an **absolute** power
  attenuation coefficient in 1/m: a number, or a callable `alpha(omega)`, which may
  carry its analytic slope as a `derivative` attribute. Only the imaginary part of the
  effective index changes, `Im n_eff = c alpha / (2 omega)`.

The two are alternatives: an `alpha` beside a `loss_scale` other than one is refused.
`StepIndexMode` and the GNLSE's `SpecifiedMode` have no model loss to scale, and take
`alpha` alone, with `0.0` (lossless) as the default.

The full model of a hollow mode floors the real part of the effective index at
`EVANESCENT_INDEX_FLOOR` far below the band, where the square root would otherwise
turn evanescent. It is defined in {mod}`solprop.modes.fill` and is also importable
from {mod}`solprop.modes.capillary` and {mod}`solprop.modes`; it is documented here
under both module paths.

```{eval-rst}
.. autodata:: solprop.modes.fill.EVANESCENT_INDEX_FLOOR

.. autodata:: solprop.modes.capillary.EVANESCENT_INDEX_FLOOR
```
