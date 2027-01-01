# Changelog

All notable changes to solprop are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions come from git tags.

<!-- start changelog -->

## Unreleased

### Added

- `TDSEGasResponse` admits `kerr_model="optmat_complement"` for argon TDCIS at research status, with the new field `cubic_ratio`. The model keeps its own third order with its dispersion, optmat's whole instantaneous Kerr term acts on the whole field, and the share `cubic_ratio` of that term that the model already holds is taken out of the atom's current, for the field the atom received, before the gate. Where the atom is not driven (outside the atomic window or beyond the drive band) the field sees optmat's whole Kerr term. `cubic_ratio` is a declared number strictly between 0 and 1, required for this policy and refused for the others. A `drive_band` is admitted with the policy ([TDSE guide](docs/guide/media/tdse.md#the-cubic-complement); SEP 56).
- An argon TDCIS run whose atom is driven to less than 1 eV below the model's first line, or beyond it, is now refused when it is set up, for every Kerr policy: the top of the grid's frequency window, or the stop of the drive band where that is lower, is compared with the line from the new table `TDCIS_FIRST_LINE` (11.94 eV with the measured hole energies, 12.21 eV with Hartree-Fock ones; `TDCISBasis.first_line`). The `TranslationError` names both energies and a drive band that keeps the rule. `TDSEConsistency(band_rule=False)` admits the run with a `TDSEConsistencyWarning`, for a study of the line. Without a drive band this refuses short-wavelength limits below 124.7 nm with the measured hole energies (121.7 nm with Hartree-Fock ones), which ran before (SEP 56).
- A run with argon's Kerr complement (`kerr_model="optmat_complement"`) now measures its declared `cubic_ratio` before it starts. The consistency check asks the provider for the Kerr coefficient of the run's own basis at the run's reference wavelength (`hacc.kerr_coefficient`, one more diagnostic call, cached per basis, provider revision and wavelength), divides it by optmat's, and refuses a declared ratio further from the result than the provider's residual, relative to the measured ratio, with a `TDSEConsistencyError` that gives both ratios and the residual. `TDSEConsistency(ratio_rule=False)` admits the run with a `TDSEConsistencyWarning`. The result is recorded under `tdse.consistency.ratio` and returned by `check_consistency` as `ConsistencyResult.ratio`. A complement run that declared a ratio the model does not have ran before and is now refused. Such a run needs a Pyroraptor build with `hacc.kerr_coefficient` and a reference wavelength from 400 nm to 1,600 nm, where the provider measures the coefficient; outside that range it is refused before any provider call (SEP 56, check 17).
- `TDCISBasis` admits the identity of the provider's argon TDCIS preset in `preset`, and the new `solprop.driver.tdse.tdcis_preset()` returns that preset as a `TDCISPreset`: the basis with that identity, the atomic step and the provider's recorded sensitivities. A run compares the identity and every numerical field with the installed provider's preset and refuses a difference, naming both identities. The provider qualifies its preset for the nonlinear part of the current in a propagation's band; this package does not carry that status yet, so the record stays unqualified and the run warns as for a custom basis. The provider has one argon preset, without variants ([TDSE guide](docs/guide/media/tdse.md#argon-tdcis); SEP 56).
- `TDSEGasResponse` admits argon TDCIS at research status: `model="tdcis"` with `target="argon"` and the new `TDCISBasis` record. `kerr_model="optmat_cubic"` builds the source from the model's total current less its own first and third orders, gated by the atomic window and made edge-free as the native remainder is, plus optmat's linear and Kerr terms; it requires an atomic window (the default) and a gauge radius at the fourth radial edge or beyond, for the escaped-electron closure. `"tdse_native"` is the control. The consistency check compares with optmat's argon and, with the default bounds, warns at the model's known overestimate of the polarisability. With `optmat_cubic`, `drive_band=TDSEDriveBand(pass_wavelength, stop_wavelength)` low-passes the field that drives the atom, which removes the step limit set by the model's first bound line when the grid reaches it; the Kerr term and the source keep the whole grid. It needs a Pyroraptor build that returns the third order of the closed total current ([TDSE guide](docs/guide/media/tdse.md#argon-tdcis); SEP 56).
- A χ⁽²⁾ crystal run can now be read outside the crystal. `solprop.processing.crystal_exit.crystal_exit(output, face)` takes a saved plane through its exit face, either `"reflectionless"` or `"fresnel"`, and returns a `FieldPlane` in the outside medium, which `transport` carries on through lenses and free space, with an `ExitReport`: per frequency bin, the energy inside, transmitted, reflected and totally reflected (a wave at cutoff outside counts as that); the share that leaves close to grazing; and the round-trip delay between the faces beside the pulse's duration. `field_plane(output, exit=face)` returns the plane alone, as `plane.field_plane(exit=face)` does in an `observe_plane` reporter; the face has no default. The plane's arrival time and position are kept, so it can be compared with other beams. It works on line and Cartesian grids. `save_field_plane` now saves a plane that holds its medium, leaving the medium out, and `load_field_plane(path, medium=...)` gives it back, checked against the stored metric, so that a saved plane can be passed to `transport`; it refused such a plane before (SEP 62 section 5.4).
- Added a worked example of a chain of crystals: a frequency tripler for 30 fs pulses, 800 nm to 266 nm, with a doubling crystal, a delay plate, a waveplate and a tripling crystal, and BBO's measured nonlinear tensor.
- Added a worked example of the χ⁽²⁾ crystal route: the crossed-beam second-harmonic FROG trace of a chirped 800 nm pulse in thin BBO on a line grid, one run per delay from beams launched in air, compared with the ideal trace, with the crystal's bandwidth and the crossing angle's blur read on its marginals.
- New module `solprop.crystal.plate`: the transfer of one plane wave through a linear plate of a birefringent crystal or an isotropic medium between two equal media, tilted or not, with reflectionless or Fresnel faces. `PlateSolver.solve` returns on arrays of plane waves the Jones matrix from face to face, each mode's phase, absorption, group delay and displacement, and which waves the plate does not carry; `PlateSolver.centre` returns the two modes at one wave, and `reference_branch` the mode that light polarised along x or y takes, refused where less than 90 % of it goes one way. `solprop.crystal.uniaxial` solves a uniaxial crystal's forward branches in closed form (SEP 62 section 4.7).
- solprop-native's CPU build and its CUDA build run every statistic of the χ⁽²⁾ crystal route (SEP 8) on a field grid (plane wave, line or Cartesian): the whole-plane sums, `analytic_flux` and `absorbed_energy`, the time-domain `peak_power`, `peak_power_window` and `peak_power_total`, the real-space `peak_intensity`, `on_axis_intensity`, `on_axis_spectrum`, `fwhm_r` and `beam_radius`, and `mask_shares`. It also runs the boundary monitor of the time window's edges with its warning, its stop and the split collar's crossing limit, and keeps the absorbed-energy account, which it writes to the run's execution record as `numpy_ref` does. `Simulation.from_crystal` now takes settings whose backend is left at `"auto"`: they resolve to native, as on every route, so a crystal run with the default statistics (`stats=None`) runs on native without naming a backend. Nothing falls back to `numpy_ref`: an envelope grid is refused by name at construction, and a HIP build, the one GPU build that does not run the route, is refused when the run starts, each naming `backend="numpy_ref"` as the remedy (the HIP build's refusal names a CPU or CUDA build of solprop-native first). The mask-share warning runs on both backends: with a `mask_warning` level the run takes the mask diagnostic at every plane it observes, the launch plane of a fresh run included, whether or not `mask_shares` is asked, and warns once, at the first plane whose off-mask ratio exceeds the level. The native backend refuses the crystal statistics of a state that holds a value that is not finite, and a statistic that is not finite from a finite state, with `numpy_ref`'s texts and error class (`BackendError`); a fluence width that is not defined is delivered as NaN on both. A backend that has run once takes a later run's own energy windows and statistics. Both backends gain `forget_crystal_statistics()`, which `solprop.driver.run_problem` calls when a session fails to start, so that a level bound for that run serves no other (it forgets nothing while a session runs on the backend); a backend of your own that takes a `mask_warning` through `bind_crystal_statistics` must offer it too, or `run_problem` refuses the level ([backends](docs/guide/free-space/crystals.md#backends)).
- Added a worked example of the χ⁽²⁾ crystal route: a noncollinear optical parametric amplifier in BBO pumped at 400 nm, its gain spectrum compared with the collinear amplifier's and with the plane-wave estimate, and the idler's angular dispersion, with a model nonlinear tensor and optmat's BBO indices.
- A χ⁽²⁾ crystal run can now be launched from outside the crystal. `CrystalLaunch.external(beam, angle=, polarisation=)` states a beam by its angle and polarisation in the medium in front of the crystal and by its energy there, and `Simulation.from_crystal(..., entrance=Face(outside, model))` takes it through the entrance face, either `"reflectionless"` (refraction at equal energy, no reflection) or `"fresnel"` (a bare face). The beam is built in its own frame, exactly per plane wave, on plane-wave (normal incidence), line and Cartesian grids. One that the grid's columns or its periodic windows cannot hold is refused, with a message that names the cause; each pulse of a `PulseSum` is held to this, and scaled, by its own energy; the faint light of a measured pulse beyond the time window is only warned about. `CrystalLaunch.sampled` launches an array of branch amplitudes or laboratory fields inside the crystal as given, never rescaled. The construction report and a new group `/crystal/launch` in the file give each member's energy account: the energy in front of the face, the energy reflected, and the energy on each branch and frequency bin. New public names: `solprop.crystal.Face`, `FaceModel`, `ExternalBeam` and `SampledLaunch`, and the face's maps in `solprop.crystal.face` (SEP 62 sections 4.5 and 5.2).
- A χ⁽²⁾ crystal run can be launched from a field plane of an earlier stage: another crystal's exit, or whatever `transport` returns. `CrystalLaunch.plane(plane)` takes it through the run's `entrance` face as given, never rescaled, so that a crystal split in two gives the result of the whole one. It combines with other planes and with beams from outside: the first plane sets the run's axis and time origin, and a later one enters at its true position, delay and carrier phase. A plane that would wrap round the window in space or time, lies in another medium than the entrance's, or is on other grids is refused, with the way out; so is one with more than 1e-4 of its energy where the run's temporal absorber acts, at the ends of the time window. The account of such a member, in the construction report and in `/crystal/launch`, has the energy cut at the sample mask (`cut`) and the share outside the product box (`outside_box`), which is kept and warned about above the larger of 1e-6 and the launch budget; the file also records `handed_over`. `crystal_exit` of the run lies on the run's axis. The construction report also gives the run's length and, for a launch of several members, the energy they launch together: members of one colour on one branch interfere. New public name: `solprop.crystal.PlaneLaunch` (SEP 62 sections 4.8 and 5.3).
- A χ⁽²⁾ crystal run now has `Simulation.input_port()`, `with_input(launch)` and `runner()`. `couple(plane, simulation.input_port(), model="crystal")` checks a field plane against the run's grids, band and entrance medium and returns a `CrystalLaunch` bound to that run; `with_input` takes any `CrystalLaunch` and forms everything that belongs to a launch again (its account, budget, step limits, record and resume key), on the crystal's own branch tables. A runner refuses a launch whose split temporal collar needs another step limit than it was built with. The exit of a run launched from a field plane now carries the delay and calibration of that plane's `reference`; its phase is 0, because the plane's phase is in the samples. So a crystal split in two gives an exit with the timing of the whole one, and combines correctly with light that went round it; the plane is recorded as `configuration["coupling"]`. A crystal run with a real-space transverse collar records the band the collar was made for (`collar_band`). Planes coupled to different ports cannot be added in one launch, and a coupled plane enters no run but its port's, `Simulation.from_crystal` included. New public name: `solprop.coupling.CrystalEntrance` (SEP 62 section 5.3).
- `solprop.backends.registry.device_build(name)` says whether a backend steps on an accelerator in this installation; where solprop-native is installed and does not load, it raises `BackendError` ("solprop-native did not load: …") with the remedy, not the import's own error.
- The user manual gains a page on faces and plates ([SEP 62](docs/dev/seps/archive/sep-0062-faces-plates-handover.md)), [docs/guide/free-space/faces-and-plates.md](docs/guide/free-space/faces-and-plates.md): the two face models with the loss of a bare face for three materials, the grid, cutoff and time window that a tilted beam needs, the exit, `LinearPlate` and its three displacement modes, the default model of `PlanarInterface` against `"fresnel"`, what a single pass leaves out, which energy each account reports, and a chain from a pump in air through two crystals with a delay plate between them. The explanations that the crystals and coupling pages held of these moved there. The coupling page now says how to check a sharp edge for convergence, and that a `SpectralTransfer` does not warn of light it delays out of the time window.
- The general modal route now runs on an `EnvelopeGrid`, for constant and moving guides, graded-index guides with channels over part of the band among them, on `numpy_ref` and solprop-native (#208). It carries the analytic-signal cubic, the silica tensor Raman model, a gas region's response and SEP 6's number-conserving dispersive cubic. The capillary's coherent wall and its taper coupling run on an envelope grid too. The `kerr_form` keyword of `prop_waveguide`, `Simulation.from_waveguide` and `general_modal_route` now defaults to `None`, which is `"real"` on a field grid, as before, and `"analytic"` on an envelope grid; an explicit `"real"` on an envelope grid is refused by name, since the grid holds no third harmonic. `Grid.active_band` gives the active band's two ends on either grid kind, and the modal reconstructions (`electric_field`, `magnetic_field`, `instantaneous_flux`) restore the carrier for an envelope record ([general modal route](docs/guide/waveguides/general-modal.md#on-an-envelope-grid)).
- `TDSEExecution(hacc_cache=...)` names Pyroraptor's haCC setup cache directory, so that a restarted or resumed haCC run loads the helium neutral and the order-one kernel instead of building them again; the run's TDSE record keeps whether each was built or loaded, with the entry's key and builder. Without it nothing is passed and the provider's `PYRORAPTOR_HACC_CACHE` environment variable still applies ([TDSE guide](docs/guide/media/tdse.md#keeping-the-hacc-setup-between-starts)).
- `solprop.coupling.LinearPlate` takes a field plane through a waveplate, a compensator, a window or a tilted slab, of a birefringent crystal or an isotropic medium, with reflectionless or Fresnel faces. Every plane wave of a Cartesian or line plane is solved exactly from face to face; the reference mode's delay and phase go to the plane's reference and its sideways shift to the plane's geometry, stays in the window, or is removed. The report gives both modes' delays, displacements and transmissions, closes the energy account, and counts the light that leaves the window in time and across the beam. A radial plane takes an untilted plate, one matrix a ring, with the error of that in the report and a `RadialPlateWarning` above `warning_level` (SEP 62 section 4.7).
- `LowStorageRungeKutta()` on a transverse index profile logs a warning at translation
  when it takes one step for each interval of the lattice and the run has a nonlinear
  response: the interval is chosen for the guide's linear propagation, not calibrated as a
  step for the field, and the march has no error estimate, so its fourth-order error in
  the nonlinear term shows as a slow gain of energy (#1004; SEP 59 section 4.4). The
  warning names the interval
  and the `dz_max` that takes two steps an interval with the planes unchanged; a run given
  a shorter `dz_max` or its own schedule, a linear run, and `RungeKutta()`, a profile run's
  default, are not warned.
- The native backend's low-storage march (`LowStorageRungeKutta()`) forms the stiffness
  indicator `h rho = 2 ||F3 - F2|| / ||F2 - g1||` (SEP 24 section 6.3) on the radial,
  mode-set and general modal routes, and logs the reference's warning (once a session),
  when a replayed step passes RK4's stability interval: a strong nonlinear rate, plasma
  loss or an in-stage collar near the step's limit, which makes a fixed schedule diverge.
  It is formed in the register passes the step already makes, from the stage register C
  those routes hold, and reduced beside the step's norm. The Cartesian and line routes,
  which elide C, and the planar route form none and stay silent. The warning's text, on
  both backends, now names a strong nonlinear rate among its causes.
- `PlaneGeometry.held`, a pair of lengths in metres along the plane's own axes, says that a
  plane's window sits displaced from the path's axis, and the beam in it with it, so that a
  beam can be moved by more than the window allows. `transport` carries it, a `Mirror` images it, and a plane file
  keeps it: a file written before has none, and a plane that holds a shift is written with
  schema 2, which earlier releases refuse. `PlaneGeometry.oriented_as` compares it. `couple`
  moves a Cartesian or line field by the shift into the port's window, so a displaced beam
  couples alike whether the plane holds its displacement or shows it, warns
  (`OffAxisWarning`) where such a beam lies off a guide's axis, and refuses a shift held by
  a radial or modal plane. `CouplingReport` gains `offset` and `radius`, the beam's distance
  from the port's axis and its rms radius, and prints them (SEP 62 sections 4.7 and 4.8). An
  element of your own can move the plane on by reporting `axial_advance` in its diagnostics.
- New function `solprop.coupling.plate_radial.radial_plate`: an untilted linear plate, birefringent or isotropic, on the rings of a radial plane. Each ring takes the one matrix that is nearest the exact plate's and passes its energy. The result holds the rms field error of keeping the field axisymmetric, computed from the plane's own light, the energy lost by cause, and the walk-off over the beam's rms radius (`rms_radius` in the same module gives that radius), and what the count of light leaving the time window needs; `RadialPlateWarning` says when the error exceeds the warning level or has not converged (SEP 62 section 4.7).
- `solprop.coupling.to_cartesian` puts a radial `FieldPlane` on a Cartesian `FreeGrid`, so
  that a beam from a radial run can go on into a stage that needs two transverse dimensions.
  It sums each Cartesian column with the radial grid's own Hankel quadrature, without
  interpolation or renormalisation, and returns a `CartesianReport` with the energy on both
  sides and the shares outside the window and beyond the band, in total and per frequency.
  It refuses shares above `tolerance` (default 1e-4), and, whatever the tolerance, a field
  with more than 1e-4 of its content in the last tenth of the radial grid's own band, whose
  remedy is a radial run with more nodes. That limit is on the total: a weak colour can be
  unresolved within it, which `CartesianReport.edge_spectrum` shows, so look at the seed's own
  colours (SEP 62 section 4.8).
- New statistic `absorbed_energy`: the energy the node collar and the temporal absorber have removed since the launch, in J, J/m or J/m², with the mask's removal after a split counted with the temporal absorber; `absorbed_power` on the crystal route (SEP 8 §6.6).
- Add `solprop.translate.crystal_assembly.assemble_crystal`, the crystal route's translation entry point (SEP 8 sections 5.5 and 6.4 to 6.8): from a crystal medium, its orientation, a field or envelope grid, the plane wave, a line or a Cartesian grid, the thresholds, a frame and an equal-flux launch, it builds the branch tables, the dense operator (samples off the branch mask decay at the free-space evanescent cap of 200 1/m), the prefactor, the transform and the step limits, and returns a validated problem. It refuses by name a transverse grid other than the plane wave, a line or a Cartesian grid (a radial grid among them), a transverse absorber on the plane wave, a launch of the wrong shape and a fine time grid whose Nyquist frequency is below twice the highest active frequency. A line or Cartesian grid's transverse absorber (SEP 40) is designed for the crystal's least principal index, and the split temporal collar's walk-off is read on the branch mask alone.
- New `solprop.stepper.band_weights(grid, bands, weight)` (also in `solprop.sol`): per-bin norm weights for `PIController(weights=...)`, 1 everywhere and `weight` on the bins whose vacuum wavelength lies in each band, a pair of wavelengths in metres in either order, both ends included; bands and weights may be lists, tuples or NumPy arrays. A weight `w` holds those bins' share of the error norm to `rtol * w`: the way to state the tolerance on a weak generated band, which the whole-state norm holds only relative to the whole state. It saves no steps against the tolerance it is equivalent to, `rtol / sqrt(1 - f + f / w**2)` with `f` the band's share of the squared error estimate; a bin is a frequency, so the weights cannot treat two fields at one frequency differently. Bands with two equal ends, bands with no bin on the grid or no active bin (the controller scores only those, so a weight elsewhere has no effect), weights that are not finite and positive, and overlapping bands with different weights are refused by name, and so are bands given as a generator or a string. The weights are returned read-only.
- Add `solprop.crystal.label_rule`, `LabelRule`, `root_of_label` and `BranchLabel`: names for the two forward branches of a crystal that follow their polarisation, not their root order, "ordinary" and "extraordinary" in a uniaxial crystal and "in_plane" and "out_of_plane" in a principal plane of a biaxial one, decided at each sample by the projection of each branch's electric field on the optic axis or the plane's normal, so that one label names the same wave on both sides of a biaxial optic axis. A biaxial crystal off a principal plane, and an isotropic medium, are refused; a wave normal along a principal axis of a biaxial crystal, where either plane is principal and none is named, is refused with `solprop.exceptions.PlaneNormalRequiredError`, a `CrystalError` carrying the two candidate `axes`, which survives pickling with them (SEP 8).
- Add `solprop.crystal.berreman_matrices` and `FLUX_FORM` (the first-order Berreman system of a plane-wave sample in a birefringent crystal, and its axial-flux form), `forward_branches` and `ForwardBranches` (the two forward branches of a sample, selected by the sign of their flux, slow branch first, flux-orthonormal even where the two branches nearly coincide, with real equal-flux field maps; the table records the frequency `omega` and the transverse wavevector `k_x`, `k_y` each sample was solved at) and `source_map(branches)` (the projection of a nonlinear polarisation onto the branches, which takes the table alone and reads its frequency from it, so it cannot be evaluated at another frequency by mistake) (SEP 8).
- `PropagationProblem.validate` and `validate_run` check a crystal route's problem against the kernel contract (SEP 8 sections 6.4 and 9): a dense constant operator with no separable record and no power weight on every kind, a field grid, no noise, no response beside the χ⁽²⁾ tensor, no polarisation taper, the prefactor `-i omega crop / (2 eps0 c)` exactly, a sample mask inside the active band and a launch exactly zero off the mask and outside the product box (the refusal names the count of such samples and their share of `sum |a|^2`). The exponent budget reads the dense operator's bounds and names the crystal operator, the collar's crossing limit reads the route's transverse design, `propagator_mode="tabulate"` is refused on every crystal kind except under `LowStorageRungeKutta`, and statistics are refused by name until the crystal route defines them.
- A CUDA build of solprop-native runs the χ⁽²⁾ crystal route (SEP 8) on a device, as the CPU build runs it: a field grid (plane wave, line or Cartesian) under `RungeKutta()`, fixed or under a controller with or without weights, or under `LowStorageRungeKutta()`, whose propagators a device recomputes under `propagator_mode="auto"` and tabulates only under `"tabulate"`; the absorbers under either scheme, every statistic of the route, the boundary monitor, and a resumed run that continues its `absorbed_energy` account. Before it builds its workspace the backend refuses, by name and with both figures, a run whose march would not fit in the device's free memory. `CrystalReport.memory_device_march` (`Simulation.crystal_report()`) names the march counted against the device on a GPU build, for example "low-storage march with no propagator table", and is `None` on a CPU build, where `CrystalReport.memory` counts the march on the host. One CUDA build was compared with `numpy_ref` on an NVIDIA A40, within the bounds of the route's comparison cases: runs of fixed steps under both marches (fields, statistics, the account and the monitor), one weighted error norm per weighted case, and resumed starts from a record `numpy_ref` wrote. An adaptive march, weighted or not, a resumed start under the split-step temporal absorber and a resume from a record a CUDA run wrote were compared on CPU builds only. A HIP build still refuses the route by name when a run starts, naming a CPU or CUDA build of solprop-native or `backend="numpy_ref"`: its crystal kernels are compiled but have never run on a device. An envelope grid is refused on every native build, and no backend runs a multistep integrator on the route ([backends](docs/guide/free-space/crystals.md#backends)).
- The user manual gains a χ⁽²⁾ crystals page (SEP 8), [docs/guide/free-space/crystals.md](docs/guide/free-space/crystals.md): what the route solves, how a run is stated with `Simulation.from_crystal`, what each threshold decides (none has a default) and what the construction report gives beside it, what has been measured on the thresholds and the controller's tolerance (none of it a recommended value), the route's limits (the forward model, the omitted longitudinal feedback, no noise, symmetric tensors, no Kerr term, margins instead of padding, the admitted cone and the gauge's tilt limit, error control and per-bin weights, memory, the reference backend) and how its file is read. A tutorial runs type I second-harmonic generation in BBO on a line and compares the harmonic's walk-off with its closed form. The free-space, nonlinear, materials, grids, output, polarisation and stepper pages and the conventions page describe the crystal route.
- The interactive namespace `solprop.sol` gains the names a χ⁽²⁾ crystal session types (SEP 8): `CrystalMedium`, `CrystalOrientation`, `CrystalFrame`, `CrystalLaunch`, `CrystalThresholds`, `PlaneWaveGrid`, `crystal_phase_matching`, `cutoff_fraction_for_angle`, and `cone_report` with its `ConeReport`, and the readers of a crystal file, `crystal_field_map`, `rebuilt_field_map`, `laboratory_field`, `branch_amplitudes` and `crystal_statistic`, which `solprop.processing` now re-exports; and `PIController`, the step controller a crystal run must state.
- Add `solprop.crystal.optic_axes` and `check_no_degeneracy`, which refuses, by direction and frequency, a band and cone of wave normals in which the two forward branches of a crystal coincide, exempting from its birefringence refusal only the ordinary pair of a crystal stated uniaxial (`CrystalMedium.uniaxial`); and the order and sign rule of the branch tables, which makes them independent of the eigensolver's sign choices: `GAUGE_RULE`, `anchor_signs`, which makes the first component of an anchor field clearly above half its largest positive and refuses by name a field whose components up to that one lie within a stated tolerance of the threshold (so `(1, 0.5, 0.5)` is signed by `x`), and `apply_gauge`, which signs every sample against an anchor whose recorded `k_x` and `k_y` are exactly zero, takes the sample mask of `masked_branches` as `admitted` (samples off it are neither checked nor signed and come back unchanged), keeps the table's `omega`, `k_x` and `k_y`, and returns read-only copies. A sample whose field is too near orthogonal to the anchor's for its sign to be decided is refused with `solprop.exceptions.SignAmbiguityError`, a `CrystalError` that carries the offending `sample`, `branch` and `cosine` and survives pickling with them, so a refusal in a scan worker returns as itself (SEP 8).
- Add `kerr_cross_phase_rate` to `solprop.crystal`: the phase rate of a weak wave under a strong one of another frequency through the isotropic Kerr term, `w chi3 |a_p|^2 [|e_p|^2 |e|^2 + 2 (e_p . e)^2] / (4 c)` for the two waves' equal-flux branch fields, twice the self-phase rate for one field and a third of the parallel value for orthogonal fields (SEP 8).
- Add the isotropic Kerr term's closed forms to `solprop.crystal`: the Kerr index the term applies to one branch, `3 chi3 |e|^4 / (4 eps0 c)` for the branch's equal-flux field (`kerr_index`), larger by `1 / cos^4 rho` on an extraordinary branch tilted by the walk-off `rho` than the transverse value `n2 = 3 chi3 / (4 eps0 c n^2)` (`kerr_index_transverse`), and the self-phase rate at a given axial flux (`kerr_phase_rate`) (SEP 8).
- The crystal construction report (`Simulation.crystal_report()`) states a run's Kerr term: new fields `kerr_chi3` (m²/V²), `kerr_source` and `kerr_index`, the Kerr index the model applies to each forward branch (slow first, m²/W) at the grid's reference wavelength and normal incidence, `3 chi3 |e|^4 / (4 eps0 c)` of the branch's equal-flux field, which equals `3 chi3 / (4 eps0 c n^2)` for a transverse field and is larger by `1 / cos^4 rho` on an extraordinary branch. The printed report names the term an approximation to the crystal's anisotropic third-order response and says that this index is part of the model, while the feedback index beside it estimates what the forward model omits. The printed simulation and the run summary state `chi3` with its source in the medium row. A run without a Kerr term (`chi3` of `None` or `0.0`) prints as before.
- `Simulation.from_crystal` and `assemble_crystal` admit a medium with `chi3`: the run adds the isotropic, instantaneous Kerr term `P = eps0 chi3 (E.E) E` on the real three-component field to the χ⁽²⁾ source, an approximation to the crystal's anisotropic third-order response (SEP 8 section 4.10). Its products need more room than the quadratic ones, and both entry points refuse by name a fine grid whose Nyquist bin is not strictly above twice the highest active bin, and a `product_margin` of one half or more (`solprop.translate.crystal_assembly.kerr_support_refusal`, `solprop.crystal.thresholds.CUBIC_PRODUCT_LIMIT`). `chi3` and its source are part of the run's identity: a file is resumed only under the same value; `chi3=0.0` runs the fields of `chi3=None` but is a different stated input. The output's description of `medium.chi3` names the model, and the run summary's responses row names the Kerr term when the run holds one. The one-half rule applies on every kind, the plane wave included, where the margin is a stated threshold. `solprop.driver.crystal_record` refuses, naming both values, a medium whose `chi3` is not the coefficient the run's tables carry (`None` counting as `0.0`), so a record cannot state a Kerr term the run did not have.
- New `solprop.crystal.CrystalLaunch`: the light launched into a χ⁽²⁾ crystal, as beams on named branches (`ordinary`, `extraordinary`, `slow`, `fast`, or any branch label) or as laboratory x/y fields projected on the two forward branches, each normalised to its requested energy (J, J/m or J/m²) as the time-integrated axial Poynting flux; with tilt and displacement applied at the launch plane after `propz`, as `SpatialPulse` applies them (a negative `propz` puts the waist inside the crystal); the tilt is the internal wave-normal angle on every branch, the branch's transverse wavenumber `n_j(s) (omega / c) sin(tilt)` with `n_j(s)` its phase index along the requested wave normal `s`, in or out of a principal plane, and a tilt with no wave normal is refused; the launch is built as the free-space route builds `SpatialPulse`: what the grid and the mask cannot hold is zeroed and each member is then rescaled to its requested energy, each pulse of a `PulseSum` alone. Spectrum outside the active band is cut and not judged, except that a pulse of a sum with more than half of its energy there is refused (for measured data, a warning says when that hangs on light below a tenth of the peak spectral density, which may be noise or a colour); transverse content off the sample mask or beyond the product margin is refused above the launch budget in force, the larger of the stated `launch_budget` (default 0.0) and the rounding share `8 n_columns n_omega eps` that `SpatialPulse.build` allows in its nonpropagating columns, now `solprop.pulses.rounding_share`, with a remedy that names the cause: the product box or the sample mask. A member whose carrier lies outside the grid's frequency axis, which would alias, is refused by name, and so is one with no light on the sample mask in the product box or too little to scale to its request in floating point, a refusal that names the in-band energy and the request (on a line or Cartesian grid `SpatialPulse.build` refuses a beam with nothing in the band first, as a `PulseError`). On the plane wave a temporal pulse whose spectrum is not of one component, shape (1, 1, n_omega), is refused by name: polarisation is given by a branch member, or by laboratory fields with `jones=`. `solprop.translate.crystal_launch.crystal_launch_state` realises it on a run's grid, a field or an envelope grid, with that grid's energy weights (SEP 8 §5.2).
- The reference backend's memory ledger names the crystal route's buffers (SEP 8 section 6.8): the crystal pass's scratch, node buffers, projection and in-stage absorber term, and the route's held tables, operator and prefactor, every row named on every route and zero off a crystal route, where the generic pass's rows are now zero. A crystal problem's node chunk is sized by the pass's own buffers, `solprop.backends.node_chunk.crystal_node_bytes`, three field components wide, so an explicit node budget admits about five times the chunk the free route's inventory gave.
- Add the plane-wave analytic limits of χ⁽²⁾ mixing to `solprop.crystal`: the coupled-wave and second-harmonic equations (`coupled_wave_derivative`, `shg_derivative`), the undepleted sinc² law (`shg_undepleted_intensity`), the parametric gain coefficient (`opa_gain_coefficient`), the cascaded phase rate (`cascading_phase_rate`) and the coupling of three equal-flux branch fields through a laboratory tensor (`branch_coupling`) (SEP 8).
- Add the reference backend's off-mask diagnostic and energy functions for the crystal route (SEP 8 sections 4.4, 4.5 and V-E1): `CrystalPass.mask_shares` returns a `MaskShares` of where a state's nonlinear polarisation (quadratic, and cubic with a Kerr term) falls (below the active band, above it, in band off the sample mask, on the mask), computed on request only and per node chunk, never in a stage; `crystal_energy` returns a two-branch state's equal-flux energy (J, J/m or J/m^2) and `off_mask_energy` the energy the mask would remove from it; both refuse a state or weights whose shape does not match the tables' samples, naming the two shapes.
- The reference backend `numpy_ref` runs the crystal route with absorbers: the node collar and the temporal absorber, under either absorber scheme, act on the two branch amplitudes, and the sample mask of SEP 8 is applied wherever the other routes apply the active band (at load, after every accepted step, after the split temporal collar and on the in-stage absorber term), so content off the mask is exactly zero. `CrystalPass.absorber_term` returns the in-stage absorbers' term.
- Add `solprop.crystal.CrystalMedium` (the principal permittivities and χ⁽²⁾ tensor of a transparent birefringent crystal, validated once, with Kleinman symmetry enforced or its symmetric part taken on request) and `solprop.crystal.CrystalOrientation` (the rotation from the principal frame to the laboratory) (SEP 8).
- `Simulation.from_crystal` checks memory before it builds any table ([SEP 8](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0008-quadratic-crystal-optics.md) section 6.8): it refuses, by name, a run whose lower bound on held memory exceeds the machine's memory limit, stating the bound, the limit, the number of samples (transverse columns times frequency bins), the backend, the part held once translated and the two largest rows; where the backend was left at `"auto"`, the refusal says that this resolves to native and gives `numpy_ref`'s bound. The bound, `solprop.crystal.construction_memory` (a `ConstructionMemory`), counts only arrays the run holds whole at one time, so it never refuses a run that would fit; a bound equal to the limit is admitted. It takes `backend`, `integrator`, `device`, `n_t`, `n_to`, `propagators`, `node_chunk`, `kind` and `output_planes`, and adds to the 273 B per sample held once the run is translated (`ConstructionMemory.total`) the run record's axial wavenumbers, 16 B per sample on every backend (`record`), and the rows the march holds beside them (`run`); `bound` is the sum of the three. On `numpy_ref` the march is the stepper's registers and the nonlinear pass's scratch, 625 B per sample under a seven-stage Runge-Kutta pair and 401 B under the low-storage march, with, at each node of the pass's chunk, its twelve fine signals (`96 n_to` B on a field grid, `192 n_to` B on an envelope grid) and, on an envelope grid, the carrier, `16 n_to` B, counted once and not per node. On solprop-native's CPU build it is the march, scratch, field map and column mask, 867 B per sample under a seven-stage pair and, under the low-storage march, 515 B where it recomputes its propagator (`propagator_mode="recompute"`) and 547 B where it holds the table (`"tabulate"`, and `"auto"` on a CPU build; `propagators` is the count of table volumes, 0 or 1), with the pass's buffers and monitor rows at each node of the chunk. The node rows are counted once, at `node_chunk` (1 by default): the driver passes the chunk the backend will plan, read before translation from the grid's counts and the settings' node budget by `solprop.backends.node_chunk.crystal_planned_chunk`, the host plan `plan_node_chunk` makes. With no integrator given the function counts the least march the backend runs, the low-storage one without a table. On a CUDA build the march is counted against the device (a HIP build refuses the route by name before the check): construction holds the host to the 273 B per sample and the record's 16 B, and the native backend compares its own bound (its march, scratch, tables and column mask, 578 B per sample under a seven-stage pair, 226 B under the low-storage march without a table and 258 B with one, and the node rows at the node chunk it chose, counted once) with the device's free memory before it builds its workspace, and refuses a run that would not fit, naming both figures and the march counted. The reference backend's memory ledger has the row `crystal_split_transient`, the two arrays an accepted step's finish holds under the split-step absorber scheme (64 B per sample on a line or a Cartesian grid, and two short rows a column on the plane wave), zero without that scheme. Settings assigned to a built simulation are checked again against the limit construction read; that refusal says the assigned settings are refused and that the simulation can keep those it holds. The fields the output keeps, 32 B per sample a plane (`ConstructionMemory.output`; `ConstructionMemory.plane` is one plane's bytes and `with_output` adds them), are not part of `bound`, which stays the run's arrays: construction and the re-check of assigned settings do not know the output and compare the bound alone. The start of a run is the only place a run is refused for its output: `Simulation.run` (and only it: `run_problem` called directly is not checked) counts the output it is given, before it selects a backend, against the limit construction read, for the saved planes the run has left. A `MemoryOutput` holds every kept plane to the end of the run (`32 k` B per sample for `k` planes), one that does not take exported fields the plane being written as well, and a file, a callback or an output with its own `save` one plane where any plane left keeps its field; an output that keeps no field is counted with none. A run whose arrays fit and whose output does not is refused with its own message, naming the planes kept, what holds them and the figure, with the remedy of keeping fewer fields or writing to a file. A scan's point is counted by what the scan's capture holds, not by its builder's settings (a copy of each plane it selects and the plane being written; the plane being written alone where only a reduction reads the fields; nothing for a statistics-only scan, `run_scan`'s default), and a refused point's message suggests keeping fewer fields in the scan. The check is skipped when the limit is unknown: the operating system refuses the memory query, a CPU-slice environment variable it reads is malformed, or it returns 0 B or less (as SLURM's `--mem=0` can). The limit is `solprop.driver.executors.pool.memory_limit`, the least of the physical memory, the control group's limit and the SLURM allocation, which the scan pool's admission already used. `Simulation.crystal_report()` prints the bound, its `output` row and the limit construction checked against, or that the limit is unknown and why (`CrystalReport.memory`, `CrystalReport.memory_limit`, `CrystalReport.memory_unknown`), with `CrystalReport.saved_planes`, `kept_planes`, `output_refusal`, `memory_samples`, `memory_plane` and `memory_kept_fields` (what an in-memory output holds for these settings, which the run's start counts); where the run will refuse the settings' field planes, the report says why instead of raising. The bound is a lower bound: it leaves out the transients of translation and of the steps, the transforms' plans and the statistics. Translation peaks about 50 B per sample above the 273 B translated. solprop-native's CPU build uploads and releases a crystal problem's lowered tables before it allocates the march, so building its workspace does not hold them beside the march's views; measured on a CPU build through a plain `MemoryOutput`, a native run holds its bound plus 2.5 to 3.0 B per sample, and 32 B per sample for each saved plane that keeps its field ([crystals](docs/guide/free-space/crystals.md#backends)).
- Add `solprop.crystal.crystal_memory` and `CrystalMemory`: the bytes of each allocation of a crystal run on a line or Cartesian grid (state, tables, operator, stepper and nonlinear scratch), by the allocation arithmetic of SEP 8 section 6.8, with the operator at 96 B per transverse column and frequency bin (the operator and the coefficient arrays stored beside it), as a run holds it.
- Add `crystal_operator`, `crystal_prefactor` and `crystal_prefactor_values` to `solprop.translate.crystal` (SEP 8 section 6.4): the crystal route's dense linear operator, `-i (k_z - beta1 omega)` less half the transverse ramp's and spectral absorber's power rates on the branch mask, the real evanescent cap with the same rates off it in the active band and half the spectral rate outside the band, stored as a constant table (96 B per column and bin with its exact coefficients); and the nonlinear prefactor `-i omega crop / (2 eps0 c)` on the active band, held as a C-contiguous table broadcast over columns and branches (32 B per column and bin, and as much again for its copy in the compiled responses).
- Add `solprop.crystal`: plane-wave physics of birefringent χ⁽²⁾ crystals, and `solprop.exceptions.CrystalError`, which the package raises for every malformed value it refuses, complex arrays included (SEP 8).
- Add `solprop.backends.numpy_ref.crystal_pass.CrystalPass`, the reference backend's nonlinear pass for the crystal route: it synthesises the laboratory field from the two branch amplitudes, forms the quadratic polarisation on the fine time grid in chunks of nodes, and projects it back onto the branches with the same field map (SEP 8). The crystal route runs it on the reference backend.
- Add `solprop.crystal.crystal_phase_matching` and `PhaseMatch`: the angles at which a collinear three-wave process in a crystal is phase matched, with crossings, tangential zeros, zeros at an end of the interval and near misses reported by kind, and each wave's walk-off and group delay with the slope `mismatch_slope` and the curvature `mismatch_curvature` (rad/m per rad², which sets the angular acceptance at a noncritical zero) of the mismatch. The helper takes the crystal `length` (m) and a `tangential_fraction`, and classifies a zero as tangential within `tangential_fraction * pi / length`; a tolerance at or below the rounding bound of the mismatch is refused. `branches` is three root indices or three polarisation labels, `"ordinary"`/`"extraordinary"` in a uniaxial crystal or `"in_plane"`/`"out_of_plane"` in a principal plane of a biaxial one, which follow one wave through an optic axis, where root order swaps; a mixed or unknown triple, labels of the other family and labels off a principal plane of a biaxial crystal are refused. Each `PhaseMatch` reports the root index of each wave at its angle in `branches` and the labels as requested in `PhaseMatch.labels` (`None` for root indices) (SEP 8).
- New `solprop.crystal.magnetic_map` and `axial_flux_density`: the magnetic field of an equal-flux branch from its electric field and axial wavenumber, and the axial Poynting flux.
- New `solprop.processing.crystal`: reads a crystal file's stored field map and returns laboratory fields, rebuilds the map under its recorded gauge rule as a check, and returns a stored statistic against `z`; every other reader refuses a crystal file by name, saying what it reads that a crystal file lacks (SEP 8 §5.6).
- A crystal run records the mask diagnostic, relative to the energy on the admitted samples, and the share of branch energy outside the product box, and its boundary monitor reads the equal-flux power (SEP 8 §6.5, §6.7).
- A crystal run records intensities and beam widths from the synthesised real-space axial Poynting flux (SEP 8 §6.5).
- `Simulation.crystal_report()` states what a crystal run's construction found, each reading beside the threshold the caller stated: the estimate of the omitted 2ω self-phase per branch in m^2/W, the longitudinal feedback plus the backward-harmonic cascade, with both parts and a note, one whole sentence a line, on the limit it holds in (normal incidence, an estimate and not an error bar, and the rectified part's factor 2 ε_zz(2ω)/ε_zz(0) times the longitudinal part, computed when `static_permittivity_zz` is stated); the degeneracy cone, each optic axis's angle and clearance, each branch's reach under the mask, the least forward index at normal incidence, and the cutoff fraction or spacing that would clear the nearest axis; the gauge's tilt limit; the least birefringence; the admitted share of the band; the launch's removed share and 2 × 2 condition number; and, given `phase_matching=`, the phase-matching angles over the run's length (SEP 8 §4.6, §5.4, §5.6). It reads the run's own branch tables and builds none of its own; a summary line is logged at construction. A cone refusal no longer offers a cutoff fraction at or above the least forward index, which would leave bins of the band with no sample on the mask.
- The route defaults gain a `"crystal"` row (SEP 8): the Runge–Kutta march, the split temporal collar, noise refused, and no default tolerance, so `default_controller("crystal")` and `default_rtol("crystal")` refuse by name until one is qualified (SEP 8 Q9), and `describe_default("crystal", "rtol")` answers `None` with the reason; `RouteDefaults.rtol` and `.atol` may be `None`. A `PlaneWaveGrid` given to `Simulation.from_free`, `prop_free`, `Simulation.from_planar` or `prop_planar` is refused by name (`DriverError`, pointing to `Simulation.from_crystal`) before any other check, instead of failing with an `AttributeError`; given to `Simulation` itself as `spatial_grid`, it is refused instead of being accepted and failing at translation.
- A fourth route variant, `CrystalRoute`, carries a second-order crystal problem across the kernel contract on the plane wave, a line or a Cartesian grid, with its leaf `CrystalTables` (the branch field map on the sample mask, the transverse wavevector of each column, the laboratory tensor, the rates, the frame and its anchor, the gauge rule and the thresholds) and `plane_wave_transform`, the plane wave's one-node transform. Both backends execute the route: `numpy_ref` on field and envelope grids, and `native` on field grids, on its CPU build and its CUDA build (SEP 8 §6.5).
- A crystal simulation prints and summarises itself as a crystal: its kind, columns and two forward branches, the medium, the orientation as wave-normal angles, the frame, the launch's members with the unit their energies are read in, the thresholds as stated, the mask-share warning level and, on a line or Cartesian grid, the transverse boundary, with no mode count and no transverse-edge row. A crystal run resumes from its file on every kind, the plane wave included, and continues its absorbed-energy account from the file's last outcome (a run that fails records with the state it falls back to the account the file holds there, or none, so no step is charged twice, and a resume is refused when the account is recorded at another `z` than the field it continues from), so a run of fixed steps resumed from a saved plane agrees with the unbroken run to rounding, and on `numpy_ref` under a Runge–Kutta pair equals it to the bit; a resume under another mask-share warning level than the file records is refused by name, and a boundary check asking for a transverse edge (`transverse_budget`) is refused on the crystal route, whose monitor watches the time window's edges only (SEP 8 §6.5, §6.6). Settings assigned to a crystal simulation are resolved as `from_crystal` resolves its own, statistics, collars, integrator and transverse boundary included, so they give the same record and run as the same settings passed to the constructor. `metadata_for(problem, request, grid)` given a crystal problem without its record derives the record `Simulation.metadata` writes; a crystal problem no simulation translated, or a grid other than the one it was translated on, is refused by name, and `run_problem` refuses, before writing, a crystal problem beside another basis's record and a crystal record beside another route's problem. A local scan on a device build runs each crystal point on its own backend. A crystal whose indices come from optmat has its models recorded in the run's material manifest, and its translation runs in the run's material context.
- A crystal run records its energy, per-branch energy and spectra, and windowed and regional spectra on `numpy_ref` (SEP 8 §6.5).
- The crystal route admits the statistics of SEP 8 §6.5 and refuses every other one by name; a custom absorber rate is refused on it (loss is out of scope, #957).
- Add `solprop.translate.crystal`, which builds a crystal run's branch tables on its grid (SEP 8 sections 6.3 and 6.4): `branch_tiles` checks the band and the `degeneracy_cone` of the whole stored grid (bounded by the principal indices on the band samples and on every active bin, `omega_bins`) for degeneracies before any branch is solved, then solves, masks and gauges the two forward branches of every transverse column, at its physical wavevector `crystal_columns` (the negative of the stored one), and every active bin, in tiles of whole columns whose size changes the memory held but not the tables; with `product_box`, the columns within the product margin whose integer DFT index `j` also satisfies `3|j| < N` on each transverse axis, so that the two-thirds limit is strict and no quadratic product folds back into the box (`CrystalTables` refuses a box that breaks the rule), and `anchor_bin`, the active bin nearest the frame's frequency, which refuses a frequency outside the active band.
- Add `solprop.crystal.CrystalThresholds`, every threshold of SEP 8 Appendix E that a crystal run's translation uses (cutoff fraction, separation margin, angular margin, birefringence tolerance, band sampling, anchor sign tolerance, sign ambiguity bound and transverse product margin), each a required field with no default and refused by name outside its range, with keyword views for `masked_branches`, `apply_gauge` and `check_no_degeneracy`; and `CrystalFrame` with `frame_group_delay`, the reference of a crystal run's moving frame, either a branch (named by polarisation label or root order) at a vacuum wavelength, whose group delay per length is the centred difference of its axial root at normal incidence, or a group delay per length given directly; a polarisation-label frame in a biaxial crystal cut along a principal axis names its principal plane by `plane_normal_axis` (SEP 8).
- A crystal run records its peak power per branch and in total from the synthesised axial Poynting flux, and the branch-diagonal analytic flux (SEP 8 §6.5).
- New `solprop.nonlinear.quadratic.contract_quadratic_envelope` and `contract_cubic_envelope`: the χ⁽²⁾ and isotropic Kerr products of a complex envelope `A` about a carrier `c = exp(+i omega0 t)` (SEP 8 section 4.9), every term of the real field's product with its power of the carrier: `(1/2) Q(A, A) c + Q_s(A, A*) c*`, and `(eps0 chi3 / 4) [(A.A) A c^2 + G + conj(G) c*^2]` with `G = (A.A) A* + 2 (A.A*) A`, the two carrier groups optional (`harmonics=False`). The quadratic core overwrites `out` and the cubic one adds into it; an `out` that overlaps the input is refused. New `solprop.translate.crystal_envelope` holds the frequency lattice (`carrier_lattice`, `moved_grid`, the integer-built `carrier_samples`), the collar qualification (`collar_qualifies`) and the envelope grid's temporal rules (`envelope_support_refusal`, `kerr_harmonics_on_band`, `skipped_terms`). `solprop.backends.node_chunk.crystal_node_bytes` takes the grid kind: 288 `n_to` B per node on an envelope grid. `assemble_crystal` admits an envelope grid whose carrier lies on the lattice, with the collar, absorber and temporal rules `from_crystal` applies; its keyword `unqualified_envelope=True`, which the driver never sets, lifts the lattice, collar and absorber conditions for a measurement, on which the temporal rules are necessary, not sufficient.
- `Simulation.from_crystal` runs on an `EnvelopeGrid` on the reference backend (SEP 8 sections 4.9 and 5.5). Construction moves the grid's carrier to the nearest bin of the frequency lattice `2 pi / T`, by at most half a bin (a tie goes to the even bin), and builds the run on the moved grid: `simulation.grid` is that grid, the construction report prints the requested and used carriers, the shift and the bin (`CrystalReport.requested_reference_wavelength`, `carrier_shift`, `carrier_bin`, `bin_spacing`, beside `fine_samples`, `band_bins`, `skipped_terms` and `left_out`), and the file stores them in the unkeyed group `/crystal/carrier`, whose `requested_reference_wavelength` is the reference wavelength of the grid the run was built from; a grid already on the lattice is reported as not moved, and the report's repr ends with the move or "carrier on bin m as requested". The default frame and the launch stay at the requested carrier. A `CrystalSpec` whose `requested_grid` is not the grid the run's grid was moved from, or that has one on a field grid, is refused with `DriverError` (parameter `crystal`), naming both reference wavelengths and each field in which the moved request and the run's grid differ, with its two values. An absorber given explicitly (the keyword, in the settings, or in settings assigned later) is kept as given when the carrier does not move. When it moves, the absorber's collar is identified by the length that fits its spectral rate: the moved grid's collar is kept, and one that `solprop.boundaries.absorber` or `no_absorber` built on the requested grid, scaled or not, is rebuilt on the moved grid at that length with its temporal rates; any other, a `custom_absorber` built on the requested grid or a rate that is no collar of either grid, is refused by name before any table is built, naming `custom_absorber(solprop.translate.crystal_envelope.moved_grid(grid), rate, collar=...)` as the way to give a rate of one's own. An envelope grid needs a temporal collar of at least 0.1 of the window on each side (`QUALIFIED_COLLAR_FRACTION`), a temporal absorber (a grid whose temporal collar spans fewer than 4 coarse samples per edge, which cannot hold one, is refused as `grid` with a longer time window as the remedy), and a fine grid of more than `2h - l` samples, and of more than `3h - l` with a Kerr term whose groups at twice the carrier are formed, `l` and `h` the active band's lowest and highest bins in absolute frequency; each is refused by name before any table is built, the last with an `ffac` that admits the grid when built with no `dt` (about `ffac=7` meets it on the grids scanned; `thg=True` meets the χ⁽²⁾ rule on all of them and the Kerr rule on 93 of 108). The Kerr term forms the third harmonic and the doubly conjugated group, and skips both, saying so in the report, when the band spans less than a factor of 3; the report then says what the mask diagnostic's shares above and below the band leave out. Eleven statistics are refused on an envelope grid (`solprop.stats.catalogue.CRYSTAL_ENVELOPE_REFUSED`; `crystal_refusal` takes the grid kind and raises `GridError` for a kind other than `"field"` or `"envelope"`), the defaults are `energy`, `branch_energy`, `mask_shares` and `product_margin_share` (the report's *left out* row names the dropped defaults when a run takes them), no boundary monitor runs and a boundary check other than the default is refused; a file's capability statement follows its grid kind. The memory check adds one envelope node of the pass and the carrier, and its refusal names a smaller `ffac` among the remedies. The file's synthesis recipe for an envelope grid is `solprop.driver.crystal_record.ENVELOPE_SYNTHESIS_RECIPE`, with the carrier `omega0` and its sign, and new `solprop.processing.crystal.requested_frame_wavelength` (also in `solprop.processing` and `solprop.sol`) returns the record's `frame/wavelength`, the frame an envelope run was built with, to rebuild it from its file's grid with `frame=CrystalFrame.branch(label, wavelength=..., plane_normal_axis=...)`; the value holds over a chain of rebuilds, a direct frame is refused with `OutputError`, and a field grid's record gives `None`. The configuration hash holds the frame, so a rebuild with the default frame does not resume. `OutputCapabilities.refused` is documented by grid kind.
- New `Simulation.from_crystal`: a χ⁽²⁾ crystal run on a plane wave (`PlaneWaveGrid`, energies in J/m²), a line (`LineGrid`, J/m) or a Cartesian grid (`FreeGrid`, J), from a `CrystalMedium`, its `CrystalOrientation` and a `CrystalLaunch`, on the reference backend with a stated controller. Its thresholds and mask-share warning level have no default (SEP 8 Appendix E is open); the launch budget defaults to the free-space route's rounding level, and the frame to the branch of a one-member launch. The realised launch is part of the run's configuration and so of its identity: the budget in force and each branch's share of the launched energy, rounded to six decimal places, so a file written under another budget in force, or launched on the other branch, does not resume. A `CrystalSpec` copied with `dataclasses.replace` whose launch, grid, space, medium, orientation, frame, thresholds or budget differ from those its launch was realised from, or a simulation built on it with another time grid, realises the launch again as `from_crystal` would, with the stated budget unless the copy replaced it; a copy keeps a defaulted frame, so a copy that changes the launch's label or the grid's carrier needs its frame replaced too. Every setting the crystal route does not take is refused by name before any table is built, the polarisation taper among them, and so are settings resolved for another route and a medium, orientation, thresholds, settings or frame of the wrong type. The launch budget is any real number in [0, 1), checked by one rule in the driver and the launch. A launch refused for an optic axis inside the grid's degeneracy cone names the cone and the cutoff fraction or spacing that would clear it, which `solprop.driver.routes.crystal.cone_report` and `solprop.driver.routes.crystal.cutoff_fraction_for_angle` compute from the principal indices on the band samples and on every active bin, as the run's cone is bounded (SEP 8 §5).
- `solprop.pulses` gains `beam_is_moved` and `reaches_window_edge`, the checks `SpatialPulse` makes before and after it moves a displaced or tilted beam, so another launch refuses the same beam where `SpatialPulse` would, and `rounding_share`, the share of a beam's norm `SpatialPulse.build` allows in columns that do not propagate; `solprop.stats.catalogue.crystal_only_refusal` and `solprop.crystal.thresholds.PRODUCT_LIMIT` are public. `SpatialPulse` is unchanged.
- Add `solprop.crystal.longitudinal_feedback_index`: for a pump on each forward branch at normal incidence, the nonlinear index (m²/W, never positive) equivalent to the 2ω self-phase the forward model omits, returned as a `FeedbackIndex` of the total and its two parts: the driven longitudinal second-harmonic field mixing back into the polarisation, and the driven backward second-harmonic waves mixing back, `-Σ_m G_m² / (ε0 c (n_1 + n_2m))` with `G_m` the harmonic polarisation projected on the backward branch `m` (SEP 8 sections 4.6 and 5.6). It is checked against the Maxwell slab reference, less the forward coupled waves, on a 3m-form model tensor at type I phase matching in BBO (where the cascade is 3.2 times the longitudinal part) and on random Kleinman tensors. It is an estimate at normal incidence, not an error bar: the rectified field, the cross terms between the branches, the feedback on the harmonic and nonzero transverse wavevectors are not in it.
- Add `solprop.crystal.masked_branches` and `MaskedBranches`, which decide the sample mask of a crystal per sample, where `forward_branches` refuses the whole batch if any sample has an evanescent forward root or a separation below the margin: the forward branches where a sample is on the mask, exactly zero roots and fields where it is not, and the reason of each sample (`BRANCH_ADMITTED`, `BRANCH_EVANESCENT`, `BRANCH_BELOW_CUTOFF`, `BRANCH_CROWDED`), with the cutoff fraction and the separation margin stated by the caller. A forward-flux root with a negative `k_z` is off the mask at every cutoff fraction (SEP 8).
- solprop-native's CPU build and its CUDA build run three more parts of the χ⁽²⁾ crystal route (SEP 8) on a field grid, each compared with `numpy_ref`. The low-storage march, `LowStorageRungeKutta()`, with each `propagator_mode`: `"tabulate"` holds one table of exp(hD/2), built again when the step changes, `"recompute"` forms the factor in each pass, and `"auto"` tabulates on a CPU build and recomputes on a CUDA build, which holds the table only under `"tabulate"`. A weighted step controller, `PIController(weights=...)` with the weights of `band_weights`, under `RungeKutta()`; under the low-storage march, which forms no error norm, a controller's weights are accepted and change nothing, as on `numpy_ref`. And a resumed run that keeps the `absorbed_energy` account: the backend restores the record the file holds at its last plane, a file either backend wrote resumes on the other (compared on a CPU build; a CUDA build was compared resuming from a record `numpy_ref` wrote), and a file with no record is refused on both with one message. A resumed run of fixed steps agrees with the unbroken run to rounding on native; it is the unbroken run to the bit only under the low-storage march, on a CPU build with the same FFT plans. A crystal run left at `backend="auto"` with the default statistics therefore resumes as it was built, on native. On this route native still refuses by name an envelope grid and a HIP build, and no backend runs a multistep integrator on it ([backends](docs/guide/free-space/crystals.md#backends)).
- solprop-native's CPU build and its CUDA build execute the crystal route (SEP 8) when a backend is handed an assembled crystal problem, on field grids on the plane wave, a line and a Cartesian grid: the Runge-Kutta stage with the χ⁽²⁾ contraction and the isotropic Kerr term, the node collar, and the temporal absorber inside the stage or as a split step after each accepted step, at a fixed schedule or under a step controller, compared with `numpy_ref` at one evaluation, one step and a short schedule. It refuses by name what it does not yet run on this route: an envelope grid, a device build other than CUDA (a HIP build, whose crystal kernels are compiled but have never run on a device), a multistep integrator, dense output and a phase-plane lattice.
- The reference backend `numpy_ref` executes the crystal route on the plane wave, a line and a Cartesian grid: each stage evaluates the quadratic source through the crystal pass, `propagator_mode="auto"` recomputes the exponentials under the Runge-Kutta tableaux (the low-storage march keeps its one held volume), and an export of a crystal state makes no power conversion. It refuses a multistep integrator on this route by name (SEP 8).
- New `solprop.grid.PlaneWaveGrid`, the plane-wave transverse grid: one column at zero transverse wavevector with unit weight, so energies on it are fluences in J/m² and powers intensities in W/m² (`transverse_measure == "per_unit_area"`, the new literal `PlaneWaveMeasure`). It is not a `FreeGrid` or a `LineGrid` and has no real-space axis or collar (SEP 8).
- Add `solprop.nonlinear.contract_quadratic`, the unchecked core of `quadratic_polarisation` for a field with its three components on axis -2 and time last, and the reference backend pass `apply_sample_mask`, which zeroes a two-branch crystal state off its per-column admitted samples (SEP 8). `quadratic_polarisation` keeps its signature and checks; its results may differ in the last bit.
- Add `solprop.crystal.tensor` (contraction, rotation and Kleinman symmetry of a χ⁽²⁾ tensor) and `solprop.nonlinear.quadratic` (the instantaneous quadratic and isotropic Kerr polarisations of a three-component field) (SEP 8).
- Add `solprop.crystal.CrystalMedium.uniaxial`, which builds a uniaxial crystal from its ordinary and extraordinary index models with its optic axis along principal axis 3, and `CrystalMedium.optic_class` ("biaxial", "uniaxial" or "isotropic"), read from which index models are the same object. `check_no_degeneracy` exempts from its birefringence refusal only the ordinary pair of a medium whose `optic_class` is "uniaxial": two distinct but equal index models on principal axes 1 and 2 are refused, with a message that points to `CrystalMedium.uniaxial` (SEP 8).
- `solprop.coupling.Attenuator(transmission)` takes a power fraction T, a number or a function of frequency, from every sample of a plane, and reports the rest as its loss: a neutral filter, or one output of a beam splitter, whose outputs are two calls with T and 1 - T (SEP 62 section 5.5).
- `transport` and its elements take a field plane on a `LineGrid`, uniform in y, with every energy per metre of y (J/m): `FreeSpace` on the plane's own grid or onto another line, with a one-dimensional Fresnel kernel, `ThinLens`, `Aperture`, `Alignment` in x, `Mirror`, `PolarisationTransform`, `PlanarInterface` and `SpectralTransfer`. An element that would end the uniformity in y is refused. `FieldPlane.from_analytic` samples an analytic field on a line, and the reports of `couple`, `transport` and `regrid` have a new field `energy_unit`, J/m for a line plane, and print it. A `TransportReport` and a `RegridReport` now print as a short account of the energies, and a line plane prints as `line`. `Aperture(shape="slit", extent=D_x)` is a slit on a line or Cartesian plane; a hard one reports its `realised_width` on the grid and issues a `SlitWidthWarning` where that is more than 5 % off the width asked for, a soft one issues it where the light its nodes pass is as far off its profile's, and the hard slit's edges are half-open, so that a width of whole spacings keeps that many nodes at any centre. `ThinLens(axis="x")` and `ThinLens(axis="y")` are cylindrical lenses that focus along that axis (SEP 62 section 5.5). On the same time samples `regrid` now keeps a modal plane's profiles where they cover its light. The new field `PlaneMetric.covered` records where a guide's Gram was evaluated.
- `PlanarInterface(first, second, model=...)`: `"fresnel"` applies the exact s and p coefficients to each plane wave of a Cartesian or line plane, total reflection included, and `"reflectionless"` refracts each wave at equal flux. The default, `"normal"`, keeps the normal-incidence coefficient and now issues an `ObliqueInterfaceWarning` where its error, estimated from the energies of the s and p parts of every plane wave, exceeds 1 % of the input. A medium is refused by its absorption averaged over the incident light, at most 1e-4, where any absorption in any bin was refused before, so fused silica from its index model is accepted (SEP 62 sections 4.3 and 4.4).
- `FreeSpace` with an `output=` grid reports `output_folded_share`, the share of the energy in waves too steep for that grid's spacing. An angular output issues an `OutputSpacingWarning` above 1e-4: the light was read at another angle on such a grid, without notice. The warning names the spacing that holds it. The propagated field is unchanged (SEP 62 section 5.5).
- A run on a general guide with channels present over part of the band (SEP 55) cuts a
  named-channel launch to each channel's band and warns of what it removed
  (`ChannelSupportWarning`), refusing a launch with nothing left. It refuses an input
  (`with_input`, or a problem's initial field) that holds light where a channel is
  absent, projects a coupled beam onto the channels present at each bin, and cuts its
  shot-noise draw to the bands after drawing. It records the new `edge_energy` statistic,
  each channel's energy in its edge band (`StatsSpec.edge_bands`, `edge_labels` and
  `edge_threshold`; `solprop.modes.guide.edge_bands`, `EDGE_BAND_WIDTH`,
  `EDGE_WARNING_FRACTION`), and warns once per channel with `ChannelEdgeWarning` when the
  band holds more than 1e-3 of a plane's energy.
- A general modal guide can carry each channel over only the part of the band where its
  provider certifies it (SEP 55). `ModalGuide.from_provider` and `ModalGuide.on_grid` take
  `cutoff="drop"` (the default) or `"refuse"`, and `limits=`, a mapping from a channel's
  label to a frequency in rad/s that raises its limit. A provider that can report a
  partial set is a `PartialModalProvider`; `GradedIndexProvider.solve_partial` ends the
  valid block at the first channel below cutoff or above the tail floor, where `solve`
  still refuses it. A table interpolates each channel over its own knots
  (`DenseModalTable.supports`, `limits` and `channel_valid`, `channel_supports`,
  `raised_supports`), each channel reports its band as `ProviderChannelMode.support`, and
  a guide that drops a channel warns when it is built (`ChannelSupportWarning`) and
  reports each limit with its tail fraction and the Gram defect above it
  (`ChannelLimit`, in `ModalSampling.limit_report` and the printed guide). `masked_sample`
  makes channels of a sample absent. Recipes take `cutoff` and `limits` on
  `ModalGuide.on_grid`.
- `solprop.modes.graded_index.radial_profile` and `PowerLawPermittivity.profile` evaluate a
  radial law over many frequencies at once. A general modal input port uses them for its
  weak-guidance contrast. On a measured glass, building a 3 920-bin graded-index guide
  is 64 s of 248 s faster on an Intel Xeon Gold 6240 (SEP 55).
- The radial, Cartesian and line free-space routes take a weak transverse index profile
  (SEP 57): `SpatialMedium(..., profile=)` with a `PowerLawProfile` (a graded-index fibre,
  or a graded slab on a `LineGrid`) or a `SeparableProfile`, from the new module
  `solprop.transverse_profile`. The profile enters through its local wavenumber, applied
  as phase multiplications on a lattice of planes along z (Chin and Chen's algorithm 4A,
  gradient-corrected), and a small obliquity remainder carried in the stages, so every mode
  the grid resolves propagates, bound or not, and any launch the grid resolves can be made.
  `SimulationSettings(index_planes=)` sets the planes' spacing; by default it is a fortieth
  of the guide's shortest ray period. A run with a profile steps with `RungeKutta()` by
  default on every grid (the new `"radial guide"` and `"free guide"` rows of the defaults
  table), refuses `Multistep()`, `interpolate_planes` and `step_planes`, and gives
  `LowStorageRungeKutta()` the lattice's intervals as its schedule when none is given.
  Both backends run it on the CPU. A recipe may give `index_planes`; recipe format 1 holds no
  profile, so a run with one is built in Python. A line grid takes a power law centred on
  y = 0 only, and a separable profile's section there.
- solprop-native runs a transverse index profile (SEP 57) on its CPU and device builds:
  the phase planes as an event of the Runge-Kutta and low-storage marches, landed on and
  applied at the lattice's planes, and the obliquity remainder in every stage, on the radial,
  Cartesian and line grids, matching `numpy_ref` to rounding. A taper (a power law whose
  radius and contrast vary along the fibre) runs too: each plane forms its own phase from
  its two numbers, and the remainder takes its interval's centre profile. Snapshots, stops
  and the periodic statistics wait for a unit's boundary, and a run that fails inside a
  unit writes no checkpoint there. The low-storage march on a Cartesian or line grid
  refuses a response, an in-stage absorber and a profile together (three in-stage terms).
- A transverse index profile may vary along z (SEP 57): `PowerLawProfile`'s `radius` and
  `contrast` each take a `ZProfile`, which makes a taper. The lattice of phase planes
  follows the profile, its units as long as a fortieth of the local ray period; each plane
  reads the profile at its own position and the remainder at the centre of its interval.
  The light a changing index reflects is bounded by the routes' adiabatic certificate on
  the local wavenumber at every point of the grid, recorded with the run, and a taper beyond
  `adiabatic_accuracy` is refused. The kernel seam gains `RunRequest.profile_path`, the
  taper's radius and contrast at each plane and each interval's centre.
- `TDSEAtomicWindow` gains `continuation`. `"escaped_electrons"` continues the current of the electrons freed inside the atomic window after it: the source adds the plasma current of the provider's escaped norm, held from the window's last sample, driven by the field after the window (SEP 60). The default, `None`, resolves to `"escaped_electrons"` for argon TDCIS, helium haCC and the SAE model, and to `"none"`, the held source, for a coupled-channel basis in the velocity gauge or with a gauge radius below the fourth radial edge, which cannot form the term. Results at `"none"` are unchanged. On single atomic calls with argon TDCIS, helium haCC(1) and the SAE research configuration the term brings a 60 fs window's source within 0.5% of a 90 fs window's over the band, where the held source is 11 to 12% away; on a drive with no ultraviolet of its own it does not change the ultraviolet. In propagations it lowers the difference between the exit spectra of a 60 fs and an 80 fs window from 19% to 1.2% for argon, and for the two helium models it leaves the difference between 60 and 100 fs windows below the step controller's noise. It needs a provider that returns the escaped norm and its radius with its currents: a Pyroraptor built from source at or after the commit that added them, since no release has them yet. A provider without them is refused when the run is prepared, except for the single-active-electron model with a raw response archive of full records, which hold the norm already. `TDSEGasResponse.escape_radius` gives the radius a basis implies. The last-evaluation diagnostic gains a `continuation` entry with the term's norm, an alias diagnostic and per-node diagnostics of the term's assumptions. A window that ends inside the pulse (`late_field_peak` above 0.25 in an evaluation) or while electrons are still leaving (`norm_rise` above 0.008 as a mean over the nodes, weighted by their escaped norm, and over the last 128 evaluations) raises a `TDSEContinuationWarning` once per run and is recorded under `continuation.flags` of the execution metadata, where `continuation.norm_rise` holds the present mean. The TDSE archive stores the escaped norm, its radius and the per-node record for a continued source.
- Added a tutorial on `LinearPlate`: a translating-wedge interferometer made of three MgF₂ plates and a polariser, with the delay and phase between its two replicas checked against closed forms and the pulse's spectrum recovered from the interferogram.

### Changed

- The native crystal route on a GPU build moves its stage input, finish and low-storage
  input between the state and the plane-major scratch in tiles held in team scratch, over
  the live bins only, and adds each stage into the step's solution and error as it writes
  it instead of in a pass of its own. Results agree within their rounding budgets.
- The crystal route's tables gain the flag `CrystalTables.handed_over`, and `assemble_crystal` the argument `handed_over`, both `False` by default: a launch that holds a state handed over from an earlier stage is held to the sample mask alone, not to the product box. Nothing that runs changes (SEP 62 section 4.8).
- The native crystal route's node pass and in-stage absorber term transform, pack and crop
  only the frequency planes that some transverse column admits (the run of bins the sample
  mask spans), and so does the split step's write-back and forward transform when no
  absorbed-energy account is held (the account reads the volumes off the mask), leaving
  results unchanged within their rounding budgets.
- The native crystal route on a CPU build runs its node pass, in-stage absorber term and
  mask diagnostic in per-thread blocks of nodes sized to the core's L2 cache, each block
  taken through every stage on its own thread, and packs and crops the plane-major scratch
  a contiguous run of nodes at a time: less buffer memory and fewer passes over it, with
  results unchanged within their rounding budgets. The blocks shrink to fit the node chunk;
  a problem with fewer nodes than threads, or a chunk smaller than the threads, keeps the
  chunked pass. The blocks are decided once from the problem's extents, the process's
  thread count and the cache, and the driver's memory check counts the node buffers
  the pass will hold.
  The node blocks plan one transform pair, shared by a short last block and the absorber
  term, and the forward transverse transform over every frequency plane (made only when
  the mask leaves a plane dead) is no longer measured, which shortens the backend's
  construction.
- The native crystal route's stage input and finish (and their absorbing forms and the
  low-storage pass) run on the CPU build in tiles of transverse nodes and frequency bins
  over the live bins, with vectorised propagators, skipping runs of bins outside the sample
  mask, reusing the step's propagator between stages and taking the finish's propagator as
  the conjugate of the input's on lossless dispersion. Results agree with the earlier kernels
  within a few ulp a sample; the low-storage march's reductions now depend on the thread
  count within the documented rounding allowance.
- Building a χ⁽²⁾ crystal run's branch tables, most of the time to construct `Simulation.from_crystal`, now uses the threads of solprop's budget (`SOLPROP_THREADS`). On eight cores the tables of a 64 × 64 grid took 0.5 s instead of 2.8 s, with less memory for the intermediates. The tables are the same to rounding.
- A GPU run sizes its transforms' work area and its automatic node chunk from the memory
  left after the state, the march's registers and the transverse scratch; the chunk took a
  quarter of the free memory before any of them existed, and an explicit `node_budget` is
  unchanged. On a Cartesian grid the transverse planes are transformed a slab at a time
  where the whole batch's work area would pass an eighth of what is left: on an NVIDIA
  device that area is a full state at some plane sizes (768 and 1000 points a side among
  them), and the slabs give the same numbers in less memory at the same speed. Free
  space's three-dimensional Kerr transform is held only where its work area fits. The
  backend ledger names the work area in a new row, `transform_work`, which
  `fft_plan_device_growth` no longer includes, and the in-stage absorber's chunk buffers
  are held only with an in-stage absorber (#991).
- An envelope grid built without third harmonic is oversampled by default (SEP 59):
  `ffac` is 4
  (`solprop.grid.ENVELOPE_FFAC`) where it was 2, and its coarse grid, which holds the
  state, is cropped from a fine grid twice its size, the path `thg=True` grids already
  take. A cubic response's products of the active band `[a, b]` reach `[2a - b, 2b - a]`;
  with coincident grids those beyond the fine grid's ends wrapped back into the band,
  creating or destroying energy wherever the spectrum filled the window (a supercontinuum
  reaching both ends of its band gained energy steadily in the blue). They no longer can:
  the fine period is at least `2 (b - a)` for every band (`solprop.grid.alias_free_ffac`
  gives the least `ffac` for a given band, between 2 and 4). The grid is alias free for a
  cubic response only: the envelope plasma source, whose rate is not a polynomial, and a
  quintic term alias less than before but still alias. The state still holds the
  window's bins, and usually the same grid as before: with `fft_size="auto"` the size
  chooser now prices the doubled fine transform too and can round the coarse size
  differently (`(400 nm, 2 um)` about 1550 nm over 1 ps takes 1728 bins instead of 1600),
  so a sampled input spectrum should be built on the grid it is run on. The nonlinear
  response's temporal transforms are twice as long, and so is the nonlinear
  stage's working memory (its per-column scratch rows, not the state); on CUDA and HIP a
  free-space envelope Kerr run no longer takes the single rank-3 transform, which needs
  coincident grids, but separate transverse and temporal ones. A run's results change
  where its spectrum reached the window's edges, and its nonlinear stage costs more.
  `ffac=2` reproduces the earlier grids, and so does an explicit `ffac` between 2 and 4,
  whose coarse grid is still the fine one (the coarse size must be a whole fraction of the
  fine size, half or less, to crop). An explicit `ffac` of 4 or more without third harmonic
  now crops the coarse grid from the fine one, where it used to make the state as large as
  the fine grid. The coarse time axis of every grid is now taken from the fine one, every
  `n_to / n_t`-th sample: the two coincide exactly for any ratio, where a crop by three
  (an explicit `ffac` of 6, say) had left them an ulp apart; grids whose ratio is a power
  of two are unchanged bit for bit.
- On an NVIDIA GA10x device (compute capability 8.6, such as the A40), the native backend
  now transforms every large batch of even-length real rows as half-length complex rows
  through one batched complex transform, instead of cuFFT's real transforms, which are
  slower there; every route's real-row transforms take it, and results agree to rounding.
- Building a Cartesian `SpatialPulse` launch takes about 1.8 times the field's memory on
  the host, where it took about four times. Its normalising sum is now formed block by
  block, so a launch differs from an earlier version's at the level of rounding (#991).
- A free-space run's nonlinear source is switched off smoothly beyond a nonlinear
  aperture, 45° in the medium by default (SEP 59): a propagating column with
  `Re k_z < a = cos(aperture) sqrt(Re k²)` has its prefactor `-i ω²/(2 ε0 c² Re k_z)`
  multiplied by the smooth step `x²(3 − 2x)`, `x = Re k_z / a`, which is one with zero
  slope at the edge and zero at grazing incidence, so no column's source exceeds
  `9/(8 cos(aperture))` (1.59) times the axial one. On a fine radial or Cartesian grid the
  exact `1/Re k_z` gave columns just inside the propagating cone a Kerr rate hundreds of
  times the axial one, and a strong field on a fixed schedule (a transverse index profile's
  lattice, `LowStorageRungeKutta()`) diverged, its energy rising, the finer the grid the
  sooner. The scalar field also misses a longitudinal component of relative size `tan θ`,
  of order one by 45°. In a wide-band continuous wave in a graded-index fibre, a source
  bounded beyond 45°, 30° or 20° gave the same energy to 2e-5; an earlier cap beyond 60°
  stopped with rising energy there, on a
  fixed march later found to gain energy by itself
  ([#1004](https://github.com/LupoLab/solprop/issues/1004)), and 60° has not been measured
  on a converged step. Columns inside the aperture are unchanged bit for bit; a run whose
  columns all lie within 45° of the axis gives the same result as before.
  `SimulationSettings(nonlinear_aperture=...)` sets the angle in rad; a spatial run records
  it in its configuration at its default too, so a checkpoint of the exact prefactor does
  not resume under the aperture. `math.pi / 2` restores the exact prefactor: set it for a
  source narrower than the wavelength, such as long-wavelength emission from a narrow
  filament, which radiates mostly beyond 45°, with an adaptive march.
  `SpatialDispersion.prefactor` applies the same aperture as the propagated operator. The
  separable operator gains an `aperture_edge` vector (`SeparableOperator.aperture_edge`,
  the native problem's `Spatial.aperture_edge`): the longitudinal wavenumber at the
  aperture's edge per bin.
- A radial free-space run takes the free-space default node budget, 1 GiB, as the
  Cartesian, line and planar grids do and as the manual already stated; it took the modal
  routes' 64 MiB. On 163 840 fine time samples that held 8 of 200 nodes a chunk, and every
  chunk streamed the whole projection again: the 52 µm fibre's ten intervals on 200 radial
  points took 25 to 36 s and now take 11.4 to 11.7 s (native, six threads, Apple M5 Max),
  for 0.36 GB more peak memory. Radial results change at the level of rounding, the
  projection's sums being taken over fewer chunks. `SimulationSettings.node_budget` still
  sets the budget explicitly.
- A radial free-space field run on the native backend projects each node's polarisation on
  the spectrum's retained bins, as its synthesis already did: each node's response is
  transformed forward and only its retained bins are projected onto the modes, in place
  of projecting every fine time sample and then transforming the modes. The 52 µm fibre's
  ten intervals on 200 radial points took 11.6 s and now take 9.3 s (native, six threads,
  Apple M5 Max), the projection with its transforms 5.4 → 3.1 s, and peak memory fell by
  0.1 GB, the modes' fine time rows no longer being held. Radial field results change at
  the level of rounding. A field plasma, whose currents already projected after cropping,
  and an embedded rule's coarse projection keep their paths.
- `CrystalTables`, the crystal route's leaf of the kernel contract, gains two last fields: `carrier`, the carrier factor of an envelope grid's products (the kernel's `exp(+i omega0 t)` on the fine time axis, complex128, a pure phase, default `None`), and `kerr_harmonics` (default `True`), whether the Kerr term's two carrier-harmonic groups at `±2 omega0` from the carrier are formed on an envelope grid (SEP 8 sections 4.9 and 6.5). Their validation refuses a carrier that is not a frozen, finite, one-dimensional complex128 array of modulus 1 within four `eps`, and a `kerr_harmonics` that is not a `bool`. `PropagationProblem` validation no longer refuses a crystal route on an envelope grid outright: it requires a carrier of `grids.n_to` samples there, holds the products to the envelope grid's temporal rules in absolute bins (`n_to > 2h - l`, and `n_to > 3h - l` when the Kerr term's carrier-harmonic groups are formed), admits `kerr_harmonics=False` only with a Kerr term whose groups lie off the active band, and on a field grid refuses a carrier and `kerr_harmonics=False`. The reference backend's crystal pass runs on both grid kinds, and on an envelope grid validation also requires a coarse axis that is an envelope grid's, its offsets in FFT order, and a crop index equal to those offsets modulo `n_to`, and a carrier whose samples equal `exp(+i omega0 t)` on the fine time axis within `8 eps (1 + pi |mu|)`, `mu` the carrier frequency in lattice bins, so that a conjugated carrier or another bin's is refused. Tables built without the two fields are unchanged.
- `CrystalMedium` and `solprop.nonlinear.quadratic.kerr_polarisation` check `chi3` alike and more strictly: a `bool`, a complex number of Python or NumPy, a string, an array of one or more dimensions, an integer beyond the float range, NaN or an infinity is refused by `CrystalError` naming `chi3` and the value, where `True` and NumPy complex values were accepted (truncated) and a Python complex raised a bare `TypeError`. Any `numbers.Real` of either sign other than a `bool` (an `int`, a `float`, a `fractions.Fraction`, a NumPy integer or floating scalar) is held as a Python float, so a NumPy `float32` does not make the coefficient single precision, and `-0.0` is held as `0.0` (one stated value, one configuration hash); this is the rule `CrystalTables` applies to a scalar `chi3`. The medium also takes a 0-d array of one and holds it as a float; `CrystalTables` refuses a 0-d array, and is handed the medium's float. A `decimal.Decimal`, which is not a `numbers.Real`, is refused by both, as the medium's tensor refuses it (the orientation's angles, read by `float`, take one).
- `assemble_crystal` refuses a field grid with no active frequency bin by a `TranslationError` that names the grid's bin count, its bin spacing and its active band, where it raised a bare NumPy `ValueError`.
- `CrystalTables`, the crystal route's leaf of the kernel contract, gains a last field `chi3` (m²/V², default `0.0` for none): the coefficient of the isotropic instantaneous Kerr term `P = eps0 chi3 (E.E) E` on the laboratory field (SEP 8 sections 4.10 and 6.5). Its validation refuses a value that is not a finite real number, and a nonzero value with a product margin of one half or more: the cubic product's transverse dealiasing needs a margin strictly below one half, since at exactly one half the box's edge column folds onto the opposite edge (SEP 8 section 6.7). A real value is held as a Python float, `-0.0` as `0.0`. With a nonzero `chi3`, `PropagationProblem` validation also refuses a fine grid whose Nyquist bin is not strictly above twice the highest active bin, in the words of the assembly's refusal, so a problem assembled elsewhere cannot carry aliased cubic products to a kernel. Tables built without it are unchanged.
- Two transients of host memory are smaller, with results unchanged to the bit. Validation no longer compares a prefactor constant with the table value it was taken from, temporaries of about 48 B per transverse-spectral sample on every route whose prefactor is a translated constant table. `solprop.fourier.spectrum_to_internal`, which `plane_field(..., "fft")` uses, makes one copy of a complex128 spectrum instead of two (a complex64 one is promoted to complex128 as before), so reading a saved plane's field that way holds one copy fewer.
- A crystal simulation refuses `absorber=False` written in its settings, whose field takes an `Absorber` or `None`, and names the supported spelling, `absorber=False` passed to `Simulation.from_crystal`; `spatial_absorber=False` in the settings equals the keyword. A line or Cartesian crystal prints its transverse boundary as the run summary does, and a crystal resume refused for `absorbed_energy` says to rerun from the launch.
- A crystal simulation builds its branch tables once: `Simulation.from_crystal` realises the launch on them and keeps them for the first `translate()`, which takes them instead of building them again (it took about as long as construction), and then holds nothing of them but what the problem stores. A pickled copy of an untranslated simulation builds its own, and so does a copy of its `CrystalSpec` made with `dataclasses.replace` and another of the six objects the tables were built from (the original keeps its tables). `solprop.translate.crystal_launch.crystal_launch_state` now returns `(LaunchState, BranchTables)`: unpack the pair where the launch state alone was taken. `solprop.translate.crystal_assembly.assemble_crystal` takes the tables as `branches`, with `branches_inputs`, the six objects they were built from (medium, orientation, grid, space, frame, thresholds), and refuses by name tables built from any other object, even an equal one; without them it builds the tables as before, and the problem is the same to the bit either way.
- `FreeSpace` now issues a `WindowDelayWarning` when it moves more than 1e-6 of the energy out of the time window, given the light's duration, chirp and place in the window at its input: light at an angle arrives later than light along the axis, and wrapped round the window without notice. Its report gives the share as `delay_wrap_share`. The propagated field is unchanged. A `frame_delay` far from the pulse's own delay warns too (SEP 62 section 5.5).
- A general modal run under the default node budget now holds at least 16 nodes in each
  chunk (`GENERAL_MIN_NODE_CHUNK`). On a long window the 64 MiB budget admitted only a few
  nodes, and a chunk's batched transforms then left most threads waiting: the
  two-channel 52 µm graded-index fibre on 40 961 bins steps 2.5 times faster at 16
  threads. An explicit `node_budget` is still authoritative (SEP 55).
- A refusal of an element inside `transport` begins with the element's place and name, `transport[1]: PlanarInterface: ...`; its exception type is unchanged. `couple` names the remedy when a plane of two polarisation components meets a run of one: `jones=(1, 0)` in the run's own beam.

### Changed (breaking)

- The coupling elements refuse some inputs that they took wrongly. A tolerance of `FreeSpace` that is NaN or negative raises a `CouplingError` that names it; a NaN `evanescent_tolerance` or `sampling_tolerance` had switched its check off, and the other cases had refused every plane with a message about the field. Give a share of at least 0. The `efficiency` of a `SpectralTransfer` must be real to rounding, where an imaginary part was dropped: pass a power fraction, `abs(t)**2` for an amplitude `t`. `transport` refuses `FreeSpace(frame_phase=...)` without `frame_delay`, whose phase it ignored: give both, or leave the phase out. `regrid` refuses a `method` other than `'auto'` or `'direct'`, and took any other as `'direct'`. A circular `Aperture` with a bad radius raises a `CouplingError`, as the other shapes do, and no longer an `OutputError`: catch the new class. A `TransmissionMask` keeps its own copy of its samples, so change them by building a new mask.
- A run made with `Simulation.from_waveguide(incident=...)` or `prop_waveguide(incident=...)` and saved by an earlier release can be read but not resumed: its record holds the `CouplingReport` of its launch, which gains `offset`, `radius` and `energy_unit`, and whose energies are now the exact axial flux. Finish such a run with the release that started it, or run it again from the start (SEP 62 section 4.8).
- `SpatialFlux.whole_admittance()` is replaced by `SpatialFlux.distinct_admittance()`,
  which returns the admittance of each distinct transverse column with every column's
  index into it, an eighth of the array on a Cartesian grid. `rows if index is None else
  rows[index]` is what `whole_admittance()` returned (#991).
- The thin-screen certificate of `ThinLens`, `Aperture`, `TransmissionMask` and an
  `Alignment` tilt now bounds the change of the exact axial Poynting flux, wave by wave, in
  place of a cone of angles. `ScreenCertificate.cone_cosine` is removed, and the defects and
  the ratio are smaller for a gentle beam: 1e-6 where the cone rule gave 2.5e-4 for a 1 mm
  beam and an f = 0.5 m lens. Read `ratio` instead, the defect that `model_error` bounds. A
  screen that sends p-polarised light close to grazing is now refused at budgets that admitted
  it: raise `model_error` if that error is acceptable, or use a weaker screen or a wider beam. `PolarisationTransform` and `Mirror` act on equal-flux
  amplitudes on Cartesian and line planes, so a passive matrix never raises the energy of an
  oblique wave; before, a map from s to p at 0.1 rad raised it by 1.0 %.
  Two-component fields change at second order in the angle. A one-component plane keeps its
  one component, and its field, through a mirror or a matrix that makes no y field of an x
  one; for the full map give the plane two components, `jones=(1, 0)` in its `SpatialPulse`.
  A column within 1e-6 of grazing in cos θ, where a window of a whole number of half
  wavelengths puts one, carries no flux and counts whole in the certificate; `FreeSpace`
  carries it forwards and backwards, subject to its ray test. Every element report gives
  both planes' energies without the axial field as `component_energy_in` and
  `component_energy_out` in its diagnostics (SEP 62).
- `FreeSpace` measures the light whose rays leave the space window by its energy, in `wrap_share`, in the refusal above `sampling_tolerance` and in the report's `numerical_error`. It weighed light at an angle θ too low by cos θ if polarised in its plane of incidence, and too high by as much if polarised across it. Steep light polarised in its plane of incidence can therefore be refused where it passed: at 60° the limit of 1e-6 let through 2e-6 of the energy. Use a wider window, declare the removal with `beyond_window="remove"`, or raise `sampling_tolerance`. At small angles nothing changes.
- The light that falls outside the output plane of a `FreeSpace` with `output_method="fresnel"` is reported as `removed`, and its share of the energy that arrives as `output_missed_share` in the diagnostics. Before, a screen that missed the beam showed the loss as a negative `approximation_error`, without a warning. Above 1 % the new `OutputWindowWarning` says where the light is centred and how wide it is. A `band_limit` in an absorbing medium no longer counts the absorption of the light it removes (SEP 62). A script that took this loss from `approximation_error` reads it from `removed` or `output_missed_share`.
- `PlanarInterface` with its default model refuses a plane that would leave with more energy than it brought, where the coefficient's estimated error exceeds 1 % of the energy: a `CouplingError` gives the ratio. From glass into air the coefficient gave out 1.05 times the energy of a p-polarised beam at 20°, and 1.54 times at 35°, without a word. Use `model="fresnel"`, or `"reflectionless"` for a coated surface, on a Cartesian or line plane; a radial plane must be built on a `FreeGrid` for them. Where the gain comes from light that is evanescent in the first medium, remove it first, as the message says (SEP 62 section 4.4).
- `FieldPlane.from_pulse(..., index=...)` on a `LineGrid` now meets the requested energy or
  peak power per metre of y, as it does with `medium=`. Before, it normalised a round beam
  over the whole x-y plane and put that beam's field at y = 0 on the line, so 1 µJ asked at a
  10 µm waist read 0.0798 J/m.
  `SpatialPulse.incident` takes `line=True` for such a beam. A script that scaled the energy to make up
  for it must drop the factor.
- Lenses, apertures, masks and `Alignment`'s tilt act about the plane's path axis, also where the plane holds its beam's displacement (`PlaneGeometry.held`), so where a displacement is kept changes nothing behind them. `ThinLens` and `TransmissionMask` gain `centre=`, and `Aperture.centre` is now `None` by default, the path axis. `transport` issues an `OffAxisWarning` when one of the three without a stated centre meets a beam more than a tenth of its rms radius off the axis; put the beam back with the new element `Recentre()`, state the `centre`, or pass `warn_offset=False`. Looking for the offset costs about 15 % of the time of each lens or aperture; `warn_offset=False` saves that too. `Alignment` refuses a displacement that carries more than 1e-4 of the field past the window's edge, where it would come back in at the other side: widen the window (SEP 62 section 5.5).
- `PlanarInterface` refuses a second medium whose index varies across the beam; it took the index on the axis for the whole plane. Give it the uniform medium you mean: `dataclasses.replace(medium, profile=None)` is the one it took.
- `FieldPlane.energy()`, `spectral_energy()` and `component_energy()` now raise a `CouplingError` for a plane that holds more than 1e-10 of its light where its energy metric is not evaluated: for a medium or a general guide's Gram, outside its own grid's active band. They left that light out without a word, as for a `from_analytic(medium=...)` plane whose spectrum reaches beyond the grid's band. Build the plane on a grid whose band holds the light, or remove it and see how much it was with `regrid(plane, grid, crop_band=True)`, whose report still gives the energy in the band. Mode powers and a plane with an `index=` given in every bin are measured in every bin, as before.
- `regrid`, `couple` and `Outcouple` refuse a field plane with light outside the active band of its own grid, where its medium, guide or mode profiles are not evaluated. They accepted it, and its energy left that light out. Build the plane on a grid whose band holds its light, or call `regrid(plane, grid, crop_band=True)` first, which removes that light and reports its share as `band_loss`. Coefficients that are bare mode powers, and a plane with an `index=` given in every bin, are not affected. `regrid` onto a grid with the same time samples but another active band evaluates a spatial plane's energy metric again on that band, where it kept the old one, so the energy it gives can change. A metric without its medium that does not cover the light of the result, as after a cut in time, becomes `unknown` with the reason, and such a plane gives no energy: read the plane with `field_plane(output, source=simulation)`, or build it with its medium, and the metric is evaluated on the new grid (SEP 62 section 5.5).
- The readers of a saved run that take the plane nearest a position `z`, `nearest_plane`, `get_spectrum` and the plots among them, now refuse a `z` that is NaN or infinite with an `OutputError`, and those that need a stored position, `field_plane` and `fluence_map`, with a `ProcessingError`. Both read the first plane before. An array of several positions is refused by the same errors. Pass one finite position, or `plane=0` for the first plane.
- The energy of a spatial `FieldPlane`, and every energy a `solprop.coupling.transport`
  report gives, is now the exact axial Poynting flux, the axial field component included. It
  rises at second order in the beam's angles: by 1.6e-6 for a 100 µm waist at 800 nm, 1.6e-4
  for 10 µm and 1 % for a p-polarised beam tilted by 0.1 rad. `FieldPlane.component_energy()`
  gives the previous reading, which a run's `stats/energy` keeps. `FieldPlane.from_pulse`
  rescales each frequency so that the exact energy is the one requested, so its samples
  change slightly. The `source metric` item of `solprop.coupling.couple` now compares the
  common measure with this net flux, in which s- and p-polarised light err in opposite
  directions, so a coupling near its budget can change verdict either way. At
  `model_error=0.05`, whose limit for the item is 0.63 %, a beam with 2.2 % of its light at
  45° in equal s and p parts now passes (0.13 %, before 0.65 %), and one with 1 % of its
  light p-polarised at 60° is now refused (1.0 %, before 0.5 %).
  `PlaneMetric("admittance", ...)` now needs the transverse grid as `space=`; plane files
  written before still load (SEP 62).
- `regrid` counts in `RegridReport.band_loss` the light that a pulse cut by its own time window spreads outside the target's band, on a grid of another carrier or window, and refuses more than `tolerance` of it unless `crop_band=True` or `truncate=True`. It lost that light and reported no loss: 1.1e-3 of the energy for a pulse centred 4 fs from the edge of its window. Move the pulse away from the edge or use a longer window, or pass `crop_band=True` to accept the loss, which is then reported.
- Output schema 4: a new simulation kind, `"crystal"`, with its run record (the gauged field map, 48 bytes per transverse-spectral sample once per file, so the file is read without the solver; permittivity tables at the grid frequencies, orientation, frame, gauge rule, tensor, flux convention, the mask-share warning level and the estimate of the omitted 2ω self-phase, the longitudinal part plus the backward-harmonic cascade). This is the only change of the file format in this release. Files of schema 3 (solprop 0.3 and 0.4) are refused with a remedy naming those releases; read them with 0.4. The schema number is part of every run's configuration hash, so every run hashes differently from the same run under schema 3, and a run started under 0.3 or 0.4 is not resumed: the refusal names the file's schema and release. Finish such a run with the release that started it.
- `couple` refuses a line plane, whose energy is in J/m, into any port but a line run on the identical grid, and `Outcouple` refuses a `LineGrid`: it returned the y = 0 cut of a guide's exit, which is not uniform in y. Use a `RadialGrid` or a Cartesian `FreeGrid` (SEP 62 section 5.6).
- A general modal run now propagates a guide whose channels cover different parts of the
  band (SEP 55). `GeneralRoute` carries a new leaf, `channel_mask`, a Boolean
  `(n_modes, n_omega)` array holding each channel's bins: the active band from its limit
  up, given by the new `solprop.linear.channel_band`. On this route it replaces the active
  mask in the in-stage absorber term and in the hard mask of every march, under both
  absorber schemes, and the operator, the prefactor and the maps are zero outside it. A
  guide whose channels all cover the band has the active mask in every row and runs as
  before. Both backends run it: solprop-native reads the mask at the same sites, per
  column, and evaluates the new `edge_energy` statistic.
  `ProviderChannelMode` gains `limit` (`None` for a channel with the guide's whole band)
  and `collar`; `ModalGuide.from_provider` and `ModalGuide.on_grid` take
  `cutoff_collar`, the relative width of an absorbing window above each channel's limit
  (`DEFAULT_CUTOFF_COLLAR`, none), which `solprop.boundaries.channel_collar_rate` turns
  into a rate. A guide's identity records `cutoff_collar`, so a file written before this
  change does not resume. Recipes take `cutoff_collar` on `ModalGuide.on_grid`.
- `GradedIndexProvider.node_rule` now certifies the channels bound at its frequency and
  names them (`certified_channels`, with `tail_power_bound` holding theirs alone) instead
  of refusing the rule when a later channel is not bound; it still refuses when the first
  is not. `GradedIndexProvider.tail_bound` returns `nan` for a channel that is not bound.
  A `ModalSample` with a channel marked not valid must hold zeros there and the identity's
  row and column of the flux metric, and is refused otherwise; tracking now aligns the
  channels valid in both samples instead of refusing a partial one. A guide's identity
  records `cutoff`, `limits` and `supports` at their defaults too, so a file written
  before this change does not resume (SEP 55).
- A general modal run now carries only the Cartesian field components its guide's
  electric field occupies. An LP guide's field is `E_x` alone, so its synthesis and
  projection maps, its per-node transforms and its cubic run on one component instead of
  three, a third of the record and of the per-node work. A TE sector carries two, and a
  hybrid guide, or any guide with a delayed (Raman) response or a gas fill, keeps three.
  `ModalTransformTables.n_components` is now 1 to 3, `modal_transform_tables` and
  `path_transform_tables` take `components=`, `field_components` reports the count, and
  `RegionalResponseTables.restricted` cuts a record's tensors to it. Nodes that see the
  same field in the same region are merged into one with their summed weight
  (`node_classes`, and `fold=` on both builders), which halves an azimuthally uniform
  guide's nodes. The record's identity names both counts, so a file written before this
  change does not resume (SEP 55).
- A general modal run no longer holds its guide's E/H reference. `ModalTransformTables`
  now carries the synthesis and projection maps and the node rule only, so a run's peak
  memory drops by the reference's size: on a two-channel 52 µm graded-index fibre with
  40 961 bins, that is about six sevenths of the record. The fields come back where they are
  read. `modal_reference` builds a `ModalReference` from the guide's dense table, which
  has the E and H and their `coordinate_dual()`. `GeneralModalRoute.reference()` and
  `solprop.processing.modal.reference_tables` rebuild it for a run, and the latter now
  returns a `ReferenceTables` (the tables with their fields) that every reconstruction
  accessor takes as `tables=`. `project_transverse_field` takes a `ModalReference`.
  `input_port` takes `reference=` in place of `tables=`. `channel_amplitudes` refuses a
  moving guide. The record's `electric`, `magnetic`, `backward_*`, `reciprocal_gram` and
  `coordinate_dual` fields, its `has_*` identity entries and the matching memory-ledger
  rows are gone, and a file written before this change does not resume (SEP 55). The
  fields of a general modal file written by 0.4.0 or earlier are not reconstructed either:
  the reconstruction accessors refuse its record by name, and solprop 0.4.x reads it.
  `InputPort` holds that `ModalReference` itself, in its internal convention and without
  a copy, as `reference`; its `nodes`, `node_weights`, `electric` and `magnetic` fields are
  gone. A vector-paraxial launch therefore reads the guide's E/H once instead of holding up
  to five copies of it, which was the build's peak memory.
- The kernel seam gains the phase planes of a transverse index profile (SEP 57):
  `RunRequest.lattice` and `StepperSettings.lattice`, a `solprop.stepper.lattice.PlaneLattice`
  or `None`, and `SpatialGeometry.profile`, a `solprop.translate.index_profile.IndexProfile`
  or `None`. `LandingTarget` gains `PHASE_PLANE`, and `landing()` takes the next plane as
  `plane=`. `FixedSchedule.from_edges` builds a schedule whose edges are given positions
  rather than a running sum of its steps. A backend that reads
  the request whole must refuse a problem whose geometry carries a profile until it
  implements one. `LowStorageRungeKutta()` without a schedule is now refused when a route
  adopts the settings, rather than when they are built, so that a profile run can take its
  lattice's intervals.
- Every TDSE response with an atomic window records the new field `continuation`, and the descriptor layout is now `solprop.tdse-descriptor.v7`. The layout's name is part of the descriptor, so the descriptor identity and the resume key of every TDSE run differ from those of earlier versions, with or without a window and also at the default. A version-6 descriptor is refused. A TDSE run started by an earlier version is not resumed by this one: finish it with the version that started it, or run it again. Results files of earlier versions are read as before, and runs without a TDSE response are unaffected. A windowed TDSE run now continues the freed-electron current after the window by default, so its results differ from an earlier version's. For argon TDCIS the difference is large and not only in the infrared: over a 1.4 m capillary segment with a 60 fs window the exit field differs by 43% of its norm, 44% between 200 and 900 nm and 33% above 900 nm, while over 8 cm helium segments it is below 0.1%. `TDSEAtomicWindow(..., continuation="none")` gives the earlier source. With the default, a provider that does not return the escaped norm is refused when the run is prepared, and a window longer than the plateau of the time grid's collar is refused when the run is set up.
- A radial or Cartesian `FieldPlane` now refuses samples with no or more than two transverse components, with a `CouplingError` that names their shape. They were accepted, and failed later with an unrelated error. Give one component, polarised along x, or x and y. Modal planes hold any number.
- The haCC and argon TDCIS routes read the provider's closure flag under its present name, `total_current_closed`; it was `total_current_qualified`. A Pyroraptor from before that name is refused with a `BackendError` that names the flag, for helium haCC runs with a mixed gauge as well as for argon. No provider release carries the name yet, so the provider is built from source ([TDSE guide](docs/guide/media/tdse.md#argon-tdcis)).
- Every TDSE response records the new fields `drive_band` (`null` without a band) and `cubic_ratio` (`null` unless the policy is `optmat_complement`), so the descriptor identity and the resume key of every TDSE run differ from those of earlier versions. The descriptor layout is now `solprop.tdse-descriptor.v6`, and a version-5 descriptor is refused. A TDSE run started by an earlier version is not resumed by this one: finish it with the version that started it, or run it again. Results files of earlier versions are read as before, and runs without a TDSE response are unaffected.
- The capability rule for the gas of a TDSE response is `tdse-target-gas`; it was `tdse-helium`, a name from before argon was admitted. Its fields, reason and condition are unchanged. Code that matches the rule by its identifier, for example on `CapabilityError.rule`, takes the new name.

### Fixed

- A run launched from a plane of `FieldPlane.from_analytic` can now be resumed in a new process. The plane's history held the `repr` of the field function, with its memory address, so the configuration hash differed in each process; it now holds the function's name. A run saved before this change still cannot be resumed.
- Fixed a GPU run aborting with `Kokkos::RangePolicy bound type error` on a state of more
  than 2³¹ elements, such as 288 × 288 points on 27 648 bins (#991).
- A `save_field_plane` that fails while writing, as on a full disk, no longer leaves a partial file, which made the next attempt fail because the file existed.
- `grid_from_record` and `grid_of` now rebuild a recorded grid's temporal collar edge as the grid builders form it, half of `n_to dt_fine`, so the grid read back from a file equals the grid written in every field, on every route. Before, the edge was taken as half of `n_t dt`, which on some field and envelope grids built by `from_limits` (458 of 17 536 swept) is one unit in the last place off, so the grid read back was not equal to the grid written.
- A run launched from a field plane now starts from the plane's absolute field. `couple` used the samples as they were and kept the constant phase of the plane's `reference` as a label of the run. Light at 2ω or 3ω must gain two or three times that phase, so on a field grid, or an envelope grid with a third harmonic, the harmonics, the ionisation and every other effect of the carrier-envelope phase were those of another pulse whenever that phase was not zero: behind a `FreeSpace` with a `frame_phase` or `transport(frame=...)` with a frame that removes `beta0`, after `regrid(phase=...)`, or with a reference stated by hand. The phase is now multiplied into the launched samples, and `launch.origin` holds the delay with a phase of zero. **Results of such runs change.** The absolute field of a linear run, and every result of an envelope grid without a third harmonic, is the same to rounding. `CrystalLaunch.plane` follows the same rule, so the light that a crystal makes does not depend on which `reference` a `LinearPlate` before it was given. `PlaneReference.clock()` returns the origin such a run starts with.
- `Outcouple(medium=)` reads a medium that varies along z at the plane's own position. It read it at z = 0, so it could refuse the guide's own gas, or accept another and give the plane a wrong energy.
- A time grid built with `collar_fraction=0` is a periodic window: its window is one on
  every coarse and fine sample (`TimeGrid.periodic`). Before, the zero-width collar sat at
  the ends of the realised window, so the default absorber damped the slack the
  transform's rounding adds beyond the request (a continuous wave lost about a tenth of its
  energy in a few millimetres), and with no slack the window was zero at the first sample,
  which the nonlinear stage multiplies in at every step. On a periodic grid the default
  absorbers are spectral only, `absorber(grid)` refuses a temporal collar by name, the
  boundary check reads no temporal guards (a continuous wave fills them by design, and the
  launch was refused), and `warn_walkoff` returns without a warning. The delayed Raman
  response wraps around a periodic window: its kernel is kept whole but for its last four
  fine samples (`translate.raman.PERIODIC_TAPER_SAMPLES`) and repeated in the doubled
  transform's padding, so the convolution is circular and the response at the window's
  start sees the light at its end, one period earlier (a linear convolution started it
  from rest every step, and a continuous wave through Kerr and Raman shed 1.4e-3 of its
  energy from its one bin per metre). A general modal guide's tensor Raman response
  wraps the same way. The wrap keeps one period of the kernel, which is exact only for a
  kernel that has decayed within the window, so a Raman term that still has more than
  `translate.raman.WINDOW_RESIDUAL_TOLERANCE` of its amplitude over the window's last tenth, such as
  a molecular gas's rotational coherence on a short window, is refused at translation by
  name, with the window that would hold it; a collared window is unchanged. A field or envelope plasma response refuses a periodic grid: its
  free-electron density integrates from the window's start and has no periodic form. A
  TDSE response refuses a periodic grid, whose atom
  the absent temporal collar would never switch on. A saved periodic grid is rebuilt from
  its record exactly.
- A phase screen (`ThinLens`, the tilt of an `Alignment`) on a Cartesian plane judges the x and y components of its phase gradient against the grid's own spacing in x and in y, and a refusal names the axis to refine. It judged the whole gradient against the coarser of the two spacings, so a cylindrical lens or a tilt along the finely sampled axis was refused on a grid that is coarse in the other. The report's `phase_step` is the larger of the two steps.
- `regrid` keeps the domain and resolution checks of a plane from `FieldPlane.from_analytic`. It dropped them, even from a copy onto the plane's own grid, so that `couple` left the error of the plane's window out of its budget and could admit a plane that it refused before the conversion. Where the conversion removes light, the checks are taken relative to the energy that is left.
- A run with a transverse index profile (SEP 57) caps its step where the remainder stays
  inside the march's stability margin, so a profile with no finite ray period (a constant
  offset), whose lattice is one unit an interval, runs with the default settings instead
  of being refused; and `LowStorageRungeKutta()` without a schedule cuts each of the
  lattice's intervals into equal steps under `dz_max`, keeping every phase plane an edge,
  instead of refusing a cap shorter than the interval. The `"modified"` noise model is
  refused beside a profile: its retained draw is advanced by the uniform medium's
  operator alone.
- The collar's design check through a tapered transverse index profile (SEP 57) marches
  in steps of at most a fortieth of the guide's shortest ray period. It had stepped at
  the run's length over 64, so on a run many ray periods long the march's own error was
  read as light the collar returned, and a guided launch could be refused (8.8e-5 against
  a budget of 4e-8 for a 10 µm beam through a 2 mm taper at eight planes).
- The spectrum and the power of a free-space plane, as the desktop service gives them, hold the same energy again: both take the flux of each field component by itself, as the run's statistics do. On a line the spectrum is labelled J/m per bin, which it is, and no longer J per bin. `field_plane(...).spectral_energy()` gives the exact flux of a wave at an angle, with its axial field (SEP 62).
- A TDSE run's provider worker now runs on every CPU the process may use when OpenMP binding
  is on (`OMP_PROC_BIND`, or `OMP_PLACES` alone). It inherited the affinity of the thread that
  started it, which the OpenMP runtime had bound to one place, so all its threads shared one
  core: a propagation call on a 16-core host ran on one core without a warning (#970).
- `Simulation.with_input` on a free-space or planar run with a real-space collar compares a new launch with the band the collar was made for. In a chain of `with_input` it compared with the launch before, so the second of two launches that both spread beyond the collar's band gave no warning. A launch is now also warned about when its own band could not be resolved into a collar, and not when it exceeds the collar's by less than 1 %. The shares of the launch in the run's transverse record (`ramp_band_share`, `intermediate_return`) are those of the new launch, with and without a collar; they stayed the first launch's (SEP 40 section 5.2).

## [0.4.0] - 2026-11-29

### Changed (breaking)

- A run or scan started on 0.3.0 that records a far-field aperture or a gas has another configuration hash under 0.4.0, so it is not resumed (ADR-066): finish it with solprop 0.3.x. A recorded `ApertureSet` now carries its `field` (SEP 53), and the CoolProp 8.1 floor changes every gas equation-of-state and transport record, whose digest names CoolProp's version. Files written by 0.3.0 still read: the output schema is unchanged at 3.

### Added

- Far-field aperture statistics can reduce the nonlinear part of the field and integrate their holes exactly (SEP 53, #938). `ApertureSet(field="nonlinear")` makes `aperture_spectrum` and `aperture_on_axis_spectrum` reduce the state less the launch field carried by the run's linear flow. `profile="exact"` integrates a circular hole over the grid's interpolant of each integrand to rounding, through the new `solprop.spatial.exact_disc_weights`, on `numpy_ref` and the native backend, CPU and device. That is the physical integral where the grid resolves the integrand, which the manual says how to check. An exact hole that reaches a transverse Nyquist limit on an active bin is refused.

### Changed

- solprop now requires CoolProp 8.1 or later, through which optmat evaluates the gases (#943). It changes nitrogen: its viscosity follows Huber, Perkins and Lemmon (2024) and its thermal conductivity Sotiriadou et al. (2025), replacing Lemmon and Jacobsen (2004), so the dilute-gas viscosity near room temperature is 0.24 % lower (the new correlation's stated uncertainty there is 0.2 %); and its reducing density is the published constant, which moves densities by about 1e-8. A steady-flow fill of nitrogen, its Reynolds number and its throughput change by the same fraction.

### Fixed

- Fixed a runtime type-check failure when comparing step-index fibre modes with NumPy
  scalar refractive indices. `StepIndexMode.same_guide()` now returns a Python boolean
  for these inputs (#945).
- Fixed the Windows x64 native wheel build, which the CI image's MSVC STL refused for a Clang older than 22: the job now installs a pinned, checksummed LLVM 22.1.8 (#940).

## [0.3.0] - 2026-11-18

solprop 0.3.0 runs every native simulation in a compiled session of its own and fits the
native backend to the machine it runs on, lets the desktop front end run simulations and
scans on other machines, and makes the Python interfaces consistent, at the cost of many
breaks. It computes in double precision only, has two backends, `native` and `numpy_ref`,
and writes output schema 3. Every break is listed first, under "Changed (breaking)", with
how to migrate (ADR-058).

Highlights:

- **Output schema 3**: a file or scan written by 0.2.0 is refused wherever it is opened,
  read or resumed, and the refusal names the release that wrote it: read, resume or
  continue it with solprop 0.2.x. Every run's configuration hash changes too, so no run
  started on 0.2.0 continues on 0.3.0.
- **One rule for saved planes, and consistent interfaces**
  ([SEP 51](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0051-save-planes.md)):
  every route records both ends of its run, `n_save=N` gives `N` evenly spaced planes and
  `save_planes=[...]` lists positions (`save_planes=80` is refused with "pass
  `n_save=80`"). A gas fill needs its pressure wherever a gas is named, `loss=` becomes
  `loss_scale=` and `alpha=`, `from_free` and `prop_free` take a `RadialGrid` in place of
  `from_radial` and `prop_radial`, the pulses take `phases=` and `m=`, and a
  `Simulation`'s inputs are read-only, changed through `with_input` or `with_mixture`.
- **The front end on other machines**: the desktop front end runs every simulation and
  scan as a process of its own that outlives the window, on this computer or over SSH on
  a workstation, a Slurm cluster or a rented machine. A Runs window lists every run on
  every machine, and a machine can be set up with solprop from the window
  ([Running on other machines](docs/guide/front-end/machines.md)).
- **Machine calibration**
  ([SEP 46](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0046-machine-calibration.md)):
  `solprop calibrate` measures how the native backend should thread and plan its
  transforms on this machine, and every later run applies the profile and records it. The
  first native CPU run with no profile for its machine, build and allocation calibrates
  itself first, in about 30 s (`SOLPROP_CALIBRATION=use` never measures, `off` ignores
  profiles), and FFTW plans are kept, so each transform shape is measured once per machine
  and build.
- **Faster native runs**
  ([SEP 45](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0045-native-rk-march.md),
  [SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md)):
  the native backend steps every run it admits in a compiled session, Runge–Kutta,
  resumed and dense-output runs and the transverse edge included, with no Python step
  loop, on CPU and GPU builds alike. Idle OpenMP threads spin briefly instead of sleeping
  (benchmark windows took about 0.8 of their time), and on Apple silicon the thread budget
  is the fastest cores, smaller passes thread and SLEEF's vector maths is the default.
- **TDSE on the native backend**
  ([SEP 49](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0049-tdse-on-native.md)):
  the TDSE response runs on the native CPU build, and `backend="auto"` selects `native`
  for it as for every other run. Its atomic provider runs in a worker process of its own,
  so Ctrl-C or a stop flag stops a TDSE run during an atomic call, and solprop no longer
  pins a Pyroraptor revision.
- **More correct results**: the zero-dispersion search (`modes.base.zdw`, the `zdw`
  statistic and the design tools) no longer reads a gas resonance or the fine structure
  of a narrow feature as a zero, and takes `near=` to choose among several;
  `refractive_index_minus_one` keeps its precision in a dilute gas;
  `FieldGrid.from_limits` refuses `ffac` below 2.2, where
  the Nyquist bin kept field; and `VincettiMode` uses the effective-radius coefficient
  Rosa, Melli and Vincetti print, 20 rather than 10, which moves an antiresonant fibre's
  dispersion slightly (results with the old coefficient need solprop 0.2).
- **Retired**: single and mixed precision (the `precision` keyword is gone), the
  experimental `mlx` backend, the `Batch` scan executor (use `Local` or `Pool`), the
  comparison Adams variants (`ComparisonMultistep`) and the CF4 coupled-flow sections.
  The backend and translation layers, unstable within 0.x, now build a backend for one
  problem and its run request
  ([SEP 52](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0052-backend-shape.md)).

### Changed (breaking)

#### Output and resume

- Output files are written in output schema 3. A file's march snapshot (`/march_snapshot`) stores its `state` as `(n_modes, n_pol, n_omega)` and its engine `rows` as `(n_slots, n_modes, n_pol, n_omega)`, without the leading axis of one they kept before, and the plane-reference record (`RunMetadata.reference`) has no `basis` entry: a plane's basis is derived when it is read. Saved fields, statistics and the rest of the run record are laid out as before. A file or scan written by 0.2.0 (output schema 2) is refused wherever it is opened, read or resumed, and the refusal names the file and the release that wrote it: read, resume or continue it with solprop 0.2.x, and a 0.1.0 file (schema 1) with solprop 0.1.x. Every run's configuration hash also differs from 0.2.0's, since the run record names its record types by module (`solprop.output.records.GridRecord`) and holds the keywords renamed in this release, so a run or scan started on 0.2.0 is finished on 0.2.x.
- `solprop.output.schema` is split into five modules: `solprop.output.serialisation`
  (`serialise`, `ArrayDigest`, `StatedInput`, `recorded_input`),
  `solprop.output.provenance` (`BackendRecord`, `GitProvenance`, `package_versions`),
  `solprop.output.records` (`GridRecord`, `ModeRecord`, `StepperRecord`, `SavedPlane`,
  `RunOutcome` and the other record types), `solprop.output.metadata` (`RunMetadata`,
  `SCHEMA_VERSION`, `resolve_metadata_write`) and `solprop.output.store` (`Output`,
  `PlaneStore`, `FieldRetention` and the other save protocols). Import these names from
  `solprop.output`, which still exports the public ones, or from their new module.
- A run no longer computes or records its planes' basis identities before its first step ([#874](https://github.com/LupoLab/solprop/issues/874)): a guide that varies along z paid a mode evaluation at every saved plane, about 0.3 s for 201 planes of a gas-filled capillary with a pressure gradient. A plane's basis is derived when it is read (`PlaneBasis.of_run`; the record change is output schema 3's), an ordinary mode set's from its modes at the plane's own position, which come from `field_plane(..., source=simulation)` or from the recipe the output records. A plane of a run from a script read without `source=` has no basis identity (`PlaneBasis.identity` may now be `None`), and `same_basis` refuses to copy it or apply a declared `BasisChange` to it, naming `source=` as the remedy. `Recipe.from_output` also takes an opened output.
- A modal basis identity (`solprop.coupling.modal_basis_identity`) is formed by rounding `aeff` and `neff` to 40 significant bits with exact binary arithmetic and hashing their bytes: it costs about a third of what it did and is the same on every platform. Identities therefore differ from those 0.2.0 computed.
- `solprop.output.resume` is renamed `solprop.output.read_resume_state` (also in `solprop.output.hdf5`), and `solprop.sol` no longer exports `resume`: the name read a file's resumable state into a `ResumeState` and continued nothing, which `resume=True` on a run or `solprop resume` does. Replace `from solprop.output import resume` or `from solprop.sol import resume`, and `resume(path)`, with `read_resume_state`; the old name is gone.
- `solprop.driver.run.open_run_record` is removed in favour of `solprop.driver.run.open_run`,
  which opens an output with the same record and also returns its checkpoint interface.
- `MemoryOutput` now returns read-only views of its buffers (`run["field"]`, `run["z"]`,
  `run["stats/<name>"]`, the step history and statistics, `noise_phase`, `plane_field`): a
  write through one raises `ValueError` instead of silently changing the stored run. Take
  `.copy()` of an array to change it.
- The `Output` protocol now includes `plane_field(index, convention="optics")`, which
  `solprop.processing` uses to read one saved plane: a handler of your own implements it
  (returning shape `(n_modes, n_pol, n_omega)`) beside `fields`. `CallbackOutput` refuses it
  by name. `processing.axes.layout` reads the shape from the store without reading the
  field, and counts every saved plane.
- A refused argument to `SnapshotController` (`interval_seconds`, `max_snapshots`) or to
  `TDSEArchive` (`path`, `outputs`) raises the new
  `solprop.exceptions.OutputRequestError`, a `SolpropError` and a `ValueError`, as a
  refused `progress` or `resume` raises a `DriverError`. They raised `OutputError` (a
  `RuntimeError`) and bare `TypeError` or `ValueError` before. Catch `OutputRequestError`
  or `ValueError` in place of `OutputError` or `TypeError` around these constructors;
  `OutputError` still reports a file that cannot be written or read.

#### Routes and Simulation

- Every route now follows one rule for the saved planes and the end of a run
  ([SEP 51](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0051-save-planes.md)).
  A run marches from `initial_z` to its length, `length` or `grid.length`, and always
  records both ends. `n_save=N` gives `N` evenly spaced observations over that interval,
  both ends included, and `save_planes=[...]` lists positions inside it.
  `SimulationSettings` gains `n_save`, its `save_planes` becomes optional (given neither,
  a run records 201), and a recipe's object-route `[build.settings]` takes `n_save` too.
  Migration: `save_planes=80` is refused with "pass `n_save=80`" in Python and "write
  `n_save = 80`" in a recipe, where 0.2.0 read a recipe's `save_planes = 80` as one plane
  at 80 m (#533); `save_planes=0.25` must be `[0.25]`; `n_save` and `save_planes`
  together, `n_save` below 2, and positions before the entrance or beyond the end are
  refused. Positions short of the length no longer end the run: it continues to the length
  and records it, so indices counted from the end (`field_planes=[-1, …]`) may name other
  planes, and a short window of a longer setup is now a shorter grid, with
  `boundary_length` pinned to keep the absorber. On the keyword routes `length` may be
  `None` beside `grid=`, which then supplies it, as in
  `prop_capillary(radius, None, "Ar", grid=grid, ...)`; it is still passed, so `gas` stays
  required. Given beside `grid=`, the two must agree, and a call with neither is refused;
  a recipe may leave `length` out beside a grid. `n_save` beside an interior launch counts
  over `[initial_z, length]`.
- `Simulation.from_radial` and `prop_radial` are removed: `Simulation.from_free` and
  `prop_free` take a `RadialGrid` as well as a `FreeGrid` or `LineGrid`, and choose the
  radial or the Cartesian transform from it, with the same keywords and the same
  defaults as before for each grid. Replace `from_radial(...)` with `from_free(...)` and
  `prop_radial(...)` with `prop_free(...)`; recipes keep the `radial` route.
- `Simulation`'s `grid`, `modes`, `responses`, `initial`, `initial_z`, `noise`,
  `noise_resolution`, `profiles`, `configuration`, `spatial_grid`, `medium`, `frame`,
  `general`, `guide`, `wall`, `taper_coupling` and `materials` are now read-only
  properties, and `profiles` and `configuration` return copies. Assigning one used
  to leave the run built from the old value while the record described the new one
  (`sim.initial = pulse` ran the old pulse); it now raises `AttributeError`. Derive a run
  with a new input, noise or launch position with `with_input(...)`, one with a new fill
  with `with_mixture(...)`, and build a new `Simulation` for anything else.
- `prop_free`, `prop_planar`, `Simulation.from_free` and `Simulation.from_planar` take
  the defaults the keyword routes take. `SimulationSettings.dz_max` and `dz_init` are
  optional: left `None`, a simulation takes half its `grid.length` and a ten-thousandth of
  it, the first refined by the start-up rule, as `prop_gnlse`, `prop_capillary` and
  `prop_waveguide` do. Settings whose `stats` is `None` now record the route's default
  statistics on the free-space and planar routes (`default_spec("radial")` on a radial
  grid, `default_spec("free")` otherwise, with a mixture's per-species statistics), as
  every modal route already did, rather than none; pass `StatsSpec(names=())` to record
  none. The manual no longer says that `rtol`, `atol`, `dz_init` and `dz_max` are
  keywords of every `prop_*` function: the free-space and planar ones take them in
  their settings.
- The `polarisation` keyword of `prop_capillary`, `prop_waveguide`,
  `Simulation.from_capillary` and `Simulation.from_waveguide`, and of their recipes, is
  removed: it was refused whatever its value, because these routes are scalar. Declare the
  polarisation in the modes (a rectangular or slab guide's own partners, each a row of its
  own). Passing it now raises `TypeError`, and a recipe holding it is refused as an unknown
  keyword.
- `Simulation.from_waveguide` and `prop_waveguide` no longer take `observable_rtol` and `observable_atol`, which accepted only `None` and refused every number. Drop them from calls: a general modal run's observables are bounded by the solver's own `rtol` and `atol`.
- `PIController` is final: defining a subclass raises `StepperError` (ADR-077). Both backends implement its decisions and its norm (`scale`, `accepts`, `propose`, `rejection_factor`, `start_factor`, `equivalent_norm`) themselves, so a subclass that overrode one would step differently on each (0.2.0 stepped such a run on native with solprop's Python march and a `HostMarchWarning`). Set the controller's fields instead.
- Removed `solprop.stepper.multistep.ComparisonMultistep`, the benchmark-only Adams variants SEP 13 compared and did not select (PECE, explicit Adams–Bashforth, the matched predictor–corrector pairs and their Hermite dense interpolant), with the reference's general Adams path that stepped them, `milne_factor`, `defect_integral`, the `Corrector` and `Interpolant` types, `Multistep.corrector` and `Multistep.corrector_nodes` (ADR-077). Use `Multistep()`; `Multistep(order=q, variable_order=False, formulation="interaction")` is the one-order-higher PEC variant the comparison family also named.
- `StepperSettings` and `PropagatorMode` moved from `solprop.translate.problem` to
  `solprop.stepper.settings`, the run-specification layer the run request's stepper
  section belongs to: import them from there, or `StepperSettings` from `solprop.stepper`.
  `solprop.translate` no longer re-exports `StepperSettings`.
- `solprop.driver.scaffold.propagate_fixed_rk4`'s `n_save` now means what it means on every
  `Simulation` route: the number of evenly spaced saved planes over `[0, z_end]`, both ends
  included, at least 2 (default 2). `n_steps` must be a multiple of `n_save - 1`. A call
  that passed `n_save=4` now passes `n_save=5` for the same planes (#856).
- `solprop.driver.simulation` now holds the `Simulation` class alone; the rest moved into
  modules by concern. Import `SimulationSettings` and `default_collar` from
  `solprop.driver.settings` (or `SimulationSettings` from `solprop.driver`),
  `SimulationRunner` and `check_derived_problem` from `solprop.driver.runner`,
  `metadata_for` from `solprop.driver.metadata`, `default_field_range` from
  `solprop.driver.inputs` and `default_radial_order` from `solprop.driver.routes.hollow`.

#### Modes and media

- A gas fill no longer takes a pressure it was not given: the same omitted argument meant
  0 bar on the modes and 1 bar on the routes and `SpatialMedium`. Wherever a gas is named,
  its pressure must now be passed, in bar, or the call is refused with "a gas fill needs
  its pressure" naming `pressure`: on the hollow modes, the `ModeCollection` factories,
  `SpatialMedium` and the capillary and waveguide routes (for a built-in gas, `"air"` or a
  mapping of fractions). Where no gas is named nothing changes: a mode without a gas is
  evacuated, `SpatialMedium()` is vacuum, and a `Mixture` carries its own pressure. To
  migrate, add the pressure the call used to take by default:
  `MarcatiliMode(125e-6, "He", 0.0)` for a mode or mode set (or drop the gas, which is
  what 0 bar meant), and `prop_capillary(r, L, "He", 1.0)` or `SpatialMedium("Ar", 1.0)`
  for a route or a medium. A recipe's route no longer resolves an omitted `pressure` to
  one bar.
- One loss vocabulary for every mode. `loss=` is removed, with the `LossSpec` alias, from
  the hollow modes (`MarcatiliMode`, `RectMode`, `SlabMode`, `VincettiMode`, the tabulated
  hollow modes), the `ModeCollection` factories, `prop_capillary` and
  `Simulation.from_capillary`, `capillary_params` and `capillary_design`, and recipes.
  `loss_scale` multiplies a hollow mode's own loss (default `1.0`; `0.0` is lossless) and
  `alpha` replaces it by an absolute power attenuation in 1/m, a number or a callable
  `alpha(omega)`; giving `alpha` beside a `loss_scale` other than one is refused.
  `StepIndexMode` and `SpecifiedMode` (and its `from_taylor`, `from_taylor_path` and
  `from_table`), whose `loss=` was already an absolute attenuation, take it as `alpha=`.
  Migrate `loss=False` to `loss_scale=0.0`, `loss=0.5` to `loss_scale=0.5`, a callable
  `loss=f` to `alpha=f`, drop `loss=True`, and write `loss_scale = 0.0` in a recipe for
  `loss = false`. `SpecifiedMode.alpha(omega, z)` is now
  `SpecifiedMode.attenuation(omega, z)` and `loss_path` is `alpha_path`, because `alpha`
  is the declared field.
- The `ModeCollection` factories share one layout: the geometry, then `gas` and
  `pressure` (as on the modes: no gas is an evacuated guide, and a gas needs its
  pressure), then keyword-only options, with `temperature=None` (room temperature, or the
  mixture's own) and `mixture=` on all of them. `he1m` and
  `vincetti` take `count=` by keyword (default one), `slab` takes `orders=` by keyword
  (default `(1,)`) after the fill, and `marcatili` takes `kinds=`, `n=` and `m=` by keyword:
  write `ModeCollection.slab(63.5e-6, "Ar", 1.0, orders=(1, 3, 5))` for
  `ModeCollection.slab(63.5e-6, (1, 3, 5), "Ar", 1.0)` and
  `ModeCollection.he1m(125e-6, "He", 0.8, count=4)` for
  `ModeCollection.he1m(125e-6, "He", 0.8, 4)`.
- The gas-property functions take one argument order, `(gas, pressure, temperature)`, with
  the pressure in bar named `pressure` and the temperature defaulting to 293.15 K in every
  function; `ReferenceState`, where a source states its own state, and the
  `EquationOfState` protocol keep it required. `density`, `ideal_gas_density`, the
  equations of state's `density`, `ReferenceState`, `gasflow.mass_flow` and
  `gasflow.knudsen_number` rename `pressure_bar` to `pressure` (write
  `ReferenceState(pressure=1.0, temperature=273.15)`).
  `physdata.transport.sound_speed(gas, temperature, pressure_bar=None)` becomes
  `sound_speed(gas, pressure=None, temperature=293.15)`: replace `sound_speed(gas, T)`
  with `sound_speed(gas, temperature=T)` and `sound_speed(gas, T, p)` with
  `sound_speed(gas, p, T)`. `viscosity`, `heat_capacity_ratio` and `mean_free_path` now
  default the temperature to 293.15 K.
- The steady-flow and pressure-profile functions name their pressures without the unit,
  as `physdata` does; the pressures stay in bar. `gasflow.throughput` and
  `PressureGradient.two_point` rename `start_bar` and `end_bar` to `start_pressure` and
  `end_pressure`, `gasflow.choked_pressure` renames `high_bar` to `high_pressure`,
  `gasflow.steady_fill` renames `pressures_bar` to `pressures` (as
  `PressureGradient.from_stages` already spells it), `StageFlow` renames its fields
  `start_bar` and `end_bar` to `start_pressure` and `end_pressure`, and `FlowReport`
  renames `choked_start_bar` and `choked_end_bar` to `choked_start_pressure` and
  `choked_end_pressure`. A recipe's `PressureGradient.two_point` table takes the new
  keys. Positional calls are unchanged; rename the keywords, recipe keys and attributes.
- solprop requires optmat 0.10.0 or later. Its first real-gas density loads CoolProp in about 0.07 s instead of 0.46 s; no density, index or other recommended value changes, but every equation of state's identity does (optmat's `EVALUATION_VERSION` 2), which a run with a gas fill records.
- `MaterialSelection` no longer has an `energy_loss` field, and
  `solprop.physdata.selection.ENERGY_LOSS_POLICIES` is gone: its one value,
  `"peak-weighted"`, was validated and recorded but never read, since each optmat rate
  applies its own convention, which its `ionisation` entry in the material manifest still
  records. Drop `energy_loss=` from `MaterialSelection(...)` and from a recipe's
  `MaterialSelection` table; the run is unchanged. A run's material manifest no longer
  carries a `policies.energy_loss` entry.
- `is_air`, which says whether a gas name means air (`Gas.Air`, or `"air"` in any case),
  moved from `solprop.driver.mixtures` to `solprop.physdata.gases` beside `as_gas` and
  `is_molecule`, and is exported from `solprop.physdata`. Import it as
  `from solprop.physdata import is_air`.
- The tube-lattice geometry helpers take every argument after the first by keyword, so
  two lengths can no longer be swapped silently: `tube_gap(core_radius, *, tube_radius,
  n_tubes)`, `core_radius_from_gap(tube_radius, *, n_tubes, gap)`,
  `tube_radius_from_gap(core_radius, *, n_tubes, gap)`,
  `TubeLattice.from_gap(core_radius, *, gap, n_tubes, wall_thickness)` and
  `TubeLattice.from_inner_diameter_ratio(core_radius, *, wall_thickness,
  inner_diameter_ratio, n_tubes)`. Name the arguments, for example
  `TubeLattice.from_inner_diameter_ratio(20e-6, wall_thickness=300e-9,
  inner_diameter_ratio=0.6, n_tubes=6)`.
- Removed the CF4 coupled-flow sections (ADR-077): `CoherentWall`'s `method`, `growth_limit` and `fallback` keywords, `solprop.translate.coupled.cf4_flow`, `cf4_defect`, `cf4_growth_bound`, `CF4_NODES`, `CF4_WEIGHTS` and `CF4_GROWTH_LIMIT`, the `"cf4"` section method, and the `flow.cf4` entry of a coherent wall's run record. They ran on `numpy_ref` alone; a recipe that gives one is refused as an unknown key. A varying coherent wall is integrated by the frozen-residual split, as by default; to shorten its advisory step, divide the sections (`CoherentWall(sections=...)`) or cap the step.
- A moving guide's z sampling is described once ([#875](https://github.com/LupoLab/solprop/issues/875)): `ModalPath` now lives in `solprop.modes.path` (still importable from `solprop.modes.guide`), and `ModalPathTable` holds that record as `path` beside its `tables` instead of its own `z_edges`, `degree`, `z_error` and `gram_departure` (read `table.path.z_edges` and so on). `sample_modal_path` takes `rtol=` and `sections=` to search a degree, or `path=` a `ModalPath` already qualified to rebuild its snapshots, in place of `z_edges`, `degree=` and `measured=`. Sampled positions and tables are unchanged.
- The provider-table sampling of a general modal guide moved from `solprop.translate.modal_tables` to the new `solprop.modes.tables` (`sample_modal_table`, `sample_provider_table`, `DenseModalTable`, `align_modal_sample`, `channel_area` and the rest), and a moving guide's path sampling from `solprop.translate.modal_path` to the new `solprop.modes.path` (`path_rule`, `path_sections`, `sample_modal_path`, `ModalPathTable`); `solprop.translate.modal_tables` keeps the run's execution maps (`ModalTransformTables`, `modal_transform_tables`, `project_transverse_field`). Import the moved names from their new modules.
- `StepIndexProvider` and its `MATERIAL_AGREEMENT_RTOL` moved from `solprop.modes.guide` to the new public module `solprop.modes.stepindex_vector` (formerly the private `solprop.modes._stepindex_vector`), and `radial_node_rule` moved from `solprop.modes.guide` to `solprop.modes.vector`, beside `ModalNodeRule`. `from solprop.modes import StepIndexProvider` is unchanged; replace `from solprop.modes.guide import StepIndexProvider` with `from solprop.modes.stepindex_vector import StepIndexProvider`, and `from solprop.modes.guide import radial_node_rule` with `from solprop.modes.vector import radial_node_rule`.
- The coherent wall moved out of `solprop.modes.capillary` into its own module, `solprop.modes.wall`: `CoherentWall`, `WallImpedance`, `WallLimits`, `WallOperator`, `WallFamily`, `VectorWallOperator`, `wall_operator`, `vector_wall_operator`, `wall_connection`, `taper_connection`, `taper_coupling_block`, `worst_wall_limits` and `wall_square_root_metric`. `from solprop.modes import CoherentWall` (and the other names `solprop.modes` already exported) is unchanged; replace `from solprop.modes.capillary import CoherentWall` with `from solprop.modes.wall import CoherentWall`, and likewise for the others.

#### Pulses, grids and boundaries

- The pulse builders now spell their parameters as the drivers do. The Taylor spectral
  phase of `GaussianPulse`, `SechPulse`, `CustomPulse`, `DataPulse` and `TimeDataPulse`
  (and of `DataPulse.from_spectral_density`) is `phases=`, the name `prop_gnlse`,
  `prop_capillary` and `prop_waveguide` use, rather than `phase=`; and the super-Gaussian
  order of `SpatialPulse` and `PlanarPulse` is `m=`, as on `GaussianPulse`, rather than
  `order=`. The meaning is unchanged. A recipe's pulse tables take `phases` and `m`.
  Migration: rename `phase=` to `phases=` on the pulses and `order=` to `m=` on the beams.
- `FieldGrid.from_limits` refuses `ffac` below 2.2, and `TimeGrid.validate` refuses a field grid whose spectral collar is not exactly zero at the zero-frequency or Nyquist bin. With `2 <= ffac < 2.2` the coarse Nyquist bin lay inside the collar and kept field, which broke the energy identities of `fourier.oversample`, `fourier.spectral_density` and `spatial.node_spectrum`. Pass `ffac >= 2.2` (the default, 6, is unchanged). `EnvelopeGrid` still accepts `ffac >= 2`.
- The transverse edge's `unwatched` status is gone, every backend reading the edge: `TransverseStatus` no longer lists it and `TransverseEdge.launch` no longer takes `reads=`; drop `reads=` from a call. The boundary monitor's `unwatched` stretches, left by an execution run with `boundary_check=None`, are unchanged.
- Removed `solprop.boundaries.split_step_factor`, `apply_split_step` and `apply_band_mask`,
  which no backend ran: the `absorber_scheme="split_step"` path is the backends' own. To
  reproduce them, multiply a time-domain field by `numpy.exp(-0.5 * temporal_rate * step)`
  and mask a spectrum with `numpy.where(band_mask, spectrum, 0.0)`.

#### Processing, statistics and plots

- One plane-selection rule across `solprop.processing`: every function takes `plane=None,
  z=None`, and naming a plane both by index and by position raises `ProcessingError`
  everywhere (it raised `OutputError` in the field and time accessors, and the beam readers
  let `z` win silently). With neither, a function returning one plane
  (`get_spectrogram`, the readers of `processing.beams`, the reconstructions of
  `processing.modal`, the compressors, `apply_transfer`, `fluence_map`, `field_plane`)
  reads the last plane, and a reader of every plane returns them all. The rule is stated in
  the processing guide.
- The plots take their default ranges from the run instead of fixed windows that clipped
  picosecond fibre pulses and mid-infrared spectra: with no `spec_range`, `prop_2d`,
  `spec_1d` and `spectrogram` show the band the grid was declared over
  (`plotting.propagation.default_spec_range`), and with no `time_range`, `prop_2d`,
  `time_1d` and `spectrogram` show where the drawn light is
  (`plotting.propagation.default_time_range`: 0.05 % to 99.95 % of each trace's energy,
  widened by a quarter on each side). `prop_2d` defaults to `axis="wavelength"` like every
  other plot. `spec_1d(log_min=1e-6)` is now `db_min=-60.0`, in dB below the peak, as on
  `prop_2d` (`spectrogram` names its floor `db_min` too, at -40 dB by default). `DEFAULT_WAVELENGTH_RANGE`, `DEFAULT_SLICE_WAVELENGTH_RANGE`
  and `DEFAULT_TIME_RANGE` are removed.
- The array form of the compressors (`grid=`, `spectrum=` of `compress_taylor`,
  `compress_material`, `compress_mirrors`, `compress_gratings`, `compress_prisms`,
  `transform_limit` and `optimise_cep`) now takes the spectrum in the optics convention, the
  one `output["field"]` and `plane_field` return, so `compress_taylor(grid=grid,
  spectrum=run.plane_field(-1))` finds what `compress_taylor(run)` finds. A spectrum from a
  pulse's `build(grid)` is internal: pass `fourier.spectrum_to_optics(spectrum,
  kind=grid.kind)`.
- `solprop.processing.compression.apply_transfer` takes the output first, like every other
  processing function: `apply_transfer(output, transfer)` replaces
  `apply_transfer(transfer, output)`.
- The compressors and `apply_transfer` refuse a `modes=` selection the run does not have, or an empty one, with `ModeError`, as every other processing reader does, instead of `ProcessingError`: catch `ModeError` (or `ValueError`, which both subclass) around them.
- The reconstruction accessors of `solprop.processing.modal` (`electric_field`,
  `magnetic_field`, `reconstructed_flux`, `instantaneous_flux`, `coordinate_intensity`,
  `plane_nodes`) rebuild the run's reference tables from the required `guide=` and no
  longer take `tables` positionally: `electric_field(run, guide=guide)`. Pass
  `tables=` (from the new `solprop.processing.modal.reference_tables(run, guide=guide)`) to
  reuse one rebuild across many calls; a script no longer needs
  `solprop.translate.general.general_modal_route`. They read the last plane by default
  (`plane=-1`) instead of requiring `plane=` or `z=`. The tables alone are rebuilt by the
  new `solprop.translate.general.reference_tables`.
- A malformed `StatsSpec` (an unknown, repeated or reserved name, a bad window or region,
  a periodic subset that is not a subset or names a statistic no backend evaluates between
  planes, a period below 1, a missing far-field table) or `stats.ApertureSet`, an unknown
  profile or weighting passed to `stats.check_aperture_choices`, and a spec that does not
  fit a line grid (an aperture centred off `y = 0`, a half-plane bounded in y or an
  ellipse, or a spectral region whose `kappa_y` interval excludes zero) now raise
  `ProcessingError`, a `ValueError`, instead of `OutputError`, a `RuntimeError`: they are
  argument errors. Catch `ProcessingError` (or `ValueError`) where `OutputError` was
  caught, around building a spec or its apertures and around a line run's statistics
  tables.
- `StatDefinition.implemented` is removed: every statistic in `solprop.stats.CATALOGUE`
  is implemented, and the reserved-name refusal it served had no entries. Each
  `StatDefinition` now also says how a statistic is formed and treated (`evaluate`,
  `metric`, `weight`, `profile`, `plasma`, `general`, `advice`), and the name sets such as
  `METRIC_WEIGHTED_STATISTICS` and `GENERAL_MODAL_ACCESSORS` are derived from those
  fields, with unchanged members.

#### Scans

- The `Batch` scan executor is removed, with the batch machinery behind it on both
  backends (SEP 52): on the native backend it cost `size` times the memory of `Local` for
  no gain in speed. A script that imports `Batch` now fails at import: use `Local()` to
  run the points one after another on one reused backend, or `Pool()` to run them in
  parallel worker processes; `Queue` and `Slurm` spread them over controllers and cluster
  jobs. Every executor still replays a fixed schedule. Also removed:
  `solprop.driver.batch`, `solprop.backends.batch`,
  `solprop.backends.registry.select_batch`, `solprop.backends.BatchBackend`,
  `Backend.max_batch`, `StatsSpec.same_tables`, the reference's `NumpyBatchBackend` and
  `solprop_native.batch` (`NativeBatchBackend`).
- `run_scan` no longer takes `stale_age`: a `Local` or `Pool` scan holds its file's lock
  for its whole session, so a `running` point it finds is always taken up again, and the
  keyword never reached `Queue` or `Slurm`. Remove it from calls; a durable queue's lease
  is `Queue(stale_age=...)`, and now `Slurm(stale_age=...)` for the queue its tasks share.
  `python -m solprop.scan --stale-age` now reaches the tasks of `--submit` and
  `--emit-slurm`, and is refused without `--queue`, `--chunk` or a Slurm mode, where it
  did nothing.
- `solprop.processing.scans.open`, which shadowed the builtin `open`, is renamed
  `open_scan`, the name `solprop.sol` already gave it:
  `from solprop.processing.scans import open_scan`.

#### Backends and native

- solprop has exactly two backends, `native` and `numpy_ref`, with no tiers and no plugin backends ([ADR-077](docs/dev/decisions.md)). `solprop.backends.registry.BACKENDS`, `BackendEntry`, `REMOVED_BACKENDS` and `FAR_FIELD_BACKENDS` are removed; `BACKEND_NAMES` lists the two. A backend name that is neither, `numba_cpu` included, now raises `BackendError` naming both wherever it is requested, where `select` raised `ValueError` for an unknown one; pass `backend="native"`, `"numpy_ref"` or `"auto"`.
- Single and mixed precision are retired: solprop computes in IEEE 754 binary64 only ([ADR-077](docs/dev/decisions.md)). The `precision` keyword of `SimulationSettings`, the `Simulation.from_*` constructors and the `prop_*` functions, and a recipe's `precision` key, are gone (a recipe that gives it is refused as an unknown key); so are `solprop.translate.precision`, the reference's binary32 path (`NumpySingleBackend`), the run summary's precision row, the `precision` field of `solprop_native.BuildInfo`, the guide's single-precision page and gallery example, and every internal `precision` argument and field. The kernel's `run_options` reply lists the installed backends under `backends`, in place of `double` and `single`. To migrate, drop `precision=` from calls and the `precision` key from recipes.
- The experimental `mlx` backend for Apple GPUs is retired ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md) §6.6): `backend="mlx"`, in a call or a recipe, raises `BackendError` and never runs on another backend. The `solprop[mlx]` extra, the front end's MLX choice and the `metal` entry of the kernel's run options are gone; the front end shows a recipe's unavailable backend as it is named. With MLX's transform costs gone, the `transforms` keyword of `FieldGrid.from_limits` and `EnvelopeGrid.from_limits` (a recipe grid that gives it is refused as an unknown key), the `library` argument of `solprop.grid.fft_cost`, `solprop.grid.TransformLibrary` and `TRANSFORM_LIBRARIES`, `solprop.backends.registry.metal_available` and `SINGLE_ONLY`, and the `mlx_*` and `single_precision_rows` sizes of `solprop.backends.memory` are removed.
- A backend (`solprop.backends`, unstable within 0.x under ADR-058) is built for one
  problem and request and runs it in a session of its own; 0.2.0's direct stepping
  interface and Python step loop are gone
  ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md)).
  `Simulation.run`, `SimulationRunner`, scans and the `prop_*` functions do all of this
  themselves, with unchanged interfaces.
  `solprop.backends.registry.select(name, problem, request, ...)` and the backend
  constructors take the run's request after the problem, check the pair before they
  allocate and expose it as `Backend.request`; execution choices such as the node budget
  arrive as `solprop.backends.session.ExecutionOptions` (`options=`). A run starts with
  `backend.prepare(problem, request).start(start)`, or
  `solprop.backends.sessions.start_session`, from a `solprop.backends.session.Start`
  (`Start.entrance(problem)` for a fresh run), which also carries a resumed run's call
  ledgers and Adams history; `solprop.driver.run.run_problem` takes a required `start=` in
  place of `start_plane=`, and a caller no longer calls `set_initial` first. The `Backend`
  protocol loses its stepping members (`set_initial`, `propagate_to`, `observe`,
  `march_snapshot`, `restore_march` and the rest; `available_device_memory` is the module
  function `solprop_native.available_device_memory()`), and `timed_step()` is replaced by
  `Backend.timing_probe(start)`, whose `trial(z, dz)` takes one trial step that commits
  nothing and whose `field()` reads that trial's end state. Removed with the loop:
  `solprop.backends.driver`, `solprop.backends.multistep` (`CallLedger` is now
  `solprop.backends.ledger.CallLedger`), `solprop.backends.multistep_general`,
  `solprop.backends.low_storage.LowStorageMarch` (the NumPy reference's own marches are in
  `solprop.backends.numpy_ref.marches`), `solprop.backends.numpy_ref.admission` and
  `solprop.backends.exponential.refuse_formulation` (its one Adams refusal is
  `refuse_adams`), with `COUPLED_SECTIONS` and `EXPONENTIAL_REPRESENTATIONS` of that
  module, the reference backend's `helpers` attribute,
  `solprop.backends.registry.statistics_refusal`, `NativeBackend.far_field_statistics`
  and `solprop_native`'s `*_FIELDS` tuples. `reached` and `replay_tolerance` are now in `solprop.stepper.schedule`,
  and the general route's node chunk in `solprop.backends.node_chunk`
  (`general_node_chunk`).
- The problem descriptor between translation and the backends (`solprop.translate`,
  unstable within 0.x under ADR-058) describes one trajectory and leaves the run's policy
  to a separate request
  ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md),
  [SEP 52](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0052-backend-shape.md)).
  `Simulation`, `SimulationSettings` and the `prop_*` functions take the same arguments as
  before. `solprop.translate.problem.KernelProblem` is renamed `PropagationProblem`, with
  no alias. Its arrays carry no leading batch axis (the problem's `shape`,
  `initial.field0` and `initial.noise0`, the operator's value tables, `StageTerms.phi`,
  `Observation.field` and `noise_phase`, the periodic rows of `StepStats`,
  `ResponseBudgetError.field`, `RunEstimate.shape` and the fields that
  `BoundaryMonitor.power` and `SplitCrossing.occupancy` take), so code that indexed `[0]`
  drops the index; `Initial.batch_params`, `Flags.single_batch`,
  `assemble(batch_params=...)` and `plane_from_observation(member=...)` are removed. The
  route-specific fields `transform`, `flux`, `transverse`, `tdse` and `current_numerator`
  move into a closed union, `problem.route`, from the new module
  `solprop.translate.routes` (a `ModalRoute`, a `GeneralRoute` or a `SpatialRoute`);
  `problem.transform` still reads the route's transform, and `tdse_of`, `flux_of` and
  `transverse_of` read a route's own leaves. The problem no longer has `stepper` or
  `stats_spec`: the run's policy travels in the immutable
  `solprop.translate.run_request.RunRequest`, which `Simulation.run_request()` returns,
  and `assemble` returns a `Translation(problem, request)` pair
  (`problem, request = assemble(...)`). `PropagationProblem.validate()` checks the problem
  alone, the new `solprop.translate.problem.validate_run(problem, request)` adds the
  checks that read the run's policy, and `validate_launch`, `metadata_for`,
  `field_retention`, `check_snapshot_request`, `run_summary` and `check_derived_problem`
  take the request. A hand-built problem whose route, polarisation count, vector Raman
  terms or TDSE statistics a backend refused with `BackendError` is now refused with
  `TranslationError` (`solprop.translate.admission.check_general_route`). Moved:
  `node_kerr_tensor`, `node_kerr_form` and `node_delayed_maps` from
  `solprop.backends.numpy_ref` to `solprop.translate.general`, `QUADRATURE_ALARM` to
  `solprop.translate.modal`, `MARCH_SNAPSHOT_AUTO_BYTES` from `solprop.driver.run` to
  `solprop.translate.run_request`, and `MAX_N_POL` to
  `solprop.nonlinear.responses.MAX_N_POL` alone; `CompiledResponses` no longer takes
  `response_order`.
- The node chunk is the backend's execution choice, planned when the backend is prepared, not part of the translated problem (SEP 47, #361): `Transform.node_chunk` is gone, and `assemble`, `multimode_transform`, `free_transform`, `planar_transform` and `radial_transform` no longer take `node_budget` (`free_transform` no longer takes the time grid, nor `radial_transform` `n_pol`). `SimulationSettings.node_budget` keeps its meaning and its chunks, may change after translation, stays outside the resume key and reaches the backend through `ExecutionOptions(node_budget=...)` (`select(..., options=...)` or the backend's `options=`); an explicit budget is authoritative. `from_capillary`, `from_waveguide`, `prop_capillary` and `prop_waveguide` now default `node_budget` to `None`, the backend's choice (the same 64 MiB on a CPU build), and the general-guide refusal of `node_budget` now refuses any value other than `None`. The default budgets and the rule are in `solprop.backends.node_chunk` (`DEFAULT_NODE_BUDGET`, `DEFAULT_SPATIAL_NODE_BUDGET`, `plan_node_chunk`).

#### Errors, logging and imports

- `DriverError` is now a `ValueError` rather than a `RuntimeError`, as `GridError`,
  `PulseError` and `NoiseError` are: nearly every one is a refused argument, so
  `except ValueError` now catches a bad `n_save` as it catches a bad grid. Code that caught
  a `DriverError` as a `RuntimeError` should catch `DriverError` (or `SolpropError`).
  `Simulation.run` and the `prop_*` functions refuse a `resume` that is not `False`,
  `True` or `"interpolated"` with a `DriverError` naming `resume`, rather than a bare
  `ValueError`.
  The few failures of a scan's environment rather than of its request -- a refused memory
  query, a failed Slurm submission or queue lease refresh, a scan point interrupted in its
  worker -- raise the new `ExecutorError`, a `RuntimeError`.
- The refusals of a non-positive or non-finite number and of an unknown keyword now read
  the same across the design tools, pulses, gas flow, antiresonant tubes, the TDSE
  specifications and the processing and plotting functions: `<name> must be finite and
  positive, got <value>` and `<name> must be 'a', 'b' or 'c', got <value>`. A numeric
  string given where those functions expect a number is now refused rather than parsed.
- `solprop.log` has two reporter protocols instead of six. `ProgressReporter` now declares
  all six calls (`summary`, `started`, `step`, `plane`, `finished`, `interrupted`), each
  with a no-op default that a subclass inherits, and `ScanReporter` declares
  `point_reporter` (default `None`). `InterruptibleReporter`, `SummarisingReporter`,
  `PlaneObserver` and `WatchingScanReporter` are removed: an `isinstance` test against
  them becomes one against `ProgressReporter` or `ScanReporter`, and `observe_plane` stays
  an optional method that a reporter may define. A reporter that subclasses `NullReporter`
  or `NullScanReporter` needs no change. One written from scratch to the four basic calls
  must now also define `summary` and `interrupted`, or subclass `NullReporter` (or
  `ProgressReporter`) to inherit them; a run refuses it with a `DriverError` before it
  starts. Likewise a scan reporter must define `point_reporter` or subclass
  `NullScanReporter` (or `ScanReporter`).
- The packages re-export only what a user calls. `solprop.modes` keeps the modes, guides,
  collections, materials and the mode protocol, and now also exports the derived
  quantities of `solprop.modes.base` (`beta`, `beta1`, `beta2`, `beta3`, `alpha`, `zdw`,
  `aeff`, `loss_length`, `db_per_m`, `transmission`); its numerical machinery (the wall
  families and limits, connections, quadrature rules, `GasFillMixin`, tolerances) is
  imported from its submodule, for example
  `from solprop.modes.wall import worst_wall_limits`. `solprop.output` no longer
  re-exports `PlaneStore`, `PlaneLayout`, `CheckpointOutput`, `RetainingOutput`,
  `TerminalCheckpoint`, `StatedInput`, `serialise`, `resolve_metadata_write`,
  `package_versions` or the layout and convention constants; `solprop.driver` no longer
  re-exports `metadata_for` or `plane_from_observation` (import the latter from
  `solprop.driver.run`), and neither it nor `solprop.driver.run` re-exports `LogReporter`
  or `ProgressReporter`: import the reporters from `solprop.log`. `solprop.nonlinear`
  exports `OptmatRate`.

#### Front end and command line

- `solprop export` no longer takes the required `--python` flag: `solprop export recipe.toml` prints the Python script, and `--form python` names that form explicitly. Drop `--python` from scripts that call it.
- In the desktop front end, every sheet's *Saved planes* row offers *Evenly spaced*
  (`n_save`) and *Explicit positions* (`save_planes`), and typing into one form removes
  the other in the same undoable edit. A setup opens on the form it holds; the object
  sheets no longer turn a count into a list of positions, nor rewrite the positions when
  the length changes. An object-sheet count of 80 planes, which left out the entrance, is
  `n_save = 81`.

### Added

- `Simulation.run_request()` returns the run request translation built beside the problem,
  translating once, as `Simulation.translate()` does for the problem
  ([#619](https://github.com/LupoLab/solprop/issues/619)).
- The desktop front end runs every simulation and scan as a process of its own, which outlives the window and is followed from its record, and runs them on other machines over SSH too: a
  workstation, a Slurm cluster or a rented machine, picked on the Runs on line. Each run
  keeps its record in its folder there, so it survives a closed window or a dropped network
  and is found again on reconnecting; a Runs window lists every run on every machine, a
  results file is analysed on its machine, and a machine can be set up with solprop from the
  window. See [Running on other machines](docs/guide/front-end/machines.md).
- Added `solprop.output.capability.quantities`, `Quantity`, `QuantityKind` and
  `compression_refusal`: what a stored record's derived quantities are on its basis, and
  why the compressors refuse a basis. `solprop.capabilities.Quantity` and
  `QuantityKind` are the same objects, re-exported.
- Added `solprop.output.serialisation.deserialise`, the partial inverse of `serialise`
  that the record types use: it rebuilds an inlined array record and returns any other
  JSON value unchanged.
- `plotting.spectrogram`, `time_1d` and `spec_1d` take `plane=`, a saved plane's index (negative from the end; a sequence of them for the slices), as the processing readers do; giving both `plane` and `z` raises `ProcessingError`.
- Added `solprop.log.ResumeChoice`, the type `resume=` takes on `Simulation.run` and the `prop_*` routes, so their signatures and `help()` show `resume: bool | Literal['interpolated']` under a public name.
- `solprop scan --help` (and `python -m solprop.scan --help`) now explains every option, with its unit and default.
- `solprop calibrate` fits the native backend to the machine it runs on ([SEP 46](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0046-machine-calibration.md); [Calibrating solprop to your machine](docs/guide/performance/calibration.md)): in about 30 s (`--quick`), two minutes, or seven minutes (`--thorough`), it measures how the native backend should thread and plan its transforms here, and keeps a setting only where it reliably beats the built-in value. The profile is kept per user in the platform's cache directory (`SOLPROP_CACHE_DIR` moves it; `SOLPROP_CALIBRATION_PATH` adds shared read-only directories, such as a cluster's per node type), keyed by machine, build and allocation, and every later run applies it and records the settings it applied in its metadata (`calibration`). The first native run with no profile for its machine, build and allocation calibrates quickly by itself after a `CalibrationNotice`, and a scan calibrates its workers' allocation first; `SOLPROP_CALIBRATION=use` never measures and `off` ignores profiles. Without a profile (with `SOLPROP_CALIBRATION=use` or `off`, or on a device build), a run uses the built-in table keyed by operating system, which `BuildInfo`'s threshold fields report. `Simulation.calibrate()` and `solprop calibrate --recipe` refine the settings for one simulation, reused by every run and scan point of the same execution, and `--show`, `--export`, `--import` and `--clear` manage profiles.
- `solprop.sol` exports `StatsSpec`, which a session passes to `stats=`.

### Changed

- A coupled flow refused by its conditioning guard (the taper coupling of a lossy multimode capillary at the default `dz_max`, for one) now names the largest `dz_max` it admits, read exactly from its `exp(dz_max spread)` bound, instead of leaving the step to be found by trial (#159).
- `VincettiMode`'s effective core radius uses the coefficient Rosa, Melli and Vincetti (2021) print in their Eq. 10, `3 + 20 wavelength / core_radius`, instead of 10, so its index, dispersion and fitted area change while the API and the loss do not. For the tutorial fibre (15 µm core, six 9 µm tubes with 180 nm walls) at 800 nm `beta_2` moves from -479 to -471 fs²/m, and filled with argon its zero-dispersion wavelength moves 1.7 to 3.7 nm longer between 5 and 30 bar. The coefficient is not a parameter: results with the old value of 10 need solprop 0.2 (#160).
- The native backend's CPU transforms are faster on many threads ([#598](https://github.com/LupoLab/solprop/pull/598); [ADR-075](docs/dev/decisions.md)): a batch of transforms now threads by its shape, about one thread per row and the whole team only for many rows, instead of by its element count, and a multi-mode stage transforms its forward rows (projection, absorber, plasma currents) as one batch, as on a GPU (`SOLPROP_NATIVE_FORWARD_PACK=0` turns that off). The tracking cases ran 0.98 of their time on geometric mean on 18–36 cores of an Intel Xeon Gold 6240 and 16 of an AMD EPYC 7763, the few-mode capillaries and the one-dimensional free-space beam 0.80–0.95.
- On a Mac whose chip has cores of more than one kind, the thread budget is now the cores of the fastest kind (`hw.perflevel0.physicalcpu`, 6 on an Apple M5 Max rather than all 18), unless `SOLPROP_THREADS` is set: every thread of a parallel pass waits for the slowest, and five of six benchmark cases ran 1.17 to 1.49 times faster on the 6 top-tier cores (#333, ADR-070). Set `SOLPROP_THREADS` to use every core; the run's `thread_budget_source` records `"top-tier cores"`.
- Python processes solprop starts (a run from the window, directly or as a Slurm job, the window's kernel, and `Pool` workers) take `OPENBLAS_THREAD_TIMEOUT=20` unless it is set, as does the batch script of a Slurm scan (`solprop.driver.executors.Slurm`) for its controller, so NumPy's and SciPy's OpenBLAS pools no longer spin on every CPU for a moment as they load: importing the driver used 13.8 CPU seconds on a 72-CPU Linux machine, and now 0.75 ([#383](https://github.com/LupoLab/solprop/issues/383)). The performance guide says how to set it for your own scripts.
- A finished file run is readable through the handler it returned: `prop_*(...,
  output="run.h5")` and `Simulation.run` hand back a closed `HDF5Output` whose reads
  (`run["field"]`, `fields()`, `plane_field()`, processing functions and plots) open the file
  read-only for the one read and close it again, so no handle is held between reads. A
  suspended writer still refuses, and the refusal now says why. Once another run has written or
  continued a file at that path, the handler's read is refused, naming the file, and
  `open_file` reads what the file now holds.
- The README, the package metadata, the desktop front end's Help and the native backend's
  error messages now link the manual of the newest release (`/en/stable/`) rather than the
  development version (`/en/latest/`), and the installation page's advice for a platform
  without a native wheel now allows for the yanked 0.1.0.
- The transverse edge's read spacing has a growing backstop: `min(B, 4g/v_q)`, with `B` starting at `L/16` and doubling at each read whose reach has not grown by a tenth since it started, up to `L/4`. A free-space run whose spectrum holds far from its edge no longer takes extra steps for its reads. On the suite's `line` case the edge costs 2.9 % of the run where it cost 12.8 %, with 13 reads where it took 23 ([#396](https://github.com/LupoLab/solprop/issues/396)). A planar run also no longer evaluates its slab modes again at each run to set up the edge.
- The native backend now keeps the FFTW plans its runs measure by default, so each transform shape is measured once per machine and build instead of on every run. Plans are kept per transform in `wisdom.json` in the calibration store's directory for the machine and build, and a calibration profile's own plans take precedence. `SOLPROP_FFTW_WISDOM` now only moves this file. `SOLPROP_CALIBRATION=off` keeps no default file, and `solprop calibrate --clear` removes the plans. Plans kept by earlier releases are not read; their files can be deleted. The store is keyed by the machine fingerprint, which tells Apple silicon models apart (#136).
- The front end's service layer (its kernel process, run workers, live reductions and their
  messages) moved from `solprop_gui.service` into solprop as `solprop.service`, so a machine
  that only runs simulations for the desktop front end needs solprop alone, without Qt. It is
  front-end support, not part of the user interface, and may change without notice.
- The progress refusals of `solprop.log` (`set_default_progress`, `default_reporter` and
  `BarReporter`'s `period`) raise a `DriverError` instead of a bare `ValueError`
  (`DriverError` is now a `ValueError`, so `except ValueError` still catches them); and
  `configure_logging(file=...)` writes the log file as UTF-8 whatever the locale.
- The native backend's idle OpenMP threads now spin briefly within native work instead of sleeping at once: `GOMP_SPINCOUNT=10000` on GNU's runtime and, on LLVM's (macOS and Windows), a 1 ms block time inside native calls only. Waking sleeping threads cost 16 to 72 µs for each of a step's many short parallel regions; benchmark windows ran in about 0.8 of the time on an Apple M5 Max, two Intel Xeon Gold 6240 and a shared AMD EPYC 7763 node, and in 0.87 of it on an AMD EPYC 9B45 under Windows (ADR-071). Teams wider than a chip's fastest cores keep sleeping at once. Set `OMP_WAIT_POLICY=passive` to restore the previous behaviour.
- The native backend evaluates and finishes its statistics natively from a plan lowered once (SEP 47 section 6.4), so the default statistics of a modal, general modal, radial or free-space run no longer return to Python, and a general modal plane's statistics no longer copy the field to the host. A profile statistic (`density`, `pressure`, `core_radius`) reads a table of its path, and `zdw` a table of each mode's zero-dispersion wavelength along z made once before the run; their measured errors, at most 1e-13 of a profile's magnitude and 1e-6 of a wavelength, are recorded in the run's execution record under `statistics_tables`. A modal power weight that varies in z is summed in another order, a rounding-level change. The native backend records `zdw` as `nan` where the band holds no zero, as `numpy_ref` does, instead of raising, and refuses by name the metric statistics of a general modal basis whose metric varies inside one of its intervals. On every backend, a statistic the problem does not carry is refused by name before the run starts instead of at the first saved plane: a modal statistic such as `omega0` on a spatial run, a spatial statistic such as `beam_radius` or `absorbed_power` on a modal run (where `numpy_ref` used to return the peak ionisation rate as `absorbed_power`), the plasma integration diagnostics without a field-grid plasma column, and the electron density or peak ionisation rate without a plasma response.
- The gas-flow functions (`physdata.transport.viscosity`, `molar_mass`, `sound_speed` and the `gasflow` calculations) validate a composition by the rule `Mixture.fill` applies: its fractions must sum to one within the rounding of its entries (two ulps per entry) rather than within 1e-12, so a flow and a fill accept the same compositions. The refusal messages are the fill's.
- `ModeCollection.orthonormality` and `solprop.modes.collection.orthonormality`, and so the orthonormality check on a mode set given to a waveguide simulation, integrate the whole overlap matrix in one adaptive pass instead of pair by pair: 24 capillary HE1m modes in two polarisations take seconds instead of minutes, and agree with the pairwise `overlap` to its accuracy ([#879](https://github.com/LupoLab/solprop/issues/879)).
- Project and tooling: the benchmark harness gains performance-history rows for 0.2.0
  (`benchmarks/history/`, on the same nine hardware sets as 0.1.0) and `--counters` on
  `track` and `ab`, one separately reported run per worker with the native backend's
  structural counters (returns to Python by cause, native calls, attempts, planes,
  statistics rows, edge reads and host copies). History rows record the OpenMP wait policy
  and are compared only within one native build profile, and `track --append-history`
  refuses a native build stamped `+dirty` without `--allow-dirty`
  ([#138](https://github.com/LupoLab/solprop/issues/138)).
- A scan's workers ask for passive waiting instead of setting `OMP_WAIT_POLICY=passive` themselves, so that a user's own `OMP_WAIT_POLICY`, `GOMP_SPINCOUNT` or `KMP_BLOCKTIME` now reaches them, and so does a machine calibration's row for the workers' allocation ([SEP 46](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0046-machine-calibration.md)); without either they wait as before. Their recorded `openmp_wait_policy` reads `passive`.
- Snapshots now work with interpolated planes (`interpolate_planes=True`), which they refused before: a requested snapshot is taken at the end of the step that crossed the plane being saved, once every plane that step crossed has been saved, or at the next accepted endpoint, so its running checkpoint is a state the march passed through, which `resume=True` continues without `resume="interpolated"`, saving each later plane once. A step plane owed by a step that crossed an interpolated plane and ended on the next one is no longer saved twice at that position ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md)).
- A kept plane's field is exported once, straight into its stored form, with the same stored bits ([#346](https://github.com/LupoLab/solprop/issues/346), SEP 47). `MemoryOutput` hands the run the block row the plane will occupy, so the field is written once, where it is kept, with no host volume of its own; `HDF5Output` is handed one new array, which h5py writes into the plane's chunk without a copy. On a 108 MiB Cartesian plane the native backend's saved plane no longer allocates a field into memory and one fewer into a file, and a modal plane on `native` makes two field-sized arrays where it made three. For a custom store, `PlaneStore` gains `takes_exports`, `field_destination` and `save_exported`, with `solprop.output.records.StoredField` beside them; a store subclass that overrides `save` is still given every plane, with its field, through it.
- On a GPU build (CUDA or HIP) of the native backend, runs take the compiled session of a
  CPU build, with its coverage and its refusals
  ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md)),
  and device builds also refuse the Adams carrier frame by name. On an NVIDIA A40 (CUDA)
  the session takes the same steps, statistics and fields as the backend's previous march
  on the same device (dense Runge–Kutta planes and the transverse edge's ramp sums within
  rounding bounds); device builds are not yet qualified on either vendor. A saved plane's
  field crosses from the device once, into its destination, with no extra host copy.
- The native backend runs every run it admits in its own compiled session, with no Python
  step loop
  ([SEP 45](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0045-native-rk-march.md),
  [SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md)).
  Beside the Adams march it already had, it now steps the adaptive Runge–Kutta loop of
  `RungeKutta()` and the low-storage replay (`LowStorageRungeKutta`) natively, and the
  session also runs resumed runs, the noise models, dense output (`interpolate_planes`),
  the temporal boundary monitor, a free-space run's transverse edge, the Adams carrier
  frame on an operator stored as a z table (#255), and coupled flows wider than 16
  channels or with bins off their eigenbasis route, which 0.2.0 stepped with solprop's
  Python march; such a flow's step whose exponent would need more than 30 squarings is
  refused by name. A run's backend metadata says which loop stepped it (`adams_march`,
  `rk_march`). Some results move at the rounding level, because
  the Runge–Kutta error norm, the split collar's crossing limit and the transverse edge's
  safety-ramp shares are summed in another order: in a near-tie a split-scheme run's
  collar bucket can move one place, and an edge warning or stop may differ from
  `numpy_ref`'s for a share within a rounding bound of its threshold.
- A progress reporter now hears a run's attempted steps in batches, as the run's session delivers them: once per save plane, and at least every 256 attempts or 0.1 s in between. It no longer hears each step as it is taken ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md) section 5.3). Each attempt is still reported once and in order. As a result, a stop flag that a reporter sets lands up to one batch later, at most 256 attempts or 0.1 s, on every backend, the NumPy reference included. A flag set from outside the run is still polled between batches, as before.
- Each execution record now states what a restart keeps and restores, under `outcome.execution["restart"]`: whether a plane's or checkpoint's method history was `retained`, `omitted` or is `not_applicable`, with a reason (`explicit_policy`, `automatic_policy`, `automatic_size_limit`, `snapshot_required`, `unavailable_history`, `output_cannot_store`, `write_failed`, `incompatible_representation`, `unsupported_method`, `no_method_history`), and in a resumed execution what it `restored`, `reset` (a Runge–Kutta resume's proposal and norm memory, an Adams history set aside) or found `not_applicable` (low-storage), and that the boundary monitor was reconstructed from its persisted records. A resume now warns once (`SolpropWarning`) when an Adams history it expected was omitted by the automatic 256 MiB limit, was not exportable, or cannot be read back (including a write cut short); `resume_history=False` is recorded without a warning ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md)).
- Snapshots no longer require `step_planes=1`: a requested snapshot is taken at the next accepted endpoint, and where no plane is saved there the run writes a running checkpoint, in the existing terminal-checkpoint record with a matching `running` outcome, from which the snapshot and `resume=True` continue. The attempts and periodic rows since the last plane stay with that plane, once, and a later saved plane supersedes the checkpoint. A low-storage step abandoned in flight now falls back to the latest running checkpoint, or to the checkpoint the run resumed from, rather than to the last saved plane ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md)).
- On a CUDA or HIP build, a run with no `node_budget` and no node chunk now plans its node chunk within a quarter of the accelerator's free memory, through the same rule and response admissions as the host's plan, and never takes fewer nodes than the host plan at the route's default budget (#361). Most spatial runs on a data-centre GPU then evaluate their responses in one chunk, which took 0.74-0.92 of the default's time on an AMD Instinct MI300X, at the cost of space-domain buffers for every node at once (about 5 GB more on a 128 x 128 Cartesian filament). The run records `node_chunk_rule = "device"` in its backend metadata. CPU builds are unchanged.
- On macOS arm64 the native backend's CPU kernels now take SLEEF's 1-ulp AdvSIMD vector `exp`, `log` and `sincos` by default (`SOLPROP_NATIVE_VECTOR_MATH=AUTO`), as x86-64 builds do: on an Apple M5 Max the comb-to-continuum case ran 0.84 of its time at one thread, and the tracking cases 0.93 on geometric mean, with none slower beyond its spread (ADR-072, #339). Linux aarch64 keeps the system libm, where SLEEF measured level (1.00 on a Neoverse V2).
- Smaller speed-ups, each with the same results. Building a graded-index guide evaluates
  its material once per mode solve rather than once per finite element (the
  `grin_nonlinear` build and translation from 24 s to 16 s on one core), and a large
  free-space launch forms each distinct column's admittance once, in threads (a 384-node
  Kerr beam's launch from 12.6 s to 7.1 s). A run's fixed host cost is smaller: the first
  statistics no longer import `scipy.signal` (0.7 s), opening a run's output no longer
  digests its configuration a second time, and package versions are read once per process
  ([#347](https://github.com/LupoLab/solprop/issues/347)). Host passes too small to thread
  no longer read the CPU topology first (#556). On the native backend, free space's
  separable stage propagators go through its vector maths (`line` 0.89 of its time at one
  thread; [#338](https://github.com/LupoLab/solprop/issues/338)); radial transverse-edge
  reads synthesise their rows in one matrix product (radial filaments down to 0.75 of
  their one-thread windows on an Apple M5 Max); single-mode problems use Apple's
  Accelerate as they use OpenBLAS; and on Arm hosts the plasma column's band filter sums
  its taps in one pass (the plasma cases 1-6 % faster on an Apple M5 Max, #560).
- On Apple silicon, where the native backend's idle threads spin within native calls on the top-tier cores, it threads smaller passes: every size threshold is divided by 16, since a parallel region there costs about a microsecond and the cluster shares its L2 cache. On an Apple M5 Max at six threads the Raman GNLSE ran 0.70 of its time and the comb-to-continuum 0.91, none slower (ADR-073). Other platforms keep the previous thresholds, which measured faster there.
- The TDSE response runs on the native backend's CPU build, and `backend="auto"` now selects native for a TDSE run as for every other; `backend="numpy_ref"` still runs it, and a native GPU build refuses it by name (SEP 49).
- solprop no longer pins a Pyroraptor revision: a TDSE run uses whatever provider is installed (by default its latest `main`, until Pyroraptor has a release), and records the revision, build and execution space the provider reports; the provider's protocol version and its execution space against `TDSEExecution.device` are still checked (SEP 49).
- The TDSE response's atomic provider now runs in a worker process of its own, never in solprop's process, for presets, bases, consistency checks and runs alike; Ctrl-C, SIGTERM and a run's stop flag now stop a TDSE run during an atomic call, the call charged and the last accepted step checkpointed (SEP 49).
- The default search window of `modes.base.zdw` and `stats.zdw` (`stats.DEFAULT_ZDW_RANGE`) now starts at 150 nm instead of 100 nm, above the noble gases' vacuum-ultraviolet lines and fused silica's absorption edge, where a lossless solve takes silica as transparent and finds zeros with no meaning; pass `wavelength_limits` to search below it.

### Removed

- Removed the Roots button from a pinned value's editor in the desktop front end, which did nothing when pressed; the editor still takes the lowest or the highest root in the search range.
- Removed the hidden `--workflow` option of `solprop-gui`, which did nothing: the command now refuses it as an unknown argument.
- `solprop.exceptions.HostMarchWarning` is removed: the native backend steps every run it
  admits in its own session and refuses the rest by name, so no configuration issued it.
  Delete any import of it, or warning filter that names it, such as
  `ignore::solprop.exceptions.HostMarchWarning`.
- Building solprop-native from source: removed the `SOLPROP_NATIVE_GEMM_PROVIDER` option (every build uses the hybrid provider, `build_info().gemm_provider` is always `"HYBRID"`), the `cuda-custom`, `cuda-native` and `cuda-tpl` presets, `SOLPROP_NATIVE_BUILD_BENCHMARKS` and its GEMM microbenchmark, `SOLPROP_NATIVE_ENABLE_THREADS` (the Kokkos Threads host space; CPU builds run OpenMP) and IntelLLVM (`icpx`) support (Linux CPU builds take GCC 14 or newer, or Clang 14 or newer). A CPU build no longer needs a single-precision FFTW, and the wheels no longer carry one.
- The native backend's private host-march switches are retired as production modes ([SEP 47](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0047-run-ownership.md) §6.3): the environment variable `SOLPROP_ADAMS_MARCH` is no longer read, and `NativeBackend` no longer takes an `adams_march` keyword. They selected solprop's Python march on the native engine for A/B comparisons; every native run now steps in the native session. A problem whose operator or prefactor representation the native stage tables cannot read, which no built-in configuration produces, is now refused by name when the backend is built instead of being stepped with stage rows formed on the host.

### Fixed

- Recorded the position of a `resume="interpolated"` continuation in the
  `interpolated_resumes` annotation before its first step, so a session that stops or
  fails later still names where it restarted; before, only a session that finished was
  recorded ([#152](https://github.com/LupoLab/solprop/issues/152)).
- Fixed the `numpy_ref` definition of `on_axis_spectrum`, `aperture_on_axis_spectrum` and `spatial.node_spectrum` at a field grid's zero-frequency and Nyquist bins: they now weigh those bins as the analytic signal does, a quarter of an interior bin, as the native backend already did, so both backends agree there and the sum times `d_omega` is exactly the fluence ([#155](https://github.com/LupoLab/solprop/issues/155)).
- `modes.base.zdw` now searches the sampled sign of `beta_2` and keeps a sign change as a zero only where the analytic group delay has a resolved extremum and `beta_2` keeps each sign for 1.5 % in frequency on either side; a change that is not a zero blocks the search only where the group delay is not finite or not continuous (a gas line), and the fine structure of a narrow feature, such as fused silica's OH absorption bands near 1.38 and 2.7 µm, is passed over. So a gas resonance's poles are no longer read as zeros, a window whose ends agree in sign no longer hides the zeros inside it, and the answer no longer depends on the window: a standard telecom fibre reports its 1.3 µm zero from a 1550 nm reference on any window that holds it. Several zeros in the window raise `ModeError` naming them, where an arbitrary one was returned or `NoZeroDispersionError` raised; the new `near=` reference wavelength picks the nearest zero that no line separates from it. `stats.zdw` takes `near=` too, and the `zdw` run statistic and the recipe's mode preview pass the grid's reference wavelength, so a krypton capillary whose band reaches its 120 nm lines records and previews its 770.5 nm zero instead of `nan` (#157, #527).
- A hand-built fill of the dispersion-only `Air` entry, such as `Mixture.fill({"Air": 1.0}, 1.0)`, is now steered to `Mixture.air`: its refusals of Kerr (carrier or dispersive), plasma (which called it a custom species) and an explicit Raman selection all name `Mixture.air` for air with Kerr, plasma and Raman channels, and an `envelope=True` capillary run with `kerr=False`, which runs linear, logs that once at INFO (#164).
- Dropped optmat's internal tracker ids, references users cannot look up, from every
  optmat text solprop passes on: its range and absorption warnings (`MaterialRangeWarning`),
  the status reason of each material record (`MaterialRecord.status_reason`, and so the
  run's material manifest and `solprop.capabilities.species`) and the
  `MaterialStatusWarning` built from it, which also no longer doubles the reason's full
  stop. The rest of each text is unchanged
  ([#166](https://github.com/LupoLab/solprop/issues/166)).
- A `Local` or `Pool` scan that ends with an exception (an interrupt, a refused worker
  admission, a point that conflicts with the file) gives back the points it had claimed,
  and a rerun computes any point an earlier scan left `running`, rather than skipping it
  for ten minutes and reporting it as running
  ([#168](https://github.com/LupoLab/solprop/issues/168)).
- The Adams page no longer says that a linear run beside a frozen-residual coupled flow is accurate only to its `dz_max` whatever `rtol` ([#252](https://github.com/LupoLab/solprop/issues/252)): that run's error follows `rtol`. What was measured was a launch far below `atol / rtol`, which the error norm holds to `atol` and not to `rtol`, under any integrator; the solver page now says so.
- A `Simulation` now copies its `configuration=` when it is built, and `with_input` the
  caller's `configuration=` keys: dictionaries, lists, tuples and sets are rebuilt and
  arrays become read-only copies, so changing them before the run no longer changes the
  recorded configuration or its hash. `PiecewiseLinear`, `PressureGradient`,
  `FromCallable` (its declared positions) and `SeriesOfPath` keep read-only copies of the
  arrays and series they are given, so changing a profile's table after passing it to a
  simulation no longer changes the run or its record. `SimulationSettings` keeps
  `components` as a tuple copied from the sequence given
  ([#471](https://github.com/LupoLab/solprop/issues/471)).
- The run summary of a native free-space run no longer says its transverse edge is unwatched: every backend reads the edge, so the summary no longer decides by the backend's name ([#599](https://github.com/LupoLab/solprop/issues/599)).
- Preserved the original error and retained a retry owner when acquiring host BLAS
  limits and rolling them back both fail. The next acquisition retries the rollback
  before applying new limits, so a failed request no longer leaves a BLAS pool at its
  width indefinitely ([#697](https://github.com/LupoLab/solprop/issues/697)).
- `SimulationSettings` now refuses a `resume_history` that is not `True`, `False` or
  `None`. A recipe's `[execution]` table that wrote `resume_history = "none"` built a
  run, and a Python export, that kept the Adams history always, the opposite of what it
  said; omit the key for the automatic choice
  ([#703](https://github.com/LupoLab/solprop/issues/703)).
- A `SimulationRunner`, and the backend a scan keeps between points, is no longer reused
  for settings that name another backend or node budget: a scan point builds a backend of
  its own, and a direct `runner.run` after such a change raises a `DriverError` before it
  reads the input ([#705](https://github.com/LupoLab/solprop/issues/705)).
- The desktop front end no longer builds a class's sheet twice when the kernel answers its
  route's description twice, once for the description fetched ahead and once for the one
  asked as the setup opened; the second build replaced every widget on the sheet for
  nothing ([#791](https://github.com/LupoLab/solprop/issues/791)).
- Fixed a segmentation fault of the native backend on a CUDA build for compute capability 8.6 (`AMPERE86`, such as an NVIDIA A40): every radial run crashed in its first step, envelope or field, with or without a collar or statistics, with every stepper. The device GEMM's kernel is now a named functor; as an extended host-device lambda instantiated alike in several source files, a Release build called a null copy function. Other device targets and the other routes were not affected ([#815](https://github.com/LupoLab/solprop/issues/815)).
- An Adams run (`Multistep`, the default of the capillary interfaces) no longer silently ignores `SimulationSettings(interval_cap=...)`: the Adams march caps its steps by `Multistep(interval_cap=...)`, a different explicit `interval_cap` is now refused by name, and the run's stepper record and resume key carry the cap the march applied. A coupled-flow Adams run used to record `interval_cap=True` without being capped; it now records `False`.
- Fixed the Adams march dropping the attempt row of a rejected trial whose reduced
  proposal fell below `dz_min`: the completed trial is now recorded, on both the NumPy
  reference and the native backend, before the floor's `ConvergenceError` is raised; the
  proposal, accepted state and call ledger are unchanged (#651).
- The TDSE response's per-configuration memos and the envelope plasma's cycle integrals,
  which kept one entry for every configuration or field range met, now keep the sixteen
  most recent, so a long scan or front-end session no longer grows its memory with them.
- `solprop.capabilities.output` now states a spatial file's field in the run's stored unit
  (V m radially, V/m on a Cartesian or line grid, sqrt(W/m) per y frequency on a planar
  one) instead of sqrt(W), and no longer states a modal power, energy or spectral density
  for it, whose readers refuse a spatial file (#425).
- `scalar_paraxial` coupling into a capillary reports the omitted leaky-field physics for the field actually coupled, as the change of power launched into each mode. The recorded capillary envelope was measured only on Gaussian beams and equal-amplitude three-mode exits, so it understated the discrepancy for structured fields about tenfold: at delta = 2.5e-3 (a 75 µm capillary at 800 nm) a structured beam or a capillary exit of a few modes with arbitrary amplitudes changes the launched power by 1e-2 to 2e-2, against the 1.5e-3 the record allowed. The new envelope, evaluated against Marcatili's leaky HE1m field, is reported with scope `field`. Its mode range now bounds the highest HE1m radial order present, up to 24, rather than the channel count, so two polarisations of four modes are no longer counted as eight and a set such as HE1,25 to HE1,33 is refused rather than counted as nine.
- The `processing.scans.field_at_plane` reduction reads its own plane with `Output.plane_field`, so it evaluates on a run saved with `fields="planes"` whose chosen plane kept its field, rather than raising `OutputError`.
- The desktop front end no longer keeps every publication figure it exports in memory: the
  analysis process closes each figure once written, so a long session neither grows nor
  warns of more than twenty open figures.
- The desktop front end no longer shows a GNLSE fibre's results with a Noise and coherence page that could never be opened: no run is a seeded ensemble the page could read.
- The desktop front end's Home lists the workspace's runs on a thread, so a large or
  network-mounted workspace no longer blocks the window at each refresh; it lists the runs
  that have a results file.
- The desktop front end now says at the foot of its window when solprop's kernel fails to give the examples, the list of gases, the run options, a class's example or a sheet's curve, where Home or the sheet was left empty without a word.
- The hollow modes (`MarcatiliMode`, `VincettiMode`, the tabulated, rectangular and slab modes) now refuse an `alpha` callable that returns a non-finite or negative attenuation, or one of the wrong shape, with `ModeError`, as `StepIndexMode` does, instead of carrying NaN into `neff` or reading a negative value as gain; every family evaluates `alpha` through one helper.
- A `GasFlowWarning` about a capillary or hollow-core fill raised through a recipe, a scan
  or the service now names the caller's line, as one raised by a direct
  `Simulation.from_waveguide` call already did, instead of a line inside solprop.
- `solprop.physdata.ideal_gas_density`, and `density` and `pressure` with `ideal=True`,
  now refuse a NaN or infinite pressure, number density or temperature with a
  `MaterialError`, as the real-gas path already did, rather than returning NaN or
  infinity.
- `MemoryOutput.to_file` now writes the recipe a run was built from, so a recipe run kept in memory and written to a file can be resumed (`solprop resume`), read back with `Recipe.from_output`, and give its saved planes their basis identity, as the file an `HDF5Output` writes does.
- The boundary monitor's record counts each committed step once: a step left unchecked and then checked at its saved plane is no longer counted among both the checked (`steps`) and the skipped steps, so the two add up to the committed steps. Under interpolated planes, a plane that no check read since the previous one, as a later plane inside one step, records its collar and guard occupancies as unmeasured (`None`) rather than the previous collar reading and empty guards (#133).
- Fixed a native Adams trial whose source evaluation failed leaving its prediction in the
  state, so that the failed run's terminal checkpoint and march snapshot held the
  prediction instead of the last accepted step (#129).
- A native backend whose construction fails after its native workspace is built, by a
  refusal, an error or an interrupt, now closes the workspace before raising, rather than
  leaving it, and on a GPU build its device memory, to the garbage collector.
- A CPU build of solprop-native with `SOLPROP_NATIVE_ENABLE_OPENMP=OFF` is now refused when CMake configures it, with a message naming the options to set; it used to build and then be refused at every backend construction.
- Selecting the native backend with a malformed process-start setting, such as a
  non-numeric `SOLPROP_THREADS`, now raises a `BackendError` carrying the setting's
  message instead of a bare `ValueError` or `RuntimeError` from the package import, and
  `solprop.backends.available()` is documented as listing the installed backends.
- A process started from one that imported the native backend no longer reports the inherited `OMP_PROC_BIND=false` as the user's choice: its run metadata's `openmp_proc_bind` is `false`, as in the parent, rather than `environment: OMP_PROC_BIND=false`. The import marks the setting with `SOLPROP_NATIVE_PROC_BIND`.
- Setting `OMP_PLACES` without `OMP_PROC_BIND` no longer caps every solprop thread pool and scan at the one core GNU OpenMP binds the main thread to: the thread budget now treats `OMP_PLACES` alone as binding on, as libgomp does, and still believes a narrowing when `OMP_PROC_BIND=false` (#172).
- `OptmatRate` raises `MaterialError`, naming the species and the field, when optmat returns a NaN ionisation rate, instead of replacing it silently with the model's maximum rate; an infinite rate is still clipped to the maximum.
- An output file whose recorded execution status (`meta/outcome`) another build of the same output schema wrote now reads, as its run record does: an entry this build lacks is dropped and an absent one takes its default. A status that cannot be read is refused with an `OutputError` naming the file, where it used to raise a bare `TypeError`, and opening the file no longer leaves its handle open when it is refused.
- The boundaries guide reads a band's absorbed energy from saved planes with an exact interval formula in place of the trapezoid, which overcounted a strongly absorbed band's loss by up to twice; the medium's own absorption is now its own share (#573).
- A `Pool` scan point whose worker is interrupted, by Ctrl-C (which a terminal sends to
  every worker) or SIGTERM, is now a stopped point, given back so that a rerun computes
  it, instead of being committed as `failed` with a `KeyboardInterrupt` traceback.
- Fixed a recipe pinning the capillary's `pressure` beside a temperature path failing
  with a `TypeError` inside the solver: `solprop.recipe.pins.solve_pin` now refuses it
  with a `RecipeError` on the pin, since a pinned pressure needs one temperature.
- `GaussianPulse` now refuses a super-Gaussian order `m` that is not an integer of at least
  1, as `SpatialPulse` does; `PulseSum` and `SpatialPulse` refuse a beam given as a temporal
  pulse with a `PulseError` at construction instead of a `TypeError` at build time; and
  `PlanarPulse`'s printed form and the planar-grid refusal of a `SpatialPulse` name the
  `waist` keyword, not a `waist_y` that does not exist.
- A native run on a Python thread other than the one that imported `solprop_native`, such as a front end's worker thread, now keeps to the thread budget: each native call sets that thread's OpenMP default width to the runtime's and restores it afterwards, so FFTW's threaded loops and an OpenMP OpenBLAS no longer take every CPU between narrower teams. Issue #130's reproduction ran 9 to 19 times slower on such a thread on two Intel Xeon Gold 6240, and 1.45 times slower on an Apple M5 Max, where it now matches the main thread (#130).
- A Queue scan whose point owner exits while its process start is being read no longer fails with an unhandled `OSError`; the owner is treated as unidentified until the next check (#760).
- A recipe scan run on `Queue` or `Slurm` now records its recipe in the collected scan
  file, as on `Local` and `Pool`, so `Recipe.from_output` reopens it with its setup.
- The on-axis plasma statistics on a Gauss-Radau field-scale rule read the whole axis row on a one-component transform ([#663](https://github.com/LupoLab/solprop/issues/663)): when the modes have an axis field in a component the transform does not carry, as a rotated mode on `components=("x",)` does, the rule's axis node no longer stands in for the axis row, so the statistic keeps that component (its `hypot` with y on a field grid, the polarisation ellipse on an envelope grid) at the cost of one row scan.
- A real-gas speed of sound (`physdata.transport.sound_speed` with a pressure) checks only the equation of state it comes from: it no longer warns that a gas's transport model is provisional (methane's), nor refuses a temperature inside the equation of state's range but outside the transport properties' range.
- `refractive_index_minus_one` no longer loses precision at low pressure. It formed `n - 1` from `1 + chi1`, the cancellation it exists to avoid, so its relative error grew as the gas thinned: about 1e-12 for helium at 1 bar and up to 3e-7 at 1e-6 bar. It now forms it from `chi1` itself, which scales with the density to rounding.
- Fixed `coupling.regrid(..., crop_band=True)` between two grids that share a lattice but not an active band (an explicit `dt=`, or limit pairs with the same short-wavelength end): it now removes the light outside the target's band, as its `RegridReport` says, instead of copying it and leaving `couple` to refuse the plane.
- Fixed `solprop.output.resumability` reporting that a writer still holds a file when the
  writer lock could not be taken for another reason and the file's path contained the
  words "another writer"; it now tells a held lock by its error type, not its message.
- `Simulation.run(..., resume=True)` no longer replaces the simulation's own noise
  realisation with the one drawn from the resumed file's recorded seed. The redraw now
  belongs to the resumed run alone, so a later fresh `run` of the same simulation is no
  longer silently the resumed file's realisation; the resumed run itself is unchanged.
- Keyword routes built on two threads at once no longer leave the process's warning
  filters changed: each route's capture of the material warnings it names a keyword for
  now waits for another thread's to end, where two overlapping captures restored each
  other's filters and left every later warning recorded instead of shown.
- `Pool` scans now size their workers from the tightest control-group memory limit on the process's own path (version 1 and 2), not the root group's, so a scan under a systemd slice or other cgroup manager without Slurm variables is no longer admitted against the whole machine. An unreadable or malformed limit file, and a malformed `SOLPROP_SCAN_CPU_OFFSET` or `SOLPROP_SCAN_CPU_COUNT`, now raise `DriverError` naming the file or variable instead of a bare `OSError` or `ValueError` (#170).
- `solprop scan` reports a refused or failed scan as one `solprop:` line and exits with status 2, as the other commands do, instead of printing a traceback and exiting with 1.
- Printing a `Scan`, or showing it as a notebook cell's result, no longer raises for a
  string, object or empty axis.
- Rerunning a `Local` or `Pool` scan with every point already done no longer grows the scan file by rebuilding its consolidated `layouts`: they are rebuilt only when a point has been committed since they were last built, including by an earlier run that stopped before consolidating. Such a rerun now adds only its `executions` row (#169).
- The front end's analysis kernel keeps its own two-thread budget when the window is started with `SOLPROP_THREADS` set (the window's value still goes to its runs), and draws the figures it exports with matplotlib's file-only Agg backend rather than the platform's interactive one.
- `absorption_by_species` of a gas-filled mode raises `ModeError` for a single gas whose `susceptibility=` law is absorbing, instead of reporting zero absorption while the law's loss is in `neff`; declaring the gas as a component of a `Mixture` attributes it.
- A snapshot interval shorter than 60 s is honoured ([#600](https://github.com/LupoLab/solprop/issues/600)): the 60 s retry back-off now follows only a failed or deferred snapshot attempt, where every successful publication used to impose it too.
- The desktop front end's spectrogram reports the gate solprop used: with no gate given it
  showed a twentieth of the time range asked for, not of that range within the time window,
  so a range wider than the window showed a wider gate than the map's. The default gate is
  now given by `solprop.processing.fields.default_gate_fwhm`.
- `coupling.ScalarModeBasis.from_modes` admits several radial orders of one step-index fibre (HE11 with HE12, as LP01 and LP02), which it refused as modes of different fibres because each channel bounds its cladding at its own radius.
- A `ModeCollection` of step-index channels of one fibre, whose outer radii differ, now integrates `orthonormality()` and its mode matrices over the widest channel's disc instead of refusing the set it accepted, and channels built with `StepIndexMode.from_numerical_aperture` for one fibre are recognised as one guide; the new `StepIndexMode.same_guide` says whether two channels share a guide. `modes.collection.overlap` is now the pair's entry of `orthonormality`, integrated to the same 1e-12 and refusing non-convergence with `ModeError`, where it used `dblquad` at its default 1.5e-8 tolerance and only warned. It integrates the normalised product, so a supplied set of high-order capillary modes (from about 16 HE1m of a 75 µm capillary), whose normalisation integral is small, is no longer wrongly refused as not orthonormal.
- A run stopped by its own `stop=` flag now raises a failure to close its output, backend
  or TDSE archive, instead of returning as a clean stop with the error lost.
- The printed form of `TabulatedMode` and `TabulatedHollowMode` now says what their loss is (`loss=model`, `loss=none`, ...) and names the fill as the other hollow modes do (`Ar 1 bar`, `evacuated`), and `IndexTable`'s printed form calls its interpolation rule `loss_interpolation=` rather than `loss=`.
- The TDSE provider's worker process no longer receives the running script's own
  directory on its import path, so a module there named like a standard-library one
  (a script's `random.py`, say) is not imported in the worker in its place.
- Building a simulation no longer makes the caller's arrays read-only or keeps them by reference. Affected inputs: an absorber's rate arrays, the arrays passed to the translation layer's tables, `TabulatedDispersion`'s `omega` and `beta`, the backends' step histories, statistic rows and observations, and the `save_planes`, knots and dispersion coefficients that the stepper and simulation settings, `PathVariation`, `TaylorDispersion`, `InterpolatedDispersion` and `ModalSampling` used to keep as views. An array a caller passes in is copied once. Arrays that solprop builds itself, such as translation tables, grid axes and masks, memoised ionisation rate tables and a backend's exported state, are frozen in place and passed on without a further copy (#759).
- `VincettiMode` now compares by identity, like every other mode, instead of by value: its
  hash no longer changes when the mode logs its one-time gain warning, so a mode kept in
  a set or used as a dictionary key is found again afterwards.
- The `repr` of a mixture-filled `VincettiMode` names the mixture's gases and pressure (`He+Ar 2 bar`), as the other mode families do, instead of the bare word `mixture`.
- The temporal collar's walk-off integral, read by `warn_walkoff` and by `absorber(grid, walkoff=...)`, is now the rectangle sum over the periodic time axis, which is exact for the taper, rather than a trapezoid that left out one sample; a collar sized for a drift now removes exactly the stated `exp(-2Γ)` of its power, and the warning fires at the exact threshold (#490).
- The walk-off `SolpropWarning` of `solprop.boundaries.warn_walkoff`, raised when a capillary
  or hollow-core run builds its absorber, now names the caller's line instead of a line in
  solprop's own route code.
- Fixed the execution record of a run on Windows storing `None` for the host's
  `memory_bytes` and the run's `peak_rss_bytes`: they now hold the installed physical
  memory and the process's peak working set, read as the scan executors already did.

## [0.2.0] - 2026-11-07

solprop 0.2.0 adds a desktop front end, describes every run as a recipe that can be
checked, saved and rerun, and retires the numba backend in favour of the native one,
which is now required. Every break is listed first, under "Changed (breaking)", with how
to migrate (ADR-058).

Highlights:

- **solprop-gui**, a desktop front end, **experimental** in this release and published
  as a third distribution at solprop's own version (`pip install "solprop[gui]"`): it
  sets up, runs, scans and reads simulations without a script.
- **Recipes, the command line and design solvers**
  ([SEP 41](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0041-recipes-and-front-ends.md)): a TOML recipe
  for every route, the `solprop` command, pins that set a radius or a pressure from a
  zero-dispersion wavelength, a dispersive-wave wavelength or a soliton order, chosen
  launch modes, displaced and tilted beams, and parameter metadata for front ends.
- **The native backend is required**
  ([SEP 43](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0043-retire-numba-cpu.md)): `numba_cpu` and the
  numba and pyFFTW dependencies are gone, `pip install solprop` installs
  `solprop-native`, and new wheels cover Windows on Arm and x86-64 processors without
  AVX2.
- **Exact resume**: a file continues only under an identical configuration hash, as in
  0.1.0, a refusal names the fields that differ (ADR-066), and `solprop resume`
  continues a run from its file alone.
- **Output schema 2**: every field of a recorded dataclass is recorded, a `DataPulse`
  keeps its phase, large record arrays are stored beside the record's JSON, and a file
  no longer grows with the square of its planes. Read a 0.1.0 file with 0.1.0.
- **Transverse absorbing boundaries**
  ([SEP 40](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0040-transverse-absorbing-boundaries.md)): every
  free-space run carries a safety ramp by default, a designed real-space collar on
  request, and a boundary monitor that warns or stops when light reaches the edge; that
  edge is now read where the state lives
  ([SEP 44](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0044-native-edge-read.md)), so a device run
  copies no state to check it.
- **MLX performance**: compiled stages run a trial 1.5 to 2.6 times faster on an Apple
  GPU, single precision admits the Adams integrator, and single-precision grids are
  sized for MLX's transforms.

### Changed (breaking)

#### The native backend replaces numba

- The `numba_cpu` backend, and the `numba` and `pyfftw` dependencies, are removed
  ([SEP 43](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0043-retire-numba-cpu.md), ADR-064).
  `backend="numba_cpu"` raises `BackendError`, naming `native` and `numpy_ref`. A file
  written by 0.1.0 is refused by its output schema, as every file of another schema is:
  read it with `solprop==0.1.0`, which is also the rollback. To migrate, pass
  `backend="native"` (or leave `backend="auto"`), or `numpy_ref` for the reference.
- The settings that only `numba_cpu` read are gone: `SOLPROP_NUMBA_THREADS`,
  `SOLPROP_NUMBA_REGIME`, `SOLPROP_FFTW_THREADS`, `SOLPROP_TRANSVERSE_FFTW_THREADS`,
  `SOLPROP_PASS_TIMERS`, `NUMBA_DISABLE_JIT` and `NUMBA_NUM_THREADS`. Drop them from job
  scripts; they now do nothing. `SOLPROP_THREADS`, `SOLPROP_NATIVE_THREADS`,
  `SOLPROP_FFTW_PLAN`, `SOLPROP_FFTW_WISDOM` and `SOLPROP_BLAS_THREADS` stay.
- `solprop-native` is a required dependency, with no extra: `pip install solprop`
  installs it, and solprop is supported where it installs
  ([SEP 43](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0043-retire-numba-cpu.md)). On any other platform,
  including Intel macOS, ppc64le, musl and macOS before 14, the installer reports that no
  matching distribution exists; the installation page explains that and how to report a
  platform. The `native` extra is gone: install `solprop`, not `solprop[native]`.
- `backend="auto"` has no fallback: it is `native`, and refuses with no native package
  or on a processor below the floor, such as Arm below Neoverse N1. A TDSE response still
  resolves to `numpy_ref` and single precision to `mlx`. `numpy_ref` stays selectable by
  name, as the numerical reference and for the features only it runs. Where `auto`
  refuses, pass `backend="numpy_ref"` explicitly.
- `KERNEL_SCHEMA_VERSION` and `KernelProblem.schema_version` are gone, and with them the
  kernel schema number, and `solprop_native.BuildInfo.schema_version` is now
  `source_digest`, the SHA-256 of the C++ sources and `CMakeLists.txt` the extension was
  compiled from: a native run's record names it in `backend.settings` in place of the
  number. Neither enters a configuration hash or a resume check.
  `solprop_native.check_build()` takes no problem, and in an editable checkout refuses an
  extension built from other sources than `native/`, naming `uv sync --reinstall-package
  solprop-native` (ADR-068). To migrate, read `build_info().source_digest` where code
  read `schema_version`, call `check_build()` with no argument, and drop
  `solprop.translate.KERNEL_SCHEMA_VERSION` from imports and checks: solprop-native is
  pinned at solprop's own version, which is now the whole contract.
- solprop no longer checks a run's memory against a budget before allocating (ADR-065).
  `memory_budget=`, `SOLPROP_MEMORY_BUDGET`, `estimate_memory`, `estimate_guide_memory`,
  `solprop.driver.memory`, `MemoryBudgetError` and `MemoryBudgetWarning` are gone. A run
  that doesn't fit now fails with `MemoryError`, or is killed by the kernel or a
  scheduler. Scan workers and TDSE's `memory_limit` are still bounded; going over that
  limit raises `DriverError`, and it now covers atomic storage alone. Drop
  `memory_budget=` from calls and `SOLPROP_MEMORY_BUDGET` from job scripts; bound memory
  with the scheduler instead, and read `Simulation.estimate()` for an estimate.

#### Output files and resume

- The output schema is 2: a `DataPulse` records its `spectral_phase` (below), and every
  field of a recorded dataclass is recorded, at its default too. This release refuses a
  file written by 0.1.0, and every configuration hash moves, so a 0.1.0 run cannot be
  resumed; read such a file with 0.1.0. Code that reads a file with h5py meets these
  changes of layout:
  - `/meta/arrays/<name>`: a run record's numeric arrays of more than 4096 elements,
    which `/meta/json` now references (below);
  - `/record_arrays/`: the same arrays in a scan file, shared between points;
  - `/meta/outcome`: a Multistep call ledger's predictor orders as `[order, count]`
    pairs (below);
  - `absorbed_power`: 5 columns, where it had 4 (below);
  - a top-level `recipe` group in a run built from a recipe.

  Read files through `solprop.output` and `solprop.processing` where possible; they
  handle each of these.
- `resume` takes `False`, `True` or `"interpolated"`, and any other value is a
  `ValueError`: a mistyped word used to read as `True`. A resume continues only on an
  exact configuration hash, as in 0.1.0, and a refusal now names the fields that changed
  (ADR-066). A changed tolerance or integrator, an optmat release, a commit that adds or
  moves a recorded number, and another kind of machine are all refused; a long job has to
  stay on one CPU family to resume, since the record holds numbers computed on the
  machine that built it. An appending `HDF5Output` holds the file's own record as its
  `metadata` after a resume, not the one offered. To migrate, pass one of the three
  values; to continue under changed settings, launch a new segment from a saved plane or
  write a new file.
- An output file no longer grows with the square of its planes. `HDF5Output` rewrites
  `/meta/outcome` in place instead of deleting and recreating it at every plane, a saved
  plane builds and validates its run record once instead of nine times, and the step
  driver keeps only the error norms its controller reads, not one per accepted step: a
  Multistep run saved step by step (`step_planes=1`) costs 19.5 kB a plane at 707 planes
  and 19.3 kB at 3479, where it cost 23.8 kB and 31.5 kB. To get there a Multistep run's
  call ledger (`logical_calls` and `execution.response_calls` in the run's outcome,
  `/meta/outcome` in an HDF5 file) records its predictor orders run-length encoded, as
  `[order, count]` pairs, where 0.1.0 wrote one integer per accepted step. Code that read
  that list should expand the pairs, or read the record through `CallLedger.from_record`,
  which gives the orders step by step
  ([#80](https://github.com/LupoLab/solprop/issues/80)).
- `absorbed_power` has a fifth channel, `custom`, the power a `custom_absorber` rate
  removes, and its `spectral` channel is now the collar alone, so a frequency-selective
  loss reads apart from the numerical collar. The statistic's shape goes from `(4,)` to
  `(5,)`; the first four channels keep their positions and their sum stays `-dE/dz`.
  `Absorber.user_rate` holds the user's share of `spectral_rate`, which stays the total,
  so the operator does not move (#231). Code that read `absorbed_power[..., spectral]`
  as all the spectral loss under a `custom_absorber` should add the new `custom` column
  (index 4).

#### Free-space transverse boundaries

- A free-space run's transverse boundary is a `SpatialAbsorber`
  ([SEP 40](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0040-transverse-absorbing-boundaries.md)), given as
  `SimulationSettings.spatial_absorber` or the `spatial_absorber` keyword of
  `prop_radial`, `prop_free`, `prop_planar` and their `Simulation.from_*` builders. By
  default every radial, Cartesian, line and planar run carries a designed safety ramp on
  its outer 10 % of transverse wavenumbers, folded exactly into the operator, radial and
  planar included; `spatial_absorber=False` removes it. A real-space collar is designed
  on request, in the grid's room outside its requested size, from a protected band
  (`kappa`, `angle`, or the launch) and its width, not from the run length, and is
  refused by name where it cannot meet its budget. `TransverseCollar`,
  `transverse_collar_rate`, `SimulationSettings.transverse_absorber` and
  `Absorber.spatial` are removed, and `Absorber.collar_length` no longer sets a
  real-space rate. To migrate, drop `transverse_absorber=` for the default ramp, or pass
  `spatial_absorber=SpatialAbsorber(kappa=...)` (or `angle=...`) with a grid
  `collar_fraction` that leaves it room.
- Every spatial grid takes `collar_fraction` in place of `window_factor`, default 0, and
  puts the room it asks for **outside** the requested size on every geometry
  ([SEP 40](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0040-transverse-absorbing-boundaries.md)).
  `RadialGrid`'s `radius` is now the requested aperture, the Dirichlet boundary is at
  `outer_radius = radius * (1 + collar_fraction)`, and `n_r` counts every sample; the
  transform, the nodes and the effective area use the outer radius. Fractions of 1 and
  more are allowed. `FreeGrid(rx, nx, ry, ny)` and `LineGrid` lose their inert 10 %
  margin, so their spacing at the same sample count changes; give
  `collar_fraction=0.1` for the old grid. `RadialGrid(R, n_r)` keeps its wall and
  spacing. To keep a radial wall at `R` with a collar, give `radius=R / (1 + c)` and
  `collar_fraction=c`.
- A free-space run whose light reaches its transverse boundary now warns or stops, where
  it used to log and carry on
  ([SEP 40](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0040-transverse-absorbing-boundaries.md)). The
  boundary monitor reads the outer 5 % of the grid on every backend. It warns above 1e-6
  of the launch energy and stops at 1e-4, naming a size and a sample count to try, and
  `BoundaryCheck.transverse_budget` sets those levels apart from the time window's. The
  safety ramp's removal is judged at the same levels. Its monitor record reports a
  `transverse_status`, with `ramp_removed` and `spatial_removed`. Reads are at most
  `min(L/16, 4g/v)` apart, a ceiling on the step, so a low-source run takes a few more
  steps. A launch with more than 1e-4 of its energy in the ramp's band is refused. A run
  that now stops was losing light at its edge: enlarge the grid as the message says,
  request a real-space collar, or set `transverse_budget` deliberately.

#### Names, keywords and models

- Names and keywords with two meanings or two spellings are settled, with no aliases;
  `docs/dev/conventions.md` section 7 gives the rule for each. Rename the calls as
  listed:
  - `prop_2d`, `time_1d` and `spectrogram` take `time_range`, not `trange`, which stays
    the scalar window length on `prop_*`. `DEFAULT_TRANGE` is `DEFAULT_TIME_RANGE`.
  - `stats.zdw` and `modes.base.zdw` take `wavelength_limits`, not `wavelength_range`,
    as does `wavelength_to_axis`. `wavelength_range` is now only the attribute that says
    where a data model is valid.
  - `bandpass` and `Passband` take `spec_range`, not `limits`, as the plots and
    accessors do; `Passband.limits` is `Passband.spec_range`. A call passing the pair
    by position is unaffected.
  - `band_coherence` takes `db_min`, not `floor_db`.
  - `plotting.energy` and `plotting.stats` are `plot_energy` and `plot_stats`, the names
    they already had in `solprop.sol`.
  - `backends.protocol.StepHistory` is `BackendHistory`. Its `z` is each attempt's end
    and `output.schema.StepHistory`'s is its start, so the two no longer share a name.
  - `RUN_SUMMARY_ANNOTATION` moves from `driver.summary` to `output.schema`, beside the
    other annotation names. The stored name is still `"run_summary"`.
- `DataPulse.from_time` is replaced by the class `TimeDataPulse`: write
  `TimeDataPulse(t=t, field=field, energy=energy)`. It holds the time record and has no
  `omega`, `spectrum` or `spectral_phase`. The method kept the spectrum at the record's
  own bin spacing and splined its magnitude and phase, which cannot follow the fringes
  of pulses far apart: pulses at 100 and 600 fs in a record of 800 fs, of relative
  amplitude −0.9, came out 85 % wrong with no warning. The class evaluates the record's
  transform exactly at the grid's frequencies, 3e-12 from the direct sum on that case,
  less its mean: a baseline is an offset of the instrument, not part of the field.
- `get_spectrum` has no `noise_floor` keyword. Its annotation admitted `"subtract"`,
  which it always refused: an amplitude has no part that is the floor's power, so only
  `get_spectral_density` subtracts it. Drop `noise_floor="keep"`, the default, from a
  call that passes it; the result is unchanged. A call that still passes it raises
  `TypeError` (#96).
- `solprop.optics.Material` refuses a `temperature` for a glass or a mixture with
  `MaterialError`, where 0.1.0 ignored it: drop the argument there. The `temperature` of
  `Material`, `ModeCollection.slab` and `ModeCollection.vincetti` now defaults to
  `None`, which a built-in gas reads as room temperature
  (`solprop.constants.ROOM_TEMPERATURE`, 293.15 K) as before; given a `mixture=`, `slab`
  and `vincetti` now take the mixture's own temperature, where 0.1.0 refused the mixture
  beside its room-temperature default
  ([#158](https://github.com/LupoLab/solprop/issues/158)).
- `Mixture.fill`, `Mixture.air` and `Mixture.with_fill` refuse `floor=` beside a
  constant pressure or a supplied `ZProfile`, and `with_fill` refuses it without a new
  `pressure=`, with a `MaterialError`; the simulation constructors and
  `prop_capillary`/`prop_waveguide` refuse `pressure_floor=` in the same cases. 0.1.0
  accepted the floor there and ignored it. Drop the keyword where the pressure is
  constant or a profile; it applies only to end pressures or a stage table (#165).
- An envelope run's frame beside a third harmonic now follows one rule,
  `solprop.translate.responses.declares_harmonic_carrier`, which translation checks
  against the compiled harmonic carrier (#77). Two things change for users. First, an
  explicit `Frame(omega0, subtract_beta0=True)` beside a `KerrResponse` or
  `DispersiveKerrResponse` with `thg=True` on an envelope grid is now refused with a
  `TranslationError`, where it was accepted and drove the harmonic with a spurious phase
  mismatch: drop the explicit `frame=` to take the co-moving frame, which keeps `beta_0`
  there, or pass `Frame(omega0, subtract_beta0=False)`. Second, a Raman response's `thg`
  (the `RamanResponse` default is `True`), which an envelope grid ignores, no longer
  keeps `beta_0` beside `KerrResponse(thg=False)` when no frame is given: such a run,
  built from explicit responses or on a spatial route, now removes `beta_0`, so its
  stored envelope's carrier phase differs from before while intensities and spectral
  densities agree to the stepper's accuracy, and its run record now states the frame its
  operator used. The keyword interfaces, which set the Raman flag from `thg`, are
  unaffected.
- `mode_average=True` beside `tdse=` is refused by name when the simulation is built. It
  used to build, then fail at translation with a message that did not name it; such a run
  never ran, so drop one of the two.

### Added

#### The desktop front end

- The desktop front end, `solprop-gui`, **experimental** in this release: its window,
  its workflow and its files may change without notice before 1.0. It is a third
  distribution, built from `gui/` in this repository at solprop's own version; install
  it with `pip install "solprop[gui]"` and start it with `solprop-gui`. It sets up, runs
  and reads simulations without a script, and has a chapter of its own in the user
  guide:
  - Home offers a problem class for each common geometry (capillary, antiresonant fibre,
    radial filament, Cartesian and line beams, GNLSE, step-index and graded-index
    fibres), each starting from a few chosen examples, and a waveguide designer that
    needs no pulse; a recipe or results file of another route opens on a form built from
    solprop's parameter metadata;
  - each class has one setup sheet, checked as it is edited, with the numbers solprop
    computes for it and a preview plot; a number such as the soliton order can be typed
    as a target, which writes the recipe's `[pins]`;
  - runs go in separate processes with live views, stop and resume, or in a service
    process that keeps them going when the window closes;
  - results are read on pages of the class, all at one plane, with plot tools (zoom,
    readouts, widths at half maximum, peaks) and publication figures drawn by
    `solprop.plotting`;
  - scans run a setup over a grid of its parameters, record bands, spectra and pulses,
    and open any point as a setup;
  - every setup saves as a recipe or shows as a Python script.

#### Recipes and the command line

- Recipes ([SEP 41](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0041-recipes-and-front-ends.md)):
  `solprop.recipe.Recipe` reads a TOML description of a run, with quantities in their
  units (`"125 um"`, `"1.2 bar"`), checks it (`check()`, each issue at its parameter
  path), builds and runs it, saves it and exports it as the Python script it stands for
  (`to_python()`). Example recipes ship with the package (`Recipe.examples()`). Errors
  and warnings that concern a value carry its `parameter`; writing TOML takes the
  `tomli-w` dependency. A run built from a recipe records it in a top-level `recipe`
  group of its output, as written and as resolved (the recipe that rebuilds the run).
  See [recipes and the command line](https://solprop.readthedocs.io/en/stable/guide/setup/recipes.html).
- Recipes on every route. The `gnlse` and `capillary` recipes came first; `radial`,
  `free` and `planar` recipes write the grids, medium, responses, beam and settings as
  tables of registered types (`RadialGrid`, `FreeGrid`, `LineGrid`, `PlanarGrid`,
  `SpatialMedium`, `KerrResponse` with `gamma3`, `EnvelopePlasmaResponse`,
  `PlasmaResponse`, `OptmatRate`, `SpatialPulse`, `PlanarPulse`, `SimulationSettings`,
  `PIController`, `default_spec`, `SpatialAbsorber`), the absorber under `settings`;
  `Recipe.preview_input()` gives a free-space beam's power, energy and fluence at the
  launch plane, and `Recipe.modes()` the planar route's slab channels. A GNLSE recipe can
  hold a step-index fibre: `StepIndexMode`, with `glass` or an index for its core and
  cladding, is its `fibre`, and `gamma = "none"` spells the `None` that derives the
  coefficient from `n2` and the fibre's area (#472). A waveguide recipe can hold a
  graded-index fibre: `ModalGuide.on_grid` builds a guide from a provider with its knots
  and node rule taken from the time grid, and `GradedIndexProvider`,
  `PowerLawPermittivity`, `IndexMaterial` and `MaterialKerr` are registered (#473).
- The `solprop` command (also `python -m solprop`) runs, checks and exports recipes, and
  forwards `solprop scan`. `Simulation.run(stop=...)` takes a flag that stops the run,
  writes its state and returns, and `solprop run` stops cleanly on Ctrl-C.
  `solprop resume` and `solprop.recipe.resume_file` continue a run from its file alone,
  and `solprop.output.resumability` says whether a file can continue, from where and
  with which `resume=`, whether it can rebuild itself, and, on request, whether the
  rebuilt run's hash matches.
- Scans from recipes: a recipe's `[scan]` table gives `Recipe.scan()`, ready for
  `run_scan`. `run_scan(stop=)` takes the same flag as a run: Local and Pool stop the
  point in flight, Pool through a message on the worker pipe, Batch between groups; a
  stopped point is not committed and a rerun computes it; Queue and Slurm refuse it.
  `run_scan(progress=)` accepts a `solprop.log.ScanReporter` (and a
  `WatchingScanReporter` for each point's run, relayed from Pool workers).
- Design solvers for any guide ([SEP 41](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0041-recipes-and-front-ends.md)):
  `solprop.tools.solve_parameter` finds every value of a guide or fill parameter
  (a radius, a pressure, a core size, a wall thickness) that meets a target, `ZDW`,
  `RDW` or `SolitonOrder`, discarding sign changes through a wall resonance, and
  returns them as `DesignRoots` with the attainable range when there is none.
  `tools.radius_zdw` inverts `zdw` in the radius; `tools.soliton_peak_power` and
  `tools.pulse_energy` give the pulse for a soliton order. A recipe's `[pins]` table
  sets a value from such a target (`Recipe.resolve()`, `Recipe.pin_roots()`), solved at
  each build and each scan point and recorded with the run. `solprop.grid.suggest`
  proposes `wavelength_limits` and `trange` from the input pulses, as a starting point.
- Previews before a run: `Recipe.modes()` and `Recipe.preview_input()` show the mode set
  and the launched pulse. `Recipe.modes()` gives each mode's `beta`, `beta2`, effective
  index, group delay (`beta1`), third-order dispersion (`beta3`), nonlinear coefficient
  (`gamma`), loss, effective area and zero-dispersion wavelength over the band; the new
  `solprop.modes.base.beta3` differences the analytic `beta1` twice. It also gives each
  mode's phase matching to a soliton at the pump in the launch mode: the
  `phase_mismatch` of a dispersive wave in that mode over the band and its phase-matched
  wavelengths `rdw` (intermodal for every mode but the first), with the soliton's
  nonlinear wavenumber where the recipe's pulse and fill give one. The mode set says
  which (`pump`, `nonlinear`). The GNLSE route has a mode preview too: its one specified
  mode, phase-matched with the recipe's `gamma`.
- Parameter metadata for front ends: `solprop.recipe.parameters` gives each route
  keyword's forms, units, display unit, default rule and manual section, and
  `solprop.recipe.metadata.parameters` takes a registered type's name
  (`"GaussianPulse"`, `"PressureGradient.two_point"`, `"RadialGrid"` and the rest) and
  gives its keywords the same metadata: forms with units and ranges, a level, a one-line
  summary, a display unit, a manual anchor and the signature's default.
  `solprop.recipe.metadata.per_unit_width(route, values)` says when a recipe's pulse
  energy and peak power are per metre of y (a waveguide recipe of slab modes), and the
  waveguide route's energy and peak-power summaries say so, so a front end shows J/m and
  W/m there.
- Capabilities: `solprop.capabilities.route` lists a route's keywords, their values and
  the rules that couple them, each refusal naming its rule (`SolpropError.rule`);
  `solprop.capabilities.species` what a gas admits: its ionisation models with their
  status, its Raman response, and its data ranges; and `solprop.capabilities.output`
  what a results file can give: its basis, which quantities are physical fluxes, which
  planes keep fields, which operations its readers refuse and why.
- `Simulation.estimate()` estimates a run's memory, its output size and the cost of one
  right-hand-side evaluation; it is an estimate only, and nothing is admitted or refused
  on it. `Simulation.output_bytes()` is its part that times nothing: the size of a run's
  output without constructing a backend, for a front end to show as the setup changes.

#### Example recipes and tutorials

Every route now has a recipe a front end can start from, each mirroring a tutorial built
with the plain `prop_*` interface:

- `Recipe.example("hollow_rectangular")`: an argon-filled hollow silica channel in its
  lowest x-polarised mode, on the waveguide route.
- `Recipe.example("radial_kerr")`: a collimated beam in argon under the Kerr effect on a
  Hankel grid.
- `Recipe.example("filament")`: a filament in argon with plasma, with a tutorial that
  reads one.
- `Recipe.example("line_beam")`: a line beam on a `LineGrid` under the Kerr effect
  (#476).
- `Recipe.example("crossing_beams")`: two beams crossing in argon whose interference
  fringes the Kerr effect focuses, from which the desktop front end's Cartesian class
  starts; a one-beam Cartesian recipe still opens, on a one-beam sheet.
- `Recipe.example("step_index_fibre")`, the strand of the step-index tutorial (#472), and
  `Recipe.example("graded_index_fibre")`, with a new tutorial (#473).
- `Recipe.example("fibre_supercontinuum")`: the canonical photonic-crystal-fibre
  supercontinuum of Dudley, Genty and Coen (Rev. Mod. Phys. 78, 1135 (2006), Fig. 3),
  also in the supercontinuum gallery, which the desktop front end lists for its GNLSE
  class.
- The Cartesian and planar tutorials and the planar compressor ship as examples.

#### Pulses and launches

- `solprop.pulses.load_spectrum` reads a measured spectrum from a text file (frequency
  or wavelength, power density, and an optional phase) into a `DataPulse`. A wrapped
  phase column is unwrapped only where the power is above a noise floor, a phase in
  the FFT sign convention of a Luna.jl file is read with `phase_convention="fft"`, and
  a wrapped column sampled too coarsely to unwrap is warned on
  ([SEP 41](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0041-recipes-and-front-ends.md)).
- `prop_capillary`, `prop_waveguide` and their `Simulation` constructors take `launch=`,
  which puts each pulse into chosen modes with a share and an optional phase:
  `launch={"HE1,1": 0.9, "HE1,2": {"share": 0.1, "phase": 1.57}}`, or a list with one
  mapping per pulse of `pulses=`. Modes are named as `channel=` names them; the shares
  are energy fractions, and on a guide that declares a change of basis a coordinate
  split scaled to the pulse's energy under the flux metric. The run records the launch
  as `configuration["modal_launch"]`, which a resume compares; a run without one
  records nothing
  ([SEP 41](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0041-recipes-and-front-ends.md)).
- `SpatialPulse` takes `displacement=(d_x, d_y)` and `tilt=(theta_x, theta_y)`, as
  `coupling.Alignment` defines them, applied at the launch plane on a Cartesian grid
  with the energy set after them; a tilt the grid's band, window or time window cannot
  carry is refused, and so is either on a radial grid, a y component on a line grid, a
  `PlanarPulse` and a guide's incident beam. A record without them reads as an unmoved
  beam
  ([SEP 41](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0041-recipes-and-front-ends.md)).
- `pulses.SpatialPulseSum` launches several beams together on the free-space routes, the
  sum of its `SpatialPulse` members' fields, each built and scaled as it would be alone:
  two beams crossing at an angle, a pump beside a probe. Recipes hold it
  (`type = "SpatialPulseSum"`, `beams = [...]`), so a crossing-beam run is a recipe.
- `Simulation.with_input` and `SimulationRunner.run` take `input_identity=`, a string the
  run record holds with the array's dtype and shape (`solprop.output.StatedInput`) in
  place of the SHA-256 of an array input's bytes. Without it, every hash is unchanged.
  The identity is not checked: two different arrays stated alike have one configuration
  hash, so a wrong identity passes a resume and a scan's cache. A derived run no longer
  digests its parent's input to check its `configuration=` keys either (#449).

#### Routes and interfaces

- `prop_waveguide` and `Simulation.from_waveguide` take `interpolate_planes` and
  `step_planes`, and `prop_capillary`, `prop_waveguide` and their constructors take
  `polarisation_taper`, as `prop_gnlse` does; `step_planes` defaults to `None` on
  every interface that takes it, which on `prop_gnlse` behaves as its `0` did. The
  guide lists the deliberate differences between the routes' keywords
  ([SEP 41](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0041-recipes-and-front-ends.md)).
- `Simulation.from_radial`, `from_free` and `from_planar` take `absorber` and
  `absorber_scheme`, as `prop_radial`, `prop_free` and `prop_planar` and the modal
  `from_*` do.
- One table of the route defaults, `solprop.driver.defaults.ROUTE_DEFAULTS`, with the
  functions that resolve each default (`default_rtol`, `default_integrator`,
  `default_controller`, `default_scheme`, `resolve_noise`); the run record's new
  `defaults` entry (`DefaultsResolution`), the start-of-run summary and the settings'
  display say which of the integrator, `rtol` and the collar scheme took the route's
  default, and the summary names a Multistep carrier frame
  ([#87](https://github.com/LupoLab/solprop/issues/87)).
- `precision="single"` now admits the Adams integrator, `Multistep()` in its exponential
  formulation, on `numpy_ref` and on `mlx`, where its history stays on the GPU and each
  trial's flow, moments and compensation are formed there in double-float arithmetic.
  Binary32 Adams agrees with binary64 Adams to the method's own truncation on eight
  survival cases (the guide's single-precision page has the record), and on the
  capillaries it is closer to the binary64 result than binary32 Runge–Kutta is. A
  single-precision Adams history now resumes in binary32. A single-precision run now
  takes each interface's own default integrator, as a binary64 one does: `Multistep()`
  on `prop_capillary`, `prop_radial` and `prop_planar`, where it was `RungeKutta()`.
  (#342)
- `SOLPROP_REQUIRE_DEVICE` (`cuda`, `hip` or `any`) makes a run refuse before allocating
  anything unless it would execute on a native device build that sees a device, so a job
  doesn't fall onto a CPU wheel that a new release installed over its source build.
- `solprop.backends` exports `thread_budget` and `ThreadBudget`: how many threads a
  process may run at once, and the limit that sets it, for a front end to show.

#### Output, observers and handlers

- A reporter that implements `observe_plane` (`solprop.log.PlaneObserver`) is shown each
  saved plane as a lazy view, whose spectrum, field, power and spectral density come
  from the processing functions, fetched from a device only on request; a failing
  observer is detached and the run completes. On a spatial run, `PlaneView.stored()`
  returns the plane's stored spectrum (what the `solprop.spatial` functionals take with
  the run's `SpatialFlux`) and `PlaneView.field_plane()` the plane as
  `processing.field_plane` reads it, whose `spectral_energy` is the beam's energy per
  bin.
- `solprop.output.RetainingOutput`, the documented protocol for a handler of your own
  that takes field-free planes: its one method, `retain(retention, field_shape)`, is
  called once per run, after `open` and before any `save`, with the rule resolved against
  the run's planes. A run that keeps fewer than every field used to look the method up
  without declaring it anywhere (#450).
- `solprop.output.CallbackOutput`, an output handler built from a callable: it gives each
  saved plane to the callable and keeps nothing, so a reducing scan on
  `SimulationRunner` is a few lines and costs no volume beyond the plane's own.
  `check_cache`, `resume` and `resumability` now refuse any output handler by name
  (#499).
- `processing.save_field_plane` and `processing.load_field_plane` keep a `FieldPlane` in
  an HDF5 file with its own schema version, so a saved plane can launch another run
  later. A recipe can't yet name one as its launch (#456).

#### Free-space readers and apertures

- Readers of a radial beam from its file, in `solprop.processing`: `on_axis_spectra`,
  `radial_spectrum`, `far_field`, `on_axis_power` and `on_axis_spectrogram`.
  `solprop.tools.beam_params` gives a Gaussian beam's Rayleigh range, critical power,
  power ratio and Marburger collapse distance, and `beam_through_lens` the waist a lens
  makes.
- `processing.spatial_grid_of` returns a saved spatial run's transverse grid from its
  record, and `processing.fluence_map` lays one saved plane's fluence out on its axes, in
  any bulk medium and for a file written by a script. `node_fluence` now also reads
  radial and Cartesian runs without a gas mixture. A hybrid planar file is refused by
  name (#455).
- `solprop.spatial.spatial_energy_spectrum(spectrum, flux)` splits the energy that
  `spatial_energy` measures into frequency bins, in J (J/m on a line), on radial,
  Cartesian, line and planar planes, and the bins sum to the total. It is not the density
  `beam_spectrum`. The coupling elements used it privately, and their reports do not
  change. On a spatial file, the spectral readers' refusal now names it on every route,
  planar included ([#184](https://github.com/LupoLab/solprop/issues/184)).
- `solprop.spatial.spatial_power`, `spatial_intensity` and `on_axis_trace`, and
  `solprop.processing.on_axis_power`, take `oversampling=`, resampling the time axis by
  zero-padding the spectrum as `get_power` does, so a beam's pulse is drawn smoothly and
  its peak found between samples. `solprop.processing.time_axis(grid, oversampling)`
  returns the times they lie on.
- An `ApertureSet` row may be an ellipse, a rectangle or a half-plane (`shapes`,
  `extents`), with its own edge profile (`profiles`), so a far-field statistic can
  express an instrument's mask: a knife edge at a fixed position in a far-field plane,
  whose wavevector moves with frequency, no longer needs the field on the host. A
  half-plane is half-open and tiles the columns with its complement. Line grids take
  half-planes bounded in x and rectangles, and the offline `Aperture` takes the same
  shapes. Unset, the new fields leave every existing result as it was (#446, part of
  #186).
- `absorber(grid, walkoff=...)` sizes the temporal collar from a group-delay drift over
  the grid's own length, counted over both edges, as `warn_walkoff` checks, and leaves
  the spectral rate alone (#226). The [boundaries guide](docs/guide/numerics/boundaries.md)
  now also says that `boundary_N` gives a slice its own strength and that
  `boundary_length=parent.reference_length` keeps the parent's, and gives a recipe for a
  [spectral walk-off absorber](docs/guide/numerics/boundaries.md#a-spectral-walk-off-absorber)
  through `custom_absorber`, for runs whose walk-off can be predicted, with its geometry,
  its strength, its limits and a per-band loss check (#226).
- The [Cartesian chapter](docs/guide/free-space/cartesian.md) gives a reading of the risk
  of transverse aliasing, the beam's energy outside `|k| <= k_max / 2` from
  `region_spectrum` and `beam_spectrum`, tested through `FreeGrid` runs, and states what
  the proxy leaves out (#216).

#### Plotting

- Cross-section drawings in the library
  ([SEP 41](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0041-recipes-and-front-ends.md)):
  `solprop.plotting.geometry.outline` gives the outline of a capillary, antiresonant,
  step-index, graded-index, rectangular or planar guide, or of a radial, Cartesian, line
  or planar grid, as shapes in metres; `draw(ax, guide, palette=...)` paints it in
  Matplotlib, and `thumbnail(route, representation, size)` makes a small figure of a
  route for a front end's picker. Colours come from an explicit `Palette` (`LIGHT`,
  `DARK`). The user guide's cross-section figures draw their outlines from it.
- `solprop.processing.get_spectrogram` returns a plane's spectrogram as data (gate
  positions, spectral axis and map, per unit of the axis asked for, with a `bandpass=`
  window), the map `plotting.spectrogram` draws, so a front end can draw it
  interactively.
- `solprop.sol` exports `wavelength_to_axis`, which the plots' documentation sends the
  reader to.

#### Distribution and benchmarks

- `solprop-native` wheels for Windows on Arm (`win-arm64`), and an x86-64-v2 build
  beside the x86-64-v3 one in the Linux and Windows x86-64 wheels, chosen at import, so
  processors without AVX2 now run the native backend. The v2 build runs about 20 to 25 %
  longer by geometric mean. `SOLPROP_NATIVE_CPU_VARIANT=x86-64-v2` asks for it.
- `solprop-native` wheels use CPython's stable ABI, so one wheel serves Python 3.14 and
  later. solprop itself is not yet supported on 3.15
  ([#319](https://github.com/LupoLab/solprop/issues/319)).
- A published-install check after each PyPI release, on every wheel platform: fresh
  CPython 3.14 environments resolve `solprop` with pip and verify its version,
  dependencies and default backend. The same check can be run by hand for a named
  release, with an optional run of its tagged README example and retained logs.
- The installation page now explains how to install a development version from CI's
  wheels with no compiler, and `poe fetch-wheel` now finds CI's Windows on Arm wheel.
- The first performance-history rows (`benchmarks/history/`), recorded at 0.1.0 on six
  CPU and three GPU hardware sets, with numba runs beside the native ones on three of
  them; `docs/dev/benchmarking.md` lists how each is run. The history takes any backend:
  each row names it, and rows compare only within one backend; a run the history
  recorded no longer makes the next run in that checkout dirty. The benchmark harness
  names an AMD GPU from its PCI IDs where ROCm reports only "AMD Radeon Graphics".

### Changed

#### MLX and single precision

- The `mlx` backend compiles each stage on the GPU with `mx.compile`, so a stage's
  element-wise passes run as a few fused kernels and its graph is not rebuilt in Python,
  and forms a stage's propagator and its inverse in one kernel. A trial takes 1.5 to 2.6
  times less time on the capillary, radial and Cartesian routes, measured on an Apple M5
  Max, and the results are bitwise unchanged. `SOLPROP_MLX_FUSED=0` evaluates operation
  by operation. (#343)
- The `mlx` backend's Runge–Kutta march now reuses the last stage of an accepted DOPRI5
  step as the first stage of the next, as `native` does, so a step takes six evaluations
  of the nonlinear source instead of seven where the temporal collar is applied in the
  stages. The results are bitwise the same. (#343)
- On `mlx`, the transverse edge is read on the GPU where no collar is requested, rather
  than by copying the whole state to the host at every read, and a Cartesian run's
  operator is built in one pass and no longer forms an unused prefactor. On an Apple M5
  Max the 384 x 384 x 750 Kerr beam takes 0.82 of `native`'s time, the 192 x 192 one
  0.40. (#343)
- On `mlx`, a saved plane's field-grid plasma statistics (the ionised fractions and peak
  rates at every node) are now evaluated on the GPU with the propagation's own rate, scan
  and population kernels, as the envelope grid's already were, rather than on the host
  in binary64 from every node's field. On a 128 x 128 Cartesian argon filament the
  statistics of a plane took about 3 s and now take under 0.1 s; the values agree with
  the reference to about 1e-6 of their largest. (#343)
- A single-precision `prop_capillary`, `prop_gnlse` or `prop_waveguide` run on `mlx` (or
  `backend="auto"`) now builds its grid for MLX's transforms: past 4096 samples a power
  of two, which MLX's GPU transforms run six to twelve times faster than the 2-3-5-smooth
  sizes FFTW prefers. The helium RDW capillary's grid is 16384 fine samples instead of
  10240, and a trial took a quarter of the time. `FieldGrid.from_limits` and
  `EnvelopeGrid.from_limits` take `transforms="mlx"` for a grid of one's own, and
  `fft_cost` takes the library. Binary64 runs and single-precision runs on `numpy_ref`
  are unchanged. (#85)
- A single-precision free-space run (`prop_free`, Cartesian and line) now takes free
  space's binary64 default tolerance, `rtol=1e-4`, instead of `1e-5`: binary32 at `1e-4`
  was measured as close to a tight binary64 reference as binary64 at `1e-4` on a radial
  filament, a radial beam with its transverse collar and a Cartesian filament. The
  Cartesian filament takes 48 steps instead of 61. (#85)

#### GPU and native performance

- A `Local` scan on a CUDA or HIP build keeps its backend between points that differ
  only in their input, as `Simulation.with_input` builds them, so such a scan no longer
  allocates and plans a device's backend for each point. A point's stored results and
  record are unchanged to rounding.
- A lockstep `Batch` scan no longer moves a member's field to the host at a plane the
  scan doesn't read: `BatchBackend.observe_members` takes `field=`, as `observe` does,
  and a scan asks for what a lone point of the same scan keeps. On an NVIDIA H200
  `Batch(8)` spent 22 % of a plane interval observing at 8 steps a plane, and on an AMD
  Instinct MI325X 13 to 16 %.
- A device run's `on_axis_*` plasma statistics no longer copy the state to the host at
  each save plane: only the axis row's spectrum crosses, and the host scans it as before
  (#359). `StepDriver` gains the `_axis_row_populations` hook, and `_axis_statistics`
  takes `None` for a backend that reads the row itself.
- A device's low-storage step costs less beyond its transforms. On a CUDA or HIP build, a
  free-space envelope's split-step temporal collar transforms every row of the state at
  once, in place, rather than a node chunk at a time, whatever `node_budget` says, and
  holds no coarse buffers; a flow's lossless bin takes no exponential; and a device's
  first input crosses to the scratch through tiles. At 768 x 768 x 600 a step's collar
  takes 14 kernels and 10 transforms where it took 119 and 220. On an NVIDIA A40 the step
  fell from 2.66 s to about 2.56 s, and on an AMD Instinct MI300X a point takes 1.6 %
  less time. Results are unchanged to rounding
  ([#361](https://github.com/LupoLab/solprop/issues/361)).
- On a CUDA or HIP build, a Kerr-only free-space envelope's stage holds its transverse
  scratch in the state's order, so its rank-3 transform keeps frequency contiguous and
  its input and fold no longer cross layouts. A step on an NVIDIA H200 takes 204 ms at
  768 x 768 x 600 where it took 225 ms, and 36 ms at 384 x 384 x 600 where it took 51 ms,
  with 1.3 GiB less memory there. On an AMD Instinct MI325X it takes 199 ms where it took
  211 at 768 x 768 x 600, and 52 ms where it took 57 at 384 x 384 x 600. Results are
  unchanged to rounding.
- On a CUDA or HIP build, a free-space run's transforms of the transverse scratch share
  one work area instead of holding one each. At 768 x 768 x 600 a run holds about 16 GiB
  less, 22.6 GiB against 38.5 GiB on an NVIDIA A40, and 23.4 GiB on an AMD Instinct
  MI300X. Results are unchanged.
- On a GPU build, a large state now crosses to and from the host through a ring of
  pinned chunks into huge-page memory, rather than taking its page faults one thread at a
  time inside the driver's copy. In a bare copy of a 5.27 GiB state that scheme reached
  33 GiB/s against 1.8 GiB/s on an NVIDIA H200, and 50 GiB/s against 7.9 GiB/s on an AMD
  Instinct MI325X. A state under 256 MiB takes no ring, and the ring is listed in
  `memory_ledger` as `host_crossing_ring`. A saved plane's finiteness check and its
  conversion to the stored convention now run on the process's threads, and
  `MemoryOutput` converts straight into its own block rather than copying. Stored fields
  are unchanged to the bit.
- On the native backend, `beam_radius` and `fwhm_r` no longer take a time transform on a
  Cartesian, line or planar grid, and on a Cartesian plane they reduce where the field
  lives: only a few moments and one value per ring reach the host, not a copy of the
  fluence at every node. `on_axis_intensity` on a Cartesian or line grid now reads the
  far-field pass's on-axis sums instead of walking every column per bin. They agree with
  `numpy_ref` to rounding. A fluence negative by a little more than its rounding budget
  may now be read as rounding, because the budget's scale is a bound on the reference's,
  which it reaches when the closure is proportional to the field. `solprop.spatial`
  gains `FluenceRings`, `fluence_rings` and `ring_fluence_widths`, the parts of
  `cartesian_fluence_widths` that a backend shares.
- A low-storage run no longer holds a state volume at its last field-free plane, so
  `memory_ledger()` and `estimate()` are one volume smaller, 5.27 GiB at 768² × 600. A
  step abandoned in flight after such a plane records `failed` with no terminal
  checkpoint and says plainly when the file cannot be resumed; a stop between steps
  checkpoints as ever (ADR-067, #345, #500).
- Building a large free-space launch is faster, with every bit of the launch as it was:
  its passes over the beam's elements run in threads, its admittance is formed once, and
  the transverse residual no longer takes a Python `Fraction` per node. Digesting an
  array not held in its own order no longer builds a whole volume, so a broadcast input
  costs a few megabytes. (#493, #347)

#### Records, defaults and interfaces

- A run record's numeric arrays of more than 4096 elements are now hashed by their bytes
  and stored beside its JSON: `/meta/json` holds a reference, and `/meta/arrays/<name>`
  the array, or `/record_arrays/<name>` in a scan, named by its digest, dtype and shape,
  shared between points. The text of a 512² Cartesian run's record falls from about
  23 MB to under 1 MB, and the first configuration hash from seconds to milliseconds,
  with every array still readable. `RunMetadata.from_json` takes the arrays as
  `arrays=`, and `RunMetadata.record_arrays` returns them. A noise realisation moves too
  ([#309](https://github.com/LupoLab/solprop/issues/309)).
- The output schema is bumped at most once between releases, not for each change that
  moves it (ADR-063).
- A run asking for the `zdw` statistic is no longer stopped when its band holds no
  zero-dispersion point: the plane records `nan` with a warning. A direct `stats.zdw`
  call still raises, now `NoZeroDispersionError`, a `ModeError`.
- `capillary_params`, `soliton_params` and the other design tools that report a
  zero-dispersion wavelength find the zero nearest the pump by refining the sign changes
  outwards from it with array samples, not all of them, and no longer raise
  `ValueError` when the search meets a gas resonance (xenon in a 14 um capillary at
  15 bar). The array refinement makes them about 2.5 times faster, and on an
  antiresonant fibre, whose resonances give dozens of changes, the search from the pump
  takes about 0.17 s where it took about 3 s; the answer is the same.
  Zeros clear of the gas resonances are unchanged within 1e-8; a sign change reported
  beside a resonance, which only a pump in the vacuum ultraviolet selects, can move
  within the search's 3.6e13 rad/s sample interval.
- `solprop.recipe` loads its names on first use (PEP 562), as `solprop` itself does, so
  `solprop.recipe.quantity`, `paths`, `document` and `errors` import without the driver,
  the backends, h5py or SciPy: about 40 ms rather than half a second, for a front end
  that parses quantities in a process that never runs a simulation.
- `solprop.backends.protocol.Backend` now declares what the run layer asks of a backend,
  which it used to look up by name: `set_stop`, `attach_monitor`, `in_flight`,
  `march_snapshot`, `march_snapshot_nbytes`, `march_export_refusal`, `restore_march`,
  `edge_memory`, `timed_step`, `closed` and `reads_transverse_edge`. `StepDriver` defines
  all of them, so a backend built on it changes nothing.
- `solprop.plotting` draws its maps (`prop_2d` and `spectrogram`) rasterized, so a figure
  saved as PDF or SVG keeps its axes and text as vectors and stays small.
- The `antiresonant_fibre` example and the antiresonant tutorial's propagation show
  resonant dispersive-wave emission: 1 µJ, 30 fs at 800 nm through 20 cm of fibre in
  5 bar of argon, field resolved over 150–1600 nm with photoionisation and 201 saved
  planes, in place of 2 µJ over 5 cm at 1 bar on an envelope grid. They now record the
  default statistics, not energy alone.

#### Project, documentation and tooling

- The package classifier is now Development Status 4 - Beta. The interfaces may still
  change between minor releases.
- The README, `CITATION.cff` and the citing page name solprop's Zenodo DOI,
  [10.5281/zenodo.23854248](https://doi.org/10.5281/zenodo.23854248), which covers
  every release.
- Planned work has moved to [GitHub issues](https://github.com/LupoLab/solprop/issues),
  labelled by type, priority and area: the roadmap now lists only SEPs (ADR-062). Issue
  templates and `CONTRIBUTING.md` say what an issue or a pull request should hold and
  what to check before opening one.
- Notable changes are recorded in separate release-note fragments and collected into one
  rolling draft release PR after merges. Implementation PRs no longer edit the shared
  changelog, avoiding conflicts between unrelated changes. Release tags and publication
  remain manual.
- A plain `uv sync` in a checkout now compiles the native backend, and
  `uv sync --extra native` is gone. Python and documentation contributors with no
  compiler can use `uv run --no-project tools/setup_light.py`, and `poe fetch-wheel`
  installs the wheel CI built, refusing one that doesn't fit the tree.
- Continuous integration now compiles the CUDA and HIP targets on a change to `native/`,
  with no device, so a change that breaks a GPU build is found before it merges. A build
  from source no longer stops on a compiler's warning:
  `SOLPROP_NATIVE_WARNINGS_AS_ERRORS` now follows `BUILD_TESTING`, so it stays on for the
  presets and is off for `pip` and `uv` builds, while continuous integration keeps it on
  for its wheels. (#151)
- Corrected the mixtures guide on spatial fluence and on who refuses a z table, three
  worked examples' prose, how `ReferenceState.temperature` reads where a source declares
  none, and what the antiresonant guide claims for the dispersion width's fit to the
  finite-element solutions.

### Fixed

#### Noise, scans and resume

- A scan derived from one cached simulation, the scans guide's own recipe, now gives
  every point its own noise seed. `with_input(noise="keep")` and `with_mixture` keep the
  ability to draw unseeded noise again, and the draw replaces only the initial noise of
  the shared translation. Before, such points shared the base's draw, depended on the
  worker under `Pool`, could not be rerun in a new process and failed under `base_seed`.
  Resuming a derived, unseeded run now takes the file's seed, as a constructor's does,
  instead of being refused.
- One object returned by a scan builder for every point no longer collapses a noise
  ensemble under `Batch`, where every member ran on the last point's noise while the
  file recorded each point's own seed. The draw now goes on a copy, and the builder's
  object is left as it is. A file written by such a scan holds the wrong noise for its
  recorded seeds and a rerun does not detect it: run those points again.
- Resuming a file that holds only its launch plane, from an `input`-noise run stopped
  before its first saved plane, no longer adds the noise draw to the stored field a
  second time, which had doubled the noise amplitude for the rest of the run on every
  backend. `set_initial` takes `resume=True` for a stored field.
- A scan file whose points' run records declare another output schema, a 0.1.0 scan
  among them, is refused by name, in the words a run file is refused with, when it is
  read (`ScanOutput`, `read_point`) or resumed or collected (`run_scan`, a queue's
  collector). Before, only the scan container's own version was checked, and that
  stayed 1, so such a scan was read as if its layout were this release's.
- A recipe with a `[scan]` no longer drops the `[execution]` keys `run_scan` does not
  take: `resume_history` now reaches each point's settings, as the scan file's recorded
  recipe says it does.
- `stop=` now stops a native `Multistep()` run during its march instead of at its next
  save plane: within a native call's bound, 256 attempts or 0.1 s, and the attempt in
  flight. With one plane the flag was ignored and the run finished as `complete`.
  `solprop run` and `solprop resume`, whose first SIGTERM or Ctrl-C reaches a run
  through that flag, stop the same way; they used to report a stop that the file showed
  had not happened (#519). A signal that comes too late to stop the run now exits with
  status zero and says the file is complete (#521).
- On Windows on Arm, `Pool` scans no longer fail or hang in NumPy's linear solves.
  Workers now limit BLAS through `threadpoolctl` instead of thread variables, which crash
  or hang NumPy's OpenBLAS on that platform at small widths, and `import solprop` warns
  if such a value is set.

#### Boundaries and the monitor

- Under `absorber_scheme="split_step"`, the default on the spatial routes, the boundary
  monitor judges the time window's guards on the power each step's split finds, halfway
  through its factor, instead of the state it leaves, whose guards it had damped by about
  `e^-10`: a pulse walking out of the window is now stopped where the in-stage scheme
  stops it (#127). Each reading reports that power's energy and its guards' and
  collar's energies (`solprop.monitor.BoundaryEnergies.found`) and the state's energy
  per walk-off bucket (`BoundaryEnergies.occupancy`). Steps are also held to the split
  collar's crossing limit, half the collar's width over the walk-off of the fastest light
  holding more than `1e-6` of the energy, so that no step carries light through the
  collar and round the window undamped (issues #149 and #440). It is read from the launch
  at translation, which holds `dz_max` and refuses a longer fixed schedule, and again from
  the state at every check, which caps the steps after it and stops a fixed schedule it
  falls below. See [absorbing
  boundaries](docs/guide/numerics/boundaries.md#the-two-temporal-schemes).
- Under input noise, the boundary monitor subtracts at most one floor from the collar's
  removal: the floor is put in once at the launch and cannot lose more. It subtracted
  the floor's rate over the whole run, about 37 floors under the default collar, so a
  removal of a few 1e-3 read as zero, with no warning, and the split scheme's
  subtraction grew with the number of steps
  ([#126](https://github.com/LupoLab/solprop/issues/126)).
- A resumed run's monitor record continues from the latest execution that kept one: a
  second hard kill before the monitor started, or an execution with
  `boundary_check=None`, no longer restarts the totals, and the stretch run unwatched is
  listed under `unwatched`. The signed removal is kept and restored, so a stop and
  resume reads as the whole run; the quiet collar's state is restored; and a resume on a
  held row no longer counts the resumed state in the next row's guard maxima
  ([#128](https://github.com/LupoLab/solprop/issues/128)).
- `BoundaryCheck(quiet_collar=True)` no longer records the collar as left out on the
  Cartesian, line and planar routes, whose stages keep it, or caps their steps for
  nothing ([#94](https://github.com/LupoLab/solprop/issues/94)).
- A scan point keeps its closing boundary-monitor record, without the per-plane rows,
  under every executor (`read_point(...)["boundary_monitor"]`); a batched point no
  longer stores the launch's zeros; and a `BoundaryWarning` raised as an error fails its
  own batched point alone, as under `Local`
  ([#132](https://github.com/LupoLab/solprop/issues/132)).
- The default boundary check no longer brings a native run's state to the host. The
  transverse edge, a requested collar included, is read where the state lives and only
  numbers cross, so a field-free run on a device copies no state at all, and on the CPU
  a free-space Kerr beam's check costs less. A resumed run with a requested collar now
  restores its current, baselines and peaks, so it no longer judges against zero.
  ([SEP 44](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0044-native-edge-read.md), #385, #512)
- The default boundary check no longer does work that nothing uses. A saved plane the
  step that reached it already read takes no second read, which on a device was a copy
  of the whole state. A fixed schedule's reads of the transverse edge now follow its next
  step rather than `dz_init`, which read one step late with a short `dz_init`, past the
  spacing the reads promise, and at every step with a long one. The split collar's
  occupancy reduces per column, without an atomic per element, which took most of a
  monitor reading on a GPU. `energy` and `peak_intensity` no longer sum on one GPU
  thread, an Adams run over the snapshot limit takes no snapshot to learn its size, and a
  runner's points share the walk-off table rather than upload it each.
- A boundary monitor built for another grid is now refused by name on every backend,
  instead of a bare `ValueError` on `native` and an accident in `matmul` on `numpy_ref`.
  A direct call to `native`'s `stats` now checks every route for names the route doesn't
  define, and refuses a general flux statistic under a weight other than one rather than
  ignoring the weight.
- `warn_walkoff` suggested a `boundary_N` counted from the default strength when it was
  given a `boundary_length`; it now counts from the length in force. The guide and the
  docstring of `no_absorber` no longer say that an explicit absorber switches on a
  free-space run's real-space collar or that the collar reads the reference length
  (#226).
- Documented the limits of `FixedSchedule.from_history`. Every collar refusal a replayed
  history can reach (the temporal collar's stable step, and a requested spatial collar's
  stable step and its fixed-schedule crossing and damping bounds) now prints its limit
  rounded down and names the remedy: `dz_max` at or under the printed limit in the
  discovery run, run with the replay's integrator where the limit is a stability limit,
  or, for the temporal collar alone, `absorber_scheme="split_step"` in both runs. The
  docstring and the [fixed schedules guide](docs/guide/numerics/fixed-schedules.md) state
  these limits and the interpolated-plane and non-abutting-history ones, relate
  `from_history` to `discover`, and replace the claim that a `Multistep` replay makes its
  adaptive run's truncation errors: compare two replays of one schedule instead, and for
  a comparison of the arithmetic alone replay with fixed orders (`RungeKutta()` or
  `Multistep(variable_order=False)`), since a variable-order replay's order choice can
  turn on rounding (#82).

#### Copies and memory

- A `Simulation` built from an array input now copies the array at construction, so
  changing it before the run no longer changes the run, its construction-time checks or
  its recorded configuration (#434). `Simulation.initial` is a read-only view of that
  copy as the caller gave it, so an input of another dtype is recorded unchanged and
  older files resume. On free-space and spatial routes the translated problem holds the
  same copy; on a modal route it holds the converted launch beside it, two states. A
  `numpy.broadcast_to` input copies only the block it repeats.
- A translated problem no longer holds a full copy of a broadcast initial field (#5): a
  `numpy.broadcast_to` placeholder, of any numeric dtype, costs only the block it
  repeats. Every other initial field, noise realisation and batch parameter is now
  copied, so changing the caller's array after translation can no longer change the
  problem, and the caller's array is no longer made read-only; before, a contiguous
  complex128 field and a noise realisation were shared with the caller.
- The native backend no longer keeps the last host state it loaded alive after
  `set_initial`: a temporary, such as an input noise sum, a resumed plane or a delay
  scan's input, was one host field volume held until the next load, outside
  `memory_ledger()`. A resident Adams march no longer keeps a host copy of the state for
  the backend's life either; solprop's host engine, which reads one, lists it as
  `adams_host_state` (#435).
- A `SimulationRunner` no longer holds an input through its march. An array recorded by
  its digest is read in place rather than copied, and neither it, the launch converted
  from it nor the derived simulation outlives the load, so a delay scan that forms each
  input in the call holds it only until the backend has it (#447).
- A run hands its output each plane without copying the field. `SavedPlane` copied an
  observation's field, and again when the driver added the plane's statistics, so a
  handler that only reduces a plane paid two field-sized copies and a peak of two volumes
  per plane. `plane.field` is read-only and nothing changes it afterwards, so a handler
  can still keep it; a `SavedPlane` constructed by hand copies, as before (#448).
- A run of a guide that is the same along its length (a fixed fibre, a uniform fill)
  records its mode basis once instead of once for each saved plane, so a step-index fibre
  with 201 saved planes now starts at once rather than after about 95 s.
- A run into `MemoryOutput`, the default handler, no longer computes the configuration
  hash for a debug message that is switched off, which took seconds on a large grid.
- Guide and incident-plane construction, kernel translation and coupling now limit
  NumPy's and SciPy's controllable BLAS pools to one thread, or `SOLPROP_BLAS_THREADS`
  within the process budget, and restore their previous limits afterwards. This
  prevents the thousands of small graded-index eigensolves from occupying every CPU
  before a backend starts. Vendor thread defaults are overridden only during
  construction; the native backend's own BLAS keeps its fitted width.

#### Pulses, modes and design tools

- A tilted `SpatialPulse` travels towards +x (+y) for a positive `tilt`, as documented
  and as `coupling.Alignment` tilts a beam; it went the other way. Scripts that
  compensated by negating the tilt must remove the minus sign.
- `DataPulse.from_spectral_density` interpolates the phase it is given. It used to wrap
  the phase into the complex spectrum and unwrap it again, which cannot follow a change
  of more than pi between samples, so a strongly chirped pulse was built wrongly with no
  warning: 20 000 fs² of group-delay dispersion on a 0.4 nm axis at 800 nm came out
  13.5 % away from the converged spectrum, on a 1.6 nm axis 100 %. A `DataPulse` given a
  complex `spectrum` still unwraps it, and its docstring states that limit.
- A measured field in time puts a pulse where it sat in the record (`TimeDataPulse`,
  above). `DataPulse.from_time` unwrapped the phase, and a pulse more than half the
  record's length from `t = 0` changed its phase by more than pi per bin, so it was moved
  by one record length with no warning: at 500 fs in a record from 0 to 800 fs it came
  out at −300 fs.
- `StepIndexMode` builds fibres up to V = 20000 and refuses larger ones with a message
  that says so; it refused most fibres above V of about 26, a 100 µm core of numerical
  aperture 0.22 at 1030 nm among them, because its root scan lost close pairs of HE and
  EH roots, and from a cladding argument of about 700 the unscaled modified Bessel
  functions underflowed. It also refused every EH family from an azimuthal order of about
  40, where J_n underflowed at small u. The lost roots are now bracketed by each family's
  own factor of the characteristic product; the scan runs from the family's first cutoff
  to the one above the requested radial order, so a low-order mode costs the same at any
  V; and the modified Bessel ratios and exterior fields use the exponentially scaled
  functions, with a recurrence where those overflow at large order. Effective indices
  below V = 26 move by at most one rounding (#148).
- `tools.lambda_rdw_all` skips a sign change of the phase mismatch through a resonance of
  the guide, where the mismatch has a pole or is not a number, instead of raising a bare
  `ValueError` from SciPy on an antiresonant fibre's default search window (#538).
- A `soliton_order` pin on a GNLSE recipe reads the recipe's `gamma` or `n2`, where it
  failed with a bare `AttributeError` looking for the mode's gas fill.
- A recipe without a required keyword now raises `RecipeError`, naming the keyword in its
  `parameter`, from `build`, `resolve`, `modes`, `preview_input`, `pin_roots` and `run`,
  where the route's constructor raised a bare `TypeError` (#454).
- The `step_index_fibre` example and its tutorial run 5 cm on a 2 ps window with the
  boundary monitor on, saving 201 planes; over 15 cm on 1 ps its Raman-shifted solitons
  left the window unnoticed and the run lost 71 % of its energy (#544). The `rdw`,
  `spm_compressor` and `graded_index_fibre` examples and their gallery scripts save 201
  planes, for smoother plots along z.

#### Readers and plots

- On a radial, Cartesian, line or planar output, the processing readers that read each
  transverse column as a modal amplitude in sqrt(W) now refuse the file by name with an
  `OutputError` that names the spatial functional to use, instead of returning wrong
  numbers silently (a 3 nJ launch read back as 4.8e-15 J). They are `energy`,
  `peak_power`, `get_power`, `get_spectral_density`, `fwhm_t`, `fwhm_f`,
  `time_bandwidth`, `arrival_time`, `field_autocorrelation`,
  `intensity_autocorrelation` and `coherence_time`, the plots `prop_2d`, `time_1d`,
  `spec_1d` and `plot_energy`, and a plane observer's `power` and `spectral_density`.
  Use `solprop.spatial.spatial_energy`, `spatial_power` and their neighbours on a saved
  plane, or the run's `stats/energy`, which is unchanged; `get_spectrum`, `get_field` and
  `get_phase` still return the stored columns. `solprop.capabilities.output` gains
  `refused_readers`, which states these refusals with the readers' own text, while it
  still admits a spatial file's `energy` statistic. Modal files read as before (#147,
  #406).
- `get_spectrogram`, and so `plotting.spectrogram`, no longer alias on a narrow envelope
  grid. The real field is now oversampled until it resolves the carrier: an 800 nm pulse
  on a 600 nm to 1100 nm band used to appear near 2.9 µm.
- Bad input to the processing and plotting helpers is refused by name, with its units,
  instead of failing late or silently. `Passband` refuses other than two limits, or a
  width that is not positive, when built; it raised `IndexError` on use, or kept two of
  three limits. `wavelength_to_axis` refuses a wavelength limit that is not positive on a
  frequency axis, where zero raised `ZeroDivisionError`. `spectral_bands` and
  `band_coherence` refuse `n_bands` below one, and a band with nothing to average stays
  `nan` without a `RuntimeWarning`. `spectrogram` refuses a `spec_range` that misses the
  data, as `get_spectral_density` does, instead of drawing an empty view (#96).
- A gallery page re-run on its own keeps its `MaterialRangeWarning`: the docs build's
  import of `solprop.sol` silenced it for every script after.

#### Backends, single precision and platforms

- An adaptive `RungeKutta()` run on `mlx` is no longer held to short steps by binary32's
  exponent range: a trial whose collar or loss would overflow the interaction picture's
  inverse propagator (`|Re dPhi|` past 88.7) is combined in the lab frame by forward
  flows instead, where it was rejected and shrunk before. A radial Kerr beam whose first
  trial reaches 459 now takes its millimetre in one step, as binary64 does, against 14
  steps and 2 rejections. Runs within the range are unchanged. (#343)
- A single-precision run with the low-storage march or the exponential Adams method is
  no longer refused when a step's damping exceeds binary32's exponent range: those
  methods apply forward flows only, which underflow harmlessly in a damped bin, so only
  growth is limited. The Cartesian Kerr beams' replayed 0.5 µm steps, refused before on
  their spectral collar, now run in binary32 and agree with binary64 to 2e-7. The check
  uses the operator's rate bounds on the free-space and radial routes instead of forming
  the operator over the grid (seconds at 384 x 384 x 750). (#343)
- Fixed the reference's single-precision path leaving binary32 on two paths that it then
  narrowed without a check: the split-step collar now keeps a complex64 state in
  binary32, as the correction `a + F(F^-1(a)(f - 1))` that `mlx` uses (binary64 runs are
  unchanged), and a fixed-schedule batch of single-precision `numpy_ref` members now
  steps each member through its own binary32 trial instead of the binary64 batch
  arithmetic, and a lockstep batch refuses members of mixed precisions. The finished
  state is now refused by name if it is not complex64 (#79).
- `Simulation.estimate()` no longer crashes the process on the native backend under
  `LowStorageRungeKutta()`, and on every backend it now times that march's own step, so
  its time per step is the low-storage march's (#492). A trial step on a native
  low-storage state now raises a named error instead of faulting.
- The native backend now refuses an unknown `SOLPROP_FFTW_PLAN` value, which it had read
  as `measure`, and a problem whose `response_order` omits a response it holds, which it
  had run anyway. An empty `SOLPROP_FFTW_PLAN` now counts as unset (#460).
- A native run under Runge-Kutta or Adams now records the `propagator_mode` it used,
  `recompute`, when `tabulate` was asked for; it had recorded `tabulate`, which that
  march can't do. The run's configuration still keeps what was asked (#464).
- On an AMD device, the far-field pass decided about 3 % of the columns exactly at a hard
  aperture's edge differently from `numpy_ref`, because the compiler fused products and
  sums the pass meant to round separately. The radius is now rounded as on every other
  build.
- The native backend's HIP build compiles again under its default warnings-as-errors:
  ROCm's Clang refused a thread-local variable that only an OpenMP build uses (0.1.0
  needed `-DSOLPROP_NATIVE_WARNINGS_AS_ERRORS=OFF`).
- With `/proc/cpuinfo` unreadable, native chose its x86-64-v3 build, so a lower processor
  could reach an illegal instruction
  ([#443](https://github.com/LupoLab/solprop/issues/443)). It now asks NumPy, and refuses
  before loading if neither answers. The Windows on Arm wheel gains a processor check
  too, for the Armv8.2-A OpenBLAS it links.
- The versions of solprop, solprop-native and solprop-gui now come from `v*` tags only,
  so another tag on a commit can no longer set them. Building any of them now needs
  setuptools-scm 9, and solprop-native requires NumPy 2.5, as solprop does (#92).
- `poe` tasks now run in the environment `poe` was started in, so
  `uv run --no-sync poe fetch-wheel` no longer tries to build the native backend first,
  and `uv run --no-sync poe test` no longer replaces a fetched wheel with a local build.
  The contributor guide now gives the command that works with no compiler.
- [Building the native backend](docs/guide/performance/building-native.md) records why
  the macOS refusal after pyFFTW stays and what would lift it, and no longer says that
  importing solprop first avoids it: importing solprop does not load the backend (#315).
- Correct the 0.1.0 limitation statement about `mlx`: its custom Metal kernels already
  run in continuous integration's macOS default lane. That lane now requires Metal, so
  losing the device fails the job rather than silently skipping the kernel tests. MLX
  coverage, runtime type checks and an explicit CPU-device pass remain absent.

## [0.1.0] - 2026-10-31

The first public release of `solprop` and of its compiled backend, `solprop-native`,
which is released at the same version. Releases are 0.x for now: a minor release may
break the API, the output schema or the resume key, and lists every such break under
"Changed (breaking)" (ADR-058).

### Added

- **Propagation equations.** The unidirectional pulse propagation equation (UPPE) and
  the generalised nonlinear Schrödinger equation (GNLSE), for the real electric field or
  a complex envelope, in waveguides and in free space.
- **Waveguides.**
  - Gas-filled hollow capillaries, with resolved modes (the default) or mode-averaged
    (`mode_average=True` on `prop_capillary` and `prop_waveguide`). Tapers,
    pressure gradients and gas flow are supported, as is a coherent wall that couples
    the modes.
  - Antiresonant hollow-core fibres (the Vincetti model).
  - Step-index, graded-index, rectangular and planar guides.
  - Modes tabulated from arrays or from external mode solvers.
  - A general modal route for any guide that supplies its own electric and magnetic
    mode fields, including guides that change along their length.
- **Free space.** Radial, Cartesian and line grids with the exact (non-paraxial)
  diffraction operator; planar guides can be resolved across their width. Launches,
  shot noise, energies, fluences and intensities measure the medium's axial Poynting
  flux at the plane, so a requested energy is the physical energy there
  ([SEP 34](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0034-medium-flux.md)).
  Far-field and aperture statistics.
- **Media and responses.**
  - Gases, gas mixtures, glasses and metals from the [optmat](https://github.com/LupoLab/optmat)
    material library.
  - Kerr and third-harmonic nonlinearity, including a dispersive electronic response.
  - Photoionisation with atomic and molecular rate models, and plasma on field and
    envelope grids.
  - Rotational and vibrational Raman responses, scalar and vector.
  - Quantum shot noise, on by default
    ([SEP 37](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0037-noise-and-stepper-defaults.md)):
    one photon per mode with a random phase, added to the input field (`noise="input"`)
    and recorded with its seed. A resumed run draws the same realisation again, and a
    scan draws each point's from a seed of its own.
    `noise=None` switches it off and `noise="modified"` keeps the realisation apart
    from the field. The Cartesian, line and hybrid planar grids, slab mode sets, the
    TDSE response and single precision carry none by default and record why. Spectral
    densities can subtract the one-photon floor (`noise_floor="subtract"`).
  - An optional helium TDSE atomic response for research. Its native backend is not
    yet publicly available.
- **Integrators and their defaults.**
  - Two adaptive integrators: a low-call exponential Adams method (`Multistep()`) and
    an embedded interaction-picture Runge–Kutta pair (`RungeKutta()`), with a
    low-storage Runge–Kutta variant and fixed schedules. The linear propagation is
    integrated exactly.
  - Each interface has its own default integrator and tolerances, chosen by
    measurement: `RungeKutta()` for `prop_gnlse` (`rtol` 1e-7), `prop_waveguide` (1e-5)
    and `prop_free` (1e-4); `Multistep()` for `prop_capillary` (1e-6), `prop_radial`
    and `prop_planar` (1e-5). The
    [choosing-a-stepper page](https://solprop.readthedocs.io/en/stable/guide/numerics/choosing-a-stepper.html)
    tabulates them and says when to choose another.
  - `Multistep(carrier_frame="scalar")`, an opt-in carrier frame for the Adams history
    that is the fastest method measured on dense, multimode, Raman-active runs such as
    a comb-to-continuum capillary
    ([SEP 35](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0035-carrier-frame-exponential-adams.md)).
  - Backends agree with each other to bounded, rounding-level differences.
- **Time-window boundaries**
  ([SEP 21](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0021-absorbing-boundaries.md)).
  Every interface absorbs at the edges of the time window and of the spectrum. The
  temporal collar lies outside the requested window: the grid widens to
  `trange / (1 - 2 collar_fraction)` (`collar_fraction` 0.1), so the whole request is
  flat, and transform sizes default to `fft_size="auto"`, the cheapest 2-3-5-smooth
  size up to the next power of two. `absorber=False` switches the soft collars off and
  keeps the same grid. A boundary monitor, on by default (`boundary_check=` on every
  `prop_*` function and `Simulation.from_*` constructor), warns (`BoundaryWarning`) and
  then stops the run (`BoundaryError`) when light above the shot-noise floor reaches
  the window's edge, and records the energy the collar removed.
- **Coupling simulations**
  ([SEP 31](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0031-simulation-coupling.md)).
  `solprop.coupling` hands a field from one simulation to the next. A `FieldPlane`
  holds a coherent field at one plane with its reference and provenance; `couple` maps
  it into another simulation's `InputPort` under a declared `CouplingModel` and returns
  an energy report; `transport` carries a free-space plane through lenses, apertures,
  masks, mirrors, interfaces and spectral filters; `Outcouple` synthesises a guide's
  exit field. An incident beam launches into a general modal guide with the share of
  its energy that the guide captures. Each step is admitted against an error budget and
  refuses what it cannot certify.
- **Backends.**
  - `numpy_ref`, the NumPy reference, against which every other backend is tested
    within derived error bounds, and `numba_cpu`, compiled with Numba. The backends come
    in tiers: new features land on `numpy_ref` and `native`; `numba_cpu` is mature and
    takes a new feature only where its design says so; `mlx` is experimental.
  - The optional [native backend](https://solprop.readthedocs.io/en/stable/guide/performance/native.html),
    the solprop-native distribution: C++20 kernels on Kokkos for multi-core CPUs
    (OpenMP) and for NVIDIA and AMD GPUs (CUDA, HIP). `pip install "solprop[native]"`
    installs a precompiled CPU wheel on macOS on Apple silicon, Linux on x86-64 and
    aarch64, and Windows on x86-64. `backend="auto"` selects it when installed, except
    on a processor below the wheel's CPU baseline, where it uses `numba_cpu` and warns
    once ([SEP 29](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0029-compiled-backend-distribution.md)).
    On the native backend the exponential Adams march runs in compiled code, many steps
    per call
    ([SEP 39](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0039-native-adams-march.md)).
  - One thread budget per process, which every pool of both CPU backends stays within:
    the smallest of the CPU affinity mask, the physical cores that hold it, the
    control group's CPU quota and `SOLPROP_THREADS` (ADR-052).
  - Single precision
    ([SEP 33](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0033-single-precision-mlx.md)):
    `precision="single"` holds the state, the transforms and the responses in binary32,
    with the controller in binary64. `numpy_ref` runs it as the reference, and the `mlx`
    backend (`pip install "solprop[mlx]"`) on the Apple GPU. A
    [survival record](https://github.com/LupoLab/solprop/blob/v0.1.0/docs/guide/performance/single-precision.md)
    states which problems keep their accuracy.
- **Running and recording.**
  - HDF5 output with periodic snapshots and provenance, and resuming an interrupted
    run, which continues the Adams history.
  - A summary at the start of every run of what it is about to compute (the code, the
    machine, the backend, the grid, the medium, the responses, the noise, the
    integrator, the absorber and the output), and at its end the wall time, CPU time
    and peak memory. Each execution records its machine and what it spent in the file.
  - Statistics along the propagation.
  - Parameter scans on process pools and Slurm clusters.
- **Analysis and tools.**
  - Processing and plotting. Spectral ranges and band-pass windows are given in the
    units of any spectral axis (`spec_range`, `Passband`).
  - Ensemble coherence by spectral band, and replay of a run's accepted steps
    (`FixedSchedule.from_history`), to compare two precisions or backends on one
    discretisation.
  - Soliton and dispersive-wave design tools.
  - Pulse compressors: Taylor phase, chirped mirrors, materials, gratings and prisms.
  - An interactive session through `import solprop.sol as sol`.
- **Performance tracking** for developers
  ([SEP 38](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0038-performance-tracking.md)):
  `python -m benchmarks track` times about a dozen representative workloads, with each
  interface's defaults, at one thread and at the production width, and records them by
  hardware; `python -m benchmarks ab` compares two builds.
- **Documentation.** An introduction with executable lessons, a user guide, a
  long-form primer on the physics and numerics, focused tutorials and worked examples,
  the API reference, and a developer's guide with the design records (SEPs and ADRs).

### Changed (breaking)

Nothing was released before 0.1.0. For scripts and files from a development checkout:

- **Output files of development versions are not read.** The output schema restarts at
  1 (`solprop.output.SCHEMA_VERSION`); keep the development install that wrote such a
  file to read it. The kernel contract's version is `KERNEL_SCHEMA_VERSION`, separate
  from it.
- **Defaults changed late in development**, so a development script's results change:
  shot noise is on; each interface takes its own integrator and tolerances; the
  temporal collar lies outside the requested window, which widens the grid
  (`collar_placement="inside"` rebuilds the former geometry); transform sizes are
  `fft_size="auto"`; and the boundary monitor is on.
- **Renamed or removed.** `prop_gnlse`, `prop_capillary`, `prop_waveguide` and their
  `Simulation.from_*` constructors take `wavelength` and `shape`, not `lambda0` and
  `pulseshape`, and `responses_for` takes `wavelength`, as the pulses and the design
  tools already did. The plots' `wavelength_range` is `spec_range`, in the units of
  their axis, and `solprop.plotting.style.spectral_limits` is gone
  (`wavelength_to_axis` converts a wavelength range); `bandpass` takes `limits`, not
  `wavelength_limits`; `poynting_spectrum` is gone (`beam_spectrum` is the axial-flux
  spectrum); the `same_basis` function is gone (use `couple`); and `solprop.driver` no
  longer exports `propagate_fixed_rk4`, the tests' fixed-step oracle. `Multistep()`
  refuses the `PIController` settings it does not read.

### Known limitations

- **The `mlx` backend is experimental.** Its Metal kernels are tested by hand on a
  Metal device, not in continuous integration, and its coverage is not measured there.
  The single-precision survival record is the reference implementation's (on `mlx` for
  two cases). On the default `fft_size="auto"` grids MLX's GPU transform runs four to
  eight times slower than on powers of two, so a run can be slower than binary64
  `native`: build single-precision grids with `fft_size="pow2"`. The guide's speed table
  predates the current grids and is marked so.
- **Free space has no accurate transverse absorber.** By default a radial grid's edge is
  a hard wall and a Cartesian or line grid wraps around; the optional real-space collar
  (an absorber given to a spatial run, `Absorber.spatial`) removes only part of the light that reaches it, at a large cost
  in steps, and the boundary monitor watches the time window only. Size the transverse
  window so that the light stays clear of its edge.
  [SEP 40](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0040-transverse-absorbing-boundaries.md)
  (a draft) rebuilds these boundaries.
- **A run is resumed by the release that wrote it.** A run's configuration hash covers
  every recorded field, so a release that adds one changes every hash, and within 0.x
  the output schema may change too: finish a run with the release that started it.
- **GPU builds are made from source.** The wheels are for CPUs; CUDA and HIP builds of
  solprop-native are built from the repository
  ([building the native backend](https://solprop.readthedocs.io/en/stable/guide/performance/building-native.html)).
- **CPython 3.14 only.** solprop-native, pyFFTW and h5py have no wheels for 3.15 yet.
- **macOS: import solprop before pyFFTW.** pyFFTW's macOS wheel starts its own OpenMP
  runtime, so the native backend refuses to load in a process that imported pyFFTW
  first; solprop itself imports them in the working order.
