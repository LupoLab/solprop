# Statistics catalogue

Use this reference to find the saved statistic, shape and units for your geometry. Select statistics with a [StatsSpec](statistics.md#the-spec), and interpret them using the [physical definitions](statistics-definitions.md). A missing statistic need not mean its physical quantity is zero.

## The catalogue

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 18 16 7 8 51

   * - name
     - shape
     - units
     - between planes
     - definition
   * - ``omega0``
     - ``(n_modes, n_pol)``
     - rad/s
     - yes
     - Centroid of the spectral energy density, :math:`\sum_k \omega_k S_k / \sum_k S_k`.
   * - ``energy``
     - ``(n_modes, n_pol)``; ``()`` for spatial beams and on the crystal route
     - J
     - yes
     - Modal column energies, or scalar whole-beam spatial energy: the axial
       Poynting flux of the medium at the plane, each transverse column weighted by
       its real axial admittance :math:`\varepsilon_0c^2\operatorname{Re}k_z/\omega`.
   * - ``energy_window``
     - ``(n_windows, n_modes, n_pol)``; ``(n_windows, 2)`` on the crystal route
     - J
     - yes
     - The same on a hard half-open spectral gate, one per window.
   * - ``peak_power``
     - ``(n_modes,)``; ``(2,)`` on the crystal route
     - W
     - yes
     - :math:`\max_t P_m(t)` for each mode, :math:`P_m` the analytic Poynting flux;
       ``processing.peak_power`` of a saved plane measures the squared amplitude
       instead (`conventions.md` §7).
   * - ``peak_power_window``
     - ``(n_windows, n_modes)``; ``(n_windows, 2)`` on the crystal route
     - W
     - yes
     - The same on the gated spectrum: one scalar per mode per window.
   * - ``peak_power_total``
     - ``()``
     - W
     - yes
     - :math:`\max_t \sum_m P_m(t)`.
   * - ``physical_energy``
     - ``()``
     - J
     - yes
     - The general modal basis's energy: the same-frequency product of the state with
       the basis metric, integrated over frequency. A scalar, because a coordinate
       energy is not additive on a basis that is not orthonormal; on the identity
       metric it is :math:`\sum_m` ``energy``.
   * - ``edge_energy``
     - ``(n_modes,)``
     - J
     - yes
     - The energy each channel holds in its edge band, the bins just above its limit,
       ``edge_bands`` of the spec (SEP 55): zero for a channel with the whole band.
       The general route adds it, beside ``physical_energy``, to a run on a guide with
       a channel present over part of the band, and warns once per channel when it
       passes ``edge_threshold`` of ``physical_energy``
       ([graded-index fibres](../waveguides/graded-index.md)). Coordinate energy, by
       channel, not the metric's.
   * - ``spectral_flux``
     - ``(n_omega,)``
     - J/(rad/s)
     - no
     - The general modal basis's spectral energy density: the same same-frequency
       metric product published per bin instead of integrated,
       :math:`\mathrm dU/\mathrm d\omega`. Its sum times the angular-frequency
       spacing is ``physical_energy``, exactly on every interior bin. An array where
       the rest of the family are scalars, so it is admitted but not a default and
       is not available between save planes.
   * - ``analytic_flux``
     - ``()``
     - W
     - yes
     - The general modal basis's peak power: :math:`\max_t \mathbf{a}^{\mathsf H}W\mathbf{a}`,
       the same-frequency flux. On the identity metric it is
       ``peak_power_total``. It is **not** the cross-section flux of the
       reconstructed fields, which carries the guide's cross-frequency kernel as
       well; that is
       :py:func:`solprop.processing.modal.reconstructed_flux`.
   * - ``fwhm_t``
     - ``()``
     - s
     - yes
     - Width of the central feature of the total power at half its maximum, of the
       analytic Poynting flux; ``processing.fwhm_t`` measures the squared amplitude.
   * - ``fwhm_t_outer``
     - ``()``
     - s
     - yes
     - Total extent of the power above half its maximum.
   * - ``density``
     - ``()``
     - m⁻³
     - yes
     - Number density of the filling gas at the plane.
   * - ``pressure``
     - ``()``
     - bar
     - yes
     - Pressure of the filling gas at the plane.
   * - ``core_radius``
     - ``()``
     - m
     - yes
     - Core radius of the waveguide at the plane.
   * - ``zdw``
     - ``(n_modes,)``
     - m
     - no
     - Zero-dispersion wavelength of each mode at the plane.
   * - ``on_axis_intensity``
     - ``()``
     - W/m²
     - yes
     - Largest signed axial flux in time on the spatial beam axis, in the medium at
       the plane.
   * - ``on_axis_spectrum``
     - ``(n_omega,)``
     - J s/m²
     - no
     - On-axis spectral fluence density, summed over polarisation: the
       same-frequency pairing of the coherent on-axis field and its magnetic closure.
       Its sum times the angular-frequency spacing is the on-axis fluence.
   * - ``beam_radius``
     - ``(2,)``
     - m
     - no
     - Second-moment radius and interpolated central 1/e² radius of the
       time-integrated fluence, in that order. Undefined radii are NaN; a fluence
       negative beyond its rounding budget is refused.
   * - ``fwhm_r``
     - ``()``
     - m
     - no
     - Twice the first half-maximum crossing of the central fluence profile.
       Empty profiles, profiles hollow at the threshold (axis fluence below it)
       and profiles that never cross it return NaN.
   * - ``aperture_spectrum``
     - ``(n_apertures, n_omega)``
     - J/(rad/s)
     - no
     - The spectrum collected through each far-field aperture of the spec's
       ``ApertureSet``: the stored spectrum weighted, per frequency, by the profile
       at each column's paraxial image ``z c kappa / omega`` in the mask plane
       (``W**2`` under amplitude weighting, ``W`` at the corrected diameter under
       quadrature weighting) and by its real axial admittance. Cartesian and line
       grids. An ``exact`` row weighs by the hole's exact integral over the grid's
       spectrum, and a set with ``field="nonlinear"`` reduces the state less the
       carried launch field (SEP 53).
   * - ``aperture_on_axis_spectrum``
     - ``(n_apertures, n_omega)``
     - J s/m²
     - no
     - The on-axis spectral fluence behind each aperture placed in a Fourier plane
       of focal length ``distances``, summed over polarisation; with every weight
       one it is ``on_axis_spectrum``. Exact rows and nonlinear sets as for
       ``aperture_spectrum``.
   * - ``region_spectrum``
     - ``(n_regions, n_omega)``
     - J/(rad/s)
     - no
     - The spectrum in each half-open box of physical transverse wavevector of
       ``spectral_regions``; regions that tile the plane sum to ``beam_spectrum``.
   * - ``beam_spectrum``
     - ``(n_omega,)``
     - J/(rad/s)
     - no
     - The whole-beam axial-flux spectral density of a Cartesian or line run, in the
       medium at the plane. Its sum times the angular-frequency spacing is
       ``energy``.
```

`pressure` is in bar, not pascals: it is read straight off the
{py:class}`~solprop.profiles.PressureGradient` the run carries, and a pressure path is a
user-interface object, which is the one documented exception to SI
([conventions.md](../../dev/conventions.md) §1).

### Backend statistics

The entries below and the species entries later on this page carry
`backend=True`, because a saved plane does not hold what they are about. The
far-field `absorbed_power` needs the run's linear operator
([far-field apertures](statistics.md#far-field-apertures-and-angular-regions)). The electron
density, the peak ionisation rate and the plasma integration diagnostics need the field
at the quadrature nodes and the run's rate table; the peak intensity needs the mode profiles on
the axis, which is never a node; the quadrature error needs the two projections of a
stage's own polarisation. A backend forms them from its own buffers in one pass,
where the state already lives, and
{py:func}`~solprop.stats.collect` refuses them by name rather than pulling the state back
across the seam to reconstruct them.

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 24 10 9 9 48

   * - name
     - shape
     - units
     - between planes
     - definition
   * - ``electron_density``
     - ``()``
     - m⁻³
     - yes
     - :math:`\rho(z)\,f(t_\text{end})`: the density times the ionised fraction at the
       **end** of the window -- what the pulse leaves behind, not what it reaches in
       passing -- at the node of largest fraction, which for a mode-averaged run is the
       one node.
   * - ``peak_ionisation_rate``
     - ``()``
     - s⁻¹
     - yes
     - :math:`\max_t W(\lvert E\rvert)` at that same node, so the two describe one
       column and not two.
   * - ``on_axis_electron_density``
     - ``()``
     - m⁻³
     - no
     - The density left behind **on the axis**, :math:`r = 0`, summed over the species:
       the axis field is synthesised from the mode profiles and scanned with the node
       scan's own rate tables, preionisation and running-integral rule (SEP 19). Opt-in,
       on resolved modal routes.
   * - ``on_axis_peak_ionisation_rate``
     - ``()``
     - s⁻¹
     - no
     - The largest rate on the axis over species and time; cycle-averaged on an
       envelope grid.
   * - ``on_axis_species_electron_density``
     - ``(n_species,)``
     - m⁻³
     - no
     - Each species' density left behind on the axis, in mixture order; zero for a
       species without an ionisation channel.
   * - ``on_axis_species_peak_ionisation_rate``
     - ``(n_species,)``
     - s⁻¹
     - no
     - Each species' largest rate on the axis; cycle-averaged on an envelope grid.
   * - ``peak_intensity``
     - ``()``
     - W/m²
     - yes
     - Cycle-averaged analytic Poynting flux
       :math:`\tfrac{1}{2}\varepsilon_0 c\max_t\operatorname{Re}[E(0,t)\cdot E_w(0,t)^*]`,
       from the mode profiles at :math:`r = 0`. The real instantaneous sum-frequency
       term is excluded; the magnetic equivalent is synthesised from :math:`w a`.
   * - ``quadrature_error``
     - ``()``
     - dimensionless
     - yes
     - The relative difference between the projections of one stage's node polarisation
       with the Kronrod rule and with its embedded Gauss subset, taken once per accepted
       step. ``nan`` when the rule has no embedded pair, because the difference of a rule
       with itself is zero and that is not convergence.
   * - ``plasma_undershoot``
     - ``()``
     - dimensionless
     - no
     - The plasma column's band integration (SEP 18):
       :math:`\max(-\Delta S) / \max \Delta S` of the exposure increments, each maximum
       over every sample, node and population, so that a node the field barely ionises
       does not set it. The filtered rate can dip below zero beside a spike,
       so the fraction is non-decreasing only to within this. A large value says the
       rate varies within a sample faster than the grid resolves; recorded, not acted
       on. Zero under the plain trapezoid.
   * - ``plasma_work_defect``
     - ``()``
     - dimensionless
     - no
     - :math:`\max\lvert\int W(1-f)\,dt - (f_\text{end} - f_0)\rvert / \max(f_\text{end}
       - f_0)` over nodes and populations: the loss current's work per ionisation
       potential against the electrons it freed, normalised by the most-ionised node.
       Second order in :math:`\delta t`; recorded, not acted on.
   * - ``absorbed_power``
     - ``(5,)``
     - J/m
     - yes
     - The power the spectral collar, the transverse, evanescent and material channels
       and a custom spectral rate of the linear operator remove, in that order, each
       weighted by the real axial
       admittance as ``energy`` is: together the whole energy decrement
       of the linear flow on a Cartesian or line grid; on a line per metre of y, in J/m².
   * - ``branch_energy``
     - ``(2,)``
     - J/m², J/m or J
     - yes
     - Crystal route: the energy of each forward branch, slow branch first,
       :math:`\tfrac12\varepsilon_0c\sum\lvert a_j\rvert^2` over the transverse
       columns and frequencies with the Parseval weights; per square metre on a
       plane wave, per metre on a line. ``energy`` is their sum.
   * - ``branch_spectrum``
     - ``(2, n_omega)``
     - J s/(rad m²), J s/(rad m) or J s/rad
     - no
     - Crystal route: the spectral energy density of each forward branch, summed
       over the transverse columns.
   * - ``absorbed_energy``
     - ``(2,)``
     - J/m², J/m or J
     - yes
     - Crystal route: the energy the node collar and the temporal absorber, in that
       order, have removed since the launch, the mask's removal after each counted
       with its absorber. It integrates these two only: the spectral collar's and
       the transverse ramp's removal appear in ``absorbed_power`` as rates at a plane
       and are not integrated, so the launch energy equals the final energy plus the
       sum of ``absorbed_energy`` only when those two are off (SEP 8 §6.6), and then
       only up to the energy the nonlinear stages themselves exchange (below).
   * - ``mask_shares``
     - ``(4,)``
     - dimensionless
     - no
     - Crystal route: how the nonlinear polarisation's :math:`\sum\lvert
       \widetilde P\rvert^2` (the quadratic part, and the cubic one with a Kerr
       term) over the fine grid is shared between frequencies below the band, above
       it, frequencies in band but off the sample mask in transverse wavevector, and
       the mask itself. Without a Kerr term optical rectification dominates the
       total: for any narrowband field most of it lies at zero frequency, below the
       band. Where a Kerr term dominates the source, the part on the mask does, and
       the cube of one carrier puts 1/9 of its on-frequency power at the third
       harmonic, above the band when the band ends below it. The quadratic product of one carrier lies at zero frequency and at
       its second harmonic, so it puts nothing above the band when the active band
       holds that harmonic; on a band that ends below it (800 to 1100 nm for a
       1030 nm carrier, say) the harmonic itself is counted above the band. The four
       entries are :math:`r_0 = s_{\rm below}/s_{\rm on}`,
       :math:`r_1 = s_{\rm above}/s_{\rm on}`, :math:`r_2 = s_{\rm off}/s_{\rm on}`
       and :math:`r_3 = s_{\rm on}/s_{\rm total}`: the share of the total of part
       :math:`i` is :math:`r_i r_3`, and the four shares add to 1. With nothing on
       the mask the first three are ``inf`` where their part is nonzero and 0 where
       it is zero, and :math:`r_3` is 0 (four zeros for a zero polarisation).
       :math:`r_2`, the in-band part off the mask beside the part on it, is the
       informative one: a crystal run warns once, in its log, when it exceeds the
       level the run states (``mask_warning``; SEP 8 Appendix E sets none). A stated
       level takes the diagnostic at every saved plane even when ``mask_shares`` is
       not asked: one more pass of the nonlinear source on the fine grid, about 30
       times the cost of ``energy`` (2.6 ms against 0.09 ms per plane measured on
       16 x 8 columns with 256 time samples). On the plane wave :math:`r_2` is
       identically 0, since its one column admits the whole active band, so the
       warning cannot fire there. A diagnostic recorded at saved planes; it stops
       nothing.
   * - ``product_margin_share``
     - ``(2,)``
     - dimensionless
     - no
     - Crystal route: the share of each branch's energy in the transverse columns
       outside the product box, where a quadratic product aliases; exactly zero on a
       plane wave.
   * - ``plasma_boundary_level``
     - ``()``
     - dimensionless
     - no
     - The free-current integrand :math:`fE` at its largest in the :math:`2K` samples
       the band rule's filter reads past the window's start, relative to its largest
       anywhere, both over every node and population:
       non-zero only for a pre-ionised run, and the size of the start-up term of the
       finite-window budget. Zero under the plain trapezoid.
```

The three `plasma_*` diagnostics are recorded by default wherever the field plasma
integrates by the band rule
({py:class}`~solprop.nonlinear.responses.PlasmaResponse`'s `integration`), at each
save plane, on every CPU backend; a native device build refuses them by name.

For spatial runs, `peak_intensity` is the maximum of the signed local axial flux over
physical transverse samples and time; `on_axis_intensity` reconstructs the axis
explicitly. Both are measured in the medium at the plane, with the complex axial
admittance ([energy and flux in a medium](../free-space/flux.md)). For modal runs,
`peak_intensity` retains the on-axis definition above. A radial saved spectrum can be
analysed by passing `flux=SpatialFlux.resolve(grid, radial_grid, medium, z=plane.z)` to
`collect`; this supplies the transverse measure and the medium at the plane, and
prevents a Hankel column from being interpreted as a modal amplitude. For example,
`collect(default_spec("radial"), grid, plane, flux=flux)` returns whole-beam energy,
both intensities, both radii, radial FWHM and the on-axis spectrum.
The radial second-moment radius is
`sqrt(2 sum(w_r r² F) / sum(w_r F))`, where `F` is the signed axial flux integrated
over the whole time window; a profile negative beyond its rounding budget has no width
and is refused. Interpolated widths use linear interpolation from the separately
reconstructed axis to the radial samples. They describe the central lobe only;
a hollow profile has a valid second moment but no central width at a threshold
its axis fluence lies below (the thresholds are fractions of the peak fluence).

The quadrature error is **an alarm, never a controller input** (see the
[design decisions](../../dev/decisions.md)): above $10^{-6}$ the backend logs a warning once
per plane, because a rule too coarse for the integrand is a modelling error that no step
size can fix. It is the embedded estimate, which costs one extra projection per accepted
step. A check that reconstructed the on-axis polarisation from its modal expansion and
compared it with the polarisation evaluated directly there would cost a whole extra
transform and response pass instead, and is not provided.

**Node maxima and the axis.** `electron_density` and the species densities are read at
the node of largest total electron density, and the peak rates are maxima over the
nodes: values *sampled* at the rule's nodes. The default rule has a node at
$r/a \approx 10^{-3}$, so for one HE₁₁ mode they are the axial values to about $10^{-5}$.
A few-node field-scale rule ([radial nodes](../waveguides/radial-quadrature.md)) has its
innermost node well off the axis -- at 92% of the axial intensity for five Gauss nodes
-- so a steep rate's node maximum is far below the axial peak, and the run warns
(`SampledPeakWarning`). The four `on_axis_*` statistics read the axis itself, at the
cost of one extra row's rate scan per saved plane, or none when the rule's own
Gauss-Radau node is on the axis. They are opt-in and saved-plane only, and refused by
name on the spatial routes, a general modal guide, the mode-averaged route, a problem
without plasma and the TDSE route (which never evaluates an atom for a statistic).
Every backend uses the same host routine for an extra axis scan, or reuses a Radau
axis row from its own node scan. CPU parity is qualified. A GPU build of the native backend brings
only that row's spectrum to the host; GPU qualification remains follow-up work
([SEP 19](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0019-field-scale-quadrature.md)). A multimode
field's largest density need not lie on the axis, so the node maxima keep their
meaning beside them.

The ionised fraction behind `electron_density` and the species statistics is the plasma
response's own, with the pre-ionised part inside the exponential, so the density a run
reports is the density its polarisation saw.

### The crystal route

A crystal run (SEP 8) stores equal-flux branch amplitudes, two forward branches per
transverse column, so it admits its own list of statistics
({py:data}`~solprop.stats.catalogue.CRYSTAL_STATISTICS`): `energy`, `energy_window`,
`spectral_flux`, `beam_spectrum`, `region_spectrum`, `branch_energy`,
`branch_spectrum`, `peak_power`, `peak_power_window`, `peak_power_total`,
`analytic_flux`, `peak_intensity`, `on_axis_intensity`, `on_axis_spectrum`, `fwhm_r`,
`beam_radius`, `absorbed_power`, `absorbed_energy`, `mask_shares` and
`product_margin_share`. A plane wave also refuses `fwhm_r` and `beam_radius`: it has
no transverse profile, and its one column is the axis. Every other name is refused by
name, with its reason ({py:func}`~solprop.stats.catalogue.crystal_refusal`): the modal
centroid and widths, the general modal metric, a mode's zero-dispersion wavelength,
the gas profiles, the plasma and species statistics, the far-field apertures (which
need the crystal's exit face; [read them outside](../free-space/crystals.md#the-field-outside-the-crystal))
and the modal quadrature error. No statistic is
evaluated between save planes on this route yet, and a custom absorber rate is
refused: loss in a crystal is out of scope.

The reference backend forms the whole-plane statistics: `energy`, `branch_energy`,
`energy_window` (shape `(n_windows, 2)`, each branch summed over the columns),
`spectral_flux` and `beam_spectrum` (the same array), `branch_spectrum` and
`region_spectrum`. Each is an exact sum of $\tfrac{\varepsilon_0c}{2}\lvert
a_j\rvert^2$ over the samples with the column weights and the temporal energy weights:
energies in J/m², J/m or J (plane wave, line, Cartesian), spectra in J s/(rad m²),
J s/(rad m) or J s/rad. A region collects the columns whose solved transverse
wavevector lies in its half-open box. Either backend asks the caller for the
mask-share warning level, or `None` for no warning, before it collects any statistic,
since SEP 8 sets no default. With a level, either backend takes the mask diagnostic at
every plane it observes, whether or not `mask_shares` is asked, and warns once.

The native backend evaluates every statistic of the route on a field grid, the route's
default set among them, and each is compared with the reference backend's in the
backends' parity tests. A crystal run on an envelope grid runs on the reference backend
alone ([backends](../free-space/crystals.md#backends)). Either backend refuses, by name,
the route's statistics of a state that holds a value that is not finite, and a value
that overflows from a finite state; a width that the fluence does not define is
delivered as NaN.

It also forms the time-domain statistics from each column's analytic signals of the
transverse electric and magnetic fields, $\mathbf E=F_Ea$ and $\mathbf H=F_Ha$, with
the cycle-averaged axial flux $S_z=\tfrac12{\rm Re}(E_xH_y^*-E_yH_x^*)$ summed over the
columns with their weights: `peak_power_total` is its peak, `peak_power` (shape `(2,)`)
the peak of each branch's field alone and `peak_power_window` (shape `(n_windows, 2)`)
the same for the light in each half-open window, in W/m², W/m or W.
`analytic_flux` is the branch-diagonal peak, each branch counted as
$\tfrac{\varepsilon_0c}{2}\lvert a_j(t)\rvert^2$: it leaves out the flux carried by
the cross-frequency and cross-branch terms, which `peak_power_total` includes.

The units follow the kind, since a plane wave is per unit area and a line per unit
width: an energy is in J/m², J/m or J, a power in W/m², W/m or W, `absorbed_power` in
J/m³, J/m² or J/m, and a spectrum in J s/(rad m²), J s/(rad m) or J s/rad (plane wave,
line, Cartesian); the catalogue's units column gives the Cartesian ones. Intensities
are in W/m² and widths in m on every kind.

The real-space statistics read the laboratory fields at the transverse nodes.
`peak_intensity` is the largest cycle-averaged axial flux over the nodes and the time
samples; on a plane wave it is `peak_power_total`. `on_axis_intensity` and
`on_axis_spectrum` read the node at the window's centre, $x=y=0$, which is not where a
beam displaced or walked off lies. `fwhm_r` and `beam_radius` are taken about the
fluence centroid, so that walk-off moves a beam without widening it: `beam_radius`
holds the second-moment radius, $\sqrt{2\langle r^2\rangle}$ on a Cartesian grid and
$2\sqrt{\langle x^2\rangle}$ on a line, and the first radius where the fluence falls to
$1/e^2$ of its peak, and `fwhm_r` is a full width. A width that is not defined, as on a
dark plane, is NaN. Every peak is read at the grid's time samples, not between them, so
a Gaussian of intensity FWHM $\tau$ whose peak lies $\delta\le dt/2$ from a sample is
underestimated by $1-\exp(-4\ln2\,\delta^2/\tau^2)\le4\ln2\,\delta^2/\tau^2$. The
$1/e^2$ radius and the FWHM are interpolated between nodes, which costs them about 0.5
to 2 % on a resolved beam; the second-moment radius of a resolved equal-flux Gaussian of
waist $w$ on a line, on the ordinary branch, is $w$ to order $1/(kw)^4$, the change of
the field with $\mathbf q$ at fixed flux. On a Cartesian grid the radius lies above $w$
by about $5/(kw)^2$ (1.5e-5 at $w$ = 60 µm, measured): about nine tenths of the excess
is the field map's dependence on $\mathbf q$, its polarisation turning and renormalising
with the wavevector, and about one tenth is the dependence of $k_z$ through $F_H$. A beam that a coarse grid
does not resolve (a waist of the order of the node spacing, or a spectrum the product box
cuts) gives the widths of the state on the grid, not of the continuous beam.

`absorbed_power` (shape `(5,)`) holds the rates at the plane of the spectral collar,
the transverse ramp, the cap on content in band off the mask, the material loss and a
custom rate: the last two are 0.0, since a crystal has no material loss here and a
custom rate is refused. `absorbed_energy` (shape `(2,)`) integrates the node collar and
the temporal absorber since the launch: an in-stage absorber by the trapezoid rule over
the accepted steps, which overestimates a step of a constant rate $\alpha$ by about
$(\alpha\,dz)^2/12$, and the split temporal absorber exactly, the mask's removal after
it included. At a plane the run interpolates rather than lands on, it is the account
at the step's start plus a trapezoid to the plane with the interpolated state's power.
The run keeps the account only when the statistic is asked. It is written with the
run's outcome at each saved plane and a resumed run continues it from there
([resuming](resuming.md)); a file written before the account was recorded is refused
by name. The account and the fall in `energy` differ by more than the absorbers the
account leaves out: the nonlinear stages exchange a little energy with a pulse on the
ramp of the time window, through aliased products and through what asymmetry the
tensor keeps ([reading the output](../free-space/crystals.md#reading-the-output)).

The two readings are dimensionless and have the same shape on every kind.
`mask_shares` (shape `(4,)`) reads the mask diagnostic of the state at the plane, one
more pass of the nonlinear source; its entries are ratios to the part on the mask, as
the table above says. On a plane wave the off-mask ratio is identically 0: its one
column, $\mathbf q=0$, is never off the mask. The diagnostic is taken where
`mask_shares` is asked and at every saved plane of a run that states a warning level:
the run then logs one warning when the off-mask ratio exceeds the level. A stated level
costs that pass at every saved plane (2.6 ms against 0.09 ms for the plane's other
statistics on a 16 × 8 grid with 256 time samples); `None` costs nothing.
`product_margin_share` (shape `(2,)`) is each branch's energy in the columns outside
the product box, where `branch_energy`'s weights are used, divided by the branch's
energy; 0 for an empty branch, and exactly 0 on a plane wave.

On an envelope grid the route forms nine of these: `energy`, `branch_energy`,
`energy_window`, `spectral_flux`, `beam_spectrum`, `branch_spectrum`,
`region_spectrum`, `mask_shares` and `product_margin_share`, with the envelope
grid's energy weights (`dt / n_t` on every bin) and the same units. The other eleven
({py:data}`~solprop.stats.catalogue.CRYSTAL_ENVELOPE_REFUSED`) are refused there by
name, each reason saying what the envelope grid does not form or account for, with the
grid kind (`crystal_refusal(names, kind, grid_kind)`, which raises `GridError` for a grid
kind other than `"field"` or `"envelope"`); a field grid forms them. The default statistics on an envelope grid are `energy`,
`branch_energy`, `mask_shares` and `product_margin_share`. `mask_shares` sorts the fine
spectrum by absolute frequency, so its classes mean what they mean on a field grid.
On either kind its ratios below and above the band count only what the fine time grid
holds, so they depend on `n_to`: grids with different fine sizes can report different
shares for the same state, and fine grids that both hold the products report the same
shares; the in-band ratio $r_2$ does not depend on this. Where the Kerr term's groups at twice the carrier are skipped (a
band under a factor of 3), its share above the band leaves out the third harmonic, and
where the doubly conjugated group reaches above zero frequency its share below the band
leaves out that group's part ([envelope grids](../free-space/crystals.md#the-kerr-terms-carrier-groups)).

### Spatial width requirements

`fwhm_r` is implemented for radial geometry. It requires the transverse coordinates
and physical field reconstruction; a temporal modal spectrum alone cannot supply a
radial width. Missing geometry is reported explicitly.

## Species populations

Mixture capillary defaults include all five species statistics. Radial and Cartesian
mixture construction adds them when no explicit `StatsSpec` was supplied. Species
order always follows the mixture, including zero rows for non-ionising components.

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 24 18 9 9 40

   * - name
     - shape per plane
     - units
     - between planes
     - definition
   * - ``species_ionisation``
     - ``(n_species, n_nodes)``
     - dimensionless
     - yes
     - Final ionised fraction, including preionisation.
   * - ``species_density``
     - ``(n_species,)``
     - m⁻³
     - no
     - Component number density.
   * - ``species_electron_density``
     - ``(n_species,)``
     - m⁻³
     - yes
     - Electron densities at the node with the largest total electron density.
   * - ``species_peak_ionisation_rate``
     - ``(n_species,)``
     - s⁻¹
     - no
     - Largest instantaneous rate over time and nodes.
   * - ``species_ionisation_energy``
     - ``(n_species,)``
     - J/m
     - no
     - Final ionised inventory, integrated with physical transverse weights.
```

The total electron-density statistic sums the species at that same node; it does
not sum independently selected species maxima. Periodic species fractions and electron
densities use these same definitions between save planes. Pulse work subtracts the
initial inventory. The [mixture guide](../media/mixtures.md) gives the formulas and processing
accessors, including node fluence and the separately attributed linear absorption.
