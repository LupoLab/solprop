# SEP 57 — A transverse index profile on the free-space grids

| | |
|---|---|
| **SEP** | 57 |
| **Title** | A transverse index profile on the free-space grids |
| **Author** | John Travers |
| **Drafting agent** | Claude Fable 5.2 |
| **Status** | Final |
| **Review status** | Reviewed |
| **Reviewers** | Opus 5.5 (AI); John Travers (human) |
| **Type** | Feature |
| **Created** | 2026-12-08 |
| **Resolution** | Accepted 2026-12-08 by John Travers in pull request [#982](https://github.com/LupoLab/solprop/pull/982), after the three AI reviews and the author's own review recorded in Part III. |
| **Requires** | [SEP 34](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0034-medium-flux.md) (the flux measure); [SEP 40](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0040-transverse-absorbing-boundaries.md) (transverse boundaries) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | Opus 5.5 (AI) for John Travers, branch `feature/sep-0057-transverse-index-structure` ([#987](https://github.com/LupoLab/solprop/pull/987)); started 2026-12-09, complete 2026-12-09; the device builds run on an NVIDIA A40 and an AMD Instinct MI325X; left over: [#991](https://github.com/LupoLab/solprop/issues/991), [#988](https://github.com/LupoLab/solprop/issues/988) |
| **Manual pages** | [Guides on a free-space grid](../../../guide/free-space/guides.md), [The free-space model](../../../guide/free-space/model.md#a-transverse-index-profile), [Spatial decompositions](../../../guide/setup/spatial-decompositions.md#a-guide-on-a-free-space-grid), [Choosing a stepper](../../../guide/numerics/choosing-a-stepper.md), [Execution resources](../../../guide/performance/resources.md) and the gallery examples `plot_13_graded_index_fibre`, `plot_14_graded_index_offset_launch` and `plot_15_graded_index_taper`; developer pages [Kernel contract](../../kernel-contract.md) and [Benchmarks](../../benchmarks.md) |

## Part I — Proposal

### 1. Abstract

The free-space routes propagate a field on a transverse grid through a medium whose
index is the same at every point of the cross-section. This SEP adds a weak, continuous
transverse index profile to them, so that the radial, Cartesian and line grids can carry
a graded-index fibre: every mode the grid resolves, bound or not, with no table of modes
and no rule about where a mode is cut off. The profile enters as a linear polarisation
with the local wavenumber difference in place of the susceptibility difference, which
agrees with the mode spectrum of the scalar one-way wave equation through second order
in the contrast. Its stiff part is applied as phase multiplications in real space on a
fixed lattice of planes, in a composition that cancels the leading splitting error; the
small remainder is carried in the stages. The linear step between planes, the nonlinear
responses, the launch, the noise, the energy measure and the boundaries are the routes'
own. The profile may vary along z, which gives a taper. Success is judged by the
propagation constants and the self-imaging of a parabolic fibre against the analytic
ladder and against the general modal route, by conservation of the routes' energy, by
agreement of the radial and Cartesian grids on a symmetric case, and by measured cost on
a large CPU node and on a GPU, for which the kernels are structured from the start.

### 2. Motivation and scope

**Use case.** Supercontinuum in a graded-index multimode fibre pumped at 1064 nm: the
52 µm fibre of [1] and [2], core radius 26 µm and index contrast $\Delta = 0.0088$. The
visible part of that spectrum is seeded by geometric parametric instability, which comes
from the periodic self-imaging of the beam, and experiments report that the launch
(spot size, offset, tilt) decides the result. At 1064 nm the fibre guides about 110
modes in each polarisation. The flattest visible spectra reported come from fibres
tapered along their length.

solprop reaches this fibre today through the general modal route, and
[SEP 55](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0055-per-channel-frequency-support.md) removes the rule that limited it to
two channels. That route stays the right one for a few channels whose dispersion must be
exact. It does not reach the experiment's launch:

- A guide of `GradedIndexProvider` holds one azimuthal order, so only a centred, round
  beam can be launched.
- Its record grows as channels × nodes × frequencies. SEP 55 estimates between a few
  and tens of gigabytes for seven radial channels after its performance phase, and
  interim measurements on its implementation (pull request #978) report 9 GB for two
  channels at the use case's time grid. By the same arithmetic a hundred channels on
  an angular rule would need about a terabyte for each map.
- A channel exists only where it is bound. Light at and below a cut-off is dropped
  (SEP 55), and a taper moves the cut-offs along the fibre (issue #975).

A field on a transverse grid has none of these limits. Its state grows as points ×
frequencies, a mode past its cut-off spreads into the cladding and is absorbed at the
edge of the grid, and any launch the grid resolves can be made.

A second use, of lower priority, is a gas whose density varies across the beam and
along it: a gas jet, or a thermal lens. Issue #371 names these. It is left there
(§4.8).

**In scope.**

- A transverse index profile on `RadialGrid`, `FreeGrid` and `LineGrid`: one continuous,
  piecewise differentiable shape function and an index contrast $\Delta$ of at most
  0.01, on a `SpatialMedium` that is itself constant along z.
- Both time grids the routes take, a `FieldGrid` and an `EnvelopeGrid`. Nothing in §4
  depends on which: the profile, the planes and the remainder act frequency by
  frequency on the grid's own bins. The author expects supercontinuum runs to be made
  mostly on an envelope grid, whose state is smaller (§6.3). The general modal route
  takes a field grid only, so the comparisons with it (V9, V20) are made on one.
- The model of §4: the local-wavenumber polarisation, the lattice of phase planes and
  the in-stage remainder; with the routes' existing responses, launch, noise, energy
  statistic, transverse boundaries and output.
- A profile whose radius and contrast vary along z (§4.7).
- `RungeKutta()` and `LowStorageRungeKutta()` on both backends.
- The structure and the tuning of the new kernels for large CPU nodes and for GPUs
  (§6.3), with benchmarks at the scale of the use case.
- A processing function that projects a saved field onto the modes of a
  `GradedIndexProvider`, for comparison with the modal route.

**Out of scope.**

- A profile with a jump (a step-index fibre). The composition needs the gradient of the
  profile, and a jump is not resolved spectrally on these grids. It is refused.
- Vector effects: the polarisation corrections of a guide, birefringence, and transport
  at high numerical aperture (#194). The model is scalar in each Cartesian component, as
  the routes are.
- Reflection at the fibre's faces and backward waves.
- `PlanarGrid`, and a medium whose own index varies along z (the pressure path of the
  radial route), with a profile.
- A gas whose density varies (§4.8, #371).
- `Multistep()` with a profile in the first release (§5, Q3).
- Any change to the general modal route.

### 3. Context

**The free-space routes** ([the free-space model](../../../guide/free-space/model.md)).
The state is the field in transverse spatial frequencies: Hankel columns $k_r$ on a
`RadialGrid`, Fourier columns on a `FreeGrid` or a `LineGrid`. The linear operator is
exact and diagonal there, $D = -i(k_z - \text{frame})$ with
$k_z = \sqrt{k^2 - k_\perp^2}$ and $k = n(\omega)\,\omega/c$ the same at every point.
The interaction-picture marches take it as an exponential
([the solver](../../../guide/numerics/solver.md)). The nonlinear polarisation is evaluated
pointwise in real space and returned with the prefactor
$-i\omega^2/(2\varepsilon_0 c^2 k_z)$ of each column. Energy is the axial flux, with the
admittance $\varepsilon_0 c^2 k_z/\omega$ of each column
([energy and flux in a medium](../../../guide/free-space/flux.md)).

Where the pieces are:

- `src/solprop/translate/spatial.py`: `SeparableOperator`, the operator of the Cartesian
  and line routes, held as vectors over frequency and over columns and evaluated element
  by element (`separable_values`, `longitudinal_root`); `axial_admittance`.
- `src/solprop/translate/radial.py`: `radial_operators`, which stores the radial
  operator densely, of shape `(n_r, n_pol, n_omega)`.
- `src/solprop/backends/numpy_ref/source.py`: `_nonlinear_free`, the Cartesian stage. It
  takes the inverse transverse transform of the state into a scratch array, and then,
  chunk of points by chunk, overwrites that scratch with the transformed response. The
  field in real space at every frequency is therefore held only until the responses
  are evaluated. The radial stage goes through the modal pipeline, with the real Hankel
  matrices applied on the rows of the fine time grid.
- `native/src/general/trial_separable.inc` and `separable_layout.hpp`: the same stage
  and the same element-by-element coefficients on the native CPU and device builds. A
  device has a faster path for an envelope Kerr run (`volume_kerr_` in `setup.cpp`),
  which transforms in three dimensions at once (a transform of rank 3) and whose faster
  order an in-stage term switches off.
- `src/solprop/stepper/schedule.py`: `StepTargets` and `landing`, the positions an
  adaptive march must land on.

**A position-dependent term already runs inside the stages.** The real-space collar of
SEP 40 is a rate $\alpha(\mathbf r)$ at each point, carried as
`transform.geometry.absorber_rate` and applied in every stage as
$F\,\mathrm{diag}(-\alpha/2)\,B$, with $B$ and $F$ the inverse and forward transverse
transforms. On the separable routes it has its own pass, an inverse and a forward
transform of the stage's input (`separable_spatial_core`); on the radial route it is one
precomposed matrix (`radial_absorber_matrix`). A step limit is checked at translation
(`_check_spatial_collar_stability`). The remainder term of §4.4 has the same form with a
complex multiplier that depends on frequency.

**No route has a position-dependent phase.** Every route's $D$ is diagonal in its
transverse spectral basis. The planar hybrid route resolves a guide in x through slab
modes and is diagonal per channel. A real-space phase exists only between planes of a
transport, as `ThinLens` in `src/solprop/coupling/elements.py`. Graded-index guides
exist only as providers of the general modal route.

**A linear flow that is not a diagonal exponential** exists for channel mixing: the
coupled flow of `src/solprop/translate/coupled.py`, a matrix over channels at each
frequency. It does not scale to a matrix over the points of a grid, as #371 notes.

**State copies.** On a Cartesian grid `RungeKutta()` holds 13 copies of the state on
`numpy_ref` and 15 on native, and `LowStorageRungeKutta()` four or five; native holds
one fewer only without an in-stage term
([choosing a stepper](../../../guide/numerics/choosing-a-stepper.md)).

**Issues.**

- [#371](https://github.com/LupoLab/solprop/issues/371), free space has no transverse
  index structure, "waiting on a use case". This SEP names a use case, a solid guide,
  and builds the term the issue asks for. The issue's gas examples stay with it
  (§4.8). Its three warnings are answered in §4: the
  first-order source model is not the one-way operator (§4.2 measures the difference
  and removes most of it); the conserved quantity is the flux-weighted norm (§4.3); and
  no dense matrix across the points is used (§4.4).
- #206, Cartesian and line free space require a medium constant along z. The medium of
  a profile run stays constant; only the profile varies. Unchanged.
- #205, only the order-zero Hankel transform: unchanged, so a radial run stays round.
- #194, scalar flux and transport: unchanged.
- #330, the general route at full width does not scale: the same question is asked of
  these kernels in the performance phase.
- #980, the mode spacing of `GradedIndexProvider` is not converged at 64 elements:
  found while prototyping this proposal, and it sets the tolerance of V9.
- SEP 55 and its follow-ups #975 and #976: unchanged. §7 uses the modal route as a
  reference.

### 4. Theory

Fields are in the frequency domain, in the internal convention of
[conventions](../../conventions.md) §2: the one the routes' operator $D$ is written in, with
a forward wave $e^{-i k_z z}$. In the optics convention of the manual every $i$ below
changes sign. $\mathbf r$ is the transverse position, and $B$ and $F$ are the inverse
and forward transverse transforms of the grid.

#### 4.1 The one-way scalar equation

Let $\varepsilon(\mathbf r, \omega)$ be the relative permittivity of the guide and
$\varepsilon_{\rm ref}(\omega)$ that of the medium, taken on the axis, with
$k = \sqrt{\varepsilon_{\rm ref}}\,\omega/c$. For a contrast small enough that
$\nabla(\nabla\cdot\mathbf E)$ can be dropped, each Cartesian component obeys

$$
\partial_z^2 E + \mathsf M\,E = -\mu_0\omega^2 P,
\qquad
\mathsf M = \mathsf K_z^2 + V,
\qquad
\mathsf K_z^2 = k^2 + \nabla_\perp^2,
\qquad
V(\mathbf r,\omega) = \frac{\omega^2}{c^2}\,(\varepsilon - \varepsilon_{\rm ref}).
$$

$\mathsf K_z$ is the routes' $k_z$, diagonal in the transverse spectral basis. The
forward wave obeys

$$
\partial_z E = -i\,\mathsf M^{1/2} E - \frac{i\mu_0\omega^2}{2}\,\mathsf M^{-1/2} P .
\tag{1}
$$

The bound modes are the eigenfunctions of $\mathsf M$ with eigenvalues $\beta^2$ above
$k^2(1 - 2\Delta)$. For the unbounded parabola,
$\varepsilon = \varepsilon_{\rm ref}(1 - 2\Delta r^2/a^2)$,

$$
\beta_g = k\sqrt{1 - \epsilon g},
\qquad
\epsilon = \frac{2\sqrt{2\Delta}}{k a},
\qquad
g = 2m + |l| - 1 ,
\tag{2}
$$

the formula of SEP 55 §4.2. The spacing of neighbouring radial modes is close to
$2\sqrt{2\Delta}/a$, which gives the self-imaging period
$z_p = \pi a/\sqrt{2\Delta}$, 0.616 mm for the fibre of §2. The spacings are not equal:
their second difference is $-k\epsilon^2$, here −12.2 rad/m. That number sets the length
over which the self-imaging of a beam of several modes stays sharp, tens of centimetres
here, and a model that gets it wrong changes the result of a run of that length. It is
the quantity §4.2 and §4.4 are judged by.

**The frame.** The routes' co-moving frame is the medium's, at transverse frequency
zero. Because $k\epsilon$ does not depend on frequency, the group delay of a mode of
(2) differs from the medium's only by the relative amount $\epsilon^2 g^2/8$: 1 fs/m
for `LP01` and 0.15 ps/m for `LP07`. The frame is kept.

#### 4.2 The profile as a polarisation: the local-wavenumber form

The routes already solve $\partial_z E = -i\mathsf K_z E - (i\mu_0\omega^2/2)\,
\mathsf K_z^{-1} P$. The direct way to add a profile is to add its linear polarisation
to $P$:

$$
\partial_z E = -i\bigl(\mathsf K_z + \mathsf K_z^{-1}\,k\,U_1\bigr)E + \dots,
\qquad
k\,U_1 = \tfrac12 V .
\tag{3}
$$

This is the model of #371. It is exact to first order in $V$ and no further: with
$\mathsf Y = V + \nabla_\perp^2$,

$$
\mathsf M^{1/2} = k + \frac{\mathsf Y}{2k} - \frac{\mathsf Y^2}{8k^3} + \dots
$$

and (3) lacks the term $-V^2/8k^3$. The proposal replaces the susceptibility difference
by the difference of the local wavenumber,

$$
U(\mathbf r,\omega) = k_{\rm loc} - k = k\Bigl(\sqrt{\varepsilon/\varepsilon_{\rm ref}} - 1\Bigr)
= \frac{V}{2k} - \frac{V^2}{8k^3} + \dots ,
\qquad
\partial_z E = -i\bigl(\mathsf K_z + \mathsf K_z^{-1} k\,U\bigr)E + \dots
\tag{4}
$$

In terms of the polarisation, the susceptibility $n^2 - n_{\rm ref}^2$ is replaced by
$2 n_{\rm ref}(n - n_{\rm ref})$. Expanding $\mathsf K_z^{-1}k = 1 - \nabla_\perp^2/2k^2
+ \dots$ shows that the generator of (4) agrees with $\mathsf M^{1/2}$ through second
order except for a commutator, $[\nabla_\perp^2, V]/8k^3$. That commutator is
$[G, \nabla_\perp^2/2k]$ with $G = -V/4k^2$, so to this order it is removed by the
change of variable $e^{G}$, a multiplication in real space by a factor close to one,
$(k/k_{\rm loc})^{1/2}$. A change of variable leaves the spectrum alone. So the
propagation constants of (4) agree with those of the one-way equation (1) through
second order in $V/k^2$, for any profile, and their error is of third order.

Measured, for the fibre of §2 at 1064 nm on a radial grid of 200 points and outer radius
$3a$, as the difference from the eigenvalues of $\mathsf M^{1/2}$ on the same grid, in
rad/m:

| | `LP01` | `LP02` | `LP03` | `LP04` | `LP05` | `LP06` | `LP07` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Form (3), first order | 0.76 | 5.3 | 14.5 | 28.3 | 46.8 | 70.2 | 101.5 |
| Form (4), local wavenumber | 0.0002 | 0.003 | 0.015 | 0.040 | 0.085 | 0.15 | 0.25 |

The error of (3) grows as the square of the mode order, with a second difference of
+4.6 rad/m against the physical −12.2: it would make the self-imaging last about 1.6
times too long. On this grid the eigenvalues of $\mathsf M^{1/2}$ themselves agree with
(2) to 0.006 rad/m for `LP01` to `LP04`; `LP05` to `LP07` feel the cladding, which (2)
does not have, and differ from it by 0.26, 5.9 and 86 rad/m. At 600 nm (13 bound
radial modes) and at 2.1 µm (4), the error of (4) stays below 0.6 rad/m.

**What is neglected.** The vector term: the same neglect as the `LP` family of
`GradedIndexProvider`, from which the limit on the contrast is taken. Its size for
this fibre was not computed. The factor $e^{G}$ between the field and the variable of
(4): under 1 % at the core's edge and under 0.1 % inside a beam of 10 µm radius. The
nonlinear polarisation, the launch and the output treat the variable as the field.
Backward waves.

#### 4.3 What is conserved

Write the generator of (4) as $-i\,\mathsf K_z^{-1}\mathsf S$ with
$\mathsf S = \mathsf K_z^2 + kU$. For a real profile $\mathsf S$ is Hermitian, so
$E^\dagger \mathsf K_z E$ is conserved whatever $U$ is, and also when $U$ changes along
z, because $\mathsf K_z$ does not. That form is the axial flux with the admittance of
each column, which is the energy the routes already report. The nonlinear term keeps
its prefactor $\mathsf K_z^{-1}$, so its pairing with the field is unchanged and the
argument that makes the Kerr term conserve that energy is the one in force today. No
new measure is introduced: the launch, the noise and the `energy` statistic are used as
they are.

Two qualifications.

- **The window.** §4.4 applies the obliquity factor only inside a window $W$ of
  transverse wavenumbers. The generator is then $\mathsf K_z + \mathsf A U$ with
  $\mathsf A = 1 + W(k\mathsf K_z^{-1} - 1)$, and what is conserved is
  $E^\dagger \mathsf A^{-1} E$: the flux inside the window and the plain norm outside
  it. It is positive on propagating columns, so the model is stable and its spectrum is
  real. The reported energy is conserved for light inside the window and oscillates,
  without drift, by an amount bounded by the power outside it. Measured over ten
  self-imaging periods: $7\times10^{-12}$ for a beam of 10 µm radius, and
  $2\times10^{-4}$ for a beam of 1.5 µm that puts 0.8 % of its power outside. Noise,
  a tight focus, a tilt and light past cut-off all put power there.
- **Evanescent columns and loss.** Columns that do not propagate carry no admittance
  and are damped, as today; a plane couples a little light into them, which is lost.
  A medium with a complex index makes $U$ complex, and a plane then changes the
  amplitude by the difference in absorption across the profile. Both are small and
  neither is a gain.

#### 4.4 The lattice of phase planes

$U$ reaches $k\Delta$ at the core's edge: $7.5\times10^4$ rad/m at 1064 nm and more at
shorter wavelengths. Carried in the stages as (4) is written, it limits an explicit
march to steps of micrometres (§6.1 measures 2.5 µm). It is therefore split:

$$
\mathsf K_z + \mathsf K_z^{-1}kU = \mathsf K_z + U + \mathsf R,
\qquad
\mathsf R = \bigl(k\,\mathsf K_z^{-1} - 1\bigr)U .
$$

- $U$ is a function of position and frequency, so $e^{-i w U}$ is a multiplication in
  real space, exact for any weight $w$. It is the phase of a thin lens.
- $\mathsf R$ is the obliquity correction. On guided light $k\mathsf K_z^{-1} - 1$ is at
  most about $\Delta$, so $\mathsf R$ is of second order, about $2\times10^3$ rad/m in
  norm when it is applied only to transverse wavenumbers up to twice the guide's
  numerical aperture (a smooth window; beyond it no guided light exists and the factor
  grows without bound towards grazing columns). It is not stiff, and it is carried in
  the stages.

**The lattice.** Planes are placed along z. Between two planes the route's own march
integrates everything else: the diagonal $\mathsf K_z$ exactly, and $\mathsf R$, the
nonlinear terms and the absorbers in the stages. At each plane the state is multiplied
in real space by a phase. The composition is algorithm 4A of Chin and Chen [6]: over a
unit of two intervals of length $\delta$,

$$
e^{-i\frac{\delta}{3}U}\;\Phi(\delta)\;e^{-i\frac{4\delta}{3}\tilde U}\;\Phi(\delta)\;e^{-i\frac{\delta}{3}U},
\qquad
\tilde U = U + \frac{\delta^2}{12}\,\frac{|\nabla_\perp U|^2}{k},
$$

where $\Phi(\delta)$ is the march over one interval. Adjacent units merge their end
phases. The gradient term is the double commutator $[U,[\mathsf K_z,U]]$ for the
paraxial part of $\mathsf K_z$; in [6] the kinetic operator has the opposite sign to
$\mathsf K_z - k$, which fixes the sign here. Every weight is positive, so no factor
runs backwards through an absorber.

**Its order.** For a paraxial flow the composition is of fourth order. The routes'
$\mathsf K_z$ is not paraxial, and the part of the double commutator that the gradient
term does not cancel leaves an error of second order in $\delta$, smaller than that of
a plain symmetric splitting by about the square of the guided light's angle. So the
error falls steeply while the fourth-order term dominates and as $\delta^2$ after that.
Measured on the same grid as §4.2, as the effective propagation constants of the
lattice (with the windowed $\mathsf R$ integrated exactly between planes) minus those
of $\mathsf M^{1/2}$, in rad/m:

| Planes every | `LP01` | `LP02` | `LP03` | `LP04` | `LP05` | `LP06` | `LP07` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 62 µm ($z_p/10$) | 0.16 | 0.35 | 0.34 | 0.13 | −0.39 | 0.78 | −5.3 |
| 31 µm ($z_p/20$) | 0.004 | −0.020 | −0.087 | −0.19 | −0.34 | −0.58 | −1.07 |
| 15.5 µm | −0.001 | −0.009 | −0.022 | −0.034 | −0.039 | −0.032 | −0.098 |
| 31 µm, plain symmetric splitting | −5.3 | −16.1 | −26.9 | −37.8 | −48.7 | −59.5 | −68.7 |

At 31 µm the lattice changes the second difference of the spacings by about 0.05 rad/m
against −12.2. The figures include the model's own error (§4.2). `LP06` and `LP07`
reach the kink of the profile at the core's edge, where the gradient term jumps. At
600 nm and 2.1 µm the error at 31 µm reaches 1.5 rad/m, and 3.6 for the mode nearest
cut-off at 2.1 µm.

**Units, outputs and statistics.** The state is the field, to the accuracy above, only
at the boundary of a unit, between the two halves of the merged phase. At the middle
plane it is not: a Gaussian beam of 10 µm radius differs there from the continuous
model by 0.6 % of its norm at 31 µm and 2.2 % at 62 µm, even after half of the middle
phase, against 0.02 % and 0.08 % at a unit's boundary. Therefore:

- **The boundary phase is always applied as two multiplications:** the first half at
  the end of the step that lands on the boundary, the second at the start of the next
  step. It is never merged into one factor. The state the march commits at a unit
  boundary is then the field, whether or not anything reads it, so a read changes
  nothing in the run. This costs one pair of transverse transforms a unit more than a
  merged phase.
- Every saved plane and the end of the fibre is a unit boundary. The lattice is laid
  out between consecutive saved planes in units no longer than twice the local spacing,
  each of two equal intervals. Where the profile is constant along z the units between
  two saved planes are equal; units on either side of a saved plane, and units of a
  profile that varies, need not be.
- The session reads the committed state after an accepted step, as today. With a
  profile it does so only at unit boundaries: a snapshot is serviced, and a request to
  stop is accepted, at the next unit boundary and not at the next accepted step.
- A run that fails inside a unit cannot be checkpointed there. The file falls back to
  its latest running checkpoint, or the checkpoint it resumed from, or its last saved
  plane, as it does today for a low-storage step abandoned in flight. No record of a
  state that is not a field is written, and the checkpoint's format does not change.
- The periodic statistics, where a run asks for them, are evaluated at unit
  boundaries, every `period` units and not every `period` accepted steps. They read the
  committed state and cost nothing more.
- Planes observed inside a step (`interpolate_planes`) and planes saved at the march's
  own steps (`step_planes`) are refused with a profile.

Three more properties.

- **The linear model is a fixed map.** The lattice is set by the guide, the spacing and
  the saved planes, not by the controller, so the tolerance of a run does not change
  the guide it propagates in.
- **The phases commute with the responses to a good approximation.** A phase
  $e^{-iwU}$ with $U \propto \omega\,n_{\rm ref}(\omega)$ is, at each point, a delay plus
  the dispersion of a length $w\,(n/n_{\rm ref} - 1)$ of glass: for one plane at most
  0.4 µm of glass, a delay under 2 fs at the core's edge and a negligible chirp. A delay
  commutes with any time-invariant local response, so the responses add nothing to the
  double commutator. A first check, at one frequency with a Kerr term of 2000 rad/m on axis,
  tens of times the use case's, over two periods: the error against a lattice four
  times finer is $1.6\times10^{-4}$ of the field's norm at 31 µm, against
  $1.4\times10^{-4}$ with no Kerr term. At one frequency the delay plays no part, so
  this shows only that a nonlinear term does not disturb the composition; V7 tests the
  argument with a pulse.
- **The energy does not drift.** The eigenvalues of one unit lie on the unit circle to
  $10^{-14}$. For the 10 µm beam followed for ten periods the reported energy varies by
  $9\times10^{-9}$ at 31 µm and $2\times10^{-7}$ at 62 µm.

**What the measurements are.** A prototype outside the package, at one frequency at a
time: a dense matrix for each operator, the quasi-discrete Hankel transform of [7], a
hard wall at the outer radius with no collar, the remainder integrated exactly between
planes, the gradient by finite differences across the kink, and the option-B figures
of §6.1 from classical fourth-order Runge–Kutta at fixed steps. Phase 1 repeats them
inside solprop, across the band, with the routes' treatment of evanescent columns.

#### 4.5 Dispersion of the profile, and its storage

$U$ depends on frequency through $k$ and through the contrast. A profile is declared as
a shape and a contrast,

$$
\varepsilon(\mathbf r,\omega,z) = \varepsilon_{\rm ref}(\omega)\,\bigl[1 - 2\Delta(\omega, z)\, f(\mathbf r, z)\bigr],
\qquad 0 \le f \le 1,
$$

with $f = \min\bigl((r/a)^p, 1\bigr)$ for the power-law fibre. For a glass $\Delta$ is
constant in frequency in the first release. $U = k(\omega)\,[\sqrt{1 - 2\Delta f} - 1]$ is formed element by
element. Where $\Delta$ does not depend on frequency $U$ is a product
$k(\omega)\,u(\mathbf r)$, which the radial route uses (§6.2).

A profile reaches the kernels in one of two lowered forms, and in no other:

- *Power law.* The centre, the exponent, and at each plane two numbers, $a(z)$ and
  $\Delta(z)$. The kernel forms the shape and its gradient from the coordinates of the
  points.
- *A sum of products.* $\Delta f = \sum_j \Delta_j(z)\,f_j(\mathbf r)$ with a few
  terms: the shapes and their gradient vectors as arrays over the points, stored once,
  and the coefficients at each plane. The kernel forms the squared gradient of the
  sum, cross terms included. The contrast and the numerical aperture of such a profile
  are the largest values of $\Delta f$ over the points and the path; the limit on the
  contrast, the window, the aperture refusal and the default spacing use those. A
  callable of position and z that is not of this form is not admitted.

So what varies along z is a few numbers for each plane, carried in the plane's
schedule, and nothing is evaluated on the host during a run.

#### 4.6 Light outside the core

A mode below its cut-off, and whatever the launch puts outside the guide's aperture,
spreads into the cladding, where $U$ is constant and the medium is uniform. It reaches
the edge of the grid and must be removed there, as SEP 40 provides: room, the boundary
monitor, and a real-space collar where the light is fast. In a coated fibre that light
is stripped, and the model does the same. A fibre whose cladding guides is not
modelled.

#### 4.7 A profile that varies along z

Let the radius and the contrast follow a `ZProfile`. Each plane takes the profile at
its own position. Algorithm 4A was derived for a potential that changes along the
evolution axis, with exactly that rule and no further term [6]. The energy of §4.3 is
conserved at every z. The factor $e^{G}$ between the variable and the field now differs
between the two ends of the fibre, by under 1 % as before. What is neglected is the
light a changing index reflects.

The second review checked this on a dense model at one frequency: a radius taper from
26 µm to 18 µm over 2 mm, against a fourth-order Magnus reference. With each plane at
its own position the field's error is $1.0\times10^{-3}$, $4.1\times10^{-5}$ and
$6.1\times10^{-6}$ at planes every 62, 31 and 15.5 µm, the behaviour of the constant
profile; with every plane of a unit at the unit's centre it is ten times worse at
31 µm. The conserved form was constant to $10^{-8}$.

Four things follow for the design.

- The window of the remainder is fixed along the path, at the largest numerical
  aperture the profile reaches. The conserved form of §4.3 is a constant form only
  then.
- The remainder takes the profile at the centre of its interval. The check found that
  indistinguishable from following it through the interval.
- The lattice follows the profile: the spacing is a fraction of the local ray period,
  which shortens as the core narrows, and of the length over which the profile
  changes. Units are of unequal length (§4.4).
- The light a changing index reflects is bounded by the routes' adiabatic certificate
  ([energy and flux in a medium](../../../guide/free-space/flux.md)), applied to the local
  wavenumber $k + U$ at every point of the grid: $\Lambda$ is half the total variation
  of $\ln(k + U)$ along the path at a fixed point, and the bound takes the largest over
  the points and the active band. The axis and the profile's edge do not suffice. Under
  a radius taper at constant contrast the index is constant at both, and it changes at
  every point the core's edge sweeps past. The total variation counts a path that
  rises and falls in full, as the certificate does for a pressure path. It is enclosed
  at translation from the variation of the profile's own paths, at the points or by a
  bound over them. The bound is recorded, and a run beyond the certificate's budget is
  refused, as a pressure path is. For a monotone radius taper from $a_0$ to $a_1$ at
  constant contrast the largest is at $r = a_1$,
  $\Lambda = \tfrac14\ln\bigl[(1 - 2\Delta a_1^2/a_0^2)/(1 - 2\Delta)\bigr]$ for
  the parabola, and the reflected fraction is at most about $(\Delta/2)^2$,
  $2\times10^{-5}$ for the fibre of §2.

Nothing requires the taper to be slow in any other sense. A mode driven to its
cut-off, or light that a fast taper couples out of the bound modes, goes to the
cladding and the collar (§4.6). The grid must hold the wide end inside its outer radius
and resolve the narrow end's aperture, and the collar's design check, which today
exponentiates one generator, marches along the profile.

#### 4.8 A gas whose density varies: not in this SEP

A gas jet or a thermal lens is the same linear term with the relative density as its
shape, in the sum-of-products form of §4.5, and the responses scaled by the density at
each point. Two reviews of an earlier draft of this section found that it needs more
than that: an addition to the kernel contract for the density factor, a policy for
Raman lines that depend on the density, the reported electron density, a window with no
guide to set it, and a second form of the radial remainder. The author split it off.
The design notes are kept on #371, which stays open for it.

### 5. Proposed interface

```text
fibre = PowerLawProfile(contrast=0.0088, radius=26e-6)        # exponent=2.0, centre=(0, 0)
medium = SpatialMedium(silica, profile=fibre)
space = RadialGrid(52e-6, 200, collar_fraction=0.5)           # or FreeGrid(...), LineGrid(...)
run = prop_free(grid, space, medium, responses, SpatialPulse(pulse, 10e-6), settings=settings)

taper = PowerLawProfile(contrast=0.0088, radius=Linear(40e-6, 10e-6, 0.5))
```

- `SpatialMedium(..., profile=)`: a transverse profile, `None` by default. The medium's
  own index is the reference, the index on the axis of a fibre.
- `PowerLawProfile(contrast, radius, exponent=2.0, centre=(0.0, 0.0))`:
  $f = \min((\rho/a)^p, 1)$ with $\rho$ the distance from `centre`; `contrast` is
  $\Delta$, from 0 to 0.01; `exponent` is at least 2. `radius` and `contrast` may each
  be a `ZProfile`. On a `LineGrid` $\rho = |x - x_0|$ and the guide is a graded slab.
- `SeparableProfile(shapes, contrasts)`: $\Delta f = \sum_j \Delta_j(z) f_j(\mathbf r)$,
  each shape a continuous function of the points with its gradient vector, each
  contrast a number or a `ZProfile` (§4.5).
- `PowerLawProfile.from_provider(provider)` takes a `GradedIndexProvider` of the `LP`
  family, with its radius path if it has one, and checks that its exterior law is its
  axis law times $1 - 2\Delta$, which is the fibre this profile describes. A grid run
  and a modal run then declare one fibre or one taper, provided the medium is the
  provider's axis material; `mode_amplitudes` checks the two indices against each
  other over the band.
- `SimulationSettings(index_planes=)`: the spacing of the planes in m. The default is
  set from the profile (Q1). The run records the lattice.
- The launch is a `SpatialPulse`, as today: the beam just inside the fibre, with its
  `displacement` and `tilt` on a Cartesian grid. `propz=` carries it through the uniform
  medium before the fibre, as today.
- The default integrator of a run with a profile is `RungeKutta()` on every grid (Q3).
- `solprop.processing`: `mode_amplitudes(output, guide)` projects saved planes onto the
  modes of a `ModalGuide`, for a moving guide those at the plane's own position.

**Refused, by name:**

- a contrast above the limit, a shape that is not continuous, and a profile on
  `PlanarGrid`, on a gas (until #371 is taken up) or beside a pressure path;
- a grid that does not resolve the guide anywhere along it: the guide's numerical
  aperture beyond half of the grid's largest transverse wavenumber at the top of the
  active band (the one-half rule of the Cartesian page), or an outer radius inside the
  core;
- on a `RadialGrid`, a profile that is not round about the axis: a `centre` off the
  axis, or a `SeparableProfile` with a shape that depends on the azimuth, tested on
  rotated points as a screen's transmission is (`_symmetric_transmission` in
  `src/solprop/coupling/elements.py`). The order-zero Hankel representation holds a
  round field only (#205), and such a guide belongs on a `FreeGrid`;
- a profile whose variation along the path exceeds the adiabatic budget (§4.7);
- `Multistep()` with a profile;
- `interpolate_planes` and `step_planes` with a profile;
- a plane spacing above the bound of Q1, and a fixed schedule whose steps do not land on
  the planes.

A profile of zero contrast is admitted and gives the run without a profile.

### 6. Implementation strategies

#### 6.1 The linear step

**Option A (recommended): phase planes on a lattice, the remainder in the stages
(§4.4).** The marches are unchanged between planes. The new operations are a landing
rule and a multiplication in real space.

**Option B: the whole index term in the stages**, as the collar is. It needs no lattice
and no new operation. Measured with classical fourth-order Runge–Kutta at fixed steps in
the interaction picture of $\mathsf K_z$ at 1064 nm, on a model equivalent to (4) to
second order: the phase error of `LP07` is 1.8 rad/m at steps of 5 µm and 0.11 at
2.5 µm, where option A is at 1 rad/m with planes every 31 µm. The step falls further at
shorter wavelengths. Rejected as the main scheme; it is how the remainder is carried.

**Option C: a split flow inside the interaction picture.** The exponential of each
stage becomes a composition of diagonal factors and phase factors. Each stage position
then needs its own composition and its inverse, about six transverse transforms for
each, and the flows of different stage positions are those of slightly different
operators. Rejected.

**Option D: the eigenbasis of the guide on the grid.** Diagonalise $\mathsf M$ at each
frequency and keep the exact exponential. On the radial grid the eigenvectors are a
matrix of $n_r^2$ at each frequency, 17 GB for 200 points and the use case's active
band, and this is the general modal route with every mode. It has no Cartesian form.
Rejected.

**Option E: a polynomial (Chebyshev or Krylov) action of $e^{-ih\mathsf M^{1/2}}$.**
The number of applications of $\mathsf M$ grows with $h$ times the spread of $k_z$ over
the whole grid, tens for a step of 20 µm, each a pair of transforms. Rejected.

#### 6.2 By layer

- **Physics.** `PowerLawProfile` and `SeparableProfile` beside `SpatialMedium` in
  `src/solprop/spatial.py`: the shape, its gradient, and the profile's shortest ray
  period along the path.
- **Translation** (`translate/spatial.py`, `radial.py`, `free.py`, `assembly.py`).
  - The profile is lowered to one of the two forms of §4.5. What is constant along z
    goes beside `absorber_rate` in `transform.geometry`, which stays one record: the
    coordinates' parameters for a power law, or the shapes and their gradients for a
    sum of products. What varies goes in the plane schedule, a few numbers for each
    plane. The contrast over frequency and the window of $\mathsf R$ over the columns
    are vectors.
  - The lattice: the units between saved planes, the plane positions and their weights.
    The planes are a new kind of target in `StepTargets` and `landing`, and the same in
    the native march's policy. `dz_max` is capped at the interval.
  - Checks: the refusals of §5; a step limit for $\mathsf R$ of the form
    `_check_spatial_collar_stability` uses; the exponent budget extended to a complex
    $U$; the collar's design check (`translate/collar_check.py`) made with the profile,
    since it propagates the launch linearly.
- **The kernel contract.** Four additions, each with a release note and the frozen
  tables of `tests/backends/test_driver.py`, in the phase that makes it. Phase 1,
  because `numpy_ref` reads the same problem and request: the profile on the spatial
  geometry; an in-stage flag of the remainder's own, separate from the absorber's,
  which also drives the low-storage exchange; and the phase plane, an event of the
  march with its schedule in the run request. Phase 5: the numbers that vary from
  plane to plane. A problem without a profile is unchanged.
- **Backends.**
  - *The phase plane* is applied inside the march, where the state lives: inverse
    transverse transform of the state, multiplication by the phase, forward transform,
    then the masks as after a step. A middle plane, and the first half of a boundary
    phase, are applied at the end of the step that lands on them
    (`GeneralWorkspace::finish` on native); the second half of a boundary phase at the
    start of the next step (§4.4). A plane clears the stage kept for first-same-as-last,
    as a quiet collar does. A run is not returned to the host for a plane, and the
    march accepts a request to stop only at a unit boundary.
  - *The remainder, radial.* Where the contrast does not depend on frequency,
    $\mathsf R$ at each frequency is the windowed column factor times $k(\omega)$ times
    one matrix, $F\,\mathrm{diag}(u)\,B$, precomposed as `radial_absorber_matrix` is.
    It is one product on the bins in each stage. Where the profile varies along z the
    matrix is composed again for each interval, at the interval's centre, which is
    $n_r^3$ operations.
  - *The remainder, Cartesian.* The stage does not keep the field in real space (§3),
    so the remainder takes a pass of its own on the stage's input, as the collar does:
    an inverse transform, the multiplication by $-iU$, a forward transform, and the
    column factor. The alternative, one forward transform and a second scratch array of
    the state's size, is faster and costs the memory that limits these runs (Q4).
    `_nonlinear_free` returns early when a run has no response; the remainder is added
    to that test.
  - *The device's envelope Kerr path* loses its faster order beside the remainder, as
    it does beside a collar.
  - *First-same-as-last.* A plane changes the state, so the stage kept from the last
    step is not the first of the next, and it is recomputed. `numpy_ref` recomputes it
    on every step already, and native does so beside the split-step collar.
  - `numpy_ref` first, then the native CPU build, then the device builds (§11).
- **Driver.** The default integrator, the recorded lattice, the refusals of the plane
  options, and the rules of §4.4 for reads: snapshots and stops at unit boundaries, the
  fallback of a run that fails inside a unit, and the periodic statistics counted in
  units, with the check of the periodic subset and the docstring of `StatsSpec.period`
  changed to match. The boundary monitor is unchanged. The lattice's intervals are the schedule of `LowStorageRungeKutta()` when
  none is given, and a given one must match them.
- **Processing.** `mode_amplitudes`, on the quadrature rule of the guide.

#### 6.3 Structure for large CPU nodes and for GPUs

The author asked that the kernels be structured for large CPU nodes and above all for
GPUs from the start. The rules below bind every phase from the first, and the
performance phase measures them. SEP 0 leaves device qualification to a later pass by
default; this SEP brings the device builds of its own kernels into its phases, on the
author's instruction.

**Rules.**

1. **Nothing of the size of the state is stored for the profile on the Cartesian and
   line grids, and nothing grows with the number of planes but a few numbers each.**
   Those routes hold their operator as vectors today, and the profile is held the same
   way (§4.5). On the radial grid, where a copy of the state is a tenth of a gigabyte,
   the phases of the two kinds of plane and the remainder's matrix are stored when the
   profile is constant along z, and formed for each plane and each interval when it is
   not. The phases are stored for one unit length at a time. Units are equal between
   two saved planes (§4.4), so the length changes only at a saved plane, and the phases
   are formed again there: what is stored does not grow with the number of saved
   planes.
2. **The phase of a plane is formed inside its multiplication,** one sine and cosine
   for each element, vectorised on a CPU and in the kernel on a device. With numpy it
   costs about 25 ns an element on one thread, which for 128 × 128 points and the use
   case's bins is 17 s a plane against about 50 s for a step: it must be vectorised and
   threaded, and the performance phase measures it against stored phases where memory
   allows.
3. **Transverse work is done on the spectrum, not on the fine time grid.** The planes
   and the remainder act on the bins. The radial stage applies its real Hankel matrices
   on the rows of the fine time grid; applied on the bins they would act on two real
   columns for each bin, which at the use case's sizes is half the matrix work over all
   bins and 3.1 times less over the active bins alone (163 840 samples against
   2 × 40 961 and 2 × 26 137). Reordering the radial stage so would change every radial
   run at rounding level, with or without a profile. It is measured in the performance
   phase and, if it is worth having, made as a change of its own with its release note.
4. **The state stays on the device.** A plane, the remainder, the landing and the
   boundary read run where the state lives; only numbers cross, as SEP 44 established
   for the edge read. On a device the transverse transforms are one dense product
   (radial) or one batched transform over the bins (Cartesian), and the transforms in
   time are batched over chunks of points sized from a quarter of the device's free
   memory, as today. The remainder's pass uses the stage's transverse scratch and
   adds no array; the scratch-array form of Q4 would enter that inventory.
5. **The march is chosen by memory,** from the table below.
6. **An integrator of one evaluation a step** is a candidate on the radial grid: the
   interaction form of `Multistep()` with its history carried through the planes (Q3,
   V24).
7. **Threads follow the points.** On a CPU the transforms in time are independent over
   the points and the transverse transforms over the bins. The performance phase
   measures the scaling to the full width of a node and records where it stops, which
   the general route never did (#330).

**Operations.** Per source evaluation and per plane, with what the profile adds:

| Route | Today, per evaluation | The remainder adds, per evaluation | A plane adds |
|---|---|---|---|
| Radial | 2 passes of transforms in time over the $n_r$ rows; 2 real $n_r \times n_r$ products on the fine time rows | 1 product on the bins and a multiplication | 2 products on the bins and a multiplication by the stored phase |
| Cartesian, line | 2 transverse transforms over all bins; 2 passes of transforms in time over the points; 2 more transverse transforms with a collar | 2 transverse transforms and a multiplication (or 1 and a scratch array, Q4) | 2 transverse transforms and one sine and cosine an element |

A unit is two intervals and three phase multiplications: the middle plane and the two
halves of the boundary phase (§4.4). A step of `RungeKutta()` over one interval is then
seven evaluations and one and a half planes. On the radial grid the profile adds ten
products on the bins to fourteen on the fine time rows, each half the size (all 40 961
bins as two real columns against 163 840 samples), so at most 36 % more matrix work and
nothing in the transforms in time. On the Cartesian grid it takes the transverse
transforms of a step from 14 to 31, or to 24 with the scratch array.

A profile that varies along z adds, on the radial grid, the forming of each plane's
phase (a sine and cosine for each of $n_r$ × bins elements) and the composing of the
remainder's matrix for each interval ($n_r^3$); where the profile is constant one pair
of phases is stored, for the current unit length, and formed again where the length
changes at a saved plane (rule 1). On the Cartesian grid the phases are
formed for each plane in either case, and a varying profile adds only the kernel's
forming of the shape from the plane's two numbers.

**Memory.** One copy of the state, and what the marches hold on the native build
(fifteen copies for `RungeKutta()`; five for `LowStorageRungeKutta()` beside an
in-stage term with its half-step flow tabulated, four with it recomputed):

| Grid and time grid | One copy | `RungeKutta()` | `LowStorageRungeKutta()` |
|---|---:|---:|---:|
| Radial, 200 points, 40 961 bins | 0.13 GB | 2 GB | 0.7 GB |
| Cartesian 128 × 128, 6 145 bins | 1.6 GB | 24 GB | 6 to 8 GB |
| Cartesian 256 × 256, 6 145 bins | 6.4 GB | 97 GB | 26 to 32 GB |
| Cartesian 128 × 128, 40 961 bins | 10.7 GB | 161 GB | 43 to 54 GB |
| Cartesian 256 × 256, 40 961 bins | 43 GB | 644 GB | 172 to 215 GB |
| Cartesian 128 × 128, envelope grid, 27 648 to 32 768 bins | 7.2 to 8.6 GB | 109 to 129 GB | 29 to 43 GB |
| Cartesian 256 × 256, envelope grid, 27 648 to 32 768 bins | 29 to 34 GB | 435 to 515 GB | 116 to 172 GB |

These are the state alone, without the buffers of the chunks. The radial row takes the
Cartesian counts, which were not checked against the radial ledger, and leaves out the
stored phases of rule 1, three more copies. The envelope rows are for the 40 ps window
at limits of 600 nm to 2 µm and of 550 nm to 2 µm, from the grid's constructor without
the third harmonic (the third review's figures). Against the three recorded devices
(`docs/dev/benchmarking.md`), at the use case's time grid, a 40 ps window:

| Device | 128 × 128 | 256 × 256 |
|---|---|---|
| NVIDIA A40, 48 GB | neither march (the low-storage march is at its limit) | neither |
| NVIDIA H200, 141 GB | the low-storage march only | neither |
| AMD Instinct MI325X, 256 GB | either march | the low-storage march, if the chunk buffers leave room |

A window of 6 ps fits at 256 × 256 under either march on the two larger devices. On an
envelope grid of the 40 ps window the 141 GB device holds 128 × 128 under the
low-storage march with room to spare, and under `RungeKutta()` only if the chunk
buffers leave room; at 256 × 256 the low-storage march is at that device's limit. The
A40 holds no case at the 40 ps window on the field grid and serves parity (V14) and the
short-window benchmark. The lattice makes a fixed schedule natural for the low-storage
march: its steps are the intervals.

The recorded CPU rows stop at 36 threads. This SEP measures on two large CPU machines:
the recorded 2 × AMD EPYC 7763 cluster node at 64 cores and at its full width of 128,
and a rented AMD EPYC Zen 5 instance of 64 cores, the kind of machine the native step
times below were taken on. A state of tens of gigabytes on a node of two sockets raises
a question the small benchmarks do not. pnps advises one process for each NUMA domain
at this size ([its clusters page](https://github.com/LupoLab/pnps/blob/v0.2.1/docs/clusters.md)), which a single run cannot follow. The
performance phase therefore measures where the state's memory and the threads are
placed across the sockets, and where the scaling over the node stops.

**Reducing the Cartesian state** is a deliverable of the performance phase, because
memory decides which runs are possible. Its goal: 256 × 256 at the use case's time grid
under the low-storage march on one device of 141 GB. The candidates, in the order they
are examined:

1. *The active bins alone.* A third of the bins are outside the active band and are
   zero. A state and transverse transforms over the active bins are 0.64 of the size
   and of the transform work, with results unchanged. It changes the layout of every
   Cartesian run and is made as a change of its own if adopted.
2. *A mirror symmetry of the launch.* A beam offset or tilted along one axis is even in
   the other, and half the grid holds it; a centred beam needs a quarter. It needs a
   cosine transform, or a transform of the reflected array, which halves the state and
   not the scratch. The noise then holds the even part only, which must be said of any
   result.
3. *The window.* The time window follows the walk-off over the fibre's length, 24 ps
   per metre here, so a run of 10 or 20 cm needs a fraction of 40 ps.
4. *An envelope grid.* A choice of the run and not a change to the code (§2). It
   removes the oversampling of the transforms in time, the
   larger part of a step, and it holds fewer bins: for the use case's band and window
   between 0.67 and 0.80 of the field grid's, by the two grids' own constructors. That
   saving overlaps the first candidate's and does not multiply with it.
5. *Single precision* would halve the state and, where a step is bound by transforms
   as it is here, shorten it. solprop computes in binary64 only (ADR-077), and this SEP
   does not reopen that. The phase records the time of the transverse and temporal
   transforms in both precisions at the benchmark's sizes on each device and on the
   node, so that the question can be judged on this workload, which SEP 36 did not
   measure.

The first two together are 0.32 of the state: 14 GB a copy at 256 × 256 and the full
time grid. Under the low-storage march that is 55 to 69 GB with a cosine transform, and
69 to 82 GB with a transform of the reflected array, whose scratch is not halved. The
goal is met either way.

**Transform times** measured with numpy and scipy on an Apple M5 Max, six threads, for
orientation only (they are not solprop runs): a dense 200 × 200 product on 26 137
complex bins, 36 ms; real transforms of 163 840 samples at 200 points, 27 ms; a
two-dimensional transform of 128 × 128 over all 40 961 bins, about 1.1 s; real
transforms of 163 840 samples at 16 384 points, 2.3 s. A step on the Cartesian grid at
128 × 128 is then about 48 s without a profile and about 66 s with one before the
phases are formed (59 s with the scratch array). A metre at planes every 31 µm is
32 000 steps: that run is for a GPU or a large node, and for shorter windows first. The
radial run is two orders of magnitude smaller.

**Step times of the native build on the Cartesian route** exist at a large state for a
run without a profile. pnps drives this route on an envelope grid with a Kerr response
and publishes them for `LowStorageRungeKutta(scheme="rk4ip")`, four evaluations a step
([its performance page](https://github.com/LupoLab/pnps/blob/v0.2.1/docs/performance.md)). At 768 × 768 × 600, a state of 3.5 × 10⁸ elements and
5.7 GB a copy: 227 ms a step on an NVIDIA H200, 1.64 s on 64 cores of an AMD EPYC Zen 5
and 10.5 s on 16 cores of an AMD EPYC 7513. At 384 × 384 × 600: 51.6 ms, 0.38 s, and
1.07 s on an Apple M5 Max at 18 threads. That is 0.64 ns an element a step on the
device and 4.6 ns on the 64 cores. Its low-storage march held 4.1 copies of the state
and its replayed `dopri5` about fifteen, the counts of §3, and a Raman response added
about 40 % to a step on a CPU.

At the same cost an element, a low-storage step at 128 × 128 on an envelope grid of
32 768 bins (5.4 × 10⁸ elements) is about 0.35 s on that device without a profile, and a
metre of 32 000 intervals about three hours. The numpy times above put the same four
evaluations on the field grid at 27 s. The numpy times are therefore no guide to a
device; they are kept for the ratios of the targets below, which are CPU ratios. The
extrapolation is by element count from another shape and is not a measurement, and it
is for an envelope grid: the field grid's real transforms of 163 840 samples at each
point cost more an element, by a factor not measured. The performance phase replaces
both with measurements.

**On an envelope grid the profile is a larger share of a step.** The transforms in time
are of the bins' own length there and no longer the larger part, and the profile adds
only transverse transforms. By the count above, an interval of the low-storage march is
8 transverse transforms and 8 passes in time without a profile and 19 and 8 with one:
1.7 times if the two kinds cost alike, and 1.4 with the scratch array of Q4 (15 and 8).
It is more beside the device's rank-3 path, which takes the plane's transforms and the
time's at once and loses its faster order beside the remainder (§6.2).

**Benchmarks and targets.** Seven cases are registered in a named set, `sep57`, of
`benchmarks/registry.py`, each a window of ten intervals on a fixed schedule:
`index_radial` (200 points, the use case's time grid), `index_cartesian_128`
(128 × 128, 6 145 bins) and `index_cartesian_128_envelope` (the same grid, window and
limits on an envelope grid, with a Kerr response alone so that a device takes its
rank-3 path), each beside the same run with no profile; and the taper case below. They
are measured on the recorded hardware of `docs/dev/benchmarking.md`, at one thread and
at the production width, on its three devices, and on the two large CPU machines named
above, for which new hardware files are added.

- Radial: the profile costs at most 1.4 times the wall time per step of the run without
  it. The bound is the operation count above (1.36 in matrix work, less overall) with a
  margin for the multiplications.
- Cartesian: at most 1.5 times, with the remainder in its own pass. The bound is the
  count above at the orientation times (66 s against 48 s, 1.39) with a margin for
  forming the phases. The scratch-array form is measured beside it.
- Cartesian on an envelope grid: recorded on every machine and device without a
  target. Its ratio is expected above the field grid's, about 1.7 by the count above,
  and it is the case on which Q4's scratch array and the loss of the rank-3 order bear
  most.
- A taper case, `index_radial_taper`, is recorded beside `index_radial`, without a
  target.
- A profile adds no copy of the state on the Cartesian grid in the form with its own
  pass, and one in the form with the scratch array.
- The two targets above are for the CPU build, from whose transform times they are
  derived. On a device the same two ratios are recorded without a target, because
  transforms and sines and cosines cost differently there.
- The device build agrees with the CPU build on both cases within budget rows added to
  the parity ladder for the plane and the remainder (V14).
- Recorded, without a target: wall time per step and peak memory of the six cases on
  each machine and device; the speed-up from one thread to the production width and to
  the full width of the largest node, with the share of a step that is batched over
  points and over bins; and the largest Cartesian grid each device holds at each of the
  two time grids.

#### 6.4 Cost in code and dependencies

**Estimates, to compare at Final.** About 750 lines of source in Python and 950 in
native code, 1700 of tests and 450 of documentation, of which the taper is about a
tenth. The estimate is rough: no phase has been prototyped inside
the package.

**Dependencies.** None.

### 7. Verification and validation

| | Check | Quantity | What sets the tolerance |
|---|---|---|---|
| V1 | No profile | A run with zero contrast against the run without a profile, ten steps on the same schedule, each backend | Bit identity: the same code path |
| V2 | Constant offset | A profile with $f \equiv 1$ against a run in the uniform medium of index $n_{\rm ref}\sqrt{1 - 2\Delta}$: the phase of each column after ten intervals | The planes commute with $\mathsf K_z$ here, so the difference is the model's, a closed form column by column: $\mathsf A U$ of §4.3 against $\sqrt{\mathsf K_z^2 + V} - \mathsf K_z$, with $\mathsf A = 1$ outside the window |
| V3 | Mode spectrum | The phase rate of each bound radial mode of the fibre of §2, launched as its own profile, over ten intervals, at 600 nm, 1064 nm and 2.1 µm, on a field grid and on an envelope grid | Equation (2) for the modes that do not reach the cladding; for all, the eigenvalues of $\mathsf M^{1/2}$ formed densely in the test at one frequency; the errors of §4.2 and §4.4 as phase 1 measures them |
| V4 | The lattice against its spacing | V3's error at four spacings, each half the last; and the composition alone on a paraxial flow | On the paraxial flow, a factor 16 for each halving. On the routes' flow, the measured table, tending to a factor 4; the second difference of the spacings within 0.1 rad/m of its true value at the default spacing |
| V5 | Self-imaging | The on-axis intensity of a Gaussian beam over ten periods, linear | The same beam propagated by the dense exponential of $\mathsf M^{1/2}$ formed in the test at one frequency, which includes the cladding and the light that is not guided; the lattice error of V3 |
| V6 | Energy, linear | The `energy` statistic at unit boundaries over ten units, for the 10 µm beam and for a beam narrow enough to put a per cent of its power outside the window | No drift; a variation within the measured bound for the first, and within the power outside the window for the second (§4.3) |
| V7 | Energy and order, Kerr | The same with a Kerr response, absorbers off, on a field grid and on an envelope grid; and the field of a pulse after two periods at three spacings against a fourth, finer one, with a Kerr term strong enough to change the result. This is the test of §4.4's statement that the phases commute with the responses: at one frequency they do so trivially | The integration error at the run's `rtol`, as on the route without a profile; the linear case's error at each spacing, within a factor two (§4.4) |
| V8 | Radial against Cartesian against line | A centred beam in the same fibre on `RadialGrid` and `FreeGrid`, linear and with Kerr, ten intervals; the graded slab on `LineGrid` against the one-dimensional form of (2), $\beta_g = k\sqrt{1 - \epsilon(g + \tfrac12)}$ with $g$ the mode index from zero | The two grids' own transverse resolution errors, measured by refining each |
| V9 | Against the modal route | The fibre of §2 on the radial grid and a field grid against `GradedIndexProvider` with seven `LP0m` channels: the propagation constants, and the on-axis intensity over ten periods with Kerr at low power | The provider's discretisation error, which falls as the square of the element count and is the larger term (#980); the lattice error |
| V10 | Remainder window | V3 with the window at one, two and four times the numerical aperture | Reported; the default is the smallest that leaves V3 unchanged at its tolerance |
| V11 | Cut-off | A beam launched at a wavelength where part of it is beyond cut-off: the energy left after the radiated light has reached the collar, against the launch's share in the bound modes from `mode_amplitudes`; the monitor's verdict | SEP 40's return budget; the projection's error (V15) |
| V12 | Offset and tilt | A beam launched off axis on the Cartesian grid, linear: the centroid's oscillation over ten periods | The ray period of the parabola, $2z_p$; the lattice error |
| V13 | Refusals | Each refusal of §5, in the phase that introduces it | Fires; does not fire one step inside the limit |
| V14 | Parity | `numpy_ref` against native, and the CPU build against a device, on a fixed schedule over ten intervals, each transverse grid and both time grids, with Kerr and Raman, and on a device the envelope run with Kerr alone, which takes the rank-3 path; the same for a taper | New budget rows for the plane and the remainder beside the routes' rows in `tests/backends/free_rows.py` and the parity ladder, each derived from the operation's rounding as the existing rows are |
| V15 | Mode projection | `mode_amplitudes` of a launched single mode | One in its own channel to the quadrature and discretisation error, measured |
| V16 | Saved planes, snapshots, statistics and resume | On a fixed schedule: a run saved at several planes against one laid out on the same lattice and saved only at its end; a run with periodic statistics and snapshots against the same run without; a run asked to stop inside a unit and resumed, and one resumed from a snapshot, each against the run not interrupted; a run that fails inside a unit | Bit identity at the common planes and at the end: the lattice and the phases applied are the same. The failed run falls back as §4.4 says. With the adaptive march a resume resets the controller's memory, as today, and the comparison is to the run's tolerance |
| V17 | Collar and noise | The collar's design check with a profile, for a launch the guide holds and for one it does not; input noise with a profile against the same draw without | The check passes and refuses as SEP 40 sets out; the draw is the same, bin for bin |
| V18 | The red edge and loss | V3 at 2.1 µm on a grid where half the columns are evanescent; ten intervals in a medium with a complex index | The same tolerance as V3; the amplitude against the closed form of the absorption across the profile, and the exponent budget not exceeded |
| V19 | Taper, slow | A linear taper long enough to be adiabatic, with `LP01` launched: its share at the end from `mode_amplitudes`, the beam's radius against $\sqrt{a(z)}$, the energy; the recorded reflection bound of this taper, whose contrast is constant | One, less the measured lattice error; equation (2)'s mode size; conserved as V6; the closed form of §4.7, which is not zero |
| V20 | Taper against the modal route | The manual's graded-index taper (25 µm to 22.5 µm over 1 mm, two `LP` channels, $\Delta = 0.005$) on the radial grid against the moving modal route run at 192 elements or more and a wider matching radius than the manual's example: the channel amplitudes at the end, projected at the exit's geometry | The modal route's path tolerance, and the provider's discretisation error from the scaling of #980; the converted amplitude is about a per cent, so the tolerance is on it and not on the total |
| V21 | Taper to cut-off | A taper that drives a launched mode beyond cut-off: the energy the collar removes | The mode's energy, within the return budget |
| V22 | Performance | The targets and the record of §6.3 | As stated there |
| V23 | Published physics | The first sidebands of the geometric parametric instability of the fibre of §2, on the radial grid, against 125 THz from (2) and the dispersion, and the 123.5 THz measured in [1] | Reported in the worked example; the formula keeps only $\beta_2$ |
| V24 | `Multistep` through the planes | If phase 6 takes up Q3's candidate: `Multistep(formulation="interaction")` on the radial grid with a Kerr and a Raman response against `RungeKutta()`, the field after ten units, at three tolerances | The difference between the two integrators on the same run without a profile, at each tolerance |

No test or timing runs a full-length propagation. V23's comparison at the experiment's
power is a user's run; the gallery example is a short case sized to the gallery's
budget.

**A finding that V9 must allow for.** The prototype compared the eigenvalues of
$\mathsf M^{1/2}$ with `GradedIndexProvider` (`LP`, order zero, `extent=3.0`) at
1064 nm. The provider's propagation constants are low by an amount that grows as the
square of the mode order and falls as the square of the element count: −1.5, −13.8,
−44.4 and −93.4 rad/m for `LP01` to `LP04` at 64 elements, −0.7 to −41.6 at 96, and
−0.2 to −10.4 at 192. At 64 elements the second difference of its spacings is about
−30.6 rad/m against −12.2. The reference for those four modes is equation (2), which
does not depend on the prototype. This is a property of the modal route's linear
elements and not of this proposal; it is issue #980.

### 8. Documentation

- `docs/guide/free-space/model.md`: the profile, the model and its neglects, the
  lattice, what is conserved.
- A new page, `docs/guide/free-space/guides.md`: sizing the grid and the lattice for a
  fibre and for a taper, the launch, light outside the core, saved planes, the march
  and the memory, the cost on a CPU node and a GPU, and when to prefer the modal route.
- `docs/guide/setup/spatial-decompositions.md`: a section and figure for a guide on a
  grid, and the entry in the list of choices.
- `docs/guide/numerics/choosing-a-stepper.md`: the row of the defaults table.
- `docs/dev/kernel-contract.md`: the profile factors, the remainder's flag and the
  phase plane.
- `docs/guide/performance/resources.md` and `docs/dev/benchmarks.md`: the benchmarks
  and the performance phase's record.
- Three worked examples: self-imaging and the sidebands of the fibre of §2 on the
  radial grid; an offset launch on the Cartesian grid; a taper.

### 9. Compatibility and impact

- **Default.** A medium without a profile is unchanged, bit for bit.
- **Kernel contract.** Four additions (§6.2), each with a release note.
- **Statistics, snapshots and stops.** With a profile the periodic statistics are
  counted in units and not in accepted steps, and a snapshot or a stop waits for the
  next unit boundary (§4.4).
- **Defaults table.** A run with a profile defaults to `RungeKutta()` on the radial grid,
  where a run without one defaults to `Multistep()`. The profile is a property of the
  guide and not a response a run switches on; the manual's rule about defaults is
  restated to say so (Q3).
- **Identity and resume.** The profile, the spacing and the lattice are recorded, at
  their defaults too. A resume starts at a checkpoint or a saved plane, each a unit
  boundary.
- **Output schema.** Unchanged.
- **Existing validated results.** Unchanged.
- **Luna.jl.** It has no such route; nothing to record.

### 10. Alternatives considered

- **The other linear steps** are options B to E of §6.1.
- **The first-order model of #371,** equation (3). It keeps the true susceptibility and
  needs nothing else. Its mode spacing is wrong at second order, by more than a third
  of the physical non-uniformity for this fibre (§4.2). Rejected in favour of (4),
  which costs nothing more.
- **A plain symmetric splitting** (Strang). Its error is close to a uniform rescaling of
  the mode spacing, 0.1 % at 31 µm, which is the error of a slightly different fibre
  and would be acceptable alone. It is rejected because the gradient term costs one
  array and no transform and lowers the error 50 to 1000 times at that spacing, which
  makes the comparison with the modal route (V9) meaningful.
- **Carrying the rest of the double commutator** in the stages, to recover fourth order
  on the routes' flow. It is an operator and not a multiplication, and what it would
  remove is already below the model's own error at the default spacing. Not proposed.
- **One corrected phase per interval** (the Takahashi–Imada form [8]): the same
  gradient term with one kind of plane. Measured, it is as accurate in the spectrum as
  algorithm 4A at the same spacing, but the field then differs from the true field by a
  fixed transformation of order $\delta^2$ at every plane, where algorithm 4A's does so
  only at middle planes. Kept as the alternative of Q1.
- **Split-step beam methods for graded-index fibres** go back to [3]; they split a
  paraxial envelope equation. Carrier-resolved one-way solvers for structured media
  split a transversely varying index between a homogeneous spectral operator and a
  residual in real space, as #371 notes of one such code; [9] is the published account
  of that family, which the drafting agent has not read. This proposal splits the
  routes' exact $\mathsf K_z$ in the same way, with the local wavenumber, the obliquity
  term and the gradient-corrected composition.
- **The general modal route with more channels.** It is exact in each channel's
  dispersion and carries the vector field, and it is the reference of V9. Its record
  grows with channels × nodes × frequencies (§2).
- **An azimuthal expansion on the radial grid.** Analysed and not built, for the
  reasons the manual gives (#205).
- **The gas in this proposal.** It was drafted here as a late phase and split off on
  the author's decision (§4.8).

### 11. Phases

1. **The linear model in `numpy_ref`,** on the radial and line grids. The profile, its
   lowered forms, the lattice and the landing, the phase plane, the remainder, saved
   planes on the lattice, their refusals; the first three additions to the contract
   with the frozen tables.
   Verifies V1 to V6, V10, V13 and V18. Decides Q1 and Q2.
2. **Runs in `numpy_ref`.** The responses with a profile, the collar's design check, the
   noise, snapshots, stops and periodic statistics on the lattice, the
   default integrator, the low-storage march, the Cartesian grid. Verifies V7, V8, V12,
   V13, V16 and V17 in `numpy_ref`.
3. **Native CPU.** The phase plane as an event of the march, the remainder with its own
   flag in the separable stage path and the radial one, under the rules of §6.3; the
   contract page and the frozen tables. Verifies V14 on the CPU build, and V1, V3, V7
   and V16 on native.
4. **The modal reference.** `mode_amplitudes`; the comparison with the general route.
   Verifies V9, V11 and V15.
5. **A profile that varies along z,** on both backends: the numbers of each plane in
   the schedule, the reflection bound, the marching collar check. Verifies V19 to V21,
   V13, and V14 for a taper on the CPU build.
6. **Performance: CPU nodes and devices.** The benchmark set, the profile of each case,
   the candidates of §6.3 measured as A/B comparisons by the rules of
   `docs/dev/benchmarking.md`, the device builds of the new kernels, the reduction of
   the Cartesian state, and the `Multistep` candidate of Q3. Verifies V22, V24, and V14
   on a device. Decides Q4 to Q6.
7. **Documentation.** The pages of §8 and the worked examples. Records V23.

### 12. Open questions

- **Q1 (phase 1).** The lattice: algorithm 4A as proposed or one corrected phase per
  interval; the default spacing as a fraction of the profile's shortest ray period
  ($z_p/20$ is proposed for the parabola) and of the length over which the profile
  changes; the largest spacing admitted.
- **Q2 (phase 1).** The window of the remainder: its edge as a multiple of the guide's
  numerical aperture (two is proposed) and its roll-off.
- Q3, `Multistep()` with a profile, was decided by the author on 2026-12-08 as
  proposed: it is refused in the first release and `RungeKutta()` is the default of a
  profile run on every grid. A plane is a jump in the state, and the Adams step
  extrapolates a history of source samples across it. In the interaction formulation,
  `Multistep(formulation="interaction")`, accepting a step re-anchors the history by
  the step's propagator; a plane is one more forward factor there, so carrying each
  kept sample through the plane is the model's own transport, at a pair of transverse
  transforms a sample. In the default exponential formulation the samples are kept at
  their own positions, and bringing one across a plane needs the plane conjugated by
  the flow, with an inverse flow that solprop avoids; that form is not proposed. On
  the radial grid, where memory does not bind and an evaluation is the cost, the
  interaction form could cut the evaluations of a step from seven to one, within that
  formulation's own step limit. It is a candidate of phase 6 (§6.3), admitted on the
  radial grid only if V24 holds, and refused otherwise.
- **Q4 (phase 6).** The Cartesian remainder: its own pass, as proposed, or one forward
  transform and a scratch array of the state's size.
- **Q5 (phase 6).** Which of the reductions of the Cartesian state (§6.3) are adopted,
  and whether the goal stated there is met.
- **Q6 (phase 6).** The phases of a plane on the Cartesian grid: formed in the
  multiplication, as proposed, or stored where memory allows.
- Q7, the large CPU node, was answered by the author on 2026-12-08: nodes of 64 and 128
  cores are available, on the cluster and rented. §6.3 names the recorded 2 × AMD EPYC
  7763 node at 64 and 128 cores and, since the author's review, a rented AMD EPYC Zen 5
  instance of 64 cores beside it; the memory of each is recorded with the measurement.
- Q8, whether the gas stays in this SEP, was decided by the author on 2026-12-08: it is
  split off (§4.8).

### 13. References

1. K. Krupa, A. Tonello, A. Barthélémy, V. Couderc, B. M. Shalaby, A. Bendahmane,
   G. Millot and S. Wabnitz, "Observation of geometric parametric instability induced by
   the periodic spatial self-imaging of multimode waves," *Phys. Rev. Lett.* **116**,
   183901 (2016). doi:10.1103/PhysRevLett.116.183901
2. K. Krupa, A. Tonello, B. M. Shalaby, M. Fabert, A. Barthélémy, G. Millot, S. Wabnitz
   and V. Couderc, "Spatial beam self-cleaning in multimode fibres," *Nat. Photonics*
   **11**, 237 (2017). doi:10.1038/nphoton.2017.32
3. M. D. Feit and J. A. Fleck, "Light propagation in graded-index optical fibers,"
   *Appl. Opt.* **17**, 3990 (1978). doi:10.1364/AO.17.003990
4. M. Kolesik and J. V. Moloney, "Nonlinear optical pulse propagation simulation: from
   Maxwell's to unidirectional equations," *Phys. Rev. E* **70**, 036604 (2004).
   doi:10.1103/PhysRevE.70.036604
5. S. A. Chin, "Symplectic integrators from composite operator factorizations,"
   *Phys. Lett. A* **226**, 344 (1997). doi:10.1016/S0375-9601(97)00003-0
6. S. A. Chin and C. R. Chen, "Gradient symplectic algorithms for solving the
   Schrödinger equation with time-dependent potentials," *J. Chem. Phys.* **117**, 1409
   (2002). doi:10.1063/1.1485725
7. M. Guizar-Sicairos and J. C. Gutiérrez-Vega, "Computation of quasi-discrete Hankel
   transforms of integer order for propagating optical wave fields," *J. Opt. Soc. Am.
   A* **21**, 53 (2004). doi:10.1364/JOSAA.21.000053
8. M. Takahashi and M. Imada, "Monte Carlo calculation of quantum systems. II. Higher
   order correction," *J. Phys. Soc. Jpn.* **53**, 3765 (1984).
   doi:10.1143/JPSJ.53.3765
9. J. Andreasen and M. Kolesik, "Nonlinear propagation of light in structured media:
   generalized unidirectional pulse propagation equations," *Phys. Rev. E* **86**,
   036706 (2012). doi:10.1103/PhysRevE.86.036706

## Part II — Implementation record

### Phase 1 — The linear model in `numpy_ref`

- **Scope:** phase 1 of §11, 2026-12-09. Implemented by Opus 5.5 (AI) for John Travers
  on `feature/sep-0057-transverse-index-structure`, commits 156d74a0, 160bd222,
  1125568b, f4520de1, 58613d9e and 8e1e0de8, and the commit that adds this report.
- **Delivered:**
  - Physics: `src/solprop/transverse_profile.py` (new): `PowerLawProfile`,
    `SeparableProfile`, `ProfileShape`, `MAX_CONTRAST`, `ray_period_bound`;
    `SpatialMedium(..., profile=)` in `src/solprop/spatial.py`, refused beside a gas.
  - Stepper: `src/solprop/stepper/lattice.py` (new): `PlaneLattice`, `PlaneKind`,
    `layout_lattice`; `LandingTarget.PHASE_PLANE` and `landing(..., plane=)`;
    `FixedSchedule.knots` and `FixedSchedule.from_edges`; `StepperSettings.lattice`
    and its refusals (`src/solprop/stepper/settings.py`).
  - Translation: `src/solprop/translate/index_profile.py` (new): `IndexProfile`,
    `lower_profile` and its refusals, `local_shape`, `gradient_term`, `obliquity`,
    `profile_lattice`, `default_plane_spacing`, `largest_plane_spacing`,
    `remainder_rate_bound`, `check_remainder_step`; `SpatialGeometry.profile`;
    `RunRequest.lattice`; `assemble(..., index_planes=)`, which lowers the profile onto
    the radial and free transforms, lays out the lattice, caps `dz_max` at its
    interval and gives `LowStorageRungeKutta()` the lattice as its schedule.
  - Driver: `SimulationSettings.index_planes`; the `"radial guide"` and
    `"free guide"` rows of `ROUTE_DEFAULTS`; the run's spatial record carries
    `index_profile` and `index_lattice`, so a resume with another profile or spacing is
    refused.
  - `numpy_ref`: `backends/numpy_ref/planes.py` (new, `IndexPlanes`: the phase plane
    and the remainder), `backends/numpy_ref/marches/lattice.py` (new, `LatticeCursor`),
    the Runge–Kutta and low-storage marches, `NumpyWorkspace.phase_plane`, the stage
    source's remainder, and the session's unit-boundary gate on halts, snapshots and
    periodic rows. solprop-native refuses a profile by name
    (`native/src/solprop_native/backend.py`).
  - Tests: `tests/oracles/graded_grid.py` (new: the dense one-frequency witness),
    `tests/test_graded_grid_oracle.py`, `tests/test_transverse_profile.py`,
    `tests/stepper/test_lattice.py`, `tests/translate/test_index_profile.py`,
    `tests/index_profile_cases.py`, `tests/backends/test_index_profile_runs.py`; the
    frozen `RUN_REQUEST_FIELDS` of `tests/backends/test_driver.py`; the defaults table
    test; the low-storage settings test.
  - Pages: `docs/dev/kernel-contract.md` (`lattice`, `SpatialGeometry.profile`),
    `docs/dev/architecture.md`, `docs/api/index.md`. Release notes
    `changelog.d/sep57-index-profile.added.md` and
    `changelog.d/sep57-run-request-lattice.breaking.md`.
- **Deviations from the proposal:**
  - *The window is per bin.* §6.2 calls the window "a vector over the columns". It is
    `W(c, ω) = w(k_⊥ / (s Re k(ω)))`, formed from two numbers (the multiple `s` and the
    roll-off). A window fixed in `k_⊥` at twice the aperture at the top of the use
    case's band reaches about `0.9 k` at its bottom, where `R` is no longer small. This
    is the window of §4.3 and of the prototype (in `k_r²/k²`); only §6.2's wording
    differed.
  - *The radial transform to real space is the inverse of the projection,* not the
    synthesis, for both the planes and the remainder. The quasi-discrete Hankel pair
    is only approximately self-inverse (`solprop.hankel.QDHT`), and a metre is tens of
    thousands of planes. With `F⁻¹ = inv(projection)`, formed once, a constant phase is
    exactly a constant and a plane's eigenvalues are its phases.
  - *V1* compares the lowered problems (no profile, no lattice) and the two
    `numpy_ref` runs exactly: the same code path by construction, a structural
    comparison. Native's V1 is phase 3's, to the class R bound (as SEP 55 found).
  - *`LowStorageRungeKutta()` without a schedule* is refused when a route adopts the
    settings, not when `SimulationSettings` is built, so that a profile run can take
    its lattice's intervals. The same refusal, rule and message as before for every
    other route; recorded in the release note.
  - *Snapshots, halts and periodic statistics* are gated to unit boundaries in
    `numpy_ref` already, rather than refused until phase 2; V16 (phase 2) tests them.
  - *The profile classes are in a new module*, `solprop.transverse_profile`, beside
    `SpatialMedium`: `spatial.py` is at 3 900 of its 4 000-line cap.
  - *Planar grids.* `Simulation.from_planar` takes no medium, so a profile cannot reach
    a `PlanarGrid` through the interface; translation refuses it defensively.
  - *A profile with no gradient* (a constant offset) has no ray period; its planes
    commute with the flow and the lattice takes one unit between saved planes.
- **Decisions:**
  - **Q1.** Algorithm 4A as proposed. The default interval is a fortieth of the
    guide's shortest ray period, `z_p / 20` for the parabola (30.8 µm for the fibre of
    §2), and the largest admitted is a twentieth (`z_p / 10`), refused beyond. The
    shortest ray period of the power law is `4 a I_p / sqrt(2Δ)` with
    `I_p = sqrt(π) Γ(1 + 1/p) / Γ(1/2 + 1/p)` (the ray at the core's edge, derived for
    this phase); a separable profile's is bounded by the secant
    `max |∇(Δf)| / d` from its axis on the grid's points, exact for a parabola and
    conservative for a steeper core, and unaffected by the kink at a core's edge.
    Measured inside solprop (below).
  - **Q2.** The window's edge at twice the aperture, `sqrt(2Δ)`, with a squared-cosine
    roll-off over the last 0.3 of the squared edge, as proposed. Measured (below):
    four times changes nothing at V3's tolerance, once moves `LP05`–`LP07` by up to
    1.8 rad/m.
  - The lattice is laid out between consecutive saved planes in the fewest equal units
    whose interval is at most the spacing; plane `m` of a segment is `z_s + m δ_s`, and
    its last plane is the saved plane itself, copied. A schedule of the lattice keeps
    those positions (`FixedSchedule.from_edges`).
  - The boundary phase is two multiplications: the `OPEN` phase of a unit at the start
    of the step that begins it, inside the commit, and its `CLOSE` phase at the end of
    the step that lands on its end. A plane is recognised by its position within the
    landing rule's own tolerance (a step capped a few ulps short of a plane has reached
    it), never by a search.
  - The remainder's rate is bounded at the window's edge, `q k|u| / (sqrt(1-q)
    (sqrt(1-q)+1))` with `q = (2A)²`, and a step with `h max|R| > 1` is refused, well
    inside the imaginary stability interval of RK4 (2.8) and DOPRI5 (3.3); the
    collar's real-axis check does not cover a phase rate.
  - A profile of zero contrast lowers to no profile at all, before the defaults, the
    lattice and the refusals; it is not a "guide" route.
- **Verification** (Apple M5 Max, `numpy_ref`; ruff, basedpyright and the modules
  named above; the fibre of §2 in a medium of constant index 1.45 on a 200-point
  radial grid of outer radius `3a`; a launch puts one bound mode of the witness's
  dense `M` on each frequency bin):
  - V3: the run carries each launch as the witness's dense 4A units do, to 2e-5 rad/m,
    at 600 nm, 1064 nm and 2.1 µm, on an envelope grid and at 1064 nm on a field grid;
    at 2.1 µm nearly half the columns are evanescent, and the witness models the
    routes' capped decay (`EVANESCENT_RATE`). Equation (2) holds for `LP01`–`LP04` to
    0.25 rad/m (the lattice's error at 31 µm).
  - V4 and Q1, the run against `M^{1/2}`, rad/m, `LP01` onwards, over `0.8 z_p`:

    | | spacing | | | | | | | |
    |---|---|---:|---:|---:|---:|---:|---:|---:|
    | 600 nm | `z_p/10` | 0.17 | 0.43 | 0.59 | 0.63 | 0.57 | | |
    | | `z_p/20` | 0.007 | 0.003 | −0.027 | −0.082 | −0.158 | | |
    | | `z_p/40` | 0.000 | −0.005 | −0.014 | −0.026 | −0.039 | | |
    | 1064 nm | `z_p/10` | 0.155 | 0.333 | 0.318 | 0.101 | −0.27 | −0.57 | 0.77 |
    | | `z_p/20` | 0.003 | −0.021 | −0.087 | −0.193 | −0.322 | −0.417 | −0.007 |
    | | `z_p/40` | −0.001 | −0.009 | −0.022 | −0.033 | −0.038 | −0.019 | 0.134 |
    | | `z_p/80` | 0.000 | 0.000 | 0.005 | 0.021 | 0.052 | 0.107 | 0.219 |
    | 2.1 µm | `z_p/10` | 0.123 | 0.116 | 0.150 | 2.50 | | | |
    | | `z_p/20` | −0.004 | −0.068 | −0.085 | 0.632 | | | |

    At 1064 nm and `z_p/20` this is §4.4's table for `LP01`–`LP05` to 0.02 rad/m;
    `LP06` and `LP07`, which reach the kink, are smaller here, where the gradient
    term is analytic and not a finite difference across it. At `z_p/80` the error is
    the model's own (§4.2). The second difference of the spacings moves by at most
    0.04 rad/m at `z_p/20`, against the physical −12.2 (V4's bound is 0.1). The paraxial
    composition's error falls by 16.0 to 16.3 for each halving (the witness's test).
  - V10 and Q2, at 1064 nm and `z_p/20`: the window at twice and four times the
    aperture agree to 0.002 rad/m; at once the aperture `LP05`–`LP07` move by 0.28,
    1.36 and 0.97 rad/m.
  - V1: equal lowered problems and equal runs. V2: a constant offset against the closed
    form of its model, column by column, to 1e-7 (and 1e-12 of the beam far down its
    spectrum). V6: the energy of a 10 µm beam at unit boundaries over ten units
    oscillates by 7.7e-9 with the self-imaging and returns, no drift; §4.4's
    prototype measured 9e-9. V5: the on-axis intensity of the same beam over ten
    periods against the dense exponential of `M^{1/2}`, to 1.3e-3 of its peak,
    largest at the refocusing planes (the lattice's and the model's phase errors and
    the factor `e^G` of §4.2). V18: a medium of index `1.45 + 2e-5 i` against the
    closed form of the constant offset, amplitude and phase, to 1e-7. V13: each
    refusal of this phase fires, and does not fire one step inside its limit. The
    graded slab on a `LineGrid` carries its modes as the witness does, and the modes
    inside the core sit on the slab ladder to 0.3 rad/m.
  - Not run: the full gate, slow and coverage lanes (on the pull request's CI); any
    native run; the Cartesian grid beyond its lowering (phase 2).
- **Sources checked:** the coefficients and the sign of algorithm 4A against its fourth
  order on a paraxial flow (16.0–16.3 per halving), which is the check the first review
  made; the gradient term `|∇U|²/k = k Δ²|∇f|²/(1 − 2Δf)` and `u = −2Δf/(1 + sqrt(1 −
  2Δf))` derived again; the ray period integral derived. References 3, 4, 5, 8 and 9
  remain unread.
- **Limitations:** the Cartesian grid, responses beside a profile, the collar's design
  check with a profile and input noise are phase 2's; the exponent budget is not yet
  extended to a complex `U` (a lossy medium is checked by V18; a gain medium's planes
  are not bounded); native refuses a profile.
- **Open questions:** none new. Q3 to Q6 stay with phase 6.
- **Cost:** source (Python and the native refusal) +2 245 / −31 lines with docstrings,
  tests +1 528, documentation +47.
- **Handoff:**
  - The planes reach a march only through `LatticeCursor`: `open()` before an attempt
    where the unit is not open, inside `committing()`; `committed(end, tolerance)`
    inside the accept's commit. `MarchState` is unchanged; the cursor holds the plane
    count. Native needs the same in `rk_march.cpp` and the low-storage march, with
    `Target::PHASE_PLANE` between the interval cap and the hard kink.
  - The session reads `open_unit` from the march: `in_flight` reports an open unit, so
    a run that fails inside one is not checkpointed there; `_refuse_in_flight` reads
    only the engine's. The fallback's message in `driver/session_loop.py`
    (`_record_abandoned_step`) still speaks of a low-storage step; phase 2 rewords it.
  - The radial remainder needs `F diag(u) F⁻¹` on the bins before the stage's c2r
    transform; the Cartesian one a pass of its own (Q4).

### Phase 2 — Runs in `numpy_ref`

- **Scope:** phase 2 of §11, 2026-12-09. Opus 5.5 (AI) for John Travers on
  `feature/sep-0057-transverse-index-structure`, commits 20f9507d, 20b2a3bf, 9672679c
  and 23630618, and the commit that adds this report.
- **Delivered:**
  - The collar's design check carries the profile (`translate/collar_check.py`):
    radially the dense generator takes `F diag(i k u) F⁻¹` on the design grid and on
    the bare grid (`_guided_carry`); on the Cartesian and line grids the Strang march
    takes the phase as a multiplication in real space, and the bare grid is marched
    the same way rather than exactly (`_periodic_guides`).
  - A run that fails inside a unit falls back as an abandoned low-storage step does,
    with its own message (`driver/session_loop.py`, `SessionFacts.inside_unit` in
    `driver/run.py`, `HostSession.inside_unit`).
  - `FixedSchedule.from_edges` keeps its edges in a private attribute rather than a
    field, so a schedule's record and the native field tables are a plain
    schedule's (found when native refused every scheduled run with the field).
  - Tests: `tests/backends/test_index_planes.py` (new: the marches' plane events over
    a scripted engine and host), `tests/driver/test_index_profile_resume.py` (new:
    V16), V7, V8, V12 and the production configuration in
    `tests/backends/test_index_profile_runs.py`, V17 in
    `tests/translate/test_index_profile.py`.
- **Deviations from the proposal:**
  - *V16's bit identity* is to rounding where the two runs' lattices differ (a run
    saved at several planes cuts its lattice there, and a segment's interval is
    rounded from its own ends): the ends agree to 1e-13 of the field. Where the same
    lattice and arithmetic run twice (statistics on and off), the fields are equal.
  - *The design check leaves the remainder out* of its linear propagation: it is
    second order in the contrast, and the check estimates a return of order 1e-8.
  - *A stop is tested at a saved plane* in the file-level test, and inside a unit at
    the march level (the scripted host raises the flag after the middle plane, and
    the march stops at the unit's end, closed); a run stopped by the service at a
    unit boundary that is not a saved plane writes a running checkpoint there, as
    any stop does.
- **Decisions:**
  - The default integrator of a profile run stays `RungeKutta()`; the low-storage march
    on the lattice is the production choice for memory. Measured at the use case's
    power (50 kW, a 10 µm beam, Kerr) and ten times it, on the fibre of §2 at
    `z_p/20`: the adaptive march, once its start has grown from `dz_init`, takes one
    step per interval with an error estimate of about 1e-2 of its default
    tolerance, seven evaluations; the low-storage march takes one, four evaluations.
    Against DOPRI5 at rtol 1e-11 over ten intervals the low-storage march errs by
    1.1e-7 of the field from the remainder alone, 5.3e-7 with Kerr at 50 kW and
    9.1e-6 at 500 kW. Accumulated linearly over a metre (3 200 times as many
    intervals) that is about 2e-3 of the field at the use case's power: enough for
    a first look, and a number for the manual's page (phase 7).
  - The adaptive march's start: from `dz_init`, a ten-thousandth of the length, it
    takes about eighteen steps to reach the interval. Not changed: it costs a run
    once, and after a resume.
- **Verification** (Apple M5 Max, `numpy_ref`; ruff, basedpyright and the modules
  named above):
  - V7: the energy with a Kerr response and the absorbers off moves by under 1e-7
    over ten units on an envelope grid and on a field grid. With a Kerr term that
    changes the field by 1.24 of its norm over two self-imaging periods (a 300 fs,
    1 µJ pulse in a 10 µm beam), the lattice's error against `z_p/80` is 1.16,
    1.98 and 1.90 times the linear run's at `z_p/10`, `/20` and `/40`: the phases
    commute with the response to the accuracy §4.4 claims (the test allows 2.5 for
    the reference's own error).
  - V8: a centred 8 µm beam on the radial grid and on a Cartesian grid agree on the
    axis to 2.6e-6 of its intensity at 128 × 128 points over 20 intervals, the same at
    160 and 192 (converged); the test uses 72 × 72, linear and with Kerr, to 1e-4.
    The radial axis is read through the geometry's exact axis weights; the first
    node, at 0.3 µm, differs from the axis by 5e-3 at a focus. The graded slab on a
    `LineGrid` is phase 1's.
  - V12: a beam launched 6 µm off axis on a 72 × 72 grid follows the parabola's ray,
    `x₀ cos(π z / z_p)`, to 2 % of the offset over one ray period.
  - V16: saved planes on the lattice against one end plane (to 1e-13); periodic
    statistics counted in units, a row every second unit at its boundary, and the
    run unchanged; a stop at a saved plane resumed to the run not interrupted (to
    1e-13); a failure inside a unit falls back to the last saved plane, which is the
    unit's start, with the new message. At the march level: OPEN, MIDDLE and CLOSE on
    every unit, each with its own unit's interval across a saved plane; a rejected
    trial does not open its unit again; a load inside a unit is refused and one at a
    boundary opens once; a replay applies the planes at its edges; a step never
    crosses a plane.
  - V17: a 10 µm launch, which the guide holds, passes a narrow strong collar (it
    returns 5.7e-9 against the budget of 4e-8) that the same launch without the guide
    fails (8.2e-4); a 1 µm launch, which spreads beyond the guide's aperture, is
    refused (4e-2). The input noise is the same draw with and without a profile, bin
    for bin.
  - The production configuration (an envelope grid, Kerr and a Raman oscillator,
    `LowStorageRungeKutta()` on the lattice's own schedule) runs one step per
    interval; against DOPRI5 at rtol 1e-8 on the same lattice, as above.
  - Not run: the full gate, slow and coverage lanes (CI on the pull request); native.
- **Sources checked:** none new.
- **Limitations:** the exponent budget is still not extended to a complex `U` (phase 1's
  limitation); a stop requested by the service inside a unit is tested at the march
  level, not through a file.
- **Open questions:** none new.
- **Cost:** source +147 / −22, tests +666.
- **Handoff:** native (phase 3, in progress beside this phase on its own branch) must
  expose `inside_unit` on its session for the fallback's message, and leave
  `FixedSchedule`'s field table as it is.

### Phase 3 — Native CPU

- **Scope:** phase 3 of §11, 2026-12-09. Opus 5.5 (AI), as a second agent of the same
  session, for John Travers, on `feature/sep-0057-native` merged into
  `feature/sep-0057-transverse-index-structure`: commits efa8fe05, 4cd8e538, 5d0c0dd2,
  ddf684da, e136f548, 2d10ce7f, 08c6e1a4, 3ad46aa0, 5c4ee14d and 6a61fbb1.
- **Delivered:**
  - `native/src/general/trial_plane.inc` (new): the phase plane (`phase_plane`), the
    remainder's gather on the radial grid and the separable grids' own remainder pass
    (`separable_remainder_core`).
  - The march: the lattice (`march::Lattice`: starts, ends, half lengths and units),
    a plane target `Target::PHASE_PLANE` between the interval cap and the hard kink,
    the cursor (`rk::State.lattice`, an optional `march::Cursor{plane, opened}`) and
    the planes applied in the commits (`rk_march`, `low_storage`, `engines`, the
    session and the workspace); stops, halts and `at_endpoint` at a unit boundary only;
    periodic rows counted in units (`Bounds::host_units`, `Result::units`).
  - The problem and its checks (`problem.hpp`, `checks.cpp`), the setup (`setup.cpp`),
    the stage terms (`stage_terms.hpp`), the lowering (`_lowering.py`, `_load.py`), the
    backend and the session (`backend.py`, `session.py`: `inside_unit`), and the stubs,
    regenerated. solprop's `backends/memory.py` and `backends/ledger.py` count a profile
    as an in-stage term.
  - Tests: `tests/backends/test_native_index_profile.py` (new: native against
    numpy_ref, V1, V3, V14, V16), `tests/backends/test_native_lattice_traces.py` (new:
    the march's decisions against the reference's), `tests/index_profile_parity.py`
    (new), six rows in `tests/backends/free_rows.py`; ctests in `test_rk_march.cpp` and
    `test_general_state.cpp`.
  - `docs/dev/kernel-contract.md`; `changelog.d/sep57-native.added.md`.
- **Deviations from the proposal:**
  - *Three in-stage terms on the low-storage separable march are refused.* Its fold
    re-forms its input once, at the exchange, so it folds two terms; a response, an
    in-stage collar and the remainder together are refused by name, pointing to
    `RungeKutta()`. Folding three needs another register of the state's size, which is
    Q4's question. This is a real limitation for production: Kerr, a real-space collar
    and a profile on the low-storage Cartesian march is a likely configuration. It goes
    to phase 6.
  - *A taper is refused on native* (`RunRequest.profile_path`), and so is a device
    build with a profile: both are phase 6's (the device builds) and a follow-up of
    phase 5 (native's per-plane numbers).
  - *V1 on native* compares the lowered problem exactly and the two runs to the class
    R bound, as SEP 55 did; `docs/dev/testing.md` §3 admits no bit identity of repeated
    native runs.
  - *The schedule's edges.* Native's `FixedSchedule` record accumulates its steps; it
    snaps a replayed edge within the replay slack to the plane's integer position.
- **Decisions:**
  - The lattice reaches native in the run's start (`RunStart.lattice`), not in
    solprop's `RunRecords`, so the records stay as they were; the cursor is optional in
    `rk::State`, so earlier state dictionaries still load, and `Workspace::start`
    refuses a position that is not a unit boundary.
  - Plane order as numpy_ref's: the open phase before an attempt where no unit is open;
    at an accept, `promote_fsal`, `finish`, the plane, `clear_fsal` (Runge–Kutta) or
    `finish`, `promote_fsal`, the plane, `clear_fsal` (low-storage). A failure inside a
    unit is poisoned: no ticket, the unit's start and length in the event.
  - The radial remainder gathers the stage input's bins from `fine_spectrum_` before
    the stage's c2r transform, multiplies by `F diag(u) F⁻¹` (formed once at setup,
    `F⁻¹ = inv(projection)` from the adapter) and by a column factor that folds in
    `-iκC`, and adds it in the finish beside the absorber, independent of the quiet
    collar. Two buffers of the state's size (one doubles as the plane's real-space
    scratch) and the factor, in four new ledger rows. Nothing of the state's size on
    the Cartesian and line grids. `u` and `g` are formed once at setup, a power law's by
    a kernel from the coordinates.
- **Verification** (Apple M5 Max, CPU build; targeted modules, ctest, clang-tidy on
  every changed unit):
  - V14 on the CPU build, ten intervals, native against numpy_ref, normwise: 1.3e-15 to
    2.6e-15 against class R bounds of 1.3e-11 to 1.2e-10, radial (128 points) and line
    (256), envelope and field grids, Runge–Kutta and low-storage, linear and Kerr. The
    bounds, derived from the operation counts before the runs, sit about 1e4 above; the
    profile switched off and the Kerr term each move the result by more than 1e3 bounds.
  - Parity rows: the radial remainder's derivative agrees exactly (both backends go
    through the same Accelerate GEMM here; switched off, native gives exactly zero), the
    line remainder's to 4.5e-14 against 4.3e-11, and four ten-interval rows to 1e-15 to
    3.3e-15 against 2.3e-9 to 2e-8.
  - V3 on native: 8.5e-7 rad/m against the dense lattice (the reference's tolerance,
    1e-4). V1 as above. V16 on native: saved planes, rows counted in units, a stop and a
    resume, and a failure inside a unit, as numpy_ref. The lattice's decision traces
    match the reference's, trial for trial and plane for plane, on three scripts of
    norms with rejections inside units.
  - Not run: the device builds (the `device-compile` CI jobs are the first check), the
    full `poe check-native`, timings.
- **Sources checked:** none new.
- **Limitations:** as above: the three-term low-storage separable march, tapers and
  device builds are refused by name on native.
- **Open questions:** Q4 now also decides the three-term fold.
- **Cost:** source (C++ and Python) +1 698 / −91, tests +790.
- **Handoff:** native's plane hook does not yet pass the plane's number, which a taper
  needs; native's memory estimate in `backends/memory.py` does not count the radial
  profile's buffers.

### Phase 4 — The modal reference

- **Scope:** phase 4 of §11, 2026-12-09. Opus 5.5 (AI) for John Travers on
  `feature/sep-0057-transverse-index-structure`, commits f8afe9ab, 0ff7f1bd (V9),
  012e3551 and 4c86d681 (V11's test), and the commit that adds this report.
- **Delivered:** `solprop.processing.mode_amplitudes` (`processing/modal.py`) and
  `PowerLawProfile.from_provider` (`transverse_profile.py`); tests in
  `tests/processing/test_mode_amplitudes.py` (V15, V9, V11).
- **Deviations from the proposal:**
  - *The projection pairs the electric field alone.* `ModalReference.coordinate_dual`
    pairs E and H through the Poynting product; a free-space run holds no magnetic
    field of the guide's modes, and one formed from the uniform medium's admittance
    errs by the contrast, about a per cent of the amplitude. The modes of the scalar
    guide are orthogonal under the plain area weights, so `mode_amplitudes` projects
    each polarisation onto the channels' dominant transverse electric component with
    their own Gram matrix, `a = G⁻¹C`; an absent channel takes the identity's row and
    column, as the dual does (SEP 55).
  - *V9's on-axis comparison over ten periods with the modal route was not run.* V9
    compares the propagation constants with the provider's, extrapolated in `1/N²`
    from 192 and 384 elements (#980), which is the comparison the on-axis intensity of
    a few-mode beam reduces to at low power, and V20 (phase 5) compares a run's
    channel amplitudes with the moving modal route's directly.
  - *V11 is measured on a wide grid without a collar.* The collar's design check
    refused every collar tried for the radiating launches (it returned 6e-8 to 1e-7
    against the budget of 4e-8, or was inconclusive), so the energy is read inside
    three core radii on a grid wide enough for the radiated light not to return. The
    boundary monitor's verdict is therefore not part of the test.
- **Decisions:** the field is evaluated at the guide's nodes from the state's own
  Bessel (radial) or Fourier (Cartesian, line) series, so the tolerance has no
  interpolation term. The guide's E/H are sampled again from its
  sampling at the output's own frequencies, as the general route's reconstruction
  samples them, so an envelope run is projected bin by bin.
- **Verification** (Apple M5 Max, `numpy_ref`):
  - V15: a witness mode launched on the grid projects onto its own channel of a
    48-element `GradedIndexProvider` guide, before and after ten intervals, to within
    3e-7 (`LP01`) to 6.5e-5 (`LP03`) of its power off the diagonal; nothing is projected
    off the active band.
  - V9: the grid's spacings from `LP01` against the provider's, extrapolated: 0,
    −0.024, −0.091, −0.195 and −0.330 rad/m for `LP01`–`LP05`, which is the lattice's
    error at 31 µm against `M^{1/2}` (V3); the extrapolation's residual is at most 0.05
    rad/m. The provider at 96 elements alone is off by up to 71 rad/m.
  - V11: a 20 µm launch at 2.1 µm, where the guide holds four radial modes: the
    launch's bound share is 0.98721 (the witness's bound modes); after 2 mm the energy
    within three core radii is 0.98873 and falling; the four channels' powers from
    `mode_amplitudes` stay to 0.5 % (`LP04`, nearest its cut-off).
- **Sources checked:** none new.
- **Limitations:** `mode_amplitudes` takes a guide that does not move; a taper's exit is
  projected with a guide of the exit's geometry. The width statistics refuse the
  radiated tails' signed flux in a run with a profile (issue #988, opened in this
  phase): such a run gives its statistics explicitly.
- **Open questions:** none new.
- **Cost:** source +190, tests +330.
- **Handoff:** none.

### Phase 5 — A profile that varies along z

- **Scope:** phase 5 of §11, 2026-12-09. Opus 5.5 (AI) for John Travers on
  `feature/sep-0057-transverse-index-structure`, commits 63f4b897, 51555a8b, the
  collar's march, 4c86d681 and c15b93eb, and the commit that adds this report; the
  native half continues on `feature/sep-0057-native`.
- **Delivered:**
  - `PowerLawProfile`'s `radius` and `contrast` take a `ZProfile`
    (`transverse_profile.py`: `varies`, `at`, `radius_at`, `contrast_at`, `samples`,
    the extremes over the path).
  - `translate/index_profile.py`: the taper's lattice (`_taper_lattice`), `ProfilePath`
    and `profile_path`, with the adiabatic certificate; `RunRequest.profile_path` (the
    fourth seam addition, frozen table and release note).
  - `numpy_ref`: each plane's phase formed from the profile at its plane, the remainder
    at the centre of its interval, composed again radially when the interval changes
    (`backends/numpy_ref/planes.py`); the cursor passes the plane's number.
  - The collar's design check marches along a taper (`translate/collar_check.py`).
  - Tests: `tests/backends/test_index_taper.py` (new: V19, V20, V21 and the refusals),
    the collar's march in `tests/translate/test_index_profile.py`.
- **Deviations from the proposal:**
  - *A separable profile does not vary along z* in this release; §5 lets each of its
    contrasts be a `ZProfile`. It is constant, and says so.
  - *V14 for a taper on the CPU build is not in this phase:* native refuses a taper by
    name until its own work, which continues on its branch.
  - *V21 is measured without a collar*, for the reason V11 is (phase 4): the energy the
    collar would remove is read as the light that leaves the bound modes.
  - *The radial phases are formed for every plane in `numpy_ref`.* The storage rule of
    §6.3 (rule 1) is native's; the reference forms what it needs.
- **Decisions:**
  - The taper's lattice is cut into segments of at most a quarter of the shortest ray
    period along the run, beside the saved planes and the paths' breakpoints (a cut
    within a hundredth of a segment of one is dropped); each segment takes the
    shortest local spacing inside it, a fortieth of the local ray period and of the
    length over which the radius or the contrast changes (`1/|d ln a/dz|`; for the
    contrast `Δ_max/10/|dΔ/dz|` where the contrast is below a tenth of its largest, so
    that a profile turning on from zero is not singular, see phase 7). A given
    `index_planes` is refused where it exceeds twice that local spacing.
  - The certificate is taken at the grid's points and at the radii the core's edge
    sweeps through, so a monotone taper's worst point is among them; `k` cancels for a
    contrast constant in frequency. The budgets are the run's `adiabatic_accuracy`.
  - The window stays at the largest aperture along the path.
- **Verification** (Apple M5 Max, `numpy_ref`):
  - V19: `LP01` through a linear taper from 26 to 18 µm over 5 mm ends with 0.99998 of
    its power in the exit's `LP01` (1.000000 over 20 mm); its radius goes as
    `sqrt(a)`, 0.8294 against 0.8321; the flux moves by 9e-7, against V6's 8e-9 for a
    constant profile. The recorded `Λ` is the closed form of §4.7, 2.3214e-3, which
    this phase derived again: at the radius the narrow core's edge reaches, `f` goes
    from `(a₁/a₀)²` to 1, so `Λ = ¼ ln[(1 − 2Δa₁²/a₀²)/(1 − 2Δ)]`.
  - V20: the manual's graded-index taper (25 to 22.5 µm over 1 mm, `Δ = 0.005`): the
    general modal route at 192 elements and three core radii of matching radius
    converts 1.09919e-2 of `LP01`'s amplitude into `LP02`, the grid 1.09904e-2, the same
    to 1.4e-4 of the converted amplitude.
  - V21: `LP02` through a taper from 26 to 4 µm, past its cut-off near 5.3 µm: it keeps
    0.9996 of its power in its own channel while bound (8.4 µm, three radial modes) and
    none of it is bound at the exit, where 0.64 of its energy is still within three
    core radii and leaving.
  - V13: a taper beyond the adiabatic budget, and a spacing above the local bound, are
    refused, and one step inside each is admitted. The radial march of a taper's collar
    check returns what the exponential does for a profile that does not vary, to 10 %.
- **Sources checked:** §4.7's closed form, derived again (above).
- **Limitations:** native refuses a taper (in progress); a separable profile is
  constant along z.
- **Open questions:** none new.
- **Cost:** source +420, tests +520.
- **Handoff:** native's per-plane numbers and V14 for a taper are being implemented on
  `feature/sep-0057-native`.

### Phase 6 — Performance on CPU nodes and devices

- **Scope:** phase 6 of §11, 2026-12-09. Opus 5.5 (AI) for John Travers on
  `feature/sep-0057-transverse-index-structure`, commits ba39fb6e, 31958c9a, 69b52ece,
  3121778a, 8c92f5d9 and b7431c0b (which reverts the scratch's a39d8ee6 and e4314909),
  the commit that adds this report, and, after the review asked for them, 363c35f8 and
  2e1d2dd5 (the radial grid's chunk budget and its projection on the retained bins)
  with the one-thread rows and the precisions' transform times. The
  native half of phase 5 (a taper on native CPU, 31958c9a, merged in 1f5fb88c) is
  reported here too.
- **Delivered:**
  - The `sep57` set (`benchmarks/registry.py`, `benchmarks/index_profiles.py`): the
    seven cases of §6.3 and a Raman twin of the envelope case with its own no-profile
    twin, nine in all, each ten intervals of $z_p/20$ replayed by
    `LowStorageRungeKutta(scheme="rk4ip")` on a fixed schedule; the taper takes its
    lattice's own intervals.
  - A taper on native CPU: each plane forms its phase from its two numbers, the
    remainder takes its interval's centre profile, V14's ladder row for a taper.
  - The profile's ledger rows shared between the backends and the memory estimate
    (`backends/memory.py::index_profile_memory`).
  - Device builds run a profile: the refusal by name is gone.
  - A radial run takes the free-space chunk budget, 1 GiB of node buffers, where it had
    taken the modal routes' 64 MiB and so run each response pass in many small chunks
    (363c35f8). It is the same change with or without a profile, so the ratios below
    are unchanged by it; `index_radial_plain` on an Apple M5 Max at six threads went
    from 25–36 s to 11.6 s.
  - The radial projection works on the retained bins, as the synthesis already did
    (2e1d2dd5, rule 3's reordering): each chunk transforms its nodes' polarisation
    forward, keeps the retained bins and accumulates the projection on them, so the
    modes' fine time rows and their own transform go. `index_radial_plain` on the
    M5 Max at six threads: 11.6 s to 9.3 s, peak memory 6.49 to 6.39 GB.
- **Deviations from the proposal:**
  - *The large CPU machine is a rented AMD EPYC Zen 5 of 64 cores alone* (AWS
    c8a.16xlarge, EPYC 9R45), at 16 and 64 threads. The cluster's 2 × EPYC 7763 node
    was not free for an exclusive run that day or the next (the queue put it two days
    out), so its rows at 64 and 128 cores, the placement across its sockets and the
    scaling to its full width are not measured.
  - *The one-thread rows are the Xeon's alone,* and the recorded hardware of
    `docs/dev/benchmarking.md` was not run as a set: the ratios were measured on the
    Zen 5, the Xeon (at 1, 18 and 36 threads) and two devices.
  - *The H200 was not available* at DigitalOcean that day (no region offered it). The
    devices are an NVIDIA A40 on the cluster (qualification, V14) and an AMD Instinct
    MI325X, rented (timing and V14 again); an NVIDIA H100, rented, took the
    precisions' transform times.
  - *The precisions' transform times are of the kernels alone,* timed with standalone
    libraries on the production shapes rather than inside solprop, which computes in
    double only (ADR-077): they are the record a later proposal on single precision
    for free-space runs would start from, not a measurement of one.
  - *Q3's candidate was not taken up,* so V24 does not apply; it was not judged worth
    pursuing (#993, closed).
  - *No reduction of the Cartesian state was made* (Q5, below; #991).
- **Decisions:**
  - **Q4: the remainder keeps its own pass,** as proposed. The scratch-array form was
    made and measured (a39d8ee6): the material pass already takes the stage's input to
    real space, so the remainder's product $-i\kappa u E$ was captured there into a
    scratch of one state and taken back by one forward transform instead of its own
    inverse and forward pair, the same arithmetic element for element. On an Intel
    Xeon Gold 6240 at 18 threads (exclusive node, CI wheels of 3121778a and a39d8ee6)
    ten intervals of `index_cartesian_128_envelope` took 328.2 s in the own pass and
    339.8 s with the scratch (medians of three; ranges 323–330 s and 331–341 s): the
    saved transform does not pay for filling the scratch and copying it back, two more
    passes over the state, and the scratch is one more state. It was reverted
    (b7431c0b).
  - **Q5: none of the reductions of the Cartesian state is adopted in this release.**
    The envelope grid (candidate 4) is the production case's own choice and needs no
    code. The active bins and the mirror symmetry each change the layout of every
    Cartesian run and are made as changes of their own (#991). The goal of
    256 × 256 at the use case's time grid on one device of 141 GB is therefore not met
    in this release. On the envelope grid the MI325X held 128 × 128 with the profile in
    72 GiB, about ten states of 6.75 GiB once the transform plans' work areas and the
    chunk buffers are counted, against §6.3's five; scaled with the points, 256 × 256
    would need about 290 GiB and fits neither device.
  - **Q6: the phases are formed in the multiplication,** as proposed: storing the
    three kinds of plane on the Cartesian grid would be three states (21.7 GB at
    128 × 128 on 27 648 bins), against rule 1, for one sine and cosine an element
    that SLEEF vectorises on a CPU and the kernel computes on a device.
- **Verification:**
  - **V22**, the wall time of ten intervals, profile against the same run without it.
    Zen 5 (AWS c8a.16xlarge, AMD EPYC 9R45, CI wheel of 1f5fb88c, `x86-64-v3`):

    | Case | 16 threads | ratio | 64 threads | ratio |
    |---|---:|---:|---:|---:|
    | `index_radial` | 5.31 s / 4.83 s | 1.10 | 5.16 s / 4.82 s | 1.07 |
    | `index_cartesian_128` | 36.16 s / 23.62 s | 1.53 | 30.87 s / 25.73 s | 1.20 |
    | `index_cartesian_128_envelope` | 129.35 s / 63.87 s | 2.03 | 76.66 s / 43.10 s | 1.78 |
    | `…_envelope_raman` | 168.66 s / 102.28 s | 1.65 | 98.36 s / 66.48 s | 1.48 |
    | `index_radial_taper` | 6.37 s | 1.20 | 6.16 s | 1.19 |

    The radial target (1.4) is met. The Cartesian target (1.5) is missed by 2 % at 16
    threads and met at 64. The envelope case, without a target, is above the count's
    1.7 at 16 threads: a set of its transverse transforms, which the profile adds,
    costs about 0.59 s on its 7.2 GB state at 16 threads, more than the count's
    assumption that transforms in time and in the plane cost alike.

    AMD Instinct MI325X (DigitalOcean, HIP 7.15, gfx942, commit 8c92f5d9, three
    repeats, medians; device memory in brackets). That commit carried Q4's scratch,
    which the field-grid case and the Raman case took; the envelope case with Kerr
    alone takes the device's rank-3 path, which never had it:

    | Case | Profile | Without | Ratio |
    |---|---:|---:|---:|
    | `index_radial` | 1.335 s (6.6 GiB) | 0.883 s (6.2 GiB) | 1.51 |
    | `index_cartesian_128` | 1.667 s (32.4 GiB) | 1.212 s (29.4 GiB) | 1.38 |
    | `index_cartesian_128_envelope` | 7.028 s (72.1 GiB) | 4.424 s (62.0 GiB) | 1.59 |
    | `…_envelope_raman` | 7.880 s (84.5 GiB) | 5.586 s (71.0 GiB) | 1.41 |
    | `index_radial_taper` | 1.585 s (6.6 GiB) | | 1.19 |

    On the device the radial profile costs more than on a CPU (1.51 against 1.07);
    its small products on the bins were not profiled there. The device is 4 to 19
    times faster than the Zen 5 at 64 threads.
  - **The Xeon at 18 and 36 threads** (Intel Xeon Gold 6240, exclusive node, CI wheel
    of 3121778a, so before the radial chunk budget and projection; medians of three):

    | Case | 18 threads | ratio | 36 threads | ratio |
    |---|---:|---:|---:|---:|
    | `index_radial` | 12.05 s / 11.26 s | 1.07 | 12.89 s / 11.47 s | 1.12 |
    | `index_cartesian_128` | 78.31 s / 49.44 s | 1.58 | 59.42 s / 40.25 s | 1.48 |
    | `index_cartesian_128_envelope` | 314.3 s / 155.8 s | 2.02 | 236.9 s / 143.0 s | 1.66 |
    | `…_envelope_raman` | 392.2 s / 232.3 s | 1.69 | 316.1 s / 188.6 s | 1.68 |
    | `index_radial_taper` | 14.90 s | 1.32 | 15.74 s | 1.37 |

    As on the Zen 5, the radial target is met everywhere and the Cartesian one is
    missed at the smaller thread count and met at the larger.
  - **One thread** (Intel Xeon Gold 6240, exclusive node, CI wheel of 3121778a, so
    before the radial chunk budget and projection; one run each):

    | Case | Profile | Without | Ratio |
    |---|---:|---:|---:|
    | `index_radial` | 109.2 s | 90.7 s | 1.20 |
    | `index_cartesian_128` | 869.9 s | 538.4 s | 1.62 |
    | `index_cartesian_128_envelope` | 3 556 s | 1 758 s | 2.02 |
    | `…_envelope_raman` | 4 005 s | 2 048 s | 1.96 |
    | `index_radial_taper` | 123.7 s | | 1.36 |

    One thread shows the count's operations without the threads' overheads: the
    radial profile costs 1.20, the Cartesian field-grid one 1.62 and the envelope case
    2.0, above the count's 1.7 for the reason given above. The threaded runs meet the
    radial target everywhere and the Cartesian one from 64 threads.
  - **Single against double precision,** the record §11 asks for: the time of each
    kernel of a stage in double divided by its time in single, on the production
    shapes (Cartesian 128² and 256² on the envelope grid of 27 648 bins and on the
    field grid of 6 145 bins and 24 576 samples; radial 200 points on 40 961 bins and
    163 840 samples), each the median of five repeats in chunks of one memory budget.
    CPU: FFTW through pyFFTW, OpenBLAS and the phase multiplication in torch; devices:
    torch on cuFFT or rocFFT and cuBLAS or rocBLAS.

    | Machine | Transverse transform pair | Temporal transform pair | Phase multiplication | Radial products |
    |---|---:|---:|---:|---:|
    | Xeon Gold 6240, 18 and 36 threads | 1.75–2.41 | 1.50–2.20 | 2.14–2.22 | 1.32–2.17 |
    | AMD Instinct MI325X | 1.84–1.97 | 1.66–2.10 | 2.37–2.70 | 1.28–1.72 |
    | NVIDIA H100 | 1.96–2.01 | 1.54–2.16 | 1.74–1.88 | 0.94–1.11 |
    | NVIDIA A40 | 3.23–4.11 | 3.31–4.93 | 2.91–2.96 | 35.6–38.0 |

    Single precision halves the state (7.2 to 3.6 GB at 128², 29 to 14.5 GB at 256²
    on the envelope grid) and about halves the time of the transforms and phases on
    the CPU and the data-centre devices; on the A40, whose double rate is a
    sixty-fourth of its single, it is three to five times faster and its radial
    products 36 times. Where double ran in more chunks than single the ratio flatters
    single slightly. The accuracy of single precision over the lattice's planes and
    its speed inside solprop are not measured.
  - **V14 on a device:** on the A40 (CUDA 12.8, `AMPERE86`, the own pass) the
    profile's native tests (the plane, the remainder, the lattice's traces and the
    taper, against `numpy_ref` within the ladder's rows) ran with no
    skip and the public GPU lane passed. On the MI325X 66 of 67 passed and the GPU lane
    passed (317 and 31 tests); the one failure was the scratch's ledger test, whose
    assumption the rank-3 path broke; the scratch is gone with it.
- **Sources checked:** none new.
- **Limitations:** the 2 × EPYC 7763 node and the H200 are not measured; the Cartesian
  state is not reduced (#991). A unit's closing plane and the next unit's opening plane
  are two transform pairs at one position where one would do when no read falls
  between them; at one and a half planes an interval against the stages' work this
  was judged not worth the bookkeeping (#994, closed).
- **Open questions:** none new. Q4 to Q6 are decided above; Q3's candidate stays a
  candidate.
- **Cost:** source +317 (native and Python), tests +129, benchmarks +181.
- **Handoff:** phase 7 records V23 and closes the SEP.

### Phase 7 — Documentation

- **Scope:** phase 7 of §11, 2026-12-09. Opus 5.5 (AI) for John Travers on
  `feature/sep-0057-transverse-index-structure`, commits 012e3551 (the manual's pages,
  with phase 4), c218bd81 (the worked examples and the profile's memory), e291df04 (the
  benchmarks page, with phase 6) and the commit that adds this report and sets `Final`.
- **Delivered:**
  - The pages of §8: a new page, `docs/guide/free-space/guides.md` (the profile, the
    lattice, the remainder, the refusals, tapers and the adiabatic certificate,
    `mode_amplitudes`), ending with a link to this SEP; a section of
    `free-space/model.md`; a section of `setup/spatial-decompositions.md`; the defaults
    row and the rule on defaults in `numerics/choosing-a-stepper.md`; the profile's
    memory in `performance/resources.md`; `docs/dev/kernel-contract.md` (phases 1, 3
    and 5) and `docs/dev/benchmarks.md` (phase 6).
  - Three worked examples in the gallery, `docs/tutorials/free_space/`, with their
    output committed: `plot_13_graded_index_fibre` (self-imaging and the first
    sidebands of geometric parametric instability, V23),
    `plot_14_graded_index_offset_launch` (an offset launch on a Cartesian grid, its
    centroid swinging with period $2z_p$) and `plot_15_graded_index_taper` (`LP01`
    through a linear taper, its waist following $\sqrt a$).
- **V23** (`plot_13`, the fibre of §2 on 200 radial points, 1 ps at 500 kW over 5 cm,
  limits 600 nm to 2.4 µm, `fused_silica()`): the anti-Stokes line stands at 690 nm,
  153.0 THz from the pump. The full mismatch of the fundamental mode comes nearest to
  $2\pi/z_p$ at 149.0 THz (it never reaches it on this silica law), the general modal
  route puts the line at 152.3 THz for the same fibre, and the formula with $\beta_2$
  alone at 125 THz. The grid is 24 % from the 123.5 THz measured in [1], as the modal
  route is (SEP 55, its V17): the gap is the silica law's higher orders, not the
  grid. The Stokes light is a broad band from about 1.95 to 2.25 µm, carried in every
  radial mode. The grid's active band reaches 4.8 µm, where the silica law is
  extrapolated as transparent and warns; the run puts no light there.
- **Deviations from the proposal:**
  - *V23's reference* is the full mismatch and the modal route, with the distance from
    123.5 THz reported, rather than 125 THz, which keeps only $\beta_2$.
  - *The examples are in `docs/tutorials/free_space/`*, the gallery's free-space folder;
    `docs/examples/` has none.
  - *Recipes hold no profile.* `SimulationSettings`'s `index_planes` is in recipe
    format 1, but `SpatialMedium`'s `profile` is left out of it, as its
    `susceptibility` is, so a run with a profile is built in Python and the GUI does
    not offer one; the three examples are listed as having no recipe. A table form for
    `PowerLawProfile` would be additive to the format.
  - *The example runs ten times the experiment's power over 5 cm* so that the sidebands
    grow within the gallery's budget; it says so.
- **Decisions:** none beyond the examples' parameters.
- **Verification:** `poe docs-examples` ran the three examples; the documentation build
  under `-W -n` passes in CI on the pull request. `tests/test_seps.py`, codespell and
  `git diff --check` on this file.
- **Automated review** (Codex, on the pull request once marked ready) made four
  findings, each checked against the code; all four held:
  - A profile centred off the axis of a Cartesian or line grid was checked against the
    grid's far edge, so a core crossing the near edge passed and met its periodic
    image. The check now takes the nearer edge of each axis.
  - The taper's certificate stacked every sample at every point, and the swept radii
    add a point a plane, so its memory grew as the square of the planes (gigabytes
    for a metre). It now sums the variation one sample at a time.
  - Native refused a plane of zero contrast, which the public profile admits; it now
    takes `[0, 0.01]`.
  - Native counted a linear run's accumulation stage as a response and refused a
    low-storage line or Cartesian run with an in-stage absorber beside the remainder,
    two terms it folds. It now counts the material stages only, and a test runs that
    case against `numpy_ref`.

  A second round, on the fixes, made two more findings; both held:
  - A taper whose contrast starts at zero laid out 750 584 units over a millimetre,
    in 90 s of translation: the relative rate `|d ln Δ/dz|` is singular where the
    contrast vanishes. Below a tenth of its largest along the path, the contrast's
    change is now measured against that tenth. The turn-on takes 83 units, every
    taper above the tenth keeps its lattice, and a test runs a turn-on against
    `numpy_ref` on both backends (it closes #995).
  - Native's memory ledger counted the profile's views but not the host copies its
    problem keeps, F⁻¹'s `n_r²` among them. They are now in `host_problem_arrays`.

  A third round made three more on separable profiles; all held, one in part:
  - On a Cartesian or line grid the continuity check left out the pair the periodic
    transforms join, the last point and the first, so a ramp across the grid passed.
    That pair is checked now.
  - A line grid kept a shape's declared y gradient, which the one-dimensional run
    cannot resolve and which reached the planes' gradient term. The slab takes the
    profile's section at y = 0, with no y gradient.
  - A y gradient that is not a number was refused only by the problem's generic array
    check, not by the profile's own (the review expected it to reach the phases); the
    profile's check now covers it, with its message.

  A fourth round made one more, which held: a power law centred off y = 0 on a line
  grid kept that offset, so both backends evaluated $\rho = \sqrt{(x - x_0)^2 +
  y_0^2}$ instead of the slab's $|x - x_0|$. A line grid now refuses it.

  The pull request's full checks, first run to the end on the review's fixes, found
  what the earlier, cancelled runs had not reached: the recipe metadata had no entry
  for `profile` and `index_planes` (the recipe deviation above), `solprop.sol` did not
  export `mode_amplitudes`, the spatial contract's frozen fields and the layers figure
  lacked the new field and modules, the spatial-decompositions page's new section had
  no figure (it has one now, `guide_on_grid.svg`), and the benchmark cases' size test
  built the SEP's full launches, which ran Windows runners out of memory (it reads
  their grids now). V10's check of the window's doubling held LP07 to 0.01 rad/m,
  but LP07's rate is measured over 0.8 $z_p$ only to a few hundredths (0.02 apart
  between Linux and macOS at one window); LP01–LP06 keep 0.01 and LP07 is held to
  0.05.

  The coverage lane then found 52 lines of the SEP's code that no test of its tiers
  reached. Each was covered by a test, removed as unused (`ProfilePath.record`, two
  properties, a guard on a lattice of one sample) or marked where the annotations
  refuse first. Covering the collar check's march through a taper found a defect: the
  march stepped at the run's length over 64, so on a run many ray periods long its own
  Strang error read as light the collar returned (8.8e-5 against the budget's 4e-8 for
  a 10 µm beam through a 2 mm taper at eight planes, where the fixed guide's exact
  check gives 5.7e-9). It now steps at most a fortieth of the shortest ray period:
  2.5e-8, converging to 2.2e-8 as the step halves.

  A fifth round, on those fixes, made three findings; all held:
  - `LowStorageRungeKutta()` without a schedule replayed the lattice's intervals, so
    a `dz_max` below the interval (or a collar's clamp) was refused by the schedule's
    own check. Each interval is now cut into equal steps under the cap, every plane
    kept an edge; the backends agree on such a run to 3e-15.
  - A profile with no finite ray period, a constant offset, lays out one unit an
    interval, and the step it left (half the run) failed the remainder's stability
    check under the default settings. The step is now capped at the remainder's
    limit, as the collar's crossing caps it; a schedule the user gives is still
    checked and refused beyond it.
  - The `"modified"` noise model keeps its draw apart and advances it by the uniform
    medium's operator, so beside a profile the draw took the remainder's action and
    missed the planes'. It is refused, as beside a coupled flow; the `"input"` model
    is admitted.
- **Sources checked:** none new.
- **Limitations:** the comparison with [1] at the experiment's power and length is a
  user's run (§7), as for SEP 55.
- **Open questions:** none. Q1 to Q6 are decided; the Cartesian state's reduction is
  #991, and #980 and #988 stay open. #990 (the node study, the one-thread rows and the
  precisions' times) and #992 (the radial projection) were done in review, the node
  study excepted; #993 and #994 were closed as not worth doing, and #995 was fixed in
  review.
- **Cost:** compared with §6.4's estimates (750 lines of Python source, 950 native,
  1 700 of tests, 450 of documentation), the SEP added about 3 190 lines of Python
  source and 1 430 native (2.7 times the source estimate, docstrings included), 4 110
  of tests (2.4 times) and 670 of manual pages and examples, beside the benchmarks'
  181.
- **Handoff:** none; the SEP is `Final`.

## Part III — History

- 2026-12-08: Drafted. The measurements of §4.2, §4.4, §6.1 and §7 were made the same
  day at one frequency at a time by a prototype outside the package (dense matrices on
  a radial grid of 200 points, numpy and scipy, solprop 0.4.0 for the provider's
  values), and the transform times of §6.3 on an Apple M5 Max. The DOIs of the
  references were checked against the Crossref registry.
- 2026-12-08: Issue #980 opened on the author's word, for the finding recorded under
  V9.
- 2026-12-08: First AI review (Opus 5.5, clean context), recorded below word for word
  with its headings set as bold lines, and the revision that answers it. The drafting agent checked the review's statements about
  the code before acting on them, and repeated two of its measurements. In the same
  revision the author's two additions were made: a profile that varies along z, and a
  gas whose density varies (§4.7, §4.8, phases 5 and 6). Algorithm 4A and its rule for
  a potential that changes along the evolution axis were checked against equations
  (20) and (21) of a preprint of reference 6, by a reading of its text that was not
  verified against the published version. Reference 5 was not obtained, and references
  3, 4 and 8 were not read: 3 and 4 are cited for the method's lineage and support no
  number here. The changes made in answer to the review, and §4.7 and §4.8, have not
  themselves been reviewed.
- 2026-12-08: Second AI review (Opus 5.5, clean context), recorded below word for word,
  of what the first revision changed and added, and the revision that answers it. The
  drafting agent checked its statements about the code and about issue #371 before
  acting on them. Reference 9 was added on the review's word and has not been read.
  The changes made in answer to the second review have not themselves been reviewed.
- 2026-12-08: The author's decisions on the revised draft. The gas is split off, with
  its design notes to go on #371 (Q8). `Multistep()` is refused with a profile in the
  first release, with carrying its history through the planes as a candidate (Q3).
  The device builds stay inside this SEP's phases. The large node is named (Q7).
  Reducing the Cartesian state becomes a deliverable with a goal (§6.3), and single
  precision stays outside this SEP. The text was changed accordingly; the two reviews
  below are of the drafts that held the gas.
- 2026-12-08: Design notes for the gas posted on #371, on the author's word.
- 2026-12-08: Third AI review (Opus 5.5, clean context), recorded below word for word,
  of what changed since the second, and the revision that answers it. The drafting
  agent checked its statements about the manual's resume and statistics pages before
  acting on them. The changes made in answer to the third review have not themselves
  been reviewed.
- 2026-12-08: Tracking issue #981 opened, and the draft's pull request, on the author's
  word.
- 2026-12-08: The author read the draft and raised two points. First, that §6.3 take
  the native step times pnps publishes for the Cartesian route, which the drafting
  agent had found in that package's performance page: the paragraph on native step
  times, the second CPU machine and the question of placement across sockets (Q7) are
  that change. Second, whether both time grids are covered, since supercontinuum runs
  are expected mostly on an envelope grid. The design does not depend on the grid, and
  the text now says so (§2), with envelope rows in the memory table, an envelope
  benchmark and its expected ratio (§6.3), and the envelope grid named in V3, V7, V9
  and V14. The drafting agent read the conditions of the device's rank-3 path in
  `native/src/general/setup.cpp` and the general route's refusal of an envelope grid in
  `src/solprop/translate/general.py`. The step time extrapolated in §6.3 is by element
  count and is not a measurement, and the ratio of 1.7 is a count of transforms. None
  of this has had an AI review.
- 2026-12-08: John Travers reviewed the draft and instructed that SEP 57 be Accepted.
  The review raised the two points of the entry above. Status Accepted; review status
  Reviewed. What has had no AI review is accepted as it stands: the changes that answer
  the third review, and those of the entry above. The numbers of §4.2, §4.4 and §6.1
  are a prototype's, at one frequency at a time outside the package, and phase 1
  measures them again and decides Q1 and Q2 on them; a deviation goes in the phase
  report. References 3, 4, 5, 8 and 9 remain unread and algorithm 4A was checked
  against a preprint of reference 6 only, as recorded above. Part I is frozen.
- 2026-12-08: Corrected §4.4, §4.7, §5, §6.3 and V19 after an automated review (Codex)
  on #982. Its three comments were posted on the draft's first commit, and the drafting
  agent had not read them when the acceptance above was recorded. Each was checked and
  is right. The certificate of §4.7 was evaluated on the axis and at the profile's
  edge, where a radius taper at constant contrast changes nothing: it is now taken at
  every point, on the total variation along the path. The radial phases were stored
  for each distinct unit length, which grows with the saved planes: they are stored
  for one length at a time. A profile that is not round was not refused on a
  `RadialGrid`: it is. The corrections were made in the acceptance's pull request
  before it merged and have had no further review.
- 2026-12-08: John Travers read the three corrections of the entry above and
  re-accepted SEP 57 with them. Status Accepted; Part I is frozen as corrected.
- 2026-12-09: Implementation started on `feature/sep-0057-transverse-index-structure`.
- 2026-12-09: Phase 1 reported in Part II: Q1 and Q2 decided as proposed, on
  measurements inside solprop.
- 2026-12-09: Phase 2 reported in Part II.
- 2026-12-09: Phases 3, 4 and 5 reported in Part II; native's half of phase 5
  continues.
- 2026-12-09: Phase 6 reported in Part II; Q4 to Q6 decided, issues #990 to #994
  opened for what it did not measure or make.
- 2026-12-09: Phase 7 reported; Final; archived.
- 2026-12-10: Phase 6's report gains the one-thread rows, the precisions' transform
  times, the radial chunk budget and projection (#990 and #992 done in review, the
  node study excepted); the automated review's fourth round and the pull request's
  checks recorded in phase 7's.

### AI review — 2026-12-08

Reviewer: Opus 5.5 (AI). I read Part I against SEP 0, issue #371 and the code it names, on both backends. I re-ran all six prototype scripts and wrote my own small checks: the order of the 4A lattice, a scan of its gradient coefficient, the conserved form under the window, and the band edges at 600 nm and 2.1 µm. The native and device structure was traced with a delegated read of `native/`, and I spot-checked its main citations myself.

**R1. The lattice is second order, not fourth: V4 will fail as written**
§4.4, §7 V4, §10, Q1. Priority: high.

*Problem.* §4.4 says the error "falls as δ⁴" and that the prototype confirms the order. V4 expects a factor of 16 for each halving. With the routes' real operator $\mathsf K_z=\sqrt{k^2-k_\perp^2}$, the composition tends to second order.

The gradient term $\delta^2|\nabla U|^2/12k$ cancels only the paraxial part of $[U,[\mathsf K_z,U]]$, as the draft itself says. The non-paraxial part leaves an $O(\delta^2)$ error with a small coefficient.

*Evidence.* My own lattice (dense, one frequency, the same grid as the prototype), with planes every 31, 15.5, 7.75 and 3.875 µm. Error ratios for each halving, `LP01`–`LP05`:
- 31 → 15.5 µm: −2.5, 1.9, 2.8, 3.2, 3.4.
- 15.5 → 7.75 µm: 2.9 to 3.8.
- 7.75 → 3.875 µm: 3.7, 3.9, 3.9, 4.0, 3.9.

Without $\mathsf R$, and with an untruncated parabola, the picture is the same. If the flow is replaced by its paraxial form $k-k_\perp^2/2k$, the ratio is 16.0–16.1 at every spacing.

So the coefficients and sign of scheme 4A are right (see "Checked"), but the claim of fourth order is not, for this operator. The draft's own table already shows it: from 31 to 15.5 µm its ratios are 2.2 to 18, not 16.

In practice the residual is small. At 31 µm it changes the second difference of the spacings by about 0.05 rad/m, against −12.2. But it, and not δ⁴, sets the error at the proposed default spacing.

*Recommendation.*
- Restate §4.4: the leading δ² error is cancelled down to its non-paraxial part, and the residual is δ² times a factor of order the grid's $k_\perp^2/k^2$ on guided light.
- Rewrite V4 to expect a factor of 4 asymptotically, with the measured coefficient, or test fourth order only on a paraxial flow (a unit test of the composition alone).
- Alternatively, derive the next term of the double commutator and carry it in the stages (it is an operator, not a multiplication, but it is small), and show the order recovered.
- Fix the abstract's "composed to fourth order", and §10's argument for 4A over Strang. 4A still wins by a factor of 50–1000 at 31 µm.

**R2. §6.3's memory figures use the wrong copy counts; the use case does not fit as stated**
§6.3 rule 5 and the sizes paragraph (lines 521–541). Priority: high.

*Problem.* Rule 5 says `RungeKutta()` keeps "seven stage derivatives beside the state" and `LowStorageRungeKutta()` "three copies in all". From these the draft concludes that 256 × 256 "with three copies is 129 GB, at the limit of one 141 GB device".

*Evidence.* The manual and the code count otherwise. On a Cartesian grid `RungeKutta()` holds 13 state copies on `numpy_ref` and 15 on native, and the low-storage march holds 4–5 (`docs/guide/numerics/choosing-a-stepper.md:235-246`). Native allocates current, advanced, 7 stages, solution, error, residual, recycled, whole propagator, plus `transverse_` (`native/src/general/setup.cpp:141,252-257,305-316`).

The low-storage march reaches 3 only on a device with register C elided. An in-stage term forces C to be held (`native/src/general/setup.cpp:114-117`), and the remainder is an in-stage term, so it takes at least 4 on a device and 5 on CPU.

Consequences:
- At 256²: 43 GB × 4 = 172 GB, which does not fit.
- At 128² with the full time grid, `RungeKutta()` on native needs 10.7 × 15 ≈ 161 GB, which also exceeds an H200. Only the low-storage march (43–54 GB) fits.

*Recommendation.* Redo the table per march and backend from the ledgers (`src/solprop/backends/memory.py`, `GeneralWorkspace::memory_ledger`), including the remainder's scratch (R4). Say which march the use case must run on each device. Q5 then becomes a precondition for the Cartesian use case, not a phase-5 refinement.

**R3. The cost targets (1.4×, 1.2×) cannot be derived from the draft and leave out the largest new cost**
§6.3 "Targets", "Transform times". Priority: high.

*Problem.* The targets are said to be "the transform counts of §6.2 at the measured transform times (1.33 and 1.13)". §6.2 gives no count, and I could not reproduce 1.33. Four things are wrong or missing:
1. **The phase exponential is left out.** Forming $e^{-iwU}$ element by element, as rule 1 requires, is a transcendental per element per plane. The draft's own `cost.py` measures it: about 92 ms for one radial state, against 33–36 ms for the 200 × 200 Hankel product. So on the radial grid a plane costs more than a stage's transverse work. The trade-off (two stored phase arrays of state size against a recomputed sincos, or a recurrence along ω, since $U=k(\omega)u(\mathbf r)$) is not discussed.
2. **The radial factor of 6.3 is about 3.1.** The Hankel matrices are real and act on real fine-time samples. On bins they would act on 2 × 26 137 real columns, and 163 840 / 52 274 ≈ 3.1 (`native/src/general/trial_stage.inc:299-365`).
3. **The transverse transforms run over all bins, not the active ones.** The Cartesian scratch spans all `n_omega` bins (`native/src/general/setup.cpp:252-257`; 2-D batched transform at `:1489-1506`). The 0.7 s figure "at every active bin" understates the work by 40 961 / 26 137 ≈ 1.57.
4. **The radial remainder is one product, not a pair.** With Δ constant, $U=k(\omega)\,u(r)$ is separable. The remainder is then the column factor × $k(\omega)$ × one precomposed $n_r\times n_r$ matrix $F\,\mathrm{diag}(u)\,B$, the same pattern as `radial_absorber_matrix` (`src/solprop/backends/spatial.py:193-226`). §6.2's "pair of Hankel products" overstates it.

*Recommendation.* Tabulate, per route, the operations per stage and per plane: transverse transforms, time transforms, GEMMs, transcendentals and state-sized passes. Derive the targets from that table. Use the radial precomposition. State the policy for the phase (stored or recomputed) and its memory cost.

**R4. "One more forward transform" on the Cartesian stage is not what the stage allows**
§6.2 "Backends", §6.3 rules 1 and 3. Priority: high.

*Problem.* The draft says the Cartesian stage "already holds $E$ in real space at every frequency, so this is one more forward transform". It holds it only transiently.

*Evidence.*
- In native, each chunk's crop overwrites its points with the response spectrum (`native/src/general/trial_separable.inc:596-615`).
- `numpy_ref` likewise writes the polarisation into the same scratch (`src/solprop/backends/numpy_ref/source.py:431-449`).
- The in-stage collar therefore re-forms the input and pays its own inverse and forward pair (`native/src/general/trial_separable.inc:332-339,443-459`; `src/solprop/backends/numpy_ref/source.py:461-484`).
- The remainder cannot share the material pass's forward transform, because it needs a different column factor (obliquity × window, against the prefactor).

So the remainder costs either a collar-like pair or one forward transform plus a second state-sized volume: at 256² that is another 43 GB. Two further consequences:
- The device-only Kerr fast path `volume_kerr_` does a 3-D transform and never forms real-space $E$ for each frequency. Its faster order is switched off by an in-stage term (`native/src/general/setup.cpp:1508-1523`). A profile run loses that order, and probably the whole path.
- With no response at all, `_nonlinear_free` returns zero early (`src/solprop/backends/numpy_ref/source.py:426-427`). The remainder must be added to that test, as the collar was.

*Recommendation.* State which option is taken and its memory, and add it to rule 3 and the ledger. Say what happens to `volume_kerr_`. Give the remainder its own in-stage flag rather than overloading `absorber.in_stage` (`native/src/solprop_native/_lowering.py:426`), which also drives the low-storage exchange and `spatial_only_absorber_`.

**R5. Save planes, interpolated planes, step planes and the run's end off the lattice give a wrong field**
§4.4, §5 refusals, §6.2 "Translation" and "Driver". Priority: high.

*Problem.* The 4A unit approximates the true flow only at unit boundaries (even planes, after half the merged kick). Elsewhere the state differs from the true field:
- At an odd plane, or between planes, the state misses or over-applies a kick of phase up to about $\tfrac{4\delta}{3}k\Delta$, which is 3 rad at the core's edge for δ = 31 µm.
- The draft says this of Takahashi–Imada (§10) but not of its own scheme.
- §5 refuses only a fixed schedule whose steps miss the planes.

*Evidence.*
- `interpolate_planes` with `RungeKutta()` uses DOPRI5's dense output to observe save planes inside steps (`src/solprop/driver/settings.py:213-218`; native `native/src/march/rk_march.cpp:351-353`).
- `step_planes` saves the end of every k-th step, which can be an odd plane (`src/solprop/driver/settings.py:219-222`).
- The free route declares no hard kinks (`src/solprop/translate/free.py:243`), and hard kinks must be Φ-table edges (`src/solprop/translate/problem.py:1680-1688`). So the lattice needs a new kind of landing target in `StepTargets`/`landing` (`src/solprop/stepper/schedule.py:837,959`), the native `Policy`/landing (`native/src/march/adams_march.cpp:268-323`), `MarchPolicy` and its frozen fields, and `_check_schedule`.
- At 31 µm a metre is about 32 000 landings. If planes are applied on the host, each one is a host return.

*Recommendation.*
- Require save planes, snapshots, resume points and `z_end` on even planes, or apply a half-kick for output (save after half the even kick, then the other half).
- Refuse `interpolate_planes` and odd `step_planes`.
- Specify the native event that applies a plane inside the march, and record it in the contract.

**R6. §4.3's conservation statement is not true with the window**
§4.3, §4.4, V6, V7. Priority: medium.

*Problem.* "$\mathsf S$ is Hermitian, so $E^\dagger\mathsf K_zE$ is conserved" holds for the unwindowed generator. With the window $W$, the generator is $\mathsf K_z+\mathsf A U$ with $\mathsf A=1+W(k\mathsf K_z^{-1}-1)$, and $\mathsf K_z\mathsf A U$ is not Hermitian.

The form that is conserved is $E^\dagger(\mathsf K_z/\mathsf K_z\mathsf A)E$: the flux inside the window and the plain norm outside it. It is positive on propagating columns, so the map is stable. On evanescent columns, which the routes damp and to which they give zero admittance (`src/solprop/translate/spatial.py:744-756,808-811`), the plane's coupling is dissipative. Neither point is stated.

*Evidence.* Continuous windowed model, 6.2 mm. For a 10 µm beam the flux varies by 7e-12. For a 1.5 µm beam with 0.8 % of its power beyond the window edge, the flux varies by 2.0e-4, while the hybrid form varies by 6e-12. The prototype's 1.4e-12 is for a beam with no content beyond the window.

*Recommendation.*
- State the conserved form, and that the reported energy oscillates with a bound set by the power beyond the window. Noise, tight focusing, cut-off light and tilts all put power there.
- Make V6 and V7's tolerances depend on that power, and add a case with a narrow beam or a noisy launch.
- Correct the parenthesis in §4.2. The commutator is removed by the similarity $e^{G}$ with $G=-V/4k^2$, a multiplication in real space: the "field versus variable" factor $(k/k_{\rm loc})^{1/2}$. It is not what turns the plain norm into the flux. That comes from the $\mathsf K_z^{-1}$ in front of $\mathsf S$.

**R7. "Reproduces the spectrum to third order" overstates §4.2**
§1, §4.2 lines 249–255. Priority: medium.

*Problem.* The derivation shows agreement *through second order*, with an error of third order. It does not show agreement to third order. The prototype bears this out: form (4) errors (0.0002 … 0.25 rad/m) sit between the explicit second-order expansion (0.0002 … 1.39) and the third-order one (0.0000 … 0.014).

*Recommendation.* Write "agrees through second order in $V/k^2$; the error is of third order". Give the similarity explicitly ($G=-V/4k^2$, since $[G,\nabla_\perp^2/2k]=[\nabla_\perp^2,V]/8k^3$). Fix the stale cross-reference "§10 measures 2.5 µm" (line 295): it is §6.1.

**R8. The verification table has gaps and one ordering error**
§7. Priority: medium.

*Problem and recommendation, by test.*
- **V2:** the closed form must include the window. Columns beyond it see $\mathsf K_z+U$.
- **V4:** see R1.
- **V5:** a 10 µm beam puts about 0.14 % of its power beyond `LP07` (Gaussian overlap ratio ρ ≈ 0.39 against the 4.8 µm mode). That power is not guided. `LP05`–`LP07` also deviate from (2) by 0.26, 5.9 and 86 rad/m on this grid. The tolerance must include both, not only the lattice error.
- **V8:** state the slab ladder used on `LineGrid`.
- **V11** (phase 2) needs projection onto the grid's bound modes. `mode_amplitudes` arrives in phase 4. Say where the bound modes come from in phase 2.
- **V14 and V16:** there is no single "existing parity tolerance". Parity is per row, with rounding budgets in `tests/backends/free_rows.py:25-60`, `tests/parity_ladder.py` and the device envelope in `tests/bounds.py:124-133`. The plane and the remainder need budget rows, on a fixed schedule. An adaptive benchmark cannot be held to a per-evaluation bound.
- **Missing tests:**
  - a convergence test in δ with Kerr on, to qualify §4.4's commutation argument;
  - save planes and resume across the lattice (R5);
  - the collar's design check with a profile;
  - noise with a profile;
  - the red edge, where 94 of 200 radial columns are evanescent at 2.1 µm;
  - a lossy (complex) index, where $U$ is complex and the plane changes amplitude (the exponent budget, `src/solprop/translate/problem.py:1158`, bounds only $D$).

**R9. Interface inconsistencies**
§2, §5, §7 V1, §9. Priority: medium.

*Problem.*
- **Zero contrast.** `contrast` is "in (0, 0.01]" (line 404), yet "a run whose profile has zero contrast is the run without a profile" (line 430), and V1 runs zero contrast.
- **The limit is named two ways.** §2 says "a contrast of at most 0.02" (that is 2Δ); §5 says `contrast` ≤ 0.01 (Δ).
- **`from_law(law, radius)` cannot declare "one fibre".** `PowerLawPermittivity` describes only the core (`src/solprop/modes/graded_index.py:127-160`). The provider's cladding is a separate `exterior` law: the prototype had to write its own scaled law to match $\varepsilon_{\rm ref}(1-2\Delta)$. The axis material is a `PermittivityLaw`, not the medium's `GlassIndex`.
- **The default integrator.** A profile run takes `RungeKutta()` where the radial default is `Multistep()` (`src/solprop/driver/defaults.py:376-401`), against the manual's rule that defaults never depend on physics (`docs/guide/numerics/choosing-a-stepper.md:27`). This is Q3, which must be decided before acceptance.
- **The frame.** Guided light's group delay differs from the bulk frame by about $\epsilon g/2$, about 2 ps per metre for `LP01`. This is not discussed, against a 40 ps window.

*Recommendation.* Accept zero (or drop V1's form). Name the limit once. Take a `GradedIndexProvider` (or check its exterior) in a `from_provider`, or document what must match. Say how the frame is chosen.

**R10. Device and node rules are not tied to the build**
§6.3 rules 4–6, targets. Priority: medium.

*Problem.*
- **Benchmark names and sets.** There is no "standard suite": SEP 38 replaced it with the tracking set and named sets in `benchmarks/registry.py` (`docs/dev/benchmarking.md:20-46`). Short windows belong in the `sep47` set. A `grin_nonlinear` case already exists on the modal route.
- **The device-only path** `volume_kerr_` (R4) is not mentioned.
- **The time-transform chunk.** It is sized from a quarter of free device memory (`native/src/solprop_native/_device.py:75-123`, rule 4 confirmed), and the remainder's scratch must enter that inventory (`src/solprop/backends/node_chunk.py`).
- **Where planes go natively.** A plane fits in `GeneralWorkspace::finish` (`native/src/general/trial_finish.inc:877-901`). It must clear the kept stage there, as `set_collar_quiet` does (`native/src/march/engines.cpp:293-299`).
- **First-same-as-last.** Under the default split-step scheme native already takes no first-same-as-last on these routes (`native/src/general/trial_adams.inc:3461-3463`), so Q4's cost is nil by default.
- **The device phases conflict with SEP 0.** SEP 0 §7 says device qualification follows backends.md "later and in one pass". The draft puts device builds in phase 5, so either justify the exception or move them.
- **The CPU targets are undefined.** "Production width" and "an 18-core and a larger node" have no named machine, thread count or affinity, and no derived target for scaling.

*Recommendation.*
- Register the benchmarks in a named set, with names that do not collide.
- Make "device equals CPU" a parity-ladder row.
- Give a scaling target derived from the transform count, for example the fraction of the stage that is batched over bins or over points.
- Name the reference machines and widths as `docs/dev/benchmarking.md` requires.

**R11. Option B and the prototype's limits**
§6.1, §4.4 closing paragraph. Priority: low.

*Problem.*
- **Option B was measured on a different model and march.** It used fixed-step classical RK4 on the "W + C" model (`proto_step.py`, section 3), not form (4) under solprop's adaptive DOPRI5. The numbers (1.8 and 0.11 rad/m) reproduce, and the conclusion probably stands.
- **The lattice table rests on more than "one frequency".** It integrates $\mathsf R$ exactly between planes (dense `expm`), uses a hard wall with no collar and no evanescent clamp, and takes the gradient from `np.gradient` across the kink. The prototype cannot run beyond max $k_r/k=1$: `sqrt(k² − k_r²)` gives NaN at 2.1 µm.

*Recommendation.* Say so beside the tables, and run phase 1's repeat across the band with the routes' evanescent treatment. My band-edge check is under "Checked".

**R12. Scope against #371**
§2, §3. Priority: low.

*Problem.* The draft takes over #371, but #371's examples (a gas jet's density profile, a thermal lens) do not have the form $\varepsilon_{\rm ref}(1-2\Delta f)$ with constant Δ, and a gas is not the use case. The 3D-UPPE solver named in #371, which splits the index in the same way, is not discussed as prior art.

*Recommendation.* Leave #371's remaining use cases in a follow-up issue. Add a line on prior split-step graded-index solvers.

**Checked and found correct**

- **§4.2 table:** reproduced. Form (3) gives 0.76, 5.34, 14.52, 28.33, 46.80, 70.20 and 101.53 rad/m; form (4) gives 0.0002, 0.0034, 0.0148, 0.040, 0.085, 0.154 and 0.246.
- **§4.2 derived numbers:** second difference +4.6 against −12.2, and the factor of 1.6. The ladder agrees with $\mathsf M^{1/2}$ to 0.006 rad/m for `LP01`–`LP04`.
- **§4.1 constants:** $z_p$ = 0.616 mm, $k\epsilon^2$ = 12.2 rad/m, $k\Delta = 7.5\times10^4$ rad/m, ‖R‖ ≈ 1.9 × 10³ rad/m.
- **§4.4 table:** every row reproduced, including Strang. The beam figures reproduced: 2.81e-4 and 1.28e-3 of the norm, and energy variations of 9.1e-9 and 1.95e-7. Eigenvalues lie on the unit circle to about 1e-14.
- **The 4A coefficients and sign,** checked independently:
  - From the BCH identity with $A=-i\mathsf K_z$, $B=-iU$ and the paraxial kinetic term of "negative mass" $-k$: $\tilde U=U+\delta^2|\nabla U|^2/12k$ for interval δ.
  - Numerically: with a paraxial flow the scheme is exactly fourth order (ratio 16.0).
  - Scanning the coefficient over 0, 0.5, 1 and 2 times the draft's value: only 1 removes the leading δ² term. 0 and 2 give ±7.1 rad/m at 31 µm.
  - The weights δ/3, 4δ/3 and the half end planes are right. All are positive.
- **The local-wavenumber identity** $2n_{\rm ref}(n-n_{\rm ref})$. The commutator is a similarity to second order.
- **The window keeps the spectrum real:** no imaginary eigenvalues.
- **Band edges.** At 600 nm and 2.1 µm, with evanescent columns damped, form (4)'s error stays below 0.3 rad/m. The 4A error at 31 µm is about 0.4 rad/m or less on bound modes, except `LP04` at 2.1 µm, near its cut-off (1.9 rad/m).
- **§7 provider finding:** −1.53 … −93.4, −0.68 … −41.6 and −0.17 … −10.4 rad/m. It scales as the square of the element count, and the second difference is −30.6.
- **Commutation estimate:** at most 0.36 µm of glass and a delay of 1.8 fs per odd plane at 31 µm. A position-dependent delay commutes with responses that are local in space.
- **GPI sideband:** 125 THz from $z_p$ and $\beta_2$ ≈ 16.5 ps²/km. Reference [1] reports 123.5 THz (checked in the group library).
- **Grid sizes:** 40 961 bins, 26 137 active and 163 840 fine samples, from `FieldGrid.from_limits`. One copy is 0.13, 10.7 and 43 GB.
- **Code claims:** the radial operator is stored dense; the radial stage applies Hankel matrices on fine time rows; the Cartesian transverse transforms come before the time transforms; the collar's names and paths, `_check_spatial_collar_stability`, `ThinLens`, `ModalGuide`, one azimuthal order per provider, `SpatialPulse` displacement and tilt; and `numpy_ref` recomputes the first stage.
- **Transform timings** in `cost.py`: re-run on a different machine, they come out within a factor of 1.4.

**Could not check**

- **References [5] and [6]:** I verified the scheme independently, not against the text.
- **The vector term for this fibre:** I did not compute it either.
- **Measured performance:** no native or device build was run, and no benchmark was timed on a large node or a GPU.
- **Native statements:** those beyond the spot-checks above come from a delegated read of `native/`. I spot-checked `volume_kerr_`, the first-same-as-last condition, the free route's hard kinks and the tracking set.
- **The code-size estimate** of §6.5.

**Verdict**

The model is sound and well chosen:
- The local-wavenumber form is a real improvement on #371's first-order source.
- The lattice with an in-stage remainder fits the marches' structure.
- The prototype's numbers reproduce.

The draft is ready for the author's reading, but not for acceptance. Three things stand against SEP 0's criteria:
- **The theory is not complete as stated.** The lattice is second order (R1), and the conserved form is not the reported flux once the window is applied (R6).
- **The verification plan has a test that will fail** (V4), and tolerances that ignore the cladding and the window (R8).
- **Q3 is open** and must be decided before acceptance.

§6.3, which the author asked to carry the performance design, needs the most work before it can guide an implementation:
- its copy counts, cost model and transform accounting are wrong, and the targets are not derivable (R2–R4);
- it does not engage with the device fast path, the native in-stage flags, landing, or the benchmark registry as they exist (R5, R10);
- the use case, as sized, does not fit one H200 under either march at 256², nor under `RungeKutta()` at 128².

None of this is fatal to the approach. The fixes are a re-derivation of the order and a per-route operation table, plus the landing and output rules.

### Response to review — 2026-12-08

Each finding was checked against the code or recomputed before it was acted on.

- **R1 (the lattice's order).** Taken. The drafting agent's own convergence test, made
  before the review returned, gave the same factor of about three for each halving.
  §4.4 now states the order as the review does, the abstract no longer says fourth
  order, V4 tests fourth order on a paraxial flow and the measured table on the routes'
  flow, and §10 gives the plain splitting's and the remaining double commutator's
  places.
- **R2 (state copies).** Taken. §3 quotes the manual's counts, §6.3 has a table by grid,
  time grid and march, and it says which cases fit one device. Q5 says what is run
  until the largest case fits.
- **R3 (the cost targets).** Taken. §6.3 has the table of operations per evaluation and
  per plane, the targets are rederived from it (1.35 radial, 1.45 Cartesian), the
  forming of the phases is a rule with a measured cost and a question (Q6), the factor
  for the radial reordering is 3.1 over the active bins and two over all, the
  transverse transforms are counted over all bins, and the radial remainder is one
  precomposed product.
- **R4 (the Cartesian remainder).** Taken. §3 says the stage does not keep the field in
  real space. §6.2 gives the remainder a pass of its own, as the collar has, with the
  scratch-array form as Q4, its own in-stage flag, the device's envelope Kerr path and
  the early return of `_nonlinear_free`.
- **R5 (planes off the lattice).** Taken. §4.4 says where the state is the field and
  measures how far it is from it elsewhere; saved planes, resume points and the end
  are unit boundaries, `interpolate_planes` and `step_planes` are refused, and §6.2
  names the landing targets and the native event. V16 tests it.
- **R6 (conservation with the window).** Taken. §4.3 states the conserved form, the
  bound and the review's measurement, and the evanescent and lossy cases; V6 has a
  narrow beam. §4.2's sentence about the commutator is corrected with the review's
  $G$.
- **R7 (third order).** Taken, with the cross-reference.
- **R8 (verification).** Taken, each point. V11 moves to phase 4, where the projection
  exists. V5's reference is a dense exponential formed in the test. V7 carries the
  order with a Kerr term. V16 to V18 are new.
- **R9 (interface).** Zero contrast is admitted and the limit is named once, as
  $\Delta \le 0.01$. `from_law` becomes `from_provider`, which checks the exterior.
  The default integrator stays Q3, for the author. **The frame is not taken.** The
  group delay of a mode of (2) differs from the medium's at second order, by
  $\epsilon^2 g^2/8$, because $k\epsilon$ does not depend on frequency: 1 fs/m for
  `LP01`, not 2 ps/m. §4.1 now says so.
- **R10 (device and node rules).** Taken. The benchmarks are a named set with names
  that do not collide; the device's fast path, the chunk inventory, the place of a
  plane in the native march and first-same-as-last are stated; the exception to
  SEP 0's device policy is stated as the author's instruction; the machines are those
  of `docs/dev/benchmarks.md`. For scaling over threads the SEP records the speed-up
  and the share of a step that is batched, and sets no target, because none can be
  derived before the kernels exist.
- **R11 (the prototype's limits).** Taken, in the last paragraph of §4.4 and in §6.1.
- **R12 (#371).** Changed by the author's addition: a gas whose density varies is now in
  scope (§4.8), so #371's examples are covered. The drafting agent did not find a
  three-dimensional solver named in #371. §10 has a line on split-step methods for
  graded-index fibres.

### AI review — 2026-12-08 (second)

Reviewer: Opus 5.5 (AI). I read Part I and the Part III response against SEP 0, issue #371, the code and the manual it names, and the time-dependent derivation (equations 20–21) in a preprint of reference 6. I re-ran `proto_band.py`, `proto_midplane.py` and `proto_kerr.py`, ran a copy of `proto_band.py` at 600 nm, and wrote two small checks of my own: algorithm 4A on a radius taper against a fourth-order Magnus reference, and the gas medium's construction and frame.

**S1. Resume points and in-run statistics can fall inside a unit, where the state is not the field**
§4.4 "Units, outputs and statistics", §6.2 "Driver", §9, V16. Priority: high.

*Problem.* §4.4 makes every saved plane, resume point and the fibre's end a unit boundary. It says statistics are read at unit boundaries. Two existing mechanisms place records elsewhere, and the draft handles neither:
- **Running checkpoints.** A snapshot writes a resumable running checkpoint at the next accepted step's end, between saved planes. On a lattice that point is mid-unit half the time. An adaptive march that lands on planes can also stop between planes. A resume from there starts a fresh unit from a state that has the middle phase and lacks the closing one. The deviation from the field at a mid-unit plane is 0.55 % at 31 µm and 2.2 % at 62 µm (reproduced, below), against 0.02 % at a boundary. Nothing in the record says where in the unit the state is.
- **Statistics.** They are recorded at every accepted step. §6.2 says "the boundary monitor and the statistics are unchanged; statistics are taken at unit boundaries", which contradicts itself. A statistic at a unit boundary also needs the merged phase split in two, which §4.4 provides only at saved planes. That costs one more plane, a pair of transverse transforms, per unit, and §6.3's count leaves it out.

*Evidence.*
- A snapshot "is serviced at the next accepted endpoint" (`docs/guide/results/output.md:563`).
- A running checkpoint is "taken between saved planes", and resume continues from it (`docs/guide/results/resuming.md:266-275`).
- A statistics row is recorded at every step (`docs/dev/benchmarks.md:178`).
- V16 tests resume only at a saved plane.

*Recommendation.*
- Service snapshot and interrupt checkpoints only at unit boundaries, with the merged phase split, or refuse them with a profile. Alternatively, record the position within the unit and which phases have been applied, and resume from that.
- Say which accepted steps produce statistics rows, and how the split phase is formed for them. Add its cost to §6.3.
- Extend V16 to a snapshot, an interrupted run and a resume from each.

**S2. A profile that varies along z has no way into the kernels as §6.2 and §6.3 describe them**
§4.7, §4.8, §6.2 "Translation" and "Backends", §6.3 rules 1 and 4. Priority: high.

*Problem.*
- **The geometry is one record.** `transform.geometry` is one frozen record of per-node arrays with no z, and native copies it to the device once at setup. §6.2 puts "the shape and the squared gradient … at each plane's position" beside it.
- **Storing every plane does not scale.** For a metre of the use case's taper at z_p/20 locally, that is roughly 50 000 planes. At 128 × 128 points it is about 13 GB of factors, and about 52 GB at 256 × 256.
- **Evaluating on the host breaks rule 4.** `DensityProfile` and the `TransverseProfile` protocol are callables of the points and z. Calling them per plane on the host contradicts rule 4 and "a run is not returned to the host for a plane".
- **The radial shortcuts lapse.** On the radial grid, rule 1 stores the plane phases and §6.2 precomposes the remainder as one matrix $F\,\mathrm{diag}(u)\,B$. Both become per-plane quantities once the profile varies.
- **The gas remainder is not one product.** For the gas, $U=(\omega/c)(\sqrt{1+\chi(\omega)s}-1)$ does not separate into $k(\omega)u(\mathbf r)$. §6.2 says only what happens "where the contrast does not depend on frequency".

*Evidence.*
- The geometry's fields are frozen and have no z (`src/solprop/translate/spatial.py:114-125`).
- Native lowers the collar rate once (`native/src/solprop_native/_lowering.py:541`) and copies it once (`native/src/general/setup.cpp:1097`).
- The radial absorber matrix is precomposed once (`src/solprop/backends/spatial.py:193`).

*Recommendation.*
- Lower `PowerLawProfile` parametrically: $a(z)$ and $\Delta(z)$ per plane in the run request, with the shape and its gradient formed in the kernel.
- Tabulate a callable profile on a z grid with declared variation, as `ZProfile` paths are, or restrict callables to profiles that are constant in z.
- State the radial cost when phases are formed per plane: one sine and cosine per element, about 92 ms per state by the first review's measurement. State the gas remainder's form, either a pair of Hankel products or a two-term separable expansion.
- Add all of this to the operation and memory tables.

**S3. §4.8: the reason given for a vacuum reference does not hold, the choice has costs the draft does not count, and the interface sketch does not run**
§4.8, §5, V22. Priority: high.

*Problem.*
- **The reason given does not hold.** The local-wavenumber form needs no vacuum reference for $s$ to be zero. With the gas at a reference density $\rho_{\rm ref}$, $U=(\omega/c)(\sqrt{1+\chi s}-\sqrt{1+\chi_{\rm ref}})$ is finite at $s=0$, like the fibre's negative $U$.
- **The frame.** The frame becomes vacuum's ($\beta_1$ is taken from the medium's index, `src/solprop/spatial.py:459-482`). I computed 0.87 ps/m per bar of argon at 800 nm against the gas's group velocity, 8.8 ps/m at 10 bar. That is negligible in a jet, but not in the long Cartesian cell offered as an answer to #206.
- **The operator for uniform gas.** The ordinary route's exact $\sqrt{k^2n^2-k_\perp^2}$ is replaced by the windowed $\mathsf K_z+\mathsf A U$. §4.4 and Q2 define the window from "the guide's numerical aperture", which a gas does not have. Outside the window the error is about $\theta^2U/2$, and with no window at all $\mathsf R$ grows without bound towards grazing columns.
- **Normalisation.** The launch, the noise, the prefactor and the admittance all move by $n-1$.
- **The interface.** §5 sketches `SpatialMedium("Ar", profile=…).at_density(rho0)`. A gas without `pressure=` is refused at construction, and `at_density` is a sampling method that refuses a multi-component mixture.
- **Contradictions.** §5's rule "the medium's own index is the index on the axis" contradicts the vacuum reference. V22 says "on vacuum" while §4.8 has the medium name the gas.

*Evidence.*
- `SpatialMedium("Ar")` raises "a gas fill needs its pressure" (run; `src/solprop/spatial.py:245-250`).
- `at_density` refuses a mixture (`src/solprop/spatial.py:365-369`).
- `SimulationSettings.density` is refused beside a gas or a mixture (`src/solprop/driver/settings.py:246-250`).
- U is 2.0 × 10³ rad/m at 1 bar of argon (computed), which confirms "some 10³".

*Recommendation.*
- Take the gas at $\rho_0$, or at the background density, as the reference. Then the frame, operator, prefactor, admittance, launch and noise are the ordinary route's, and V22 becomes a bit-identity check like V1.
- If vacuum is kept, define the window for a density profile, state the frame and how to override it (`Frame` has fixed overrides), and bound the $n-1$ neglect by refusing it above a pressure.
- Write the interface as `SpatialMedium("Ar", pressure=p0, profile=DensityProfile(shape))` and say how a mixture is scaled.

**S4. §4.8: scaling the source by s is right for the responses checked, but the draft misses parts of the code it touches and V23's tolerance is wrong**
§4.8, §6.2 "Backends" and "Driver", §9, V23. Priority: medium.

*Problem and evidence.*
- **Linear in density, so scaling is exact (checked):**
  - Kerr: `density * EPS0 * chi3` (`src/solprop/nonlinear/responses.py:363`).
  - Dispersive Kerr: its filter depends on the composition only (`responses.py:650-654`).
  - The plasma's free current and loss (`responses.py:1306-1308`).
  - The envelope plasma (`src/solprop/nonlinear/envelope_plasma.py:686-687`).
  - The held-current source, which is formed per node and is linear in the current.
- **Raman.** The existing code evaluates density-dependent dephasing at each stage's density (`src/solprop/backends/numpy_ref/source.py:806-821`). It refuses H2's density-shifted lines along a gradient unless `raman_shift="reference-density"` is named (`src/solprop/nonlinear/optmat_raman.py:18-20,275-293`). §4.8 freezes the line at $\rho_0$ without this policy. V23 with a Raman response will then differ from the pressure path, which evaluates dephasing at the local density.
- **Statistics.** The electron density "is what a run reports as a statistic" (`responses.py:1181`). With a profile it must be multiplied by $s$ at each point. §6.2 says the statistics are unchanged.
- **The kernel contract.** The per-point density factor is a new input to the stage, a fourth contract addition. §6.2 and §9 count three.
- **The device's envelope Kerr path** has no chunk loop to multiply in (`native/src/general/setup.cpp:1510-1523`).
- **V23's tolerance.** The certificate bounds the backward wave, which both models drop. The two models actually differ by:
  - the pressure path carrying the physical field with $\sqrt{Y_z(z_0)/Y_z(z)}$ transport (`docs/guide/free-space/flux.md:177-197`), against a vacuum-normalised variable;
  - the $n-1$ terms;
  - the frame;
  - Raman dephasing;
  - the lattice error in z.
- **No certificate on the profile path.** The pressure path refuses a z-path beyond its certificate's budget (`flux.md:242-261`), while the profile path admits the same density variation with no bound.

*Recommendation.*
- Apply the Raman shift and dephasing policy to $s(\mathbf r,z)$, or refuse density-dependent Raman lines beside a `DensityProfile`.
- Scale the electron-density statistics by $s$.
- Count the density factor in the contract, and say what happens to `volume_kerr_`.
- Rederive V23's tolerance from the list above, and run it without Raman or with dephasing held equal.
- Apply the certificate, or a stated reflection bound, to the profile's z-variation.

As to size: these items, together with S2 and S3, are more than "a multiplication in a loop that exists" (§10). Phase 6 is workable, but §4.8 needs these items before acceptance or should be split off as the draft allows.

**S5. §6.3 has the wrong device list and leaves an implementer several gaps**
§6.3. Priority: medium.

*Problem and evidence.*
- **Three devices, not two.** The recorded hardware has three devices: an A40 of 48 GB, an H200 of 141 GB and an MI325X of 256 GB (`docs/dev/benchmarking.md:192-202`). §6.3 says "its two devices", and its statements about what fits are about the H200 alone.
  - On the MI325X, `RungeKutta()` at 128 × 128 on the full time grid (161 GB) fits.
  - On the MI325X, the low-storage march at 256 × 256 (172–215 GB) may fit, depending on the chunk buffers.
  - On the A40, no Cartesian case on the full time grid fits.
- **No large CPU node.** The largest recorded node has 36 threads (`docs/dev/benchmarks.md:89-91`). "The full width of the largest node" and "a CPU node of several hundred gigabytes" name no machine, so the author's large-node requirement has no reference machine.
- **Device targets are not derivable.** The targets come from CPU orientation times. It is not said whether 1.35 and 1.45 apply on a device, where transforms and sines and cosines cost differently.
- **Rule 3 against §9.** Rule 3 proposes reordering the radial stage onto the bins. If adopted for every radial run, it changes runs without a profile at rounding level, against §9's "unchanged, bit for bit".
- **The radial memory row.** It uses the Cartesian count of 15 copies. I did not verify the radial ledger. It also omits the two or three stored phase arrays of rule 1.
- **The low-storage schedule.** The march needs a user schedule that matches a lattice laid out by translation, and no helper is named.
- **Also missing:** where the remainder's scratch lives on a device; the cost of statistics at unit boundaries (S1); and per-plane factors for a taper (S2).

*Recommendation.*
- Correct the device list and say what fits on each device. Name a large CPU node, or drop the claim.
- State whether the targets hold on devices, or record device ratios without a target.
- Make the radial reordering a separate change, judged by the benchmark rules and released with a note.
- Count the radial stored phases. Provide the lattice's schedule to `LowStorageRungeKutta()`.

**S6. §4.7 is correct in its central claim but under-specified**
§4.7, §4.3, §4.4, §6.2, Q2. Priority: medium.

*Problem.*
- **The window along z.** The conserved form is $E^\dagger\mathsf A^{-1}E$. It is a constant form only if the window $W$ is fixed along z. A `contrast` given as a `ZProfile` changes the numerical aperture, and Q2 sets the window from it.
- **Units.** §4.4 lays out "equal units" between saved planes, while §4.7 spaces planes by the local ray period.
- **The remainder's z.** Whether the remainder in the stages takes the profile at the stage's z or at the interval's centre is not said. My check shows either works.
- **The collar check.** It exponentiates a z-constant generator by eigendecomposition on the radial grid (`src/solprop/translate/collar_check.py:186-200`). With a taper it must march.
- **Reflection** is neglected with no bound (see S4).

*Evidence.* My check is a dense model at one frequency on the prototypes' grid: a radius taper from 26 to 18 µm over 1.98 mm, with a fixed window, launched in the entrance LP01. Field error against the Magnus reference (self-consistent to 8 × 10⁻¹⁰):
- Each plane at its own z: 1.0 × 10⁻³, 4.1 × 10⁻⁵ and 6.1 × 10⁻⁶ at 62, 31 and 15.5 µm. That is the static lattice's behaviour, steep and then tending to second order.
- Every plane of a unit at the unit's centre: 2.1 × 10⁻³, 4.3 × 10⁻⁴ and 1.1 × 10⁻⁴, second order and about ten times worse at 31 µm.
- The remainder frozen at the interval's centre: indistinguishable from integrating it along the interval.
- $E^\dagger\mathsf A^{-1}E$ was constant to 1.2 × 10⁻⁷, 8.6 × 10⁻⁹ and 8.5 × 10⁻¹⁰. The residual is my integration of $\mathsf R$.

*Recommendation.* Fix the window at the largest numerical aperture along the path. Allow unequal units. State the z at which the remainder is evaluated. Make the collar check march when the profile varies.

**S7. V20's reference is the manual's example as written, which is not converged**
V20, §5 `from_provider`, `mode_amplitudes`. Priority: medium.

*Problem.* The manual's taper exists and matches V20's description: Δ = 0.005, 25 to 22.5 µm over 1 mm, two `LP` channels, at 1.03 µm (`docs/guide/waveguides/moving-modal.md:149-159`). It uses `elements=32` and `extent=2.0`. By #980 the provider's error at 32 elements is about four times its 64-element error, which for the fibre of §2 was already −13.8 rad/m for `LP02`. The converted amplitude is only about 1.1 % at 1 mm (`moving-modal.md:229-230`), so its phase and size are sensitive to the beat error.

Also missing:
- whether `mode_amplitudes` projects onto the exit geometry's modes;
- whether `from_provider` carries a provider's radius path, so that both runs declare one taper.

*Recommendation.* Raise `elements` and `extent` in V20 and derive its tolerance from #980's scaling. Specify projection at the plane's own z for a moving guide, and `from_provider` for a radius path.

**S8. The seam changes are not tied to the phases that make them**
§6.2 "The kernel contract", §9, §11. Priority: low.

*Problem.* `numpy_ref` consumes the same problem and request, so the frozen tables (`tests/backends/test_driver.py:830-871`) change in phase 1, not phase 3. Phases 5 and 6 change them again: per-plane factors, and the density factor. SEP 0 §7 asks the SEP to name the phase of each seam change (see also `AGENTS.md:219-221`).

*Recommendation.* Name each phase's seam changes and release notes.

**S9. Verification gaps by phase**
§7, §11. Priority: low.

*Problem.*
- V13 is assigned to phase 1, but its refusals include the Cartesian aperture rule and `Multistep()` with a profile, which arrive in phase 2, and `DensityProfile` on a glass, which arrives in phase 6.
- No V item runs a taper or a gas on a device, although phase 7 builds "the device builds of the new kernels".
- §4.4's Kerr measurement is at one frequency, where a Kerr term commutes with $U$ trivially. It cannot test the argument it supports, that a plane's frequency-dependent delay commutes with the responses. With Kerr on, the convergence ratios also drop from 3.5 and 3.0 to 2.9 and 2.5.

*Recommendation.* Split V13 across phases. Add device parity rows for the taper and the gas. Say that V7 is the test of the delay argument.

**S10. The response to R12 is wrong: #371 names a solver**
§10, Part III. Priority: low.

*Problem.* #371 says: "Other codes take this route, such as 3D-UPPE, which splits a transversely varying index between a homogeneous spectral operator and a physical-space residual". The response says no such solver was found.

*Recommendation.* Cite the published description of that solver in §10, as SEP 0 §7 allows for literature.

**S11. The sign convention is not the documented one, and the departure is not stated**
§4. Priority: low.

*Problem.* §4 writes a forward wave as $e^{-ik_zz}$ and calls this "solprop's sign convention". That is the FFT convention used inside the seam. `docs/dev/conventions.md:24-35` requires the optics convention in "every physical expression in the documentation". SEP 0's acceptance criterion asks for the theory in those conventions, or the departure stated where it occurs.

*Recommendation.* Say that §4 uses the internal convention and why, or convert it.

**Checked and found correct**

- **The frame (R9, rejected).** With $\beta=k\sqrt{1-x}$, $x=\epsilon g$ and $k\epsilon$ independent of frequency, $\partial_\omega\beta/k'=(1-x/2)/\sqrt{1-x}=1+x^2/8+O(x^3)$. That gives 0.87 fs/m for `LP01` and 0.15 ps/m for `LP07`. The rejection is right; the first review's 2 ps/m is the phase-index difference $\epsilon g/2$.
- **Algorithm 4A for a potential varying along the evolution axis.** In the preprint of [6], equation (20) evaluates each potential at the sum of the kinetic steps to its right. Equation (21)'s gradient term is unchanged, because $[V,[D,V]]=0$. The weights $\delta/3$, $4\delta/3$ and $\delta^2/12$ match for a unit of $2\delta$. The argument still holds when the march's own flow varies along z, provided the march integrates it in order, and S6 confirms this numerically.
- **Prototype numbers reproduced:**
  - `proto_band.py` at 2.1 µm: 4 bound modes, model error at most 0.13 rad/m, lattice error at 31 µm of 0.004, 0.071 and 0.17–0.24 rad/m, and 2.8 or 3.6 rad/m for the mode nearest cut-off.
  - At 600 nm (copy): 13 bound modes, model error at most 0.54 rad/m, lattice error at most 1.51 rad/m at 31 µm. "Below 1.5" is marginal.
  - `proto_midplane.py`: 2.0 × 10⁻⁴ and 7.8 × 10⁻⁴ at unit boundaries; 5.5 × 10⁻³ and 2.2 × 10⁻² at mid-unit after half the phase.
  - `proto_kerr.py`: 1.58 × 10⁻⁴ with Kerr and 1.38 × 10⁻⁴ without, at 31 µm.
- **R1 to R8, R10 and R11 are carried out** as their responses say, except the device count (S5) and the snapshot and statistics points (S1).
  - The state-copy counts match `docs/guide/numerics/choosing-a-stepper.md:242-246`.
  - Native takes no first-same-as-last under the default split-step collar (`native/src/general/trial_adams.inc:3461-3463`).
  - `volume_kerr_` loses its order beside an in-stage term (`native/src/general/setup.cpp:1520-1523`).
  - Both marches pass through `GeneralWorkspace::finish` (`native/src/march/low_storage.cpp:218`, `engines.cpp:217`).
  - The cited names exist at the cited places.
- **§6.3 arithmetic.**
  - Memory: 0.13, 1.6, 6.4, 10.7 and 43 GB per copy, times 15 and times 4–5.
  - Transforms: 14 → 30 (or 23) per Cartesian step; 9 half-size products against 14 on the radial grid (≤ 32 %).
  - Step times: 48, 65 and 58 s from the orientation times.
  - Sines and cosines: 17 s a plane at 25 ns an element.
  - Option D: 17 GB.
- **Benchmarks.** The `sep57` registration is feasible as described: named sets, `step=` for a fixed schedule, widths `1` and `production`, and `--device`.
- **The slab ladder of V8,** and `PowerLawPermittivity`'s form, $\varepsilon_{\rm axis}(1-2\Delta\rho^p)$, against what `from_provider` checks.

**Could not check**

- **The published version of [6]:** only the preprint was read.
- **Performance:** no native or device build was run, and no `cost.py` timing was repeated.
- **The native radial memory ledger.**
- **The vector term** for this fibre.
- **The TDSE response's dependence on density,** beyond its declared density path.

**Verdict**

The core model and lattice are sound, the response carried out most of the first review correctly, and the frame rejection is right. §4.7's central claim also holds, by the paper and by my check. The draft is ready for the author's reading, but not for acceptance.

Before acceptance:
- the lattice must be reconciled with snapshots, interrupts and per-step statistics (S1);
- the route by which a z-varying or callable profile reaches the kernels must be designed, since without it the taper and the gas cannot run on a device as §6.3 requires (S2);
- §4.8's reference choice, interface, Raman policy, statistics and V23 tolerance must be settled, or the gas split off (S3, S4);
- §6.3 must be corrected for the three recorded devices and a named large node (S5).

Q3 is still open, and SEP 0 also requires a human review, the tracking issue and the draft pull request, none of which exists yet.

### Response to the second review — 2026-12-08

Each finding was checked against the code or the manual before it was acted on.

- **S1 (checkpoints and statistics inside a unit).** Taken. §4.4 now says what each
  kind of record does on the lattice: saved planes and snapshots at unit boundaries, a
  running checkpoint anywhere with its position and phases recorded, statistics rows
  at unit boundaries only, read between the halves of the phase at one more forward
  transform a unit. §6.2, §6.3, §9 and V16 follow.
- **S2 (how a varying profile reaches the kernels).** Taken. §4.5 admits two lowered
  forms, a power law with two numbers for each plane and a sum of products with its
  coefficients for each plane, and no general callable. The interface, the
  translation, rule 1 and the radial remainder follow; the gas's remainder is two
  products.
- **S3 (the gas's reference).** Taken. The reference is the gas at the medium's own
  pressure, so a uniform density is the ordinary run and V22 is a bit identity. §4.8
  states the frame, the window and the neglected $n - 1$ terms, and the interface
  sketch takes a pressure.
- **S4 (the gas's responses).** Taken. §4.8 names the Raman policy, the statistic, the
  device's envelope path and the fourth addition to the contract; the reflection bound
  applies to the density's variation; V23's tolerance is rederived and run without a
  Raman response. The review's judgement of the gas's size is recorded as Q8.
- **S5 (devices and nodes).** Taken. §6.3 has the three recorded devices and what fits
  each, says that no recorded CPU machine is large and asks which node (Q7), keeps the
  two targets for the CPU build and records the device ratios without one, makes the
  radial reordering a change of its own, notes what the radial memory row leaves out,
  and gives the low-storage march the lattice as its schedule.
- **S6 (the taper).** Taken. §4.7 fixes the window along the path, allows unequal units,
  puts the remainder at the interval's centre, makes the collar check march, bounds
  the reflection by the certificate, and quotes the review's measurement.
- **S7 (V20).** Taken. V20 runs the modal reference at 192 elements or more with a wider
  matching radius, and puts its tolerance on the converted amplitude;
  `mode_amplitudes` projects at the plane's own position; `from_provider` carries a
  radius path.
- **S8 (the seam by phase).** Taken, in §6.2 and §11.
- **S9 (verification by phase).** Taken. V13 is split across the phases, V14 has rows
  for the taper and the gas on a device, and §4.4 and V7 say which of them tests the
  delay argument.
- **S10 (#371's solver).** Taken, and the response to R12 above is wrong on this point:
  #371 does name such a code. §10 says so and cites [9], which the drafting agent has
  not read.
- **S11 (the sign convention).** Taken. §4 states that it is written in the internal
  convention and how the optics convention differs.

### AI review — 2026-12-08 (third)

Reviewer: Opus 5.5 (AI). I diffed the two earlier texts against the current Part I and read the changed sections against the native session and march, the `numpy_ref` session, the statistics spec, the resume and snapshot pages, the Adams chapter, the native memory ledger, ADR-077, SEP 36 and issue #371 (read only). I ran one small check of my own: the bin counts of `FieldGrid` and `EnvelopeGrid` for the use case's band and window. I did not re-run the prototypes.

**T1. The lattice's reads assume a state between the two halves of the boundary phase, and nothing in the design leaves the state there**
§4.4 "Units, outputs and statistics", §6.2 "Backends" and "Driver", §6.3, V16. Priority: high.

*Problem.*
- §6.2 applies a plane "at the end of the step that lands on it (`GeneralWorkspace::finish` on native)". The session takes every read after that, from the committed state:
  - a statistics row;
  - a saved plane's observation and statistics;
  - a snapshot;
  - a checkpoint.
  At a unit boundary that state already carries both halves of the merged phase, so it is not the field. §4.4 says "the field is read between them" but does not say how.
  - Who splits the phase?
  - Is the second half deferred to the start of the next step or the next march call?
  - How does the march know, when it finishes the step that lands on a boundary, that a return is coming? A snapshot or interrupt latch arrives asynchronously.
- Bit identity (V16), and the rule that a snapshot or a statistic does not change the run, need the boundary phase applied the same way whether or not anything is read. That means always as two half multiplications, never as one merged factor $e^{-i(\delta_1+\delta_2)U/3}$, which rounds differently. The text does not say this.
- The cost "one more forward transform a unit" holds only if the read is made inside the plane kernel: the half-phased real-space field is kept in the transverse scratch while a forward transform of a copy fills the array the statistics read. Native's transverse plans run in place on one volume (`native/src/general/trial_separable.inc:26-45`), and the statistics read the state (`native/src/general/statistics.cpp:24-46`). So the read needs either a copy and a second input for the statistics, or a pair of transforms: the second half applied as a plane of its own.

*Evidence.*
- A row is taken in `Session::take_row` from `resident_->statistics(plan_.row_statistics, z)` on the committed state (`native/src/session/session.cpp:401-408`). A plane's statistics are taken in `Session::observe` (`session.cpp:445-454`).
- `numpy_ref` takes the row "after the engine's accept and the move" (`src/solprop/backends/numpy_ref/session.py:1405-1430`).
- A snapshot is "serviced at the next accepted endpoint, after its … march state … committed" (`docs/guide/results/output.md:563-566`). The halt latch is read at every accepted endpoint (`session.cpp:286-290`).

*Recommendation.*
- State the rule in §4.4 and §6.2. At a unit boundary where the march returns, finish applies only the first half, and the second half is applied when stepping resumes. Where it does not return, the two halves are still applied as two multiplications.
- Have the march accept the halt latch only at unit boundaries.
- Count the read's cost as built: one forward transform with a copy, or a pair of transforms.
- Make V16 also compare a run with periodic rows and snapshots against the same run without them, bit for bit.

**T2. Checkpoints and resume: S1's response conflicts with §9, the output schema and the Runge–Kutta resume**
§4.4, §6.2 "Driver", §9, V16. Priority: high.

*Problem.*
- §4.4 says a "running checkpoint, which a stopped run leaves at its last accepted step, may fall inside a unit". In solprop's terms:
  - A running checkpoint is what a snapshot writes, and §4.4 now services snapshots at unit boundaries.
  - What a stopped run leaves (interrupt or failure) is the terminal checkpoint, which resume prefers.
  The rule is meant for the terminal checkpoint.
- §9 still says "A resume starts at a saved plane, which is a unit boundary". This contradicts §4.4.
- §9 says "Output schema. Unchanged", but §4.4 adds three things to the checkpoint record:
  - its position in the lattice;
  - the phases already applied;
  - a mark that its state is not a field.
  The terminal checkpoint is read as a field today, by `read_resume_state` and as the starting field of a new segment. The record and those readers change, and the readers must refuse a marked state.
- V16 asks for bit identity of a run stopped inside a unit and resumed, against the uninterrupted run. A Runge–Kutta resume resets its controller memory, because the proposal and norm memory are not persisted. With `RungeKutta()` the default of a profile run, an adaptive resumed run takes different steps and is not bit-identical.

*Evidence.* `docs/guide/results/resuming.md:256-275` (terminal and running checkpoints), `resuming.md:289-292` (Runge–Kutta proposal not persisted, controller memory reset).

*Recommendation.*
- Name the terminal checkpoint in §4.4.
- Correct §9's resume and schema lines. List the new checkpoint fields and the readers that refuse a marked state.
- Run V16's interrupted cases on a fixed schedule, or on steps equal to the intervals, or give them a tolerance.

**T3. "A statistics row at each unit boundary" does not say how it relates to the periodic channel solprop has**
§4.4, §6.2 "Driver", §6.3, §9. Priority: medium.

*Problem.*
- Rows between planes exist only when the run asks for a periodic subset. The default spec has none.
- Rows are taken every `period` accepted steps.
- §4.4 reads as if every profile run records a row at every unit boundary, and never mentions `period`.
- What breaks:
  - Nothing in the row format: each row carries its own z and the index of its attempt.
  - The driver's check of the periodic subset and period against the translated problem must accept the new rule.
  - The scan's memory estimate takes `n_steps // period` rows. It becomes an overestimate, which is harmless.
  - `StatsSpec.period` is documented as accepted steps, which becomes wrong.
- The extra transform is paid only when a periodic subset is asked for. §6.3 charges it to every unit.

*Evidence.* `src/solprop/stats/spec.py:724-731` (period in accepted steps), `src/solprop/stats/evaluation.py:544,553` (default spec without `periodic=`), `src/solprop/driver/run.py:844-852`, `src/solprop/driver/_scan_run.py:639`.

*Recommendation.* Say that the periodic subset is evaluated at unit boundaries, every `period` units, or refuse `period > 1` with a profile. Update `StatsSpec`'s docstring and the output page. Charge the read only when rows are asked for.

**T4. Q3: carrying samples through a plane is the right remedy for the interaction formulation, not for the default exponential one**
§12 Q3. Priority: medium.

*Problem.*
- The default `Multistep()` is the exponential formulation. Its samples $F_j$ are stored untransported at their own positions and integrated against $\varphi$-functions of the step's own $D$. So the history must lie on one trajectory of $u' = Du + F$.
- Across a plane the trajectory jumps by $P = B\,e^{-iwU}F$. To bring a past sample onto the current side it must be mapped by the plane conjugated to the sample's position, $e^{-\Delta D}Pe^{\Delta D}$. That needs inverse flows, which solprop avoids on damped columns. Multiplying by $P$ alone leaves an error of first order in $\Delta\,[D,P]$: the plane's transverse kick times the distance.
- For the fibre of §2 that kick is not small. At the core's edge it is $w\,|\nabla U| = (4\delta/3)(2k\Delta/a)$, about $2.4\times10^5$ rad/m at 31 µm, against guided transverse wavenumbers up to $k\sqrt{2\Delta}$, about $1.1\times10^6$ rad/m. That is a displacement of about 0.9 µm over one interval.
- In the interaction formulation, accepting a step re-anchors the history forward by the step's propagator. A plane is one more forward factor there, so "a pair of transverse transforms a sample" is the exact transport. That formulation, however, is not the default and has its own step limit.

*Evidence.*
- `docs/guide/numerics/adams.md:150-155` (untransported samples, $\varphi$-function weights) and `adams.md:78-90` (re-anchoring by each step's propagator).
- `adams.md:168-177` (the interaction history rotates by $|\mathrm{Im}\,D|h$) and `adams.md:274-275` (inverse actions avoided).
- The kick is my estimate from §4.4's numbers. I did not simulate it.

*Recommendation.* Say in Q3 that the candidate is for `Multistep(formulation="interaction")`, with re-anchoring through each plane. Note the exponential formulation's requirement, and the step limit that applies to the interaction history.

**T5. "Reducing the Cartesian state": the envelope grid does shrink the state, and the 0.32 figure halves a scratch the text says is not halved**
§6.3. Priority: medium.

*Problem.*
- Candidate 4 says an envelope grid "does not shrink the state". It does, and its saving overlaps candidate 1's. So the factors of 1 and 4 do not multiply.
- Candidate 2 "halves the state and not the scratch". The low-storage march's four or five copies include the transverse scratch. With 0.32 on the state, the registers and the flow table, and 0.64 on the scratch (active bins), the march holds about 69 to 82 GB, not 55 to 69. The cosine-transform form gives 55 to 69. The goal of 141 GB is met either way.

*Evidence.*
- My check, `FieldGrid.from_limits` against `EnvelopeGrid.from_limits(..., thg=False)` at a 40 ps window and a 1064 nm reference:
  - The field grid has 40 961 bins and 163 840 fine samples, the use case's figures.
  - At limits 550 nm to 2 µm (26 283 active bins, close to §6.3's 26 137), the envelope grid has 32 768 bins, 0.80 of the state, and 32 768 fine samples.
  - At 600 nm to 2 µm it has 27 648 bins, 0.67 of the state.
- The low-storage buffers are the state, the accumulator, the stage register, the flow table and the stage's input formed in `transverse_` (`native/src/general/setup.cpp:252-257,295-304`). The scratch is in the ledger (`setup.cpp:1821`).
- 0.638 × 0.5 = 0.319. 0.319 × 42.9 GB = 13.7 GB a copy. 3 × 13.7 + 27.4 = 68.6 GB and 4 × 13.7 + 27.4 = 82.3 GB.

*Recommendation.* Correct candidate 4 and say that it overlaps candidate 1. Give the low-storage figure for each form of candidate 2.

**T6. Q3's candidate has no phase, no V item and no place in §6.3**
§12 Q3, §6.3, §11 phase 6, §7. Priority: low.

*Problem.* Q3 makes the history-through-planes candidate "a candidate of the performance phase, with its own check of accuracy". But:
- Phase 6 decides Q4 to Q6 and measures "the candidates of §6.3", and §6.3 does not list it.
- No V item checks it.
- "Refused in the first release" is unclear about whether this SEP may lift the refusal.

*Recommendation.* Either move it to an issue (ADR-062), or list it in §6.3 and phase 6 with a V item against `RungeKutta()`.

**T7. A profile that varies along z still has no cost line, and the radial stored phases assume one unit length**
§6.3 rule 1, the operations table, the benchmarks; §11 phase 5. Priority: low.

*Problem.*
- S2 asked for the varying profile's cost in the tables. Rule 1 says radial phases are "formed for each plane" for a taper, and the remainder's matrix is recomposed for each interval. The table shows only "the stored phase", and no benchmark or recorded figure covers a taper.
- Rule 1 stores "the phases of the two kinds of plane". Units "need not be equal" (§4.4), and each unit length $\delta$ needs its own pair of phases and its own gradient term.
- V14 includes a taper, but phase 5 does not verify V14 on the CPU build. Only phase 6 runs it, on a device.

*Recommendation.*
- Add the per-plane formation (about $n_r \times$ bins sines and cosines) and the per-interval $n_r^3$ composition to the table, and record one taper case.
- Say that a pair of phases is stored for each distinct unit length.
- Add V14 for the taper on the CPU build to phase 5.

**T8. `SeparableProfile`'s formula counts the contrast twice and leaves its gradient and aperture undefined**
§4.5, §5. Priority: low.

*Problem.*
- §5 writes $f = \sum_j \Delta_j f_j$, but §4.5's permittivity is $1 - 2\Delta f$. It should be $\Delta f = \sum_j \Delta_j(z) f_j$.
- The gradient term needs $|\sum_j \Delta_j \nabla f_j|^2$. That needs the gradients stored as vectors, with the cross terms formed. "Their gradients" does not say so, and the previous draft said squared gradients.
- For a general sum the following are undefined:
  - the contrast limit;
  - the bound $0 \le f \le 1$;
  - the numerical aperture used by the window, by the aperture refusal and by the default spacing.

*Recommendation.* Correct the formula. Say that gradients are vectors. Define the limit and the aperture as the maxima over the points and the path.

**T9. Phase 1 verifies V5 and V6, which need saved planes on the lattice, and those arrive in phase 2**
§11, §7. Priority: low.

*Problem.*
- V5 reads the on-axis intensity over ten periods.
- V6 reads the energy at unit boundaries over ten units.
- Both need saved planes laid out on the lattice, or rows at unit boundaries. Phase 2 lists both.

*Recommendation.* Move saved planes on the lattice into phase 1, or move V5 and V6 to phase 2.

**T10. Small inconsistencies**
§5, §6.3. Priority: low.
- §5's sentence "A profile is refused on a gas until #371 is taken up" is not in the "Refused, by name" list that V13 tests.
- "The recorded 2 × AMD EPYC 7763 cluster node at its full width" is recorded only as a 16-core hardware file (`docs/dev/benchmarking.md:196`). Runs at 64 and 128 cores need new hardware files.

**Checked and found correct**
- The gas is gone from Part I. What remains is consistent: §2, §3, §4.8, §5, §8, §10, V1 to V23 and Q8. The design notes are on #371, as §4.8 says.
- No reference to `DensityProfile`, the density factor, phase 7 of the old numbering, or V24 to V26 is left.
- The kernel-contract count is consistent: four additions, three in phase 1 and one in phase 5, matching §9. Every V item is assigned to a phase, apart from the gaps in T7 and T9. Q1, Q2 and Q4 to Q6 point at the right phases. Every section cross-reference resolves.
- The size estimate falls consistently with the gas removed.
- §6.3's device table:
  - RK at 128 × 128 and the full time grid (161 GB) fits only the MI325X.
  - The low-storage march at 256 × 256 (172 to 215 GB) is marginal there.
  - A 6 ps window (6 145 bins) fits at 256 × 256 under either march on the two larger devices.
- §6.3's step arithmetic: 14 → 30 (or 23) transverse transforms per Cartesian step; nine half-size products against fourteen on the radial grid.
- Bins outside the active band are zero in the state: launch masked, zero operator and prefactor. They are held and transformed today: `transverse_` spans all bins (`native/src/general/setup.cpp:252-257`). 26 137 / 40 961 = 0.638.
- A mirror symmetry is preserved by pointwise responses, a symmetric collar and a symmetric profile, given a symmetric launch.
- Single precision: ADR-077 makes solprop binary64 only (`docs/dev/decisions.md:2356-2374`). SEP 36 measured fibres, capillaries and a radial filament on its target hardware, and only an indicative 3-D transform on an A40 (`docs/dev/seps/archive/sep-0036-native-reduced-precision.md:66-86,2347-2352`). So "which SEP 36 did not measure", on this workload, is fair.
- §4.5's two lowered forms: per-plane values are a vector beside the plane positions, like the session's plane and schedule vectors, about 32 000 planes a metre. Forming a power law and its analytic gradient from point coordinates is feasible on all three grids and on a device; the radial grid uses its node array.
- §4.7's window rule, unequal units, the remainder at the interval's centre and the marching collar check. V19's $\sqrt{a(z)}$ mode radius at fixed $\Delta$. V20's settings and tolerance.
- The edge reads of the boundary monitor are unaffected by a real phase plane, so "unchanged" holds.

**Could not check**
- Whether the native ledger's copy counts for the radial route match §6.3's radial row.
- The use case's exact wavelength limits. T5's envelope figures bracket them.
- Any device or node timing: nothing was built or run.
- T4's error estimate: it is an analysis, not a run.

**Verdict**

The author's decisions are carried into Part I cleanly: the gas is out without leaving loose ends. S2, S5, S6 and S7 are carried out, apart from the cost lines in T7. S1's response is where the text falls short.
- The lattice rules for reads assume a state between the two halves of the boundary phase, but the march and the session do not leave one there (T1).
- The checkpoint rule contradicts §9, the output schema and the Runge–Kutta resume (T2).
- The statistics rule ignores the periodic channel as it exists (T3).

Q3's remedy fits the interaction formulation, not the default one (T4). §6.3's state reduction mis-states the envelope grid and the scratch (T5). The text is ready for the author's reading. For acceptance, T1 to T3 need settling in Part I, and T4 and T5 correcting. The low items are quick. SEP 0 also still requires a human review, the tracking issue and the draft pull request.

### Response to the third review — 2026-12-08

- **T1 (where the state is the field).** Taken, by a rule simpler than the review's: the
  boundary phase is always two multiplications, the first at the end of the step that
  lands on the boundary and the second at the start of the next. The committed state
  at a unit boundary is then the field for every reader, nothing is read inside the
  plane's kernel, and a read cannot change the run. The cost is one pair of transverse
  transforms a unit, counted in §6.3, whose targets move to 1.4 and 1.5. Stops are
  accepted at unit boundaries. V16 compares a run with periodic statistics and
  snapshots against the same run without.
- **T2 (checkpoints and resume).** Taken. No state that is not a field is written: a
  run that fails inside a unit falls back as an abandoned low-storage step does, so the
  checkpoint's format and §9's line on the schema stand, and §9's line on resume is
  corrected. V16 is on a fixed schedule, with the adaptive march compared to its
  tolerance.
- **T3 (the periodic statistics).** Taken. The periodic subset is evaluated every
  `period` units and costs nothing more; §4.4, §6.2 and §9 say so.
- **T4 (which Adams formulation).** Taken. Q3 names the interaction formulation and
  says why the exponential one is not proposed.
- **T5 (the state).** Taken. The envelope grid's saving is stated with the review's
  figures and its overlap, and the low-storage figure is given for each form of the
  symmetry.
- **T6 (the candidate's place).** Taken. It is in §6.3's rules and phase 6, with V24,
  and the refusal is lifted only if V24 holds.
- **T7 (the taper's cost).** Taken. §6.3 has the lines, a taper case is recorded, a pair
  of phases is stored for each distinct unit length, and phase 5 verifies V14 for a
  taper on the CPU build.
- **T8 (the sum of products).** Taken. The formula, the gradient vectors and the
  definitions of contrast and aperture are in §4.5 and §5.
- **T9 (phase 1).** Taken. Saved planes on the lattice move into phase 1.
- **T10.** Taken, both.
