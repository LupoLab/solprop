# SEP 59 — Band-filling fields on the free-space grids: the nonlinear aperture and alias-free envelope grids

| | |
|---|---|
| **SEP** | 59 |
| **Title** | Band-filling fields on the free-space grids: the nonlinear aperture and alias-free envelope grids |
| **Author** | John Travers |
| **Drafting agent** | Claude Fable 5.2 |
| **Status** | Final |
| **Review status** | Reviewed |
| **Reviewers** | Opus 5.5 (AI); OpenAI Codex (AI); John Travers (human) |
| **Type** | Change |
| **Created** | 2026-12-11 |
| **Resolution** | Accepted 2026-12-11 by John Travers in pull request [#1006](https://github.com/LupoLab/solprop/pull/1006), after the two AI reviews and his own review recorded in Part III. |
| **Requires** | [SEP 57](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0057-transverse-index-structure.md) (the transverse index profile and its lattice); [SEP 24](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0024-low-storage-interaction-picture-runge-kutta.md) (the low-storage march) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | Claude Fable 5.2 and Opus 5.5 (AI) for John Travers. Phase 1, merged 2026-12-11: [#1001](https://github.com/LupoLab/solprop/pull/1001) (`fix/periodic-time-window`), [#1003](https://github.com/LupoLab/solprop/pull/1003) (`feat/native-stiffness-indicator`), [#1002](https://github.com/LupoLab/solprop/pull/1002) (`fix/envelope-alias-free`) and [#1000](https://github.com/LupoLab/solprop/pull/1000) (`fix/free-space-grazing-prefactor`). Phase 2, this record, on `docs/sep-0059-final`; complete 2026-12-12. The device builds compiled, not run; V6 run on an AMD Instinct MI300X after the merge ([#1004](https://github.com/LupoLab/solprop/issues/1004), closed). Nothing left over |
| **Manual pages** | [The free-space model](../../../guide/free-space/model.md#exact-longitudinal-operator) (the nonlinear aperture), [Grids and Fourier conventions](../../../guide/setup/grids.md#building-an-envelope-grid) (the envelope oversampling), [Fixed schedules](../../../guide/numerics/fixed-schedules.md#the-low-storage-march) and [Guides on a free-space grid](../../../guide/free-space/guides.md#the-march-and-the-memory) (the fixed march's step on a profile's lattice), [Differences from Luna](../../../guide/workflows/luna.md) and the gallery example `plot_13_graded_index_fibre`; developer pages [Conventions](../../conventions.md) and [Kernel contract](../../kernel-contract.md) |

## Part I — Proposal

### 1. Abstract

A continuous wave of 185 kW in a graded-index fibre, followed until its supercontinuum
fills a band of four and a half octaves, found four weaknesses in solprop in one run. Each
appears only when a strong field fills the whole of the grid: its band, its time window
and its transverse wavenumbers. All four were repaired in pull requests written before
this SEP, and the maintainer has ruled that those merge as fixes (§3). Two of them
change a physics default and a convention, which SEP 0 §2 places under a SEP. This is
that SEP: it sets down the model of each, says what the evidence does and does not show,
and decides what the fixes left open.

- **A. The nonlinear aperture.** The free-space prefactor $1/\operatorname{Re}k_z$ is
  unbounded at grazing incidence. The source is switched off smoothly beyond an aperture
  angle, 45° by default. This SEP derives what that conserves and under which
  conditions, states where the exact prefactor is still the physics, and fixes the
  angle by the scalar model's own error: 45° is where its source for a column tilted
  in the plane of polarisation is wrong by a factor of two.
- **B. Alias-free envelope grids.** An envelope grid without third harmonic is
  oversampled twice by default (`ffac = 4`), so that a cubic response's products cannot
  fold into the band. A changed convention of [conventions](../../conventions.md) §3, with
  its measured cost.

Two further findings of the same run are recorded here because A's evidence depends on
them. Neither is a proposal of this SEP.

- **The periodic window** (§3): a bug fix, decided in its pull request.
- **The fixed march's step on a lattice** (§4.4): `LowStorageRungeKutta()` on a
  transverse index profile takes the lattice's interval as its step, a step no one
  calibrated for the field, and its error in the nonlinear term is a steady gain of
  energy. The remedy taken is a warning and the manual. An error control for that march
  is not proposed (§10).

Success is judged by the identity of §4.2 holding in a test on both backends (V3). The
use case's own comparison of step against planes (V6) is recorded on #1004 when it is
run, and does not gate this SEP.

### 2. Motivation and scope

**The use case.** A continuous wave of 185 kW at 1064 nm, launched with a 10 µm radius
into a parabolic graded-index fibre (GeO₂-doped core, $a$ = 26 µm, $\Delta$ = 0.0088),
propagated for up to 2 m with Kerr and Raman responses. The grids: 400 radial points over
78 µm; an envelope grid of 345 nm to 7990 nm with 24 576 bins; a periodic window of
20 ps. The run used `LowStorageRungeKutta()` on the profile's lattice, on a GPU. It did
not need to: a state is 157 MB, and `RungeKutta()`, the default of a profile run, fits
many times over (§4.4).

| What happened | Found to be | Fixed in |
|---|---|---|
| With the exact prefactor the run diverged within 2 mm, sooner on a finer grid | A | #1000 |
| On coincident envelope grids the energy rose to 2.24 times the launch by 1.94 m, the growth in the blue | B | #1002 |
| A "collar-free" window damped the wave, zeroed its first sample, and started the Raman response from rest at every step | the periodic window | #1001 |
| On the default lattice the energy rose by 0.33 % per centimetre once the spectrum filled the band | the fixed march's step | #1003 (a warning) |

**In scope.**

- The model and default of the nonlinear aperture on the radial, Cartesian, line and
  planar routes, with and without a transverse index profile.
- The default oversampling of an envelope grid without third harmonic.

**Out of scope.**

- The periodic window. It repairs defects and adds refusals, which SEP 0 §2 leaves to a
  pull request. §3 records what it decided.
- An error control for the low-storage march (§10). The finding is recorded in §4.4
  because A's evidence was taken on that march.
- The native stiffness indicator: a diagnostic that changes no model.
- Recipes and the GUI for a profile ([#998](https://github.com/LupoLab/solprop/issues/998)).
- A vector or bidirectional model for light near grazing incidence. Part A regularises
  that region; it does not model it.
- Envelope responses that are not cubic: part B does not make them alias free, and says
  so.

### 3. Context

**What existed.**

- *The prefactor.* The [free-space model](../../../guide/free-space/model.md) gave every
  propagating column the prefactor $-i\omega^2/(2\varepsilon_0c^2\kappa)$,
  $\kappa=\operatorname{Re}k_z$, and clamped only evanescent columns. SEP 57 §4.4 met the
  same factor in the profile's linear polarisation and windowed it: the obliquity
  correction $\mathsf R=(k\mathsf K_z^{-1}-1)U$ acts only on transverse wavenumbers below
  twice the guide's numerical aperture. SEP 57 §4.3 kept the nonlinear term's
  $\mathsf K_z^{-1}$ whole.
- *The envelope grid.* [Conventions](../../conventions.md) §3 gave an envelope grid without
  third harmonic `ffac = 2`, coincident coarse and fine grids, as Luna.jl's envelope grid
  has.
- *The fixed march.* SEP 24's low-storage march replays a schedule and has no error
  estimate. Elsewhere it is refused without a schedule, and its accuracy is calibrated
  from outside ([fixed schedules](../../../guide/numerics/fixed-schedules.md)). SEP 57's
  phase 1 let a profile run take its lattice's intervals as the schedule, capped only by
  the remainder's stability bound, `h max|R| <= 1`
  (`translate.index_profile.remainder_step`).

**The pull requests, and the ruling on them.**
[#1000](https://github.com/LupoLab/solprop/pull/1000) (A),
[#1002](https://github.com/LupoLab/solprop/pull/1002) (B),
[#1001](https://github.com/LupoLab/solprop/pull/1001) (the periodic window) and
[#1003](https://github.com/LupoLab/solprop/pull/1003) (the native stiffness indicator,
and the warning of §4.4) were written as fixes at the maintainer's request, before this
SEP. On 2026-12-11 the maintainer ruled that all four merge as fixes ahead of it. For A
and B that makes this SEP a record after the fact, which SEP 0 §1 otherwise excludes; the
ruling is the maintainers' under SEP 0 §2, taken because the alternative was a default
on which a fixed march diverges and an envelope run gains energy. What this SEP still
decides is listed in §12.

**The periodic window (decided in #1001).** `collar_fraction=0` builds a periodic
window, whose taper is one on every sample. Three statements of that pull request bear
on this SEP's evidence, all of which was taken on such a window.

- A delayed response wraps once around the window. The exact response to a periodic
  drive is the convolution with the periodised kernel $\sum_{p\ge0}h(t+pT)$; the terms
  dropped sum to $e^{-T/T_2}/(1-e^{-T/T_2})$ of the first for a dephasing time $T_2$:
  nothing for silica, 4.5 for $T_2$ = 100 ps in a 20 ps window. A kernel that has not
  decayed within the window is therefore refused; the check reads the kernel's size
  over the trailing tenth of the window, so that an oscillation passing through zero at
  the window's end does not pass for a decay. (The sum is of the images' envelopes;
  their phases differ in general, and add when the line has a whole number of periods
  in the window.) On a collared window the same kernel is harmless, because the drive
  is zero outside the window.
- A response with a time-ordered state (an ionisation response, the TDSE response) has
  no periodic form and is refused. The field plasma source's held-current certificate
  would otherwise pass vacuously there: the window's transform is zero at every active
  frequency.
- The Raman kernel of the use case, silica's, has decayed long before 20 ps.

**Issues.**

- [#1004](https://github.com/LupoLab/solprop/issues/1004), the energy gain on the default
  lattice: §4.4 corrects its reading of the cause, and #1003's warning and manual text
  answer it. It stays open for the confirmation on the use case's grid (V6).
- [#998](https://github.com/LupoLab/solprop/issues/998),
  [#988](https://github.com/LupoLab/solprop/issues/988) and
  [#991](https://github.com/LupoLab/solprop/issues/991): untouched.

### 4. Theory

Fields are in the frequency domain in the internal convention of
[conventions](../../conventions.md) §2, a forward wave $e^{-ik_zz}$, as in SEP 57 §4. A
column is one transverse wavenumber $\mathbf k_\perp$ at one frequency, and
$q=(\mathbf k_\perp,\omega)$ labels it.

#### 4.1 The prefactor, and where it holds

Each Cartesian component obeys $\partial_z^2E+k_z^2E=-\mu_0\omega^2P$ in a uniform medium.
Its forward part obeys [1]

$$
\partial_zE_q=-ik_{z,q}E_q-\frac{i\mu_0\omega^2}{2\kappa_q}\,P_q ,
\qquad \kappa_q=\operatorname{Re}k_{z,q}.
\tag{1}
$$

(1) is written for a transparent medium. In an absorbing one a column's wavenumber is
$\kappa-i\eta$ in this convention, $\eta>0$, and the routes' linear coefficient is
$-\eta-i\kappa$; the manual's page writes the same root in the optics convention.

$1/\kappa$ is not an approximation of the projection: a sheet of polarisation radiates
into a plane wave at angle $\theta$ with amplitude proportional to $1/\cos\theta$. Two
approximations sit beside it, and they limit it differently.

- **One direction.** (1) drops the backward wave that $P$ also drives. Its amplitude,
  relative to the forward wave's, is of order $\mu_0\omega^2|P|/(4\kappa^2|E|)$: for a
  Kerr index change $\delta n$, about $\delta n/(2n\cos^2\theta)$. The one-way equation
  therefore holds while $\cos^2\theta\gg\delta n/n$. Asking for a backward wave under
  1 % of the forward field of the same column, that is every angle below about 88° for
  the use case ($\delta n\approx3\times10^{-5}$), and below about 80° for an index
  change of $10^{-3}$, near the damage threshold of a glass. The estimate is for a weak,
  slowly varying drive phased with the forward wave, whose mismatch to the backward wave
  is $2\kappa$. A polarisation phase-matched to the backward wave (a structure of
  period $\pi/\kappa$ along z) accumulates over its length, and no local $\delta n$
  bounds it.

- **A scalar field.** solprop propagates transverse components and takes the response
  from them alone. The vector equation radiates into a plane wave only the part of the
  polarisation perpendicular to its wavevector, $(1-\hat{\mathbf k}\hat{\mathbf k})
  \cdot\mathbf P$; the scalar equation is obtained by replacing that projector with the
  identity [1]. For a polarisation along $x$ and a column at angle $\theta$ from
  the axis and azimuth $\varphi$ from $x$, the $x$ component of that source is

  $$
  1-\sin^2\theta\cos^2\varphi
  $$

  of the scalar one: $\cos^2\theta$ for a column tilted in the plane of polarisation,
  one for a column tilted across it, $(1+\cos^2\theta)/2$ on average over the azimuth.
  On a line grid whose polarisation lies along its uniform axis every column is of the
  second kind, and the scalar equation is exact at every angle.
  The scalar source is too large by the inverse. For the in-plane column the true factor
  on the source, with the obliquity, is $\cos^2\theta/\cos\theta=\cos\theta$: it
  *falls* to zero at grazing incidence, where the scalar prefactor diverges. The same
  wave carries a longitudinal field of relative size $\tan\theta$, which the scalar
  response neither sees nor drives.

So the exact prefactor is the physics of the one-way model almost to grazing incidence,
and it is the scalar model, not the one-way model, that has no claim on steep columns.
The first statement says a regularisation near $\kappa=0$ removes nothing the model
describes. The second places it: at $\cos^2\theta=\tfrac12$, 45°, the scalar source for
an in-plane column is wrong by a factor of two, and the longitudinal field it does not
carry equals the transverse one.

**Why it must be regularised.** The linearised rate of a Kerr term on column $q$ is the
axial rate times $k/\kappa_q$. A grid's nearest approach to $\kappa=0$ shrinks with its
transverse spacing and its frequency spacing, so a fine grid has columns at hundreds to
thousands of times the axial rate. An explicit march is then unstable at any useful
step, and an adaptive one is held to the step those columns allow, whatever they
contain.

#### 4.2 The aperture as a column factor, and what it conserves

Write the regularised equation with a real factor $w_q\in[0,1]$ on the source,

$$
\partial_zE_q=-ik_{z,q}E_q-\frac{i\mu_0\omega^2}{2\kappa_q}\,w_q\,P_q ,
\tag{2}
$$

with $w=1$ inside the aperture, $\kappa\ge a=\cos\theta_a\sqrt{\operatorname{Re}k^2}$.
The forms considered are functions of $x=\kappa/a$ beyond it. The source's strength is
$w/\kappa$, so its rate over the axial one is $w/(x\cos\theta_a)$.

| Form | $w(x)$, $x<1$ | Rate at grazing incidence | Largest rate | At the edge |
|---|---|---|---|---|
| Exact | 1 | unbounded | unbounded | smooth |
| Cap (first version of #1000) | $2x/(1+x^2)$ | $2/\cos\theta_a$ | $2/\cos\theta_a$ | $C^1$ |
| Constant beyond | $x$ | $1/\cos\theta_a$ | $1/\cos\theta_a$ | a kink |
| Switch-off (as merged) | $x^2(3-2x)$ | 0 | $9/(8\cos\theta_a)$ | $C^1$ |

Any form with $w=1$ at the edge has a largest rate of at least $1/\cos\theta_a$, its
value just inside. The constant form attains that floor; the switch-off is 12.5 % above
it, and is the lowest of the forms that vanish at grazing incidence with a continuous
slope at the edge.

**An identity.** The reported energy is the axial flux,
$F=\sum_q f_q$ with $f_q=(\kappa_q/\omega)|E_q|^2$ up to a constant (SEP 34), over the
propagating columns. Define

$$
G=\sum_q\frac{f_q}{w_q},
\qquad
G-F=\sum_{\rm beyond}\Bigl(\frac1{w_q}-1\Bigr)f_q ,
\tag{3}
$$

over the propagating columns with $w>0$. For a lossless instantaneous response,
$\sum\omega\operatorname{Im}(E_q^*P_q)$ over *all* columns vanishes by Parseval (it is
$\int\!\!\int E\,\partial_tP$). From (2), the nonlinear term alone then gives

$$
\frac{dG}{dz}=-\mu_0\sum_{\rm evan}\omega\operatorname{Im}\bigl(E_q^*P_q\bigr),
\qquad
\frac{dF}{dz}=\frac{dG}{dz}-\mu_0\sum_{\rm beyond}\omega\,(1-w_q)\operatorname{Im}\bigl(E_q^*P_q\bigr).
$$

The evanescent columns appear because they take the clamped prefactor and not (2); their
term is small and of either sign. With $w\equiv1$ this is the identity the routes have
always had: $F$ is conserved up to the evanescent term.

**What follows, and under which conditions.**

1. **$G$ is conserved by the nonlinear term, up to the evanescent columns.** $F\le G$
   because $w\le1$, and for a launch with nothing beyond the aperture $G(0)=F(0)$, so
   that exactly

   $$
   F(0)-F(z)=\bigl[G(z)-F(z)\bigr]-\bigl[G(z)-G(0)\bigr],
   \qquad
   F(z)\le F(0)+\bigl[G(z)-G(0)\bigr].
   $$

   The last bracket is the work done on the evanescent columns, of either sign. It
   vanishes on a grid with no evanescent column in the active band, and is otherwise
   small: in the case of V3 it is 3 to $6\times10^{-4}$ of the energy exchanged with the
   columns beyond the aperture, on a radial and on a line grid alike, and does not move
   when the march's tolerance is tightened a hundredfold. So the reported energy does
   not rise above its launch value by more than that residual. Below the bound $F$ can
   move either way, as the columns beyond the aperture exchange energy with the rest.
2. **$F(0)-F(z)$ equals the weighted energy beyond the aperture,** $G-F$, less that
   residual. The weight
   $1/w-1$ is unbounded towards grazing incidence (as $1/2x$ for the cap, $1/3x^2$ for
   the switch-off), so the loss is not bounded by the flux found there.
3. **The bound is only as good as the launch.** A launch with content beyond the
   aperture (input noise, a seed spread over $k_\perp$) has $G(0)$ far above $F(0)$,
   because of the same weight, and the bound says nothing.
4. **The other terms of a run, and what must be fixed.** The identity is for weights
   that do not change along z and a source that is not gated.
   - The spectral absorber and a per-column transverse rate lower $F$ and $G$ together.
   - A passive delayed response (Raman, on a collared window or with a kernel that has
     decayed within a periodic one) lowers $G$.
   - A real-space collar and the planes of a profile are not diagonal in the columns:
     they do not conserve $G$, and can raise $F$.
   - A medium that varies along z (a radial gas-pressure path) moves the aperture's
     edge: the linear transport keeps each column's $f_q$ while $w_q$ changes, which
     adds $\sum_qf_q\,\partial_z(1/w_q)$ to $dG/dz$.
   - The response is multiplied by the temporal window $g(t)$ on the fine grid. For
     $P=g\,\chi E^3$ the Parseval sum is $\tfrac14\int g'\chi E^4\,dt$, not zero where
     the field reaches the window's taper. It vanishes for a field inside the flat part
     of the window, and on a periodic window.
5. **With a transverse index profile there is no common invariant.** SEP 57's linear
   generator conserves $E^\dagger\mathsf A_{\rm lin}^{-1}E$ with
   $\mathsf A_{\rm lin}=1+W(k\mathsf K_z^{-1}-1)$: the flux inside the remainder's window
   $W$ (twice the guide's numerical aperture, about 15° for the use case) and the plain
   norm outside it. The nonlinear term conserves $G$: the flux inside the nonlinear
   aperture, and the flux over $w$ beyond it. Between the two windows they differ, and a
   field with power there has no exact invariant. SEP 57 §4.3 accepted the linear half
   of this ("oscillates, without drift, by an amount bounded by the power outside the
   window"). For light at angle $\theta$ beyond the remainder's window the two
   quantities differ by the fraction $1/\cos\theta-1$ of its flux. That bounds their
   difference for a given field. It does not bound what successive linear and nonlinear
   evolutions, each conserving its own quantity, exchange over a length; nothing here
   does. The two windows are kept apart deliberately (§10).

None of this constrains a discrete march, whose own error can raise $F$ (§4.4).

**The choice.** The switch-off, as merged, at 45°:

- it removes the source where the scalar model has no claim (§4.1), and nowhere the
  angle is below 45°, where the prefactor is the same number as before. The angle is the
  one of §4.1, $\cos^2\theta_a=\tfrac12$. For a medium of index $\sqrt2$ or more it is
  also at or beyond the critical angle, so everything a launch through a flat face from
  vacuum can put into the medium lies inside it (43.6° in silica);
- it vanishes at grazing incidence, so its prefactor meets the evanescent clamp without
  a jump of consequence, and a grazing column is fed nothing;
- it has a continuous slope at the edge, which the radial route's expansion of the
  prefactor in a varying medium's parameters needs. The constant form, whose bound is
  lower, has a kink there and feeds a grazing column at $1/\cos\theta_a$ axial rates.

**What 45° gives up against a wider aperture.** Between 45° and 60° the aperture keeps
most of the scalar source, and the scalar source there is already too large:

| Angle | Source kept by the 45° aperture, $w$ | True over scalar source, azimuthal average |
|---|---|---|
| 50° | 0.98 | 0.71 |
| 55° | 0.91 | 0.66 |
| 60° | 0.79 | 0.63 |
| 70° | 0.48 | 0.56 |

On average over the azimuth, then, the aperture moves the model towards the vector
source up to about 65°, and removes more than the vector model would beyond that. The
average hides a polarisation that pays. For a column tilted *across* the polarisation
the scalar source is right at every angle (§4.1), and the 45° aperture removes 2 %, 9 %
and 21 % of it at 50°, 55° and 60°. On a radial or Cartesian grid that is half of the
steep content of a linearly polarised field. On a line grid polarised along its uniform
axis it is all of it: there the aperture is a numerical regularisation only, and a run
that needs steep content keeps it with `nonlinear_aperture=math.pi/2` and an adaptive
march. The default is one angle for every route, chosen for the mixed case.

What 45° removes should be stated to users, because it is not always negligible:

- A source smaller than the wavelength radiates mostly at steep angles. Of the power
  such a source sends forward, a hard cone $\theta<\theta_a$ would hold the fraction
  $1-\cos\theta_a$ for the scalar equation's source, which radiates uniformly per solid
  angle, 29 % at 45°; and $1-(3c+c^3)/4$, $c=\cos\theta_a$, for a dipole along $x$,
  38 %. The taper keeps part of the source beyond the cone, so these are lower bounds
  on what is kept. Long-wavelength emission from a narrow filament (terahertz or
  far-infrared generation) is such a source. Those runs set
  `nonlinear_aperture=math.pi/2` and an adaptive march; the manual says so.
- A steep field polarised across its plane of tilt, as above.
- Focusing beyond a numerical aperture of $n\sin45°$ (0.71 in a gas, 1.03 in silica)
  puts part of the launch beyond the aperture. The scalar model is already poor there
  for the in-plane half of the light.

**What the evidence shows, and what it does not.** The first evidence for 45° over 60°
was an angle sweep on the use case, on the low-storage march at the default lattice:

- the cap from 60° stopped at 27 cm on a radial-edge boundary error with the energy at
  1.04, its content building up near grazing incidence in the outer quarter of
  $k_\perp$, at 700 to 1000 nm;
- caps from 45°, 30° and 20°, and the switch-off at 45°, ran to 45 cm and agreed in
  energy to $2\times10^{-5}$.

The second line is what matters for the default: between 20° and 45° the result does
not depend on the angle or the form. The first line has two readings that the sweep
cannot separate. The march used gains energy from its step at this lattice (§4.4), and
by consequence 5 the model itself has no conserved energy for light between the two
windows, by an amount this SEP does not bound. Or the cap's own source at grazing incidence, four axial rates at 60°, fed
the columns where the content built up, which the switch-off does not do. The angle no
longer rests on this sweep; V2 would explain the old failure, and is not required.

#### 4.3 A cubic response on an envelope grid

Let the active band of the envelope be $[a,b]$ in relative frequency, $B=b-a$ wide. The
cubic $|A|^2A$ of a field on it has support $[2a-b,\,2b-a]$. A fine grid of period $P$
returns what lies beyond its ends shifted by $P$, and none returns into $[a,b]$ when

$$
P\ge2B .
\tag{4}
$$

Here $[a,b]$ is the open active band: its edges are the feet of the spectral collar,
where the field is zero and which the active mask excludes, so the equality $P=2B$
puts no returned product on an occupied bin. The rule is for the bare cubic on the
periodic fine grid. It is derived here; the corresponding rule for a quadratic term is
the padding rule of pseudospectral methods [2]. With $P=\mathtt{ffac}\times\Omega$, $\Omega$ the widest
relative frequency, and $B\le2\Omega$, (4) holds for every band at `ffac = 4`; the least
value for one band is $\max(2,2B/\Omega)$, about 2.8 for the use case.

Aliasing itself does not ask the coarse size to divide the fine one. solprop's grids do:
the coarse time samples are fine ones ([conventions](../../conventions.md) §3), which the
crop and the response's window rely on. A cropped state is then at most half the fine
grid, and any `ffac` between 2 and 4 would enlarge the state instead of cropping it.
Hence 4, at a nonlinear stage 1.44 times the least alias-free one for the use case.

The coincident grids had $B\le P<2B$: a spectrum reaching both ends of its band folded
its products into the band. Folding conserves photon number but not energy, and the
products of pump, red and blue that fall below the grid return into the blue.

**What (4) does not cover.**

- The intermediate $|A|^2$ of a delayed response has support $[-B,B]$ and just fits at
  $P=2B$; its Nyquist bin carries only the product of the band's two feet, where the
  spectral collar has taken the field to zero.
- A response that is not a cubic polynomial of the envelope: the envelope plasma source,
  whose rate is not polynomial, or any quintic term (which needs $P\ge3B$). These are
  less aliased than before and not alias free.

- A field that reaches the temporal collar. The response is multiplied by the window on
  the fine grid, which convolves the cubic's spectrum with the window's; (4) covers a
  field inside the flat part of the window, and a periodic window, whose taper is one.

**Field grids are not affected.** A field grid carries the real field, whose cube
$E^3$ of a band reaching $\omega_w=1.1\,\omega_{\max}$ reaches $3\omega_w$. The fine grid's
period is $\mathtt{ffac}\times\omega_{\max}$, and a product returns into the band
$|\omega|\le\omega_w$ only if the period is below $4\omega_w$, that is `ffac` below 4.4.
The default there has always been 6, which leaves room for the third harmonic itself:
products beyond the fine Nyquist frequency $3\omega_{\max}$ return at $2.7\,\omega_{\max}$
or above, outside the band, and are cropped. So this SEP changes nothing on a field
grid. An explicit `ffac` below 4.4 there (the least admitted is 2.2) aliases a cubic as
the coincident envelope grid did, and a response of higher order than cubic, the
plasma's, is not alias free at 6 either; both were so before.

**Its cost,** measured on the native CPU build (2 × Intel Xeon Gold 6240, the tracked
cases, five paired rounds; branch over main, the state's size unchanged in each):

| Case | One thread | 18 threads |
|---|---|---|
| `gnlse_raman_shock` (16 384 bins) | 1.83 | 2.05 |
| `gnlse_soliton` | 1.55 | 1.54 |
| `argon_blueshift_envelope` | 1.55 | 1.75 |
| `kerr_beam_192` (free space, Cartesian) | 1.18 | 0.97 |

A fibre or capillary envelope run costs 1.5 to 2 times as much; a free-space run, whose
transverse transforms dominate, little. A device was not timed: there a free-space
envelope Kerr run also loses the single rank-3 transform, which needs coincident grids.

#### 4.4 The fixed march's step on a lattice

Between two planes the low-storage march integrates the nonlinear terms and the
remainder $\mathsf R$ in the interaction picture of $\mathsf K_z$, with the classical
fourth-order tableau [3], at one step an interval unless `dz_max` subdivides it. In that
picture a product of columns oscillates along z at the mismatch of their $\kappa$, so the
step's error grows with the spread of $\kappa$ over the populated columns as well as
with the nonlinear rate. Issue #1004 read the measured gain of energy differently: as a
resonance of the lattice, whose planes are a periodic kick that phase-matches four-wave
mixing, with a threshold in the spacing [4, 5].

One argument and two measurements bear on that.

*The argument, and its limit.* For light inside both windows a plane conserves the
flux and so does a Kerr term. There a resonance of the lattice can move power between
columns and cannot create it, and a gain of energy is the integrator's whatever shapes
it. The argument does not reach a field with power outside the remainder's window: a
unitary plane $\mathsf U$ changes the reported flux by
$E^\dagger(\mathsf U^\dagger\mathsf Y\mathsf U-\mathsf Y)E$, $\mathsf Y$ the columns'
admittances, when it mixes columns of different admittance, with either sign (§4.2,
consequence 5). So the argument makes the step the likely cause; it does not prove it.
What attaches a gain to the step is a refinement of the step with the planes held
fixed.

*The use case's own restarts* (Kerr only, from the 45 cm plane of a production run),
read as differences from the adaptive march on the same planes at 10 mm, which removes
the start-up transient common to all:

| Interval | Step | Energy minus the adaptive march's, at 10 mm |
|---|---|---|
| $z_p/20$ | 31 µm | $+4.0\times10^{-3}$ |
| $z_p/30$ | 20 µm | $+1.1\times10^{-3}$ |
| $z_p/40$ | 15 µm | $+4.1\times10^{-4}$ |
| $z_p/80$ | 8 µm | $+4\times10^{-5}$ |

A power law in $h$ of exponent 3.3 through all four, with no threshold. This table
cannot separate the step from the planes, since they change together, and a dense set of
resonances could also give a smooth law. It does show that $z_p/40$ is not converged.
(Its later readings, flat to about $3\times10^{-5}$ per centimetre from 10 to 25 mm,
are what a gain near the radial collar's loss, $1.7\times10^{-4}$ per centimetre, would
give; the power law predicts 2 to $3\times10^{-4}$. The reading shows neither
convergence nor an exact cancellation.) The exponent is below four, so the use case is
not in the march's asymptotic range at these steps.

*A small case made to separate them.* `numpy_ref`, with the four pull requests merged;
the same fibre; 200 radial points over 78 µm; an envelope grid of 400 nm to 2.4 µm; a
periodic 1 ps window; Kerr only; a Gaussian beam of 10 µm radius carrying 185 kW, nine
tenths of the energy in the bin at 1064 nm and a tenth in a continuum of equal amplitude
and independent uniform random phase in every bin from 500 nm to 1.8 µm; eight
self-imaging periods, 4.9 mm. `dz_max` subdivides the lattice's intervals without moving
the planes. The energy change $E/E_0-1$:

| Planes every | Steps an interval | Step | 185 kW | 92.5 kW | Linear |
|---|---|---|---|---|---|
| $z_p/20$ | 1 | 31 µm | $-0.92\times10^{-5}$ | $-6.36\times10^{-5}$ | $-8.3385\times10^{-5}$ |
| $z_p/30$ | 1 | 21 µm | $-1.0007\times10^{-4}$ | | |
| $z_p/20$ | 2 | 15 µm | $-1.1874\times10^{-4}$ | $-9.14\times10^{-5}$ | $-8.3385\times10^{-5}$ |
| $z_p/40$ | 1 | 15 µm | $-1.1873\times10^{-4}$ | | |
| $z_p/20$ | 4 | 8 µm | $-1.2644\times10^{-4}$ | $-9.34\times10^{-5}$ | $-8.3385\times10^{-5}$ |
| $z_p/80$ | 1 | 8 µm | $-1.2643\times10^{-4}$ | | |

- **In this case the plane spacing plays no part in the energy.** Rows with the same
  step agree to $10^{-8}$ whether the planes are $z_p/20$ or finer.
- **The error is the step's,** of order 3.7 to 4.2 against the finest row.
- **It is nonlinear.** In the linear limit the three steps agree to five figures, so the
  remainder's integration is not the cause. At half the power the error is a quarter.
- **It is a gain.** The converged change is a small loss (light leaving through the
  collar); the step's error has the opposite sign.

This is the refinement at fixed planes, and in this case it settles the question: an
energy change that survived it would not be the step's.

The small case is fourteen times weaker in its error than the use case
($2.4\times10^{-4}$ against $3.3\times10^{-3}$ per centimetre), on a narrower band, half
the radial points, a shorter window, a seeded field and one backend. It shows what the
march does there; V6 puts the same comparison to the use case, with the spectrum beside
the energy, before the reading of #1004 is set aside for it. Unguided light populates
columns out to the aperture, where the spread of $\kappa$ is $k(1-\cos\theta_a)$, 0.29 $k$
at 45° against $k\Delta\approx0.009\,k$ for guided light, so the step a run needs also
depends on the aperture's angle.

**The defect and the remedy taken.** The default lattice is as good a linear guide as
SEP 57 measured. The defect is that a march without an error estimate was given a step
no one had calibrated for the field it carries. The remedy, in #1003:

- translation warns when `LowStorageRungeKutta()` on a profile takes one step an
  interval and the run has a nonlinear response, naming the interval and the `dz_max`
  that takes two steps an interval;
- the manual says that the indicator watches stability and not accuracy, how to check a
  run, and that a radial run stays on `RungeKutta()`: its state is small, an adaptive
  step costs seven evaluations against four, and on the use case's grid the adaptive
  march cost about what the low-storage march costs at half the interval, with its
  error controlled;
- the graded-index gallery example on a radial grid runs the adaptive march.

### 5. Proposed interface

- **A.** `SimulationSettings(nonlinear_aperture=...)` in rad, in $(0,\pi/2]$, default
  `solprop.spatial.NONLINEAR_APERTURE` (45°); `math.pi/2` is the exact prefactor. Refused
  without a spatial grid. Recorded in the configuration at its default too. As merged.
  The recipe metadata gives the lower bound; the settings' own refusal names the range.
- **B.** `EnvelopeGrid.from_limits(..., ffac=None)` takes `ENVELOPE_FFAC = 4` without
  third harmonic; `ffac=2` rebuilds the coincident grids; `alias_free_ffac` reports the
  least value for a band. As merged.

### 6. Implementation strategies

**A. The aperture.** One per-bin vector on the separable operator, the edge wavenumber
$a(\omega)$ (`aperture_edge`), and one branch in the prefactor, on both backends; the
radial route's tables are formed from the same function. As merged, and nothing further
is proposed: the angle, the form and the separate windows are decided (§12).

**B. The grid.** No new machinery: the crop path of third-harmonic grids. As merged.

Layers: A and B are physics and translation. The kernel contract gained the aperture
vector in #1000.

**Cost.** The four pull requests added about 2 700 lines in all (source, tests and
pages). What this SEP adds is V3's test, about 80 lines, and the campaign runs of V6. No
new dependency.

### 7. Verification and validation

- **V1 (A).** The prefactor of a column inside the aperture is formed by the same
  arithmetic as before, the divisor being $\operatorname{Re}k_z$ itself; its bound,
  continuity and slope at the edge. As a check of the code path, a run on a grid lying
  wholly inside the aperture, on one build and one fixed schedule, reproduces the run
  with the exact prefactor: a structural comparison of one path with itself, as SEP 57's
  V1 was, and not a requirement on results between backends or builds, which are
  compared within rounding budgets as always (SEP 25). A run with populated steep
  columns changes everywhere, through the next evaluation of the response. Done in
  #1000.
- **V2 (A, not required).** The use case's angle sweep on a march V6 shows to be
  converged, or on the adaptive march: the cap from 60°, and the switch-off at 60°, 45°
  and 30°, compared in energy and spectrum at 45 cm. It would say whether the first
  failure at 60° was the angle, the form or the march. The default does not depend on
  it.
- **V3 (A).** The identity (3), as a test on both backends, in #1000: a lossless Kerr
  run in a uniform medium with a launch inside the aperture and inside the window, on an
  adaptive march. $G$ holds to $1.6\times10^{-7}$ while $F$ falls by $2.9\times10^{-4}$
  and partly returns. The test allows $10^{-6}$ on $G$: that allowance is for the
  evanescent residual of consequence 1, six times what is measured, and not for the
  march, whose tolerance does not move it. $F$ is held below $F(0)$ plus the same
  allowance, which is the bound with its residual and not a strict one.
- **V4 (B).** A band-filling Kerr march on the default grid agrees with `ffac = 6` to
  $10^{-9}$ in energy and disagrees with `ffac = 2` by more than $5\times10^{-5}$, on
  both backends; the parity catalogue's rows on the default grid; and, bin by bin, the
  cubic formed on the default grid against the direct sum over frequency indices, on
  every active bin including the band's two ends, where the coincident grid fails. Done
  in #1002.
- **V5 (B).** The timings of §4.3. Done; a device is not timed.
- **V6 (§4.4, not gating; recorded on #1004).** The second table of §4.4 on the use
  case's grid, with Kerr and Raman:
  the adaptive march, the low-storage march at 1 and 2 steps an interval on the $z_p/20$
  planes, and at 1 step on $z_p/40$, over 5 cm after the transient. Compared: the energy
  drift with its uncertainty, and the spectrum and the $k_\perp$ distribution at the end,
  between the two runs of equal step. Tolerance: the equal-step runs agree in energy to
  a tenth of the step's error. Decides whether §4.4's reading holds for the use case.

Nothing here runs at full length in the test suite: V6, and V2 if it is run, are
campaign measurements. Neither gates Final.

### 8. Documentation

- [The free-space model](../../../guide/free-space/model.md): §4.1 and §4.2, with the
  conditions of the identity and the projector argument for the angle. #1000 carries it.
- [Grids](../../../guide/setup/grids.md) and [conventions](../../conventions.md) §3: the
  oversampling, what is not alias free, and its cost.
- [Differences from Luna](../../../guide/workflows/luna.md): the envelope oversampling and
  the nonlinear aperture, neither of which Luna.jl has. In #1000 and #1002.

### 9. Compatibility and impact

- **A.** Every free-space run with columns beyond 45° changes, by the source it sent
  there. The configuration hash of every spatial run changes.
- **B.** Every envelope run without third harmonic changes where its spectrum reached
  the window's ends, and its nonlinear stage costs up to twice as much (§4.3). With
  `fft_size="auto"` the coarse size can round differently.
- **The kernel contract:** the aperture vector (#1000).
- **Luna.jl:** A and B are deliberate differences, recorded on the differences page.
- SEP 57 is Final and is not edited. Its §4.3 sentence that the nonlinear term keeps
  $\mathsf K_z^{-1}$ is superseded by §4.2 here.

### 10. Alternatives considered

- **One window for the profile's remainder and the nonlinear source.** It would give the
  two terms one invariant (§4.2, consequence 5). Not taken, for three reasons. The
  windows exist for different things: the profile's is a stiffness limit of a linear
  term some 300 times stronger than the Kerr term ($\Delta$ against $\delta n$), and
  carrying its obliquity to 45° would raise the remainder's rate about elevenfold; the
  aperture is the scalar model's limit and has nothing to do with the guide. Taking the
  profile's window for the source breaks the limit of a vanishing profile, whose window
  closes: the source would be paraxial everywhere, where the same run without a profile
  keeps the exact factor to 45°. And the shared invariant is not the flux outside the
  window, so the reported energy would oscillate there as it does now. Light much
  steeper than a weak guide is a real case (a tight focus through a written waveguide or
  a thermal lens, an overfilled or tilted launch, a collapse inside a guide), and its
  nonlinear obliquity, 3.5 % at 15° and 15 % at 30°, is physics the model has.
- **A symmetric projection,** the factor $\sqrt w$ on the field entering the responses
  as well as on the source leaving them, which makes the nonlinear term conserve $F$.
  One more factor per element; no run has shown a need.
- **A statistic for $G-F$.** Its weight diverges towards grazing incidence, so launch
  noise makes it large and hard to read; the transverse-edge and boundary monitors
  already flag light at steep angles.
- **An aperture at 60°.** §4.2: nothing the scalar model has right lies between 45° and
  60°, and the switch-off has never been run there.
- **No aperture, and refuse a fixed march on a grid with steep columns.** Every fine
  grid has them; an adaptive march would stall on them.
- **A launch-time warning on `h` times the steepest rate.** Built for #1000 and dropped:
  it overestimated by 4 to 50 times.
- **A hard cut at the aperture.** A discontinuous prefactor breaks the radial route's
  parameter expansion and has no advantage over the smooth step.
- **The least alias-free `ffac` for each band.** It would enlarge the state (§4.3).
- **Leaving `ffac = 2` and asking users to widen the band.** The previous advice. A
  supercontinuum fills whatever band it is given.
- **A band-aware plane spacing** (the proposal of #1004). Extra planes shorten the step
  and so reduce the gain, but in the small case of §4.4 the planes are not its cause,
  and extra planes cost transforms that extra steps do not. Set aside subject to V6.
- **An error control for the low-storage march.** Not proposed. The use case does not
  need the march (§4.4), and no memory-bound run has yet shown that the adaptive march
  is too costly for it. A later proposal would have to settle what the review of this
  draft found (Part III, R1, R2 and R9):
  - an embedded third-order solution on the march's four stages and the next step's
    first [6] gives $\lambda h(F_4-F_5)$, the local error of the *third-order* companion.
    Over a fixed length it falls as $h^3$ where the march's error falls as $h^4$, so it
    can steer a controller but is not an estimate of the error;
  - step doubling over one unit compares the two marches' energies directly, and needs a
    kept copy of the state, which is the memory a rejecting march would also need;
  - the steps chosen are run state: a resume and a parity test must replay them, and a
    control that cannot reject lags a fast-growing error.

### 11. Phases

Each phase is reported in Part II.

1. **The fixes.** Pull requests #1000 to #1003, merged by the ruling of §3. Verifies V1,
   V3, V4 and V5.
2. **Final,** in a pull request of documentation alone, once the fixes are merged.

### 12. Open questions

None is open. The maintainer decided Q1 to Q3 on 2026-12-11.

- Q1, the aperture's default angle: 45°, by the argument of §4.1.
- Q2, one window or two with a profile: two (§10).
- Q3, a statistic for $G-F$: none (§10).
- Q4 and Q5, a delayed kernel that outlives a periodic window and an ionisation response
  on one, were decided in #1001: both are refused.
- Q6, the low-storage march's error control, is withdrawn with that part (§10).
- Q7, whether the fixes merge before acceptance, was ruled by the maintainer on
  2026-12-11: they do (§3).

### 13. References

1. M. Kolesik and J. V. Moloney, "Nonlinear optical pulse propagation simulation: from
   Maxwell's to unidirectional equations," *Phys. Rev. E* **70**, 036604 (2004).
   doi:10.1103/PhysRevE.70.036604
2. S. A. Orszag, "On the elimination of aliasing in finite-difference schemes by
   filtering high-wavenumber components," *J. Atmos. Sci.* **28**, 1074 (1971).
   doi:10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2
3. J. Hult, "A fourth-order Runge–Kutta in the interaction picture method for simulating
   supercontinuum generation in optical fibers," *J. Lightwave Technol.* **25**, 3770
   (2007). doi:10.1109/JLT.2007.909373
4. J. A. C. Weideman and B. M. Herbst, "Split-step methods for the solution of the
   nonlinear Schrödinger equation," *SIAM Journal on Numerical Analysis* **23**, 485
   (1986). doi:10.1137/0723033
5. G. Bosco, A. Carena, V. Curri, R. Gaudino, P. Poggiolini and S. Benedetto,
   "Suppression of spurious tones induced by the split-step method in fiber systems
   simulation," *IEEE Photon. Technol. Lett.* **12**, 489 (2000). doi:10.1109/68.841262
6. S. Balac and F. Mahé, "Embedded Runge–Kutta scheme for step-size control in the
   interaction picture method," *Comput. Phys. Commun.* **184**, 1211 (2013).
   doi:10.1016/j.cpc.2012.12.020

## Part II — Implementation record

### Phase 1 report — the fixes

- **Scope:** phase 1, 2026-12-10 to 2026-12-11. Four pull requests, written before this
  SEP and revised during its review, merged to `main` on 2026-12-11 in the order
  #1001 (`fix/periodic-time-window`), #1003 (`feat/native-stiffness-indicator`), #1002
  (`fix/envelope-alias-free`), #1000 (`fix/free-space-grazing-prefactor`). Written by
  Opus 5.5 (AI); revised after the review of this SEP by Claude Fable 5.2 and Opus 5.5
  (AI), for John Travers. Each pull request's description ends with what its review
  round changed.
- **Delivered:**
  - *A, the aperture (#1000).* `src/solprop/spatial.py` (`NONLINEAR_APERTURE`, and
    `SpatialDispersion`'s `nonlinear_aperture`), the setting `nonlinear_aperture` of
    `SimulationSettings`, `src/solprop/translate/spatial.py`, `free.py`, `planar.py` and
    `radial.py` (the edge wavenumber `aperture_edge` and the one branch of the
    prefactor), the native problem and its checks, layout and setup;
    `tests/backends/test_free_aperture.py`; the manual's free-space model page and the
    kernel contract.
  - *B, the envelope grid (#1002).* `src/solprop/grid.py` (`ENVELOPE_FFAC`,
    `alias_free_ffac`, the crop path for every envelope grid, the coarse time axis taken
    from the fine one) and `src/solprop/processing/axes.py`;
    `tests/test_envelope_alias.py`, `tests/test_grid.py` and the guard
    `ON_THE_DEFAULT_ENVELOPE` on the parity catalogue's rows in
    `tests/legacy_geometry.py`; the manual's grids page, the primer and conventions §3.
  - *The fixed march's step (#1003).* The native stiffness indicator on the radial,
    mode-set and general modal routes; the warning in `src/solprop/translate/assembly.py`
    when `LowStorageRungeKutta()` takes a profile's lattice interval as its step with a
    nonlinear response; `tests/backends/test_low_storage_stiffness.py` and
    `tests/translate/test_index_profile.py`; the manual's pages on fixed schedules,
    steppers and guides; the gallery example `plot_13_graded_index_fibre` on the default
    `RungeKutta()`.
  - *The periodic window (#1001),* a fix recorded in §3 and not proposed here:
    `collar_fraction=0`, the wrapped Raman kernel, and the refusal of a delayed kernel
    that outlives the window and of ionisation responses.
- **Deviations from the proposal:** none in A or B. Three points that Part I does not
  state, each found in the review round:
  - The seam's field is named `aperture_edge`, where the pull request first had
    `aperture`: it holds a wavenumber, not an angle.
  - With an explicit `ffac` whose crop ratio is three, the coarse time axis had been one
    unit in the last place from the fine axis's samples. Every coarse axis is now taken
    from the fine one. Grids whose ratio is a power of two are unchanged bit for bit.
  - The periodic window's Raman check read the kernel's last samples, and passed a line
    that crosses zero there. It now reads the trailing tenth of the window (R23).
- **Decisions:** none beyond §12. No ADR was written.
- **Verification:**
  - CI passed on each pull request's last commit, and once on the four merged together
    with this SEP before any was merged: the test shards on macOS, Windows and Linux,
    the slow, coverage, no-native and lowest-dependencies lanes, the native quality
    lanes and wheels, and the documentation. The device builds were compiled there, not
    run. The combined run was made because a
    local merge had shown one test of #1001 fixing a fine-grid size that #1002's default
    doubles; that assertion was relaxed.
  - V1 and V3: `tests/backends/test_free_aperture.py`, both backends. In V3's case $G$
    holds to $1.6\times10^{-7}$ while $F$ falls by $2.9\times10^{-4}$ and partly returns.
  - V4: `tests/test_envelope_alias.py`, both backends, with the bin-by-bin comparison
    against the direct sum; the parity catalogue's envelope rows run on the default
    grid, and those that carry `ON_THE_DEFAULT_ENVELOPE` fail if they are moved off it.
  - V5: the timings of §4.3, on two Intel Xeon Gold 6240 with GCC 16.2, five interleaved
    rounds: 1.2 to 1.8 times on one thread, 1.0 to 2.1 times on 18.
  - §4.4: the indicator's value agrees between the backends to $5\times10^{-3}$ on one
    step above the limit. The gallery example's energy gain fell from $4.6\times10^{-4}$
    to $1.2\times10^{-5}$ on the adaptive march, its other printed numbers unchanged.
  - Not run in this phase: V2, which is not required; V6, which does not gate this SEP
    and was run after the merge (phase 2); a run on a device.
- **Sources checked:** as recorded in Part III at drafting. [1] was read again for §4.1:
  its scalar equation replaces the transverse projector by the identity.
- **Limitations:**
  - The default angle is one value for every route and polarisation. For a field
    polarised across its plane of tilt the scalar source is right at every angle, and
    45° removes 2 %, 9 % and 21 % of it at 50°, 55° and 60° (§4.2); such a run sets
    `nonlinear_aperture=math.pi / 2`.
  - The envelope grid is alias free for a cubic response only (§4.3).
  - The Cartesian, line and planar routes form no stiffness indicator on the native
    backend.
  - `LowStorageRungeKutta()` has no error control: the warning and the manual are the
    remedy (§4.4, §10).
- **Open questions:** none of Q1 to Q7 is open (§12). Left for after the merge, on
  [#1004](https://github.com/LupoLab/solprop/issues/1004): V6, the four runs on the use
  case's grid that show whether §4.4's reading of the fixed march's energy gain holds
  there. Phase 2 reports them.
- **Cost:** the four pull requests added 3 002 lines and removed 255, generated gallery
  output apart: 695 in `src/`, 246 in `native/`, 1 660 in `tests/`, 278 in the pages.
  §6 estimated about 2 700 with V3's test; the difference is the review round's tests
  and the manual's text on the fixed march.
- **Handoff:** phase 2 is this record.

### Phase 2 report — Final

- **Scope:** phase 2, 2026-12-12, Claude Fable 5.2 (AI) for John Travers, branch
  `docs/sep-0059-final`. Documentation alone, as §11 provides.
- **Delivered:** this record; the header's Status, Implementation and Manual pages; the
  file moved to the archive and its index row with it; a closing link to this SEP in the
  manual's sections on the nonlinear aperture, the envelope grid and the fixed march on
  a lattice, and on the differences page; the SEP cited in the release-note fragments
  `nonlinear-aperture.changed.md`, `envelope-alias-free.changed.md` and
  `low-storage-lattice-step.added.md`.
- **Deviations from the proposal:** one, in how V6 is read. V6 compares "the spectrum"
  between the two runs of equal step and gives a tolerance for the energy alone. On
  single bins the spectra of a noise-like continuum differ between any two lattices by
  the decorrelation of their fine structure, so the comparison is made on a spectrum
  summed in blocks of 13 THz or more.
- **Decisions:** none.
- **Verification:** `tests/test_seps.py` and the documentation checks. No code changed.
  V6 was run on 2026-12-12 on the merged tree (`main` at 0d1952c3, native backend, HIP
  build on an AMD Instinct MI300X), on the use case's grid with Kerr and Raman, 5 cm
  from the 45 cm plane, and is recorded [on #1004](https://github.com/LupoLab/solprop/issues/1004#issuecomment-7653742689), which is closed:
  - *The step's error.* `LowStorageRungeKutta()` at one step an interval on the
    $z_p/20$ planes ends $5.9\times10^{-3}$ above the adaptive march in energy, having
    lost a third of what that march loses; at two steps an interval it is within
    $6\times10^{-4}$.
  - *Planes moved at equal step* ($z_p/20$ at two steps against $z_p/40$ at one), as a
    fraction of the step's error: energy 0.02, the $k_\perp$ distribution 0.09, the
    spectrum in blocks of 12.8 THz 0.064. V6's tolerance, a tenth, is met by each. On
    single bins the spectrum gives 0.65, for the reason above.
  - *The lattice,* from two added adaptive runs at $z_p/40$ and $z_p/80$: the energy and
    the $k_\perp$ distribution converge at second order in the plane spacing (ratios of
    successive differences 3.59 and 3.22, against 3.73 for second order on these
    lattices), as SEP 57 §4.4 states. The adaptive march at $z_p/20$ is within
    $5\times10^{-5}$ of $z_p/80$ in energy.
  - So §4.4's reading holds for the use case: the gain is the fixed step's error and not
    the planes' spacing, and the band-aware plane spacing set aside in §10 subject to V6
    is not taken.
  - Not shown: the smoothed spectral difference between lattices, $2.8\times10^{-4}$,
    does not fall from $z_p/40$ to $z_p/80$ and may be what is left of the fine
    structure; the comparison is at one plane and on intensities; no linear control was
    run.
- **Sources checked:** nothing new.
- **Limitations:** those of phase 1.
- **Open questions:** none, and nothing is left over: #1004 is closed with V6's numbers.
- **Cost:** no code. The totals are phase 1's.
- **Handoff:** none. Tracking issue
  [#1005](https://github.com/LupoLab/solprop/issues/1005) closes with this phase.

## Part III — History

- 2026-12-11: Drafted, after an independent review of pull requests #1000 to #1003 and
  issue #1004. The measurements of §4.5 are the campaign's restarts as its run logs
  give them and a small case run for this draft on `numpy_ref` against the four pull
  requests merged together; its script is kept with the project's development records.
  The references' bibliographic data were checked against Crossref; the papers were not
  read again for this draft, and [4] and [5] are cited for the instability H2 names, not
  for a result used here. [6] was read for its construction (a third-order solution
  embedded in the fourth-order one, the fifth stage shared with the next step); (5) is
  derived here from the order conditions and its $\lambda$ is not taken from [6].
  Tracking issue: [#1005](https://github.com/LupoLab/solprop/issues/1005).
- 2026-12-11: AI review by Opus 5.5, recorded below (R1 to R16). Part I is unchanged.
- 2026-12-11: Scope narrowed by the maintainer after the review, and Part I revised: the
  nonlinear aperture and the envelope grid stay; the periodic window is recorded as a
  fix decided in #1001; the fixed march's step keeps its finding and the warning of
  #1003, and the error control is withdrawn. The maintainer ruled that #1000 to #1003
  merge as fixes ahead of acceptance. Every review point is answered below.
- 2026-12-11: Q1 to Q3 decided by the maintainer: 45°, on the transverse projector's
  factor (§4.1 gained that argument, and §4.2 what 45° gives up against a wider
  aperture); two windows; no statistic. The options that depended on them left §6 for
  §10, and the angle sweep (V2) is no longer required.
- 2026-12-11: The maintainer placed the use case's comparison of step against planes
  (V6) on #1004, not gating this SEP, confirmed the two refusals of #1001, and put the
  identity's test (V3) in #1000. The phases reduce to the fixes and Final.
- 2026-12-11: Additional AI review by OpenAI Codex, recorded below (R17 to R23), with
  three review threads on the pull request. Part I revised to each; answered below.
- 2026-12-11: Reviewed by John Travers and accepted in pull request #1006. Review
  status Reviewed. Final follows when #1000 to #1003 are merged.
- 2026-12-11: #1001, #1003, #1002 and #1000 merged, in that order, after CI had run the
  four together with this SEP. Phase 1 reported in Part II.
- 2026-12-12: V6 run on the use case's grid and recorded on #1004, which is closed:
  §4.4's reading holds there (phase 2 report).
- 2026-12-12: Final. Phase 2 reported; Manual pages filled in; archived.

### AI review — 2026-12-11

*Reviewer: Opus 5.5 (AI), with no part in the drafting.* I read the whole of Part I
against SEP 0 §6 and §7, with SEP 57 (§4.1 to §4.7, §5, §6.1 and the phase 1 report),
SEP 24 (§4, §6.2, §6.3), the free-space model page, conventions §3 and the
fixed-schedules page. I read the four pull requests' diffs and descriptions against
`main` and issue #1004. I re-derived the backward-wave estimate and its angles, the
longitudinal-component claim, every row of the table of forms, the flux derivative and
(3), the 29 % figure, the alias condition (4) and the least `ffac`, the periodised
kernel and the third-order conditions behind (5). A short numpy script checked the forms'
bounds, the rank of the order conditions, how the embedded estimate scales against the
true error on a model problem, and the exponent arithmetic of both tables of §4.5. I
spot-checked against the source: the aperture divisor (`spatial._aperture_divisor`,
`SpatialCoefficients::bounded`), `remainder_step` and `REMAINDER_STEP_LIMIT`, the lattice
subdivision (`_subdivided` in `translate/assembly.py`), `_check_window`, the periodic
kernel layout, the TDSE refusal, the field plasma source's certificate
(`translate/plasma_source.py`), the routes that hold register C (#1003) and the line
counts of the four branches. All of these agree with the SEP except where a point below
says otherwise. I ran no solprop simulation, so I could not reproduce the measurements of
§4.2 and §4.5, and I did not read the cited papers. I made no edits to Part I.

**R1. The embedded estimate (5) does not scale like the error it is meant to control.**
§4.5 (5), §6 D5, §7 V7, Q6. Priority: high.
*Problem.* $\lambda h(F_4-F_5)$ is the local error of the third-order companion,
$O(h^4)$ a step, while the march advances the fourth-order solution, whose local error
is $O(h^5)$. Summed over a fixed length, the estimate falls as $h^3$ and the true error
as $h^4$, so their ratio grows as $1/h$. Over V6's range of steps, 31 µm to 8 µm, the
ratio changes by a factor of four. V7's test is that the estimate "tracks it within a
factor of two over the range of steps", and D5 as written cannot pass it. V7 also
compares a field-norm estimate with an energy error. §4.5 shows the energy error scaling
as $P^2$, and nothing in the SEP relates the two norms.
*Evidence.* On $y'=i|y|^2y+i\cos(3z)\,y^2$, classical RK4 over $z=2$ at
$h=0.1, 0.05, 0.025, 0.0125$: true global error $5.9\times10^{-5}$, $4.3\times10^{-6}$,
$2.9\times10^{-7}$, $1.9\times10^{-8}$ (order 3.9); the summed $|h(F_4-F_5)|$ over the
true error, 52, 83, 151, 288. The ratio doubles with each halving. The third-order
conditions themselves check out: with nodes $(0,\tfrac12,\tfrac12,1,1)$ the
condition matrix has rank 4, its fourth and fifth columns are equal, and the family is
exactly the fourth-order weights with $\lambda$ moved from $b_4$ to $b_5$.
*Recommended change.* Say what D5 estimates and how a tolerance on it maps to the
quantity of §1. Either control on it with the third-order exponent and a calibrated
constant, or write V7's tracking test per estimator in terms of its known order. Note
that D3, by step doubling, can compare the *energies* of its two marches directly, which
D5 cannot. Make the stated preference for D5 conditional on this.

**R2. The memory argument against an adaptive march applies equally to D3, and D5's
"starts at two" rule is the costliest way round the planes.** §4.5 ("Why the low-storage
march is not simply made adaptive"), §6 D3 and D5. Priority: high.
*Problem.* (a) D3 needs a kept copy of the state while it probes. A run must fit at its
peak, so D3's peak memory equals that of a rejecting march that keeps $y_n$. On the
routes that hold C, that is A, B, C, the kept state and S for both. On the Cartesian and
line routes (A, B and S today) D3 adds one state and a rejecting embedded pair adds two:
the kept state and $F_4$. So the claim that keeping the state "is the state of memory the
march exists to save" does not separate D3 from a true adaptive low-storage march, which
would also bound a rapidly growing error properly (R9). (b) The estimate is unavailable
at a plane only because $F_5$ is *free* when the next step's first stage is formed
before any phase. One explicit evaluation of $F$ at $y_{n+1}$, before the plane's
multiplication, gives the estimate at a plane for 25 % of a step's evaluations. Doing it
on one interval in $M$ costs $1/(4M)$. "A run starts at two" doubles every run's cost to
the same end.
*Recommended change.* Add two options and compare all of them in a table: memory per
route, evaluations per unit, the lag before the step responds, behaviour at one step an
interval. The two options are D6, an explicit fifth stage at the end of every $M$-th
interval (no copy, no repeated march, $F_4$ in C where C is held), and D7, a rejecting
embedded pair with one kept state, which lands on the planes like the adaptive march.
Drop "starts at two" unless the comparison favours it.

**R3. The use case does not show why the default adaptive march is not the remedy.**
§2, §6 D, §10. Priority: high.
*Problem.* With a profile the default integrator is `RungeKutta()` (SEP 57 §5), and #1004
reports it flat on the default lattice. §2 says the run used the low-storage march
"because the state is large". The grid does not bear that out: 400 radial points by
24 576 bins is $1.6\times10^8$ bytes a state, and the fine scratch at 49 152 bins is
$3.1\times10^8$. An adaptive interaction-picture march holding about ten such volumes
needs under 2 GB, far inside any current GPU, assuming no other field-sized allocation
dominates. So part D must rest on cost, and the SEP compares none: no time per
centimetre for `RungeKutta()` against `LowStorageRungeKutta()` at the steps the control
would choose. If the adaptive march is as fast, D reduces to D1, a warning and the
documented "discover, calibrate, replay" route.
*Recommended change.* Add a V item, ahead of phase 3: the use case's cost per centimetre
under `RungeKutta()` at the tolerance that meets §1's target, against the low-storage
march at the steps of V6 that meet it. Add "use the default adaptive march" and "discover
with it, then replay" to §10 with their costs, and make phase 3 conditional on the
result.

**R4. The data of §4.5 do not force H1 over H2 for the use case, and V6 measures only
energy.** §4.5, §6 D4, §7 V6. Priority: medium.
*Problem.*
- **Table 1 cannot discriminate.** Step and plane spacing change together. Each row is
  read against the adaptive march *on the same planes*, so anything the lattice does in
  both runs cancels.
- **"No threshold" is not evidence against H2 here.** In a broadband field the
  phase-matching resonances are dense, so a lattice effect can also give a smooth power
  law.
- **Energy is the wrong observable for H2.** The planes are unitary and the Kerr term is
  conservative, so a lattice resonance moves power between columns without creating it.
  An energy *gain* needs a non-conservative error whatever drives it, and H1 and H2 can
  act together: a resonance feeds the columns where the step's error is largest.
- **Table 2 is the only discriminating evidence, and it is a different regime.** Its
  step error is $1.2\times10^{-4}$ in 4.9 mm, $2.4\times10^{-4}$ per cm, against the use
  case's $3.3\times10^{-3}$ per cm: fourteen times weaker. It also differs in band (400 to
  2400 nm against 345 to 7990 nm), radial points (200 against 400), window (1 ps against
  20 ps), field statistics (a seeded continuum against a developed supercontinuum) and
  backend. An instability with a threshold in power or band could sit below it there and
  above it in the use case.
- **The band-top dependence is asserted, not tested.** The claim that #1004's band-top
  dependence "enters through the step's error constant" is not tested by either table.

The arithmetic is right: pairwise exponents 3.18, 3.43 and 3.36 in Table 1 (3.32 by
least squares), and 3.68 and 4.28 in Table 2 (3.64 and 4.12 with the reference row's own
error removed). The power ratios are 0.254 and 0.260. Table 1's 3.3 against Table 2's
4 is not discussed. It suggests the use case is outside the asymptotic range (SEP 24
§4.4), which also biases a step-doubling estimate built on $p=4$ by
$15/(2^{3.3}-1)\approx1.7$.
*Recommended change.* Soften "two measurements decide for H1" to what Table 2 shows. In
V6, add a field comparison between equal-step runs on different lattices: the spectrum,
the $k_\perp$ distribution or the field at unit boundaries. Add the Raman response the use
case carries and one variation of the band's top. Defer the rejection of D4 to V6.

**R5. The explanation of why the $z_p/40$ run "read as flat" is speculative.** §4.5.
Priority: low.
*Problem.* From $3.3\times10^{-3}$ per cm at $z_p/20$, the gain at $z_p/40$ is
$2.1\times10^{-4}$ (order 4) to $3.4\times10^{-4}$ (order 3.3) per cm. The collar takes
$0.0075/45 = 1.7\times10^{-4}$ per cm. The net is $+0.4$ to $+1.7\times10^{-4}$ per cm,
0.2 % to 0.8 % over 45 cm: not a cancellation. #1004 also reports the adaptive march as
"flat", so the collar's loss was itself below the reading's resolution. The explanation
does not follow from the numbers.
*Recommended change.* State the resolution of the original reading, or drop the
sentence. Have V6 report drift rates with their uncertainty.

**R6. The rate bound of the switch-off is not the lowest of the bounded forms.** §4.2,
"The choice proposed", third bullet. Priority: medium.
*Problem.* The table's own "constant beyond" row has $1/\cos\theta_a = 1.414$ at 45°,
below the switch-off's $9/(8\cos\theta_a)=1.591$. Any form with $w=1$ at the edge has a
largest rate of at least $1/\cos\theta_a$, its value just inside. The switch-off pays
12.5 % above that floor in exchange for vanishing at grazing incidence. The other rows
check: the cap $2/\cos\theta_a$ at $x\to0$, the switch-off's peak at $x=3/4$, and the
limits of $1/w-1$ ($1/2x$ and $1/3x^2$).
*Recommended change.* Say that the switch-off has the lowest bound among the forms that
vanish at grazing incidence and are $C^1$ at the edge. The "constant beyond" form has a
kink at the edge (bad for the radial route's expansion, §10) and jumps to the clamp at
$\kappa=0$. Give those as the reasons it was not taken.

**R7. The three consequences of (3) need their conditions stated.** §4.2, §7 V3.
Priority: medium.
- *"Conserved exactly wherever $w>0$".* The sum in $dG/dz$ runs over the columns with
  $w>0$. The evanescent columns are excluded, yet they receive the clamped prefactor
  $-i\omega/2$ (the model page), hold field and enter $P$. So
  $dG/dz=-\mu_0\sum_{\rm evan}\omega\operatorname{Im}(E^*P)$, small and of either sign:
  not exact.
- *Result 1 needs an empty launch beyond the aperture, and that is fragile.* The weight
  of $G$ beyond the edge is $\kappa/(\omega w)=a/(\omega x(3-2x))$, which diverges
  towards grazing incidence. Any launch with content there (input noise, a seed spread
  over $k_\perp$) has $G(0)\gg F(0)$, and the bound is then vacuous.
- *"The loss is bounded by the content beyond the aperture" is wrong as headed.*
  $G-F=\sum(1/w-1)f_q$ with $f_q$ a column's flux, and the weight is unbounded
  ($\sim1/3x^2$). The loss can exceed the flux beyond the aperture by any factor. As an
  equality it is right.
- *$F$ can rise in the continuous model.* $dF/dz=\mu_0\sum_{\rm beyond}\omega(w-1)
  \operatorname{Im}(E_q^*P_q)$ has either sign. Only a rise above $G(0)$ is numerical,
  and V3's "never raises $F$" should read "never above $F(0)$".
- *What survives.* The spectral absorber and the default per-column transverse rate
  lower $F$ and $G$. A real-space collar and the profile's planes are not diagonal in
  the columns, and they can raise $F$. A passive Raman kernel lowers $G$ on a collared
  window. On a periodic window, a kernel truncated at $T$ and tapered over four samples
  need not be passive if it has not decayed. Q4's refusal covers that, and should say
  so.
- *With a profile, result 1 does not hold at all* (SEP 57 §4.3). "By result 1 the rise at
  60° was numerical" then needs the bound. If all the light beyond twice the numerical
  aperture sat at 60°, $F$ could exceed the invariant by at most
  $(1-\cos60°)=0.5$ of that power, so a rise to 1.04 needs at least 8 % of the power
  there. That is implausible, but it should be said.
- *$G$ is misdescribed.* It is not "the flux out to the nonlinear aperture": it is the
  flux inside plus the flux over $w$ beyond.

*Recommended change.* State these conditions beside (3) and the three results, and
correct the second heading and V3.

**R8. Part C's case for refusing ionisation is stronger than stated, and the image sum
can exceed one.** §4.4, §6 C, Q5, V8. Priority: medium.
*Problem.* The field plasma source's held-current certificate passes vacuously on a
periodic window. There `t_window_fine` is one everywhere, so its transform is zero at
every active (positive) frequency and its derivative is zero. The residual is 0, below
the $10^{-10}$ limit, with taper counts `[0, 0]`. A source whose form depends on a
collar closing the current is admitted with no collar. Separately, the dropped images of
§4.4 sum to $e^{-T/T_2}/(1-e^{-T/T_2})$, which is 4.5 for $T=20$ ps and $T_2=100$ ps:
"of order $T_2/T$", not "of order one".
*Recommended change.* Cite the certificate in §4.4 and make the refusal of Q5 there or
in translation, with a V8 row. Write the image sum's size as above.

**R9. Part D's design leaves resume, parity and fast-growing error unaddressed.** §6 D3
and D5, §5 D, §9. Priority: medium.
- *Resume.* The steps an interval, and D3's probe phase, are run state. A resume that
  starts again at the launch's count differs from the uninterrupted run by the step
  error, not by rounding. SEP 57 §4.4 says the checkpoint's format does not change; D
  changes it, and §9 does not say so.
- *Parity.* A threshold decision can fall differently on `numpy_ref` and native from
  rounding alone. The two runs then differ by the step error, which breaks SEP 0's
  parity rule.
- *Lag and rejection.* A non-rejecting control accepts every step taken before the
  estimate responds. For D5 that is one interval: harmless for the use case's
  centimetre-scale development, unsafe for a collapse or a filament. For D3 it is $M$
  units, which can be millimetres.
- *GPU.* D5's reduction can ride the per-step host sync the march already makes for the
  state's norm (SEP 24 §6.2). #1003 added two more syncs, and D5 should fold into the
  same transfer. D3 needs a device copy of the state per probe.

*Recommended change.* Record the steps the control chose as a `FixedSchedule` in the
output, so that a resume, a parity test or a rerun replays the record. Give the count
hysteresis. Name the checkpoint and run-request changes and the phase that makes them.
Say which events D cannot follow, and refuse or warn there.

**R10. One SEP for four changes, and Q7 omits a consequence.** §1, §11, Q7; SEP 0 §1 and
§2. Priority: medium.
*Problem.*
- **C needs no SEP.** It repairs defects (a damped wave, a zeroed sample, Raman restarted
  at every step) and adds refusals. SEP 0 §2 exempts "bug fixes … even when they …
  refuse public parameters".
- **D needs one of its own.** It is a new element of a numerical scheme with its whole
  design open, and it alone needs phases 2 and 3.
- **A and B qualify, and are already built.** A changes a physics default and B a
  convention, so both need a SEP.
- **Q7 omits a consequence.** If A and B merge before acceptance, the SEP becomes
  retrospective for them, which SEP 0 §1 excludes ("no SEP is written retrospectively
  for functionality that already exists"). Q7 should say so, and say that the
  maintainers can rule (SEP 0 §2).
- **B's cost is measured after it is adopted.** Phase 1 merges B's default and phase 2
  measures its cost (V5).

*Recommended change.* Split D into its own SEP, or keep one SEP and make each part
separately acceptable. Move C to its pull request with Q4 and Q5 decided there. Restate
Q7 with the SEP 0 §1 consequence. Put V5 before B's merge, or record it from #1002's
own benchmarks.

**R11. The success criterion and several tolerances are not stated.** §1, §7. Priority:
medium.
*Problem.* §1 promises agreement with the adaptive march "to a stated tolerance over the
lengths of §7, at a stated cost". §7 states neither the tolerance nor a cost target, and
the only lengths it gives are V6's 5 cm and V2's 45 cm. V6 has no tolerance. V2 lets its
own runs set the tolerance for "a resolved run keeps it small", which is circular. SEP 0
asks what sets each tolerance.
*Recommended change.* Give numbers, or the rule that sets them. One candidate: an
energy drift below the collar's true loss rate ($1.7\times10^{-4}$ per cm for the use
case), at no more than the adaptive march's cost (R3).

**R12. The divisor argument of §4.3 is a convention, and its cost is unstated.** §4.3,
§10. Priority: low.
*Problem.* Aliasing does not require the coarse size to divide the fine one: a spectral
crop works at any ratio. The requirement is solprop's invariant of coincident time
samples (conventions §3). For the use case the least alias-free value is
$2B/\Omega=2.78$, so `ffac = 4` costs 1.44 times the needed nonlinear stage.
*Recommended change.* Name the invariant and its reason. Record the overhead over the
least value.

**R13. Citation [2] is unverified for the cubic case.** §4.3, §13. Priority: low.
*Problem.* Orszag (1971) is, as far as I know, the source of the two-thirds rule for
*quadratic* terms. Condition (4) for a cubic is a generalisation, which the SEP derives
itself. I did not read the paper.
*Recommended change.* Write "derived here; the quadratic case is [2]", or cite a text
that treats cubic terms.

**R14. The record does not stand alone, and some context is missing.** §4.2, §4.5, §11
phase 1, Part III. Priority: low.
*Problem.*
- The decisive small case's script is "kept with the project's development records", and
  phase 1 cites "the review of 2026-12-11". Neither is public (SEP 0 §7).
- "A tenth of the energy in a random-phase continuum" does not say over which variable
  or with what spectrum.
- Table 1's restarts were Kerr-only runs from the 45 cm plane (#1004), while §2 names
  Kerr and Raman.
- #1000 recorded that the 60° run's content built up near grazing incidence in the outer
  quarter of $k_\perp$ and stopped on a radial-edge boundary error. That signature points
  at the cap's grazing source, which the switch-off removes, and §4.2 omits it. V2's
  switch-off-at-60° row is the one that separates the form from the angle.

*Recommended change.* Put the small case in the tree or specify it fully. Drop the
private references. Add the missing context to §4.2 and §4.5.

**R15. The aperture sets part D's error constant.** §4.5, Q1. Priority: low.
*Problem.* "The spread of $\kappa$ grows as $k\Delta$" holds for guided light only.
Unguided content populates columns out to the aperture, where the spread is
$k(1-\cos45°)=0.29k$ against $k\Delta\approx0.009k$, so the angle enters the step's error
constant. The SEP notes that the 60° evidence is confounded with the step. It should also
say that the converged step, and with it Q1 and the tolerance of Q6, depend on the angle.
*Recommended change.* Say so in §4.5, and run V6 at the angle Q1 settles.

**R16. The cost estimate for D looks low.** §6 Cost. Priority: low.
*Problem.* #1003, an indicator with no control, no seam field and no checkpoint change,
added about 200 lines of source. D on two backends adds a controller, a run-request field
with its frozen tables, a checkpoint field, refusals and records, estimated at 400
source lines. The total of about 2 000 for the pull requests is right (1 968 added).
*Recommended change.* Split the estimate by backend and by item.

**Overall.** The mathematics of §4.1, §4.3 and §4.4 is sound, and so are the identity (3)
and the order conditions behind (5). The statements about the code are accurate. Parts A
to C are close to ready once R6 to R8 and R11 are answered, and R10's question of scope
is decided. Part D is not ready. Its estimator does not track the error V7 holds it to
(R1). The options leave out cheaper or stronger designs at the same memory (R2). The use
case does not show that the adaptive march it replaces is too costly (R3). The inference
that rejects a lattice cause rests on one weaker, narrower case and on energy alone (R4).
R1 to R4, R10 and R11 block acceptance. The others are corrections the drafting agent
can make in the response.

### Response to review — 2026-12-11

*Drafting agent: Claude Fable 5.2.* The maintainer decided the scope the review asked
about (R10) on the same day: this SEP covers the aperture and the envelope grid; the
periodic window is recorded as a fix decided in its pull request; the fixed march's step
keeps its finding and a small remedy, and the error control is withdrawn. He also ruled
that the four pull requests merge as fixes. Part I was revised accordingly, and every
point is answered below. Section numbers are those of the revised Part I; the old §4.4
(the periodic window) is now part of §3 and the old §4.5 is §4.4.

- **R1 (accepted).** The estimate (5) is the third-order companion's local error and
  falls a power of $h$ more slowly than the march's. The error control is withdrawn
  (§10), and (5) with its derivation left Part I; §10 keeps the finding in one
  sentence, for whoever proposes a control later. V7 is gone with it.
- **R2 (accepted).** Step doubling needs the kept state a rejecting march would also
  need, so memory does not separate them, and "starts at two" was the costly way round
  the planes. §10 records the first; the options table the review asks for belongs to a
  later proposal and is not attempted here.
- **R3 (accepted).** The use case did not need the low-storage march: a state is
  157 MB. §2 no longer says "because the state is large", and §4.4 gives the comparison
  that exists (seven evaluations a step against four; on the use case's grid the
  adaptive march cost about what the low-storage march costs at half the interval). The
  remedy is the review's D1: a warning at translation and the manual, both in #1003,
  with the radial gallery example moved to the adaptive march.
- **R4 (accepted in part).** §4.4 now says that the first table cannot separate the
  step from the planes, that a smooth law is not evidence against a lattice effect, and
  that the small case is fourteen times weaker and differs in band, grid, window, field
  and backend. It adds the review's own argument as the strongest one: unitary planes
  and a conservative Kerr term cannot create energy, so a gain is the integrator's
  whatever shapes it. "Two measurements decide" became "one argument and two
  measurements bear on that". V6 gained the spectrum and the $k_\perp$ distribution
  between equal-step runs, Raman, and a tolerance; the band-aware plane spacing is set
  aside subject to V6 rather than rejected (§10). Not taken: a variation of the band's
  top in V6. With the control withdrawn, the band's part in the error constant no
  longer decides anything here, and §4.4 states it as an expectation, not a result.
- **R5 (accepted).** §4.4 gives the reading's numbers and says it shows neither
  convergence nor an exact cancellation. V6 reports drift with its uncertainty.
- **R6 (accepted).** The table of §4.2 has the edge's smoothness as a column, the text
  gives the floor $1/\cos\theta_a$ and says the switch-off is the lowest of the forms
  that vanish at grazing incidence with a continuous slope, and the constant form's
  kink and its grazing source are the reasons given for not taking it.
- **R7 (accepted).** §4.2 is rewritten around the identity with its conditions: the
  evanescent columns' term in $dG/dz$; $F\le G(0)$ as the statement, with $F$ free to
  move below it; the loss as an equality with an unbounded weight; the launch condition
  and why noise defeats it; which linear terms lower $F$ and $G$ and which do not
  conserve $G$; the Raman condition on a periodic window; no common invariant with a
  profile, with the bound $1/\cos\theta-1$ on what light between the windows can do to
  $F$; and $G$ described as what it is. V3 reads "never takes $F$ above $F(0)$". The
  60° rise is discussed with the 8 % figure.
- **R8 (accepted).** §3 cites the vacuous certificate as the reason the ionisation
  refusal is needed and gives the image sum as $e^{-T/T_2}/(1-e^{-T/T_2})$, 4.5 in the
  review's example. #1001 implements both refusals with tests.
- **R9 (accepted).** Recorded in §10 as what a later control must settle: the chosen
  steps are run state, and a control that cannot reject lags a fast-growing error.
- **R10 (decided by the maintainer).** See the first paragraph. The periodic window is
  out of scope under SEP 0 §2; the control is withdrawn rather than split off, since no
  run yet needs it. §3 states that the ruling makes the SEP a record after the fact for
  A and B and why. B's cost is now measured (§4.3, V5).
- **R11 (accepted).** §1 names the criterion; V2, V4 and V6 carry numbers with the rule
  that sets each.
- **R12 (accepted).** §4.3 names the invariant (coincident time samples) as the reason
  for the divisor, and gives the use case's least value, about 2.8, and the overhead,
  1.44.
- **R13 (accepted).** §4.3 says (4) is derived here and cites [2] for the quadratic
  rule only.
- **R14 (accepted).** The small case is specified in full in §4.4 (the continuum's
  band, amplitude and phase, the beam, the split of the energy). Phase 1 no longer
  cites a review. The first table is labelled Kerr only, from the 45 cm plane. §4.2
  gives the 60° run's signature and both readings of it, and V2 has the switch-off at
  60° beside the cap. The small case's script stays with the project's development
  records, as the index of this folder says campaign harnesses are.
- **R15 (accepted).** §4.4 says the step a run needs depends on the aperture's angle,
  with the two spreads.
- **R16 (moot).** The estimate for the control is gone with it. §6 gives the four pull
  requests' size as measured (about 2 700 lines added) and small figures for what
  remains.

Trivial corrections made in passing: reference [4]'s journal is written out, which the
spelling check asked for.

### Additional AI review — 2026-12-11

*Reviewer: OpenAI Codex (AI).* I reviewed the revised proposal at `aa6e5464`, the four
sister PRs and the updated comparison on #1004. I ran the new V3 test from #1000
(`35c14d17`) and the envelope aliasing tests from #1002 (`2a73d10e`) on both
`numpy_ref` and native CPU. All passed. The questions below concern the interpretation
of those results and the conditions users can rely on. I did not repeat the GPU campaign.

**R17. Carry the evanescent work into the launch bound (§4.2, V3).** Equation (3)
gives $F(z)\le G(z)$. To replace the right side by $G(0)$ one needs the integral of
$dG/dz$, whose evanescent term has either sign. For the stated launch inside the
aperture, the exact accounting is

$$
F(0)-F(z)=[G(z)-F(z)]-[G(z)-G(0)] .
$$

Can the SEP and the free-space manual give the bound with this residual, and identify
the case in which it vanishes? In V3 the largest relative drop in $F$ at a saved
plane was $2.92\times10^{-4}$. On `numpy_ref` the largest relative
change in $G$ was $1.63\times10^{-7}$ at the test's `rtol=1e-8` and
$1.62\times10^{-7}$ with both controller tolerances tightened a hundredfold. What
sets the remaining error? The assertion allows $10^{-6}$. Please distinguish that
allowance from the step tolerance in V3 and from a strict upper bound on $F$.
[V3 test](https://github.com/LupoLab/solprop/blob/35c14d1728c64ab875147bd8ea58204cd7b09490/tests/backends/test_free_aperture.py)

**R18. State where the weights and the source are fixed (§4.2).** On an admitted
radial gas-pressure path, the linear amplitude transport preserves each column's
$f_q$, while its angle and $w_q(z)$ can change. Even in a transparent medium this
adds $\sum_q f_q\,\partial_z(1/w_q)$ to the transport of $G$. A temporal collar
introduces a different term. With a real instantaneous response $P=g(t)E^3$,
integration by parts gives $\int E\,\partial_tP\,dt=\tfrac14\int g' E^4\,dt$
for vanishing boundary terms. The source stage applies this gate even with the rate
absorber disabled. Can the conservation statement specify a fixed medium and a
constant source gate, or account for these terms when the field reaches the taper or
the aperture moves? [Radial amplitude transport](../../../guide/free-space/flux.md#radial-gas-paths-forward-amplitude-transport)

**R19. Separate the measured step error from a bound on profile energy (§4.2, §4.4).**
At one frequency, let $Y$ be the diagonal matrix of axial admittances. A unitary
profile plane $U$ changes the reported flux by $E^\dagger(U^\dagger YU-Y)E$ when
it mixes columns of different admittance, and that change can have either sign.
The comparison of metrics in §4.2 bounds their difference for a given field. What
bounds the accumulated exchange when successive linear and Kerr evolutions preserve different
metrics? In particular, what justifies the estimate that a 4 % rise would require
about 8 % of the power beyond the profile window? Please attach the conclusion about
the step to the fixed-plane refinement that measures it. The four runs now specified
on #1004 provide that comparison for the production case when their results arrive.
[Related review thread](https://github.com/LupoLab/solprop/pull/1006#discussion_r4888235778),
[V6 protocol](https://github.com/LupoLab/solprop/issues/1004#issuecomment-7621729714)

**R20. Quantify which polarisation pays for the 45° default (§4.1, §4.2, V1).** On a
line grid with wavevectors in the $x$–$z$ plane and $\mathbf P$ along $y$, the
transverse projector leaves the source intact at every angle. At 60° the default
therefore reduces a correctly projected source amplitude by 20.7 %. Can the manual
give this example beside the in-plane factor of two? The 29 % cone fraction also
assumes a scalar source radiating uniformly per solid angle. For an $x$-directed
electric dipole the azimuthally averaged *power* pattern is proportional to
$(1+\cos^2\theta)/2$. The forward fraction inside 45° is then
$1-(3c+c^3)/4=0.381$ with $c=\cos45°$. Both fractions describe a hard cone. The
implemented taper still radiates beyond it. For V1, can the guarantee inside the
aperture refer to the prefactor on a given source? Changes to populated steep columns
can feed back into shallow ones at the next Kerr evaluation. The whole-field comparison
in #1000 deliberately uses a grid lying entirely inside the aperture.
[TE review thread](https://github.com/LupoLab/solprop/pull/1006#discussion_r4888235796),
[V1 tolerance discussion](https://github.com/LupoLab/solprop/pull/1006#discussion_r4888235787)

**R21. Give the longitudinal assumption behind the backward-wave estimate (§4.1).**
The factor $1/(2\kappa)$ from averaging a backward source along $z$ assumes a
forward-phased drive, with mismatch about $2\kappa$. A polarisation component
phase-matched to the backward wave accumulates over its source length. A small local
$\delta n/n$ alone supplies no bound on that length. Can the 88° and 80° estimates
be labelled for a weak, slowly varying, forward-phased Kerr drive, including what
field the quoted 1 % is relative to? Please also state whether (1) assumes a transparent
medium. For the manual's $k_z=\kappa+i\eta$ with $\eta>0$ for loss, the implemented
internal linear coefficient is $-\eta-i\kappa$, whereas $-ik_z$ gives gain.

**R22. Specify the support in the alias-free guarantee (§4.3, V4).** At $P=2B$,
the upper cubic product wraps to $2b-a-P=a$. It lands on an occupied bin if both
endpoints of the stated closed band carry field. The strict inequalities in
`TimeGrid.active_mask` exclude the collar feet in #1002, so the equality case works
with *those* edges. Can (4) say which edges define $B$? Also, multiplication of the
cubic by a nonconstant temporal gate convolves its spectrum with the gate spectrum.
The support proof applies to the bare cubic on the periodic time grid. A pulse reaching
the time collar requires a separate window-convergence check. Please carry those
conditions into the user-facing guarantee. A band-edge test comparing the retained
complex source bins with a directly summed cubic convolution could verify this
distinction independently of V4's integrated energy.
[Grid and active mask](https://github.com/LupoLab/solprop/blob/2a73d10ea255c7755843d6bb7963217eb8d70fce/src/solprop/grid.py)

**R23. The periodic Raman refusal can accept a long-lived line (§3, Q4).** I tested
#1001 at `e9eba75d` with a periodic grid of 131072 fine samples, $T=32.768$ ps, and
one `normalised_damped_oscillator` at angular frequency $2\pi/T$ with $T_2=5T$.
`raman_coefficients` admitted it at constant positive density. The last five tapered
samples were below $2.1\times10^{-4}$ of the peak because the sine crosses zero at
$T$. The decay envelope there is still $e^{-1/5}=0.819$. In this example every omitted
period is in phase, so the omitted kernel is **4.52 times** the first period's
untapered kernel. For a general oscillation frequency the images carry different
phases, and the geometric sum in §3 describes their envelope. Can #1001 check decay
independently of the phase at the edge, with this line as a regression case, before
the SEP records a general refusal? The 20 ps silica use case has a much shorter
response. [Periodic residual check](https://github.com/LupoLab/solprop/blob/e9eba75d6f07ec19669c0cf7c3841cc7f2cc5b89/src/solprop/translate/raman.py)

### Response to the additional review — 2026-12-11

*Drafting agent: Claude Fable 5.2.* This answers R17 to R23 and the three review threads
the same reviewer left on the pull request (C1 to C3 below). Part I was revised to each;
where a point asked for a change in a pull request, the change is there.

- **R17 (accepted).** §4.2, consequence 1, now gives the exact accounting for a launch
  inside the aperture, $F(0)-F(z)=[G-F](z)-[G(z)-G(0)]$, and the bound with its
  residual. The residual is the work on the evanescent columns and vanishes on a grid
  that has none in the active band. What sets the $1.6\times10^{-7}$ of V3 was
  measured: it does not move with the march's tolerance (the reviewer's finding,
  repeated); it rises to $6.6\times10^{-7}$ on a radial grid of twice the points, which
  has more evanescent columns; and on a line grid, whose transform is exactly unitary,
  the same case leaves $5.6\times10^{-10}$ for an exchange of $1.6\times10^{-6}$. Its
  ratio to the exchanged energy is 3 to $6\times10^{-4}$ in all three. So it is neither
  the step nor the Hankel transform; it is the evanescent term. V3 says what the
  $10^{-6}$ allowance is for, and that the bound on $F$ carries the residual. The
  test's comments in #1000 say the same.
- **R18 (accepted).** Consequence 4 now states both conditions: weights fixed along z,
  with the term $\sum_qf_q\,\partial_z(1/w_q)$ that a radial gas-pressure path adds, and
  a source that is not gated, with the term $\tfrac14\int g'\chi E^4\,dt$ of the temporal
  window. V3's case is a uniform medium with the pulse inside the flat part of the
  window.
- **R19 and C1 (accepted).** The claim that unitary planes and a conservative Kerr term
  cannot create energy held only for light inside both windows. §4.4 now says so, gives
  the plane's change of the reported flux outside the remainder's window, calls the
  argument an indication and not a proof, and attaches the conclusion to the refinement
  at fixed planes: the second table for the small case, V6 for the use case.
  Consequence 5 no longer turns the difference between the two conserved quantities
  into a bound on what accumulates, and the estimate that a rise to 1.04 would need 8 %
  of the power beyond the window is withdrawn with it. The manual's advice in #1003 is
  the refinement itself (two steps an interval against one, or the adaptive march), so
  a user is not told to shorten the step for a change that survives it.
- **R20 and C3 (accepted).** §4.1 gives the line-grid case in which every column is
  tilted across the polarisation and the scalar equation is exact. §4.2 no longer says
  nothing right is lost: it gives the 2 %, 9 % and 21 % of a correct source that the
  default removes at 50°, 55° and 60° for that polarisation, says the default is one
  angle chosen for the mixed case, and lists such a field among the cases that ask for
  `math.pi/2`. The cone fractions are both given, 29 % for the scalar equation's
  source and 38 % for a dipole, and labelled as a hard cone's. The manual page in #1000
  carries the same. The maintainer was told of this qualification when he accepted.
- **C2 and the last part of R20 (accepted).** V1 no longer asks for results unchanged
  bit for bit. It states the guarantee on the prefactor of a column inside the aperture,
  describes the whole-run comparison as a structural check of one code path on a grid
  lying inside the aperture, and says that a run with populated steep columns changes
  everywhere.
- **R21 (accepted).** §4.1 labels the backward-wave estimate (a weak, slowly varying
  drive phased with the forward wave; relative to the forward field of the same
  column), names the case it does not cover (a polarisation phase-matched to the
  backward wave), and says that (1) is written for a transparent medium, with the sign
  of the root in an absorbing one.
- **R22 (accepted).** §4.3 says which edges define the band, why the equality is safe,
  and that the rule is for the bare cubic on the periodic fine grid; a field reaching
  the temporal collar is listed among what it does not cover. The test the reviewer
  proposes, the cubic's source bins against the direct sum over frequency indices, is
  added to #1002 and to V4, and the grids page there carries the conditions.
- **R23 (accepted).** A defect of #1001, fixed there: the periodic check reads the
  kernel over the trailing tenth of the window, and the reviewer's line (one period in
  the window, $T_2=5T$) is its regression case. §3 says how the check reads the decay
  and that the image sum is of envelopes.

### Human review — 2026-12-11

*Reviewer: John Travers.* Read Part I as revised after the first AI review and the
decisions of Q1 to Q3, with no further points, and accepted it. He asked whether part B
covers field grids as well as envelope grids, and whether field grids have the same
aliasing. §4.3 now answers: they are not affected at their default oversampling, 6,
which has always left the cubic's products outside the band.
