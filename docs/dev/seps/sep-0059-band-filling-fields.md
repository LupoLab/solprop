# SEP 59 — Band-filling fields on the free-space grids: the nonlinear aperture, alias-free envelope grids, periodic windows and the fixed march's step

| | |
|---|---|
| **SEP** | 59 |
| **Title** | Band-filling fields on the free-space grids: the nonlinear aperture, alias-free envelope grids, periodic windows and the fixed march's step |
| **Author** | John Travers |
| **Drafting agent** | Claude Fable 5.2 |
| **Status** | Draft |
| **Review status** | In review |
| **Reviewers** | Opus 5.5 (AI) |
| **Type** | Change |
| **Created** | 2026-12-11 |
| **Resolution** | — |
| **Requires** | [SEP 57](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0057-transverse-index-structure.md) (the transverse index profile and its lattice); [SEP 24](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0024-low-storage-interaction-picture-runge-kutta.md) (the low-storage march); [SEP 21](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0021-absorbing-boundaries.md) (the temporal collar) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | — |
| **Manual pages** | — |

## Part I — Proposal

### 1. Abstract

A continuous wave of 185 kW in a graded-index fibre, followed until its supercontinuum
fills a band of four and a half octaves, found four weaknesses in solprop in one run. Each
appears only when a strong field fills the whole of the grid: its band, its time window
and its transverse wavenumbers. This SEP sets down the model behind each remedy and
decides what the first pull requests left open.

- **A. The nonlinear aperture.** The free-space prefactor $1/\operatorname{Re}k_z$ is
  unbounded at grazing incidence. The source is switched off smoothly beyond an aperture
  angle, 45° by default. This SEP derives what that conserves, states where the exact
  prefactor is still the physics, and asks for the measurement that separates the
  aperture from the step error of part D, with which its first evidence was mixed.
- **B. Alias-free envelope grids.** An envelope grid without third harmonic is
  oversampled twice by default (`ffac = 4`), so that a cubic response's products cannot
  fold into the band. A changed convention of [conventions](../conventions.md) §3.
- **C. Periodic windows.** `collar_fraction=0` is a periodic time window. Delayed
  responses wrap around it; responses with a time-ordered state have no meaning on it.
- **D. The fixed march's step on a lattice.** `LowStorageRungeKutta()` on a transverse
  index profile takes the lattice's intervals as its steps. That step was qualified for
  the linear guide only. With a strong band-filling field its fourth-order error in the
  nonlinear term is a steady gain of energy. An accuracy control is proposed.

Success is judged by the graded-index case itself: with the defaults this SEP fixes, its
energy on a fixed march agrees with an adaptive march's to a stated tolerance over the
lengths of §7, at a stated cost.

### 2. Motivation and scope

**The use case.** A continuous wave of 185 kW at 1064 nm, launched with a 10 µm radius
into a parabolic graded-index fibre (GeO₂-doped core, $a$ = 26 µm, $\Delta$ = 0.0088),
propagated for up to 2 m with Kerr and Raman responses. The grids: 400 radial points over
78 µm; an envelope grid of 345 nm to 7990 nm with 24 576 bins; a periodic window of
20 ps. The run uses `LowStorageRungeKutta()` on the profile's lattice, on a GPU, because
the state is large. Every part of this SEP was found there:

| Part | What happened |
|---|---|
| A | With the exact prefactor the run diverged within 2 mm, sooner on a finer grid |
| B | On coincident envelope grids the energy rose to 2.24 times the launch by 1.94 m, the growth in the blue |
| C | A "collar-free" window damped the wave, zeroed its first sample, and started the Raman response from rest at every step |
| D | On the default lattice the energy rose by 0.33 % per centimetre once the spectrum filled the band |

**In scope.**

- The model and default of the nonlinear aperture on the radial, Cartesian, line and
  planar routes, with and without a transverse index profile.
- The default oversampling of an envelope grid without third harmonic.
- The meaning of `collar_fraction=0`, and which responses a periodic window admits.
- The accuracy of a fixed low-storage march between the planes of a profile's lattice.

**Out of scope.**

- The native stiffness indicator ([#1003](https://github.com/LupoLab/solprop/pull/1003)):
  a diagnostic that changes no model. It is cited where part D needs it.
- Recipes and the GUI for a profile ([#998](https://github.com/LupoLab/solprop/issues/998)).
- A vector or bidirectional model for light near grazing incidence. Part A regularises
  that region; it does not model it.
- Envelope responses that are not cubic (the envelope plasma source, a quintic term): part
  B does not make them alias free, and says so.
- An adaptive lattice. The planes stay a fixed map (SEP 57 §4.4).

### 3. Context

**What exists.**

- *The prefactor.* The [free-space model](../../guide/free-space/model.md) gives every
  propagating column the prefactor $-i\omega^2/(2\varepsilon_0c^2\kappa)$,
  $\kappa=\operatorname{Re}k_z$, and clamps only evanescent columns. SEP 57 §4.4 met the
  same factor in the profile's linear polarisation and windowed it: the obliquity
  correction $\mathsf R=(k\mathsf K_z^{-1}-1)U$ acts only on transverse wavenumbers below
  twice the guide's numerical aperture. SEP 57 §4.3 kept the nonlinear term's
  $\mathsf K_z^{-1}$ whole.
- *The envelope grid.* [Conventions](../conventions.md) §3 gave an envelope grid without
  third harmonic `ffac = 2`, coincident coarse and fine grids, as Luna.jl's envelope grid
  has.
- *The window.* SEP 21 put the temporal collar outside the request. `collar_fraction=0`
  was documented as "no room for a temporal collar"; it built a collar of zero width at
  the ends of the realised window.
- *The fixed march.* SEP 24's low-storage march replays a schedule and has no error
  estimate. Elsewhere it is refused without a schedule, and its accuracy is calibrated
  from outside ([fixed schedules](../../guide/numerics/fixed-schedules.md)). SEP 57's
  phase 1 let a profile run take its lattice's intervals as the schedule, capped only by
  the remainder's stability bound, `h max|R| <= 1`
  (`translate.index_profile.remainder_step`).

**The pull requests.** Parts A to C were written as fixes, at the maintainer's request,
before this SEP; each is open and passes CI:
[#1000](https://github.com/LupoLab/solprop/pull/1000) (A),
[#1001](https://github.com/LupoLab/solprop/pull/1001) (C),
[#1002](https://github.com/LupoLab/solprop/pull/1002) (B) and
[#1003](https://github.com/LupoLab/solprop/pull/1003) (the indicator). This SEP is
written against them: where it says "as implemented" it means those branches, and §11
lists what it would change in them.

**Issues.**

- [#1004](https://github.com/LupoLab/solprop/issues/1004), the energy gain on the default
  lattice: part D answers it, and corrects its reading of the cause (§4.5).
- [#998](https://github.com/LupoLab/solprop/issues/998): untouched. The recipe form of
  `nonlinear_aperture` (§5) is independent of it.
- [#988](https://github.com/LupoLab/solprop/issues/988) and
  [#991](https://github.com/LupoLab/solprop/issues/991), SEP 57's follow-ups: untouched.

### 4. Theory

Fields are in the frequency domain in the internal convention of
[conventions](../conventions.md) §2, a forward wave $e^{-ik_zz}$, as in SEP 57 §4. A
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

$1/\kappa$ is not an approximation of the projection: a sheet of polarisation radiates
into a plane wave at angle $\theta$ with amplitude proportional to $1/\cos\theta$. Two
approximations sit beside it, and they limit it differently.

- **One direction.** (1) drops the backward wave that $P$ also drives. Its amplitude,
  relative to the forward wave's, is of order $\mu_0\omega^2|P|/(4\kappa^2|E|)$: for a
  Kerr index change $\delta n$, about $\delta n/(2n\cos^2\theta)$. The one-way equation
  therefore holds while $\cos^2\theta\gg\delta n/n$. Asking for a backward wave under
  1 % of the forward one, that is every angle below about 88° for the use case
  ($\delta n\approx3\times10^{-5}$), and below about 80° for an index change of
  $10^{-3}$, near the damage threshold of a glass.
- **A scalar field.** solprop propagates transverse components and takes the response
  from them alone. A wave at angle $\theta$ has a longitudinal component of relative size
  $\tan\theta$ in the plane of incidence, which the scalar response neither sees nor
  drives. That error is of order one by 45°.

So the exact prefactor is the physics of the one-way model almost to grazing incidence,
and it is the scalar model, not the one-way model, that has no claim on steep columns.
Both statements matter in §4.2: the first says a regularisation near $\kappa=0$ removes
nothing the model describes; the second gives the reason to place it well inside.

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
The forms considered are functions of $x=\kappa/a$ beyond it:

| Form | $w(x)$, $x<1$ | Source at grazing incidence | Largest rate over the axial one |
|---|---|---|---|
| Exact | 1 | unbounded | unbounded |
| Cap (first version of #1000) | $2x/(1+x^2)$ | $2/\cos\theta_a$ | $2/\cos\theta_a$ |
| Switch-off (as implemented) | $x^2(3-2x)$ | 0 | $9/(8\cos\theta_a)$ |
| Constant beyond | $x$ | $1/\cos\theta_a$ | $1/\cos\theta_a$ |

**The energy.** The reported energy is the axial flux,
$F=\sum_q(\kappa_q/\omega)|E_q|^2$ up to a constant (SEP 34). From (2), in a lossless
medium,

$$
\frac{dF}{dz}=\mu_0\sum_q\omega\,w_q\operatorname{Im}\bigl(E_q^*P_q\bigr).
$$

With $w\equiv1$ the sum is, by Parseval, $\int\!\!\int E\,\partial_tP$, which vanishes for
an instantaneous lossless response: the identity the routes have always had. With an
aperture it does not vanish, but a second quantity is conserved exactly wherever $w>0$:

$$
G=\sum_q\frac{\kappa_q}{\omega\,w_q}\,|E_q|^2,
\qquad
\frac{dG}{dz}=\mu_0\sum_q\omega\operatorname{Im}\bigl(E_q^*P_q\bigr)=0 .
\tag{3}
$$

Since $w\le1$, $F\le G$, and $G-F=\sum_{\rm beyond}(1/w_q-1)(\kappa_q/\omega)|E_q|^2$ is
carried only by columns beyond the aperture. Three consequences, for every form of the
table with $w\le1$:

1. **The reported energy cannot rise above $G(0)$.** A launch with nothing beyond the
   aperture has $G(0)=F(0)$, so in the continuous model a lossless instantaneous response
   can only *lower* the reported energy, by what it sends beyond the aperture. A rise is
   numerical.
2. **The loss is bounded by the content beyond the aperture.** $F(0)-F(z)$ is the
   weighted energy there. A resolved run keeps it small, and an edge statistic can
   report it.
3. **The forms differ in what a grazing column receives, not in this bound.** The
   weight $1/w-1$ grows towards grazing incidence for each of them (as $1/2x$ for the
   cap, as $1/3x^2$ for the switch-off). The cap feeds a grazing column at up to
   $2/\cos\theta_a$ axial rates, the switch-off not at all.

A passive delayed response (Raman) can only lower $G$. Result 1 therefore holds for Kerr
with Raman too.

**With a transverse index profile.** SEP 57's linear generator conserves
$E^\dagger\mathsf A_{\rm lin}^{-1}E$ with $\mathsf A_{\rm lin}=1+W(k\mathsf K_z^{-1}-1)$:
the flux inside the remainder's window $W$ (twice the guide's numerical aperture, about
15° for the use case) and the plain norm outside it. The nonlinear term conserves $G$,
which is the flux out to the nonlinear aperture. Between the two windows the linear and
nonlinear terms conserve different quantities, so a field with power there has no exact
invariant. SEP 57 §4.3 accepted the linear half of this ("oscillates, without drift, by an
amount bounded by the power outside the window"). This SEP records that the same power
bounds the nonlinear half, and §12 Q2 asks whether the two windows should be one.

**The choice proposed.** The switch-off, as implemented, at 45°:

- it removes the source where the scalar model has no claim (§4.1), and nowhere the
  angle is below 45°, where every result is unchanged bit for bit;
- its prefactor meets the evanescent clamp continuously in practice (both are zero or
  negligible at $\kappa=0$), where the exact one and the cap jump;
- its rate bound, 1.59 axial rates, is the lowest of the bounded forms at a given angle.

What 45° removes should be stated to users, because it is not always negligible:

- A source smaller than the wavelength radiates mostly at steep angles. For a point-like
  sheet source the power radiated forward into the cone $\theta<\theta_a$ is the fraction
  $1-\cos\theta_a$ of the whole: 29 % at 45°. Long-wavelength emission from a narrow
  filament (terahertz or far-infrared generation) is such a source. Those runs set
  `nonlinear_aperture=math.pi/2` and an adaptive march; the manual says so.
- Focusing beyond a numerical aperture of $n\sin45°$ (0.71 in a gas, 1.03 in silica)
  puts part of the launch beyond the aperture. The scalar model is already poor there.

**What is not yet known.** The first evidence for 45° over 60° was an angle sweep on the
use case at the default lattice: the cap from 60° stopped at 27 cm with the energy at
1.04, and caps from 45°, 30° and 20° and the switch-off at 45° ran to 45 cm and agreed
to $2\times10^{-5}$. By result 1 the rise at 60° was numerical, and §4.5 shows that the
march used gains energy from its step at this lattice. The sweep therefore shows that
the result is insensitive to the aperture between 20° and 45°, which is what matters
for the default, but not that 60° fails for a reason of its own. V2 repeats it at a
converged step.

#### 4.3 A cubic response on an envelope grid

Let the active band of the envelope be $[a,b]$ in relative frequency, $B=b-a$ wide. The
cubic $|A|^2A$ of a field on it has support $[2a-b,\,2b-a]$. A fine grid of period $P$
returns what lies beyond its ends shifted by $P$, and none returns into $[a,b]$ when

$$
P\ge2B .
\tag{4}
$$

This is the padding rule of pseudospectral methods for a cubic term [2]. With
$P=\mathtt{ffac}\times\Omega$, $\Omega$ the widest relative frequency, and $B\le2\Omega$,
(4) holds for every band at `ffac = 4`; the least value for one band is
$\max(2,2B/\Omega)$. The coarse grid must divide the fine one for their time samples to
coincide, so a cropped state is at most half the fine grid: any `ffac` between 2 and 4
would enlarge the state instead of cropping it. Hence 4.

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

#### 4.4 A periodic window

A window is periodic when its taper is one on every sample. The field is then one period
of a periodic wave, and a response must be the response to that wave.

- **Instantaneous responses** are unchanged.
- **A delayed response** $R=h\ast D$ of a drive $D$ of period $T$ is exactly the circular
  convolution of $D$ with the *periodised* kernel
  $h_T(t)=\sum_{p\ge0}h(t+pT)$, $0\le t<T$. As implemented, the doubled-grid product uses
  the single term $p=0$, wrapped once. The terms dropped are of relative size
  $e^{-T/T_2}$ for a kernel of dephasing time $T_2$: nothing for silica in any useful
  window, and of order one for a molecular gas whose coherence outlives the window (tens
  to hundreds of picoseconds at a bar). On a collared window the same kernel is harmless,
  because the drive is zero outside the window; that argument, which the kernel's window
  check relies on, does not hold on a periodic one.
- **A response with a time-ordered state** has no periodic form: the electron density of
  an ionisation response, the gain of SEP 7, the atom of the TDSE response. Its state at
  the window's end is not its state at the start, and the jump is a spurious broadband
  source at the wrap. As implemented only the TDSE response refuses a periodic window.

#### 4.5 A fixed step between the planes of a lattice

Between two planes the low-storage march integrates the nonlinear terms and the
remainder $\mathsf R$ in the interaction picture of $\mathsf K_z$, with the classical
fourth-order tableau [3], at one step an interval unless `dz_max` subdivides it. In that
picture a product of columns oscillates along z at the mismatch of their $\kappa$, so the
step's error grows with the spread of $\kappa$ over the populated columns as well as
with the nonlinear rate. Two readings of the measured gain were possible:

- **H1, the step.** The gain is the march's own error, of fourth order in $h$.
- **H2, the lattice.** The planes are a periodic kick that phase-matches four-wave mixing,
  an instability with a threshold in the spacing [4, 5]. Issue #1004 proposed this.

They differ in what cures the gain: under H1 the number of steps, under H2 the number of
planes. Two measurements decide for H1.

*The use case's own restarts*, read as differences from the adaptive march on the same
planes at 10 mm (which removes the start-up transient common to all):

| Interval | Step | Energy minus the adaptive march's, at 10 mm |
|---|---|---|
| $z_p/20$ | 31 µm | $+4.0\times10^{-3}$ |
| $z_p/30$ | 20 µm | $+1.1\times10^{-3}$ |
| $z_p/40$ | 15 µm | $+4.1\times10^{-4}$ |
| $z_p/80$ | 8 µm | $+4\times10^{-5}$ |

A power law in $h$ of exponent 3.3 through all four, with no threshold. Beyond 10 mm the
$z_p/40$ run read as flat because its gain, a few parts in $10^4$ per centimetre, is
close to the true loss to the radial collar (0.75 % in 45 cm); it is not converged.

*A small case made for the purpose* (`numpy_ref`; the same fibre; 200 radial points; a
band of 400 nm to 2.4 µm; a periodic 1 ps window; Kerr only; 185 kW with a tenth of the
energy in a random-phase continuum; eight self-imaging periods, 4.9 mm). The energy
change $E/E_0-1$:

| Planes every | Steps an interval | Step | 185 kW | 92.5 kW | Linear |
|---|---|---|---|---|---|
| $z_p/20$ | 1 | 31 µm | $-0.92\times10^{-5}$ | $-6.36\times10^{-5}$ | $-8.3385\times10^{-5}$ |
| $z_p/30$ | 1 | 21 µm | $-1.0007\times10^{-4}$ | | |
| $z_p/20$ | 2 | 15 µm | $-1.1874\times10^{-4}$ | $-9.14\times10^{-5}$ | $-8.3385\times10^{-5}$ |
| $z_p/40$ | 1 | 15 µm | $-1.1873\times10^{-4}$ | | |
| $z_p/20$ | 4 | 8 µm | $-1.2644\times10^{-4}$ | $-9.34\times10^{-5}$ | $-8.3385\times10^{-5}$ |
| $z_p/80$ | 1 | 8 µm | $-1.2643\times10^{-4}$ | | |

- **The plane spacing plays no part.** Rows with the same step agree to $10^{-8}$
  whether the planes are $z_p/20$ or finer.
- **The error is the step's.** Against the finest row it is $+1.17\times10^{-4}$,
  $+2.6\times10^{-5}$ and $+7.7\times10^{-6}$ at 31, 21 and 15 µm: an exponent of 3.7 to
  4.2.
- **It is nonlinear.** In the linear limit the three steps agree to five figures, so the
  remainder's integration is not the cause. At half the power the error is a quarter:
  it scales as $P^2h^4$.
- **It is a gain.** The converged change is a small loss (light leaving through the
  collar); the step's error has the opposite sign.

So the default lattice is as good a linear guide as SEP 57 measured, and the defect is
that a march without an error estimate was given a step no one had calibrated for the
field it carries. The dependence on the band's top that #1004 observed is real, but it
enters through the step's error constant (the spread of $\kappa$ grows as $k\Delta$),
not through the planes. The small case is a weaker field on a narrower band than the
use case; V6 repeats the comparison there.

**Why the low-storage march is not simply made adaptive.** An adaptive march rejects a
step whose error is too large and takes it again, which needs the state the step
started from. The low-storage march overwrites that state in place; keeping it is the
state of memory the march exists to save. What it can have is an error *estimate* with
no rejection, used to choose the steps of the intervals that follow. Two are available.

- *Step doubling over one unit*: march it at $h$ and again at $h/2$ from a kept copy, and
  compare. It needs the copy only while it probes.
- *An embedded estimate* [6]. Add to the four stages a fifth, $F_5=F(z+h,\,y_{n+1})$, the
  source at the accepted state. A third-order solution on those five stages must satisfy
  the four order conditions with nodes $(0,\tfrac12,\tfrac12,1,1)$, and they leave one
  family: the fourth-order weights with $\lambda$ moved from the fourth stage to the
  fifth. The two solutions therefore differ by exactly

  $$
  y_{n+1}-\hat y_{n+1}=\lambda\,h\,(F_4-F_5),
  \tag{5}
  $$

  an estimate of the local error of the third-order solution, of order $h^4$. $F_5$ is
  the first stage of the next step, so it costs no evaluation where one step follows
  another directly. At a plane it does not: the next step's first stage is formed after
  the plane's phase, which does not commute with the prefactor, so (5) is available
  between the steps inside an interval and not across a plane.

### 5. Proposed interface

- **A.** `SimulationSettings(nonlinear_aperture=...)` in rad, in $(0,\pi/2]$, default
  `solprop.spatial.NONLINEAR_APERTURE` (45°); `math.pi/2` is the exact prefactor. Refused
  without a spatial grid. Recorded in the configuration at its default too. As
  implemented. The recipe metadata gains a form for a range open below and closed above.
- **B.** `EnvelopeGrid.from_limits(..., ffac=None)` takes `ENVELOPE_FFAC = 4` without
  third harmonic; `ffac=2` rebuilds the coincident grids; `alias_free_ffac` reports the
  least value for a band. As implemented.
- **C.** `collar_fraction=0` builds a periodic window; `TimeGrid.periodic` reports it. On
  a periodic window:
  - the default absorbers are spectral only, and a temporal collar is refused by name;
  - the boundary check reads no temporal guard;
  - a delayed response wraps (as implemented), and one whose kernel has not fallen below
    `translate.raman.WINDOW_RESIDUAL_TOLERANCE` within the window is refused by name
    until the periodised kernel of §4.4 is implemented (Q4);
  - an ionisation response, like the TDSE response, is refused by name (Q5).
- **D.** `LowStorageRungeKutta()` on a profile without a schedule keeps the lattice as
  its landing points. `index_planes` remains the spacing of the linear guide and nothing
  else. The number of equal steps in an interval is chosen by the march's accuracy
  control (§6, D), within `dz_max`; a run that passes its own schedule keeps it and is
  warned when the control's estimate exceeds the tolerance. Nothing is rejected: the
  estimate sets the steps of the intervals that follow.

### 6. Implementation strategies

**A. The aperture.** One per-bin vector on the separable operator, the edge wavenumber
$a(\omega)$, and one branch in the prefactor, on both backends (as implemented; the
radial route's tables are formed from the same function). Options still open:

- *A1, as implemented:* the switch-off of §4.2. Recommended.
- *A2, one window:* the nonlinear factor follows the profile's window where a profile is
  present, $w\kappa^{-1}k=\mathsf A_{\rm lin}$, so that linear and nonlinear terms share
  one invariant. It makes the source paraxial beyond twice the guide's aperture. Cost:
  none at run time. To be measured against A1 (V3) before it is taken or dropped.
- *A3, a symmetric projection:* multiply the field entering the responses by $\sqrt w$
  as well as the source leaving them. $F$ is then conserved exactly, and steep columns
  neither drive nor are driven. Cost: one more factor per element where the state is
  carried to real space. Kept as the fallback if V2 finds the exchange of A1 is not
  negligible in a resolved run.

**B. The grid.** No new machinery: the crop path of third-harmonic grids. Costs to
record (V5): the nonlinear stage's temporal transforms and scratch double; on CUDA and
HIP a free-space envelope Kerr run loses the single rank-3 transform, which needs
coincident grids.

**C. The window.** As implemented, with two refusals added in translation (Q4, Q5) and
the kernel's window check made a refusal on a periodic grid. The periodised kernel, if
wanted, is a sum over images at translation for a kernel whose damping does not vary
along z, and a closed form per term otherwise; it is not needed for a glass.

**D. The step.** Options:

- *D1, documentation and a warning.* Say that the lattice's interval is not a calibrated
  step, and point to `calibrate(..., order=4)`. No protection for a field that develops
  along the fibre, which is the use case.
- *D2, a probe at launch.* March one unit at $h$ and at $h/2$ from the launch and choose
  the steps an interval from their difference. Blind to a spectrum that broadens later.
- *D3, a running probe.* Every $M$ units, repeat one unit at half the step
  from a kept copy of the state and compare. The fourth-order estimate raises the steps
  an interval when it passes the tolerance and never lowers them inside a run. Cost: one
  state's memory while probing, and two extra unit marches a probe, about
  $2/M$ of the run. The planes do not move, so SEP 57's fixed linear map is kept. Where
  the extra state does not fit (the Cartesian route's largest runs), the probe is
  refused by name and the user supplies `dz_max` or a schedule.
- *D5, the embedded estimate (5).* $\lVert F_4-F_5\rVert$ over the norm mask, reduced
  where the next step forms its first stage. It needs $F_4$ kept until then: free on the
  routes that hold the stage register C (radial, mode sets, the general modal route),
  which is idle between steps, and a state of memory on the Cartesian and line routes,
  which elide it. No extra evaluation and no repeated march, but nothing across a plane:
  with one step an interval it is blind, so a run starts at two. It raises the steps an
  interval as D3 does. Phase 3 measures D3 and D5 against V6 and takes one; D5 is
  preferred on the routes where it is free, if its estimate tracks the measured error.
- *D4, a band-aware plane spacing* (the proposal of #1004). Rejected: §4.5 shows the
  planes are not the cause, and extra planes cost transforms that extra steps do not.

Layers: A and B are physics and translation; C is translation; D is the low-storage
march of both backends, with one new field on the run request (the probe's period and
tolerance). The kernel contract gains the aperture vector (done in #1000), the periodic
kernel layout (done in #1001) and D's request field.

**Cost.** Parts A to C and the indicator as implemented: about 2 000 lines added in all
(source, tests and pages). This SEP adds, by estimate, 150 lines of source and 250 of tests for the
refusals, the parity rows and the recipe form, and 400 and 400 for the accuracy control on both backends.
No new dependency.

### 7. Verification and validation

- **V1 (A).** Inside the aperture every result is unchanged bit for bit, on both
  backends (done in #1000). The prefactor's bound, continuity and slope at the edge
  (done).
- **V2 (A).** The use case's angle sweep repeated at a step V6 shows to be converged, or
  with the adaptive march: the cap from 60°, and the switch-off at 60°, 45° and 30°.
  Compared: the energy and the spectrum at 45 cm. Decides whether 60° fails of itself.
  The same runs report $G-F$, the weighted energy beyond the aperture, which sets the
  tolerance on "a resolved run keeps it small".
- **V3 (A).** The identity (3): a lossless Kerr run with a launch inside the aperture
  conserves $G$ to the march's tolerance and never raises $F$. With a profile, the drift
  of $F$ against the power between the two windows, for A1 and A2.
- **V4 (B).** A band-filling Kerr march on the default grid agrees with `ffac = 6` and
  disagrees with `ffac = 2` (done in #1002, on `numpy_ref`); the same on native, and
  parity rows of the catalogue on the default grid for one modal, one radial and one
  Cartesian case.
- **V5 (B).** Timings: the tracked envelope cases at `ffac` 2 and 4 on the native CPU
  build, and one free-space envelope Kerr case on a CUDA or HIP device.
- **V6 (D).** The table of §4.5 on the use case's grid: energy against the adaptive
  march over 5 cm after the transient, at 1, 2 and 4 steps an interval on the $z_p/20$
  planes and at 1 step on $z_p/40$, at two powers. Confirms the plane spacing's
  independence, and fits the error's law in $h$ and $P$.
- **V7 (D).** The estimates of D3 and D5 against the measured error of V6: the one taken
  tracks it within a factor of two over the range of steps and powers of V6; a run
  under it holds the energy to its tolerance from a continuous wave to a filled
  band.
- **V8 (C).** A constant drive gives a flat delayed response on a periodic window (done
  in #1001); a kernel that outlives the window is refused; an ionisation response on a
  periodic window is refused.

Nothing here runs at full length in the test suite: V2 and V6 are campaign measurements
recorded in the phase reports, and the tests are the short cases named "done" and their
additions.

### 8. Documentation

- [The free-space model](../../guide/free-space/model.md): §4.1 and §4.2 replace the
  present justification of the aperture ("the unidirectional equation has lost its
  footing"), with the invariant, the bound and the two cases that need the exact
  prefactor.
- [Grids](../../guide/setup/grids.md) and [conventions](../conventions.md) §3: the
  periodic window beside the oversampling, and what is not alias free.
- [Fixed schedules](../../guide/numerics/fixed-schedules.md) and
  [guides on a free-space grid](../../guide/free-space/guides.md): the lattice's interval
  is the guide's, the step is the march's; the probe.
- [Differences from Luna](../../guide/workflows/luna.md): the envelope oversampling and
  the nonlinear aperture, neither of which Luna.jl has.

### 9. Compatibility and impact

- **A.** Every free-space run with columns beyond 45° changes, by the source it sent
  there. The configuration hash of every spatial run changes.
- **B.** Every envelope run without third harmonic changes where its spectrum reached
  the window's ends, and its nonlinear stage costs about twice as much. With
  `fft_size="auto"` the coarse size can round differently.
- **C.** `collar_fraction=0` changes meaning; a run that used it for "guards but no
  collar" takes a small fraction and `absorber=False`.
- **D.** A profile run on `LowStorageRungeKutta()` without a schedule takes more steps
  where its field needs them. Results change towards the adaptive march's.
- **The kernel contract:** the aperture vector and the periodic kernel layout (in the
  pull requests), and D's request field.
- **Luna.jl:** B and A are deliberate differences, recorded on the differences page.
- SEP 57 is Final and is not edited. Its §4.3 sentence that the nonlinear term keeps
  $\mathsf K_z^{-1}$ is superseded by §4.2 here.

### 10. Alternatives considered

- **No aperture, and refuse a fixed march on a grid with steep columns.** Every fine
  grid has them; an adaptive march would stall on them.
- **A launch-time warning on `h` times the steepest rate.** Built for #1000 and dropped:
  it overestimated by 4 to 50 times.
- **A hard cut at the aperture.** A discontinuous prefactor breaks the radial route's
  parameter expansion and has no advantage over the smooth step.
- **The least alias-free `ffac` for each band.** It would enlarge the state (§4.3).
- **Leaving `ffac = 2` and asking users to widen the band.** The previous advice. A
  supercontinuum fills whatever band it is given.
- **Treating `collar_fraction=0` as an error and adding a `periodic=True` keyword.**
  Clearer at the call, but the option existed and promised this.
- **An energy-conserving fixed march.** No explicit scheme of this storage conserves
  the flux; the collar and Raman remove energy in any case, so a conserved energy would
  not be a usable monitor.

### 11. Phases

Each phase is reported in Part II.

1. **The fixes as they stand.** Pull requests #1000 to #1003, with what the review of
   2026-12-11 asked of them: the model page's justification (§4.1), the Luna page, the
   refusals of part C (Q4, Q5 as decided), parity rows on the default envelope grid, the
   recipe form. Verifies V1, V4 and V8.
2. **Evidence.** V2, V3, V5 and V6, as campaign runs. Decides Q1 to Q3 and fixes the
   accuracy control's tolerance and period.
3. **The step's accuracy control** (D3 or D5) on `numpy_ref` and the native CPU build,
   with V7. Closes #1004.
4. **Documentation and Final.**

### 12. Open questions

- **Q1 (phase 2).** The aperture's default angle: 45° as proposed, or 60° if V2 shows it
  runs at a converged step. The argument of §4.1 favours 45° either way.
- **Q2 (phase 2).** One window or two with a profile: A1 or A2 (V3).
- **Q3 (phase 2).** Whether the exchange $G-F$ becomes a reported statistic.
- **Q4 (before acceptance).** A delayed kernel that outlives a periodic window: refused,
  as proposed, or periodised now.
- **Q5 (before acceptance).** An ionisation response on a periodic window: refused, as
  proposed, or admitted for a pulse train with a warning.
- **Q6 (phase 3).** D3 or D5; the tolerance, and D3's period $M$; whether the estimate
  also runs on a user's schedule (a warning only, as proposed).
- **Q7 (before acceptance).** Whether parts A to C merge before this SEP is accepted.
  They were asked for as fixes and three of them repair outright defects; A and B change
  a physics default and a convention, which SEP 0 §2 places under a SEP.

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
   nonlinear Schrödinger equation," *SIAM J. Numer. Anal.* **23**, 485 (1986).
   doi:10.1137/0723033
5. G. Bosco, A. Carena, V. Curri, R. Gaudino, P. Poggiolini and S. Benedetto,
   "Suppression of spurious tones induced by the split-step method in fiber systems
   simulation," *IEEE Photon. Technol. Lett.* **12**, 489 (2000). doi:10.1109/68.841262
6. S. Balac and F. Mahé, "Embedded Runge–Kutta scheme for step-size control in the
   interaction picture method," *Comput. Phys. Commun.* **184**, 1211 (2013).
   doi:10.1016/j.cpc.2012.12.020

## Part II — Implementation record

*Empty until a phase is reported.*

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
