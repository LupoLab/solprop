# SEP 59 — Band-filling fields on the free-space grids: the nonlinear aperture, alias-free envelope grids, periodic windows and the fixed march's step

| | |
|---|---|
| **SEP** | 59 |
| **Title** | Band-filling fields on the free-space grids: the nonlinear aperture, alias-free envelope grids, periodic windows and the fixed march's step |
| **Author** | John Travers |
| **Drafting agent** | Claude Fable 5.2 |
| **Status** | Draft |
| **Review status** | Not reviewed |
| **Reviewers** | — |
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
