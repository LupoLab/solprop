# SEP 53 — Exact hard-disc far-field spectra of the nonlinear field

| | |
|---|---|
| **SEP** | 53 |
| **Title** | Exact hard-disc far-field spectra of the nonlinear field |
| **Author** | John Travers |
| **Drafting agent** | Opus 5.5 (2026-11-29) |
| **Status** | Final |
| **Review status** | Reviewed |
| **Reviewers** | John Travers (human); GPT-6 (AI) |
| **Type** | Feature |
| **Created** | 2026-11-29 |
| **Resolution** | Accepted 2026-11-29 by John Travers in [PR #939](https://github.com/LupoLab/solprop/pull/939), after the GPT-6 review and the response that answered R1–R8. |
| **Requires** | [SEP 23](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0023-far-field-aperture-spectra.md) (far-field aperture spectra) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | Opus 5.5 (AI) for John Travers, branch `feature/sep-0053-exact-disc-far-field` ([#939](https://github.com/LupoLab/solprop/pull/939)); started and complete 2026-11-29; the device build run on an NVIDIA A40, the H200 not measured ([#938](https://github.com/LupoLab/solprop/issues/938)) |
| **Manual pages** | [Statistics](../../../guide/results/statistics.md#exact-discs-on-the-nonlinear-field), [Statistic definitions](../../../guide/results/statistics-definitions.md) and the [statistics catalogue](../../../guide/results/statistics-catalogue.md); developer pages [Backends](../../backends.md), [Accuracy](../../accuracy.md) and [Kernel contract](../../kernel-contract.md) |

## Part I — Proposal

### 1. Abstract

Give the far-field aperture statistics of SEP 23 two options that belong together. First,
an `ApertureSet` may reduce the **nonlinear part** of the field,
$N(z)=E(z)-e^{\Phi(z)-\Phi(z_0)}E(z_0)$: the state minus the launch field carried to the
plane by the exact linear flow. Second, a circular row may use an **exact** profile. Its
weight is the hard hole's indicator interpolated by the grid's own Dirichlet kernel. It
integrates over the disc, to rounding, the grid's trigonometric interpolant of each
integrand's samples ($\eta|N|^2$ for the energy, $N$ and $\overline yN$ for the on-axis
spectrum). That interpolant is the physical integrand only when the grid resolves it: in
practice, when $N$ is compact in the transverse box (inside half the box for the energy)
and the admittance varies slowly on the grid's scale. $N$ behind compact input holes can
meet that condition; $E$ with its input arms never does, so `exact` requires
`field="nonlinear"`.

Both run inside the existing far-field pass on both backends. Success is judged by five
checks:

- a compact Gaussian reproduces the analytic disc integral to $10^{-13}$;
- padded reference renderings converge onto the exact value;
- the statistics of $N$ vanish exactly at the launch plane;
- `numpy_ref` and native agree within a derived summation bound;
- the cost per save plane is recorded on a data-centre GPU at a production shape.

### 2. Motivation and scope

A transient-grating FROG forward model built on solprop needs the spectrum the signal
holes collect. Their weighting must be accurate to $3\times10^{-5}$ of the trace peak,
across a delay scan. The issue that asked for this, [#938](https://github.com/LupoLab/solprop/issues/938),
records the measurements:

- **The rendered profiles miss the target.** The best rendered profile of SEP 23 (`rcos`,
  amplitude weighting) is $0.8\times10^{-4}$ to $5.8\times10^{-3}$ of the peak from the
  exact disc, depending on the window. After one gain per frequency is fitted out, the
  delay-dependent residual is still $3\times10^{-5}$ to $4.7\times10^{-4}$.
- **The host route is too slow.** The exact disc can be integrated on the host today, by
  copying every save plane and subtracting the linear part there. That is about 4.5 s of
  host work per plane at $768^2\times600$, against 15–37 ms for the device far-field call.

**In scope.**
- `ApertureSet.field` (`"total"`, the default, or `"nonlinear"`) for `aperture_spectrum`
  and `aperture_on_axis_spectrum`.
- The `exact` profile, on circles, under amplitude weighting, on Cartesian free-space
  routes.
- Both backends. The native backend on CPU and device builds.

**Not in scope** (each an issue when this SEP lands):
- Nonlinear beam, region or energy statistics. These stay on $E$, which is what the
  motivating user needs beside the windows.
- An exact weight for ellipses, rectangles, half-planes or line routes.
- A wrap diagnostic statistic, which would measure how much of $N$ sits near the box edge.
- Carrying $E(z_0)$ through a resumed run.
- A subset of bins for exact rows.

### 3. Context

- **SEP 23** defines the aperture tables, the paraxial map $\mathbf x=s\boldsymbol\kappa$
  with $s=z_mc/\omega$, the edge profiles, amplitude and quadrature weighting, and the
  on-axis spectrum through a Fourier-plane mask.
- **SEP 34** weights every far-field statistic by the real axial admittance
  $\operatorname{Re}y$, with $y=ck_z/\omega$.
- **Where the code lives.**
  - The reference pass: `solprop.spatial.aperture_statistics`, with its tables from
    `solprop.stats.spec.far_field_tables`.
  - The native pass: `FarFieldPass` in `native/src/response/far_field.cpp`, which
    evaluates each weight per element and stores nothing per column.
  - Design notes: `docs/dev/backends.md` §3.13 and `docs/dev/accuracy.md` (hard-edge
    exactness).
  - Manual: `docs/guide/results/statistics.md`, "Far-field apertures and angular regions".
- **The launch field.** On spatial routes the march commits the lab-frame field $E(z)$ at
  every accepted step and save plane, in both backends. The interaction picture is
  re-anchored each step. So a save plane holds $E(z)$ itself, and $N$ needs only the
  launch field and the exact linear flow.
  - The launch field is in `PropagationProblem.initial`. The backends load it, add the
    `"input"` noise draw at a fresh launch and mask the band. After that, neither keeps
    it.
  - The separable operator of the free-space routes gives
    $e^{\Phi(z)-\Phi(z_0)}=e^{(z-z_0)D}$ elementwise, with
    $D=-a-\tfrac12\gamma_\perp-i(\operatorname{Re}k_z-k_\text{frame})$ on the active bins,
    less half the spectral absorber's rate. Here $a=\operatorname{Im}k_z$, signed, on a
    propagating bin, negative where the medium has gain, and
    $\min(|\operatorname{Im}k_z|,\alpha_\text{ev})$, the clamped evanescent rate, on an
    evanescent one.
- **Related issues.** #505 (what still forces a far-field reduction onto the host), #186
  and #446 (closed; aperture profiles and shapes) and #5 (translated problems).

### 4. Theory

#### 4.1 The nonlinear part

Let $E_0$ be the field the march starts from at $z_0$: the launch field with its
`"input"` noise, masked to the active band. The linear flow of the separable operator is
$U(z)=e^{(z-z_0)D}$, elementwise in $(\boldsymbol\kappa,\omega)$. Define

$$
N(z)=E(z)-U(z)\,E_0 .
\tag{1}
$$

What $N$ contains follows from what $D$ leaves out:

- **The real-space collar, the temporal absorber and the hard band mask** act in the
  stages and the step finish, outside $D$. Their action on the linear field therefore
  appears in $N$. Behind compact input holes no linear light reaches a signal window, so
  $N$ there is the whole signal.
- **At the launch plane** $N(z_0)=E_0-E_0=0$, exactly, since $U(z_0)=1$ exactly.
- **On a gain bin** $U$ can grow over long distances: near cutoff $\operatorname{Im}k_z$
  is large, and the step-budget check bounds only one step's exponent, so a state finite
  at every step can still have a launch-to-plane flow that overflows binary64, and
  $\infty\cdot0$ is NaN for a zero launch. Both backends detect a non-finite $U$ on an
  active element while forming $N$ and refuse the plane's statistics by name, before
  anything is published.

#### 4.2 The grid's continuous spectrum

On the periodic box of side $L=n\,\delta x$, the stored spectrum of a column field is
$N_j=\sum_l n_l e^{-i\mathbf k_j\cdot\mathbf x_l}$ (the internal forward DFT, conventions.md
§2), with real-space samples $n_l$.

- **The continuous spectrum.** For any $\mathbf k$, the same trigonometric sum
  $N(\mathbf k)=\sum_l n_l e^{-i\mathbf k\cdot\mathbf x_l}$ is the spectrum of the
  sampled field taken as zero outside one period. It interpolates the stored samples.
- **The compact-support condition.** When the field is compact, inside the box with no
  wrap, this is also the spectrum of the physical, non-periodic field the far field sees.
  For $E$, whose input arms reach the box edge and wrap, it is not. Compactness of $N$
  says nothing about a product of $N$ with a function of $\mathbf k$ that is not a
  trigonometric polynomial of the grid, such as the admittance (§4.3).

#### 4.3 Integrals over a disc are finite sums

Take a disc of radius $R$ about $\mathbf k_c$. Its transform is

$$
W(\mathbf r)=\int_\text{disc}e^{-i\mathbf k\cdot\mathbf r}\,d^2k
 =e^{-i\mathbf k_c\cdot\mathbf r}\,\frac{2\pi R\,J_1(R|\mathbf r|)}{|\mathbf r|},
 \qquad W(\mathbf 0)=\pi R^2,
\tag{2}
$$

the transform of a circle function [1, ch. 12]. Here $J_1$ is the Bessel function of the
first kind and order one.

**The amplitude.** The amplitude through the hole, with the lag origin at the box centre
$\mathbf x_c$ (index $n/2$ on each axis), is linear in $N$:

$$
\int_\text{disc}N(\mathbf k)\,e^{i\mathbf k\cdot\mathbf x_c}d^2k
 =\sum_l n_l\,W(\mathbf x_l-\mathbf x_c)
 =\delta k^2\sum_j\sigma_j\,M(\mathbf k_j)\,N_j,
\tag{3}
$$

- $\sigma_j=e^{i\mathbf k_j\cdot\mathbf x_c}=(-1)^{j_x+j_y}$ for even $n$. This is the
  sign the existing on-axis weights $\alpha_j=\sigma_j/n^2$ already carry (SEP 23 §4.6).
- The weight is

$$
M(\mathbf k_j)=\frac{1}{n^2\,\delta k^2}\operatorname{Re}\sum_{\boldsymbol\lambda}
 W(\boldsymbol\lambda\,\delta x)\,e^{i\mathbf k_j\cdot\boldsymbol\lambda\delta x},
 \qquad \lambda_x,\lambda_y\in\{-n/2,\dots,n/2-1\}.
\tag{4}
$$

- (4) is an inverse DFT over the centred lags, with lag 0 moved to index 0, divided by
  $\delta k^2$. $M$ is therefore in grid-sum units: it replaces the sampled hard indicator
  $H$ of SEP 23 (5) one for one.
- **Why the real part.** $W(-\mathbf r)=\overline{W(\mathbf r)}$, so the sum is real except
  for the unpaired lag $-n/2$. Taking the real part replaces $W$ on that lag by its
  hermitian average. That lag meets only a field at the box edge, which the compact-support
  condition excludes.

**The energy.** The collected energy is quadratic in $N$. With $\eta=\operatorname{Re}y$,

$$
\int_\text{disc}\eta|N|^2d^2k=\sum_{\boldsymbol\Delta}A(\boldsymbol\Delta)\,W(\boldsymbol\Delta)
 =\delta k^2\sum_j M(\mathbf k_j)\,\eta_j|N_j|^2,
\tag{5}
$$

where $A(\boldsymbol\Delta)=n^{-2}\sum_j\eta_j|N_j|^2e^{i\mathbf k_j\cdot\boldsymbol\Delta}$
is the inverse DFT of the integrand's **samples** over the box's lags. The right-hand
equality holds to rounding for any samples: $\sum_jM_j\eta_j|N_j|^2$ is the disc integral
of the grid's trigonometric interpolant of $\eta_j|N_j|^2$. The left-hand one, the physical
integral, holds only when that interpolant is the physical integrand. Two conditions are
needed:

- $|N|^2$ is a trigonometric polynomial of the box's lags only when $N$ fills less than
  half the box on each axis, so that its autocorrelation does not wrap;
- $\eta$ is not a trigonometric polynomial at all. Multiplying by it convolves the
  autocorrelation with $\eta$'s lag kernel, and the product is resolved only as far as
  $\eta$ varies slowly on the grid's scale. A field of one sample shows the limit: on a
  $16\times16$ grid of unit spacing with $\omega/c=6$ and a centred disc of radius
  $\tfrac12$, the weights give the interpolant's integral to $10^{-12}$ and differ from
  $\int\eta\,d^2k$ by $2\times10^{-3}$ (`tests/test_exact_disc_statistics.py`).

At the motivating instrument, where the disc is hundreds of pixels across and $\eta$ varies
by about $10^{-3}$ over the grid, a short propagated signal agrees with an independent
integral using the true $\eta$ to $3\times10^{-7}$ of its trace peak (§7, Part III).

The closure $\sum_j\sigma_jM_j\overline{y_j}N_j$ of the on-axis spectrum follows (3) with
$\overline yN$ in place of $N$, under the same two conditions for the product
$\overline yN$; the amplitude $\sum_j\sigma_jM_jN_j$ needs only $N$ inside the box.

**The two results.** For an exact row:

- `aperture_spectrum` is SEP 23 (5) with $H^p$ replaced by $M$: under amplitude
  weighting, for a hard hole, $H^2=H$.
- `aperture_on_axis_spectrum` is SEP 23 (7) with $W$ replaced by $M$.

$M$ depends only on the grid, the row and the frequency. It is the disc's interpolant in
the grid's own basis, so it is not tied to the pixel and needs no edge model. It integrates
the interpolants exactly at any sampling; the statistics equal the physical integrals as
far as the conditions above hold.

#### 4.4 The map from hole to disc

The stored transverse axes are the negated physical wavevector (SEP 23 §4.1). The hard
row $|s\mathbf k^{(s)}+\mathbf X|\le D/2$ is therefore the disc

$$
R=\frac{D}{2s},\qquad \mathbf k_c=-\frac{\mathbf X}{s},\qquad s=\frac{z_mc}{\omega},
\tag{6}
$$

in stored coordinates. Bins with $\omega\le0$, or outside the active band, have $s=0$
and collect nothing, as today. SEP 23's zeroing of images beyond $|\mathbf x|\ge z_m$ is
not applied to $M$, which is defined on the whole grid. The existing paraxial reach check
($|\mathbf X|+D/2<z_m$) keeps the disc inside the propagating cone, but not inside the
sampled rectangle of transverse wavevector. Moving the disc's centre by $2\pi/\delta x$
leaves $W$ unchanged on every lag, so a disc beyond a Nyquist limit $\pi/\delta x$
integrates a periodic copy of the spectrum, and one crossing it part of one. An exact disc
that reaches either limit, $|k_{c}|+R\ge\pi/\delta x$ on an axis, on an active bin is
refused; on an inactive bin, where the state is zero, it is harmless.

### 5. Proposed interface

```text
holes = ApertureSet(
    centres=[[-1.0e-3, -1.0e-3], [-1.0e-3, -1.0e-3]],
    diameters=[1.0e-3, 2.0e-3],
    distances=[0.1, 0.1],
    profile="exact",
    field="nonlinear",
)
spec = StatsSpec(
    names=("aperture_spectrum", "aperture_on_axis_spectrum", "beam_spectrum"),
    apertures=holes,
)
```

**`ApertureSet.field`**: `"total"` (default) or `"nonlinear"`. It is the field the set's
two statistics reduce, $E$ or $N$ of (1). Any profile may use `"nonlinear"`. Every
`ApertureSet` now records `field`, the default included, so the configuration hash of a run
with apertures changes, and such a run saved by an earlier version is not resumed by this
one ([ADR-066](../../decisions.md#adr-066--a-resume-continues-on-an-exact-configuration-hash)).
Future fields follow ADR-066 the same way: recording a new default may change a key, and
resume across versions carries no migration requirement.

**`profile="exact"`** (also allowed in `profiles`). It is refused with a
`ProcessingError` naming the rule:
- on any non-circle row;
- under quadrature weighting;
- with a non-zero edge;
- without `field="nonlinear"`;
- on a line route, where the route is checked;
- for a disc that reaches a transverse Nyquist limit on an active bin (§4.4), naming the
  row and the frequency.

Exact rows need even sample counts on both axes, two included; the grid spacing is the
magnitude of an axis's entry 1, which on a two-sample axis is the negative Nyquist
frequency.

**Refused at the run or the evaluation:**
- `field="nonlinear"` on a resumed run, which has no $E_0$;
- in `solprop.stats` evaluation of saved planes, as `absorbed_power` is today;
- radial and planar routes, already refused for every far-field statistic.

**Memory.** The memory ledger gains two entries:
- the held launch field, one field volume, when a request asks for an aperture statistic
  of a `"nonlinear"` set;
- the exact weights, $8\,n_\text{exact}\,n_\text{live}\,n_x n_y$ bytes, where
  $n_\text{live}$ counts the active bins with $\omega>0$, when a request asks for an
  aperture statistic of a set with exact rows.

Both are sized from the problem's own request at construction. A run whose request
(`RunRequest.for_run`) asks for more takes them at its start, outside any step; a request
that names only other statistics beside such a set takes neither.

### 6. Implementation strategies

**Layers.**
- **Physics (`solprop.spatial`):** $W$, (4) and (6) as pure functions, with NumPy and
  `scipy.special.j1`.
- **Tables (`solprop.stats.spec`):** validation and the row codes. `exact` is appended as
  profile code 4, so codes 0–3 keep their values.
- **Backends:** the held launch field and the reduction.

**The kernel contract.** `ApertureSet.field` and the new profile code reach the native plan
through the existing aperture payload: profile code 4, plus one nonlinear flag per set. If
the stats leaf counts as part of the frozen seam, the tables in
`tests/backends/test_driver.py` change in the same commit, with a release note.

**`numpy_ref`.**
- `FarFieldTables` builds $M$ once for the exact rows. Its `for_spec` already reuses tables
  across planes and inputs.
- The workspace keeps $E_0$ at load when the spec needs it.
- At each plane it forms $N$ with the existing `propagator(z0, z)` and hands $N$ to the
  aperture sums and $E$ to the rest.

**native.**
- **The launch field.** `GeneralWorkspace::set_initial` copies the masked state into a held
  launch view when the plan needs it.
- **The reduction.** The far-field pass takes the launch field and the carry weight
  $z-z_0$, and forms $N$ per element inside its existing accumulate kernel. It reuses the
  separable coefficients it already evaluates for $y$, so $N$ is never written.
- **Exact rows** read $M$ from a table built once per workspace, laid out with the bin
  fastest so that threads over bins read it coalesced. The table is built on the device by
  a jinc kernel and a batched 2-D Kokkos-FFT inverse, chunked to a fixed budget.
- **$J_1$** is a strict host-and-device helper built from standard formulas, with no
  transcribed coefficients. The CUDA library's `j1` has an absolute error near
  $5\times10^{-12}$ at large arguments, too loose for the target, and libc++ has no
  `std::cyl_bessel_j`. The helper uses three methods by range:
  - $x<2$: the power series [2, 10.2.2];
  - $2\le x<18$: Miller's backward recurrence [2, §3.6(vi)], started at the even order
    above $x+6\sqrt x+12$ and normalised by $J_0+2\sum_kJ_{2k}=1$ [2, 10.12.4];
  - $x\ge18$: the Hankel expansion [2, 10.17.3], with $\cos(x-3\pi/4)$ formed from an
    exactly reduced $\sin x$ and $\cos x$.

  A prototype of this scheme agreed with 40-digit values to an absolute $2.2\times10^{-16}$
  over $0.05\le x\le260$, the same as SciPy's `j1`. A production grid needs
  $0\le R|\mathbf r|\lesssim250$.

**Storage of $M$: a measured choice.** Two formulations were prototyped as standalone
CUDA kernels and timed on one NVIDIA A40. The shape was $768\times768$, 216 live bins
(190–400 nm) and six holes of 0.5–2.5 mm. The two forms are:

- **Table:** build $M$ once, then reduce per plane against the stored table.
- **Lag space:** per plane, transform $N$, $\overline yN$ and $\eta|N|^2$ to real space,
  then sum against $W$, evaluated on the fly.

Both agreed with each other to $3$–$5\times10^{-15}$. At $n=64$ both agreed with an
independent NumPy build of (4) to $10^{-15}$. The timings, each the best of three in two
runs:

| Step | A40 |
|---|---|
| table: build once (jinc + 1,296 batched $768^2$ FFTs) | 1.13 s |
| table: reduction per plane (table 5.70 GiB) | 32.7 ms |
| lag space: per plane (FFTs 146 ms, lag sums 133 ms) | 298 ms |
| subtraction (1) as a separate pass, live bins | 37.5 ms |

- **Decision: table.** It is 9× faster per plane on the A40. That card's FP64 rate limits
  both forms; on an H200 the table reduction should be bandwidth-bound. The table costs
  one field volume of device memory at this shape.
- **Fuse the subtraction.** As a separate pass it costs as much as the reduction, because
  it needs a square root, a sine–cosine pair and an exponential per element. So it is
  fused into the accumulate kernel.

**Expected cost.** About 250 lines of Python code, 600 of C++ (pass, table builder, $J_1$),
400 of tests and 150 of manual and design text.

**Dependencies.** None new. `scipy.special` and Kokkos-FFT are already used.

### 7. Verification and validation

- **The disc integral.** A Gaussian of width $4\delta k$ off the disc centre, at 190, 260
  and 400 nm, against `scipy.integrate.dblquad` of (3) and (5), to `rtol=1e-13`. The
  tolerance is set by rounding in the grid sums and the quadrature's own $10^{-12}$
  relative target, measured below $10^{-14}$.
- **Concentric discs.** Each row is its own disc, alone or together, to rounding. A
  larger disc collects more.
- **Zero cases.** A zero field, off-band bins and $\omega\le0$ collect exactly zero.
- **Convergence of padded references.** Zero-pad the real-space transform of a compact
  field by 4, 8 and 16 and render a hard disc on the finer grid. The relative error to the
  exact value falls strictly, and is below $10^{-3}$ at 16.
- **The interpolant, not the integrand.** A field of one sample whose energy integrand is
  the admittance alone: the weights give the disc integral of the samples' interpolant to
  $10^{-12}$, and differ from the admittance's own integral by far more (§4.3).
- **A propagated weak signal.** A short Kerr run on `numpy_ref`, weak enough that $E$ and
  $UE_0$ cancel to under 1 %. $N$ is formed in the test from the exported fields. Both
  published statistics of each exact hole, the closure included, are compared with the
  disc integrals of $N$'s continuous spectrum by a 64 × 128 polar rule, with the true
  admittance at every node, to $10^{-5}$ of that hole's trace peak, a third of the
  application target.
- **The launch plane.** Every nonlinear aperture statistic is exactly zero at $z_0$, on
  both backends.
- **Backend parity.** `numpy_ref` against native for both nonlinear statistics and for
  exact rows on a state loaded directly, within the summation bound of
  `tests/backends/far_field_cases.py`. To that is added what an error $\delta$ in each
  weight contributes: $\delta$ bounds two transforms of $n$ points,
  $\gamma_{4\log_2n+16}\sum|W|$, plus the Bessel function's budget. The bound is
  asserted positive wherever anything is collected, and the test fails on a deliberate
  defect (a flipped sign on the launch field). The weights enter only through these
  statistics: no binding exports the native table.
- **The $J_1$ helper** against 40-digit values at 19 arguments from 0 to 250, across the
  three methods and at their crossings, to an absolute $5\times10^{-16}$. That is twice the
  prototype's measured error, fixed as a budget.
- **Refusals and the memory ledger**, to the byte: a disc crossing a Nyquist limit,
  partly or wholly, on a rectangular grid, and one crossing only on inactive bins, which is
  accepted; a zero launch in a gain medium on both backends; a beam-only request beside a
  nonlinear exact set, which allocates nothing; a run whose request asks for nonlinear
  exact holes its backend was not built for; and $2\times8$, $8\times2$ and $2\times2$
  grids, with the area identity and backend agreement.
- **Device.** The `gpu` lane on a CUDA build. The cost per save plane of the fused
  reduction, and the one-off table build, at the production shape on an NVIDIA A40, with
  the hardware recorded.

### 8. Documentation

- **Manual.** In `docs/guide/results/statistics.md`, a section on exact discs for the
  nonlinear field: what $N$ is, what the weight integrates and when that is the physical
  integral, the Nyquist refusal, the cost, an example, and a convergence check a user can
  run: the two aperture statistics at fixed physical apertures and frequencies, first with
  the transverse box enlarged at fixed real-space spacing, then with the spacing refined at
  fixed box, each change reported relative to the hole's trace peak. Rows in the catalogue
  and definitions pages.
- **Design.** `backends.md` §3.13, `accuracy.md` (the exactness contract and its
  condition) and `kernel-contract.md` (the stats leaf).
- No gallery example. The guide's snippet runs in `tests/test_guide_snippets.py`.

### 9. Compatibility and impact

- **Additive in behaviour.** No default changes. Every recorded `ApertureSet` gains the
  `field` entry, so a run with apertures has a new configuration hash, and its resume
  across this version is refused (§5, ADR-066).
- **Kernel schema.** It bumps if the stats leaf is frozen (§6).
- **The output schema** is unchanged: the statistics' shapes and units are those of SEP 23.
- **Luna.jl** has no counterpart.

### 10. Alternatives considered

- **A generic weighted spectrum**, where the caller uploads its own weight volume. It is
  simpler for solprop, but it pushes 6 GiB uploads and the paraxial map onto every caller.
- **Lag space on the fly.** It needs no table, but measured 9× slower per plane on an A40
  (§6).
- **Rebuilding $M$ every plane.** That costs 1.1 s per plane on an A40.
- **A `StatsSpec` flag** switching every far-field spectrum to $N$. The motivating user
  needs the beam spectrum of $E$ beside the windows of $N$ in one run.

### 11. Phases

One branch and one pull request, with phases as commits:

1. **numpy_ref.** The interface, validation, the weight, the held launch field and the
   reference reduction, with the reference tests of §7 and the manual section.
2. **native CPU.** The launch view, the fused subtraction, the table build and the
   exact-row reduction, $J_1$, the parity tests and the ledger.
3. **Device qualification and timing** on a CUDA build. The design pages, the changelog
   and Final.

### 12. Open questions

- **Q1.** Should a wrap diagnostic (the share of $N$'s real-space energy near the box edge)
  become a statistic? **Deferred** by the maintainer (review R8): an edge-energy fraction
  would miss the weighted-integrand error of §4.3, so the manual gives the convergence
  check of §8 instead. Tracked in [#947](https://github.com/LupoLab/solprop/issues/947).
- **Q2.** Should exact rows accept a bin subset, to bound the table? **Deferred** by the
  maintainer (review R8): the table is about one field volume at the motivating shape.
  Tracked in [#948](https://github.com/LupoLab/solprop/issues/948).

### 13. References

1. R. N. Bracewell, *The Fourier Transform and Its Applications*, 3rd ed. (McGraw-Hill,
   2000), ch. 12 (two-dimensional transforms; the transform of the circle function).
2. F. W. J. Olver *et al.* (eds.), *NIST Digital Library of Mathematical Functions*,
   https://dlmf.nist.gov/: eqs. 10.2.2, 10.12.4, 10.17.1, 10.17.3 and §3.6(vi).

## Part II — Implementation record

### Phase 1 report — numpy_ref

- **Scope:** phase 1, 2026-11-29, Opus 5.5 (AI) for John Travers, branch
  `feature/sep-0053-exact-disc-far-field`, commit "Reduce the nonlinear field through
  exact hard discs on numpy_ref (SEP 53)".
- **Delivered:**
  - `solprop.spatial`: the `exact` profile code and `exact_disc_weights`; the pointwise
    profiles refuse `exact`; `aperture_statistics(..., exact=...)`.
  - `solprop.stats.spec`: `ApertureSet.field`, `ApertureField`, the exact rows' rules,
    and the line and odd-grid refusals in `far_field_tables`.
  - `solprop.stats.evaluation`: the saved-plane refusal.
  - `solprop.backends.spatial`: `exact_weights`, `holds_launch`, the lazy weights in
    `FarFieldTables`, and the split of the pass between `E` and `N`.
  - `solprop.backends.numpy_ref`: the held launch, `N` at each plane, the resume
    refusal and two ledger rows.
  - Tests in `tests/test_exact_disc_statistics.py`.
- **Deviations:**
  - `check_aperture_choices` gained the `field` argument. The test session's type
    checker refuses an unknown literal before `ApertureSet` sees it, so the public
    checker is where the refusal is reached and tested.
  - A recorded `ApertureSet` now carries `field`. Every field of the set was already
    recorded, so this adds one entry to each record and changes its hash.
- **Decisions:**
  - The reference holds the weights on every bin, zero off the active band, and forms
    them on the first call that reads them, so a native run never forms them on the
    host.
  - Exact rows need even sample counts on both axes: only then are the grid's centred
    positions also its centred lags, so one weight serves the energy and the amplitude.
- **Verification:**
  - A compact Gaussian against `dblquad` at 190, 260 and 400 nm, to `rtol=1e-13`.
  - The sum of the weights is the disc's area in pixels, to 1e-12.
  - Padded hard-disc renderings at 4, 8 and 16 converge strictly onto the exact value.
  - Zero cases and refusals.
  - Against pnps's `ExactWindows` masks on its own test grid (64 x 64, two windows,
    three bins), a one-off check outside the suite: 1.5e-15 of the largest weight.
- **Sources checked:** the disc transform and DLMF 10.2.2 and 10.17.3, from memory and
  by the agreement above; the DLMF equation numbers were not checked online.
- **Limitations:** circles, amplitude weighting, Cartesian planes of even sample counts.
- **Open questions:** Q1 and Q2 stand (§12).
- **Cost:** the Python half is about 560 lines added and 50 removed, docstrings included.

### Phase 2 report — native

- **Scope:** phase 2, 2026-11-29, same branch, commits "Reduce the nonlinear field
  through exact discs on native (SEP 53)" and "Document SEP 53 and settle the native lint
  and tidy findings".
- **Delivered:**
  - `FarFieldPass`: profile code 4; `far_field_bessel_j1`; the exact table with its
    live bins, its batched Kokkos-FFT build and its rebuild key.
  - `N` formed per element in the accumulate kernel.
  - `GeneralWorkspace::launch_` and `hold_launch`; `Resident::hold_launch`, called at the
    session's start; the `Plan.far_field_nonlinear` flag.
  - `Problem::Spatial::far_field_exact` and `far_field_launch`.
  - The adapter's lowering and resume refusal; `_testing.hold_launch` and the
    `aperture_statistics` binding's new arguments; regenerated stubs.
  - Three ledger rows: `far_field_launch`, `far_field_exact_weights` and
    `far_field_exact_build`.
  - Tests in `tests/backends/test_native_exact_disc.py`, and the $J_1$ gtest in
    `native/tests/native/test_far_field.cpp`.
- **Deviations:**
  - The launch is held by the session at its start, not in `set_initial`: the timing
    probe reloads a trial's state through `set_initial`, which would have overwritten
    it.
  - The weights are compared through the statistics, not through a binding that
    exports the table.
- **Decisions:**
  - $J_1$ comes from standard formulas, not transcribed rational coefficients (§6).
  - The table's live bins are the active bins at positive frequency, a third of the
    bins at the motivating shape.
- **Verification (macOS arm64, Apple clang, CPU debug and editable Release builds):**
  - The new native tests: exact-row parity on field and envelope grids with one and two
    polarisations, nonlinear parity with a defect check, a run on both backends, ledger,
    resume.
  - The existing far-field modules, and the far-field gtests (11 of 11).
  - clang-tidy on the changed files is clean; stubs are current.
  - A short Kerr run agreed between the backends to 4e-15 relative, and was exactly
    zero at the launch on both.
- **Limitations:** as phase 1. The device's table is held for the workspace's life.
- **Cost:** the C++ half is about 455 lines added and 24 removed. Tests on both halves
  add about 640 lines.

### Phase 3 report — device qualification and cost on an A40

- **Scope:** phase 3, 2026-11-29, same branch. A CUDA build (AMPERE86, CUDA 12.8.1,
  GCC 14.4 as host compiler) of commit "Reduce the nonlinear field through exact discs on
  native (SEP 53)", on an NVIDIA A40 node of a university cluster.
- **Verification:**
  - The `gpu` lane (`poe test-gpu`): 311 passed and 1 skipped in solprop, 31 passed and
    1 skipped in solprop-native. This includes the device variants of the exact-row and
    nonlinear parity tests.
  - The later lint commit changed no arithmetic and was not rerun on the device.
- **Cost.** The shape was $768\times768$, 576 bins of which 223 live (190–400 nm), and six
  exact holes of 0.5–2.5 mm at 0.1 m. The native far-field call was driven directly on a
  loaded state (no march), each the best of five, on an exclusive node:

  | Far-field call per save plane | A40 |
  |---|---|
  | exact rows on $N$ | 397 ms |
  | exact rows on $E$ (no subtraction) | 280 ms |
  | hard rows on $N$ | 430 ms |
  | `rcos` rows on $E$ (the rendered route before this SEP) | 346 ms |
  | first exact call, the table's build included | 2.65 s |
  | one step of the low-storage RK4IP march, no response | 522 ms |

  - **Memory.** The ledger came to 42.4 GiB with the low-storage march, of which the
    table took 5.9 GiB and the launch field 5.1 GiB. The device peaked at 42.2 GB of
    44.4. A Runge–Kutta march's stage rows (35 GiB) do not fit beside them at this shape.
  - **Against the host route.** The exact route costs about what the rendered device
    route did, and about a ninth of the 4.5 s of host work per plane the motivating user
    measured.
  - **Where the time goes.** On the A40 the pass as a whole takes about ten times the
    33 ms of the standalone register-accumulating reduction of §6. The existing pass adds
    into band partials in global memory. On an H200 that same pass took 15–37 ms at
    $768^2$ with `rcos` rows, where the design was measured and kept
    ([#364](https://github.com/LupoLab/solprop/issues/364)); it weighs more on a card of
    low binary64 rate, and this SEP leaves it as #364 decided. The fused subtraction adds
    about 117 ms on the A40, an exponential, a sine and a cosine per element. The table's
    build, 2.25 s once per workspace, is twice the spike's: the coefficient-free $J_1$
    costs more than the CUDA library's.
  - **No regression.** For runs without exact rows, an interleaved A/B on one A40 of the
    `rcos` pass took 349 ms on the base release build and 346 ms on this branch (best
    of seven, two rounds).
- **Not measured:** the H200. The issue keeps it open.
- **Open questions:** none new. At Final they are issues: Q1 is
  [#947](https://github.com/LupoLab/solprop/issues/947), Q2 is
  [#948](https://github.com/LupoLab/solprop/issues/948), the refusal to reduce $N$ on a
  resumed run is [#949](https://github.com/LupoLab/solprop/issues/949), and the H200
  timing stays with [#938](https://github.com/LupoLab/solprop/issues/938).

## Part III — History

- 2026-11-29: Drafted, from issue [#938](https://github.com/LupoLab/solprop/issues/938),
  which tracks it. The storage of the weight was decided by the A40 measurement in §6.
- 2026-11-29: John Travers completed the human review and is happy with the proposal.
  GPT-6 reviewed Part I against the implementation on PR #939.
- 2026-11-29: Accepted by John Travers after the response to review R1–R8, and set Final
  in the last commit of PR #939, with the open questions moved to issues #947–#949.

### AI review — 2026-11-29

Reviewed commit `586c7a2a`. The two new Python test modules passed on CPU (26 tests).
The probes below exercise cases outside those tests. The A40 measurements are the
implementer's. Please respond to R1–R8 in Part III.

1. **R1 (high, §§1, 4.2–4.3, 7–8) — State which integral is exact.**
   The disc weights integrate the grid's trigonometric interpolant. For the physical
   energy, the lag coefficients in (5) come from the inverse transform of
   $\eta|N|^2$. Multiplication by $\eta$ convolves its lag kernel with the
   autocorrelation of the field. Even a field occupying one sample can therefore give
   an error well above rounding. On a $32\times32$ grid with unit wavevector spacing,
   put a unit sample at the box centre, take $\omega/c=10$ in vacuum and use a centred
   disc of radius $0.5$. Then $|N|^2=1$ and the code gives $0.78529265$. Direct
   integration of $2\pi k\sqrt{1-(k/10)^2}$ from 0 to 0.5 gives $0.78490708$,
   a relative difference of $4.91\times10^{-4}$. The disc is wholly propagating.
   The on-axis statistic also has a second amplitude with $\overline y N$ under the
   integral. Please give the support or resolution condition for each weighted
   integrand, correct the definition of $A$ in (5), and qualify the claims in the
   guide, accuracy page and public docstring. Selecting the nonlinear residual alone
   establishes no support bound.

2. **R2 (high, §§4.2, 4.4, 5) — Prevent collection from a periodic copy.**
   The paraxial reach check allows a disc inside the vacuum light cone but outside the
   sampled transverse wavevector rectangle. In (2), shifting its centre by
   $2\pi/\delta x$ gives the same phase on every grid lag. On the grid of R1,
   shifting the centre from 0 to 32 gave a maximum absolute weight difference below
   $10^{-15}$. Both discs pass the cone check if $\omega/c=100$.
   **Maintainer decision (John Travers).** Reject an exact disc that crosses either
   transverse Nyquist limit on a live bin. Name the aperture row and frequency in the
   error. Test a partial crossing and a wholly translated disc on a rectangular grid,
   including a crossing confined to an inactive bin that should be accepted.

3. **R3 (high, §§3, 4.1, 7) — Enforce the stated gain-overflow refusal.**
   A zero launch on an $8\times8$ Cartesian grid with a constant medium index
   $1.5-0.95i$, an 800 nm envelope and ten $10\,\mu\mathrm m$ steps left 51 NaNs
   in the final three-row `aperture_spectrum` on each CPU backend. Native returned
   them silently. NumPy emitted overflow and invalid-multiply warnings and returned
   them. The accumulated launch-to-plane exponential can overflow even with a finite
   state at every step. Please refuse this case on both paths before publishing the
   statistic and add a regression using a zero launch. In §3 use the operator's
   signed $\operatorname{Im}k_z$ on propagating bins and its capped absolute value
   on evanescent bins so the expression for $D$ also describes gain.

4. **R4 (high, §§2, 5–6) — Size and capture from the actual observation request.**
   With `StatsSpec(names=("beam_spectrum",), apertures=holes)` and a nonlinear exact
   set, the short Kerr run returns the beam on NumPy and fails on native with
   `this workspace holds no launch field`. Native sets the plan flag from the set
   while its allocator checks the requested statistic names. Conversely, preparing
   either backend for `energy` and starting it with
   `request.for_run(stats=nonlinear_aperture_spec)` fails on both. Supporting this
   change of observation is part of `RunRequest.for_run`'s contract. Please use the
   session's plane and periodic requests to size the exact rows and capture the launch,
   and exercise both cases. A beam-only observation should incur neither allocation.

5. **R5 (medium, §§4.3, 5–7) — Cover the smallest supported even axis.**
   For a two-sample FFT axis, entry 1 is the negative Nyquist frequency. Both weight
   builders use that entry as the signed grid spacing. At unit spacing on a
   $2\times8$ grid, the NumPy weights of a radius-0.5 disc sum to $-\pi/4$.
   Native rejects the same grid with `exact apertures need increasing FFT-order axes`.
   Use the positive spacing on each axis and test the area identity and backend
   agreement on $2\times8$, $8\times2$ and $2\times2$.

6. **R6 (medium, §§2, 7 and Phase 1) — Verify the observable at the promised scale.**
   The padding test uses a synthetic compact field, constant admittance and a
   $10^{-2}$ threshold at 16-fold padding. I measured $4.28\times10^{-4}$ in that
   fixture, so it already meets the proposed $10^{-3}$ bound. Please enforce the
   stated bound and add the proposed short propagated-field comparison. Compare
   both published statistics, including the magnetic closure, against an independent
   integral with admittance evaluated on the finer grid. Include a weak signal where
   $E$ and $UE_0$ nearly cancel and report the discrepancy as a fraction of trace
   peak, the scale of the $3\times10^{-5}$ application target. The flipped-sign
   parity test answers a different question.

7. **R7 (resolved by maintainer, §§5, 9 and Phase 1) — Accept the resume-key change.**
   I wrote a default total-field aperture file on the PR base. The identical request
   passed `check_cache` there and was refused here on
   `configuration.statistics.apertures.field`. **John Travers accepts this change.**
   Please update the two promises that default hashes stay identical and state the
   cross-version consequence. Follow ADR-066 for future fields as well. Recording a
   new default field may change a key, and preserving resume across versions imposes
   no implementation or migration requirement. [ADR-066](../../decisions.md#adr-066--a-resume-continues-on-an-exact-configuration-hash)

8. **R8 (maintainer decision, §§7–8, 12) — Defer Q1 and Q2 and give a check users
   can run now.** John Travers defers both a built-in wrap diagnostic and bin
   subsets. Please document a comparison of the two aperture statistics at fixed
   physical apertures and frequencies. Enlarge the transverse box at fixed real-space
   spacing, then refine the spacing at fixed box size. Report changes relative to
   trace peak so a dark window has a meaningful error scale. An edge-energy fraction
   alone would miss the weighted-integrand error in R1. The outstanding H200 timing
   already has an owner in [#938](https://github.com/LupoLab/solprop/issues/938).

### Response to review — 2026-11-29

Opus 5.5 (AI), for John Travers, on branch `feature/sep-0053-exact-disc-far-field`. The
review above is kept as written. Part I was revised where each point asks.

1. **R1 — which integral is exact.**
   - *Changed:* Part I now says what the weight integrates exactly: the grid's
     trigonometric interpolant of each integrand's samples ($N$, $\overline yN$,
     $\eta|N|^2$). It says when that interpolant is the physical integrand: $N$ inside the
     box, half the box for the energy, and an admittance that varies slowly on the grid's
     scale (§1, §4.2, §4.3).
   - (5) now defines $A$ as the inverse DFT of the integrand's samples.
   - The guide, `accuracy.md`, the `exact_disc_weights` docstring and the `ApertureSet`
     docstring are qualified the same way.
   - *Verified:* `test_the_weight_integrates_the_interpolant_of_the_sampled_integrand`
     reproduces your probe on a $16\times16$ grid of unit spacing, with $\omega/c=6$ and a
     disc of radius $\tfrac12$. The weights give the interpolant's integral (an independent
     64 × 128 polar rule) to $10^{-12}$. They differ from $\int\eta$ by
     $2.1\times10^{-3}$.
   - The propagated-field test of R6 measures the effect at a beam-resolving grid:
     $3\times10^{-7}$ of the trace peak.
   - *Open, for discussion:* this records the limit and does not remove it. The energy
     could be made exact for the true admittance too. One way: expand $\eta$ about the
     disc centre and use the analytic transforms of the polynomial-weighted disc. The
     derivatives of (2) give them, at about three times the table. I have not built it,
     because the measured effect is a hundred times below the application target. Say if
     you want it.

2. **R2 — collection from a periodic copy.**
   - *Changed:* `solprop.translate.spatial.aperture_tables` refuses an exact disc with
     $|k_c|+R\ge\pi/\delta x$ on either axis, on an active bin. The refusal names the row's
     label, the axis, $\omega$ and the wavelength, as you decided. Both backends build
     their tables there.
   - *Verified:* on a $16\times12$ grid, a partial crossing on each axis and a disc
     translated wholly past the limit are refused. A crossing confined to the inactive
     bins above the band is accepted. The tests are
     `test_an_exact_disc_that_crosses_a_nyquist_limit_is_refused` and
     `test_a_crossing_confined_to_inactive_bins_is_accepted`.
   - *Open:* none.

3. **R3 — the gain overflow.**
   - *Changed:* both backends now detect a non-finite launch-to-plane flow on an active
     element while forming $N$, and refuse the call by name before publishing.
     `numpy_ref` checks the propagator and raises `BackendError`. Native sets a device
     flag in the accumulate kernel and throws `BackendRefusal`, which the adapter raises
     as `BackendError`.
   - §3 now writes $D$ with the signed $\operatorname{Im}k_z$ on propagating bins and the
     clamped magnitude on evanescent ones, and §4.1 no longer claims a refusal that did
     not exist.
   - *Verified:* `test_an_overflowing_flow_from_a_zero_launch_is_refused` uses your case
     (a zero launch, $8\times8$, index $1.5-0.95i$, ten 10 µm steps). It is refused on
     both backends.
   - *Note:* I chose to refuse on the flow, not on a non-finite statistic. On a
     non-finite statistic the backends would disagree: native skips a column of zero
     weight, while NumPy multiplies a NaN by that zero.

4. **R4 — size and capture from the run's request.**
   - *Changed:*
     - The native plan sets its nonlinear flag only when that plan asks for an aperture
       statistic.
     - The exact rows are counted, and the launch allocated at construction, only when
       the problem's own request reads an aperture statistic.
     - A run whose request needs more takes them at its start: native grows the launch
       view in `hold_launch` and the table in the pass, outside any step, as the band
       partials already grow. `numpy_ref` takes the launch in its session's load.
   - *Verified:*
     - `test_a_beam_only_request_beside_nonlinear_holes_allocates_nothing` runs on both
       backends, with zero launch and weight bytes, and the beam spectra agree.
     - `test_a_run_may_ask_for_nonlinear_holes_its_backend_was_not_built_for` uses a
       backend built for `energy` and run with `request.for_run(stats=...)`. Both
       backends agree, and the launch plane is exactly zero.
   - *Note:* the native allocation at a run's start departs from "allocate at
     construction" in the same way the existing partials do. The alternative, refusing
     such a run, would break `RunRequest.for_run`'s contract.

5. **R5 — the smallest even axis.**
   - *Changed:* both weight builders, and the Nyquist check, use the magnitude of an
     axis's entry 1.
   - *Verified:* on $2\times8$, $8\times2$ and $2\times2$ grids, the area identity holds to
     $10^{-14}$ (NumPy) and $10^{-13}$ on every live bin of a run's tables. Native agrees
     with the reference within the bound.
   - *Open:* none.

6. **R6 — the observable at the promised scale.**
   - *Changed:*
     - The padding test enforces the stated $10^{-3}$ (measured $4.3\times10^{-4}$).
     - A new medium-tier test runs a weak Kerr signal on `numpy_ref`, with
       $\max|N|/\max|E|=2.8\times10^{-3}$. $N$ is formed in the test from the exported
       fields.
     - Both published statistics of each exact hole, the closure included, are compared
       with the disc integrals of $N$'s continuous spectrum by a 64 × 128 polar rule, with
       the true vacuum admittance at every node.
   - *Verified:* agreement within $3.3\times10^{-7}$ of each hole's trace peak for
     `aperture_spectrum`, and within $2.9\times10^{-7}$ for `aperture_on_axis_spectrum`.
     The test asserts $10^{-5}$, a third of the application target. The field's energy
     beyond a quarter of the box is $7\times10^{-6}$ of its total.
   - *Deviation, for discussion:* I compared against the continuous admittance at
     quadrature nodes, not a finer grid. Hard discs on 4, 8 and 16 times finer grids
     differ from the published values by $1.9\times10^{-2}$, $1.0\times10^{-2}$ and
     $2.4\times10^{-3}$ of the peak (on-axis up to $5\times10^{-3}$). A smooth `rcos`
     quadrature weight on the same grids does no better. Those errors fall at first order
     in the fine grid's spacing, so they measure the rendering, not the weight. The
     quadrature rule removes that and resolves the $10^{-7}$ level.

7. **R7 — the resume-key change.**
   - *Changed:* §5 and §9 no longer promise identical hashes. Both state that every
     `ApertureSet` records `field`, and that a run with apertures saved by an earlier
     version is not resumed, citing ADR-066 for future fields too. The guide and the
     changelog fragment say the same.
   - *Verified:* the record test checks that `field` is recorded at its default.
   - *Open:* none.

8. **R8 — Q1 and Q2 deferred, and a check users can run.**
   - *Changed:* §12 records both deferrals as your decision. The guide's "Checking a run's
     sampling" describes the check: fixed apertures and frequencies, the box enlarged at
     fixed spacing, then the spacing refined at fixed box, each change relative to the
     hole's trace peak. It notes that an edge-energy fraction alone would miss R1's
     error. The H200 timing stays with #938.
   - *Open:* none.

**Also from the automated review of the pull request.** Its inline findings restate R1–R5,
with three additions, now fixed: closing the reference backend releases the exact weights
`FarFieldTables` formed (`test_closing_the_reference_releases_its_exact_weights`), and the
reference forms them only for a request that reads an aperture statistic (checked in
`test_a_beam_only_request_beside_nonlinear_holes_allocates_nothing`); a run's own request
forms its tables and weights once, not at every plane
(`test_a_run_requests_tables_and_weights_are_formed_once`).

**Checks run.**
- *Local:*
  - On macOS arm64: ruff, basedpyright, the docstring check, clang-tidy on the changed
    files, and the stub check.
  - The new and existing far-field modules, the seam and memory tests, the far-field
    gtests (11/11), and the SEP, guide-snippet, layer and API-reference tests.
- *Device:* the CUDA `gpu` lane on an NVIDIA A40, recorded below.
  On commit "Resolve SEP 53 review R1-R8", CUDA 12.8.1 and AMPERE86: 311 passed and 1
  skipped in solprop's `gpu` tests, 31 passed and 1 skipped in solprop-native's. That
  includes the device variants of the exact-row and nonlinear parity tests. The next
  commit changes only the reference backend and documentation.
