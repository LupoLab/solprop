# SEP 55 — Per-channel frequency support on the general modal route

| | |
|---|---|
| **SEP** | 55 |
| **Title** | Per-channel frequency support on the general modal route |
| **Author** | John Travers |
| **Drafting agent** | Claude Fable 5.2 |
| **Status** | Final |
| **Review status** | Reviewed |
| **Reviewers** | Opus 5.5 (AI); John Travers (human) |
| **Type** | Feature |
| **Created** | 2026-12-04 |
| **Resolution** | Accepted 2026-12-08 by John Travers in pull request [#967](https://github.com/LupoLab/solprop/pull/967), after the three AI reviews and his own review recorded in Part III. |
| **Requires** | — |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | Opus 5.5 (AI) for John Travers, branch `feature/sep-0055-per-channel-frequency-support` ([#978](https://github.com/LupoLab/solprop/pull/978)); started 2026-12-08, complete 2026-12-09; the device build run on an NVIDIA A40; V17 outside its tolerance (Part II, phase 6); left over: [#984](https://github.com/LupoLab/solprop/issues/984), [#985](https://github.com/LupoLab/solprop/issues/985) |
| **Manual pages** | [General modal guides](../../../guide/waveguides/general-modal.md#channels-over-part-of-the-band), [Graded-index fibres](../../../guide/waveguides/graded-index.md), [Modal tables](../../../guide/waveguides/modal-tables.md), [Radial quadrature](../../../guide/waveguides/radial-quadrature.md), [Solid fibres](../../../guide/waveguides/solid-fibres.md), [Noise](../../../guide/media/noise.md), [The linear operator](../../../guide/numerics/linear-operator.md), [Resources](../../../guide/performance/resources.md) and the gallery example `plot_07_graded_index_channel_limits`; developer pages [Kernel contract](../../kernel-contract.md), [Benchmarks](../../benchmarks.md) and [ADR-082](../../decisions.md) |

## Part I — Proposal

### 1. Abstract

A general modal guide must today hold every one of its channels as a bound mode over the
run's whole active band, which reaches down to half the lowest declared frequency. A
high-order channel that is bound at the pump and cut off in the infrared therefore
removes itself from the guide, and the channel count of a run is set by the longest
wavelength of its grid, not by what the light occupies. This SEP proposes
**per-channel frequency support**: each channel is carried over the part of the active
band where its provider certifies it bound, and is absent below its own limit, with a
zero amplitude, a zero reference field and no noise there. The model is a truncation of
the modal basis that depends on frequency, of the same kind as the fixed channel count a
run already declares. It becomes the default, because it acts only on guides that are
refused today. The kernel contract gains a per-channel active mask so that an absent
bin is exactly zero. The run this makes possible is far larger than any the route has
been timed on, and at present it does not fit in memory, so the SEP's first phase is a
performance phase, held to a stated target. Success is judged by four things: a guide
whose channels all cover the band gives today's results exactly; the limits agree with
an independent calculation of the cut-offs; absent bins stay exactly zero; and a
graded-index fibre of 52 µm core pumped at 1064 nm builds and steps with its seven radially
symmetric channels on a grid that holds both first-order sidebands of the geometric
parametric instability.

### 2. Motivation and scope

**Use case.** Supercontinuum generation in graded-index multimode fibre pumped at
1064 nm starts from the geometric parametric instability (GPI): the periodic
self-imaging of the beam phase-matches sidebands far from the pump [1, 2]. For the
fibre of ref. [1] (nominally 50 µm: core radius 26 µm, index contrast
$\Delta = 0.0088$) the first pair lies near 737 nm and 1913 nm. A grid that holds the
long sideband ends near 2.1 µm, so its active band reaches 4.2 µm. The table below is
the number of `LP0m` channels `GradedIndexProvider` accepts for that fibre, with 96
elements and solprop's default silica law on the axis ($n_1 = 1.450$ at 1064 nm),
beside the estimate of §4.2:

| Wavelength, nm | $V$ | Estimate $\lfloor (V+2)/4 \rfloor$ | Accepted, `extent=1.6` | Accepted, `extent=3.0` |
|---:|---:|---:|---:|---:|
| 450 | 70.6 | 18 | 17 | 17 |
| 737 | 42.8 | 11 | 10 | 11 |
| 1064 | 29.5 | 7 | 7 | 7 |
| 1913 | 16.3 | 4 | 4 | 4 |
| 2100 | 14.8 | 4 | 3 | 4 |
| 4200 | 7.1 | 2 | 1 | 2 |

With `extent=3.0` the counts are the same at 64 elements. Seven channels are bound at
the pump and two at the foot of the active band, so the run
is limited to two channels. The graded-index worked example avoids this with a 100 µm
core and a grid that ends at 1.8 µm, and still keeps four channels where the pump
supports more. The same limit applies to any solid guide used over more than an octave.

**The material law limits the band first.** The frame channel, `LP01`, keeps its full
support, so the glass law must be defined down to half the lowest declared frequency.
Malitson's Sellmeier fit, which the worked example and the suite's `grin_nonlinear` use,
ends at 3.71 µm and refuses the 4.2 µm foot of this grid. The default silica law
(optmat's `fit/SiO2`) reaches it; a lossless guide takes its transparent approximation
and warns that it drops an absorption of several hundred per metre there. That foot
lies inside the spectral collar, where the run holds no light.

**In scope.**

- A per-channel lower frequency limit on a constant (snapshot) guide built from a
  provider, on the general modal route, on `numpy_ref` and the native CPU build.
- `GradedIndexProvider` as the first provider that reports a partial channel set.
- The table, translation, linear-operator, noise, launch and coupling changes that
  carry the support; a per-channel active mask in the kernel contract; the record of
  the supports in the run's identity; and a report of the light at each limit.
- The performance of the general modal route at the scale of the use case (§6.2): many
  channels, long time windows, tens of thousands of steps, in time and in memory.

**Out of scope.**

- Moving guides. On a taper the cut-off moves with the radius; a support that varies
  along $z$ would make the linear operator and the maps discontinuous in $z$ inside a
  bin. A guide with a declared path and a channel that is not bound over the whole band
  is refused, as today.
- An upper frequency limit per channel, and supports that are not one interval.
- Declared bases and degenerate blocks with a partial channel. The rule an extension
  needs is narrower (§6.4).
- The step-index providers; they can follow in the same form.
- Leaky modes as channels, cladding modes, and any loss model for light below a limit
  other than its absence.
- The position of the grid's low-frequency collar foot (§10).
- Any change of model made for speed. The performance phase keeps the grid and the
  physics of the run. One candidate changes the quadrature inside a declared error
  budget, and says so; a faster approximate model would be a proposal of its own.

### 3. Context

**What solprop does today.** The general modal route is described in
`docs/guide/waveguides/general-modal.md` and `docs/guide/waveguides/modal-projection.md`.
A `ModalGuide` (`src/solprop/modes/guide.py`) solves a provider at frequency knots; a
`DenseModalTable` (`src/solprop/modes/tables.py`) interpolates the solved fields with
one cubic spline per field component, fitted over all knots and all channels;
`modal_transform_tables` (`src/solprop/translate/modal_tables.py`) samples the table on
the run's grid into the synthesis and projection maps. Five statements of the present
design bear on this SEP.

- `Grid.active_mask` is $\omega_{\min}/2 < \omega < 1.1\,\omega_{\max}$
  (`docs/guide/setup/grids.md`, "The active band and absorbing collars"). The kernel
  contract defines it as one mask of shape `(n_omega,)`, the hard band mask, and says
  that the linear operator and the prefactor are zero outside it
  (`docs/dev/kernel-contract.md`).
- "A guide must be solved over at least twice the band a run declares", and outside the
  table's knots the stored reference is an explicit zero; a run that reaches there is
  refused, in `_check_active_band` (`src/solprop/translate/general.py`) and in
  `_check_general` (`src/solprop/translate/validation.py`).
- The manual lists, among what the route does not do, "a guide sampled over a support
  narrower than the run's active band", and gives the reason: "the linear operator asks
  every channel for a propagation constant across the whole active band, through the
  one site every route in the package shares". It sketches a fallback for the whole
  guide: "the field zero-filled outside the support, the run warning by name when
  energy reaches its edge". This SEP builds that fallback per channel, warning included.
- A provider refuses a channel that is not bound. `GradedIndexProvider` refuses a
  channel below cut-off, and one with more than `MAX_EXTERIOR_TAIL_FRACTION`
  ($10^{-4}$) of its power beyond the matching radius
  (`docs/guide/waveguides/graded-index.md`).
- The record carries three field components at every node. `MAX_N_COMPONENTS = 3` is
  enforced by `ModalTransformTables`; the native kernel itself is written for one, two
  or three components, and refuses a delayed (Raman) response on fewer than three.

**Hooks that already exist.** `ModalSample.valid` is a per-channel mask whose
documentation says it "exists so that a future provider which can genuinely return a
partial set has somewhere to say so". `ModalTransformTables.valid` has shape
`(n_z, n_modes, n_omega_fine)` and is filled today with one mask shared by all channels.
The linear operator and the prefactor of the general route already have one row per
channel. Free-space routes already treat each (column, frequency) bin on its own: an
evanescent bin has a capped attenuation, a clamped prefactor and no noise
(`src/solprop/spatial.py`; `docs/guide/media/noise.md`).

**Prior decisions.** SEP 31 (simulation coupling) defines the incident-beam launch this
SEP restricts to the channels present at each bin. SEP 21 (absorbing boundaries) defines
the collars and their rates. ADR-066 governs the resume identity.

**Open issues.** A search on 2026-12-04 found none that asks for this. Related:

- #215, the graded-index exterior-tail floor is not tied to any observable's error. This
  SEP makes that floor decide where a channel's support begins, and puts the place
  where a channel's tail is largest inside the band that holds light, so it raises the
  priority of #215 and does not resolve it.
- #209, graded-index guides refuse hybrid `HE`/`EH` sectors: unchanged.
- #198, `couple` into a general guide checks angular admission at no more than five
  bins: the block of channels present changes with frequency, so the probe bins include
  one on each side of every limit.
- #213 and #196: unchanged.
- Moving guides and the step-index providers with per-channel support are left to #975
  and #976.

### 4. Theory

#### 4.1 The modal equations

At each frequency the field at the quadrature nodes $q$ is synthesised from the channel
amplitudes $a_m(\omega, z)$, in $\sqrt{\mathrm W}$:
$E_{qc}(\omega) = \sum_m S_{qcm}(\omega)\, a_m(\omega)$, where $S_{qcm} = e_{m}(q, c)$
is component $c$ of the field of channel $m$ at node $q$. The nonlinear polarisation
$\mathbf P_q$ is evaluated in time at each node and projected back
(`docs/guide/waveguides/modal-projection.md`):

$$
\partial_z a_m(\omega) = D_m(\omega)\, a_m(\omega)
 - i\omega\, s \sum_{q,c} Q_{mqc}(\omega)\, P_{qc}(\omega),
\qquad
Q_{mqc} = \tfrac14 \sum_n \big[W^{-1}\big]_{mn}\, \overline{e_n(q,c)}\; w_q .
$$

$D_m$ is the linear operator of channel $m$ in the run's frame, with the collar rates;
$w_q$ are the node weights; $W(\omega)$ is the flux Gram of the sampled fields, close to
the identity; and $s = n_t/n_{to}$ is the spectral crop scale, the same for every
channel, which is all the prefactor row holds on this route. $Q$ is the source
projection. It is not the coordinate dual, which the record also carries and which
recovers amplitudes from a physical field. Nothing in this SEP changes these equations;
it changes the set of pairs $(m, \omega)$ over which they are posed.

#### 4.2 Where a graded-index channel ends

For the unbounded parabolic profile
$n^2(r) = n_1^2\,(1 - 2\Delta\, r^2/a^2)$ the scalar modes are Laguerre–Gauss functions
with [3]

$$
\beta_{ml}^2 = k^2 n_1^2 - \frac{2 k n_1 \sqrt{2\Delta}}{a}\,(2m + |l| - 1),
\qquad m = 1, 2, \dots
$$

A real fibre ends the parabola at $r = a$ on a cladding of index
$n_2 = n_1\sqrt{1 - 2\Delta}$. Taking a mode as bound while $\beta > k n_2$ gives, with
$V = k a n_1 \sqrt{2\Delta}$, the estimate

$$
2m + |l| - 1 < V/2, \qquad\text{so for } l = 0:\quad m < \frac{V + 2}{4}.
$$

It is an estimate, because the truncation of the parabola changes the modes near
cut-off; the table of §2 shows it within one channel of the provider's count at every
wavelength tried.

Two limits must be told apart. The **cut-off** $\omega^{\mathrm{c}}_m$ is where
$\beta_m = k n_2$. The **support limit** $\omega_m$ of this SEP is where the provider
can still certify the channel on its finite domain: above cut-off, and with no more than
`MAX_EXTERIOR_TAIL_FRACTION` of its power beyond the matching radius. Hence
$\omega_m \ge \omega^{\mathrm{c}}_m$ up to the discretisation error of the solve, and
$\omega_m$ approaches $\omega^{\mathrm{c}}_m$ as `extent` grows (compare the last two
columns of §2).

**Between cut-off and limit the fibre guides and the model does not.** Over
$\omega^{\mathrm c}_m \le \omega < \omega_m$ channel $m$ is a bound mode that the
provider's finite domain cannot certify. The model drops it there, and so is silent
where the fibre would carry light. A run must therefore say when light reaches a limit
(§4.4), and the remedy is the one the provider already names for a refusal near the
floor: a wider matching radius.

**Below cut-off.** A guide of this provider carries one azimuthal order. Ref. [4]
(chapter 24, worked for the step profile) distinguishes two kinds of leaky mode. For
order zero, the case of a centred launch, there is no tunnelling region: below cut-off a
mode becomes a refracting leaky mode, and immediately below cut-off the eigenvalue
equation has no leaky-mode solution at all. Of the refracting leaky modes of order
$l \ge 1$, [4] says that even their smallest attenuation is relatively high, so that
they disappear rapidly along the fibre. The passages read make no separate statement of
the attenuation for order zero; its curves (figure 24-4(b)) were not read. In a ray
picture the light leaves at its first arrival at the core boundary, within about half a
ray period, a fraction of a millimetre for the fibre of §2; that length is this SEP's
estimate and is not taken from [4]. Absence is taken as the model on that estimate and
on [4]'s statement for refracting modes, read across to order zero. [4] also says that
a leaky mode close enough to cut-off can have an arbitrarily small attenuation and
persist as a spatial transient; whether that holds for order zero, with its gap below
cut-off, the passages read do not settle. The model has no such transient, and the edge
report of §4.4 marks the runs in which light reaches a limit, which are the runs it
would matter in. A guide of order $l \ge 1$ has in addition tunnelling leaky modes just
below cut-off, which can travel a considerable distance [4]; the model drops them too,
and the manual will say that a run of such a sector whose result depends on them is
outside it.

**Ordering.** The channels of one sector are ordered by eigenvalue, and a cut-off is
that eigenvalue crossing $k^2 n_2^2$, so a channel can be above cut-off only if every
channel below it is. The provider's rule (§6.1) ends the valid block at the first
channel that fails, which makes the supports nested by construction. The model does not
need nesting; the rule is the simplest one that keeps the channel labels. For a custom
radial law the tail fraction need not grow with the order, so the rule can drop a
channel that would pass on its own; it never keeps one that fails.

#### 4.3 The model: a truncation that depends on frequency

Let $\omega_m$ be the lower limit of channel $m$ and
$\mathcal{M}(\omega) = \{m : \omega \ge \omega_m\}$ the channels present at $\omega$.
The proposal is the equations of §4.1 posed on the pairs
$\{(m, \omega) : m \in \mathcal{M}(\omega)\}$, with $a_m(\omega) \equiv 0$ elsewhere:

- synthesis sums over $\mathcal{M}(\omega)$ only, which is the same as
  $S_{qcm}(\omega) = 0$ for $\omega < \omega_m$;
- projection is $Q_{\mathcal M} = \tfrac14 W_{\mathcal{M}}^{-1} S_{\mathcal{M}}^\dagger
  w$, with $W_{\mathcal{M}}(\omega)$ the flux Gram of the fields present at $\omega$,
  and $Q_{mqc}(\omega) = 0$ for $\omega < \omega_m$.

The set of pairs is fixed along $z$, and the span it selects differs from one frequency
to the next. At each frequency the projection is a Galerkin one in the pairing
$\sum_q w_q\, \overline{\mathbf E}\cdot\mathbf P$, weighted by $W_{\mathcal M}^{-1}$. A
run that declares `count` channels already makes such a projection: it drops whatever
part of the polarisation its channels do not span. Per-channel support drops, in
addition, the part that falls on channel $m$ below $\omega_m$. In the fibre that light
is radiated; in the model it is never generated.

**What is conserved.** Take the quantity
$N = \sum_\omega a_{\mathcal M}^\dagger W_{\mathcal M}\, a_{\mathcal M}$. Because the
absent amplitudes are zero, $E = S_{\mathcal M} a_{\mathcal M}$ at every bin, and

$$
a_{\mathcal M}^\dagger W_{\mathcal M}\, Q_{\mathcal M} P
 = \tfrac14\, a_{\mathcal M}^\dagger S_{\mathcal M}^\dagger w P
 = \tfrac14 \sum_q w_q\, \overline{\mathbf E_q}\cdot\mathbf P_q .
$$

The nonlinear term therefore changes $N$ at the rate

$$
\frac{dN}{dz}\Big|_{\mathrm{NL}}
 = 2 s\,\mathrm{Re} \sum_\omega (-i\omega)\,
   \tfrac14 \sum_q w_q\, \overline{\mathbf E_q(\omega)}\cdot\mathbf P_q(\omega) ,
$$

which by Parseval's theorem is proportional to
$\sum_q w_q \int \mathbf E_q\cdot\partial_t \mathbf P_q\, dt$.

- For the real cubic, $\mathbf P = \varepsilon_0\chi^{(3)}(\mathbf E\cdot\mathbf
  E)\mathbf E$, the integrand is $\tfrac34\varepsilon_0\chi^{(3)}\,\partial_t(\mathbf
  E\cdot\mathbf E)^2$ and the integral vanishes over the periodic window: $N$, the
  energy, is conserved by the Kerr term.
- For `kerr_form="analytic"` the same steps hold after dividing each bin by $\omega$:
  the photon number $\sum_\omega a^\dagger W a/\omega$ is conserved, which is what the
  manual means by calling that form number-conserving.
- A delayed (Raman) response conserves photon number and not energy, as on every route.

The algebraic step holds at each bin and the conservation is of the sum over bins;
both need the absent amplitudes to be exactly zero.
That is why the contract gains a per-channel mask (§6.1) instead of a rate that damps
whatever leaks.

**The metric.** The conserved $N$ is in the sampled Gram $W_{\mathcal M}$, the matrix
$Q$ inverts. The route's `physical_energy` uses the identity. The two differ by the
Gram defect $\lVert W - I\rVert$, which a table admits up to `DEFAULT_GRAM_ATOL`,
$10^{-4}$, a budget set equal to the tail floor because the sampled Gram is short by
the power beyond the matching radius. With $W \ne I$ the linear part also makes
$a^\dagger W a$ beat at the size of the defect. Today the defect is largest at the foot
of the active band, inside the spectral collar, where there is no light. Under this SEP
each partial channel has its largest defect at its own limit, and those limits lie
where light is: for the fibre of §2 with `extent=3.0`, `LP05`, `LP06` and `LP07` end
at 1.75, 1.44 and 1.22 µm (`LP03` and `LP04`, at 3.04 and 2.23 µm, end beyond the
declared grid; these are for 96 elements, and 64 moves them by less than 3 nm).
At any position the reported energy and $N$ differ by at most

$$
B = \sum_\omega \lVert W_{\mathcal M}(\omega) - I\rVert\; a^\dagger(\omega)\, a(\omega),
$$

the defect at each bin weighted by the energy in that bin. Neither is constant: the
Kerr term conserves $N$, and the linear part conserves the reported energy and moves
$N$ at a rate of at most $\Delta\beta\, B$, where $\Delta\beta$ is the spread of the
channels' propagation constants at a bin (the commutator of $W - I$ with the diagonal
linear operator). Over a length $L$ with the collars off, the reported energy is
therefore conserved to the integration error plus $(2 + L\,\Delta\beta)\,B$, with $B$
and $\Delta\beta$ at their largest over the run. The bound is the drafting agent's
derivation and is loose: the motion of $N$ is a beat, not a drift. The defect in $B$ is
the one at the bin, from the interpolated Gram that $Q$ inverts there, and not the
value at a knot; its largest value over the band is what the route already measures as
its active-band departure. $B$ needs no choice of width: a channel near its limit
enters through the bins in which it holds energy. The guide reports each channel's tail
fraction and its largest interpolated defect over its first knot gap, so that the size
of the term can be read before a run.

Two consequences of the model follow directly.

- **Noise.** Input shot noise is one photon per bin in each power port. A pair
  $(m, \omega)$ with $\omega < \omega_m$ is not a port and carries none, as for the
  nonpropagating bins of a free-space grid (`docs/guide/media/noise.md`). The random
  stream is drawn over every bin and masked afterwards, so a seed gives the same draw
  in the bins that are present.
- **Launch.** The flux pairing of an incident field with the channels is solved at each
  occupied bin on the block $\mathcal{M}(\omega)$. Incident light that the absent
  channels would have taken is not launched, and the coupling report counts it with the
  light the guide misses. A named-channel launch meets its declared energy before the
  mask is applied; what the mask removes is reported and not restored. The exact
  relaunch, `same_basis`, approximates nothing and refuses a field outside the port's
  span, so it refuses a plane that holds light where a channel of the port is absent
  (one from a guide with lower limits). The plane is cut with `channel_band` first.
  The maintainer decided this in phase 4.

#### 4.4 The edge of a support

**At build.** A guide that drops a channel anywhere in the active band issues a warning
of a named category when it is built, listing each such channel with its limit. Without
it a declared `count=7` could mean four channels over half the band and the user would
learn of it only from a log.

**Report.** For each partial channel the run records the energy it holds in the edge
band $[\omega_m, \omega_m(1+\epsilon)]$ as a statistic, and warns by channel name
when that energy exceeds a declared fraction of the run's energy. The width $\epsilon$
is fixed by the manual and does not depend on the collar below (Q4). This is the warning
the manual's sketch asked for. It marks the cases in which the model is least faithful:
light that the fibre would guide between cut-off and limit, light in a weakly leaky
field just below cut-off, and light in a field whose certified tail is at the floor.

**Collar.** A support that ends abruptly leaves the spectrum of channel $m$ with a step
at $\omega_m$ whenever light reaches it, and a step in frequency is a slow tail in time,
which the temporal collar then has to absorb. The grid's own band edges have the same
property, and solprop tapers them with a Planck window turned into an absorption rate
(`docs/guide/numerics/boundaries.md`). The proposal offers the same for a channel: a
**channel collar**, a window $w_m(\omega)$ rising from 0 at $\omega_m$ to 1 at
$\omega_m(1 + \delta)$, converted to a rate by the function that converts the grid's
collar, over the same reference length $\ell$ (`length / boundary_N` by default) and
with the same cap ($\alpha\ell \le 60$), and added to $D_m$. A channel whose limit is
the lowest knot has its full support and no collar. Whether the collar is on by default,
and its width $\delta$, are set by measurement in phase 3 (Q1). It is built and
verified whichever default that gives, because a moving guide would depend on it
(§6.4).

#### 4.5 Absent bins

For $\omega < \omega_m$ the amplitude, the prefactor and $D_m$ are zero, as the contract
already says of every bin outside the active mask. The mask is per channel (§6.1), so
no rate is needed to hold those bins at zero and none is applied.

### 5. Proposed interface

```text
guide = ModalGuide.from_provider(provider, knots, nodes=nodes)           # cutoff="drop"
guide = ModalGuide.on_grid(grid, provider, knots=193, n_r=2, cutoff="refuse")
print(guide)            # each channel's support, tail fraction and Gram defect at its limit
run = prop_waveguide((), None, provider=guide, grid=grid, incident=beam, ...)
```

- `cutoff`: `"drop"` (the default) or `"refuse"`. Under `"drop"` a channel the provider
  cannot certify at a knot is absent there, and the guide warns when it is built (§4.4).
  Under `"refuse"` the guide is refused by name, as today. A provider that cannot report
  a partial set (under this SEP, every provider but `GradedIndexProvider`) refuses on its
  own under either value, as today.
- `limits`: an optional mapping from channel label to a frequency in rad/s, which
  raises that channel's limit above the provider's. A limit below the provider's is
  refused. It lets a run drop a channel where it is certified but not wanted, and gives
  the verification a case with an exact reference (§7). It is also how a limit is
  imposed on a table from outside, which a moving guide would need (§6.4).
- `cutoff_collar`: the relative width $\delta$ of the channel collar; `0` for no collar.
  It does not change the edge band of §4.4.
- The limit of a channel is the lowest knot from which it is valid at every knot up to
  the top of the band. It is a knot of the guide's one set and is not refined (§12).
  It is reported per channel by the guide and recorded in the run's metadata.
- The statistic of §4.4 is on for a guide with a partial channel.

**The provider's side.** `solve` stays strict, and a provider that can report a partial
set says so through a refinement of the provider protocol, in the way
`ParameterisedMode` refines `Mode`: `PartialModalProvider(ModalProvider, Protocol)` in
`src/solprop/modes/vector.py`, with one method, `solve_partial(omega, z, *, nodes)`. It
returns a sample whose `valid` is false for the channels the provider cannot certify;
§6.1 says what such a sample holds there.
Under `"drop"` the guide calls `solve_partial` on a provider of that protocol, and
`solve` on any other. Every other caller of `solve`, the moving-guide paths among them,
keeps today's refusal by name without a change to its code.

A node rule is different. Its mesh does not depend on the frequency or on the channels;
only its tail certificate does, and today `GradedIndexProvider.node_rule` refuses unless
every channel is bound at the rule's frequency. The usual script builds the rule at the
lowest knot before it builds the guide, so that refusal would come before the guide
could drop anything. `node_rule` therefore certifies the channels that are bound at its
frequency and records which they are, with their bounds; it still refuses when the
first channel is not bound. `tail_bound` keeps its shape `(n_modes,)` and returns `nan`
for a channel that is not bound at its frequency; the rule records the certified
channels only, so no `nan` reaches a record. A caller that has not asked for partial
sets still meets the strict `solve`, so
the wider rule cannot let an unbound channel through. The guide takes each other
channel's certificate at that channel's own limit and keeps the certificates per channel
in the table. Under `"refuse"` the guide refuses a rule whose certificate does not cover
every channel, by the name used today.

**Refused, by name:**

- a channel valid at fewer than four knots (a cubic needs four);
- a channel whose valid knots are not one interval reaching the top of the band;
- the frame channel (the first) with less than the full band;
- a launch that puts a named channel's whole spectrum outside its support;
- an input state given to `Simulation.with_input` with content in absent bins;
- a resume whose guide has different supports from the file's (the identity differs);
- a moving guide, a declared basis or a degenerate block with a partial channel.

Each point of a scan builds its own guide, so a scan over the grid or the geometry
moves the limits from point to point; that is allowed and each point records its own.
Recipes and the front end take the keywords as they take the other guide options.
Output files keep their schema. `cutoff`, `limits`, `cutoff_collar` and the supports
are recorded, at their defaults too, in the guide's identity (`guide_identity`, the
`guide` block of the modal identity). That block enters the configuration hash, and it
is one of the two that the processing functions compare with a file's (§9).

### 6. Implementation strategies

#### 6.1 Carrying the support

**Option A (recommended): carry a validity mask through the existing objects.** The
provider reports `valid` per channel at each knot; the table interpolates each channel
over its own knots; the transform tables zero the maps outside each support and fill
`valid` per channel; the consumers that today reduce `valid` over channels read it per
channel; the backends mask per channel.

**Option B: one table per frequency segment.** The band is cut at the limits and each
segment gets a guide with its own channel count. The low channels' splines would then
break at every limit, and every consumer would need a notion of segment. Rejected.

**Option C: zero-filled fields with the present shared spline.** A spline through a
channel's zero and non-zero knots rings into its valid region. Rejected.

For Option A, by layer:

- **Physics (`src/solprop/modes/`).**
  - `PartialModalProvider` joins `ModalProvider` in `vector.py`, and
    `GradedIndexProvider` implements it: in `solve_partial` channels are solved in
    order, and the
    first that fails the cut-off probe or the tail floor ends the valid block. `solve`
    is unchanged. `node_rule` and `tail_bound`, which today call
    `_require_bound_channels` for every channel at the rule's frequency, certify the
    channels bound there and record them (§5).
  - `ModalSample` admits a flux metric that is positive definite on the valid block,
    with the identity on the rest (the convention `interpolated_gram` already uses
    outside the band). The reciprocal Gram, which the provider forms from the metric,
    is then nonsingular as the sample requires. At a channel that is not valid the
    fields, the channel's row and column of the generator and its boundary residual
    are zero. Nothing reads them: the table drops a channel's invalid knots before it
    interpolates. `align_modal_sample` tracks the valid block.
  - `DenseModalTable` keeps one spline per channel over that channel's knots when some
    channel is partial, and the present joint spline when none is, so a guide with full
    supports takes today's code path. Its construction check and Gram gate act on the
    valid block.
  - `ModalGuide`: the held-out checks, the profile error and the area knot are taken
    per channel over its own knots. `ProviderChannelMode` exposes its support, and its
    callers that today ask for $\beta$ anywhere in the band are restricted to it: the
    `zdw` statistic's search window, the recipe preview's `zdw`, and `aeff` at the area
    knot. The frame reads the first channel, which keeps the full band.
- **Translation (`src/solprop/translate/`).**
  - `modal_transform_tables` fills `valid` per channel, inverts the Gram on the valid
    block for $Q$ and for the coordinate dual, and leaves zeros elsewhere.
  - `interpolated_gram` and `metric_departure` (`translate/general.py`), which gate the
    route on the interpolated Gram over the band, take the identity on the absent block;
    without that an absent channel reads as a departure of one and the guide is refused.
    The departure is also reported per channel over its first knot gap (§4.3).
  - `_check_active_band` and `_check_general` require the union of the supports to
    cover the active band and each limit to lie on a knot. The debug summary of
    `translate/problem.py`, which reduces `valid` over channels, reports the supports.
  - `dispersion_operator` gains an optional per-bin support, so the shared site stays
    one site: it asks `neff` over the support only and writes zero elsewhere. The
    channel collar joins the absorber rate, which becomes per channel on this route.
    `_general_prefactor` is zero outside a support. `walk_off_buckets`, whose `active`
    argument is `(n_omega,)` today, takes the per-channel mask and treats absent bins
    as unreadable.
- **The kernel contract and the backends.** `grids.active_mask` stays what it is: the
  band mask of shape `(n_omega,)` that every route shares and that `norm_mask` defaults
  to. The general route gains a per-channel leaf, `channel_mask` of shape
  `(n_modes, n_omega)`: the band mask restricted to each channel's support. On this
  route it takes the band mask's place wherever a channel's spectrum is written, which
  is the in-stage absorber term and the hard mask of every march, under both absorber
  schemes. Without it the temporal absorber, a multiplication in time of a channel's
  whole spectrum, writes into that channel's absent bins, and the next stage reads them
  back; the stored output, the energy and flux statistics, the controller's error norm
  and the boundary monitor all read those bins. The first-same-as-last identity depends
  on the absorber term being masked as the state is (the term's own documentation
  records $7.4\times10^{-7}$ without the mask against $1.8\times10^{-16}$ with it), so
  both are changed together. Synthesis and projection are linear contractions of the
  maps, with no division by a norm or a propagation constant, and need no change.
  - In `numpy_ref` the sites are `absorber_term` and `apply_hard_mask`. The contract
    page, the frozen tables of `tests/backends/test_driver.py` and a release note change
    with them, in phase 3.
  - In the native build the band mask is read in the trial sources under
    `native/src/general/`: the stage and its finish (`trial_stage`, `trial_finish`),
    the low-storage march (`trial_low_storage`), the multistep march (`trial_adams`)
    and the split-step absorber (`trial_split_step`); and in the set-up and the
    statistics. Phase 5 goes through every reader of the mask on this route.
    `trial_separable` reads it for the free-space and planar routes and is not changed.
  - On each backend the general route takes the mask from one site, which returns the
    mask of the stage being evaluated, so that a mask that differs from one section
    of a moving guide to the next is later a change at that site (§6.4).
  - Between phases 3 and 5 the native build refuses, by name, a problem whose channel
    rows differ, as SEP 0 requires of a backend that has not yet built a feature. A
    problem whose rows are equal runs as it does today, on either backend.
- **Driver.**
  - Noise is masked after the draw, in both noise models, and the masked draw is the
    one stored, so the boundary monitor's floor and `noise_floor="subtract"` read it.
  - Named-channel launches and `with_input` states follow §4.3 and §5.
  - The incident launch (`_vector_paraxial` in `src/solprop/coupling/coupler.py`)
    solves on the full channel block in three places: `_vector_coordinates` (two solves
    against the flux matrix and a call of `_whitened_extremes`), `_closure_item` (a
    whitened eigenproblem against the Gram of the closed fields) and
    `_target_angular_vector`. With absent channels the full block is singular, so each
    runs on the block present at its bin. The same holds for `_flux_recovery` on the
    same-basis path.
  - `_probe_bins` returns at most `_TARGET_BINS` (five) bins. With partial channels it
    adds one bin on each side of every limit inside the occupied band, beyond that cap.
- **Processing, recipes, front end.** The functions of `solprop.processing.modal`
  rebuild the reference from the guide and inherit the supports; the recipe metadata
  takes the keywords.
- **GPU.** Nothing specific: the mask and the maps are data.

**Cost of the support itself at run time.** None in time or memory: the maps keep
their shape and the mask is one array of booleans. Building a guide costs the same
number of provider solves.

#### 6.2 Performance at the scale of the use case

The general modal route has been timed on one graded-index case, `grin_nonlinear` of
the standard suite: four channels, 412 nodes, 1537 frequency bins, 198 steps. The use
case of §2 is a different regime: a 10 ps pulse in a declared window of 40 ps (the
boundary monitor needs a window about four times the pulse to admit the launch), on a
600 nm to 2.1 µm grid. That grid has 40 961 coarse bins, 26 137 of them active, a
realised window of 54.7 ps and a fine axis of 163 840 samples. The pump and its
sidebands walk apart by 12 to 24 ps/m, so the pulse cannot be much shorter. The worked
example declares `dz_max` as a tenth of the self-imaging period, 0.061 mm here; that is
a choice, not a necessity, and at that step a metre is about 16 300 steps of six
evaluations.

**Measured.** solprop 0.4.0 on an Apple M5 Max, native CPU build, the default six
threads; the fibre of §2 with **two** channels, 64 elements and 768 nodes
(`extent=3.0`, `n_r=2`; 96 elements would be 1152 nodes and half as much again in time
and memory),
Kerr only (no Raman), `RungeKutta()`. The first three rows are the timed evaluations of
`Simulation.estimate()`. The last is the median wall time of the first 120 accepted
steps of a 10 cm run, 11.3 s, divided by the six evaluations of a step, so it includes
the step's other work.

| Declared window | Coarse bins | Time per source evaluation |
|---:|---:|---:|
| 2 ps | 2 049 | 0.020 s |
| 6 ps | 6 145 | 0.11 s |
| 25 ps | 24 577 | 0.99 s |
| 40 ps | 40 961 | 1.9 s |

Twelve and eighteen threads were no faster than six at 6 145 bins. At 40 961 bins
building the guide and the record took 167 s, and the run's own resource record gives a
peak resident set size of 70.0 GB (69 996 625 920 bytes; the ledger below is in the
same decimal unit) over the 392 steps it was left to take. Samples of the
process taken from outside while it was stepping read up to 51 GB, so the peak may fall
in the build; where it falls was not measured.

A stack-sampling profile of the last row during stepping gives, of the calling thread's
samples inside a source evaluation, the fraction in each part. It is not a division of
wall time among threads.

| Part | Share |
|---|---:|
| The two transform passes (fine axis, per node and component) | 83 % |
| The cubic at the nodes | 11 % |
| Synthesis, projection and the rest | 6 % |

During the transforms about three of the six threads were doing arithmetic; the others
were waiting.

**Estimates, not measurements.** At six evaluations a step and 16 300 steps a metre,
the last row is about 51 hours for a metre with two channels. The transforms depend on
the nodes and components and not on the channel count, so seven channels cost little
more in time; in memory they do not fit. In units of
`16 × nodes × 3 × channels × n_omega` bytes the record of a snapshot guide holds
fourteen:

- the synthesis and projection maps (2);
- E, H and their two reciprocal partners, each tabulated at two positions of which the
  second is a copy of the first (8);
- the six-component coordinate dual, also at two positions (4).

The unit is 3.0 GB for the two-channel run, so its record is 42 GB, against the 70 GB
peak measured. For seven channels the unit is 10.6 GB and the record 148 GB; with the
same ratio of peak to record the run as it stands would need about 245 GB. That is
about twice the 128 GB of the machine these were measured on, and three times a single
80 GB device.

**The phase.** Phase 1 profiles ten-step windows at this scale on the native CPU build,
and ranks what it finds by time and by memory. The candidates below are hypotheses to
test, in the order they will be examined. Each one that is implemented is measured as
an A/B comparison by the rules of `docs/dev/benchmarking.md`, on windows only.

*Exact: results equal to rounding.*

- **Field components that are identically zero.** An `LP` sector of
  `GradedIndexProvider` fills one Cartesian component of $\mathbf E$ and leaves the
  other two zero. The record is fixed at three, and both backends transform and
  contract all three. Carrying only the
  components that are non-zero at every node, channel and bin is a change to the record
  and the contract (`MAX_N_COMPONENTS` stays the bound; the count becomes the guide's).
  The native kernel is already written for one to three components, but refuses a
  delayed response on fewer than three, and a silica supercontinuum run declares Raman,
  so the delayed pass must be extended to the reduced count (one pair history in place
  of six). Expected: three times fewer transforms and a third of the map memory.
- **Quadrature nodes that repeat by symmetry.** For azimuthal order zero the `LP` rule
  has two angular nodes, at $\theta$ and $\theta + \pi$, with equal weights and, for a
  field that does not depend on angle, identical values. Folding them into one node
  with the summed weight halves the nodes of such a run.
- **Inactive coarse bins.** The 36 % of coarse bins outside the active band (27 % above
  $1.1\,\omega_{\max}$ and 9.5 % below $\omega_{\min}/2$) carry no state, and every
  map stores and contracts a column for each. (The columns are zero except within the
  margin by which a guide's knots overrun the band.) Maps held over the active bins
  only are a third smaller.
- **Absent bins.** With per-channel support a further block of each map is zero: about
  15 % of the (channel, bin) pairs of the seven channels of §2, more for guides with
  many high-order channels.
- **The duplicated position.** A snapshot guide tabulates E, H, their partners and the
  dual at two positions and copies the first into the second. Holding one removes six of
  the fourteen units.
- **The reciprocal partners.** For this provider the backward fields are the conjugates
  of E and H, one with its sign changed. Deriving them where they are used removes two
  more of the units that remain.
- **What must stay resident.** Twelve of the fourteen units are the reference (E, H,
  the partners and the dual), which the stepping does not contract, and which processing
  already rebuilds from the guide. If the run does not need it after the launch, only
  the two maps remain (Q5).
- **Threading of the transforms.** With half the threads idle during 83 % of the
  evaluation, the first thing to try is one single-threaded transform per row with the
  rows shared among the threads, against the present threaded plans.
- **Building the record.** `modal_transform_tables` loops in Python over every bin
  inside the table's band, with a spline evaluation and an inverse in each, and its cost grows with
  channels and bins. The profile says how the 167 s above divide between it and the
  provider's solves, and where the 28 GB of the peak that is not the record is held.

*Inside a declared budget.*

- **The radial rule.** The quadrature panels are the finite elements of the mode
  solve, with `n_r` Gauss points in each (four by default; the worked example and the
  runs above use two), so the node count follows the mesh that resolves the
  eigenproblem. The profiles are piecewise linear with kinks at the element edges, so a
  rule that is not split there is no longer exact for the quartic integrand; a coarser
  rule is adopted only with its quadrature error measured against the present one and
  that budget stated in the manual.

*To measure.*

- **The step and the stepper.** Whether `dz_max` of a tenth of the period is needed,
  and whether `Multistep()`, with one evaluation a step in place of six, holds its
  accuracy there, are decided by a work–precision comparison on a short window.
- **The Raman pass.** None of the timings above has Raman on. The delayed pass adds
  work at every node, and is profiled with the rest.
- **A GPU.** Worth timing only once the run fits a device.

**Target and end of the phase.** Two benchmarks are added to the standard suite. Both
run today, and each is a ten-step window on the native CPU build:

- *long*: the two-channel run measured above (the fibre of §2, 64 elements, 768 nodes,
  40 961 bins);
- *wide*: seven channels on the same mesh with 6 145 bins (the 6 ps window), on the
  fibre of §2 with its core radius raised to 100 µm. Today's route admits that guide's
  seven channels down to the 4.2 µm foot of the active band; at 90 µm it refuses. The
  record is 22 GB.

The target, on both, with results equal to rounding (inside the declared budget for a
changed rule): at least four times less wall time per accepted step, and at least four
times less peak resident set size of the process over the build and the ten steps. The
baseline is the value measured on the same machine at the start of the phase. Every
candidate above is either implemented or rejected with its measurement, and the phase
records for each whether it applies to a full-vector provider and to a moving guide
(§6.4).

A target only just met leaves the seven-channel use case at about 60 GB. The exact
candidates, if all of them hold, leave the two maps at one component, half the nodes and
the active bins: a few gigabytes. Phase 6 records the *long* window on the fibre of §2
with its seven channels.

#### 6.3 Cost in code and dependencies

**Cost in code (estimates, to compare at Final).** For the support: about 800 lines of
source, 1100 of tests and 300 of documentation, most of the source in `tables.py`. The
performance phase is not estimated before its profile.

**Dependencies.** None.

#### 6.4 What the extensions need of this design

The author expects the support to be extended to the step-index provider (#976) and to
moving guides of both providers (#975). Neither is in scope (§2). The two are nearly
independent: the first is a provider's `solve_partial`, the second a model for a limit
that moves along $z$. A tapered step-index fibre needs both and, as far as the code was
read, nothing more. This section records what each needs of the present design, so that
the choices made here are made knowing it.

**A moving guide.** Its maps are one Chebyshev expansion along $z$ per section
(`translate/modal_path.py`). A channel must be present at every sampled position of a
section to be expanded there, so a support can change only at a section edge. The model
that follows is one limit per section and channel, a staircase along $z$, with this SEP
holding unchanged inside a section. That model is not proposed here. What it would
need:

- *A limit imposed from outside.* Each position's table takes its section's limit,
  which is at or above its own. `limits` does that, and stays a first-class input of the
  table.
- *Shared knots.* The tables of a section's positions are expanded over one set of
  frequency knots, so a limit snaps to a knot of that set (Q2, decided).
- *The channel collar.* On a snapshot it tapers a spectral edge. On a taper it is what
  removes a channel's light before a limit moves past it, standing for the radiation of
  a mode driven to cut-off. It is built and verified whatever default Q1 gives.
- *The mask.* It would differ from one section to the next, and the kernel contract's
  statement that the maps are continuous across a section edge would not hold for a bin
  that a channel leaves there. That is a revision of the contract in its own right, so
  the leaf keeps the shape `(n_modes, n_omega)` here, and each backend reads it at one
  site (§6.1).
- *Memory.* A moving guide stores the two maps as `degree + 1` coefficients per
  section, five at the starting degree. For the seven channels of §2 that is about
  11 GB per section with every exact candidate of §6.2, and about 106 GB without them
  (estimates). The reference would have to be off the run's resident set (Q5).

**The step-index provider.**

- *Supports that are not nested.* Its channels are a declared list across orders and
  kinds, so the cut-offs do not follow the channel index. Nothing downstream of a
  provider may assume nesting (the model does not, §4.2), and V20 tests that here
  through `limits`.
- *Degenerate blocks.* The two orientations of a hybrid mode share one cut-off, so the
  rule that provider needs is to refuse a block whose channels do not share one
  support. This SEP refuses any block with a partial channel. That is stricter, and it
  is chosen because nothing here would exercise the narrower rule. The table keeps the
  support per channel, so the narrower rule is a later relaxation and not a redesign.
- *The certificate.* That provider's own test is different: the cladding decay against
  `PROFILE_MIN_W`, in place of a tail fraction on a finite domain. The guide sees only
  `valid`, and `solve_partial` already takes $z$.
- *Leaky modes.* For orders above zero absence is a weaker model (§4.2). Continuing a
  channel below cut-off as a lossy one would be a lower limit with a loss in $D_m$,
  which this design admits.
- *Performance.* Three of the exact candidates of §6.2 are particular to a snapshot of
  an `LP` sector of order zero: the zero components, the folded angular nodes and the
  duplicated position. The target of §6.2 can be met by those alone, which is why
  phase 1 records what each candidate does for the other cases.

### 7. Verification and validation

| | Check | Quantity | What sets the tolerance |
|---|---|---|---|
| V1 | Full supports | A guide whose channels all cover the band, built under `cutoff="drop"`, against the same guide under `"refuse"`: the tables (phase 2), and a ten-step run on the same backend and thread count (phases 3, 4 and 5, as each adds code on the path) | Bit identity: the joint spline, equal mask rows, no collar on a channel whose limit is the lowest knot, the unmasked noise draw and the same node rule are the same code path |
| V2 | Limits | Each $\omega_m$ against a cut-off computed independently, and against $(V+2)/4$. The reference is a deliverable of phase 2: the layer oracle of the modal-design tests covers the TE0 and TM0 sectors at one wavelength today, and gains an `LP` residual of order $l$ ($J_l$ and $Y_l$ inside, $K_l$ outside) and a root for the cut-off $\beta = k n_2$, compared with the provider on a non-dispersive profile | $\omega_m \ge \omega^{\mathrm{c}}_m$ less the oracle's measured discretisation error; the gap does not grow over `extent` 1.5, 2, 3 at knot resolution; the estimate within one channel |
| V3 | No ringing | A partial channel's interpolated field and $\beta$ at held-out frequencies in its first knot gaps, against fresh solves | The existing `beta_rtol` and profile-error budgets, per channel |
| V4 | Linear propagation | A pulse in one partial channel whose spectrum straddles the limit, set as a masked state at the problem level: the part above acquires the phase $\beta_m z$ of fresh provider solves at those bins; the part below is absent | `beta_rtol` times $\beta_m z$ |
| V5 | Absent bins | Every absent (channel, bin) of the state and of each stage derivative over ten steps of a Kerr run with light at a limit, temporal absorber on, for each march the route offers (`RungeKutta`, `LowStorageRungeKutta`, `Multistep`), each under both absorber schemes | Exactly zero |
| V6 | First-same-as-last | The stored last stage against a fresh evaluation at the accepted state, with partial channels, for each march that reuses a stage | Rounding, as the absorber term's documentation records for the route today |
| V7 | Conservation | (a) The rate of $N$ from one source evaluation, at a state with light at a limit. (b) The reported energy over ten steps of a Kerr run with light at a limit, collars off; photon number for the analytic form | (a) The value the same rate takes for the same state on the guide with full supports, where aliasing of the quartic on the fine axis sets it and the support does not. (b) The integration error at the run's `rtol`, plus the aliasing term of (a) over the length, plus $(2 + L\,\Delta\beta)\,B$ of §4.3 with $B$ evaluated on the run's saved states. No width enters, so the check does not wait for Q4 |
| V8 | Raised limits | A guide whose channels all cover the band (today's route is the reference), against the same guide with the limits of its upper channels raised into the lit band through `limits`, noise off. Observable: the relative 2-norm of the difference of the two states over the bins present in both, after ten steps, at three positions of the raised limits | The difference has two parts. One is first order in the dropped amplitude and is compared with $\sqrt{\eta}$, where $\eta$ is the fraction of the reference run's energy below the raised limits. The other does not fall with $\eta$: the reference's projection onto a present channel $n$ includes $(W^{-1})_{nm} S_m^\dagger w P$ for a dropped channel $m$, first order in the Gram's off-diagonal, and the raised guide has no such term. Its size $f$ is found by applying both projections to the reference run's polarisation over the bins present in both, times the length. The three positions are chosen with $\sqrt{\eta} \ge 10 f$; the ratio of the observable to $\sqrt{\eta} + f$ is reported and must not grow as $\eta$ falls. With the limits below all of the reference's content the observable is at most $2f$ |
| V9 | Knot placement | Shift the knots so a limit moves by one gap | The change in V8's observable, reported, not gated |
| V10 | Noise | The masked draw against the unmasked one for one seed | Equal in present bins, zero in absent ones |
| V11 | Launch | A `vector_paraxial` incident beam into a guide with limits raised by `limits`: amplitudes at bins where all channels are present against the same guide without the raised limits; amplitudes at a bin where $k$ channels are present against the same provider declared with `count` $= k$ | Rounding |
| V12 | Walk-off | `walk_off_buckets` with a limit inside the band | Absent bins contribute no rate |
| V13 | Identity | A resume across a change of supports; a rebuild of the reference by the processing functions; the same rebuild from a file whose stored identity lacks the new fields | Refused by name; equal to the run's tables; refused with `OutputError`, whichever entry it names first |
| V14 | Limit report | The tail fraction and Gram defect each guide reports at each limit, against direct evaluation | Rounding |
| V15 | Parity | `numpy_ref` against native, ten steps, partial channels | The existing parity tolerance of the general route |
| V16 | Performance | Each change of phase 1: wall time per source evaluation and per accepted step, and peak resident set size over the build and the ten steps, on the *long* and *wide* benchmarks of §6.2, before and after | Results equal to rounding for the exact changes, inside the declared budget for a changed rule; the target of §6.2 for the phase |
| V17 | Published physics | First GPI sidebands of the fibre of §2 against 125 THz from the self-imaging period and $\beta_2$, and the 123.5 THz measured in [1] | Reported in the worked example; the formula keeps only $\beta_2$, so a few per cent |
| V18 | Edge report | The edge statistic against a direct sum over the edge band; the run warning on each side of its threshold; the build warning for a guide that drops a channel and its absence for one that does not | Rounding; fires and does not fire |
| V19 | Channel collar | The rate added to $D_m$ against the grid collar's conversion of the same window; its cap; its absence outside $[\omega_m, \omega_m(1+\delta)]$ and on a channel with full support | Rounding |
| V20 | Supports that are not nested | A guide in which `limits` raises a lower channel's limit above a higher channel's: the absent bins over ten steps, as in V5; and the launch at a bin where the channels present are not the first $k$ | Exactly zero; rounding against a direct solve of the flux pairing on the block present at that bin, formed in the test from the guide's fields |

No test or timing runs a full-length propagation. In phase 3, before launches are
masked, the run-level checks set masked states at the problem level and bring light to a
limit by raising the limit into the pulse's spectrum with `limits`.

V17 has two parts. The gallery example is a short case sized to the gallery's budget: a
pulse of about a picosecond at a few hundred kilowatts over a few centimetres, a few
minutes of run time, with its output committed like the other galleries'; phase 6 fixes
its numbers. The comparison with [1] at the experiment's power needs the use-case run,
tens of hours long, which is a user's run and not a check of this SEP; its result is
recorded in Part II when it exists.

### 8. Documentation

- `docs/guide/waveguides/general-modal.md`: a section on per-channel support, the
  default, the edge report, and the entry under what the route does not do rewritten.
- `docs/guide/waveguides/graded-index.md`: the near-cut-off paragraph, with what
  `"drop"` does at the tail floor and the gap between cut-off and limit.
- `docs/guide/waveguides/modal-tables.md`: the statement that every sample is valid,
  and the Gram gate per channel.
- `docs/guide/waveguides/radial-quadrature.md`: folded nodes and any changed rule
  (phase 1).
- `docs/guide/waveguides/solid-fibres.md`: the sentence that bounds the channel count
  by the long end of the active band.
- `docs/guide/media/noise.md`: absent channel bins carry no photon.
- `docs/dev/kernel-contract.md`: the per-channel active mask and the component count.
- `docs/guide/performance/resources.md` and `docs/dev/benchmarks.md`: the memory of a
  general modal run, the use-case benchmark and what phase 1 measured.
- A worked example in the waveguide gallery: the fibre of §2 with seven channels.

### 9. Compatibility and impact

- **Default.** `cutoff="drop"` is the default. For a guide whose channels all cover the
  band the results are unchanged. A guide that is refused today builds, with a warning
  that names the dropped channels and their limits. `cutoff="refuse"` restores the
  refusal.
- **Direct callers of the provider.** `GradedIndexProvider.node_rule` and `tail_bound`
  return where today they refuse for a channel that is not bound at the rule's frequency
  (§5): the rule certifies the channels that are bound, and `tail_bound` returns `nan`
  for the others. `solve` is unchanged, and so are the other providers.
- **Kernel contract.** At least two changes, each with a release note: the general route
  gains the per-channel mask leaf, and the record's component count becomes the guide's.
  Phase 1 may add others (maps over the active bins only, one tabulated position, a
  reference that is not resident); each is recorded on the contract page when it is
  made. The frozen tables of `tests/backends/test_driver.py` are rewritten with each.
- **Identity and resume.** The modal identity records the new fields at their defaults,
  so the configuration hash of every general modal run changes with the release that
  carries them, and a file written before it does not resume after it. That is the
  project's rule for new configuration fields.
- **Older files.** A general modal file written before that release still reads: the
  field, the axes, the statistics and the metadata, as ADR-066 has it. It is refused by
  the functions of `solprop.processing.modal` that rebuild the reference from a guide.
  They compare the rebuilt table's identity with the stored one, and then the rebuilt
  guide's, entry for entry. Phase 1 comes first and already brings the refusal: the
  table's identity records the node count, the component count, the number of
  tabulated positions and whether the dual is held, which are what its candidates
  change. The new entries of the guide's identity (§5) would bring it on their own. No
  compatibility path is added: such a file is processed with the release that wrote
  it. The author judged that there are no runs of the route to keep (Part III). The
  release note of each change says so.
- **Output schema.** Unchanged.
- **Luna.jl.** It has no general modal route, so there is no difference to record.

### 10. Alternatives considered

- **Move the foot of the grid's low-frequency collar.** The factor one half in the
  active band is a convention of the grid. A foot at $0.9\,\omega_{\min}$ would shorten
  the band a guide must cover from a factor 2 to about 1.1 below the declared edge. For
  the fibre of §2 that admits three channels, not seven, and it changes a grid
  convention that the output record and several routes assume. It is independent of
  this SEP and is not proposed here.
- **Close the outer boundary.** A finite cladding ending at a wall keeps every channel
  bound at every frequency: below its core cut-off a channel continues as a cladding
  mode. It is a small change confined to the provider. It models a bare fibre in air;
  in a coated fibre the cladding light is stripped, and the model would keep it. It
  remains a possible separate option of the provider.
- **A double-clad profile through a custom radial law.** Needs no code, but the `LP`
  family's contrast limit of 0.02 is measured from the axis to the outer medium, and a
  fibre of numerical aperture 0.2 is already at 0.019.
- **A damping rate in absent bins in place of a mask.** The first draft kept the shared
  mask and proposed to measure what leaked into absent bins, with a capped rate to
  remove it. Leaked content is read back by the next stage's absorber term and by the
  statistics, and the conservation identity of §4.3 needs exact zeros, so the mask is
  adopted outright.
- **Opt-in.** The first draft kept refusal as the default. The author chose `"drop"`,
  because it acts only where a guide is refused today and the build log and the edge
  report make it visible.
- **Performance as a separate proposal.** Optimisations that leave results unchanged
  need no SEP. It is kept here, first, because the use case does not fit in memory
  without it and because the component count and the per-channel mask revise the same
  contract.
- **Leave it to the user.** Declaring a shorter grid loses the long sideband, and with
  it the four-wave mixing that produces the short one.

### 11. Phases

1. **Performance.** The profile, the candidates and the two benchmarks of §6.2, on the
   native CPU build with `numpy_ref` kept in step where the record changes. Qualified
   by V16 and the target.
2. **Modes.** `PartialModalProvider`, `solve_partial` on `GradedIndexProvider` and the
   per-channel certificate of the node rule;
   per-channel knots, splines, checks and limit reports in the table and the guide;
   `limits`; the build warning; the `LP` cut-off oracle. Verifies V1 (tables), V2, V3,
   V14.
3. **Translation and `numpy_ref`.** Transform tables, the Gram gate, the two checks, the
   linear operator, prefactor, walk-off mask and channel collar; the per-channel mask
   leaf in the contract and in `numpy_ref`, with the frozen tables; the native build's
   refusal of unequal rows. Measures the collar of Q1. Verifies V1 (run), V4 to V9, V12
   and V19, and the run of V20, on states masked at the problem level.
4. **Driver.** Noise, launches, the coupling solves, the edge statistic and warning, the
   processing rebuild, identity and resume. Verifies V1 (run), V10, V11, V13, V18 and
   the launch of V20.
5. **Native.** The per-channel mask in every march of the native CPU build. Verifies V1
   (run) and V15, and V5, V6 and the run of V20 on native.
6. **Documentation.** The manual pages of §8, the recipe metadata, the gallery example
   and the *long* benchmark window on the fibre of §2. Records V17.

### 12. Open questions

- **Q1 (phase 3).** Channel collar on or off by default, and its width $\delta$, from
  the sensitivity of V8's observable and of the temporal window's edge energy to both.
- Q2, whether a limit snaps to a knot or is refined by bisection with a knot added
  there, was decided by the author on 2026-12-08: it snaps. A moving guide expands the
  tables of several positions over one set of knots, which a knot added for one
  position's limit would break (§6.4).
- Q3, the provider's side of `"drop"`, was decided by the author on 2026-12-04 as §5
  states it. The other numbers are kept.
- **Q4 (phase 4).** The width $\epsilon$ of the edge band and the default threshold of
  the edge warning.
- **Q5 (phase 1).** Whether the reference (E, H, the partners and the dual) must stay
  resident during a run.

### 13. References

1. K. Krupa, A. Tonello, A. Barthélémy, V. Couderc, B. M. Shalaby, A. Bendahmane,
   G. Millot and S. Wabnitz, "Observation of geometric parametric instability induced by
   the periodic spatial self-imaging of multimode waves," *Phys. Rev. Lett.* **116**,
   183901 (2016). doi:10.1103/PhysRevLett.116.183901
2. S. Longhi, "Modulational instability and space time dynamics in nonlinear
   parabolic-index optical fibers," *Opt. Lett.* **28**, 2363 (2003).
   doi:10.1364/OL.28.002363
3. D. Gloge and E. A. J. Marcatili, "Multimode theory of graded-core fibers," *Bell
   Syst. Tech. J.* **52**, 1563 (1973). doi:10.1002/j.1538-7305.1973.tb02033.x
4. A. W. Snyder and J. D. Love, *Optical Waveguide Theory* (Chapman and Hall, 1983),
   chapter 24, "Leaky modes", and chapter 7 on leaky rays.

## Part II — Implementation record

### Phase 1 — Performance

- **Scope:** phase 1 of §11, 2026-12-08. Implemented by Claude Opus 5.5 for John
  Travers on `feature/sep-0055-per-channel-frequency-support`, commits 0a5933c5 to
  2a608ce2 (the benchmarks, then one commit per change below).
- **Delivered:**
  - Benchmarks: `benchmarks/guides.py` (`grin_use_case`), `benchmarks/registry.py`
    (`grin_long`, `grin_wide`, set `sep55`), `benchmarks/worker.py` (peak RSS at
    construction, after the backend and after stepping), `benchmarks/ab.py` (those
    medians beside the stepping ones).
  - The record: `src/solprop/translate/modal_tables.py` (`ModalTransformTables` holds
    the two maps and the node rule; `ModalReference`, `modal_reference`, `band_flux`,
    `band_chunks`, `field_components`, `node_classes`, `rule_nodes`),
    `src/solprop/translate/modal_path.py`, `src/solprop/modes/tables.py`
    (`DenseModalTable.evaluate_band`), `src/solprop/modes/graded_index.py`
    (`radial_profile`).
  - The route and its readers: `src/solprop/translate/general.py`
    (`GeneralModalRoute.reference`, `reference_tables`, `_map_components`),
    `src/solprop/translate/responses.py` (`RegionalResponseTables.restricted`),
    `src/solprop/translate/problem.py`, `src/solprop/translate/coupling.py`,
    `src/solprop/coupling/port.py` (`InputPort.reference`),
    `src/solprop/coupling/coupler.py`, `src/solprop/processing/modal.py`
    (`ReferenceTables`), `src/solprop/processing/planes.py`,
    `src/solprop/driver/simulation.py` (`_port`),
    `src/solprop/backends/node_chunk.py` (`GENERAL_MIN_NODE_CHUNK`),
    `src/solprop/backends/numpy_ref/general_modal.py`, `native/src/bindings`,
    `native/src/solprop_native/_lowering.py`, `native/src/solprop_native/backend.py`.
  - Tests: `tests/driver/test_general_reduced_maps.py` (new), and the record, path,
    route, coupling, processing, display and chunk modules updated.
  - Pages: `docs/dev/kernel-contract.md`, `docs/dev/backends.md`,
    `docs/dev/conventions.md`, `docs/dev/benchmarks.md`,
    `docs/guide/waveguides/modal-tables.md`, `docs/guide/performance/resources.md`;
    changelog fragments `sep55-modal-reference.breaking.md`,
    `sep55-field-components.breaking.md`, `sep55-radial-profile.added.md`,
    `sep55-general-chunk-floor.changed.md`.
- **Deviations from the proposal:** none of physics or interface. §6.2 listed
  candidates; two that it did not name were needed and are reported here: the launch's
  coupling held the reference up to five times and built it twice, which became the
  peak once the record was slimmed, and the general node chunk was too small to thread
  on the long window. Candidates 6 (maps over active bins only), 7 (transform
  threading) and 9 (radial rule) were not needed for the target and were not done; the
  chunk floor took the place of 7.
- **Decisions:**
  - **Q5, decided:** the reference is not resident. Nothing reads E, H, the partners
    or the dual during a run: the launch's coupling reads them before it, and the
    processing functions rebuild them from the guide. The record keeps the maps and
    the node rule, and `modal_reference` rebuilds the fields where they are read.
    Recorded as ADR-082.
  - The maps carry the leading Cartesian components the guide's E occupies, read from
    the samples (exact zeros). A guide declaring a delayed response or a gas fill keeps
    three, the count those channels execute on; the choice is read from the guide's
    declarations so the processing rebuild makes it too.
  - Nodes whose stored E is bit-identical at every knot, in one region, fold. Bits, not
    the family, decide it; the identity counts the rule's nodes because rounding may
    fold differently on another machine.
  - The general chunk holds at least 16 nodes under the default budget, a fixed count
    so that chunks and the order of the projection sums do not depend on the machine.
- **Verification:**
  - Each reduction against the unreduced run, four nonlinear steps of the LP guide on
    both backends: within 1e-12 of the field's scale (components, folding). The folded
    record against the unfolded one summed over each class: bit for bit.
  - The affected modules on an Intel Xeon Gold 6240 (`pytest -n 8`): 4 362 passed with
    the backend, driver and display modules, 4 048 with translation, processing,
    modes and coupling, 22 native; `poe size-check` within budget. The gate, slow and
    coverage lanes run in PR CI.
  - Benchmarks (§6.2, V16), the verdict: an interleaved A/B of `main` (6a503845)
    against the phase's last commit (7b296092), three rounds, on an exclusive AMD EPYC
    7763 node at 16 threads, 2026-12-08. Both arms took the same 27 accepted steps, and
    the fields agree to 6e-19 (`grin_long`) and 5e-18 (`grin_wide`) of their scale.
    - `grin_long`: stepping 221.0 to 26.3 s (8.19 to 0.97 s per step, ratio 0.119,
      rounds 0.118–0.120); peak RSS 85.2 to 8.66 GB; construction 509 to 47 s.
    - `grin_wide`: stepping 26.4 to 3.40 s (0.98 to 0.126 s per step, ratio 0.128,
      rounds 0.128–0.129); peak RSS 45.7 to 5.97 GB; construction 175 to 92 s.
    - Against the ≥4× target: 8.4× and 7.8× in time per step, 9.8× and 7.7× in
      peak RSS. Met on both benchmarks. Per change: see `docs/dev/benchmarks.md`,
      "The general route on a long window (SEP 55)".
  - A fresh-context review of the phase's diff found no wrong physics; its four
    findings (rule node identity, `ReferenceTables` consistency, dispersive channels
    on fewer components, the consumed native payload) were fixed in 2a608ce2.
  - Not run: a Raman profile of the use case (a Raman guide keeps three components and
    takes none of the component reduction); `dz_max` work against precision, which
    the benchmark lengths cannot show (the controller's growth sets the steps): it
    moves to the phase-6 gallery run. GPU: not timed (§6.2).
- **Sources checked:** none; the phase adds no physical constants.
- **Limitations:** the component reduction and the fold apply to guides whose fields
  allow them: a full-vector hybrid guide keeps three components and folds nothing, a
  Raman or gas guide keeps three. A rule of more than two angles folds only where the
  provider's radius rounds alike. A moving guide takes both where its fields allow at
  every position.
- **Open questions:** Q5 is closed above. No new ones.
- **Cost:** 6a503845..2a608ce2, raw lines: `src` +1 248 / −652, `native/src` +14 / −9,
  `tests` +1 139 / −290, `benchmarks` +175 / −4.
- **Handoff:** phase 2 builds on a record that holds S, Q and the node rule only, with
  `n_components` from 1 to 3 and possibly folded nodes; per-channel validity enters
  `modal_transform_tables` at the same place the maps are built (`band_chunks`), and
  the processing rebuild goes through `general.reference_tables`.

### Phase 2 — Modes

- **Scope:** phase 2 of §11, 2026-12-08. Implemented by Claude Opus 5.5 for John
  Travers on `feature/sep-0055-per-channel-frequency-support`, commit 11bb361b and the
  review's fixes after it (the
  `LP` cut-off oracle and V2's tests came earlier, in a1789a07).
- **Delivered:**
  - The provider: `src/solprop/modes/vector.py` (`PartialModalProvider`,
    `masked_sample`, and what an absent channel holds, checked when a `ModalSample` is
    built); `src/solprop/modes/graded_index.py` (`solve_partial`; `node_rule`
    certifies the bound channels and names them, as `certified_channels`;
    `tail_bound` gives `nan` for a channel that is not bound).
  - The table: `src/solprop/modes/tables.py` (`DenseModalTable.supports`, `limits`,
    `partial` and `channel_valid`; a cubic per support start when any channel is
    partial, the joint cubic otherwise; tracking over the channels valid in both
    samples; `channel_supports`, `raised_supports`; `channel_index_table` over a
    channel's own support).
  - The guide: `src/solprop/modes/guide.py` (`cutoff`, `limits`, `ChannelLimit`,
    `ModalSampling.supports` and `limit_report`, `ProviderChannelMode.support`, the
    held-out checks per support group); `src/solprop/exceptions.py`
    (`ChannelSupportWarning`); `src/solprop/modes/base.py` (`zdw` inside a channel's
    support); `src/solprop/recipe/preview.py` (the preview over each channel's
    support); `src/solprop/recipe/type_metadata.py` (`cutoff` and `limits` on
    `ModalGuide.on_grid`).
  - `src/solprop/translate/general.py`: the general route refuses a guide with a
    partial channel by name until phase 3 builds the mask.
  - Tests: `tests/modes/test_channel_supports.py` (new, 25 tests),
    `tests/modes/test_modal_tables.py` (the tracking refusal it pinned is now a
    refusal when the sample is built).
  - Pages: `docs/guide/waveguides/graded-index.md` (a section on channels bound over
    part of the band), `docs/guide/waveguides/vector-fields.md`; changelog fragments
    `sep55-channel-supports.added.md`, `sep55-channel-supports.breaking.md`.
- **Deviations from the proposal:**
  - `cutoff_collar` moves to phase 3 with the collar it sets: no part of phase 2
    reads it, and Q1 sets its default there. The identity gains it in phase 3, which
    changes the identity again (no compatibility, as decided).
  - None of physics or interface otherwise.
- **Decisions:**
  - The cubic of a partial table is fitted once per distinct support start, not per
    channel: a generator entry `(m, n)` lives on the later of its two channels'
    supports, so the entries group by `max(start_m, start_n)`. With every support
    full there is one group, and the table takes today's joint fit, so V1 holds bit for
    bit.
  - An absent channel's flux-metric row and column are the identity's, and its
    reciprocal Gram keeps its own diagonal. This lets every inverse over the whole
    channel set stay defined without a special case.
  - `limits` snaps a value to the lowest knot at or above it (Q2), and refuses one
    below the provider's limit or above the band.
  - The general route refuses a partial guide until phase 3; a run that ignored the
    supports would propagate zeros through a singular Gram.
- **Verification:**
  - V1 (tables): a guide with full supports is identical under `"drop"` and
    `"refuse"`, apart from `cutoff` in its identity; `solve_partial` equals `solve` bit
    for bit where every channel is bound.
  - V2: the provider's limits against the `LP` oracle's cut-offs (a1789a07, slow lane).
  - V3: each partial channel's first gap is held out against a fresh solve at
    `beta_rtol`; a too-coarse grid is refused there (at 41 knots, LP0,7's first gap
    at 1.26e-6).
  - V14: the limit report's tail fraction and per-channel Gram defect against direct
    evaluation.
  - The refusals of §5 that belong to the table and guide: a support of fewer than
    four knots, a support that does not reach the top, the first channel partial, a
    declared basis, a degenerate block or a moving guide with a partial channel, a
    limit below the provider's, and a rule short of a channel under `"refuse"`.
  - The use case (§2's fibre, seven LP0m channels, 64 elements, extent 3, 193 knots)
    builds in 19 s at 1.0 GB. Its limits are LP0,3 at 3.04 µm, LP0,4 at 2.20 µm, LP0,5
    at 1.74 µm, LP0,6 at 1.42 µm and LP0,7 at 1.21 µm, and LP0,1 and LP0,2 have the
    full band. At extent 4 the first-gap check refuses LP0,4 at 1.44e-6.
  - The affected modules on an Intel Xeon Gold 6240 (`pytest -n 8`): 2 181 in modes
    and recipe, and 6 187 passed in translation, processing, coupling, driver, display,
    service and the general-route backend modules. The slow lane, which holds V2, runs
    in PR CI.
  - A fresh-context review of the phase's diff found nothing serious. It compared the
    full-support path with the parent commit and found it bit for bit identical, and
    found no leak into the full channels at knots or midpoints. Of its minor findings,
    four were fixed:
    - a step-index rule's tail was missing from the limit report;
    - the Gram defect was one number for the whole matrix and is now per channel;
    - a present channel's `solved_area` was refused where a higher channel is absent;
    - a limit named twice was accepted.
    One is phase 4's: the processing rebuild (`guide_reference`) does not yet carry
    raised limits.
- **Sources checked:** none; the phase adds no physical constants.
- **Limitations:** the interpolated Gram defect over a channel's first gap is 7e-5 to
  1e-3 on the use case at 193 knots, and 5e-5 to 1.4e-4 at 385. At 97 knots the
  guide is refused, because LP0,1's held-out β misses at 1.4e-6. The defect falls with
  the knot spacing more slowly than a cubic's fourth power, because a finer grid moves
  each limit nearer cut-off. Its floor is the tail fraction at the limit (LP0,3: tail
  1.0e-4, defect 1.0e-4). Phase 3's Gram gate, taken per channel, meets this; the
  collar (Q1) is the other lever.
- **Open questions:** none new. Q1 is phase 3's.
- **Cost:** 344cc866..(this phase), raw lines: `src` +1 454 / −140, `tests` +415 / −2,
  `docs` +37 / −6.
- **Handoff:** phase 3 reads `DenseModalTable.channel_valid(omega)` (or the bins'
  `ModalSample.valid`) to build the per-channel mask. `transformed_sample` and
  `masked_sample` keep the absent channels clean, and the identity already carries
  `supports`. The route's temporary refusal in `general_modal_route` is the place to
  start. Phase 4 also makes `guide_reference` rebuild the table with the guide's own
  supports.

### Phase 3 — Translation and the reference backend

- **Scope:** phase 3 of §11, 2026-12-08. Implemented by Claude Opus 5.5 for John
  Travers on `feature/sep-0055-per-channel-frequency-support`, commits 464a3001 and 4a616717
  (the review's fixes).
- **Delivered:**
  - The contract: `GeneralRoute.channel_mask`, a Boolean `(n_modes, n_omega)` leaf
    (`src/solprop/translate/routes.py`), checked in `src/solprop/translate/problem.py`.
    The checks are its shape, that no bin lies outside the active band, that row 0 is
    the active band, that no row is empty, and that each row is one interval reaching
    the top. The debug
    summary gives each partial channel's limit. Documented in
    `docs/dev/kernel-contract.md`.
  - The one site for a channel's bins, `solprop.linear.channel_band`. It is read by
    `dispersion_operator` (D is zero outside it), by assembly (the leaf,
    `_general_prefactor` zero outside it, and the noise floor cut to it before the
    initial power is formed) and by `walk_off_buckets` (a 2-D mask; an
    absent bin takes the slowest bucket, as an inactive one does).
  - The reference arrays: `band_metric` in `src/solprop/translate/modal_tables.py`
    inverts the flux Gram with the identity on an absent channel's row and column, for
    Q and for `interpolated_gram`. `valid` is per channel. The route's checks read the
    union of the supports (`src/solprop/translate/validation.py`). The phase-2 refusal
    of a partial guide is removed.
  - numpy_ref: `band_mask(problem)` (`passes/stepping.py`) is the one site. It is the
    leaf on the general route and the active mask elsewhere, read by the workspace's
    hard mask and the source's in-stage absorber term, so both absorber schemes and
    every march see it.
  - The channel collar: `solprop.boundaries.channel_collar_rate`, a Planck window from
    `omega_m` to `omega_m (1 + delta)` converted by `collar_rate` over the absorber's
    reference length and capped as the grid collar is. It is zero outside the window.
    `channel_absorber_rates` (`src/solprop/translate/linop.py`) makes the absorber rate
    per channel only when some channel has a collar, so a guide without one takes the
    shared rate unchanged. `ProviderChannelMode` gains `limit` (`None` for a full
    support) and `collar`, and `ModalGuide.from_provider` and `on_grid` gain
    `cutoff_collar` (`DEFAULT_CUTOFF_COLLAR = 0.0`), which is recorded in the identity.
  - solprop-native refuses unequal rows by name until phase 5.
  - Tests: `tests/backends/test_channel_mask.py` (new, 21 tests). The constructions of
    `GeneralRoute`, the frozen route union in `tests/backends/test_driver.py` and the
    recipe metadata are updated. Two native tests that read a lowered problem after a
    workspace had taken its arrays (phase 1, 0eebc89e) now read it first. They failed in
    CI from that commit on.
  - Pages: `docs/guide/waveguides/graded-index.md` (running a partial guide, the hard
    edge and the collar); changelog fragment `sep55-channel-mask.breaking.md`.
- **Deviations from the proposal:** none of physics or interface.
  - V6 (first-same-as-last) is phase 5's. numpy_ref does not reuse a stage
    (`numpy_ref/engines.py`), so it has no stored last stage to compare. What phase 3
    tests instead is the property that reuse rests on: on every march under the
    nonlinear absorber scheme, the state reaching the hard mask is already zero in
    every absent bin, so the mask removes nothing and the last stage's source is the
    accepted state's. The test spies on the workspace's mask. With the in-stage
    absorber's mask made shared rather than per channel, it fails; the first form of
    this test, which compared the state before and after the mask, passed with the
    mask removed and was replaced in review. The SEP's V6 proper runs on native in
    phase 5.
  - V8's last clause ("with the limits below all of the reference's content the
    observable is at most 2f") does not hold, and its test gates a budget that adds
    the refitted spline. A raised channel takes its own cubic over its remaining knots
    (§6.1), so above the limit its β differs from the full guide's by interpolation,
    and `f` does not see that. With both limits below all of a narrow pulse's light,
    the observable is 1e-10 to 2e-10 against `2f` of about 8e-13. It equals, to three
    digits, `r = ||Δβ z a_ref|| / ||a_ref||` over the present bins, where Δβ is the
    raised channels' β minus the full guide's. The test holds the observable to
    `1.1 (2f + r)`, with measured ratios of 0.998 and 0.999. An automated review of #967
    raised the point after the SEP was accepted. The test is
    `test_limits_below_the_light_depart_by_the_refitted_spline`.
- **Decisions:**
  - **Q1: the channel collar is off by default.** The measurement: the graded-index
    fixture, three LP0m channels, LP0,2 and LP0,3 raised to 1.86e15 rad/s inside the
    lit band, a 400 fs window (257 bins), a 1 mm run, temporal absorber on. Against the
    same guide with full supports:

    | δ | V8 observable | raised channels' light kept | edge energy |
    |---|---|---|---|
    | 0 | 0.18 | 0.78 | 4.3e-5 |
    | 0.01 | 0.35 | 0.35 | 3.0e-5 |
    | 0.03 | 0.44 | 0.014 | 1.5e-6 |
    | 0.1 | 0.45 | 0 | 8.5e-10 |

    The edge energy is the fraction in the outer tenth of the window at each end, and
    0.9e-9 on the reference. These figures are for the in-stage scheme. Split-step
    gives 0.84 kept at δ = 0 over ten steps and 0.80 over forty, approaching the
    in-stage value. Every width moves the run further from the reference, because the
    collar absorbs the light that lives just above the limit. It lowers the edge energy
    only by removing that light.
  - **The hard edge drains light near a limit.** With no collar, the step at a limit
    is a slow tail in time, and the temporal collar absorbs it. In the case above the
    raised channels lost 22 % of their remaining light over 1 mm. The drain is a rate
    in z, set by the temporal collar and not by the step count: in the in-stage scheme
    10 and 40 steps agree to all digits. This is §4.4's step, measured. The user page
    says to keep the light above the limits. Phase 4's edge statistic (Q4) is what
    reports it on a run.
  - The absorber rate becomes per channel only when a collar is present, so the path of
    a guide without one does not change (V1).
  - `channel_band` uses `omega >= limit`, the same test as
    `DenseModalTable.channel_valid`, so the mask and the table's own support cannot
    disagree at a knot.
- **Verification** (`tests/backends/test_channel_mask.py`, the cheap graded-index
  fixture: 32 elements, 17 knots, the 65-bin grid of `grin_grid`):
  - V1 (run): a guide with full supports runs bit for bit the same under `"drop"` and
    `"refuse"`, with the active band in every row of the mask.
  - V4: a linear pulse across LP0,3's raised limit. Above it, the phase relative to
    LP0,1 equals −(β₃ − β₁)z from fresh provider solves to `beta_rtol`, with modulus 1 to
    1e-9. Below it, the bins are exactly zero.
  - V5: with light at LP0,4's limit, the Kerr term on and the temporal absorber on, the
    absent bins of every nonlinear evaluation and of the final state are exactly zero.
    This holds for `RungeKutta`, `LowStorageRungeKutta` and `Multistep`, each under
    both absorber schemes.
  - V6 (the property it rests on; see Deviations), for `RungeKutta`,
    `LowStorageRungeKutta` and `Multistep`.
  - V7(a): the energy rate `Re Σ a^H W N` at a state with light at a limit equals the
    full guide's to 64 ε of its scale. Both are the quartic's aliasing at rounding, and
    the photon rate agrees as well.
  - V7(b): over ten steps of a Kerr run with light at a limit, collars off, the
    reported energy moved by 1.9e-9 of itself, against the bound's 1.8e-5. The bound is
    `10 rtol`, plus `(2 + L Δβ) B` with `B` on the saved states.
  - V8: limits of LP0,2 and LP0,3 at three positions, with η from 3.6e-3 to 3.9e-2 and
    `f` about 6e-9. The ratio of the observable to `sqrt(eta) + f` is 0.030, 0.023 and
    0.021, falling as η falls. `f` is found by running the raised guide's projection on
    the reference's own polarisation through the backend's source.
  - V9: moving the middle limit up one knot gap changes the observable by 2.5e-3
    (reported, not gated), most of it the larger η.
  - V12: an absent bin takes the slowest bucket, and the full channels' buckets are
    unchanged.
  - V19: the rate equals `collar_rate` of the same window to 1e-15. It is the cap at
    the limit, zero outside the window and zero for δ = 0. Through the route, it reaches
    only the collared channel's `D`, as `-rate/2`.
  - V20: limits that are not nested (LP0,2 above LP0,3) keep the absent bins exactly
    zero over a run.
  - The native refusal of unequal rows, and the refusal of a row with no bin.
  - The affected modules on an Intel Xeon Gold 6240 (`pytest -n 8`):
    - translation, the general-route and driver backend modules, driver, modes,
      boundaries, linear, processing, coupling and recipe: 7 509 passed, then the nine
      the leaf broke, fixed;
    - solprop-native's suite: 706 passed. The one remaining failure,
      `test_public_surface_is_exact`, compares the installed extension's version with
      the checkout's, which a local rebuild settles.
- **Review:** a fresh-context review of the phase's diff found no error of physics and
  confirmed V1 bit for bit against the phase's base. Its findings, each checked
  against the code:
  - The noise floor was not cut to the bands, so an absent bin held noise. Fixed
    (4a616717); the masked draw is phase 4's.
  - V6's first form did not test the mask (above). Replaced.
  - An empty row of the mask passed the checks. Now refused.
  - The native refusal did not say how to get a guide it runs. It now names
    `cutoff="refuse"` and no limits.
  - Latent, not fixed: a channel collar built by `walls.py` is dropped on the coupled
    and moving routes, which do not yet take a per-channel rate. A moving guide cannot
    be partial, because its paths call the strict `solve` (§5), and the collar is off
    by default. A collared guide with a declared channel basis on the coupled route is
    the case left; phase 6 records it as an issue.
  - The two native test fixes for phase 1's payload change belong in a commit of their
    own; they are in 464a3001.
- **Sources checked:** none; the phase adds no physical constants.
- **Limitations:**
  - The Q1 measurement is on a 3-channel, 257-bin fixture with 17 knots. There, one bin
    is 1.6e13 rad/s, so a collar under δ ≈ 0.01 covers at most one bin.
  - The drain at a hard edge grows with the light at the limit. The guide gives no
    warning of it yet; phase 4's edge report will.
- **Open questions:** none new. Q4 is phase 4's.
- **Cost:** cc895a0c..464a3001, raw lines:

  | part | added | removed |
  |---|---|---|
  | `src` | 561 | 74 |
  | `tests` | 630 | 41 |
  | `docs` | 22 | 3 |
  | `native/src` | 10 | 0 |
- **Handoff:**
  - Phase 4 masks the noise draw by `channel_band`, after it is made. It solves
    launches on the present block at each bin, and adds the edge statistic, which
    should report the drain measured above.
  - Phase 5 reads `route.channel_mask` in every native march at the sites numpy_ref's
    `band_mask` covers, and removes the refusal in `native/src/solprop_native/backend.py`.

### Phase 4 — Driver

- **Scope:** phase 4 of §11, 2026-12-08. Implemented by Claude Opus 5.5 for John
  Travers on `feature/sep-0055-per-channel-frequency-support`, commit 6e56bd42 and the
  review's fixes after it (in the commit that adds this report).
- **Delivered:**
  - Launches (§4.3). A named-channel launch is cut to each channel's band in
    `src/solprop/driver/routes/general.py` (`_within_supports`). The run warns with the
    fraction removed per channel (`ChannelSupportWarning`). A channel whose launch
    keeps less than 1e-3 of its energy inside its band is refused (`_LEAST_KEPT`). An input given whole is refused where it holds
    light in an absent bin: `with_input` in `src/solprop/driver/inputs.py`, and a
    problem's initial field in `src/solprop/translate/problem.py`, through
    `GeneralRoute.absent_energy`. Only active bins below a limit count as absent; the
    inactive bins are every route's to mask.
  - Coupling. `InputPort.channel_mask` and `present(k)` (`src/solprop/coupling/port.py`)
    are filled from the route when its rows differ (`src/solprop/translate/coupling.py`).
    The flux recovery, the coordinate solve, the closure and the angular target
    (`src/solprop/coupling/coupler.py`) solve on the block present at each bin.
    `_probe_bins` adds the bin on each side of every limit.
  - Noise. `_general_noise` draws on the whole band, as for a guide with full
    supports, and then cuts the draw to each channel's band. The run stores the cut
    draw. A realisation given through `with_input` is cut in the same way, and
    problem validation refuses a noise floor with light in an absent bin. A guide
    with full supports takes the unchanged path (V1).
  - The edge report (§4.4):
    - the `edge_energy` statistic (`src/solprop/stats/definitions.py`): each channel's
      energy in its edge band, in J, from `fourier.energy_omega` of the cut field;
    - `StatsSpec.edge_bands`, `edge_labels` and `edge_threshold`, checked on
      construction, recorded in the recipe metadata, and treated by the problem as a
      leaf that may be infinite (`(inf, inf)` is an empty band);
    - `solprop.modes.guide.edge_bands`, from each channel's limit and at least one bin
      wide;
    - the general route adds `edge_energy` and `physical_energy` to the spec of a run on
      a partial guide, with the guide's bands and labels; the caller's
      `edge_threshold` is kept, and its default is `EDGE_WARNING_FRACTION`;
    - `ChannelEdgeWarning` (`src/solprop/driver/session_loop.py`), at most once per
      channel and run, at the first saved plane whose edge band holds more than the
      threshold.
  - Identity. The supports, limits, `cutoff` and `cutoff_collar` were already in the
    guide identity (phase 2). Phase 4 tests the refusals: a resume across a change of
    supports, and a processing rebuild against a stored identity without them. As the
    maintainer decided, there is no compatibility path for older files.
  - Pages: `docs/guide/waveguides/graded-index.md` (launches, noise and the edge
    report), `docs/guide/media/noise.md`, `docs/guide/results/statistics.md` and
    `statistics-catalogue.md`, and the `StatsSpec` row of `docs/dev/kernel-contract.md`.
    Changelog fragment `sep55-channel-launch.added.md`.
  - Tests: `tests/driver/test_channel_launch.py` (new, 12 tests), the edge checks and the
    statistic in `tests/test_stats.py`, and the accessor count in
    `tests/output/test_modal_resume.py`.
- **Deviations from the proposal:**
  - V11's first comparison (bins where all channels are present, against the same
    guide without raised limits) agrees to 1.8e-7 of the largest amplitude, not to
    rounding. A raised channel takes its own cubic from its limit (phase 2), so its
    fields above the limit equal the full guide's to the held-out profile budget, not
    to rounding. The coupler's solve carries that difference into every channel's
    amplitude. The test holds it to 1e-6. The second comparison (two channels present,
    against the provider declared with two) and V20's launch are to 1e-10 of the scale.
  - Recovering a plane in the same basis (`same_basis`) into a port with absent
    channels refuses light below a limit as outside the port's span, where §4.3 as
    accepted dropped and reported it. The maintainer kept the refusal, since
    `same_basis` approximates nothing, and §4.3 now says so. A declared change of
    basis is not cut either, and `with_input` then refuses the plane. Both are
    documented on the graded-index page.
  - The edge band is half-open, `[omega_m, omega_m (1 + epsilon))`, and at least one
    bin wide; §4.4 writes a closed interval and no floor. The half-open band makes
    adjacent bands disjoint. The floor keeps a coarse grid from emptying a band.
  - The edge statistic is a coordinate energy per channel, compared with the scalar
    `physical_energy`. §4.4 asks for a fraction per channel, and the general basis has
    no per-channel physical energy. Coordinate energy in one channel's band is the
    nearest quantity, and on a basis close to orthonormal near the limit it is the same
    to the Gram defect there (`ChannelLimit`).
- **Decisions:**
  - **Q4: ε = 0.02 and the warning at 1e-3** (`EDGE_BAND_WIDTH`,
    `EDGE_WARNING_FRACTION`). The fixture was the graded-index guide with three
    channels, LP0,2 and LP0,3 raised together, on a 400 fs window, Kerr off, temporal
    absorber on, run over 1 mm. The limits were six knots between 0.81 and 1.02 of
    the carrier, and the Gaussian spectra had relative widths 0.02, 0.04 and 0.08:
    18 runs. Each run compared the largest edge fraction at the end with the raised
    channels' departure from the same guide with full supports (V8's observable):

    | ε | log-log correlation |
    |---|---|
    | 0.005 | 0.40 (under one bin: most bands hold none) |
    | 0.01 | 0.995 (about one bin of this grid) |
    | 0.02 | 0.98 |
    | 0.05 | 0.94 (reaches into light that is carried faithfully) |

    At ε = 0.02, a threshold of 1e-3 divides the runs cleanly: every run above it
    departed by at least 8.4e-3, and every run below it by at most 1.3e-3. ε = 0.01
    tracks slightly better here, but on this grid it is one bin, so it measures the
    grid. ε = 0.02 is a property of the light near the limit, and the floor of one bin
    keeps a coarse grid from emptying the band.
  - A launch that keeps less than 1e-3 of its energy above the limit is refused
    (§4.3 and §5 refuse a launch with nothing above it). Without a floor, a pulse
    centred below the limit keeps its far tail, about 2e-6 in the review's case, and
    the run goes ahead carrying nothing of what was asked for. The floor, 1e-3, is the
    same value as the edge warning's threshold.
  - The edge band does not follow the channel collar. This is §4.4 as written, and
    the collar is off by default (Q1).
  - A recipe records neither `edge_energy` nor its bands. The driver rebuilds both
    from the guide, so a recipe replays the same run.
- **Verification** (graded-index fixture of `tests/backends/test_channel_mask.py`, on
  an Intel Xeon Gold 6240):
  - V1 (driver): a guide with full supports, built under `"drop"` and under
    `"refuse"`, has byte-identical launch and noise floor, and the same statistics,
    with no `edge_energy`. The review also checked, against the phase's base, that a
    full-support run's final field and a coupled launch are bit for bit unchanged.
    The configuration hash of every run changes, because the empty edge fields of
    `StatsSpec` enter the record. That is allowed with no backward compatibility.
  - V10: for one seed, the cut draw equals the uncut one in present bins and is zero in
    absent ones. The problem carries the cut floor.
  - V11: as under Deviations. The bins where LP0,3 is absent hold exactly zero.
  - V13:
    - A resume across a change of supports is refused.
    - The processing rebuild (`reference_tables`) equals the run's tables: the same
      identity, synthesis and projection.
    - A stored identity without the new sampling fields is refused with `OutputError`,
      which names `sampling.cutoff`.
  - V18:
    - `edge_energy` equals the energy of the field cut to the band, to rounding, both
      through `collect` and in a run's saved plane.
    - A channel with the whole band holds exactly zero.
    - The run warns above the threshold, naming the channel. It does not warn when
      the caller's `edge_threshold` is above the fraction.
    - With two channels lit at their limits over four saved planes, the run warns
      exactly twice, once for each channel.
    - The build warning is phase 2's and is tested there.
  - V20 (launch): with LP0,2 raised and LP0,3 over the whole band, below LP0,2's limit
    the launch equals `F_block^-1 (F a)_block`. That solve is formed in the test from
    the port's own fields, and matches to 1e-10 of the scale.
  - The refusals: a launch entirely below its limit, a launch keeping only its far
    tail, `with_input` with light in an absent bin, and a problem with light there.
  - A named launch is the built launch, unscaled, in present bins.
  - A noise realisation given to `with_input` is cut to the bands.
  - The affected suites (`tests/coupling`, `driver`, `translate`, the general and
    driver backend modules, `modes/test_channel_supports.py`, `processing`, `output`,
    `recipe`, `test_stats.py`): all pass.
- **Review:** a fresh-context review of the phase's diff found no error on the main
  path. It confirmed V1 bit for bit for a run and a coupled launch, and confirmed the
  mask rules, the block solves, `edge_energy` against `physical_energy`, the warning
  across planes and resume, and the recipe round trip. Its findings, each checked
  against the code:
  - A noise realisation given to `with_input` reached absent bins. Fixed: it is cut,
    and validation refuses a noise floor with absent light.
  - The driver overwrote a caller's `edge_threshold`, which the recipe metadata
    advertised, with an inclusive range. Fixed: the caller's value is kept, the range
    is `(0, 1)`, and a recipe records a value other than the default.
  - The "entirely below its limit" refusal tested for exactly zero, and so in
    practice never fired. Fixed with the floor above.
  - `same_basis` recovery into a partial port refuses where §4.3 dropped. The
    maintainer kept the refusal and §4.3 was amended.
  - Tests that would pass with the feature broken: a driver-level V1, a launch that is
    not rescaled, and the warning once per channel. Added. The per-bin block of
    `_flux_recovery` is still not exercised on a partial port, because that path is
    `same_basis`, which refuses.
  - The docs said "at most once per run", but a resumed run warns again. Corrected.
  - The noise floor of a full-support guide was masked too, flipping the signs of
    zeros in inactive bins: no number changed. Fixed: it is masked only when rows
    differ.
- **Sources checked:** none; the phase adds no physical constants.
- **Limitations:**
  - Q4 was measured on one fixture: 257 bins, 17 knots, Kerr off, limits raised
    together. The correlation is what carries over; the threshold may need revisiting
    on the §2 fibre, which phase 6's worked example runs.
  - The warning reads saved planes only. A run that saves few planes sees the edge
    late.
- **Open questions:** none new.
- **Cost:** 4a616717..6e56bd42, raw lines:

  | part | added | removed |
  |---|---|---|
  | `src` | 553 | 34 |
  | `tests` | 396 | 2 |
  | `docs` | 52 | 4 |
  | `native/src` | 0 | 0 |
- **Handoff:** phase 5 reads `route.channel_mask` in every native march, as numpy_ref's
  `band_mask` does. Native does not yet admit `edge_energy` and refuses it by name; the
  general route's refusal of unequal rows runs first. Phase 5 adds the statistic to
  native's general statistics, or keeps the refusal and says so.

### Phase 5 — Native

- **Scope:** phase 5 of §11, 2026-12-08. Implemented by Claude Opus 5.5 for John
  Travers on `feature/sep-0055-per-channel-frequency-support`, commits 06e40d8f and
  4d4babea, and the commit that adds this report.
- **Delivered:**
  - solprop-native lowers `route.channel_mask` (`native/src/solprop_native/_lowering.py`)
    into `General::channel_mask` (`native/include/solprop_native/problem/problem.hpp`).
    `checks.cpp` refuses a mask off the general route, of the wrong length, or with a
    bin outside the active band.
  - The one site: `ColumnMask` (`native/src/general/views.hpp`), built once at setup.
    On the general route it holds one row per column (stride `n_omega`), and a column
    takes the row of its channel. Elsewhere it is the shared active band (stride 0).
    It is in the workspace's mask ledger row.
  - Read per column where numpy_ref reads `band_mask`: the hard mask, the in-stage
    absorber (`finish`, `finish_block`), the low-storage modal fold, the non-separable
    split commit and the Adams exponential accept. The other `active_mask_` reads
    stay on the shared band, because they serve other routes: the plasma field
    assembly, the separable marches and the spatial statistics. `norm_mask` is per
    bin, and the state is already zero in absent bins. `trial_separable.inc` is
    unchanged.
  - The unequal-rows refusal is removed. A channel collar needs no change: it sits in
    each channel's rows of D, which native already holds per column.
  - `edge_energy` joins native's general statistics (`statistics_plan`), so a default
    run on a partial guide is admitted.
  - The `_core` stubs are regenerated: they add `General.channel_mask`, and drop a
    hand-written comment that nothing generates, which is why CI found them stale.
  - Tests: `tests/backends/test_native_channel_mask.py` (new, 26 tests, six of them on
    an accelerator build) and a ctest of malformed masks in
    `native/tests/native/test_general_modal.cpp`.
- **Deviations from the proposal:**
  - V1 on native compares the lowered problem exactly, field by field, and the two
    native runs to the class R ten-step bound, not to the bit as §7 states.
    `docs/dev/testing.md` §3 allows no comparison of repeated runs to the bit. An
    automated review of #967 raised this (#966). Both runs go through the new code, so
    the test does not compare with the code before the phase. By inspection, the
    arithmetic of a full-support run is unchanged: a full guide's rows are the active
    band, and `ColumnMask` changes only an index (`column * stride + index`) and the
    0/1 test.
  - V5 on native reads the Runge–Kutta stages under the in-stage scheme and the Adams
    history under both schemes. For the low-storage registers and the split-step
    stages it checks the final state only. Under the in-stage scheme the low-storage
    march writes the state in place, so a wrong mask in its fold shows in the final
    state.
- **Decisions:** none beyond the site list above.
- **Verification** (graded-index fixture: ten fixed steps of 2e-5 m with light at LP0,4's
  limit, Kerr core and temporal collar on; Intel Xeon Gold 6240):
  - V15: native against numpy_ref, normwise, against the route's ten-step bound of
    7.5e-14:

    | march | in-stage absorber | split-step absorber |
    |---|---|---|
    | Runge–Kutta | 3.6e-16 | 2.5e-15 |
    | low-storage Runge–Kutta | 3.5e-16 | 2.3e-15 |
    | Adams (fixed order) | 1.6e-16 | 2.8e-15 |

    The Kerr core moves the reference by about 1e11 times the bound, so the
    comparison sees the source. With a channel collar, native departs by 2.6e-16 to
    2.5e-15, and the collar moves the reference by 14 to 26 %. For the Adams march
    under the in-stage scheme, the temporal collar is weakened 40-fold: Adams'
    explicit limit for the collar on this grid is 7e-7 m, below the 2e-5 m step.
  - Mutation: with the absorber read reverted to the shared mask, six tests fail,
    with absent bins up to 5.9e10 and parity off by 3.6e-4 to 2.3e-2.
  - V5 and V20: every Runge–Kutta stage, every Adams history row and every final
    state is exactly zero in absent bins, including limits that are not nested.
  - V6: the run that recycles its last stage makes 61 evaluations and a fresh run 70;
    their final states differ by 2.7e-16, inside the class R bound.
  - V1: every field of the lowered problem is equal under `"drop"` and `"refuse"`,
    dtypes included, and the two native runs agree inside the class R bound.
  - `edge_energy` on native equals the reference's to the last bit at the launch and
    at the end.
  - Gates: `poe check-native` (format, lint, the stub check, clang-format, tidy and
    sanitize, all ctests) passes on the Xeon, and the native pytest suite passes but
    for the two known local failures (a stale version string, and an OpenBLAS pool
    test that fails only under the batch wrapper). The pyright step of the lint stage
    needs `npx`, which rests on CI.
  - GPU: a CUDA build on an NVIDIA A40 ran the device lane (`-m gpu`) with no failure:
    317 tests of the package, among them V15 on every march and scheme on the device
    (`test_a_device_build_runs_a_partial_guide_as_numpy_ref_does`), and 31 of
    solprop-native.
- **Review:** a fresh-context review of the diff found no correctness bug. It confirmed:
  - the column mapping: mode-major, with a single polarisation on the general route;
  - every remaining shared-band read;
  - device safety: `ColumnMask` is captured by value;
  - `edge_energy` against the reference: the half-open band, the end-bin weights and the
    packed layout;
  - the setup order, the ledger, and V6's first-same-as-last evaluation counts.

  Its findings, each checked against the code:
  - No test can see the per-column hard mask or the Adams accept. With the in-stage
    absorber masked per column and D, the prefactor and the maps zero in absent bins,
    nothing reaches an absent bin for them to remove, and translation refuses a launch
    with light there. They are defensive, matching the reference's
    `apply_hard_mask`, whose property phase 3's V6 test holds: what reaches the mask is
    already zero. Recorded, not tested.
  - V1's and V5's narrower scope: recorded under Deviations.
  - `checks.cpp` checks the mask's length and that it lies inside the active band. It
    does not check row 0, empty rows or the shape of an interval, which translation
    enforces. A hand-built `_core.Problem` can bypass them, and the kernels are general
    over any mask. A test comment that claimed a case it does not have is corrected.
  - The edge-energy comparison at the launch cannot see a column-mapping error,
    because the fixture puts the same spectrum in every channel. The comparison after
    the run does: there the channels differ by 3.9e-3 of the energy.
- **Sources checked:** none; the phase adds no physical constants.
- **Limitations:** native's V15 is on the 65-bin fixture. The full-size guides run in
  phase 6's worked example.
- **Open questions:** none new.
- **Cost:** 59b2c6aa..4d4babea, raw lines:

  | part | added | removed |
  |---|---|---|
  | `native/src`, `native/include` | 149 | 41 |
  | `native/tests` | 20 | 0 |
  | `tests` | 464 | 9 |
  | `docs` | 3 | 3 |
  | `src` | 0 | 0 |
- **Handoff:** phase 6 runs the §2 fibre with seven channels as the worked example, on
  native (V17), and checks the edge threshold of Q4 on it.

### Phase 6 — Documentation

- **Scope:** phase 6 of §11, 2026-12-08 to 2026-12-09. Implemented by Claude Opus 5.5
  for John Travers on `feature/sep-0055-per-channel-frequency-support`, commits
  c9bf05e4 and d348ab17, and the commits that add the worked example and this report.
- **Delivered:**
  - The manual pages of §8. `general-modal.md` gains "Channels over part of the band":
    the default `cutoff="drop"`, `limits`, `cutoff_collar`, what a channel holds below
    its limit, launches, noise and the edge report; its list of what the route does not
    do is rewritten. `graded-index.md` gains "The limit is not the cut-off" and the
    edge report's label. `modal-tables.md` describes valid samples and the Gram gate
    per channel. `radial-quadrature.md` describes phase 1's folded nodes on the general
    route. `solid-fibres.md` keeps the long-end bound for the step-index providers and
    for `cutoff="refuse"`. `linear-operator.md` says D is zero below a channel's limit.
    `noise.md`, `kernel-contract.md`, the recipe metadata and the first part of
    `resources.md` and `benchmarks.md` were updated in phases 1 to 4.
  - `resources.md` gains the seven-channel run on the long window, and `benchmarks.md`
    and Part II phase 1 the verdict of V16.
  - The worked example, `docs/examples/waveguides/plot_07_graded_index_channel_limits.py`,
    with its output committed: the fibre of §2 with all seven `LP_0m` channels, each
    over its own band (V17, first part).
  - `docs/tutorials/waveguides/plot_06_graded_index.py` read the E field from the
    modal tables, which phase 1 moved to `route.reference()`; it reads the reference
    now, and its output is regenerated.
  - Meta-checks left stale by earlier phases (d348ab17): the stage figure names the
    per-channel `band_mask`; the layering allowances follow the moved imports; the
    display and record fixtures gain `edge_threshold` and `edge_bands`.
- **The worked example** (Intel Xeon Gold 6240, native at 16 threads, 386 s with the
  guide's build): a 3 ps, 500 kW pulse at 1064 nm in a 10 µm beam, over 5 cm, on a 12 ps
  grid of 12 289 bins and 768 nodes, guide on 385 knots.
  - The limits: `LP_0,1` and `LP_0,2` over the whole band (to 4.24 µm), then 3.040,
    2.215, 1.740, 1.426 and 1.208 µm. Every channel holds exactly zero below its limit
    at the exit (V5 at full size). The largest edge fraction is 3.9e-5 (`LP_0,4`),
    below the warning's 1e-3 (Q4). Physical energy 1596.700 nJ in, 1596.687 out.
  - The first GPI pair peaks at 691 nm (152.3 THz) and 2251 nm (148.6 THz). Its Stokes
    sideband lies below the limits of `LP_0,4` to `LP_0,7` and is carried by the first
    three channels.
- **Deviations from the proposal:**
  - **V17 misses its tolerance.** The sidebands sit 23 % further from the pump than the
    123.5 THz measured in [1] and 21 % further than the 125.7 THz of the formula
    ($\beta_2$ = 16.50 fs²/mm, $z_p$ = 0.6106 mm from the guide's spacings), against
    the "few per cent" of §7. The cause is the dispersion the model is given, not the
    support: on the guide's own `LP_0,1`, the mismatch
    $\beta(\omega_0+\Omega)+\beta(\omega_0-\Omega)-2\beta(\omega_0)$ is 0.75 of
    $\beta_2\Omega^2$ at 125.7 THz, never reaches $2\pi/z_p$ on the default silica law,
    and comes closest at its maximum, 8 648 1/m at 149.1 THz against 10 290 1/m, a
    pair at 696 and 2259 nm, where both sidebands peak. With
    Malitson's fit in its place, the same mismatch crosses $2\pi/z_p$ at 148.7 THz.
    The formula's error from the dropped higher orders is therefore about 20 %, not a
    few per cent. Why [1] measured a shift near the formula's is not settled here:
    its core is doped glass and its pulses were far longer at lower power. The example
    says so and plots the mismatch.
  - The example's pulse is 3 ps, not "about a picosecond". At 1 ps the sideband walks
    off the pump in about 6 cm (about 16 ps/m between 691 nm and 1064 nm). At 500 kW
    over 10 cm it grew only to 2e-7 of the photons, and over 20 cm it cascaded into
    continua before a clean pair formed. At 10 ps a pair grows from noise to 1e-2 by
    4.8 cm, on a 40 ps grid too large for the gallery (below).
  - The guide uses 385 knots, not the 193 of the full-support guides. At 193,
    `LP_0,4`'s spline failed the held-out check just above its limit (2.0e-6 against
    1e-6), where its propagation constant bends towards cut-off.
  - The example declares `model_error=0.15`. The vector paraxial closure at the bins
    beside the limits is 1.7e-2 on the 12 ps grid, above the 1.625e-2 that 0.13 admits.
- **The long window** (V17, second part, and the *long* benchmark of §6.2 on seven
  channels): the same fibre with 10 ps at 500 kW over 10 cm on the 40 ps grid (40 961
  bins), native at 16 threads on a shared AMD EPYC 7763 node.
  - Peak RSS 27.7 GB, against about 245 GB estimated before phase 1 for this case.
    The run took 1 h 58 min.
  - The anti-Stokes band grows first, from about 2.4 cm, peaking at 691 nm (152 THz);
    by 6 cm the sidebands cascade, each band holding a few per cent of the energy.
  - Physical energy fell from 5322 nJ to 4832 nJ, most of it after the cascade. The
    edge fractions stay at or below 7.1e-4 (`LP_0,4`), so the loss is not at the
    limits. The likely sink is the absorber above the band's 600 nm top, which the
    second-order anti-Stokes (near 520 nm) reaches; this was not traced further.
  - The comparison with [1] at the experiment's power remains a user's run (§7).
- **Decisions:** the example's parameters, above.
- **Verification:** `poe docs-examples` ran the example and the tutorial, and the
  build passed under `-W -n`. On the Xeon (`pytest -n 8`), `test_channel_mask.py`,
  `test_layers.py`, `test_display.py`, `test_mixture_baseline.py` and `test_seps.py`:
  911 passed. The record-skeleton test failed in that order and passes alone (the
  order dependence filed below). Ruff and codespell on the changed files. The gate,
  slow and coverage lanes, and the docs build, run in PR CI.
- **Review:** a fresh-context review of the phase's diff checked every statement of
  the changed pages and the example against the code: keywords and defaults, the
  refusals, the edge report, absent bins in noise and launches, cross-references, the
  example's APIs, and the physics (recomputing the channel counts, $z_p$, $\beta_2$,
  $\Omega_1$ and the full mismatch with the provider). It found nothing wrong in them.
  Its findings, each checked:
  - The example's gallery output was not yet committed: it is now.
  - The 27.7 GB of `resources.md` had no record: it is the long window's measurement
    below (27 050 484 KiB under GNU time; a shorter probe gave 27 015 968 KiB).
  - `test_channel_mask.py` had also narrowed an `rtol` when stating its `atol`: the
    `rtol` is restored, with a comment.
  - The long sideband lies in the grid's spectral collar, whose window is 0.998 at
    2.25 µm: the example says so. The core is 52 µm, not 50.
  - The SEP 55 links in the manual point to the archive, which this SEP reaches when it
    is `Final` (the last commit).
- **Coverage:** CI's coverage report, first complete on this phase, found about 45
  lines and branches of the branch's code unreached, nearly all refusals. Tests now
  reach each of them, asserting the refusal and its message. Two source changes come
  with them, neither changing behaviour: a check in `ModalGuide.from_provider` that
  `provider_channels` already makes became an assertion, and `evaluate_band`'s range
  check moved below a nested function whose test-lane decorator hid its passing branch
  from coverage. The tests found one bug: `Recipe.modes()` raised for any channel with
  a limit, because the difference stencils of `beta2` and `beta3` reached below the
  support at its first bins. The preview now starts where the lowest stencil point is
  at the limit.
- **Automated review** (Codex, on the pull request once marked ready) found three
  problems, now fixed:
  - `ModalReference.coordinate_dual` inverted the flux Gram over every channel, so
    `channel_amplitudes` and a declared-field launch failed on a partial guide. The
    reference now records which channels are present, and the dual takes the
    identity's row and column for an absent one, as the record's maps do.
  - The preview's first fix started one relative step above the limit, `(1 + h)`,
    where the stencil needs `1 / (1 - h)`.
  - The reconstruction accessors refused a general modal file written by 0.4.0 by its
    identity's entries, an unnamed break of the guarantee that files of the current
    output schema still read. The maintainer chose to keep the break and refuse such a
    file by name, naming solprop 0.4.x, and the release note says so.
- **Sources checked:** the measured 123.5 THz and the fibre's parameters of [1]
  (§2 and the AI review); the silica dispersion from the package's default law and from
  Malitson's fit.
- **Limitations:** one noise seed; Raman left out of the example and the long run.
- **Open questions moved to issues:**
  - #984: the coupled and moving routes drop the per-channel collar. No guide
    from `ModalGuide.from_provider` reaches this (the collar is set only on partial
    channels, and a partial channel beside a basis is refused), so only a hand-built
    `ProviderChannelMode` does.
  - #985: the run-record skeleton hash of `tests/test_display.py` depends on which
    test ran before it on a worker, through the helium species' CoolProp-backed digests.
    Not caused by this SEP.
- **Cost against §6.3's estimate** (800 lines of source, 1100 of tests, 300 of
  documentation, the performance phase not estimated). For the whole SEP, 6a503845 to
  this report, phase 1 included:
  - source (`poe size`): 2 980 lines, of which 1 584 code, most in `modes` (878 code
    lines) and `translate` (305);
  - native: 146 lines net;
  - tests: 2 963 lines net;
  - documentation: about 880 lines net besides this SEP, the example included.

  Split at phase 1's last commit (7b296092), in raw lines net (docstrings included):
  phase 1 is 532 lines of source and 779 of tests; the support (phases 2 to 6) is
  2 440 of source and 2 162 of tests, three times and twice the estimate. The largest
  part, about 1 030 lines, is in `guide.py` and `tables.py`: per-channel splines,
  held-out checks, the limit report and the refusals of §5, each with its message.

## Part III — History

- 2026-12-04: Drafted. The provider counts of §2 and the timings of §6.2 were computed
  and measured the same day with solprop 0.4.0. The DOIs of references 1 to 3 were
  checked against the Crossref registry. References 3 and 4 were not re-read by the
  drafting agent: the formula of §4.2 was re-derived, not transcribed, and the
  statements of §4.2 about refracting and tunnelling leaky modes rest on reference 4 as
  cited by the first review, so they must be checked against the book before
  acceptance. Tracking issue and pull request: opened on the author's word, not yet.
- 2026-12-04: First AI review (Opus 5.5), recorded below, and the revision that answers
  it. The author decided four points raised by it: the per-channel active mask is
  adopted in the contract (R2); the performance phase is held to a ratio target (R9)
  and comes first; and `cutoff="drop"` is the name and the default.
- 2026-12-04: Second AI review (Opus 5.5, clean context), recorded below, and the
  revision that answers it. The drafting agent checked the review's statements about
  the code before acting on them, and recomputed the counts of §2 and the limits of
  §4.3 at 64 elements. It also read reference 4, in a copy whose edition it could not
  confirm against a registry: section 24-19 and the paragraph on
  attenuation that follows equation (24-38), and the passage of chapter 7 on refracting
  rays. They support what §4.2 now says: order zero has no tunnelling region,
  refracting leaky modes are strongly attenuated, and a leaky mode close enough to
  cut-off can have a small attenuation. Those passages treat the step profile. The
  attenuation curves for order zero (figure 24-4(b)) and the transmission of a clad
  parabolic profile were not read, and the half-ray-period length of §4.2 is the
  drafting agent's estimate. Reference 3 is still not re-read. The changes made in
  answer to the second review have not themselves been reviewed.
- 2026-12-04: The author decided Q3. `solve` stays strict; a provider reports a partial
  set through `solve_partial`, declared as the refinement protocol
  `PartialModalProvider`; and `node_rule` certifies the channels bound at its frequency.
  The alternative, a `solve` that always returns a flagged partial set, was set aside
  because an unadapted caller would then receive zero fields where today it receives a
  refusal. The drafting agent also corrected §5, which had placed the provider protocol
  in `modes/protocol.py`; it is `ModalProvider` in `modes/vector.py`.
- 2026-12-04: Tracking issue #966 opened, and the draft's pull request, on the author's
  word.
- 2026-12-07: Corrected the memory of the two-channel run in §6.2. The 51 GB of the
  draft, which both reviews and both responses below quote, was the largest of the
  drafting agent's samples of the process from outside. The run's own resource record
  gives a peak resident set size of 70.0 GB, which is the quantity the target of §6.2
  is defined on. The seven-channel estimate moves from about 180 GB to about 245 GB,
  and a target only just met from about 45 GB to about 60 GB. The run was stopped at
  2.4 cm of its 10 cm, after 392 steps, and gave no sideband.
- 2026-12-07: Corrected §9 after an automated review (Codex) on #967, which the
  drafting agent checked against `_identity_refusal` in `processing/modal.py`. The
  draft said that reading older files is unaffected. That holds for plain reading, and
  not for the functions that rebuild the reference from a guide, which refuse a stored
  identity that lacks an entry of the rebuilt one. The author decided against a
  compatibility path that would read an identity without the new fields as full
  support: nobody has run the route yet, and backward compatibility already costs the
  project too much time. §9 now states the refusal and V13 tests it.
- 2026-12-07: Follow-up issues opened on the author's word: #975 (moving guides) and
  #976 (the step-index provider).
- 2026-12-07: Third AI review (Opus 5.5, clean context), recorded below, of the text
  changed since the second, and the revision that answers it. The drafting agent
  checked each finding against the code before acting on it. It read the run's record
  again (69 996 625 920 bytes, so the 70.0 GB is decimal and T3's suspicion does not
  hold), confirmed the 100 µm guide of the *wide* benchmark by building its node rule
  at the foot of the band, and read the paragraph of reference 4 on the `HE1m` modes
  that T7 cites. The bound of §4.3 and V7 and the floor of V8 are new in this revision
  and are the drafting agent's derivations. The changes made in answer to the third
  review have not themselves been reviewed.
- 2026-12-08: The author read the draft and asked what the likely extensions, to the
  step-index provider and to moving guides of both providers, ask of this design. The
  drafting agent read the moving-guide path (`modes/path.py`,
  `translate/modal_path.py`, the contract's section rows) and the step-index provider,
  and added §6.4, V20, the one site at which each backend reads the mask, and the
  record phase 1 keeps of what each candidate does for the other cases. The author
  decided Q2: a limit snaps to a knot. §2 is brought into line with §5 on degenerate
  blocks. Issue #975 was revised to the model §6.4 describes. None of this has been
  reviewed.
- 2026-12-08: John Travers reviewed the draft and instructed that SEP 55 be Accepted.
  His review raised the one point recorded in the entry above, which §6.4 answers.
  Status Accepted; review status Reviewed. What has had no AI review is accepted as it
  stands: §6.4 and V20, and from the answer to the third review the bound of §4.3 with
  V7(b), the floor of V8 and the `nan` that `tail_bound` returns. The tolerances those
  set are checked when their tests are written, and a deviation goes in the phase
  report. Reference 3 and figure 24-4(b) of reference 4 remain unread, as recorded
  above. Part I is frozen.
- 2026-12-08: Implementation started on `feature/sep-0055-per-channel-frequency-support`.
- 2026-12-08: Phase 1 (performance) reported in Part II, its verdict run still queued;
  Q5 decided as ADR-082. Phase 2 (modes) reported in Part II.
- 2026-12-08: Phase 3 (translation and the reference backend) reported in Part II, with
  Q1 decided by measurement (no channel collar by default). Phase 4 (driver) reported,
  with Q4 decided by measurement (ε = 0.02, warning at 1e-3). The maintainer kept the
  `same_basis` refusal of light below a port's limit, and §4.3 was amended to say so.
  V8's last clause gained the refitted spline in its budget after an automated review
  of #967 (#966). Phase 5 (native) reported, with V15 on the CPU and an NVIDIA A40.
- 2026-12-09: Phase 1's verdict run added: the target met on both benchmarks.
- 2026-12-09: Phase 6 (documentation) reported in Part II, with the worked example;
  V17 misses its tolerance, recorded as a deviation.
- 2026-12-09: Three findings of the automated review on the pull request fixed and
  reported in Part II; a 0.4.0 general modal file is refused by name where its fields
  are reconstructed, as the maintainer decided.
- 2026-12-09: Final; archived.


### AI review — 2026-12-04

Reviewer: Opus 5.5 (AI). I read Part I against SEP 0 §6 and §7 and checked it against the code on `docs/sep-0055-per-channel-frequency-support` (based on `main` at 0f0013f0). Nothing in the draft was edited. To check the §2 table and the grid sizes I reran them with `PYTHONPATH=src`, the provider at 96 elements and the default `fused_silica()` law.

---

**R1. The use case needs about 76 GB of resident memory, and the SEP says nothing about it** (§1, §2, §6.1 "Cost of the support itself", §6.2). Priority: **high**.

*Problem.* The support itself costs no memory, as the draft says. But the run it is meant to make possible does not fit, and §6.2 only looks at time. On this route the record holds the following for every node, every one of three components, every channel and every coarse bin, as complex128:
- the synthesis map S and the projection map Q;
- the dense E and H;
- the coordinate dual, which has 6 components.

`general_memory` counts all of these as resident (`src/solprop/backends/numpy_ref/general_modal.py:555-652`; shapes in `src/solprop/translate/modal_tables.py:620-641`). For 768 nodes, 7 channels and 49 153 bins:
- one 3-component array is 768·3·7·49 153·16 B ≈ 12.7 GB;
- S, Q, E and H come to 4 × 12.7 GB, and the dual to 2 × 12.7 GB, so about **76 GB** before any transient copies;
- `ModalTransformTables.__post_init__` copies each leaf with `frozen_copy`, and the native backend uploads its own copy of S and Q, so the peak is higher still.

That rules out an 80 GB device, so "A GPU" in §6.2 is not a real candidate as things stand. The 2-channel, 24 577-bin case that was timed holds about 11 GB, which is why this did not show up there.

*Recommendation.*
- Add memory to the use-case analysis: the ledger rows at the use-case scale, and a statement of which machine can hold them.
- Have the performance phase rank its candidates by memory as well as time. The exact candidates are also the memory remedies: about 3× from the components that are identically zero, 2× from folding the duplicate angular nodes, and about 1.5× from the inactive coarse bins (R7).
- Say whether the resident E, H and dual must stay resident, or can be rebuilt from the guide, as processing already does.

---

**R2. "No kernel-contract change" is not credible: the shared active mask writes into absent bins, and that content does reach the field** (§6.1 "Backends", §4.5, §9, §12 Q1). Priority: **high**.

*Problem.* Q1 says leaked content "cannot reach the field, because the synthesis map is zero there". That is wrong. The in-stage absorber is a time-domain multiply on each channel's whole spectrum. Today its result is masked with the one shared `active_mask` (`passes/stepping.py:286-369`), so it writes into channel m below ω_m. The next stage's absorber term then reads those bins back into the present bins. The split scheme does the same: `apply_temporal_rate` followed by `apply_hard_mask`, which is again the shared `(n_omega,)` mask (`stepping.py:372-407`).

Content in absent bins is also read by all of the following:
- the stored output and the processing accessors;
- `physical_energy`, `analytic_flux` and `spectral_flux`;
- the controller's `error_norm` over `norm_mask` (`stepping.py:229-283`);
- the boundary monitor's per-channel time-domain energy.

The FSAL identity is exposed too. `absorber_term`'s own docstring records 7.4e-7 before the band mask was applied to it, against 1.8e-16 after (`stepping.py:318-323`). If a later fix zeroes absent bins only in the hard mask, that defect comes back.

The contract today defines `active_mask` as `(n_omega,)` and says "`D` and the prefactor are zero outside it" (`docs/dev/kernel-contract.md:340`). The per-channel prefactor (`translate/assembly.py:849-876`) is already a per-channel source mask, so the absorber term and the hard mask are the only shared-mask consumers left. Gating the decision on "below the run's `atol`" judges a structural defect by a step-size tolerance.

*Recommendation.* Decide Q1 now, in favour of a per-channel active mask, `(n_modes, n_omega)` or derived from `valid`, applied to both the absorber term and the hard mask on both backends. Name the phase that rewrites the frozen tables of `tests/backends/test_driver.py` and adds a release note (SEP 0 §7, "The seam"). The cap in §4.5 then becomes a safeguard, not the mechanism.

---

**R3. Theory §4.1 and §4.3: the projection is misstated, and the conservation claim has no derivation and the wrong metric** (§4.1, §4.3, V5). Priority: **high**.

*Problems.*
1. §4.1 calls Q "the flux dual of S", and §4.3 writes $Q = W_{\mathcal M}^{-1}S_{\mathcal M}^\dagger w$.
   - The code is $Q[m,q,c] = [W^{-1}]_{mn}\,\overline{e_n(q,c)}\,w_q/4$ (`translate/modal_tables.py:502-533`): the factor 1/4 is missing from the draft.
   - The manual says explicitly that the flux (coordinate) dual is *not* the nonlinear projection (`docs/guide/waveguides/modal-projection.md`, "Source projection and amplitude recovery are different operations").
   - $P_m$ in §4.1 is in fact the crop scale $n_t/n_{to}$, identical for every channel, and $-i\omega$ is the separate `source_frequency_factor` (`assembly.py:849-870`).
2. Conservation is "expected", not derived. The derivation is short and should be in the SEP. With $E=S_{\mathcal M}a_{\mathcal M}$ at every bin:
   $$a_{\mathcal M}^\dagger W_{\mathcal M} Q_{\mathcal M} P = \tfrac14\sum_q w_q\,E^*\!\cdot P,$$
   because absent channels have zero amplitude. Hence
   $$\frac{d}{dz}\sum_\omega a^\dagger W_{\mathcal M} a = 2\,\mathrm{Re}\sum_\omega(-i\omega)\,\tfrac14\sum_q w_q\,E^*\!\cdot P,$$
   and the right-hand side vanishes:
   - for the real cubic, because $\int E\,\partial_t(\chi E^3)\,dt=0$ (energy is conserved);
   - for the analytic form, only after dividing by $\omega$ (photon number, which the manual calls "number-conserving").
   The draft never says which quantity is conserved for which `kerr_form`.
3. The invariant uses the *sampled* $W_{\mathcal M}$, which is the matrix Q inverts. The route's `physical_energy` uses the identity metric. The two differ by the Gram defect, which the table admits up to `DEFAULT_GRAM_ATOL` = 1e-4, a value set equal to `MAX_EXTERIOR_TAIL_FRACTION` (`modes/tables.py:64-87`). Today that defect peaks at the foot of the active band, inside the spectral collar, where there is no light. Under this SEP every channel's low end sits *inside the requested band* where light is (LP05–LP07 end between about 1.2 and 1.9 µm in the use case). So "conserved to the same accuracy as today" does not follow, and V5's "the run's `rtol`" has no source.
4. "Galerkin projection onto a fixed subspace": the subspace is fixed in z, but it is a different span at each frequency. It is Galerkin in the pairing $\int E^*\!\cdot P$ weighted by $W^{-1}$. Say so, and say that the identity holds bin by bin only while the absent amplitudes are exactly zero (R2).

*Recommendation.* Fix the formula and the wording. Add the derivation above. State the conserved quantity for each `kerr_form`. Derive V5's tolerance from rtol plus a bound of the form $\max\|W_s-I\|$ × the energy exchanged by channels near their limits.

---

**R4. The use-case numbers are partly inconsistent or untraceable, and the material law limits the band before any cut-off does** (§1, §2, §6.2). Priority: **medium**.

*Problems.*
- I reproduced the §2 table exactly with `fused_silica()`, for both extents (17/10/7/4/3/1 and 17/11/7/4/4/2).
- The worked example and `grin_nonlinear` use Malitson's law (`benchmarks/guides.py:238-266`). Its provider support ends at ω = 5.08e14 rad/s, i.e. 3.71 µm, and a solve at 4.2 µm raises "frequency is outside radial provider support".
- So the use-case grid, whose active band reaches 4.2 µm, is refused for the frame channel LP01 whatever happens to the cut-offs. The default law reaches 4.2 µm but warns that it drops 417 /m of absorption.
- "A 40 ps window … about 49 000 bins": a 40 ps realised window on 600 nm–2.1 µm gives 32 769 coarse bins (trange 32 ps). 49 153 bins needs trange 50 ps, a 65.6 ps window. The draft mixes up trange and the realised window.
- 36 % of the coarse bins lie above 1.1 ω_max, outside the active band. For trange 50 ps that is 31 363 active bins out of 49 153.
- "Standard 50 µm fibre" against a core radius of 26 µm: ref. [1] gives ρ = 26 µm and n_co = 1.470, whereas the default silica law gives n₁ ≈ 1.45 at 1064 nm.

*Recommendation.* Name the material law and its domain. Note that the frame channel's full support needs a law reaching ω_min/2. Give trange, the realised window and n_omega consistently, along with the active-bin count. Use 52 µm, or say "nominal 50 µm".

---

**R5. Several verification checks do not test the feature, or have no stated source for their tolerance** (§7). Priority: **high**.

- **V1.** This is admissible as a class-P "explicitly exact no-op" (`docs/dev/testing.md` §3) only on the same backend and thread count, and only if nothing else changes. If the channel collar is on by default (Q2), a full-support channel whose limit is its lowest knot still gets a collar over [ω_m, ω_m(1+δ)], which lies inside the active band, and V1 fails. State "collar off, or no collar on a channel whose limit is the lowest knot". Also list everything that must take an identical code path: per-bin `dispersion_operator`, the per-channel walk-off mask, the noise multiply, the node rule and the tail certificate.
- **V2.** "ω_m ≥ ω^c_m always" leaves no room for the FE discretisation error in the provider's own cut-off. "The gap shrinks monotonically" cannot be strict when limits snap to knots: the table already shows ties. Make it non-strict at knot resolution, with an FE-error allowance taken from the layer oracle's convergence (`tests/modes/test_graded_index.py:68-85`).
- **V4.** "Today's table" for a partial-support channel does not exist, because today it is refused. Name the reference, for example a guide sampled from the limit upward on the same knots. The tolerance is then rounding only if the spline knots are the same.
- **V5.** See R3.
- **V6.** In the worked example (a = 50 µm, Δ = 0.0095, active band down to 3.6 µm), the 5th and 6th LP0m channels end at about 3.5 and 2.8 µm, inside the spectral collar [1.8, 3.6] µm where there is essentially no light. The check therefore barely exercises a support edge where light lives. Choose added channels whose limits fall in the requested band, or use the 50 µm fibre.
- **Missing checks:**
  - a structural (class P) check that absent bins stay exactly zero over ten steps, with the absorber on, under both schemes (this is R2's regression test);
  - FSAL first-same-as-last identity with partial supports;
  - walk-off buckets at a limit;
  - the coupler on partial blocks (R6);
  - masked noise: the same stream, zero in absent bins;
  - the resume identity, refused across a change of support;
  - processing reconstruction from the guide;
  - a per-channel tail and Gram defect report at each limit.

---

**R6. §6.1 misses consumers of the full-band assumption** (§6.1, §5). Priority: **medium**.

- **Coupler.** `_flux_recovery` calls `np.linalg.solve(flux[k], …)` on every occupied bin. Its comment reads "off the guide's support its stored E/H are explicit zeros, F is singular there" (`coupling/coupler.py:668-760`). With per-channel support, F has zero rows and columns at bins inside the band, so the call raises LinAlgError. `_whitened_extremes` (Cholesky, `:548-568`) also fails. Both must be restricted to the valid block. #198's probe bins (`_probe_bins`, `:2373`) should include each limit.
- **`translate/problem.py:2245`.** The debug summary computes `np.any(np.all(tables.valid, axis=1), axis=0)`, which becomes the intersection of the supports. `translate/validation.py:448` (`_check_general`) uses `np.all(valid, axis=1)` and would refuse every partial run. The draft names that function, but not problem.py.
- **`ProviderChannelMode`** (`modes/guide.py:371-470`): `neff`/`dneff_domega` are a per-channel table that refuses outside its knots. These callers then ask a partial channel for β below its limit:
  - the `zdw` statistic's search window;
  - the recipe preview's `zdw`;
  - the frame;
  - `aeff` at the median `area_knot`.
- **Provider and tracking.** `GradedIndexProvider.node_rule` calls `tail_bound`, which needs every channel bound at that frequency (`_require_bound_channels`). `align_modal_sample` refuses any sample that is not all-valid (`tables.py:219`), as does `DenseModalTable.__post_init__` (`:679`).
- **Driver.**
  - `Simulation.with_input` states and resumed states that carry content in absent bins must be masked or refused.
  - The kept-apart draw of the `modified` noise model must be masked.
  - Say whether `energy=`/`peak_power=` are met before or after a named-channel launch is masked.
  - Say whether the boundary monitor's floor and `noise_floor="subtract"` use the masked draw (`monitor.py:665`, `processing/fields.py:647-676`). They read the stored draw, so this works if the masked draw is what is stored.
- **Missing refusals in §5:**
  - `with_input` content in absent bins;
  - a resume across a change of `cutoff` or of the supports;
  - a scan point whose grid moves a limit.

---

**R7. The performance candidates are partly misdescribed, and important items are missing** (§6.2). Priority: **medium**.

- **Zero components.** It is true that an LP sector fills `e[:,0]` only (`modes/graded_index.py`, LP branch of `solve`), and that numpy_ref transforms all 3 components.
  - The native kernel already supports 1–3 components (`native/src/response/general_modal.cpp:161-165`, with `respond_components<1|2|3>`).
  - What fixes the count at 3 is the record: `MAX_N_COMPONENTS` = 3 is enforced in `ModalTransformTables._validate_arrays` (`modal_tables.py:385-399`). So dropping components *is* a contract change.
  - Native refuses a delayed (Raman) response on fewer than three components (`general_modal.cpp:225-227`). The candidate is therefore incompatible with Raman, which a silica supercontinuum run would declare, unless the kernel changes.
- **Duplicate angular nodes.** True: for l = 0 the default `n_theta` = 2 rule (`graded_index.py:801-809`) gives two nodes at θ and θ+π with equal weights and identical values. Folding them is exact.
- **The radial rule.**
  - "Two Gauss points in every finite element" is not right as stated: the default is `n_r` = 4 (`graded_index.py:798`). The example and the benchmark choose 2.
  - The panels do coincide with the solve's elements.
  - The P1 profiles have kinks at the element edges. A rule not split there loses its exactness for the quartic integrand, so "several times fewer nodes" faces a specific obstacle the draft should name.
- **Real-signal transforms.** Native already uses a complex-to-real inverse and a real-to-complex forward transform for the real cubic (`general_modal.cpp:363-385`). numpy_ref uses a complex `ifft` (`general_modal.py:734`). Say which backend each candidate targets.
- **Missing items:**
  - The Raman pass: the six pair histories convolved on the doubled axis per node. Say whether the timings had Raman on.
  - The inactive coarse bins: 36 % zero map columns that are still contracted (`general_modal.cpp` synthesis loops over all `n_omega`).
  - Translation build cost: `modal_transform_tables` loops in Python over every active bin, doing a spline evaluation, the dual and an `inv` (`modal_tables.py:650-673`), for about 31k bins.
  - Memory (R1).
- **The step.** "The step is held at a tenth of the self-imaging period" is a declared `dz_max` (`benchmarks/guides.py`, `dz_max=period / 10`), not a necessity; say so.
- **Extrapolation.** The per-metre column extrapolates a short window, and `AGENTS.md` says to "report the window, never extrapolate it". Label it as an estimate and keep V10 to window comparisons, as it already is.

---

**R8. §4.2: the leaky-mode statements are unsupported or moot, and the SEP drops the diagnostic the manual sketched** (§4.2, §4.3, §5). Priority: **medium**.

- **"Radiates into the cladding within a few wavelengths."** This is asserted without support. A refracting (no-barrier) leaky ray leaves the core within about half a ray period, about 0.3 mm here, which is hundreds of wavelengths. Snyder and Love ch. 24 ("Leaky modes": tunnelling against refracting leaky modes) is the place to cite; I found it in the group library, identity unverified.
- **The l ≥ 1 discussion is moot for this provider.** `GradedIndexProvider` carries one family and one azimuthal order per guide, and there is no composite provider. Channels with l ≥ 1 cannot share a guide with LP0m. Say this, and narrow the manual sentence to match.
- **The cut-off–to–limit gap.** Between ω^c_m and ω_m the mode is *bound* but dropped. The model is lossless where the fibre is not, and silent where the fibre would carry light. The manual's fallback included "the run warning by name when energy reaches its edge" (`general-modal.md:483-489`); the SEP silently drops that.
- **Recommendation.** Add a per-channel edge-occupancy statistic or warning: the energy in [ω_m, ω_m(1+δ)]. Fold Q4 into it.

---

**R9. Open questions and phases do not meet SEP 0's acceptance criteria** (§11, §12). Priority: **medium**.

- **Q5** is marked "before acceptance". It has to be resolved, not left open.
- **Q1** changes the contract and phase 4 (R2), so it must be settled now.
- **Q7** decides what qualifies phase 5, so it must be settled now.
- **Q6** names no phase. Move it to issues: it is out of scope.
- **Phase 5** has no target and no end criterion, so it cannot be independently qualified. It also "needs none of phases 1 to 4". Make it a separate SEP or issue, or give it a stated target and qualification.
- **Phase 2** verifies V5, which depends on R2 and R3.
- **Part III** says "Tracking issue: to be opened" (SEP 0 §6, Drafting step 5).

---

**R10. Nestedness is unexplained, and redundant by construction** (§4.2, §5, §6.1). Priority: **low**.

- "The first failure ends the valid block" makes supports nested at every knot automatically: channels are ordered by eigenvalue, and a cut-off is the k-th eigenvalue crossing $k^2 n_{\rm ext}^2$.
- The refusal "supports that are not nested within one sector" can therefore never fire. Only the interval refusal can.
- TE and TM are separate providers, and each guide is one sector.
- For a custom radial law the tail fraction need not increase with channel order, so the rule can drop a certifiable channel. Say so.
- Explain what nestedness is needed for at all. The model of §4.3 does not need it.

---

**R11. The placeholder operator is under-specified** (§4.5). Priority: **low**.

- Name the cap. `EVANESCENT_RATE` (200 /m, `spatial.py:121`) is a free-space constant. The route already has the spectral cap α·ℓ ≤ 60 and the length-derived `LossPolicy` limit (`linear.py:575-577`).
- In the interaction picture the right-hand side is back-propagated by exp(+αh/2), so the cap must be no larger than the spectral one (`docs/guide/numerics/boundaries.md:242-248`).
- State that `walk_off_buckets` treats absent bins as unreadable. Its `active` argument is `(n_omega,)` today (`translate/linop.py:2448-2584`).

---

**R12. Form** (§7, Part III). Priority: **low**.

- A blank line separates row V10 from the V-table, so it renders as a headerless table.
- References: ref. [1] checks out against the library — ρ = 26 µm, Δ = 8.8e-3, ξ = 0.615 mm, 125 THz predicted, 123.5 THz measured, κ'' = 16.55e-27 s²/m. Ref. [3] is not in the library, but the §4.2 formula re-derives correctly. Ref. [4]'s chapter is ch. 24.
- Naming the hardware ("Apple M5 Max") is consistent with the manual's practice.

---

**Statements checked and found correct**
- `Grid.active_mask` is ω_min/2 < ω < `omega_max_window` (`grid.py:1359-1369`), and the manual quotation from `docs/guide/setup/grids.md`.
- "A guide must be solved over at least twice the band a run declares" (`general-modal.md:216`); `_check_active_band` (`translate/general.py:1848`) and `_check_general` (`translate/validation.py:391`, mask at 448).
- Both manual quotations under "not implemented" (`general-modal.md:483-489`).
- `MAX_EXTERIOR_TAIL_FRACTION` = 1e-4; providers refuse rather than mask.
- The `ModalSample.valid` docstring quotation (`modes/vector.py:243-246`).
- `ModalTransformTables.valid` has shape `(n_z, n_modes, n_omega_fine)` and is broadcast from one mask (`modal_tables.py:702`).
- The general route has per-channel operator and prefactor rows (`assembly.py:849-876`).
- `DenseModalTable` uses one `CubicSpline` per field component, fitted over all knots and channels jointly (`tables.py:695-713`).
- Noise: "nonpropagating, inactive and zero-frequency bins are not power ports and carry no photon; the random stream is still drawn over every bin" (`docs/guide/media/noise.md:255-257`).
- The §4.2 mode formula and the estimate m < (V+2)/4, re-derived; V = 29.5 at 1064 nm.
- The GPI sideband at 125 THz from ξ and β₂; sidebands near 737 and 1913 nm.
- The §2 table, reproduced exactly with `fused_silica()`.
- About 15 % absent pairs, consistent with the cut-off estimate over the active band.
- `grin_nonlinear`: 4 channels, 412 nodes, 1537 bins (`benchmarks/registry.py:336`, `benchmarks/guides.py:222-307`).
- LP fills one Cartesian component; the l = 0 two-node angular rule gives identical values.
- The timing-table arithmetic: per step = 6 × per evaluation; per metre = 16 300 steps.
- Issues #215, #209, #198, #213, #196 are open with the stated titles. ADR-066 sets resume on an exact configuration hash. The interface signature `on_grid(grid, provider, *, knots, n_r)` matches.
- The double-clad alternative (contrast ≈ 0.019 at NA 0.2) and the collar-foot alternative (3 channels at 2.33 µm).

**Could not check**
- The measured times, and the 6/12/18-thread scaling.
- The 198 steps of `grin_nonlinear`.
- Whether `Multistep` holds its accuracy at z_p/10.
- Gloge and Marcatili's page details: not in the library.
- The 1213 GB/s-style bandwidth attribution (not asserted in the draft) and the cause of the superlinear growth with bin count.
- GPU behaviour.

**Overall assessment.** Part I is not ready to accept. The idea is sound: a frequency-dependent truncation of the modal basis is a coherent model, and Option A fits the existing objects. The §2 numbers, the parabolic-fibre estimate and most of the descriptions of the code hold up. Four points block acceptance:
- **R2:** the shared active mask makes absent bins non-zero through the temporal absorber, so the per-channel mask and the contract change it needs must be decided now, not after a measurement.
- **R3:** the projection formula is wrong as written, and the conservation claim needs a derivation that names the conserved quantity per `kerr_form` and its metric, with a tolerance that accounts for Gram defects up to 1e-4 now sitting in the lit band.
- **R1:** the use case needs about 76 GB of resident maps and reference, so its feasibility must be stated.
- **R5:** V1, V4, V5 and V6 need sound references and tolerances, plus a structural check that absent bins stay zero.

R6 (the coupler's singular solves and the other missed consumers) and R9 (Q1, Q5 and Q7 settled; phase 5 qualified or split off) should also be resolved before acceptance.

### Response to review — 2026-12-04

- **R1 (memory).** Taken. §6.2 now gives the resident ledger at the scale of the use
  case, the 51 GB measured for two channels, and the estimate for seven; the candidates
  are ranked by memory as well as time; the target includes memory; and whether E, H
  and the dual must stay resident is Q4. The reviewer's 76 GB was for 49 153 bins; the
  grid of the run has 40 961 (see R4), which gives 63 GB.
- **R2 (the shared mask).** Taken, by the author's decision. §4.3, §4.5, §6.1 and §9
  adopt a per-channel active mask on both backends, applied to the absorber term and
  the hard mask, and name the phases that change the contract and the frozen tables.
  The capped rate of the first draft is gone (§4.5) and recorded under §10.
- **R3 (theory).** Taken. §4.1 states $Q$ with its factor one quarter and the Gram
  inverse, distinguishes it from the coordinate dual, and says what the prefactor row
  holds. §4.3 gives the derivation, names the conserved quantity for each `kerr_form`
  and for a delayed response, says in which pairing the projection is Galerkin, and
  treats the metric: the conserved quantity is in the sampled Gram, the reported energy
  differs by the defect, and the defect now sits in the lit band. V7 takes its
  tolerance from that. The guide reports the defect and tail at each limit (V14).
- **R4 (use-case numbers).** Taken. §2 names the material law and its domain and says
  why the frame channel needs it; §6.2 gives the declared window, the realised window,
  the coarse and active bin counts and the fine axis of the grid that was run (40 ps,
  54.7 ps, 40 961, 26 137, 163 840). The first draft's "about 49 000" was wrong. The
  fibre is called nominally 50 µm, with its 26 µm radius. The axis index is the silica
  law's, and is stated.
- **R5 (verification).** Taken. V1 states its conditions. V2 is non-strict with the
  oracle's error. V4 has a reference that exists. V5 of the first draft is V7. The
  first draft's V6 is replaced by V8, which uses the new `limits` keyword to put limits
  in the lit band against an exact reference. The missing checks are V5, V6 and V10 to
  V14.
- **R6 (consumers).** Taken. §6.1 names the coupler's two solves and its probe bins,
  the debug summary of `translate/problem.py`, the callers of `ProviderChannelMode`,
  `node_rule` and `tail_bound`, tracking, the table's construction check, both noise
  models and the stored draw, and `with_input`. §5 adds the three refusals; a scan
  whose points move a limit is allowed and recorded, and §5 says so.
- **R7 (performance candidates).** Taken. §6.2 says what fixes the component count,
  that the change is to the record and the contract, and that the Raman pass must be
  extended; corrects the description of the radial rule and names the obstacle to a
  coarser one; adds the inactive bins, the build of the record, the Raman pass and
  memory; says that `dz_max` is a choice; and separates measurements from estimates.
  A profile taken after the review is added. The per-metre figures are kept as one
  labelled estimate, because the feasibility of the use case is the reason for the
  phase; every comparison in the phase is on windows.
- **R8 (leaky modes and the edge).** Taken. §4.2 describes the order-zero field below
  cut-off as a refracting leaky field with its length scale, cites reference 4, and
  narrows the statement about $l \ge 1$ to a guide of that order. The gap between
  cut-off and limit has its own paragraph, and §4.4 and §5 add the edge statistic and
  warning the manual's sketch asked for; the first draft's Q4 is folded into it. The
  statements about leaky modes still need checking against the book (first entry of
  this history).
- **R9 (questions and phases).** Taken. The first draft's Q1, Q5 and Q7 are decided
  (the mask, the names and default, the target). Q6 is out of scope and goes to issues
  (§3). The performance phase has a target and an end, and is first by the author's
  decision; §10 records why it is not a separate proposal. The tracking issue and the
  pull request wait for the author.
- **R10 (nestedness).** Taken. §4.2 explains that nesting follows from the rule and
  that the model does not need it, with the caveat for a custom law; the refusal that
  could never fire is removed from §5.
- **R11 (placeholder operator).** Superseded by R2: absent bins are zero and carry no
  rate (§4.5). The channel collar names its cap (§4.4), and §6.1 says how
  `walk_off_buckets` treats absent bins.
- **R12 (form).** Taken. The verification table is one table; reference 4 names its
  chapter.

### AI review — 2026-12-04 (second)

Reviewer: Opus 5.5 (AI). I read Part I and Part III against SEP 0, the template and `AGENTS.md`, and checked every claim I could against the code on this branch (based on `main` at 0f0013f0). I edited nothing. I ran short checks with `PYTHONPATH=src`: the grid of §6.2; a bisection of the support limits at `extent=3.0` with 96 elements; quadrature node counts for 64 and 96 elements; the record arrays that `_snapshot_reference` builds for a small two-channel guide of the §2 fibre; and the material walk-off. No propagation was run.

**Overall assessment.** Not ready to accept. The model, the per-channel mask and most of the theory now hold up. Five things block acceptance:
- **Phase 1 target (S1).** The target cannot be measured, because its baseline does not fit in memory.
- **Memory ledger (S2, S3).** The ledger in §6.2 miscounts the record and is inconsistent with the mesh of §2.
- **V2 reference (S4).** The reference that V2 names does not exist.
- **Missed consumers and interface (S5, S6).** The coupler functions that the incident launch actually uses are not named. The provider–guide interface for `"drop"` is not specified.
- **Phases 3 to 5 (S7).** How the contract change reaches the native build between phases 3 and 5 is not said.

S8 to S10 (the tolerances of V7 and V8, and the edge band) should also be fixed before acceptance.

**S1 (high): The phase-1 target has no baseline that can be run.** §6.2 sets the target at four times less time per step and resident memory "than at the start of the phase", on a seven-channel cost-equivalent guide with 768 nodes and 40 961 bins. The same section estimates that this run needs about 180 GB and "fits no workstation and no single 80 GB device". So the start-of-phase measurement that the ratio is taken against cannot be made on the measured machine, or on any other named one. "Resident memory" is also not defined. It could mean the peak RSS including the 167 s build (the 51 GB is that kind of figure) or the steady-state ledger. Recommendation:
- Define the benchmark at a size that runs today, for example the two-channel use case that was measured, or the seven-channel guide on fewer bins, and take the ratio there.
- Define "resident memory" as one named quantity.
- State, as a consequence of the target, the absolute memory the seven-channel use case will need after it.

**S2 (high): The memory ledger counts 6 arrays where the record holds 14; the missing exact candidates follow from this.** The snapshot record is tabulated at two positions, `z=[0.0, z_end]` (`src/solprop/translate/general.py:901`). E, H and the dual are allocated per position (`src/solprop/translate/modal_tables.py:620`) and the first row is copied into the second (`:653`). `GradedIndexProvider.solve` also returns reciprocal partners, `e.conj()`, `-h.conj()` and `-4*metric` (`src/solprop/modes/graded_index.py:967-969`), so the backward E and H are stored as well.

For a two-channel, 192-node guide I measured these shapes:
- `synthesis` and `projection`: one interval each;
- `electric`, `magnetic`, `backward_electric`, `backward_magnetic`: each `(2, n_nodes, 3, 2, n_omega)`;
- `coordinate_dual`: `(2, 2, n_nodes, 6, n_omega)`.

In units of `16 × nodes × 3 × channels × n_omega` bytes that is 2 (S, Q) + 2 × (E, H, backward E, backward H) + 2 × 2 (dual) = 14 units. `general_memory` counts all of them (`src/solprop/backends/numpy_ref/general_modal.py:603-609`). The consequences:
- **Two channels.** The ledger is 14 × 3.02 GB ≈ 42 GB, not 18 GB. The 51 GB measured is about 1.2 times that, not 2.8 times. It matches the ledger plus a native copy of S and Q, if native holds one as the first review says.
- **Seven channels.** The ledger is about 148 GB, not 63 GB. The "of the order of 180 GB" survives only because the wrong ledger and the wrong multiplier cancel.
- **What must stay resident.** It is 12 of the 14 units, not "four of the six arrays".
- **Missing candidates.** Two exact candidates that need no study are missing: the duplicated snapshot row (6 units) and the backward partners of a reciprocal provider, which are conjugates of E and H (4 units).

Recommendation: rewrite the ledger paragraph from `general_memory` and add the two candidates.

**S3 (medium): The mesh of §6.2 is not the mesh of §2.** At `extent=3.0` and `n_r=2`, 768 nodes is 64 elements; 96 elements gives 1152 nodes. I measured 64 → 768 and 96 → 1152, and `grin_nonlinear`'s 412 nodes is 64 elements at `extent=1.6`. §2 counts channels with 96 elements. If the use case needs 96 elements, every time and memory figure in §6.2 grows by 1.5×. Recommendation: state the element count used in §6.2 and check that the channel counts and limits of §2 hold at that count.

**S4 (high): The reference that V2 names does not exist.** The "independent layer oracle of the modal-design tests" (`tests/oracles/modal_design/graded_index.py`) does not provide what V2 needs:
- Its docstring scopes it to the TE0/TM0 sectors and calls LP spacing "a separate weak-guidance witness".
- `layer_frame` (`:81-118`) uses order-1 Bessel functions (J1, Y1, K1), not the J0 and K0 of LP0m.
- Its `Grin` has a fixed index, not a dispersive one.
- It finds β at one wavelength (`layer_root`) and has no cut-off routine.

Recommendation: make the oracle an explicit phase-2 deliverable. It needs an order-l LP layer residual (J_l and Y_l inside, K_l outside) and a cut-off root at β = k n₂, compared with the provider on a non-dispersive material. Alternatively, name another reference that exists.

**S5 (medium): The coupler functions named are not the ones the incident launch uses.** `_flux_recovery` is the plane-to-port recovery inside `_same_basis` (`src/solprop/coupling/coupler.py:571-609`). The incident `vector_paraxial` launch, which the use case and the worked example use, runs `_vector_paraxial`. That path has these full-block solves:
- `_vector_coordinates` (`:2006`): `np.linalg.solve(flux[k], …)` at `:2046` and `:2055`, and `_whitened_extremes(flux[k], native_q)` at `:2058-2059`;
- `_closure_item` (`:2391`): a whitened eigenproblem against the Gram of the closed fields (`:2420`), which is singular when absent channels have zero fields;
- `_target_angular_vector` (`:2432`, `:2475`).

`_probe_bins` also truncates to `max(_TARGET_BINS, 3)` = 5 bins (`:92`, `:2373-2388`). "One on each side of every limit" (10 bins for five partial channels) therefore needs that cap changed.

Recommendation: name these functions. In V11, exercise `vector_paraxial` and use an independent reference at the partial bins: the same provider declared with `count` equal to the present block.

**S6 (medium): The interface between guide and provider for `"drop"` is not specified, and the standard recipe still refuses.** The `cutoff` keyword sits on `ModalGuide`, but `GradedIndexProvider.solve(omega, z, *, nodes)` has no way to receive it (`graded_index.py:839`). The refusal is raised in `_require_bound_channels` (`:662-683`), which `tail_bound` and `node_rule` (`:745-837`) call. The usual pattern builds the rule first, as in `nodes = provider.node_rule(low, n_r=2)` (`benchmarks/guides.py`) and in `on_grid`, "the provider's own rule at the lowest" knot. So under the default `"drop"` the user's own call to `node_rule` refuses before the guide can drop anything. Recommendation: say which of two designs is meant.
- If the provider always returns partial sets, its public behaviour changes for direct callers, and §9 should say so.
- If the provider protocol gains a keyword, `src/solprop/modes/protocol.py` changes, and every other provider must refuse `"drop"` by name.

Either way, say how the rule's single `tail_power_bound_omega` becomes one certificate per channel. The §5 sentence "the node rule is built from the channels present at the lowest knot" means little: the mesh does not depend on the channels, only the certificate does.

**S7 (medium): How the contract change reaches native between phases 3 and 5 is not said, and "two places" undercounts the native sites.** `grids.active_mask` is shared by every route, and `norm_mask` defaults to it (`docs/dev/kernel-contract.md:340,345`). Native lowers it as a vector (`native/src/solprop_native/_lowering.py:405`) and requires length `n_omega` (`native/src/general/checks.cpp:95`). Reshaping it to `(n_modes, n_omega)` in phase 3 would therefore break every general run on native until phase 5. SEP 0 requires a backend to refuse by name until it implements a feature. Native also reads `active_mask_` in more than two places: `trial_low_storage.inc`, `trial_split_step.inc`, `trial_adams.inc`, `trial_finish.inc` and `trial_separable.inc` under `native/src/general/`. Recommendation:
- Add a per-channel leaf on the general route, and keep `grids.active_mask` as the band mask.
- Have native refuse a problem whose channel rows differ until phase 5.
- Run V5 and V6 for each march: `RungeKutta`, low-storage and `Multistep`, which is a phase-1 candidate.

**S8 (medium): V7 contradicts §4.3, and the metric bound looks only at knots.** §4.3 says that with W ≠ I the linear part makes $a^\dagger W a$ beat at the size of the defect. V7 nevertheless holds N to "the integration error". With W ≠ I neither N nor the reported energy is exactly conserved by the full flow. Recommendation: either measure N with the linear flow removed, which is what the identity actually states, or give N the same defect term as the reported energy. Two further points:
- **Interpolated defect.** The bound uses $\lVert W(\omega_m)-I\rVert$ at the limit knot. The route measures the interpolated departure over the band and only warns on it (`active_departure`, `src/solprop/translate/general.py:836`). Use the largest interpolated defect over each channel's first knot gap.
- **Wording.** "The identity holds bin by bin" should be narrowed. The algebraic step holds per bin; the conservation needs the sum over bins.

**S9 (medium): V8 has no observable and no derived tolerance.** "The energy those channels hold below the raised limits" is a tolerance with no quantity named to compare against it, and V9 refers to "V8's observable", which is not defined. The difference between the two runs is first order in the dropped amplitude, multiplied by the nonlinear coupling over the window. It is not bounded by the dropped energy itself. Recommendation: name the observable, for example the relative 2-norm of the state in the present bins after ten steps, and derive its bound.

**S10 (medium): `cutoff_collar` also sets the edge band, so `0` switches the warning off.** §5 makes `cutoff_collar` the width δ of both the collar and the edge band of §4.4. Setting it to `0` for "no collar" makes the band $[\omega_m,\omega_m]$ empty, so the statistic is zero and the warning can never fire. Recommendations:
- Give the edge band its own keyword or a fixed default.
- Add V checks for the edge statistic and warning (against a direct sum, and firing above the threshold) and for the channel collar (its rate, its cap, and its presence on $[\omega_m,\omega_m(1+\delta)]$ only).
- Correct §4.4: ℓ is the reference length `length / boundary_N`, not "the grid's length" (`docs/guide/numerics/boundaries.md:56-63,242`).

**S11 (medium-low): Some phase-3 checks depend on phase-4 code.**
- V4 launches a pulse that straddles a limit in a partial channel, but launch masking is phase 4.
- V1 at run level claims the noise path is unchanged, but noise masking is phase 4.

Either say that phase-3 tests build masked states at the problem level, with light reaching a limit through XPM from a full channel and a limit raised by `limits`, or repeat V1 in phases 4 and 5. "V1 (table level)" in §11 is not defined in §7.

**S12 (low-medium): The identity promise conflicts with `AGENTS.md`.** `AGENTS.md` says to "Record new configuration fields even at their defaults, and allow the hash to change across versions". §9 instead promises that full-support files keep their identity and resume, and Q3 asks a question that rule already answers. Recommendation: record `cutoff`, `limits` and `cutoff_collar`, drop the resume promise, and close Q3.

**S13 (low-medium): The `"drop"` default is visible only in a log.** A declared `count=7` can silently mean four channels over half the band. The edge warning fires only if light reaches a limit. Recommendation: issue a warning category at build time, not only a log line. §9 should also mention the change for direct callers of the provider (S6).

**S14 (low): Success criterion 4 has no budget.** §1 says the seven-channel fibre "runs", and V17 makes it a gallery example. Even at the target, a metre is about 13 h on the measured machine (51 h ÷ 4, before the seven-channel cost). State the gallery's length and whether its output is prebuilt.

**S15 (low): Smaller errors and omissions.**
- **Inactive bins.** 36 % of bins are inactive, but they are not all "above 1.1 ω_max": 26.7 % lie above it and 9.5 % below ω_min/2 (computed).
- **Record loop.** `modal_transform_tables` loops over every bin inside the table's band (`modal_tables.py:656`), not only the active ones.
- **Gram gate.** `interpolated_gram` and `metric_departure` (`general.py:827-836`, `:1413-1440`) are not named among the consumers. They must see the identity on the absent block, or the route sees a departure of 1 and refuses the guide.
- **Manual pages.** §8 omits `docs/guide/waveguides/modal-tables.md`, whose line 71 says "every sample is still `valid`", and `radial-quadrature.md` for folded nodes.
- **Profile.** "Share on the calling thread" is not a share of wall time.
- **Contract changes.** §9's "two changes" is premature while phase 1 may also drop inactive columns or stop holding the reference.

**S16 (low): Process and sources.**
- The tracking issue is not opened (SEP 0, drafting step 5).
- The author's four decisions should be recorded beside the review points they settle (SEP 0, "Review").
- The leaky-mode statements of §4.2 still await a reading of Snyder and Love, as Part III says.

**On the response to the first review.**
- **R1:** partly. Memory is now treated, but the ledger miscounts the record (S2) and the target cannot be measured (S1). The first review's 76 GB had the same undercount.
- **R2:** answered for numpy_ref. Native has more mask sites than two, and native's state in phases 3 to 5 is not addressed (S7).
- **R3:** mostly answered. The formula with its factor ¼, the derivation, the conserved quantity for each form and the metric are now correct. V7's tolerance for N contradicts §4.3 (S8).
- **R4:** answered. 40 961 bins, 26 137 active, a 54.7 ps window and 163 840 fine samples all check. The bins above 1.1 ω_max are misattributed, and the mesh is inconsistent (S3, S15).
- **R5:** partly. V1 and V4 are now sound. V2's reference does not exist (S4), V8 has no observable (S9), and the edge statistic and collar have no checks (S10).
- **R6:** partly. The coupler functions named are the wrong ones (S5), the provider interface is left open (S6), and the Gram gate is not named (S15).
- **R7:** mostly answered. The two largest exact memory candidates are missed (S2).
- **R8:** answered in the text. The edge band is tied to the collar (S10), and the leaky-mode statements are still unverified.
- **R9:** answered on the questions. The target's baseline cannot be measured (S1), and the tracking issue is still unopened.
- **R10:** answered.
- **R11:** superseded correctly. The cap's length scale is misstated (S10).
- **R12:** answered.

**Checked and found correct.**
- The projection Q with its factor ¼ and the Gram inverse (`modal_tables.py:502-533`). The prefactor row holds only the crop scale (`translate/assembly.py:849-876`).
- The conservation algebra: $a^\dagger W Q P = \tfrac14\sum_q w_q\bar E\cdot P$, and the ¾ factor for the cubic integrand.
- The masked temporal absorber stays dissipative, since P A P is positive semidefinite.
- `DEFAULT_GRAM_ATOL` = 1e-4 and its link to the tail floor (`modes/tables.py:64-87`).
- The FSAL figures 7.4e-7 and 1.8e-16 (`numpy_ref/passes/stepping.py:318-323`).
- The limits at `extent=3.0`, 96 elements: LP03 to LP07 at 3.043, 2.228, 1.749, 1.436 and 1.217 µm.
- About 15 % of the (channel, bin) pairs are absent.
- The grid figures of §6.2, the 51 h arithmetic and the 16 300 steps per metre.
- The walk-off: 23.7 and 12.5 ps/m from material dispersion.
- The default silica law's absorption warning: 438 /m at 4.22 µm.
- The manual quotations of §3.
- `MAX_N_COMPONENTS` and native's refusal of Raman on fewer than three components.
- `_TARGET_BINS` = 5.
- The declared-basis coupled block is out of scope and refused.
- The V-checks map onto the phases with none left out.

**Could not check.**
- The measured times, the thread scaling, the 51 GB, the 167 s and the profile shares.
- Whether native holds its own copy of S and Q.
- Whether `Multistep` keeps its accuracy at the declared `dz_max`.
- Snyder and Love ch. 24, and Gloge and Marcatili.
- The claim that the boundary monitor needs a window about four times the pulse.
- Whether SEP number 55 collides with an open pull request: I made no external queries. A local branch already holds SEP 54.

### Response to the second review — 2026-12-04

The drafting agent confirmed in the code every statement of this review that it acted
on. Open-question numbers below are those of §12 as it now stands: the first draft's
question on identity is closed (S12), Q3 is the provider interface, Q4 the edge band
and Q5 the resident reference.

- **S1 (target).** Taken. The target is now taken on two benchmarks that run today,
  *long* (the two-channel run that was measured) and *wide* (seven channels on 6 145
  bins, a record of 22 GB). Memory is defined as the peak resident set size of the
  process over the build and the ten steps. §6.2 states what the target leaves the
  seven-channel use case needing.
- **S2 (ledger).** Taken. The record holds fourteen units, not six: 42 GB for two
  channels against the 51 GB measured, and 148 GB for seven. The duplicated position
  and the reciprocal partners are added as exact candidates, and the reference is
  stated as twelve of the fourteen units.
- **S3 (mesh).** Taken. §6.2 states 64 elements. The counts of §2 at `extent=3.0` are
  the same at 64 elements, and the limits move by less than 3 nm; both sections say so.
- **S4 (V2's reference).** Taken. The `LP` cut-off oracle is a deliverable of phase 2,
  described in V2.
- **S5 (coupler).** Taken. §6.1 names `_vector_paraxial`, `_vector_coordinates`,
  `_closure_item`, `_target_angular_vector` and the cap of `_probe_bins`. V11 uses the
  `vector_paraxial` launch, with the provider declared at the present count as the
  reference at partial bins.
- **S6 (provider interface).** Taken, as a proposal for the author to confirm (Q3). §5
  specifies an optional `solve_partial` on the protocol, leaves `solve` as it is, and
  changes what `node_rule` certifies; §9 records the change for direct callers. A
  provider without `solve_partial` refuses on its own, as today, so the default does not
  break it.
- **S7 (native between phases).** Taken. `grids.active_mask` is kept; the general route
  gains a `channel_mask` leaf; the native build refuses unequal rows until phase 5; the
  native sites are listed; V5 and V6 run for each march.
- **S8 (V7).** Taken. V7(a) tests the identity itself, the rate of $N$ from one source
  evaluation, against the same rate on the full-support guide. V7(b) bounds the reported
  energy with the interpolated defect. §4.3 is reworded on what holds per bin.
- **S9 (V8).** Taken in part. The observable is named and V9 now refers to something
  defined. No a-priori bound is derived: the difference is first order in the dropped
  amplitude, so the check reports its ratio to the square root of the dropped energy
  fraction, requires that it not grow, and requires the difference to vanish with the
  dropped content. A sharper gate needs the phase-3 measurement.
- **S10 (edge band).** Taken. The edge band has its own width, fixed by the manual
  (Q4), so a collar of zero does not silence the warning. V18 and V19 check the edge
  report and the collar. §4.4 names the reference length correctly.
- **S11 (phase order of checks).** Taken. Phase-3 checks act on states masked at the
  problem level; V1 at run level is repeated in phases 4 and 5; "tables" and "run" are
  defined in V1.
- **S12 (identity).** Taken. The new fields are recorded at their defaults, the resume
  promise is withdrawn, and the question is closed.
- **S13 (visibility of the default).** Taken. A guide that drops a channel warns when it
  is built (§4.4, V18). §9 records the change for direct callers of the provider.
- **S14 (the gallery).** Taken. §7 says what the gallery example is and that the
  comparison with [1] at the experiment's power needs a run of tens of hours that is not
  a check of this SEP. The first success criterion of §1 that mentioned the fibre now
  says "builds and steps". The gallery's numbers are set in phase 6.
- **S15 (smaller points).** Taken: the split of the inactive bins, the loop over the
  table's band, `interpolated_gram` and `metric_departure`, the two manual pages, the
  wording on the profile, and "at least two" contract changes.
- **S16 (process and sources).** The tracking issue and the pull request wait for the
  author's word. The author's decisions are recorded in the history above and in the
  responses to R2 and R9. Reference 4 has now been read in part; the history entry says
  which passages and what remains unread.

### AI review — 2026-12-07 (third)

Reviewer: Opus 5.5 (AI). I read Part I and Part III. I diffed the text as it stood before the second revision against the current text, read `fe3d19da`, and checked the changed statements against the code on this branch. I recomputed the §2 channel counts and the §4.3 limits at 64 and 96 elements, the §6.2 grids for all four windows, the memory ledger, and a wide-core seven-channel guide on the 768-node mesh. I also checked the §4.2 leaky-mode statements against the library's copy of reference 4 (whose identity is unverified). No propagation was run and nothing was edited.

**T1. §9's account of why older files are refused depends on where the new fields are recorded, and phase 1 triggers the refusal first** (§5, §9, V13). Priority: medium.

*Problem.* §9 says the processing functions refuse an older file because "the stored one lacks the new entries". V13 expects a refusal "naming the first field the file lacks". Both hold only under two conditions that the text does not state:
- `cutoff`, `limits`, `cutoff_collar` and the supports must go into a block that processing compares.
- That block must be the first one in which the two identities differ.

*Evidence.*
- `_checked_tables` compares the `tables` block first and the `guide` block only if that passes (`src/solprop/processing/modal.py:205`, `:216`). `_identity_refusal` reports a missing path before a differing value (`:151-165`, then `:166-172`).
- `modal_identity` also writes top-level entries that processing never compares, for example `n_components` (`src/solprop/translate/general.py:1753`) beside `tables` and `guide` (`:1756`, `:1791`). §5 says only that "the modal identity records" the new fields. If they were written at that top level, the resume hash would still change but processing would not refuse at all.
- The table identity records `n_nodes`, `n_components`, `n_z` and `has_coordinate_dual` (`src/solprop/translate/modal_tables.py:302-317`). These are exactly what phase 1's candidates change: folded nodes, the guide's component count, one tabulated position, a reference that is not resident. Phase 1 lands first. From then on, an older file is refused in the `tables` block on a differing *value* (for example "their n_components is 1 and the file records 3"), not on a missing support field.

*Recommendation.*
- State in §5 that the new fields go into `guide_identity` (for example under `sampling`).
- Say in §9 that phase 1's record changes already make the reference rebuild refuse older files.
- Have V13 require an `OutputError` refusal by name, without fixing which path it names, or fix the path for a stated build.

**T2. V7(b)'s tolerance depends on a width that is decided one phase later, and its bound leaves out a term** (§4.3, V7, §11, Q4). Priority: medium.

*Problem.*
- V7 is verified in phase 3 (§11: "V4 to V9"). Its tolerance uses "the energy in channels within their edge bands". The edge-band width $\epsilon$ is decided in phase 4 (Q4).
- The bound multiplies a defect taken over each channel's *first knot gap* by an energy taken over the *edge band*. These are two different widths, and nothing ties them together.
- The reported energy and $N$ differ by $\sum a^\dagger (W-I) a$ over every bin. The term away from the limits, at most `DEFAULT_GRAM_ATOL` times the total energy, exists today and is not covered by "defect at the limit times the energy near the limit".

*Evidence.* §4.3 says the defect is the largest $\lVert W-I\rVert$ "over a channel's first knot gap". §4.4 says $\epsilon$ "is fixed by the manual" (Q4, phase 4). The route already measures the whole-band term as `active_departure` (`src/solprop/translate/general.py:836`), and it only warns on it (`:828-835`).

*Recommendation.* Write V7(b)'s bound with one width: either the first knot gap, or a width declared in V7 itself. Add the whole-band term, `active_departure` times the energy. Or move V7(b) to phase 4.

**T3. The 70.0 GB figure probably comes from the binary-unit summary line, so the ledger arithmetic mixes GiB and GB** (§6.2, Part III 2026-12-07). Priority: medium-low.

*Problem.* The run summary prints peak memory in binary units to three significant figures ("process peak memory 70.0 GiB"). The ledger (42 GB, 148 GB) is in decimal GB. If 70.0 is GiB, then:
- the peak is 75.2 GB;
- the part of the peak that is not the record is about 33 GB, not 28 GB;
- the seven-channel estimate is about 263 GB (245 GiB), and a target only just met leaves about 66 GB.

The conclusions stand, but the numbers carry two units. I could not find the run's record to settle it.

*Evidence.* `memory_size` and `resources` (`src/solprop/driver/summary.py:260-284`, `:290-325`). `peak_rss` returns bytes from `ru_maxrss` (`src/solprop/_host.py:229-240`). The ledger: $16 \times 768 \times 3 \times 2 \times 40\,961$ B = 3.02 GB = 2.81 GiB.

*Recommendation.* Quote `peak_rss_bytes` from the execution record and use one unit throughout §6.2 and the history entry.

**T4. V8's gate is weakened by a term that does not shrink with $\eta$, and its last clause has no quantity** (V8, V9). Priority: medium-low.

*Problem.*
- In the full-support reference, the projection row of a present channel $n$ includes $(W^{-1})_{nm}\, S_m^\dagger w P$. This term is first order in the Gram off-diagonal and does not vanish when $a_m = 0$.
- The raised-limit guide drops it. Its own block inverse $W_{\mathcal M}^{-1}$ differs from $(W^{-1})_{\mathcal{MM}}$ only at second order.
- So the difference has a floor of order the defect times the nonlinear drive onto channel $m$, whatever $\eta$ is. Once $\sqrt\eta$ approaches that floor, "the ratio must not grow as $\eta$ falls" fails for a correct implementation.
- "With the limits below all of the reference's content the difference is at the level of that content" names no quantity to compare against.

*Evidence.* §4.1 defines $Q = \tfrac14 W^{-1} S^\dagger w$ and §4.3 defines $Q_{\mathcal M} = \tfrac14 W_{\mathcal M}^{-1} S_{\mathcal M}^\dagger w$. The defect is up to $10^{-4}$ (`DEFAULT_GRAM_ATOL`).

*Recommendation.*
- State the floor as the interpolated defect times the projected drive, which both runs can evaluate.
- Choose the three limit positions so that $\sqrt\eta$ stays well above it.
- Replace the last clause with a number derived from that floor.

**T5. The native sites and the marches are partly misnamed** (§6.1, V5). Priority: low.

*Problem.*
- `trial_separable` is the stage path of the free-space and hybrid-planar geometries, not of the general modal route.
- "split-step" is the absorber scheme `absorber_scheme="split_step"`, not a march. V5's "under both absorber schemes and for each march (`RungeKutta`, low-storage, split-step, `Multistep`)" therefore counts it twice.

*Evidence.* `native/src/general/trial_separable.inc:5-7` and `native/src/general/trial.cpp:15`. `native/src/general/trial_split_step.inc:5` ("The split-step absorber"). `src/solprop/stepper/schedule.py:262`.

*Recommendation.*
- In §6.1, list `trial_stage`, `trial_finish`, `trial_low_storage`, `trial_adams`, and `trial_split_step` as the split absorber. Drop `trial_separable`, or say that the shared engine reads the mask there for other routes.
- In V5, name the marches `RungeKutta`, `LowStorageRungeKutta` and `Multistep`, each under both absorber schemes.

**T6. What a partial `ModalSample` and the relaxed `tail_bound` contain at uncertified channels is not specified** (§5, §6.1, §9). Priority: low.

*Problem.*
- §6.1 sets the flux metric to the identity on the absent block. `ModalSample` also refuses a singular `reciprocal_gram`.
- `GradedIndexProvider` builds its reciprocal Gram as `-4 * metric`, which is consistent only if the identity convention is applied first.
- The text does not say what `electric`, `magnetic`, `generator` and `boundary_residual` hold at an invalid channel. Zero fields and a finite placeholder $\beta$ would be enough.
- §9 says `tail_bound` now "returns" where it refused. Its public contract is an array of shape `(n_modes,)`, and the value at a channel below cut-off (NaN, or a shorter array) is not stated.

*Evidence.* `src/solprop/modes/vector.py:395-399` (rank check on `reciprocal_gram`). `src/solprop/modes/graded_index.py:966-969`. `tail_bound` at `:1075`. `node_rule` stores `tail_power_bound` as a per-channel list at a single `tail_power_bound_omega` (`:829-832`).

*Recommendation.* One sentence each in §5/§6.1 and §9.

**T7. §4.2 applies the near-cut-off exception to order zero, but reference 4 says more specifically that HE₁ₘ has no leaky solution just below cut-off** (§4.2, Part III). Priority: low.

*Problem.* §4.2 says that "close enough to cut-off the attenuation of a leaky mode can be small", and presents this as an exception for the order-zero case. For the HE₁ₘ (LP₀ₘ) modes, ref. [4] says "immediately below cutoff, there is no leaky mode solution of the eigenvalue equation", and that below cut-off each becomes a refracting leaky mode. The "arbitrarily small attenuation near cut-off" statement on p. 513 is made of the curves of Fig. 24-4 generally. Whether it holds for order zero depends on Fig. 24-4(b), which Part III says was not read. The model is not weakened, because the edge report already covers the case, but the attribution is broader than the source supports.

*Evidence.* Snyder and Love §24-19 (library copy p. 512): "Below cutoff each mode becomes a refracting leaky mode; there is no tunneling leaky-mode region as in Fig. 24-3(a)", and "immediately below cutoff, there is no leaky mode solution of the eigenvalue equation". Both quotes were checked verbatim against the library's copy, whose identity is unverified.

*Recommendation.* Add the HE₁ₘ gap below cut-off to §4.2, and either read Fig. 24-4(b) or limit the exception to what the text supports.

**T8. Smaller inconsistencies left by the revision.** Priority: low.
- **V16 and the benchmarks.** V16 still speaks of "the use-case benchmark" and "resident memory". §6.2 now defines two benchmarks, *long* and *wide*, and defines memory as peak RSS over the build and ten steps. V16 should name both and use the defined quantity.
- **The *wide* benchmark.** Its guide is "a guide whose core is wide enough", with no dimensions, so it cannot be reproduced as written. A 100 µm radius at $\Delta = 0.0088$ with the default silica law, 64 elements and `extent=3.0` gives seven channels at 4.2 µm on 768 nodes; 70, 80 and 90 µm are refused. Fix the radius and the contrast.
- **"It fits no workstation."** This is not something the SEP can check: workstations with more than 256 GB exist. Say "no machine the project benchmarks on", or name the memory.
- **"Zero columns of every map."** The inactive bins are zero columns only where the guide's knots stop at the active band. `grin_nonlinear` puts its knots 1 % beyond it (`benchmarks/guides.py`), so a few inactive columns of S are non-zero. The candidate is still exact, because the state is zero there.

**Checked and found correct**
- **§2 counts.** At `extent=3.0`, 64 elements give the same counts as 96: 17, 11, 7, 4, 4, 2. At `extent=1.6` with 96 elements: 17, 10, 7, 4, 3, 1.
- **§4.3 limits.** LP03 to LP07 at 3.0428, 2.2279, 1.7487, 1.4362 and 1.2171 µm (96 elements) against 3.0419, 2.2265, 1.7468, 1.4337 and 1.2142 µm (64 elements). The largest shift is 2.9 nm, so "less than 3 nm" holds.
- **Absent pairs.** About 15 % of the (channel, bin) pairs of the seven channels are absent (15.05 %).
- **§6.2 grids.** 2 049, 6 145, 24 577 and 40 961 coarse bins. At 40 ps: 26 137 active bins, a realised window of 54.65 ps and 163 840 fine samples. Of the coarse bins, 9.5 % lie below the active band and 26.7 % above it.
- **Record arrays.** They are on the coarse axis, with E, H, the backward partners and the dual allocated per position and the first row copied to the second (`src/solprop/translate/modal_tables.py:620-653`). `general_memory` counts them all (`src/solprop/backends/numpy_ref/general_modal.py:603-609`).
- **Ledger arithmetic, taking 70.0 GB at face value.**
  - The unit is 3.02 GB for two channels and 10.57 GB for seven. Fourteen units give 42.3 GB and 148.0 GB.
  - The non-record part of the peak is 70 − 42.3 = 27.7 GB.
  - The seven-channel estimate is 148 × 70/42.3 = 245 GB, and a quarter of that is 61 GB.
  - The *wide* record is 22.2 GB.
  - With all exact candidates, the seven-channel maps come to about 2 GB.
  - The duplicated position saves 6 units, and the partners save 2 of the 8 that remain.
- **Steps.** 16 260 steps per metre at a tenth of the 0.615 mm self-imaging period; 51 h per metre; 392 steps at `dz_max` is 2.4 cm.
- **Not contracted by stepping.** The stepping passes do not read E, H or the dual. They are read at the launch (`src/solprop/translate/coupling.py:234`) and for shapes.
- **Old files.** `_identity_refusal` walks the expected paths and refuses a stored block that lacks one (`src/solprop/processing/modal.py:130-173`). ADR-066 says reading is unchanged for files of the current output schema.
- **Coupler.** `_vector_paraxial` → `_vector_coordinates` (two solves and `_whitened_extremes`), `_closure_item`, `_target_angular_vector`. `_probe_bins` returns at most five bins (`src/solprop/coupling/coupler.py:92`, `:2373-2388`). V11's reference (the same provider declared with `count` $= k$) gives the same per-bin solve, so the test can be written.
- **Provider side.**
  - `ModalProvider` is a runtime-checkable Protocol in `modes/vector.py:402-403`, and `ParameterisedMode(Mode, Protocol)` exists (`modes/protocol.py:492`).
  - `node_rule` calls `tail_bound`, which reaches `_require_bound_channels` through `_solution` (`modes/graded_index.py:633`, `:745-837`, `:1075-1105`).
  - `from_provider` builds the rule at the lowest knot when `nodes` is `None` (`modes/guide.py:1162-1167`).
- **Gram gate.** `interpolated_gram` is the identity outside the band, the occupied departure is gated, and `active_departure` is the unweighted maximum over the active band and warns only (`translate/general.py:822-875`, `:1413-1458`).
- **Masks.** The kernel contract defines `active_mask` and `norm_mask` as stated (`docs/dev/kernel-contract.md:340`, `:345`). The numpy_ref sites are `absorber_term` and `apply_hard_mask` (`backends/numpy_ref/passes/stepping.py:286-407`, `workspace.py:474`).
- **Channel collar.** The reference length `ℓ = length / boundary_N` and the cap `α·ℓ ≤ 60` match `docs/guide/numerics/boundaries.md:61-64`, `:242`.
- **V2's oracle.** The layer oracle is scoped to TE0/TM0, uses order-one Bessel functions and has no cut-off routine, as V2 now says (`tests/oracles/modal_design/graded_index.py`).
- **V7(a).** With absent amplitudes zero, the rate of $N$ on the partial guide and on the full-support guide reduce to the same $\tfrac14\sum_q w_q \bar E\cdot P$. The check can be written, and its tolerance is rounding. It would help to say so, and to say that the full-support reference exists only for limits raised through `limits`.
- **Snyder and Love.** "even the smallest attenuation coefficient has a relatively high value, so that these modes rapidly disappear along the fiber", and "can propagate for considerable distances" (library copy p. 513).

**Could not check.** The measured times and thread scaling, the 167 s build, the profile shares, and the 70.0 GB itself (no run record available; see T3). Whether `Multistep` holds its accuracy at the declared `dz_max`. The window-to-pulse ratio the boundary monitor needs. Fig. 24-4(b) of reference 4, and reference 3.

**Verdict.** The revision carries out S1 to S16 in Part I, and what it says about the code is right in almost every case I checked: the coupler functions, the provider interface, the native refusal between phases, the Gram gate, the ledger of fourteen units and its consequences, and the 64-element mesh. The 2026-12-07 correction is right about `processing/modal.py`, and §6.2 is arithmetically consistent apart from the probable mixing of GiB and GB (T3). None of the findings reopens a decision of the author's. T1 and T2 should be fixed before acceptance, because they decide what V13 and V7 will actually test. T3, T4 and the low items are short edits. The text is ready for the human review now. Besides those edits, acceptance needs the human review itself, which SEP 0 requires before status `Reviewed`. The open questions are all deferred to named phases, as SEP 0 allows.

### Response to the third review — 2026-12-07

Each finding was checked against the code on the branch before it was acted on.

- **T1 (where the identity goes, and what refuses an older file).** Taken. §5 places
  the new fields in the guide's identity, the `guide` block that the processing
  functions compare. §9 says that phase 1's changes to the table's identity bring the
  refusal first, and V13 asks for an `OutputError` without fixing the entry it names.
- **T2 (V7(b)).** Taken, by a different route from the two the review offers. §4.3 now
  bounds the difference of the reported energy and $N$ by a sum over bins, $B$, that
  the test evaluates on the run's own states, and V7(b) uses it. No width enters, so
  the check stays in phase 3; the whole-band term the review asks for is the same sum
  taken away from the limits.
- **T3 (units of the peak).** Checked, and the figure stands. The run's record holds
  `peak_rss_bytes` 69 996 625 920, which is 70.0 GB in the decimal unit of the ledger
  (65.2 GiB). §6.2 now quotes the bytes.
- **T4 (V8).** Taken. V8 states the floor $f$, how it is evaluated from the two
  projections, the choice of positions against it, and a number for its last clause.
  The factor of two there is a margin for the second-order remainder and is to be
  revisited when the test is written.
- **T5 (native sites and marches).** Taken. §6.1 names the readers of the mask on this
  route and sets `trial_separable` aside; V5 names the three marches, each under both
  absorber schemes.
- **T6 (what a partial sample holds).** Taken. §6.1 says what a sample holds at a
  channel that is not valid, and §5 and §9 that `tail_bound` returns `nan` there. The
  `nan` is a public return value and is the author's to confirm.
- **T7 (order zero just below cut-off).** Taken. §4.2 states the gap in the leaky-mode
  solutions of order zero, attributes the statement on strong attenuation to the order
  it was made for, and says what the passages read do not settle. Figure 24-4(b) is
  still not read.
- **T8 (smaller points).** Taken, all four: V16 names both benchmarks and the defined
  quantities; the *wide* benchmark is the fibre of §2 at a 100 µm core radius, which
  the drafting agent confirmed and found refused at 90 µm; the memory is compared with
  named sizes; and the inactive columns are described as they are.
