# SEP 56 — Argon TDCIS target for the TDSE response

| | |
|---|---|
| **SEP** | 56 |
| **Title** | Argon TDCIS target for the TDSE response |
| **Author** | John Travers |
| **Drafting agent** | Fable 5.2 (2026-12-05) |
| **Status** | Final |
| **Review status** | Reviewed |
| **Reviewers** | Opus 5.5 (AI); Fable 5.2 (AI); John Travers (human) |
| **Type** | Feature |
| **Created** | 2026-12-05 |
| **Resolution** | Accepted 2026-12-09 by John Travers in pull request [#973](https://github.com/LupoLab/solprop/pull/973), after the AI reviews and his own review recorded in Part III. |
| **Requires** | [SEP 12](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0012-tdse-nonlinear-response.md) (the TDSE response route and its Kerr policies); [SEP 20](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0020-hacc-helium-tdse.md) (the coupled-channel provider route, the atomic window and the consistency check); [SEP 26](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0026-edge-free-tdse-source.md) (the gated, edge-free source) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | Fable 5.2 (AI) for John Travers. Phase 1 on the branches of [#969](https://github.com/LupoLab/solprop/pull/969) and [#977](https://github.com/LupoLab/solprop/pull/977), merged 2026-12-09 (Q5); phases 2 to 4 in pull request [#986](https://github.com/LupoLab/solprop/pull/986), whose branch also carries [SEP 60](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0060-freed-electron-continuation.md) from pull request [#1029](https://github.com/LupoLab/solprop/pull/1029); started 2026-12-09; Final set 2026-12-29 |
| **Manual pages** | [TDSE response](../../../guide/media/tdse.md#argon-tdcis) (the route, the grid and the model's first line, the drive band, the cubic complement, the demonstration segment) |

## Part I — Proposal

### 1. Abstract

Add argon as a second target of the TDSE response. The atom is the provider's
singlet TDCIS model (time-dependent configuration interaction singles with 3s and 3p
holes), which runs on the coupled-channel plan that helium haCC uses. Two source
policies are proposed.

- **The complement**, `kerr_model="optmat_complement"`, is the recommended one; the
  maintainer chose it on 2026-12-07 (Q11). The atom supplies its closed total
  current less its first order, as for helium, and a declared share of optmat's Kerr
  term makes up the part of the third order that the model lacks (section 4.7). The
  third order keeps the model's frequency dependence. Where the atom is not used,
  outside its window and beyond its drive band, the field sees optmat's whole Kerr
  term (the form decided on 2026-12-08, not implemented).
- **The cubic replacement**, `kerr_model="optmat_cubic"`, is the second. optmat's
  linear and Kerr terms stay, and the atom supplies only what lies beyond third
  order: the closed total current less its own first and third orders. Its third
  order has one coefficient at every frequency. For an 800 nm pump acting on a
  170 nm wave that coefficient is 2.6 times smaller than the model's with
  its constant and than a fit to measurements extrapolated to that wavelength; no
  measurement exists there.

The model's own cubic response alone stays available as a control. The route is
offered at research status. It is judged by four things: the source in a run equals
the single-atom calculation for the same field; the controls of section 7 hold; the
atom is not driven near the model's first bound line, where the step collapses with
either policy and where the cubic replacement's source is not the model's response,
which needs a limit on the band that drives the atom or a rule for the
short-wavelength limit of the grid; and the cost of a call and of a metre of fibre
is recorded.

The complement was added on 2026-12-06, after the first review, and was reviewed on
2026-12-08 (Part III). It breaks the identities of existing TDSE responses
(section 9).

A first implementation exists as two draft pull requests, the first written before
this proposal (section 3). This SEP is the design record it lacked. Its open
questions are in section 12.

### 2. Motivation and scope

Argon is the gas of most hollow-capillary experiments. A propagation in argon can
today use only the ionisation-rate models; the atomic response inside the loop is
limited to helium. The use case is a soliton self-compression run in an argon-filled
capillary near its compression point, where a measured dispersive wave and the
rate-model simulation disagree and the question is whether the atom's own response
beyond the Kerr term and a rate changes the result. The measurement is unpublished
work of the author's group. This proposal reports no comparison with it and does not
rest on it.

In scope:

- declaring an argon TDCIS response with a custom basis, binding it to the provider
  and assembling the source with the complement, the cubic replacement or the native
  policy;
- the complement's declared ratio and a check that measures it (section 5, Q11);
- the atomic window with the cubic replacement and the complement;
- version 6 of the TDSE descriptor schema, which records the drive band and the
  ratio for every TDSE response and breaks existing identities (section 9);
- the weak-field consistency check against optmat's argon, as a diagnostic;
- a limit on the band of the field that drives the atom, and a rule for the grid's
  short-wavelength limit, both set by the model's first bound line (section 4.4);
- tests against an installed provider on a small basis, and the controls of section 7;
- a record of cost: seconds per call and calls per unit length.

Out of scope:

- qualifying the model. TDCIS has no spin-orbit coupling, no triplet states and no
  correlation beyond single excitations. This SEP makes it usable and states what
  was measured;
- other gases, mixtures, more than one mode and coupled-mode routes;
- qualifying the provider's argon presets, which is a phase of its REP 6; this SEP
  takes them by name at research status (Q3);
- a setup cache for the argon model, which is the provider's and is deferred there;
- sharing one plan between propagations (SEP 54, deferred on 2026-12-08; tracking
  issue [#963](https://github.com/LupoLab/solprop/issues/963));
- device (GPU) runs of the argon model;
- changes to the step controller or the integrator (section 10).

### 3. Context

The TDSE response route is described in the manual page
[TDSE response](../../../guide/media/tdse.md). SEP 12 defined the route and its Kerr
policies, among them `optmat_cubic`, the cubic replacement, for the single-active-
electron model. SEP 20 added helium haCC through the provider's coupled-channel plan,
with `tdse_native` only, a fixed scale of one, the atomic window and the weak-field
consistency check. SEP 26 made the gated source edge-free.

The provider (the optional `tdse` extra, Pyroraptor) has since gained what an argon
propagation source needs. Its manual describes them in the model chapter "Argon
TDCIS" and in its haCC guide, and its proposal REP 6 records the measurements:

- the escaped-electron closure of the total current for argon with a mixed gauge, so
  that the current stays right after electrons pass the absorber;
- the first and third orders of the current, computed on a record truncated at the
  angular momenta those orders involve (they are the orders of the current inside
  the box, which equal those of the closed current under the condition of
  section 4.2);
- research presets (a standard and a fast variant) with recorded sensitivities.

Issue [#968](https://github.com/LupoLab/solprop/issues/968) asks for the argon
target. The draft pull request
[#969](https://github.com/LupoLab/solprop/pull/969) implements the declaration, the
binding, the source, since 6 December the drive band of section 5 and, since
8 December, version 6 of the descriptor schema (2,450 lines added and 328 removed in
38 files at 8030b597, tests and the manual section included). It was written first,
at the maintainer's direction, to find out whether the route works at all. The draft
[#977](https://github.com/LupoLab/solprop/pull/977), stacked on it, adds the
complement (755 lines added and 107 removed in 18 files at e8f5a32f). Pull request
[#971](https://github.com/LupoLab/solprop/pull/971), merged, fixed the provider
worker's thread placement, which the first argon runs exposed.

**What the first runs showed.** The runs relaunch a rate-model propagation of a
113 µJ, 800 nm pulse in a 125 µm capillary filled with 42.7 mbar of argon, at
1.5 m, near its compression point, with `rtol=1e-3`, `Multistep()`, six field-scale
rows and a 60 fs atomic window. The argon basis has a box of 80 bohr and $l\le 20$
(61 channels). The comment on #969 holds the numbers.

- A source call takes 4.5 to 4.9 minutes on 16 cores of an AMD EPYC 9B45.
- With the default-rate source in place of the atom, the relaunch reproduces its
  parent to $4.7\times10^{-5}$ over 2 cm.
- With a 110 nm short-wavelength limit the accepted step is 0.08 mm. With 125 nm it
  is 0.54 to 2.0 mm: 22 accepted steps, 0.88 mm on average, and 3 rejected, in a
  run that ended on its call budget 0.67 mm before the plane. With the step capped
  at 1.0 mm the 2 cm take 24 steps, none rejected, in 1 h 55 min. With 137 nm the
  2 cm take 10 steps, none rejected, of up to 3.5 mm, in 51 minutes. Section 4.4
  discusses the cause.
- With the native policy at 110 nm a run capped at four calls accepted steps of
  0.15, 0.30 and 0.33 mm, where the cubic replacement rejected 0.15 mm and accepted
  0.09 and 0.08 mm. Three steps of a run still growing its step do not give the
  native policy's steady step.
- Over those 2 cm the exit field of the argon run differs from the default-rate run
  by $1.5\times10^{-2}$ in relative norm on both the 125 and the 137 nm grid, and
  the run without ionisation differs from the default-rate run by
  $9.6\times10^{-3}$. The energy between 120 and 260 nm is 0.084 to 0.085 µJ with
  the atom against 0.039 µJ with either rate-model run. This shows that the atom
  changes the result at the size the use case is about; it is not a converged
  number.

Open issues this proposal touches: #968 (fixed by it) and #963 (SEP 54; a shared plan
would apply to argon unchanged). A search of the open issues found no other.

### 4. Theory

#### 4.1 The atomic model

TDCIS [1, 2] writes the state of the atom as the Hartree-Fock ground state plus every
configuration with one electron promoted from an occupied orbital $i$ to a
time-dependent orbital $\chi_i$:

$$
|\Psi(t)\rangle=\alpha_0(t)\,|\Phi_0\rangle+\sum_i \hat a^\dagger_{\chi_i(t)}\hat a_i\,|\Phi_0\rangle .
$$

The provider keeps the 3s and 3p holes in the singlet sector, without spin-orbit
coupling. The hole energies are either Hartree-Fock's or the measured thresholds
(`"experimental_holes"`). Each hole with each partial wave of the promoted electron
is one channel of a coupled-channel calculation [3], which is why the model runs on
the haCC plan: a mixed gauge [4] of radius $R_g$, infinite-range exterior complex
scaling from $R_0$ [5], and the escaped-electron closure of the total current.

Two properties of the model matter for a propagation.

- **Its linear and cubic responses are not argon's.** The provider's model chapter
  gives the static polarisability of TDCIS argon as 13.04 atomic units, 18% above
  the reference value. Its cubic response is the model's own and has not been
  compared with argon's.
- **Its bound lines are its own.** The first dipole-allowed line of the model, the
  4s ¹P level, is at 11.94 eV with the measured thresholds. Argon's 4s levels are at
  11.62 and 11.83 eV [6].

#### 4.2 Orders of the closed current

For a field $E(t)$ polarised along one axis the atom's current is odd in the field,
and its perturbation series is

$$
j_{\rm tot}[E]=j_1[E]+j_3[E]+j_5[E]+\dots,\qquad j_n[\lambda E]=\lambda^n j_n[E].
$$

The provider returns $j_{\rm tot}$, $j_1$ and $j_3$ from the same discrete
calculation: the same basis, absorber, spectral cut and time step. $j_{\rm tot}$ is
the closed total current. $j_1$ and $j_3$ are the first and third orders of the
current inside the box. The closure adds to these orders only terms that pair
amplitude beyond the closure radius $R_c$ (16 bohr on the basis of section 3) with
the ground state or the first-order state there. The two sets of orders therefore
agree while the first-order state has no weight beyond $R_c$, which holds for a
field with no content near or above the ionisation threshold. The provider's REP 6
measured the difference of the cubic parts: $9.2\times10^{-7}$ of the peak third
order for a field below the threshold, and $1.6\times10^{-6}$ of it, independent of
the field's strength, for a pulse whose spectrum reaches above it (at $R_c=24$
bohr).

The remainder

$$
R[E]=j_{\rm tot}[E]-j_1[E]-j_3[E]
$$

is therefore of fifth order in the field up to that difference, and it holds the
ionisation current. A field component near the model's bound lines excites states
whose tails reach beyond $R_c$. Check 12 measured the difference for such a field,
a weak pulse at 11.6 eV whose spectrum covers the line: the closed and the in-box
currents agree to $1.5\times10^{-8}$ of the linear response at $R_c=16$ bohr and to
$3\times10^{-13}$ at 24 bohr, and the third orders at the two radii agree to nine
digits. The orders are the model's own near the line too. What fails there is the
truncation of the series after the third order, not the closure (section 4.4).

#### 4.3 The source with the cubic replacement

In the conventions of SEP 12 (the current source of the unidirectional equation
[7]), with $n_0(z)$ the number density:

$$
J_{\rm NL}(t)=n_0(z)\,g(t)\,R[E](t),\qquad
P_{\rm NL}(t)=\epsilon_0\,\chi^{(3)}_{\rm optmat}\,n_0(z)\,E^3(t)\,w(t).
$$

$g$ is the gate of the atomic window with the edge correction of SEP 26, and $w$ the
grid's temporal collar. The atom is driven only inside the window, so the remainder
is gated. optmat's cubic term is defined on the whole lattice and is never gated.
The linear response is optmat's, through the dispersion operator.

An argon response with the cubic replacement needs an atomic window (section 5).
Without one the remainder would be ungated and without an edge term, and a current
that still rings at the end of the lattice would be cut by the collar alone.

The edge term of SEP 26 holds the current beyond the window at its taper-weighted
value. That suits a steady plasma current. A coherence that still rings when the
window ends is truncated: what it would emit later is lost, and a taper of
duration $\tau$ broadens the line by about $h/\tau$, which is 0.8 eV for the 5 fs
taper of the runs of section 3. Check 10 measures the sensitivity to the window.

What this keeps and what it gives up:

- The linear index and the Kerr coefficient are the measured ones. A run with the
  remainder switched off is the Kerr-only run of the rate route.
- The frequency dependence of the model's cubic response is discarded with $j_3$,
  including its enhancement near the model's lines. The Kerr term that replaces it
  has one coefficient at every frequency: optmat's at the grid's reference
  wavelength. The policy therefore suits fields whose content lies well below the
  first line, and even there it misses the rise of the third order with frequency
  (section 4.7).
- The fifth and higher orders, and ionisation, are the model's. Nothing rescales
  them: the scale is one.

The native policy, $J=n_0\,g\,(j_{\rm tot}-j_1)$ with no optmat cubic term, is the
source of the helium models. For argon it is a control, since the model's cubic
response is not argon's. The complement of section 4.7 is this current with the
missing share of optmat's Kerr term added.

#### 4.4 The model's first line and the scored bins

After the pulse the atom is left with a coherence between its ground state and its
excited states, and the current rings at the line frequencies until the window ends.
The parts of this ringing that are of first and third order are in $j_1$ and $j_3$
and leave the source. What stays in $R$ is not small near the line. In the run of
section 3 the spectrum of the gated $R$ has a norm of 4.25 (arbitrary units) over
0.4 to 11.27 eV and 15.7 over the 1.1 eV above, around the 11.94 eV line. The
native remainder $j_{\rm tot}-j_1$ has 5.47 and 8.0 in the same two ranges: near
the line, subtracting $j_3$ doubles the content instead of reducing it. So near its
resonances the model's response is not described by its first and third orders, and
$R$ there is close to $-j_3$ plus the model's response, which those orders miss. The
provider's record has the same sign: with a 133 nm component in a field of only
0.004 atomic units, the remainder was 19% of the third order.

The step controller scores every bin the run evolves. With the default region that
is up to $1.1\,\omega_{\max}$, the foot of the frequency window, where
$\omega_{\max}$ is the highest frequency of the grid:

| Short-wavelength limit | Scored bins end at | Below the line by |
|---|---|---|
| 110 nm | 12.40 eV | (above it) |
| 120 nm | 11.37 eV | 0.57 eV |
| 125 nm | 10.91 eV | 1.03 eV |
| 137 nm | 9.96 eV | 1.98 eV |
| 150 nm | 9.09 eV | 2.85 eV |

When the scored bins reach within about 1 eV of the line the step collapses: 0.08 mm
at 110 nm against 0.88 mm on average at 125 nm and up to 3.5 mm at 137 nm on the
full basis. On a small basis with the same lines ($l\le 3$, box 40 bohr, three
rows) the steps are 12 to 30 µm at 110 nm, 0.10 to 0.20 mm at 120 nm, 0.55 to
2.5 mm at 125 nm, and about 3 mm at 137 and 150 nm with no rejected step. The small
basis shows the same ordering of the grids as the full basis wherever both were run.
The sizes differ: 12 to 30 µm against 0.08 mm at 110 nm.

The source itself is smooth along the fibre: over 80 µm its second differences are a
few per cent of its first. These changes did not lengthen the step: scoring the band
alone (`PIController(region="band")`) at 110 nm; a 15 fs taper of the window at
110 nm; an 80 fs window with a 25 fs taper at 125 nm; the scalar carrier frame of
`Multistep` at 125 nm; and a `Multistep` order capped at 1, 2 or 3 at 125 nm (the
runs capped at 2 and 3 reproduce the default run, to $3\times10^{-11}$ and bit for
bit: the integrator stays at low order here).

**The collapse needs drive content near the line.** In one trial the field
handed to the atom was low-passed: multiplied in frequency by a $\cos^2$ roll-off
from one at 9.9 eV to zero at 10.9 eV. Everything else was unchanged: the run evolved
every bin of the 110 nm grid, the controller scored them all, and the atom's source
entered them all. The 2 cm then took 17 steps of 1.3 to 1.7 mm with none rejected,
where the same grid without the low-pass collapses to 12 to 30 µm. The exit field
agrees with the other grids' (the energy between 120 and 260 nm is 0.087 to
0.088 µJ on the small basis in all of them).

With the Kerr term kept on the whole field and a roll-off from 9.06 to 9.96 eV, on
the small basis:

| Short-wavelength limit | Without a drive band | With it |
|---|---|---|
| 110 nm | collapse, 12 to 30 µm | 16 steps, 1.4 to 1.7 mm |
| 120 nm | collapse, 0.10 to 0.20 mm | 13 steps, about 2.0 mm |
| 125 nm | 22 steps and 3 rejected | 11 steps, up to 3.0 mm |
| 137 nm | 10 steps, up to 3.3 mm | 10 steps, the same |

No step was rejected with the band. On the 125 nm grid the band changes the exit
field by $2.9\times10^{-3}$ in relative norm, a fifth of the atom's whole effect
over these 2 cm, and a narrower roll-off (9.9 to 10.4 eV) by $2.2\times10^{-3}$.
On the 110 nm grid, moving the roll-off to end at 10.4 eV changes the exit field by
$1.1\times10^{-3}$ and leaves the steps as they were. On the 137 nm grid, whose
bins end where the roll-off starts, the band changes it by $3\times10^{-4}$, which
is the noise of the comparison.

The full basis confirms it (box 80 bohr, six rows, the same roll-off, 2 cm):

| Short-wavelength limit | Basis and window | Without a drive band | With it |
|---|---|---|---|
| 110 nm | $l\le 20$, 60 fs | 0.08 mm steps | 13 steps, up to 2.2 mm, 68 min |
| 125 nm | $l\le 20$, 60 fs | 24 steps with a 1 mm cap, 115 min | 11 steps, up to 3.0 mm, 55 min |
| 125 nm | $l\le 14$, 40 fs | not run | 11 steps, up to 3.0 mm, 32 min |

No step was rejected. At 125 nm the band changes the exit field by
$2.8\times10^{-3}$, and the energy between 120 and 260 nm from 0.085 to 0.083 µJ
(0.039 µJ with the default rate). At 110 nm with the band that energy is 0.085 µJ,
and the exit field differs from the default-rate run by $1.5\times10^{-2}$, as on
the other grids. The times are for 16 cores of an AMD EPYC 9B45.

**What the trials show.** They show that the short steps come
from the atom's response to drive content above about 10 eV: removing that content
from the drive removes the limit, on every grid and on both bases, while the atom's
emission at the line and the scoring of those bins stay.

A launch field scaled down shows how the limit depends on the field's strength
(check 14: the small basis, the 110 nm grid, no drive band, 2 cm). At one tenth of
the amplitude the run takes 7 steps that double from 0.15 to 10 mm, with none
rejected, and its exit field equals the default-rate run's to $8.4\times10^{-6}$.
At 0.316 of the amplitude, a tenth of the intensity, the steps double to 5.5 mm over
the first 14.5 mm; then steps are rejected (10 of 38 trial steps) and the accepted
ones fall to between 0.07 and 0.4 mm, still falling when the run ended on its budget
of 40 calls, 0.8 mm short of the 2 cm. At the full amplitude they are 12 to 30 µm.
The limit sets in along the fibre, as content near the line builds up, and at a
tenth of the intensity the step it leaves is several times longer, nearer the
factor of ten of a term of second order in the strong field than the factor of a
hundred of one of fourth order. The run is too short to fix the factor.

**The third order of a driven line.** Check 12 measures that term on a
single atom, on the basis of section 3 with $l\le 14$ and a 40 fs record. The field
is a strong pulse $aS$ at 800 nm, 10 fs long, with a peak of 0.045 atomic units
($7\times10^{13}$ W/cm²), plus a weak pulse $bN$ of 1.5 fs at 11.6 eV whose spectrum
covers the line. The part of a current $f$ that is linear in $N$ and needs $S$ is

$$
X_f=\tfrac12\{f[aS+bN]-f[aS-bN]\}-f[bN].
$$

As norms over the record, relative to the linear response $j_1[bN]$, which is the
ringing of the line:

| | $a=0.045$ | $a=0.0142$, a tenth of the intensity |
|---|---|---|
| $X$ of the closed current $j_{\rm tot}$ | 0.97 | 1.01 |
| $X$ of the third order $j_3$ | 107 | 10.7 |
| $X$ of $j_{\rm tot}$ minus $X$ of the in-box current | $1.0\times10^{-3}$ | $3.3\times10^{-7}$ |

The strong field changes the atom's response to the component near the line by as
much as that response itself, at either strength. It removes most of it. After the
strong pulse the part of the closed current that is linear in the weak pulse is 1 to
2% of the line's free ringing at 0.045 atomic units and about a quarter of it at a
tenth of the intensity (recomputed from the records of check 12 on 2026-12-08). A
shift of the line alone would leave the size of the ringing unchanged. The likely
cause, which was not tested, is that the strong pulse ionises the excited state: it
is bound by 3.8 eV, and the pulse's ponderomotive energy is 4 eV. The third order is
the first term of the expansion of that change in the intensity. It grows through
the pulse and then stays: after the pulse it is 130 times the amplitude of the
ringing at 0.045 atomic units, and a tenth of that at a tenth of the intensity. For
the discrete model the series in the field converges at any strength; what fails is
its truncation after the third order, once that first term exceeds the response it
corrects. Here it does so a hundredfold and tenfold.

So when the drive has content near the line,
$R=j_{\rm tot}-j_1-j_3$ is $-j_3$ there to within a per cent: a term linear in that
content, about a hundred times the model's linear response at this field strength,
proportional to the intensity, and lasting to the end of the window. It is produced
by the replacement and is not a response of the model. It is consistent with two
observations: the step falls as the content near the line builds up, and the step
that remains grows as the intensity falls. A third, that subtracting $j_3$ doubles
the content of $R$ near the line in the run of section 3, has the sign this
predicts and not the size, which check 12 puts at a hundred for that field. The
native remainder near the line also holds whatever the pump's own high orders put
there, which needs no drive content near the line; its share in that run was not
separated. The native policy keeps the model's own $X$ there, which has the size of
the linear response.

This term is not the whole cause of the short steps. The complement of section 4.7
never subtracts $j_3$, and on a 110 nm grid without a drive band its step collapsed
as well. What check 12 establishes is that the replacement's source near the line is
not the model's response. What limits the step when the atom is driven near its
line, with either policy, has not been measured (Q2).

The closure is not the cause. For $bN$ alone the closed and the in-box currents
agree to $1.5\times10^{-8}$ of $j_1$. At gauge radii of 20, 28 and 36 bohr ($R_c$
of 16, 24 and 32 bohr) the third order is the same to nine digits, and $X$ of the
closed current to three.

**Below the line.** The same measurement with a weak pulse of 6 fs, 0.3 eV wide and
with no content at the line, as norms of Hann-windowed spectra relative to the
linear response of the weak pulse, at 0.045 atomic units. "The pulse's own
energies" are $\pm0.5$ eV around its carrier:

| Weak pulse at | Below the line by | $X$ of $j_{\rm tot}$, at the pulse's own energies | $X$ of $j_3$ there | $X$ of $j_{\rm tot}$ at 11.5 to 12.4 eV | $X$ of $j_3$ there |
|---|---|---|---|---|---|
| 7.5 eV | 4.4 eV | 0.15 | 0.10 | 0.03 | below $10^{-3}$ |
| 9.0 eV | 2.9 eV | 0.27 | 0.24 | 0.22 | 4.5 |
| 10.3 eV | 1.6 eV | 0.47 | 0.86 | 0.05 | below $10^{-4}$ |
| 11.0 eV | 0.9 eV | 0.56 | 4.1 | 0.03 | 1.3 |

At 9.0 eV the third order has the size of the model's response at the pulse's own
energies, and at a tenth of the intensity it reproduces it to 15% (0.0041 of
0.027). At 10.3 eV it is twice the model's response, and at 11.0 eV seven times.
These are norms. As complex spectra the third order differs from $X$ of
$j_{\rm tot}$ by 0.70, 1.05, 2.4 and 8.1 of it at the four energies, and by 0.13,
0.15, 0.58 and 1.24 at a tenth of the intensity (the review of the provider's REP 6
on 2026-12-08, repeated by the drafting agent). So at this field the orders above
the third are 0.7 of the strong field's effect on a weak wave even 4.4 eV below the
line; they are what $R$ keeps.
The 9.0 eV row has a second effect: 9.0 eV plus two photons of the strong field is
12.1 eV, so the third order of that content emits at the line, twenty times more
than the model does.

Three consequences. Drive content within about 1 eV of the line makes the
replacement's source there several to a hundred times the model's response. Content
two photons of the pump below the line (8.84 eV, 140 nm at 800 nm), which a band
that stops at 9.96 eV passes, puts a third-order term at the line that the model
does not have; it reaches the field only if the grid holds the line. And between
those, up to about 2 eV below the line, the source carries a term of the size of
the linear response while the strong pulse lasts, which the step tolerates.

What the low-pass discards is the atom's response to field components above the
cut, whatever its order. It is the part of the model that deserves least trust: the
model's line is 0.1 to 0.3 eV from argon's and has none of its fine structure. It
is also where the cubic replacement has no meaning, as measured above. The drive
band is therefore a condition for the source to be valid on a grid that holds the
line, and not only a way to a longer step.

Two rules follow, and the proposal offers both:

- **A drive band.** The atom is driven by the field below a stated photon energy,
  with a roll-off that ends at least 1 eV below the model's first line. With it a
  run of the cubic replacement is stable on a grid that reaches 110 nm. On such a
  grid the replacement's bins near the line still receive the third-order term of
  the content two pump photons below it, so they are not the model's. A
  short-wavelength limit of 125 nm or longer keeps those bins off the grid. For the
  cubic replacement the recommended configuration is therefore a drive band on a
  grid of 125 nm or longer. That reason does not apply to the complement, which
  keeps the third order: with a drive band its bins near the line hold the model's
  own response, at the model's line and not argon's. The band rule of section 5
  admits the complement with a band on a grid that holds the line, but no such run
  exists. Every complement run with a band is on the 125 nm grid, and that is its
  recommended configuration too (Q2).
- **A grid rule.** Without a drive band, the foot of the frequency window must lie
  at least 1 eV below the model's first line, which is a short-wavelength limit of
  125 nm or longer with the measured thresholds. 120 nm fails. At 125 nm the atom is
  still driven up to 10.9 eV, where the third order is two to seven times the
  model's response, and a drive band more than halves the calls there as well.

With a drive band the step that remains grows as the grid's limit moves away from
the line. The atom still emits at the line, and the controller still scores those
bins where the grid holds them.

#### 4.5 The consistency check

SEP 20's check compares the model's weak-field linear response with optmat's,
$\kappa_1(\omega)=\alpha_{\rm optmat}(\omega)/\alpha_{\rm model}(\omega)$, over the band
of its own protocol field. In the runs of section 3 its worst value is
$\kappa_1=1.085$ at 500 nm: $|\kappa_1-1|=0.085$, below the default warning bound
of 0.1, so an argon run passes the check, by a small margin. An earlier text of this
section said that such a run warns; the log of a long run of section 4.7 has no
warning. That value puts the model's response, taken from its current,
8% below optmat's, where the static polarisability of section 4.1 is 18% above the
reference. The two are different forms of the same model's response. Fitted on one
weak-field calculation at 800 nm (section 4.7), the first order of the model's
dipole gives a polarisability of 13.13 atomic units and the first order of its
current gives 10.30, against about 11.2 for argon. In an exact model the current
is the time derivative of the dipole; in this model it is not. How much of the 27%
comes from the truncation to single excitations with its non-local exchange, from
the hole energies shifted to the measured thresholds and from the spectral cut was
not measured (the provider's REP 6, Q8). The source of this route is the current, so
$\kappa_1=1.085$ is the number that describes it (Q8).

With the cubic replacement and with the complement the model's linear part never
reaches the source, so the check is a diagnostic of the model there and not a bound
on the source. With the native policy it bounds the source as for helium. The
complement's source does hold the model's third order, of which the check says
nothing until it measures $r$ (check 17). Argon has no warning bounds of its own
(decided on 2026-12-08, Q8).

#### 4.6 Cost

The cost of a run is the number of source calls times the cost of a call. A call
costs about (steps of the atomic clock) × (cost of a provider step); with the
provider's fast numerics a 60 fs window is 123,312 steps of 2.1 ms on 16 cores of an
AMD EPYC 9B45 for six rows: 4.3 minutes. The calls of section 3 took 4.5 to
4.9 minutes; the difference was not broken down. `Multistep` makes one call per
accepted or rejected step. The number of calls is the fibre length over the mean
step, which section 4.4 ties to the grid.

#### 4.7 The third order away from the pump, and a complement policy

*Added 2026-12-06, after the first review of Part III. The maintainer asked whether
the model's own third order could serve in the vacuum ultraviolet. The measurement
answers that; the policy is the drafting agent's proposal, which the maintainer
asked to pursue and chose as the route's recommended one on 2026-12-07 (Q11).
Reviewed twice on 2026-12-08 and revised (Part III).*

The TDSE route takes one Kerr coefficient from optmat, at the grid's reference
wavelength, and uses it at every frequency. optmat's own argon model is dispersive
and depends on the process; the TDSE route does not use that (section 10). Argon's
third-order response is not constant. Its second hyperpolarisability $\gamma$
(convention $d=\alpha E+\gamma E^3/6$, atomic units) rises from 1167 in the static
limit to about 1250 for the optical Kerr effect at 800 nm and to 1624 for the third
harmonic of 694.3 nm, in the fit of Shelton and Rice to measured second-harmonic
coefficients [8]. The data of that fit end shortly beyond. Coupled-cluster
calculations [9] give 2416 for the third harmonic of 488 nm.

For the term through which an 800 nm pump acts on a weak wave at 170 nm there is no
measurement. The fit of [8], applied to that process at 2.4 times the range of its
data, gives 3305. optmat's own fit of the same data, which treats the processes
apart, gives 3131 for the 170 nm wave, 5% below the fit of [8], and warns that it is
beyond its fitted range, so the reference there is uncertain by at least that.
The route's coefficient for argon is 1258 in the same units. Against the fit of [8]
the cubic replacement therefore gives that term 1.13 times too small at 400 nm,
inside the data, 1.42 times at 266 nm, at their edge, and 2.6 times at 170 nm, by
extrapolation.

The model has a frequency-dependent third order, but its size is wrong: 589 for the
Kerr effect at 800 nm, 47% of optmat's. A model truncated at single excitations is
expected to fail in this way, and the provider's manual says so. This is why the
native policy is not usable for argon (section 4.3).

**The measurement.** On a single atom, with the plan's own first and third orders
of the current (the reduced route, which is exact in the particle angular momentum
for these orders), a strong pulse at one of ten wavelengths between 2400 and 488 nm
(peak field 0.045 atomic units) and a weak 6 fs wave at one of seven photon energies
between 3.1 and 8.3 eV ($2\times10^{-4}$ atomic units). Each third-order term (the
pump's Kerr and third-harmonic terms, and the terms linear in the weak wave at its
own frequency and at that frequency plus or minus two pump photons) is fitted to an
instantaneous cubic in its own band. The fit residual is 0.2% to 1% of the term for
the Kerr rows, 0.7% to 2.5% for the third harmonics and 2% to 8% for a pump acting
on a wave. The numbers below are from fits with an exact time derivative of the
field's powers, made on 2026-12-08; the first fits took it by finite differences,
which raised a coefficient by up to 1.8% in the table (the provider's REP 6,
Part II). The model's value plus one constant, 668.9, chosen so that the Kerr value
at 800 nm equals optmat's, is then compared with two references:

- the fit of [8], $\gamma=1167\,(1+A\nu_L^2+B\nu_L^4)$ with
  $A=1.066\times10^{-10}$ cm², $B=2.033\times10^{-20}$ cm⁴ and $\nu_L^2$ the sum of
  the four squared wavenumbers, evaluated at each pulse's carrier. Its data reach
  $\nu_L^2=3\times10^9$ cm⁻². Its authors say that $A$ is common to all processes
  and $B$ is not, and that the fitted $B$ depends on the range of the data. Rows
  beyond the data are marked; there the fit is applied to a process it was not
  fitted to, at up to 3.6 times its range;
- the coupled-cluster values of [9], from the columns of its Table IX for degenerate
  four-wave mixing (called Kerr here) and for the third harmonic.

| Term | Model | Model + 668.9 | Fit of [8] | CCSD [9] |
|---|---|---|---|---|
| Kerr, 2400 nm | 520 | 1189 | 1176 | |
| Kerr, 1319 nm | 539 | 1207 | 1197 | 1212 |
| Kerr, 1064 nm | 554 | 1222 | 1214 | 1230 |
| Kerr, 800 nm | 589 | 1258 | 1254 | |
| Kerr, 694.3 nm | 616 | 1285 | 1287 | 1305 |
| Kerr, 488 nm | 744 | 1413 | 1443 | 1458 |
| Third harmonic of 1064 nm | 644 | 1313 | 1326 | 1343 |
| Third harmonic of 800 nm | 769 | 1438 | 1484 | |
| Third harmonic of 694.3 nm | 876 | 1545 | 1624 | 1626 |
| Third harmonic of 488 nm | 1544 | 2212 | 2396 (extrapolated) | 2416 |
| 800 nm pump on a 400 nm wave | 724 | 1393 | 1419 | |
| 800 nm pump on a 266 nm wave | 1022 | 1691 | 1791 (edge of the data) | |
| 800 nm pump on a 200 nm wave | 1669 | 2338 | 2498 (extrapolated) | |
| 800 nm pump on a 170 nm wave | 2656 | 3325 | 3305 (extrapolated) | |
| 800 nm pump on a 160 nm wave | 3365 | 4034 | 3745 (extrapolated) | |
| 800 nm pump on a 150 nm wave | 4574 | 5243 | 4326 (extrapolated) | |
| 800 nm pump on a 138 nm wave | 7758 | 8427 | 5295 (extrapolated) | |

The last row is from a record of check 12 (a weak pulse at 8.99 eV with particle
$l\le14$, where the other rows are from runs with $l\le4$, which gives these orders
exactly); its fit residual is 10%. One recorded term at the edge of the data is not
in the table: the third harmonic of 632.8 nm, 6.0% below the fit.

**Inside the data of [8]** the model with the one constant is within 1.1% of the
fit for the Kerr effect from 2400 to 694.3 nm and 2.1% low at 488 nm; 0.9%, 3.1% and
4.8% low for the third harmonics of 1064, 800 and 694.3 nm; 1.8% low for the 400 nm
wave; and 5.6% low for the 266 nm wave, at the edge of the data, where the third
harmonic of 632.8 nm is 6.0% low. Against [9] it is
0.4% to 3.1% low for the Kerr effect, 2.2% and 5.0% low for the third harmonics of
1064 and 694.3 nm, and 8.4% low for that of 488 nm.

**Beyond the data** every value of the fit is an extrapolation. The model with the
constant is 7.7% below it for the third harmonic of 488 nm and 6.4% below at 200 nm,
then 0.6% above at 170 nm, 7.7% above at 160 nm, 21% above at 150 nm and 59% above
at 138 nm. The curves cross near 170 nm: the agreement there is a crossing and not a
region of agreement. At 170 nm the term in $B$ is larger than the term in $A$. A
single curve in $\nu_L^2$ cannot hold near a resonance, which different processes
reach at different $\nu_L^2$ [8]. Argon's lines at 11.62 and 11.83 eV would raise
the true value above any polynomial, and the model's line at 11.94 eV raises the
model's: terms whose output lies above 9 eV rise steeply towards it and are not in
the table. The provider's REP 6 gives two sum terms just below: with the constant
they are 5% and 12% above the extrapolated fit at outputs of 8.32 and 8.84 eV.

The values do not change, to four figures, between particle $l\le4$ and $l\le14$ or
between the provider's two presets, and the gauge radius leaves the third order
unchanged to nine figures (check 12). The dipole form of the same orders gives 551,
750 and 2800 where the current form gives 589, 769 and 2656.

**The first form (every run of this proposal).** Keep the model's third order and
add what it lacks:

$$
J_{\rm NL}(t)=n_0(z)\,g(t)\,\bigl[j_{\rm tot}(t)-j_1(t)\bigr],\qquad
P_{\rm NL}(t)=(1-r)\,\epsilon_0\,\chi^{(3)}_{\rm optmat}\,n_0(z)\,E^3(t)\,w(t),
\qquad r=\frac{\gamma_{\rm model}}{\gamma_{\rm optmat}},
$$

with both coefficients those of the optical Kerr effect at the reference
wavelength: $r=588.83/1257.7=0.4682$ at 800 nm. The runs reported below declared
0.4685. The first fit gave 589.16 and so 0.4684, and the drafting agent rounded an
earlier figure to 0.4685. The declared value makes a run's Kerr coefficient at
800 nm 0.03% below optmat's. The remaining runs of the window comparison
(check 10) keep 0.4685 so that the windows stay comparable; the maintainer agreed
to that on 2026-12-08, when the ratio was thought to be 0.4684. Later runs declare
what the provider's function reports (REP 6, phase 6), expected at 0.4682. All
three values differ by less than a tenth of the tolerance of check 17. The
current is the native policy's, the
source of the helium models, for which $r$ is one within the accuracy of haCC and
the added term vanishes. At the reference wavelength the Kerr coefficient is
optmat's by construction, if the declared $r$ is right; nothing measures it yet
(check 17). Away from the reference wavelength the third order has the model's
frequency dependence, which the table tests.

**The policy: the form decided on 2026-12-08** (Q11; not implemented, and every
run reported in this proposal used the first form). The first form adds the share
$1-r$ everywhere, while the model's share exists only where the atom is used. The
two limits listed below follow from that: beyond the drive band and outside the
atomic window a wave sees $1-r$ of optmat's Kerr term. The decided form keeps
optmat's whole term on the whole field and takes the model's share out where the
atom supplies it:

$$
J_{\rm NL}(t)=n_0(z)\,g(t)\,\Bigl[j_{\rm tot}(t)-j_1(t)
-r\,\epsilon_0\,\chi^{(3)}_{\rm optmat}\,\partial_t E_{\rm d}^3(t)\Bigr],\qquad
P_{\rm NL}(t)=\epsilon_0\,\chi^{(3)}_{\rm optmat}\,n_0(z)\,E^3(t)\,w(t).
$$

- **The field.** $E_{\rm d}$ is the field handed to the atom: $E$ weighted by the
  drive band and then multiplied by the window's gate, exactly the rows passed to
  the provider. The subtracted term is the Kerr response that a model with the
  reference's coefficient times $r$ would give to those rows, in the instantaneous
  form. In a taper, where the gate is $g$, the model's share and the subtracted
  term are then the same expression and cancel as on the plateau, and a wave is
  left with optmat's whole term. Formed from the field before the gate, the
  subtracted term would leave $1-rg+rg^4$ of optmat's coefficient there, a dip to
  0.78 at $g=0.63$.
- **The gate and the edge term.** The term is subtracted from the atom's current
  where that is formed, before the gate. The gate, the edge term of SEP 26 and
  every later linear step act on the difference, so no code after that point
  changes. The edge term then holds no Kerr share of the model's, to the accuracy
  of the instantaneous form (a residual of 0.70% at 800 nm); the first form's edge
  term holds that share.
- **The derivative** is taken spectrally on the rows' lattice, where
  $E_{\rm d}^3$ vanishes with the gate at both ends.

With no drive band and on the window's plateau the source is the first form's,
apart from the collar; in the tapers the two forms differ by design. Where the atom
sees nothing, a wave's coefficient is optmat's, as with the cubic replacement: 1258
atomic units where the first form gives 669. Across the roll-off it passes from the
model's value plus the constant to optmat's. Nothing changes for a wave inside the
pass band and on the plateau, so the table above stands. This form is the drafting
agent's proposal of 2026-12-08 and has had no measurement. The cubic replacement,
which has the whole term outside the window, depends on the window as strongly as
the first form does (below), so the change is not expected to remove that
dependence.

What this changes against the cubic replacement:

- The third order is never subtracted, so with drive content near the line the
  source is the model's response, with its line at 11.94 eV where argon's are at
  11.62 and 11.83 eV, and not the remainder of an expansion that fails there
  (section 4.4). The step does not recover, though: on a 110 nm grid without a
  drive band it collapsed as it does with the cubic replacement (the trial below).
  The drive band, or a grid that ends at 125 nm, stays a condition of this policy.
- The provider computes one order, not two.
- The model's errors beyond a constant stay in the source: up to 6.0% against the
  fit inside its data, 8.4% against [9] at the third harmonic of 488 nm, more
  towards the model's line, and the line's position.
- The correction is exact only at the reference wavelength. A run whose pump moves
  far from it keeps the same constant, which the Kerr rows of the table support to
  1.1% between 2400 and 694.3 nm.
- **In the first form, with a drive band the third order is not the model's plus a
  constant near the band's edge.** The model's share comes from the low-passed field and
  the added share from the whole field. For a wave inside the pass band the coefficient
  is the model's plus the constant. Across the roll-off (137 to 124.5 nm in the runs)
  the model's share for a pump acting on that wave falls to nothing, and the coefficient
  falls to the constant alone: 669 atomic units, 0.53 of optmat's and less than the
  cubic replacement's 1258. Just inside the pass edge it is far above the extrapolated
  fits: 8427 at 138 nm, against 5295 from the fit of [8] and 4866 from optmat's own.
  Both are expected to be low there, and whether 8427 is above argon's value is not
  known. On a 125 nm grid the bins from 125 to 137 nm therefore see a coefficient that
  changes thirteenfold, and the lower end is not argon's. The 125 to 150 nm band of the
  tables below spans this change. With the form decided on 2026-12-08 the lower end is
  optmat's 1258 and the change is sevenfold.
- **In the first form, outside the atomic window the Kerr term is $(1-r)$ of
  optmat's.** The model's
  share is gated by the window and the added share is not, so the field outside the
  window sees 0.53 of optmat's Kerr term, where the cubic replacement gives the
  whole term. The window check made with the cubic replacement (check 10) therefore
  does not carry over by argument. A first number: to 2.04 m the complement with a
  40 fs window differs from the complement with a 60 fs window by 0.137 in relative
  norm, where the cubic replacement's two windows differ by 0.148. The form decided
  on 2026-12-08 gives the field outside the window the whole term (Q11).

**A trial in a propagation.** The relaunch of section 3 from 1.2 m on the 125 nm
grid with the drive band, 40 fs window and particle $l\le14$, once with the cubic
replacement and once with the complement (a patched copy of the draft's source
assembly, not an implementation). Both ran to 1.48 m with steps of 2.3 to 3.5 mm
and none rejected. The fields differ in relative norm by $3.7\times10^{-3}$ at
1.22 m, $5.5\times10^{-3}$ at 1.30 m, $1.0\times10^{-2}$ at 1.40 m and
$1.8\times10^{-2}$ at 1.48 m, where the cubic replacement differs from the rate
model by $8.7\times10^{-2}$. The energy of the complement run relative to the cubic
replacement's, over the fourteen planes from 1.22 to 1.48 m:

| Band (nm) | Smallest | Largest |
|---|---|---|
| 125 to 150 | 1.14 | 6.3 |
| 150 to 180 | 1.11 | 2.1 |
| 180 to 220 | 1.07 | 1.42 |
| 220 to 260 | 0.82 | 1.60 |
| 260 to 400 | 1.07 | 1.15 |
| above 400 | 1.000 | 1.001 |

Between 120 and 260 nm as a whole the complement run holds 1.08 to 1.35 times the
energy. These planes lie before the point of strongest compression, and the energy
in each band oscillates from plane to plane in every run, so the ranges say that
the policy changes the vacuum ultraviolet by tens of per cent and not by how much
it changes a dispersive wave. The trial ran on to the exit; what follows uses the
implementation, which reproduces it.

**The implementation in a propagation.** On 2026-12-07 the same relaunch was started
with the draft implementation
([#977](https://github.com/LupoLab/solprop/pull/977)) and the installed provider,
on 32 cores of an EPYC 7763. A first run, on the draft's commit 1678a372, agreed
with the patched trial to $3.3\times10^{-12}$ in relative norm at the first saved
plane, 2 cm from the launch, and was cancelled. The run reported here is a second
one, on the commit 6d1c97fb. It agrees with the trial to $1.2\times10^{-11}$ at its
first plane and to at most $1.0\times10^{-10}$ at every later plane, and its steps
are the trial's.
Neither commit is the head of the draft that section 5 describes; the later commits
change what is recorded and not the source. A provider call takes 114 s where the
cubic replacement takes 184 s in the same configuration, because the provider
computes one order and not two.

The second run reached the exit at 2.60 m on 2026-12-08 with no rejected step.
Energy by band at the exit, against the cubic replacement in the same configuration
and against the rate model:

| Band (nm) | Complement / cubic replacement | Rate model / complement |
|---|---|---|
| 125 to 150 | 1.03 | 0.12 |
| 150 to 180 | 0.74 | 1.02 |
| 180 to 220 | 1.32 | 0.73 |
| 220 to 260 | 0.68 | 4.5 |
| 260 to 400 | 0.87 | 2.6 |
| above 400 | 1.04 | 1.01 |

Between 120 and 260 nm as a whole the complement run holds 1.28 times the energy of
the cubic replacement's run at the exit, and the rate model's run 1.11 times. The
ratio to the cubic replacement in the 180 to 220 nm band lies between 1.29 and 1.39
at the eleven tabulated planes from 2.2 m to the exit (of 21 saved; the smallest is
1.285). Below 180 nm and from 220 to 260 nm it swings from plane to plane (150 to
180 nm: 5.7 at 2.08 m, 0.27 at 2.20 m, 4.8 at 2.56 m), so the exit values of those
bands are single samples of an oscillation, in both columns: over the last five
tabulated planes the rate model's ratio to the complement from 150 to 180 nm is
0.057, 2.07, 0.22, 0.68 and 1.02.

The exit fields of the two policies differ by 0.45 in relative norm, most of it a
delay: the moduli of the two spectra differ by 0.072, and after the best constant
phase ($-0.19$ rad) and delay ($-296$ as) the difference is 0.094. For scale, the
complement differs from the rate model by 0.81 and the cubic replacement by 0.69.
All of this is with a 40 fs window, which check 10 finds is not converged for the
exit field: with the cubic replacement the 40 and 60 fs windows differ by 0.165 in
the moduli and by 0.234 after the best phase and delay. On those two measures the
difference between the policies is smaller than the effect of the window. Only the
delay between the policies exceeds it.

The same trial on a 110 nm grid without a drive band, from its own parent run at
1.2 m: five steps of 0.84 mm, then 0.2 to 0.3 mm, and after 7 mm a step of 0.05 mm,
with 4 of 59 steps rejected in 9 mm. The cubic replacement's 0.08 mm on that grid
was measured from 1.5 m (section 3), and no run of it from 1.2 m exists, so the two
step records are not like for like. The cause was not measured for this policy. It
cannot be the term that the replacement leaves in its source, since the complement
never subtracts the third order. That third order is the first term of the line's
response to the strong field, and the complement keeps that response whole (Q2).

### 5. Proposed interface

The declaration is that of the draft implementations.

```text
from solprop.nonlinear.tdse import TDCISBasis, TDSEGasResponse, TDSECalibration

basis = TDCISBasis(
    "experimental_holes",      # or "hf"
    radial_edges, radial_orders,   # m, element orders
    angular_order,             # largest l of the promoted electron
    scaling_radius, scaling_angle, infinite_order, decay,   # irECS
    gauge_radius,              # m
    cut_energy,                # J
    max_step_au,
    source="...",
)
response = TDSEGasResponse(
    "argon", basis, max_atomic_step, "optmat_complement", 1.0, calibration,
    sampling, model="tdcis", atomic_window=TDSEAtomicWindow(duration=60e-15),
    drive_band=TDSEDriveBand(137e-9, 124.5e-9), cubic_ratio=0.4682,
)
prop_capillary(radius, length, "Ar", pressure, ..., tdse=response,
               wavelength_limits=(125e-9, 4e-6))
```

- `TDCISBasis` is a frozen record beside `HaccBasis`, with its own identity kind. In the
  draft `preset` admits only `None`. Decided on 2026-12-08 (Q3): it also admits the
  identity of a provider argon preset, as `HaccBasis` does for helium. The binding
  checks the identity and the numerical fields against the provider's preset. Unlike a
  helium preset, an argon preset does not make the record qualified. Phase 7 of the
  provider's REP 6 is to qualify its presets for the source of the complement under a
  drive band, within a stated validity. Once it has passed and a provider release
  carries it, the basis record of a complement run with a drive band inside that
  validity may carry the provider's qualification. The validity limits the march of the
  atom to 90 fs. It takes an atomic window shorter than that as inside it by argument,
  and no ladder of that phase runs a tapered field; check 10 compares windows in a
  propagation. A run with the cubic replacement or without a drive band stays labelled
  research, and so does the route itself (section 11). That phase may move a preset,
  which then has a new identity: for the binding it is a new preset, and a configuration
  that names the old identity is refused with a message that names the new one. Not
  implemented (Phase 2).
- `TDSEGasResponse` admits `model="tdcis"` with `target="argon"`. `kerr_model` is
  `"optmat_complement"` (recommended), `"optmat_cubic"` or `"tdse_native"`;
  `"tdse_shadow"` is refused. `remainder_scale` must be 1.0. An atomic window is
  admitted with every policy, and the cubic replacement requires one (section 4.3).
  The draft implementation still admits a cubic replacement without a window;
  Phase 2 adds the refusal. The complement does not require one: without a window
  its current is cut by the collar alone, as the native policy's is, and the
  question of the Kerr share outside the window (Q11) does not arise. Every run of
  this proposal used a window, and none without one exists. The complement is a
  policy of argon TDCIS alone: the draft refuses it for `model="sae"` and
  `model="hacc"`.
- The fill must be optmat's argon alone.
- The cubic replacement needs the closure, so the velocity gauge is refused with it
  when the response is declared. A gauge radius too small for the closure is refused
  when the plans are built, after the model is prepared and the consistency check
  has run. Phase 2 moves that refusal to the declaration if the rule can be stated
  from the record alone.
- The descriptor's schema version rises to 6, `solprop.tdse-descriptor.v6`, with a
  new basis kind and two new response fields, `drive_band` and `cubic_ratio`
  (below). The first draft kept version 5 with one optional key, so that every
  existing descriptor kept its identity. By the maintainer's decisions of
  2026-12-07 both fields are recorded whether set or not, and every existing
  identity changes with them. On the version, the maintainer said on 2026-12-07
  that resuming across versions is not needed and asked why the tag should not
  change. The drafting agent then proposed version 6 with no reading of earlier
  descriptors, as ADR-051 asks of a change that moves an identity, and made the
  change in the draft on 2026-12-08 after an instruction to continue. The maintainer
  confirmed version 6 later that day (Q9). In the draft a record without either key
  is refused and a version-5 descriptor is not read. Results files of earlier
  versions are read as before: opening one never rebuilds a descriptor.
- `TDSEExecution(hacc_cache=...)` is refused for argon.
- The archive, the call budget with its terminal checkpoint, the resume rules and the
  row rules are those of haCC.

The drive band was added to the draft implementation on 6 December, after this
proposal was first written and before its review. The band rule is not implemented.

- **The drive band.** A frozen record on the response,
  `TDSEDriveBand(pass_wavelength, stop_wavelength)`, both in metres: field components
  at wavelengths longer than `pass_wavelength` reach the atom whole, those shorter
  than `stop_wavelength` do not reach it, and the weight between them is a $\cos^2$
  roll-off in frequency. `TDSEGasResponse(..., drive_band=None)` keeps today's
  behaviour. The band is part of the response's identity and is written to the
  archive. It is recorded whether set or not (the maintainer's decision of
  2026-12-07; the first draft recorded it only when set, to keep the identities of
  responses without one). It is admitted with the cubic replacement and the
  complement, and not with the native policy, whose whole cubic response would come
  from the filtered field. It acts on the field handed to the atom and on nothing
  else: the Kerr term of the cubic replacement and of the complement is formed from
  the whole field, the share that the complement subtracts inside the gate is
  formed from the field handed to the atom, and the source enters every bin. The
  weak-field consistency check does not apply the band; it drives the atom with its own
  protocol field. `pass_wavelength` must be shorter than the grid's reference
  wavelength, or the run is refused at translation, where the grid is first known.
  The name and the choice of wavelengths over photon energies were decided on
  2026-12-08 (Q7).
- **The complement.** `kerr_model="optmat_complement"` with a declared
  `cubic_ratio` $r$, as drafted in
  [#977](https://github.com/LupoLab/solprop/pull/977): the source of section 4.7
  in its first form. The form decided on 2026-12-08 replaces it in that pull
  request before it is merged, so that no merged version carries the first form.
  The ratio is required for this policy, must lie strictly between 0 and 1, and is
  refused for every other policy. The provider is asked for the first order alone,
  so the velocity gauge is admitted, as for the native policy. A drive band is
  admitted.
  By the maintainer's decision of 2026-12-07 the ratio is recorded in every TDSE
  descriptor and run record whether set or not, as the contributor rules ask of a
  new configuration field. Every TDSE descriptor identity and resume key therefore
  changes with the version that adds it, helium's included, and the change is listed
  as a break (section 9). The drive band follows the same rule. In the draft $r$ is
  a declared number that nothing measures. The maintainer agreed on 2026-12-07 to
  the drafting agent's proposal that the provider report the model's Kerr
  coefficient and that the consistency check measure $r$ from it and compare it
  with the declared value (Q11). On 2026-12-08 the maintainer decided that the
  provider builds this as phase 6 of its REP 6, after that REP's acceptance, and
  that a run whose declared ratio disagrees with the measured one is refused, with
  an override. Not implemented (check 17, Phase 3).
- **The band rule.** At run start solprop compares the model's first line with the
  stop of the drive band, or with the foot of the frequency window when there is no
  drive band. With every policy the behaviour is a refusal with an explicit
  override, and the message names both energies and the drive band that would
  satisfy the rule (Q1). The maintainer agreed to it for the cubic replacement on
  2026-12-07 and for the complement and the native policy on 2026-12-08. For those
  two the reason differs, and is the proposal's: their source near the line is the
  model's own response, but the complement's step collapsed on a 110 nm grid
  without a band (section 4.7), the native source is the complement's without its
  constant, and the model's line is not argon's. An earlier text proposed a warning
  for the native policy.
  The line energy comes from a table in solprop keyed by the thresholds option,
  until the provider reports it (Q4; pyroraptor issue 81).

### 6. Implementation strategies

- **Layers.** The record is physics (`nonlinear/tdse.py`), the descriptor and the
  material rule are translation, the source assembly is in the backends'
  shared TDSE source, and the provider binding is in the driver. The draft
  implementation follows this. The band rule belongs to translation, where the grid
  and the response first meet.
- **Kernel contract.** Unchanged. The argon source enters through the existing
  TDSE source stage; the frozen tables of `tests/backends/test_driver.py` do not
  change.
- **Backends.** The source is assembled above the kernels, so `numpy_ref` and the
  native CPU build run it through the same code, as for helium (SEP 49). Parity is
  shown by the test of section 7, not assumed.
- **Options for the cubic orders.** (a) Ask the provider for $j_1$ and $j_3$
  (chosen: they are orders of the same discrete model, equal to those of the closed
  current under the condition of section 4.2, and the provider computes them on a
  truncated record at a small extra cost). (b) Estimate them in solprop
  from extra weak rows by Richardson extrapolation: more rows per call, and an error
  that depends on the field. (c) Subtract optmat's cubic response from the native
  source: wrong by the difference between the model's cubic response and argon's.
  The complement needs $j_1$ alone, from the same route.
- **Options for the complement's ratio.** (a) Declared and recorded, with nothing
  measuring it (the draft). (b) Declared, and measured at run start by the
  consistency check from a coefficient that the provider reports, with a tolerance
  between the two (agreed on 2026-12-07; check 17). It needs a provider feature
  that is designed in the provider's REP 6, phase 6, and not built. (c) Measured
  and used with no declaration: the identity of
  the response would then hold a computed number, and two bases would give two
  sources from one declaration.
- **Options for the drive band.** (a) Weight the lab-frame spectrum before the
  nodal fields of the atom are synthesised, and synthesise the whole field as well
  for the Kerr term (recommended: one more synthesis per evaluation, which is
  negligible beside a call). (b) Filter in time on the atomic lattice: the same
  result with a kernel that must be built per grid. (c) Ask the provider to filter:
  it would hide a propagation choice inside the atom.
- **Options for the band rule.** (a) A warning from a table of line energies. (b) A
  refusal with an override, from the same table (decided for every policy on
  2026-12-08; Q1). (c) Removing the line from
  the source in solprop with a notch: this changes the source and is rejected
  (section 10).
- **Cost in time and memory.** Section 4.6. Peak memory of a call is 0.54 GiB with
  the provider's fast numerics; solprop adds the rows' samples.
- **Cost in lines.** The draft of #969 is 2,450 lines added and 328 removed at
  8030b597, the drive band and the version-6 schema included, and #977 adds 755 and
  removes 107 at e8f5a32f; more than half of the added lines of each are tests.
  The band rule, the two refusals of section 5 and the installed-provider tests are
  estimated at 150 lines of code and 500 of tests. The measured ratio (check 17)
  is not estimated.
- **Dependencies.** None new, but the minimum provider version of the `tdse` extra rises
  to the first release that has the argon closure and the orders on a truncated record.
  Those are on the provider's main branch, unreleased, and its REP 6 describes them.
  Decided on 2026-12-08 (Q10): the minimum is the first provider release with phase 6 of
  that REP. The measured ratio (check 17) needs a further provider feature, the model's
  Kerr coefficient as a reported number, which is phase 6 of the provider's REP 6:
  designed there, with its tolerance, and not built. With that phase the provider
  renames the flag by which the binding learns that the closure ran
  (`total_current_qualified` becomes `total_current_closed`, decided there on
  2026-12-08), so the binding and the minimum version change together.

### 7. Verification and validation

Each check names its quantity and what sets its tolerance.

1. **Declaration and assembly with a fake provider** (present in the drafts, for
   each of the three policies): the refusals of section 5, the identity, the
   descriptor, and the assembled source against a closed form. Tolerance: rounding
   of the sums. Check 18 says what the closed form is for the complement.
2. **Source against the single-atom calculation.** With an installed provider and a
   small basis, the rows a run requests, evaluated directly, reproduce the source of
   the run. Tolerance: rounding, since the path is the same.
3. **Order of the remainder.** The whole field is multiplied by one factor, at
   three scales $\lambda$, $\lambda/2$ and $\lambda/4$. The gated remainder scales
   as $\lambda^5$, on the whole band and, separately, on the bins within 1 eV of
   the model's first line, with and without a drive band. Tolerance: the
   seventh-order share, measured from the third scale. The scales are chosen weak
   enough that this share is below one tenth on both sets of bins (a chosen bound:
   it keeps the fifth order the leading term of what is measured). There is a
   floor. The total current is the closed one and $j_1$ and $j_3$ are in-box
   orders, so the remainder keeps their differences, which scale as $\lambda$ and
   $\lambda^3$ (for the first order near the line, $1.5\times10^{-8}$ of $j_1$,
   check 12), and the rounding of the subtraction. A set of bins on which the
   remainder at the smallest scale is within ten times that floor is reported and
   not scored. If no scale meets both conditions near the line, the check is made
   on the whole band and that is reported.

   The remainder has no term of third order at any field: the series converges
   for the discrete model (section 4.4), and under one factor for the whole field
   what is left after the first and third orders begins at the fifth. Section 4.4
   measures something else near the line: a weak pulse held fixed and the strong
   pulse varied, at the working field, where the truncation after the third order
   fails. That is a statement about the size of the field. At the working field,
   without a drive band on a grid that holds the line, the remainder near the
   line is therefore not expected to scale as $\lambda^5$; check 12 reports it,
   and it is not a failure of this check, which is made at weak scales. An
   earlier text called it a share of third order and an expected failure.

   With the complement the gated current $j_{\rm tot}-j_1$ is of third order: it
   scales as $\lambda^3$, and the tolerance is its fifth-order share, measured from
   the third scale, with the same rule for the scales and the first-order
   difference as the floor. Not run for either policy.
4. **Remainder off.** With the source of the atom replaced by zero the run equals
   the rate-free (Kerr-only) run. This tests the assembly and the call path, not the
   atom. Tolerance: rounding. First number, on the small
   basis at 125 nm over 2 cm, with the atom called and its remainder replaced by
   zero: the exit fields differ by $8\times10^{-17}$ in relative norm, with the same
   ten steps. With the complement and the atom's current $j_{\rm tot}-j_1$ replaced
   by zero the run is not the Kerr-only run. In the first form it equals a Kerr-only
   run whose coefficient is $1-r$ of optmat's. In the decided form the subtracted
   term stays: for a field on the window's plateau and inside the pass band the run
   again equals the Kerr-only run with $1-r$, and for a field outside the window it
   equals the Kerr-only run itself. Tolerance: rounding, with the field's content
   in the tapers and beyond the pass edge bounded in the test. Not run for the
   complement.
5. **Weak field.** At one hundredth of the pulse energy the argon run and the
   Kerr-only run agree. Tolerance: the controller's, since the remainder falls by
   $10^{5}$ where the cubic term falls by $10^{3}$. First number, on the small
   basis at 125 nm over 2 cm: the exit fields differ by $2.5\times10^{-7}$ in
   relative norm, with seven steps in each run. With the complement the two runs
   differ at third order by the model's dispersion, so its check uses a weak
   narrow-band field at the reference wavelength, where the complement's third order
   is optmat's if $r$ is right. Tolerance: the controller's, plus the residual of
   the fit that gives the model's Kerr coefficient there (0.2% to 1% of the Kerr
   term, section 4.7). Not run for the complement.
6. **Relaunch.** A default-rate relaunch reproduces its parent at the exit plane
   (measured: $4.7\times10^{-5}$ over 2 cm at `rtol=1e-3`). Tolerance: the
   controller's.
7. **Source work.** The work the source does on the field, per call and summed
   (SEP 12, section 4.9), is compared with the change of the pulse energy after the
   linear loss, the collars and the flux out of the retained band are accounted
   for. Tolerance: the energy error of the default-rate relaunch against its parent
   over the same distance (check 6). The sign of the work is reported and is not a
   criterion. With either hybrid policy the source is not the atom's whole
   response, a reactive bound response returns energy for a time, and with a drive
   band the atom is not driven by the whole field against which the work is
   measured. The work is also reported for the bins within 1 eV of the line. An
   earlier text required work that is never positive, which could reject a correct
   source.
8. **Backend parity.** `numpy_ref` and the native CPU build agree on a ten-step run
   with the fake provider and on one with an installed provider. Tolerance:
   summation bounds, as for helium.
9. **Step record.** Accepted and rejected steps at short-wavelength limits of 110,
   120, 125, 137 and 150 nm on the small basis, with and without a drive band, and
   at 110 nm with a drive band and at 125 nm on the full basis, recorded in Part II.
   It is a measurement, and the rules of section 4.4 were fitted to it: the 1 eV
   margin passes at 1.03 eV and fails at 0.57 eV, and the stop of the band was tried
   1.04, 1.54 and 1.98 eV below the line, all on one case at one tolerance, pulse
   energy and pressure. Criterion for Phase 4, set before its runs: a rule holds on
   a second case (another pulse energy or pressure) if no step is rejected and the
   mean step is at least half of the mean step on a 150 nm grid.
10. **Sensitivity of a propagated result** to the atomic window (40, 60 and 80 fs),
    the box (80 against 120 bohr), the number of rows, the stop of the drive band
    and the provider's largest numerical terms (its infinite order 16 against 24,
    its gauge radius 20 against 28 bohr, its spectral cut and step, Hartree-Fock
    against measured thresholds), at one exit plane. Two measures: the relative norm
    of the change of the exit field, and the change of the energy between 120 and
    260 nm, which is where the use case looks. Criterion for the Phase 4 runs, set
    before them: a sensitivity is acceptable when it is below one fifth of the
    difference between the argon run and the default-rate run on the same measure;
    the others are reported as the route's stated accuracy. The first numbers below
    were measured before this criterion was written. Against it, with the atom
    against the default rate at $1.5\times10^{-2}$: the 40 fs window
    ($3.0\times10^{-3}$) is at the limit and the drive band ($2.8\times10^{-3}$)
    just inside it. First numbers, as the relative norm of the change of the exit
    field. On the small basis at 125 nm: a 40 fs window
    $2.4\times10^{-3}$, a 30 fs window $4.0\times10^{-3}$, an 80 fs window with a
    25 fs taper $7.9\times10^{-4}$, a step cap $4.6\times10^{-4}$ (the integration
    noise of the comparison). On the full basis at 137 nm: a 40 fs window
    $3.0\times10^{-3}$ for 31% less time, and $l\le 14$ in place of $l\le 20$
    $2.4\times10^{-4}$ for 16% less time.

    Over the whole relaunch the window matters more. On 2026-12-08, on the box
    and rows of section 3 with $l\le14$ at 125 nm, with the drive band and the
    cubic replacement, from 1.2 m to the exit at 2.60 m, a 40 fs window against a
    60 fs window changes the field by $1.4\times10^{-2}$ at 1.40 m,
    $9.0\times10^{-2}$ at 1.80 m, 0.19 at 2.20 m and 0.24 at the exit. It is not a
    phase or a delay: the moduli of the two spectra differ by 0.16, and after the
    best constant phase and delay the difference is still 0.23. The run differs
    from the default-rate run by 0.69, so on the field the 40 fs window fails the
    criterion (one fifth is 0.14).

    On the energy between 120 and 260 nm it passes at the exit, where the two
    windows differ by 0.2% and the run differs from the default-rate run by 11%. It
    fails at 2.52 m, where the argon run and the default-rate run differ by only
    0.11% and the two windows by 0.14%: before that plane the argon run holds more
    energy in the band than the default-rate run, and after it less, so the
    criterion's denominator passes through zero. A pass at one plane is therefore
    not a pass, and the criterion needs a denominator that does not vanish, such as
    the largest difference over the planes; that is left to Phase 4. By band the
    two windows differ at the exit by 5.6% from 125 to 150 nm, 0.9% from 150 to
    180 nm and 0.4% above 180 nm; the largest differences over all planes are 9.5%,
    3% and 0.4%.

    The difference between the two policies that is not a delay (0.072 in the
    moduli, 0.094 after phase and delay; section 4.7) is smaller than this effect of
    the window on the same measures (0.165 and 0.234). What the shorter window
    removes was not analysed, and whether 60 fs is converged is not known: runs with
    the complement at 60 and 80 fs were started for it and are not finished. To
    2.04 m the complement's 40 and 60 fs windows differ by 0.137.
11. **The drive band.** With a fake provider: a band that passes every bin of the
    grid reproduces the run without a band; the field the atom receives equals the
    weighted spectrum's synthesis; the Kerr term is unchanged by the band.
    Tolerance for one evaluation: a rounding bound, fixed before the comparison
    from the transform length (a matched computation, SEP 25). Tolerance for whole
    runs: an accuracy envelope. A TDSE run is adaptive and refuses a prescribed
    schedule, so two runs are not a matched computation; the run with the band is
    held to the envelope of the run without, set from a run at a hundredth of the
    tolerance, and a band that removes part of the drive must leave it by decades.
    Agreement of bits is not required of a band that is set: an earlier text asked
    for it. A response with no drive band is the feature left off, and that the
    atom then receives the whole field unchanged is exact. The draft tests of #969
    compare an all-pass band by bits, which holds there because a weight of one is
    an exact multiplication on the same path; Phase 1 brings both comparisons to
    these tolerances.
12. **Orders near the line.** On a single atom, for a strong 800 nm pulse plus a
    weak pulse at the model's first line, at gauge radii of 20, 28 and 36 bohr: the
    closed against the in-box current for the weak pulse alone, and the part of the
    closed current, of the in-box current and of $j_3$ that is linear in the weak
    pulse and needs the strong one, at two strengths of the strong pulse. Tolerance
    for the first, on the measured quantity's own scale (the difference over the
    linear response): $1.6\times10^{-6}$. That figure is the provider's difference
    above the threshold, which is relative to a third order, and it is taken here
    as a size only. Run on the basis of section 3 with
    $l\le 14$ (7.5 minutes a call of six rows on 16 cores of an AMD EPYC 7763): the
    first is $1.5\times10^{-8}$ and $3\times10^{-13}$ of the linear response; the
    second is the table of section 4.4.
13. **Ionisation against the rate model.** On a single atom and the on-axis field of
    section 3: the ionised fraction of the TDCIS model against the default rate's.
    No tolerance: the number says how much of the atom's effect on the run is
    ionisation and how much is bound response. Not run.
14. **A scaled launch field.** The relaunch of section 3 with the launch field
    multiplied by a real factor below one, on a grid that holds the line and without
    a drive band. A response of low order in the whole field keeps its share of the
    field under the scaling; one of fifth order falls with the fourth power of the
    factor. The step record says which limits the step. No tolerance: a diagnostic
    of which order limits the step. Run on the small basis at factors of 0.1 and
    0.316 (section 4.4).

15. **The third order against references** (section 4.7). The model's third-order
    terms, with the one constant of the complement, against the fit of [8] and the
    table of [9]. Criterion, proposed after the measurement and before the decision
    on Q11, so it was not a test: within 3% up to the third harmonic of the
    reference wavelength and within 10% for every term whose output lies below 9 eV
    and whose reference is not an extrapolation. The single-atom runs finished in
    the night of 6 to 7 December 2026. Against the fit of [8] the first fits met
    it, by 0.1 of a percentage point at the third harmonic of 800 nm (2.9%). The
    refitted numbers of section 4.7 miss it by the same 0.1 at that term (3.1%).
    Against [9] neither meets it: the Kerr effect at 488 nm is 3.1% low.
16. **The complement in a propagation.** The trial of section 4.7 against the cubic
    replacement, by band; the same on a 110 nm grid without a drive band, for the
    step record. No tolerance: these say what the policy changes and whether it
    needs a band. Run on 2026-12-07 to 1.48 m: the numbers of section 4.7. It needs
    the band or the 125 nm limit. Run through the point of compression to the exit
    with the draft implementation on 2026-12-08: the exit table of section 4.7,
    against the cubic replacement and the rate model.
17. **The measured ratio.** At run start with the complement, the consistency check
    forms $r$ from the model's Kerr coefficient at the reference wavelength, as the
    provider reports it, and optmat's, and compares it with the declared
    `cubic_ratio`. Tolerance, chosen: the `residual` that the call returns,
    relative to $r$. The residual is the misfit of an instantaneous cubic over the
    band of the provider's protocol, 0.70% at 800 nm in its record. It is not the
    numerical uncertainty of the coefficient, which is near $10^{-5}$. It serves as
    the tolerance because one coefficient describes the model's Kerr term across a
    pulse's band no better than that. A ratio taken at another pump wavelength of
    the provider's record is 4% or more away and is refused. A ratio inside the
    tolerance changes the Kerr coefficient at the reference wavelength by at most
    the residual times $r$, 0.33% of optmat's. The coefficient is computed on the
    run's own basis, so no spread over bases enters. A run outside the tolerance
    is refused, with an explicit override; the message gives both ratios and the
    residual (decided on 2026-12-08). The call costs an estimated one to three
    minutes on 16 cores at the start of a run, after about 20 s to prepare the
    model. The provider's side is designed in its REP 6, phase 6. Not implemented.
18. **The complement's source against a closed form.** With a fake provider whose
    current is a known function of the field. For the first form, present in the
    draft: the assembled source equals $n_0\,g\,(j_{\rm tot}-j_1)$ with its edge
    term, the polarisation equals $1-r$ of the Kerr term of the whole field, with
    and without a drive band, and the provider is asked for one order. For the
    form decided on 2026-12-08, which replaces it:
    - *The closed form.* The current before the gate is
      $j_{\rm tot}-j_1-r\,\epsilon_0\chi^{(3)}\partial_tE_{\rm d}^3$, with
      $E_{\rm d}$ the rows passed to the provider; the gate and the edge term act
      on that difference; the polarisation is the whole Kerr term of the whole
      field; and the provider is asked for one order.
    - *An instantaneous atom.* The fake provider returns $j_1$ plus
      $r\,\epsilon_0\chi^{(3)}\partial_tx^3$ for the rows $x$ it receives, the
      derivative taken by the test's own code. The atom's part of the source is
      then zero and the source is the Kerr-only source. The field has content in a
      taper of the window and across the band's roll-off, so the test fails if
      $E_{\rm d}$ is taken before the gate or the band, or if the edge term leaves
      the subtracted term out.
    - *The first form recovered.* With no atomic window, no drive band and a field
      that vanishes on the collar, the source equals the native policy's source
      plus $1-r$ of the Kerr-only source.

    Tolerance for each: rounding of the sums, counted in the test. The decided
    form is not implemented.

Benchmarks to record: seconds per call and calls per centimetre, with the hardware
named by model. Tests stay on a small basis and ten steps; the full-basis numbers are
campaign records.

### 8. Documentation

The manual page [TDSE response](../../../guide/media/tdse.md) carries the section
"Argon TDCIS" from the draft implementation, with a runnable example, the limits and
the grid rule with its measurements. The draft of #977 adds the section "The cubic
complement": the source, the reference comparison inside and beyond the data, and
what the policy leaves out. The page gains the band rule's message, the controls and
the measured ratio when they exist. Every new public name has a docstring. No
tutorial is proposed until the route has a qualified configuration.

### 9. Compatibility and impact

- **A break.** The TDSE descriptor schema rises to version 6. `drive_band` and
  `cubic_ratio` are recorded for every TDSE response, set or not, and both keys are
  required. Every TDSE descriptor identity and resume key changes, those of helium
  haCC and of the single-active-electron model included, so a TDSE run started by
  an earlier version cannot be resumed by this one. A version-5 descriptor is
  refused, with no compatibility layer (ADR-051). Results files of earlier versions
  are still read. The draft lists the break in
  `changelog.d/tdse-response-fields-recorded.breaking.md`.
- The sources of helium haCC and single-active-electron responses are not changed.
- The material rule has the identifier `tdse-helium` in the draft, although it now
  admits argon with the argon model. Decided by the maintainer on 2026-12-08 (Q9):
  it is renamed `tdse-target-gas` in Phase 2. The identifier appears in refusal
  messages and in the capability list.
- The archive gains a family for the TDCIS basis and reuses the haCC serialisers.
- The minimum provider version rises (section 6).
- No default changes. Luna.jl has no such route, so there is no difference to
  record.

### 10. Alternatives considered

- **Amending SEP 20.** It is Final, and a Final SEP is a historical record.
- **The native policy as the default.** Simpler, and its first steps at 110 nm were
  longer than the cubic replacement's (section 3; three steps, not a steady value).
  Its Kerr response is the model's, which is not argon's, so the soliton dynamics of
  the run would be those of a different gas. The complement of section 4.7 is the
  native current with the missing part of the Kerr term added.
- **A cubic replacement with a dispersive Kerr term.** solprop has optmat's
  dispersive, process-aware third order as `DispersiveKerrResponse` (SEP 6), and
  SEP 6 names its use as a cubic policy of the TDSE coupling as later work. It would
  give the replacement the dispersion of the reference data in place of the
  model's. It is not proposed here, for reasons that are the drafting agent's and
  that the maintainer has not weighed. SEP 6 puts argon's leg bound at 215.9 nm and
  its band edge at 189.4 nm. Beyond the first it holds each such leg at the bound,
  which gives a lower bound on $\gamma$; beyond the second it uses the same bounded
  evaluation, labels it best effort and says that no off-resonant model is valid.
  For an 800 nm pump on a 170 nm wave that is about 2200 atomic units (the fit of
  [8] with the 170 nm legs held at 215.9 nm; optmat's own polynomial was not
  evaluated there), 1.8 times this route's constant and flat below 215.9 nm,
  against 3325 for the complement and 3305 for the extrapolated fit. It
  would still subtract the model's third order, which keeps the two orders per call
  and the source that is not the model's response near the line (section 4.4). And
  its composition with the TDSE coupling is not designed. In its favour: inside the
  fitted range its third order rests on measurements, where the complement's rests
  on the model and one constant, tested only by the table of section 4.7. Decided
  by the maintainer on 2026-12-08: it is not part of this SEP, and
  [#983](https://github.com/LupoLab/solprop/issues/983) records it as later work
  of SEP 6 (Q11).
- **`tdse_shadow`.** It rescales a single-electron model's remainder; a whole-atom
  current has nothing to rescale.
- **Removing the line from the source** with a notch or a low-pass on the atom's
  current. This discards what the atom emits near the line, which the model does
  compute, and it was not needed: the low-pass that works is on the drive, and the
  atom's emission stays whole.
- **The grid rule alone.** It works from 125 nm, at more than twice the calls of the
  same grid with a drive band, and it gives up the band below 125 nm, where the atom
  feeds energy.
- **Changing the controller or the integrator for this route.** Scoring the band
  alone, a lower order and the carrier frame were measured and did not help
  (section 4.4). An integrator that treats the resonant part implicitly is a larger
  piece of work and belongs to its own proposal; Q2 is not pursued.

### 11. Phases

1. **Declaration, binding, source, drive band and schema.** The draft
   implementation of #969 as it stands at 8030b597, with version 6 of the
   descriptor schema, and the complement drafted in #977 at e8f5a32f. The
   maintainer decided on 2026-12-08 that the two pull requests are adopted under
   their own branch names (Q5). #977 takes the complement's decided form (Q11,
   section 4.7) before it is merged, and brings the all-pass comparisons of
   check 11 to their tolerances. Verifies checks 1, 8, 11 and 18 (fake
   provider).
2. **Installed-provider tests and controls.** Checks 2 to 7 and 14 on a small basis,
   for the complement and the cubic replacement, the two refusals of section 5, the
   provider's argon presets by name (Q3), the rule's new name (Q9), and the minimum
   provider version (Q10).
3. **The band rule and the measured ratio.** The rule with its refusal for every
   policy (Q1), the line energy from a table in solprop (Q4), check 13 on a single atom,
   check 12 as a provider-side research script, and check 17 once the provider has
   built phase 6 of its REP 6 (Q10, Q11).
4. **Demonstration and cost record.** A full-basis segment with checks 9 and 10 and
   the benchmarks, reported with its cost, run with the complement in its decided
   form. The window comparison of check 10 (40, 60 and 80 fs) is run again with
   that form; the runs of the first form are kept as its record. The cubic
   replacement is not run again: it keeps its tests and the runs of this proposal
   (decided on 2026-12-08). The manual section is brought up to date.

Checks 12 and 14 to 16 were run for this proposal and are reported in sections 4.4
and 4.7. Checks 15 and 16 belong to no phase.

The route stays at research status at Final. Qualification is not a phase of this
SEP.

### 12. Open questions

SEP 0 asks that each question be resolved or deferred to a named phase before
acceptance. State on 2026-12-08:

- decided by the maintainer: Q1 to Q5 and Q7 to Q11;
- carried by a phase: Q6 (Phase 4).

- **Q1. Warn or refuse.** Should a run with the cubic replacement whose atom is
  driven within 1 eV of the line warn or refuse? The first draft proposed a warning.
  Check 12 has since shown that the source is then dominated near the line by a term
  that is not the model's response (section 4.4), so such a run is wrong there and
  not only slow. Proposed now: refuse, with an explicit override for studies of the
  line, and name in the message the drive band that satisfies the rule. With the
  native policy, which keeps the model's own response, warn. The maintainer agreed
  to the refusal with an override for the cubic replacement on 2026-12-07, and on
  2026-12-08 agreed that the complement gets the same refusal. Decided for those
  two; the reasons section 5 gives for the complement are the proposal's. On
  2026-12-08 the maintainer also decided that the native policy gets the same
  refusal and not a warning: one rule for every policy. None of it is implemented
  (Phase 3).
- **Q2. What limits the step.** Answered in part. With drive content near the line
  the cubic replacement leaves the third order of the driven line in its source
  (section 4.4), and that source is then not the model's response. This is not the
  whole answer for the step: the complement never subtracts the third order, and
  its step collapsed on the 110 nm grid without a band as well (section 4.7; that
  run starts at 1.2 m and the replacement's at 1.5 m). Ruled out by measurement,
  for the cubic replacement: the gate's truncation of the ringing, the integrator's
  order and the closure. Open: what limits the step when the atom is driven near
  its line, and whether the step that remains with a drive band on a wide grid
  (2.2 mm at 110 nm against 3.0 mm at 125 nm on the full basis) is the scoring of
  the atom's own emission at the line. Decided by the maintainer on 2026-12-08:
  not pursued. The use case needs no grid below 125 nm, and the supported
  configuration is that grid limit with a drive band. What limits the step on a
  wider grid stays unknown and is outside this SEP; an earlier text proposed a step
  record on a 110 nm grid for Phase 4, which is withdrawn.
- **Q3. Provider presets.** Should `TDCISBasis` accept the provider's research
  presets by name, with their identities checked, while they are single rungs on
  one field? Decided by the maintainer on 2026-12-08: yes, in Phase 2. A run on
  an argon preset is labelled research. After phase 7 of the provider's REP 6 has
  qualified the presets, a complement run with a drive band inside their validity
  may carry that qualification; other runs and the route stay at research status
  (section 5). The validity is a march of the atom of at most 90 fs, with a shorter
  atomic window taken as inside it by argument.
- **Q4. Where the line energy comes from.** A table in solprop, or a number the
  provider reports for the prepared model (its REP 6 asks the same question from the
  other side). Decided by the maintainer on 2026-12-08: a table in solprop, keyed
  by the thresholds option, in Phase 3. The provider's report of the line is
  deferred there to its issue 81, and it reports nothing per call.
- **Q5. The draft implementation.** It was written before this proposal and on a
  branch that does not carry the SEP's name. Decided by the maintainer on
  2026-12-08: #969 is adopted as Phase 1 and #977 as the complement's part of it,
  under their own branch names.
- **Q6. The default window.** The measurements used 60 fs with a 5 fs taper. Is
  that the recommended window for argon, given that the line rings for as long as
  the window lasts? Phase 4, with check 10.
- **Q7. The drive band's form and default.** Wavelengths or photon energies; the
  record's name; and whether an argon response without a drive band on a grid
  below 125 nm should get one by default. Decided by the maintainer on 2026-12-08,
  as proposed: wavelengths, `TDSEDriveBand(pass_wavelength, stop_wavelength)`, no
  default, and the message of Q1 names the band that would satisfy the rule, so
  that the low-pass on the drive is never silent.
- **Q8. The linear response of the model.** The consistency check reports
  $\kappa_1=1.085$ at 500 nm, the model's current-based response 8% below optmat's,
  against a static polarisability 18% above the reference (section 4.5). Answered in
  part on 2026-12-06: the two are the current form and the dipole form of one model
  (10.30 and 13.13 atomic units at 800 nm), and the source uses the current.
  Decided by the maintainer on 2026-12-08: argon gets no bounds of its own. With
  the default bounds a run passes (0.085 against 0.1, section 4.5), and a basis
  that moved it past the bound would warn, as the check intends.
- **Q9. Schema and names.** The draft has version 6 of the descriptor schema and
  reads no earlier descriptor (section 5). The maintainer said on 2026-12-07 that
  resuming across versions is not needed and asked why the tag should not change;
  the change was made on 2026-12-08 after an instruction to continue, and the
  maintainer confirmed it later that day. Decided.
  An earlier text of this question said that keeping version 5 let descriptors of
  earlier files be read; that was wrong, because opening a results file never
  rebuilds a descriptor. The material rule's identifier `tdse-helium`: decided on
  2026-12-08, it is renamed `tdse-target-gas` in Phase 2 (section 9).
- **Q10. The minimum provider version.** The provider's argon closure and orders are
  unreleased, and its REP 6 was a Draft when this was asked. Decided by the maintainer
  on 2026-12-08: the `tdse` extra's minimum rises to the first provider release that
  carries phase 6 of REP 6, so that the presets, the renamed flag and the Kerr
  coefficient arrive together. Until then the argon route needs a provider built from
  its main branch and says so. Phase 6 is designed and not built; check 17 waits for it.

- **Q11. The complement policy** (section 4.7). Decided by the maintainer on
  2026-12-07: it becomes a policy of this route and the recommended one, the drive
  band is allowed with it, the cubic replacement stays as a second policy, its
  ratio is recorded whether set or not (section 5), and the name stays
  `optmat_complement`. Agreed the same day, as the drafting agent proposed it: the
  provider is to report the model's Kerr coefficient at a wavelength (its REP 6,
  Q9), and solprop's consistency check is to form $r$ from it at the reference
  wavelength and compare it with the declared `cubic_ratio`. Decided on 2026-12-08:
  the provider builds its part as phase 6 of REP 6, after that REP's acceptance,
  the tolerance is the residual its call returns, and a run outside it is refused,
  with an override
  (check 17). None of it is implemented. The draft is
  [#977](https://github.com/LupoLab/solprop/pull/977). Decided on 2026-12-08:
  - the band and the window. Beyond the band's roll-off and outside the atomic
    window the first form leaves a wave 0.53 of optmat's Kerr coefficient. The form
    changes so that the field sees optmat's whole term wherever the model's share
    is absent (section 4.7). It goes into #977 before the merge, with check 18,
    and the window comparison is run again in Phase 4. The guide states what
    remains: across the roll-off the coefficient passes from the model's value plus
    the constant to optmat's, and neither end is argon's near its lines;
  - a dispersive cubic replacement is not offered by this SEP
    ([#983](https://github.com/LupoLab/solprop/issues/983), section 10);
  - Phase 4 runs the complement alone; the cubic replacement stays a supported
    second policy with its tests and its recorded runs.

### 13. References

1. N. Rohringer, A. Gordon and R. Santra, "Configuration-interaction-based
   time-dependent orbital approach for ab initio treatment of electronic dynamics in
   a strong optical laser field," *Physical Review A* **74**, 043420 (2006).
   doi:10.1103/PhysRevA.74.043420.
2. L. Greenman, P. J. Ho, S. Pabst, E. Kamarchik, D. A. Mazziotti and R. Santra,
   "Implementation of the time-dependent configuration-interaction singles method
   for atomic strong-field processes," *Physical Review A* **82**, 023406 (2010).
   doi:10.1103/PhysRevA.82.023406.
3. V. P. Majety, A. Zielinski and A. Scrinzi, "Photoionization of few electron
   systems: a hybrid coupled channels approach," *New Journal of Physics* **17**,
   063002 (2015). doi:10.1088/1367-2630/17/6/063002.
4. V. P. Majety, A. Zielinski and A. Scrinzi, "Mixed gauge in strong laser-matter
   interaction," *Journal of Physics B* **48**, 025601 (2015).
   doi:10.1088/0953-4075/48/2/025601.
5. A. Scrinzi, "Infinite-range exterior complex scaling as a perfect absorber in
   time-dependent problems," *Physical Review A* **81**, 053845 (2010).
   doi:10.1103/PhysRevA.81.053845.
6. A. Kramida, Yu. Ralchenko, J. Reader and the NIST ASD Team, *NIST Atomic Spectra
   Database*, National Institute of Standards and Technology.
   doi:10.18434/T4W30F. The 4s levels of neutral argon.
7. M. Kolesik and J. V. Moloney, "Nonlinear optical pulse propagation simulation:
   From Maxwell's to unidirectional equations," *Physical Review E* **70**, 036604
   (2004). doi:10.1103/PhysRevE.70.036604.
8. D. P. Shelton and J. E. Rice, "Measurements and calculations of the
   hyperpolarizabilities of atoms and small molecules in the gas phase," *Chemical
   Reviews* **94**, 3 (1994). doi:10.1021/cr00025a001. Table VII, the fit for argon.
9. C. Hättig and P. Jørgensen, "Coupled cluster calculations of the
   frequency-dependent second hyperpolarizabilities of Ne, Ar, N₂, and CH₄," *The
   Journal of Chemical Physics* **109**, 2762 (1998). doi:10.1063/1.476833. Table IX.

## Part II — Implementation record

### Phase 1 — Declaration, binding, source, drive band and schema

- **Scope:** phase 1 of §11, 2026-12-05 to 2026-12-09. Implemented by Claude
  Fable 5.2 for John Travers. By the decision of Q5 the phase was not made on this
  SEP's branch: it is the two pull requests that predate the proposal, merged on
  2026-12-09 as 5bce3ee9
  ([#969](https://github.com/LupoLab/solprop/pull/969), head 8030b597) and 9bada722
  ([#977](https://github.com/LupoLab/solprop/pull/977), head 198089df). In #977 the
  decided form of the complement is 8c9c0d86 and the answer to its review 198089df.
- **Delivered:**
  - Declaration: `src/solprop/nonlinear/tdse.py` (`TDCISBasis`, `TDSEDriveBand`,
    `TDSEGasResponse` with `target="argon"`, `model="tdcis"`, the policy
    `optmat_complement` and `cubic_ratio`), exported from `src/solprop/nonlinear` and
    `src/solprop/sol.py`; `src/solprop/capabilities.py`.
  - Translation: `src/solprop/translate/tdse.py` (descriptor schema version 6, with
    `drive_band` and `cubic_ratio` recorded whether set or not, and
    `native_remainder`), `src/solprop/translate/tdse_source.py` (the compiled Kerr
    coefficient of each policy), `problem.py`, `validation.py`.
  - Binding: `src/solprop/driver/_pyroraptor.py` (`hacc.Argon`, the order asked of
    the provider), `src/solprop/driver/tdse.py`, `tdse_consistency.py` (the reference
    species by target), `tdse_run.py`, `simulation.py`,
    `src/solprop/output/tdse_archive.py`.
  - Source: `src/solprop/backends/tdse_source.py` (`drive_fields`, the gated cubic
    replacement of a whole-atom model, and for the complement `_model_cubic`, `_held`
    and the operands of the rounding floors), with its two callers,
    `src/solprop/backends/numpy_ref/source.py` and
    `native/src/solprop_native/_host_source.py`.
  - Tests: `tests/nonlinear/test_tdse_tdcis_spec.py`,
    `tests/translate/test_tdse_tdcis_descriptor.py`,
    `tests/driver/test_tdse_tdcis_binding.py`, `tests/driver/test_tdse_tdcis_run.py`
    and `tests/backends/test_tdse_tdcis_source.py` (new), the argon fake provider in
    `tests/hacc_cases.py`, and the tests that name the schema version.
  - Pages: `docs/guide/media/tdse.md` (the argon section, the drive band and the
    complement), `docs/dev/architecture.md`, `kernel-contract.md`, `decisions.md`,
    `dependencies.md`, and three changelog fragments.
- **Deviations from the proposal:**
  - *Check 8 is not verified.* Every run test passes on `numpy_ref` and on the
    native CPU build, but no test compares the two backends' fields. A TDSE run is
    adaptive, so that comparison is an accuracy envelope and not a summation bound
    as check 8 says. It moves to Phase 2 with the installed-provider comparison.
  - *Check 4's two cases for the complement are tested here* and not in Phase 2,
    with the fake provider: the share $1-r$ on the window's plateau through a run,
    and a field outside the window at the source assembly.
  - *The complement's run comparisons are not at rounding.* Check 18 asks for
    rounding of the sums, and the source assembly is tested to that. The whole-run
    forms of checks 4 and 18 compare adaptive runs, and take their tolerance from
    the measured step-size error of the Kerr effect.
- **Decisions:**
  - The source functions `atomic_edge_source` and `project_atomic_sources` take the
    fields that drove the atom as a keyword, required by the complement alone and
    checked against the result's input identity.
  - The rounding operand of the subtracted term is its absolute value plus the
    2-norm bound of its spectral derivative's rounding, held at every sample. It is
    a bound and it is loose: where the atom's currents are small beside the Kerr
    current, as in the tests, it sets the floor.
  - `fft_constant_qualified` in the edge diagnostic is false when the complement's
    derivative is taken on a length that is not 2-, 3- and 5-smooth. An atomic
    window's sample count is not chosen to be smooth, so this is the usual case.
  - A TDSE run's comparisons with another run are accuracy envelopes
    (`tests/march_bounds.py`), set from a run at a hundredth of the tolerance.
- **Verification:**
  - CI on 198089df, the last head before the merge: every lane passed (42 checks,
    one skipped), the full gate, the slow and coverage lanes and the native builds
    among them. This is the check of record. The merge commits on `main` were not
    checked again by me.
  - Check 1: the refusals, identity and descriptor of each policy, and the cubic
    replacement's and the native control's source against their closed forms.
  - Check 11: one evaluation of an all-pass band at `2 fft_bound(n)`; whole runs
    inside the envelope $4.4\times10^{-7}$ (four times the run's departure of
    $1.1\times10^{-7}$ from its reference), with a measured departure of zero; a
    band from 700 to 600 nm departs by $1.6\times10^{-2}$.
  - Check 18: the closed form at the source assembly; an instantaneous atom, whose
    current cancels to $2\times10^{-15}$ of the subtracted term at the source and
    whose run equals the Kerr-only run to $1.6\times10^{-8}$ of the Kerr effect, on
    the plateau of a 40 fs window and in the tapers of a 14 fs one, with and without
    a drive band; the first form recovered to $4\times10^{-16}$ of the share.
  - Check 4 for the complement: the share $1-r$ to $2.8\times10^{-8}$ of the Kerr
    effect, against an envelope of $2\times10^{-6}$.
  - Deliberate mistakes patched into the source assembly once, none kept as a
    test: the subtracted term formed before the gate, the edge array without it, a
    flipped sign, no subtraction, and a band weight of $1-10^{-4}$. Each fails the
    tests, the first four at the source and through a run on both backends.
  - Independent AI review of 8c9c0d86 (Opus 5.5): no blocking finding; its six
    points and the answers are in the description of #977.
  - Not run: any propagation with an installed provider in the decided form. The
    runs of sections 4.4 and 4.7 used the cubic replacement or the first form.
- **Sources checked:** none in this phase. The ratio $r$ is declared by the user
  and the guide's value, 0.4682, is section 4.7's.
- **Limitations:**
  - Research status. CI has no provider, so every test here uses the fake one.
  - Nothing compares the declared $r$ with the model (check 17, Phase 3).
  - The band rule of section 4.4 is not enforced (Phase 3).
  - The provider's presets cannot be named; a basis is given in full (Phase 2).
- **Open questions:** none new. Q6 is carried by Phase 4.
- **Cost:** 39 files, 3,759 lines added and 378 removed between `main` before the
  two merges and after them, this document excluded: 1,154 added and 298 removed
  under `src` and `native`, 2,240 and 63 under `tests`, 365 and 17 in pages and
  fragments. `poe size` was not run.
- **Handoff:** Phase 2 needs the provider's first release with phase 6 of its
  REP 6 for the minimum version (Q10); the presets by name (Q3) and the rule's new
  name (Q9) do not wait for it. The check that a first-form run of section 4.7
  cannot be mistaken for a decided-form run rests on its commit: both forms have
  the same version-6 descriptor.

### Phase 2 — Installed-provider tests and controls

- **Scope:** phase 2 of §11, 2026-12-08 to 2026-12-09, on
  `feature/sep-0056-argon-tdcis-target`
  ([#986](https://github.com/LupoLab/solprop/pull/986)). Implemented by Claude
  Fable 5.2 for John Travers. The provider is Pyroraptor built from the branch of
  phase 6 of its REP 6, which no release carries yet.
- **Delivered:**
  - The provider's closure flag is read by its new name, `total_current_closed`
    (`src/solprop/driver/_pyroraptor.py`).
  - The rule `tdse-helium` is now `tdse-target-gas` (Q9).
  - The provider's argon presets by name (Q3):
    `solprop.driver.tdse.tdcis_preset()` and `tdcis_preset("fast")` return a
    `TDCISBasis` that carries the preset's identity, its atomic step and the
    provider's recorded sensitivities. A run compares the identity and every
    numerical field with the installed preset and refuses a difference.
    `basis.qualified` stays false. Since 15 December 2026 the provider has one
    argon preset, and `tdcis_preset()` takes no argument (the limitations
    below).
  - The second refusal of section 5: the cubic replacement of a whole-atom model
    needs an atomic window and a closure sphere.
  - `tests/driver/test_tdse_tdcis_installed.py`, which is skipped without a
    provider: the presets by name, and one call of each policy against a direct
    call of the provider (check 2).
  - The guide's argon section: the presets, their status after the provider's
    test of them, and the provider build the route needs.
- **Deviations from the proposal:**
  - *Check 8 with an installed provider is not run.* Phase 1 moved it here. The
    controls below ran on one backend, the installation's default; the runs'
    records do not name it.
  - *Check 14 is not run for the complement.* Its two runs with the cubic
    replacement predate the proposal and are in section 4.4.
  - *The minimum provider version has no number* (Q10): no provider release
    carries phase 6. The guide says the route needs a provider built from source,
    at or after the change that moved its argon presets (since 15 December 2026,
    the change that left one argon preset). No earlier provider is supported:
    the maintainer keeps no compatibility with one (15 December 2026). The
    package does not hold the provider's preset identity, so it cannot tell a
    provider from the commits between the split of the argon presets and the
    removal of the fast one, which answers with its standard preset under that
    preset's earlier identity; those commits are inside the provider's pull
    request 84 and its main branch never had them. The renamed flag is read
    for helium haCC as well as for argon, so a helium run with a mixed gauge needs
    the same provider. The review of this phase found that an older provider
    failed there with an attribute error; it is now refused by a message that
    names the flag, which a test with a fake provider covers and no run with an
    older provider does. The provider's main branch did not have the name when
    this was written: its pull requests 83 and 84 carry it and the presets.
  - *One provider preset, and a removed identity is not named in its refusal.*
    Section 3 has two provider presets; since 15 December 2026 the provider has
    one, so `tdcis_preset()` takes no argument and the records have no
    `variant`. Section 5 says that a configuration with an old identity is
    refused with a message that names the new one. That holds for an identity
    of the present form, which the binding refuses naming the installed preset's
    identity and the record's. An identity of the removed fast preset's form is
    refused earlier, when the record is built, with a message that gives the
    form of a preset identity and not the present one.
  - *Check 5 for the complement does not meet its criterion* in the narrow-band
    form. A diagnosis made after the run puts the difference at the third
    harmonic (below); it is a diagnosis and not an established cause. The check
    is run in two forms. The broadband form, on the case of section 3 at a
    hundredth of the energy, is reported and not scored: the proposal says the
    two runs differ there and gives no size. The narrow-band form is the scored
    one. Its criterion as written before the run added a term to the
    proposal's, the fifth-order share of the atom's current, and that term was
    replaced after the result (below). The maintainer has since ruled that the
    difference is a result of the model and not a failure, and that the
    criterion asked for an agreement the design does not intend (below).
  - *Check 4 for the complement has another form and tolerance than the
    proposal's.* The proposal asks that the run with the atom's current zeroed
    equal a Kerr-only run with $1-r$ of the coefficient to rounding, with the
    field's content in the tapers bounded in the test, and that a field outside
    the window give the Kerr-only run itself. What ran is a comparison of
    effects, $|(C_0-L)-(1-r)(K-L)|$ against the Kerr effect, with a tolerance of
    second order in the Kerr coefficient plus $2\times10^{-3}$ for the tapers.
    That $2\times10^{-3}$ was set and not derived. No Kerr-only run with a
    scaled coefficient was made, and the case of a field outside the window was
    not run.
  - *Check 4's linear run is a Kerr-only run at a thousandth of the amplitude,*
    scaled back: the driver refuses a capillary run with neither Kerr nor plasma.
  - *Checks 4 and 5 were not run for the cubic replacement in this phase.*
    Section 11 asks for checks 2 to 7 for both policies. For the cubic
    replacement the numbers of checks 4 and 5 are the proposal's own
    ($8\times10^{-17}$ and $2.5\times10^{-7}$), from before this phase.
  - *Check 7's tolerance is wider than the proposal's.* The proposal's is the
    energy error of check 6 alone. Before the run the difference of two
    quadratures of the work over the calls was added to it. Against the
    proposal's tolerance alone ($4.9\times10^{-6}$) the two differences,
    $1.4\times10^{-5}$ and $6.8\times10^{-6}$, do not pass.
  - *Check 2 compares the provider's currents, not the assembled source.* The
    proposal asks that the rows, evaluated directly, reproduce the source of
    the run. The test compares the total current and the first and third orders
    that the binding returns with a direct call. The gate, the edge term and the
    complement's subtraction are tested with a fake provider only (check 1 and
    check 18), and no drive band is exercised with an installed provider.
- **Verification.** The controls ran on 16 cores of an AMD EPYC 7763 with the
  installed provider. "Small basis" is that of section 3 with particle
  $l\le 3$ and a 40 bohr box. Tolerances and criteria were written down before
  each run, with one exception: a term of check 5's criterion was replaced
  after its result, as that check says.
  - *Tests.* In an environment with the provider, the installed-provider tests
    of argon and of helium haCC pass together with the argon tests of the
    declaration, the translation, the binding, the source and the run (220
    tests). The installed-provider test of the complement's call was added after
    that run and passed on its own. That provider had the argon presets at a
    largest angular momentum of 20. The tests' copy of the presets has since
    followed the provider's moves (to 30, and then to a gauge radius of 16 bohr
    with 30 and 20 for the two presets). On 14 December 2026 the same tests
    were run again with a provider that has those presets (Intel Xeon Gold
    6240): the installed-provider tests of argon and of helium haCC and the
    argon tests of the declaration, the translation, the binding, the source
    and the run pass together (223 tests). Until then the installed-provider
    test of the presets expected the standard preset's earlier step margin and
    would have failed, which a review of the provider's change found; it now
    also compares the provider's records with the tests' copy. CI has no provider
    and skips the installed-provider tests: its result on this branch is in the
    pull request. Lint and the type check were run by CI, where the type check
    found one error in a test of this phase, since corrected.
  - *Check 2,* both policies: the total current and the first and third orders
    that the binding returns on the rows of the window equal a direct call of
    the provider's plan, bit for bit. The assembled source is not compared
    (deviations).
  - *Check 3.* One call through the binding on rows that are one two-colour
    waveform (800 nm with 0.3 of its third harmonic, 6 fs) at peak fields halved
    from 0.005 atomic units, on a grid to 95 nm so that the fifth order reaches
    the line. A triplet of scales is scored where the next order's share is below
    a tenth and the weakest is above ten floors of the subtraction, and passes
    when its departure from the power law is no larger than that share.

    | Current | Bins | Peak (a.u.) | Exponent | Departure | Share | |
    |---|---|---|---|---|---|---|
    | complement, $j_{\rm tot}-j_1$ | whole band | 0.0025 | 3.019 | $3.2\times10^{-2}$ | $4.7\times10^{-2}$ | pass |
    | complement | within 1 eV of the line | 0.0025 | 3.033 | $5.3\times10^{-2}$ | $7.7\times10^{-2}$ | pass |
    | cubic replacement, $j_{\rm tot}-j_1-j_3$ | within 1 eV of the line | 0.00125 | 4.973 | $2.3\times10^{-2}$ | $3.1\times10^{-2}$ | pass |
    | cubic replacement | whole band | none scored | 4.68, 4.90, 4.95 | | | not scored |

    A first run of the same waveform at peak fields from 0.02 to 0.00125
    atomic units scored nothing, since no triplet met the rule for the next
    order's share; the table is the rerun at weaker fields, under the same rules.
    The cubic replacement's remainder over the whole band is not scored at any
    scale: at 0.005 the next order's share is 0.46, and from 0.0025 down the
    weakest scale is within ten floors (2.5 and 0.44 floors). Its exponents
    approach five and are reported only. The results with and without the drive
    band are identical, since this waveform has nothing above the band's pass edge.
  - *The ratio on the small basis.* The model's Kerr coefficient is 588.83329
    atomic units on the small basis and 588.83329 on the fast preset (they differ
    in the tenth digit), so one ratio serves both. The controls declared
    $r=0.4684$, the value of the first fit; section 4.7's is 0.4682. The
    declared ratio leaves the complement's Kerr coefficient $2\times10^{-4}$
    below optmat's at 800 nm, which is small beside what checks 4 and 5 measure.
  - *Check 5, broadband form.* The measured pulse of section 3 at a hundredth of
    its energy, 2 cm, 125 nm, seven steps in each run: the complement run against
    the Kerr-only run $2.2\times10^{-5}$ at the exit. The proposal's number for
    the cubic replacement, from before this phase, is $2.5\times10^{-7}$. A
    default-rate relaunch equals the Kerr-only run to $2\times10^{-17}$ at this
    energy.
  - *Checks 4 and 5, narrow-band form.* Small basis, a 25 fs Gaussian pulse at
    800 nm with 28 µJ (a peak field of about 0.011 atomic units), 2 cm from the
    entrance, 125 nm, the drive band from 137 to 124.5 nm, a 90 fs window,
    `rtol=1e-6`; 129 to 131 steps a run, 8,300 and 10,200 s for the two runs with
    the atom.
    Runs: Kerr only ($K$), the complement ($C$), the complement with the atom's
    current replaced by zero ($C_0$), and the linear exit $L$. The unit is the Kerr
    effect $|K-L|$ at the exit, which is $3.2\times10^{-3}$ of the field.
  - *Check 5 does not meet its criterion as written, and the maintainer rules
    the difference a result* (the last item here). Measured:
    $|C-K|/|K-L|=0.106$.
    - The proposal's criterion is the controller's tolerance plus the residual
      of the fit that gives $r$, $7\times10^{-3}$ of the Kerr term. Against it
      the check fails by a factor of fifteen.
    - The criterion written before the run added to that "the fifth-order share
      of the atom's current at 0.011 atomic units, from the order check" and the
      relaunch error. Read as written, that share is 0.53 on the band and 0.84
      near the line (the first run of check 3, at a peak of 0.01 atomic units),
      and 0.106 would pass. That waveform is a two-colour pulse of 6 fs and its
      share does not describe a 25 fs pulse at 800 nm; the term as written made
      the criterion empty.
    - After the result the term was replaced by the provider's measurement for
      an 800 nm pulse: $8.7\times10^{-3}$ at a peak of 0.008 atomic units (its
      REP 6, phase 6), scaled with the square of the field to
      $1.6\times10^{-2}$ at 0.011. That gives $2.3\times10^{-2}$, and the check
      fails against it as well. The replacement is the stricter reading, but it
      was chosen after the result and is recorded as such.
    - The "relaunch error" is $3\times10^{-13}$: a default-rate run against a
      parent that the same run computed from the entrance. It is a replay and
      does not measure the controller's error.

    Split after the run, which is a diagnosis and not a pass: 99.5% of $|C-K|^2$
    lies around the third harmonic (214 to 380 nm), where $C-K$ is $0.158$ of the
    Kerr effect there and in phase with it. Within 40 bins of the pump (674 to
    984 nm) it is $7.1\times10^{-3}$ of the Kerr effect there, at the fit's
    residual of $7.0\times10^{-3}$ and not below it. So in this reading the
    complement reproduces optmat's Kerr term at the pump about as well as the
    fit allows, and generates 16% more third harmonic. Section 4.7 holds the
    single-atom prediction: for the third harmonic of 800 nm the complement's
    coefficient is 1438 atomic units against the 1258 of optmat's constant, 14%
    more. The measured 16% is 1.5 points above that, and the gap is not
    explained. The proposal's statement that at the reference wavelength
    "the complement's third order is optmat's if $r$ is right" holds for the term
    at the pump and not for the third harmonic, and the criterion took it for
    both. The third harmonic is 44% of $|K-L|^2$ in this case. Against the fit
    to measurements in section 4.7 (1484 atomic units) the complement's third
    harmonic is 3% low and optmat's constant is 15% low, so at the third
    harmonic the Kerr-only run is the less accurate of the two that the check
    compares. Nothing was changed to make the check pass.
    - *The maintainer's ruling, 12 December 2026:* this is a result and not a
      failure. A larger response at the third harmonic than optmat's Kerr term
      gives is expected of the atom's model and is part of why the complement
      was made: the measured response in the ultraviolet is larger than that
      term predicts (section 4.7, where the fit to measurements has 1484
      atomic units for the third harmonic of 800 nm against the constant's
      1258). The criterion asked the two runs to agree over the whole band,
      which the design does not intend. The number against the criterion as
      written stays in this record. The part of the check that the design does
      intend is the agreement at the pump, $7.1\times10^{-3}$ of the Kerr
      effect against a fit residual of $7.0\times10^{-3}$. It is reported and
      not scored, since no criterion for the pump's band was written before the
      run. A form of the check for the pump's band, with its tolerance written
      first, is carried to Phase 3.
  - *Check 4 passes in the form that was run* (deviations). Written before the run:
    $|(C_0-L)-(1-r)(K-L)|/|K-L|\le|K-L|/|L|+2\times10^{-3}$ (the second order
    in the Kerr coefficient, and the pulse's content in the tapers) plus the
    relaunch error. Measured: $2.2\times10^{-3}$ against $5.2\times10^{-3}$.
    The effect of the run without the atom's current is 0.5318 of the Kerr effect
    and $1-r$ is 0.5316.
  - *Check 6.* Small basis, 125 nm, the drive band from 137 to 124.5 nm, 2 cm
    from 1.5 m at full energy, `rtol=1e-3`: the default-rate relaunch against its
    parent is $4.8\times10^{-5}$ in the exit field and $4.9\times10^{-6}$ in the
    pulse energy. The proposal's tolerance is the controller's, $10^{-3}$ here:
    it passes.
  - *Check 7,* same case. The source's work is summed over the calls, by the
    left rule and by the trapezoid rule over the call positions, and compared with
    the change of the exit energy against the Kerr-only run, which has the same
    linear loss. Tolerance, written before the run: check 6's energy error plus
    the difference of the two sums, which is wider than the proposal's
    (deviations). The trapezoid sum is the one compared, as set before the run.

    | Policy | Work, left | Work, trapezoid | Energy change | Difference | Tolerance |
    |---|---|---|---|---|---|
    | cubic replacement | $-4.770\times10^{-3}$ | $-4.710\times10^{-3}$ | $-4.696\times10^{-3}$ | $1.4\times10^{-5}$ | $6.5\times10^{-5}$ |
    | complement | $-4.614\times10^{-3}$ | $-4.542\times10^{-3}$ | $-4.535\times10^{-3}$ | $6.8\times10^{-6}$ | $7.6\times10^{-5}$ |

    Both pass against that tolerance. The left sum would not: it misses the
    energy change by $7.4\times10^{-5}$ and $7.8\times10^{-5}$. The collars and
    the flux out of the band, which the proposal names, are not accounted
    separately: the Kerr-only run is taken to carry them. The work is negative:
    the source absorbs 0.47% and 0.45% of the pulse energy in 2 cm. The atom's part of the source does all of it: with the
    polarisation set to zero the work is the same to seven digits. Twelve calls,
    eleven steps, none rejected; 1,189 s and 612 s. A 125 nm grid has no bin
    within 1 eV of the line, so that part of the check has nothing to report.
    At the exit the default-rate run differs from the cubic replacement by
    $1.5\times10^{-2}$ and from the complement by $1.9\times10^{-2}$, and the two
    policies differ by $4.3\times10^{-3}$.
  - *Independent review,* 10 December 2026: a separate AI session with no part
    in the work (Claude Opus) reviewed the phase's commits, this report and the
    pulled data of the controls, and recomputed the measured numbers of checks
    3 to 7 with its own code. They stand, and Part I is untouched. It found two
    things that had to be fixed: an older provider failed with an attribute
    error, for helium too, where the guide pointed at a branch that did not have
    the flag; and a term of check 5's criterion was replaced after the result
    without the report saying so. It also found the diagnosis of check 5 resting
    on the wrong numbers and a limitation that section 4.7 contradicts, the
    changed form of check 4, the checks not run for the cubic replacement, what
    check 2 compares, the declared ratio, two wrong tolerances in check 7's
    table, and smaller points. All are answered in this text and in the commits
    after it. It could not run the installed-provider tests. The maintainer has
    not yet reviewed the phase.
- **Sources checked:** none in this phase.
- **Limitations:**
  - The provider's first test. The provider tested its presets on five fields and they did
    not qualify (phase 7 of its REP 6): for pulses of about 10 fs the source's
    current changed by 1.7% to 4.4% at one step of the largest angular momentum
    or of the gauge radius.
  - The provider then moved both presets from a largest angular momentum of 20
    to 30, still at research status and not qualified (its pull request 84, not
    merged when this was written). The tests' copy of the presets and their
    identities follows the move, so the installed-provider tests of the presets
    need a provider that has it. The controls ran on the small basis and do not
    depend on it.
  - On 14 December 2026 the provider moved the presets again, to a gauge radius
    of 16 bohr with a largest angular momentum of 30 (standard) and 20 (fast),
    both with the cut of 125 hartree. About them its ladders change the source's
    current by at most 0.31% a step, on all five fields for the standard preset
    and on four for the fast one; it has not declared either qualified. The
    tests' copy follows this move too.
  - On 15 December 2026 the provider's maintainer ruled the standard preset
    qualified for the part of the current that the source keeps, and then had
    the fast preset removed: on a 10 fs pulse above 10¹⁴ W/cm² it was not to
    be relied on, and its call was only about 1.3 times faster. One preset
    remains (the deviations above). Here `tdcis_preset()` takes no
    argument, `TDCISPreset` and `TDCISBasis` have no `variant`, an identity of
    the form `tdcis-argon-fast-…` is refused as no preset identity, and a
    run's record of the preset has no variant. The preset's identity changed
    with the removal and its numerics did not. This package still records
    every argon run as unqualified.
  - The controls are one case each, on the small basis, on one backend.
  - With the complement the third harmonic of an 800 nm pulse is 16% larger in
    field than optmat's Kerr term gives (check 5). Section 4.7 compares the
    single-atom coefficient with a fit to measurements, where it is 3% low; the
    propagated third harmonic itself is not compared with a measurement.
  - Nothing compares the declared $r$ with the model in a run (check 17, Phase 3),
    and the band rule is not enforced (Phase 3).
- **Open questions:** none new.
- **Cost:** 20 files, 778 lines added and 71 removed before this report: 318 and
  30 under `src`, 427 and 30 under `tests`, 33 and 11 in pages and fragments.
- **Handoff:** Phase 3 has a draft of the band rule on a branch from this one,
  with the model's first line measured on the provider: 11.94 eV with measured
  thresholds and 12.21 eV with Hartree-Fock ones. Check 8 with an installed
  provider, check 14 for the complement and check 5 in a form for the pump's
  band are carried to it.

### Phase 3 — The band rule and the measured ratio

- **Scope:** phase 3 of §11, from 2026-12-15, on `feature/sep-0056-band-rule`, a
  branch from the branch of pull request
  [#986](https://github.com/LupoLab/solprop/pull/986). Implemented by Claude
  Fable 5.2 for John Travers. This entry is written before the phase is complete:
  the items under *Not yet done* are open.
- **Delivered:**
  - The band rule with its refusal for every policy (Q1) and the line energy from
    a table in solprop (Q4): `TDCIS_FIRST_LINE` and `TDCIS_LINE_MARGIN` in
    `solprop.nonlinear.tdse`, `TDCISBasis.first_line`, the comparison in
    `TDSEDescriptor.from_response`, and the override
    `TDSEConsistency(band_rule=False)`, which admits the run with a warning.
    The two line energies were measured on 9 December 2026 on a laptop with the
    provider as it then was: the strongest low peak of the first-order current
    that rings after a weak 1 fs pulse at 11.9 eV, on the preset's radial axis
    with $l\le3$, over a 90 fs record with a Hann window and tenfold padding
    (bins of 4.6 meV). They are 11.9398 eV with the measured hole energies and
    12.2085 eV with Hartree-Fock ones.
  - The rule's record in every argon TDCIS run, under `tdse_source.band_rule`:
    the line, the margin, how far the atom is driven, whether a drive band or
    the grid's frequency window set that, and whether the rule is kept
    (`solprop.translate.tdse.band_rule_record`).
  - Check 17, the measured ratio. A run with the complement asks the provider
    for the Kerr coefficient of its own basis at the reference wavelength
    (`hacc.kerr_coefficient`, through a new request of the worker and
    `kerr_coefficient(wavelength)` on the run's binding and on
    `DiagnosticSession`). `evaluate_ratio` in `solprop.driver.tdse_consistency`
    divides it by optmat's coefficient in the same units and convention
    (`AU_HYPERPOLARISABILITY`), compares the result with `cubic_ratio` at the
    tolerance of section 7 and returns a `RatioCheck`. A ratio outside the
    tolerance is refused with both ratios, both coefficients and the residual
    in the message. `TDSEConsistency(ratio_rule=False)` admits the run with a
    warning. The check's result is `ConsistencyResult.ratio`, recorded under
    `tdse.consistency.ratio`.
  - Check 13, first numbers (below).
- **Deviations from the proposal, and choices it left open:**
  - *How far the atom is driven.* Section 5 compares the stop of the drive band
    with the line. The implementation compares the lower of the band's stop and
    the foot of the grid's frequency window, since the grid holds nothing above
    its window. A band whose stop lies above the window no longer refuses a run
    on a grid that does not reach the line. The record says which of the two
    set the reach.
  - *When the band rule is applied.* Section 5 says at run start. It is applied
    when the run is set up (at translation), before any provider is loaded.
  - *A reference wavelength the provider cannot measure* is refused before any
    provider call (`KERR_WAVELENGTH_RANGE`, the provider's 400 nm to 1,600 nm,
    repeated in solprop).
  - *The override of check 17 still measures.* With `ratio_rule=False` the
    coefficient is measured and the warning gives both ratios. Only
    `enforce=False` skips the measurement, with the linear check, and that
    run's warning says the ratio is unchecked.
  - *The order of the two decisions.* The ratio is measured only when the linear
    check has passed or warned. A run that the linear check refuses is refused
    without the second provider call. A run's outcome is the worse of the two
    decisions, and a refusal for the ratio is raised without the linear check's
    warning.
  - *The tolerance uses the size of the measured ratio:*
    $|r_{\rm declared}-r_{\rm measured}|\le{\rm residual}\,|r_{\rm measured}|$.
    A model whose coefficient has the other sign is refused by the same rule.
  - *The call is charged and is not archived.* It counts as one diagnostic call
    against `max_atomic_calls`, and a failure is recorded as the linear
    diagnostic's is. It is not written to a raw response archive: the provider's
    own pulse and record define the coefficient, and the call returns no
    response record. The run's record holds the provider's numbers and protocol.
  - *The cache.* The provider's record is cached per basis identity, provider
    revision and reference wavelength, beside the linear check's entries. The
    decision is formed again on every run, so a changed `cubic_ratio` or
    `ratio_rule` needs no new call.
  - *A reference wavelength outside the provider's range.* A complement run
    there needs `enforce=False`, which also skips the linear check.
    `ratio_rule=False` does not admit it: that switch covers a disagreement,
    which is what section 7 decided. Section 7 did not consider this case.
  - *Memory.* The call's memory is not admitted against `memory_limit`. The
    provider marches the orders on a reduced record whose size it does not
    report.
  - *The helium branch.* `evaluate_ratio` takes optmat's helium for a haCC
    basis. No run reaches it, since the complement is refused for
    `model="hacc"`.
- **Verification.** On an Apple M-series laptop with manufactured providers,
  except check 13.
  - *The unit conversion.* optmat's argon $\gamma_3$ at 800 nm,
    $1.4762\times10^{-51}$ m⁵/V², is 1257.71 atomic units in the provider's
    convention ($d=\alpha E+\gamma E^3/6$), the number of section 4.7. The
    provider's 588.83 atomic units gives $r=0.46818$. A test holds both.
  - *The decision.* Tests of the tolerance at both edges, of a residual of
    zero, of a coefficient of the other sign, of the override, of the cache (a
    hit without a source, a miss for each key input, damaged entries ignored
    and measured again) and of the combination with the linear check.
  - *The provider call.* Tests through the worker and both bindings: one
    charged call at the basis's step and no plan built, the call limit, seven
    failures of the call or of its record, an interrupt, a coefficient given
    as a fixed number in atomic units rather than through the conversion, and a whole run that
    is refused, then admitted with the override, then served from the cache
    without a provider call.
  - *Check 13 (first numbers, 2026-12-15).* On the drives of the first provider
    call of the complement runs of section 4.7 (the launch plane at 1.2 m, six
    radial nodes, the basis of section 3 with $l\le14$ and a gauge radius of 20
    bohr, an on-axis peak of $8.8\times10^{13}$ W/cm²). The model's counts are
    from one provider call per window on a laptop (eight threads), with the
    provider at the commit of its pull request 87, and reproduce the runs'
    stored currents to $7\times10^{-8}$. The default rate of
    solprop for argon ionises $5.853\times10^{-4}$ of the atoms on axis and
    $1.122\times10^{-4}$ and $3.38\times10^{-6}$ at the next two nodes. The model
    has $7.240\times10^{-4}$, $1.399\times10^{-4}$ and $4.38\times10^{-6}$ beyond
    its closure sphere of 16 bohr at the end of an 80 fs window (1.24, 1.25 and
    1.30 times the rate's), and $6.425\times10^{-4}$, $1.191\times10^{-4}$ and
    $3.05\times10^{-6}$ beyond the box of 80 bohr (1.10, 1.06 and 0.90 times).
    The count beyond the sphere includes bound population that reaches beyond
    16 bohr, and the count beyond the box omits slow electrons that have not
    reached 80 bohr, so the model's ionised fraction lies between the two. The
    40 fs and 60 fs windows give the same numbers within 1% beyond the sphere.
    At the outer three nodes the model's count is below its own drift of about
    $10^{-8}$. No tolerance applies (section 7).
  - *Check 13 on the provider's preset (2026-12-15).* The same drives at the
    three inner nodes with the provider's present preset ($l\le30$, a closure
    sphere of 12 bohr), one call for the 80 fs window on eight cores of a
    cluster node (773 s), with the provider's main branch before its pull
    request 87. At
    the window's end the model has $7.324\times10^{-4}$, $1.421\times10^{-4}$
    and $4.49\times10^{-6}$ beyond the sphere (1.25, 1.27 and 1.33 times the
    rate's) and $6.482\times10^{-4}$, $1.166\times10^{-4}$ and
    $3.06\times10^{-6}$ beyond the box (1.11, 1.04 and 0.91 times). The preset
    and the smaller basis agree within 2.5% beyond the sphere, where the
    spheres differ, and within 2.1% beyond the box. Ten femtoseconds before
    the window's end both counts are within 0.5% of their final values; 24 fs
    before it the count beyond the box is 10% lower and the count beyond the
    sphere 2% lower.
  - *Check 17 on the provider's preset (2026-12-15).* `check_consistency` of a
    complement response on the preset at 800 nm, on 16 cores of a shared
    cluster node, with the code of this phase before its review. The measured
    ratio is 0.468179 (588.833 over 1257.711 atomic units) with a residual of
    $7.03\times10^{-3}$, so the tolerance is $3.29\times10^{-3}$; the
    declared 0.4682 differs by $2\times10^{-5}$ and passes. The Kerr
    call took 73 s. The whole check took 1,012 s the first time, most of it the
    linear diagnostic call and the model's preparation, and 55 s from the cache
    with no provider call.
  - *What ran.* The test files of the changed modules ran on the laptop with
    the changed driver modules at 100% line and branch coverage; ruff,
    basedpyright (0 errors), codespell, the release-note check, the size check
    and numpydoc lint pass. The whole suite and the documentation build were
    left to CI.
  - *The installed-provider tests* (`tests/driver/test_tdse_tdcis_installed.py`,
    with the Kerr call through the binding against the provider's own, and the
    haCC one) pass on a two-socket Xeon Gold 6240 workstation with the provider
    at its merge of pull request 87 and solprop at the head of SEP 60's branch,
    which holds this phase's code as reviewed. An earlier run on the cluster
    failed for a reason of the job: the test's subprocess imported an older
    installed solprop.
- **Checks run after the first form of this entry** (16 December 2026, with the
  provider at the merge of its pull request 87):
  - *Check 12 from the provider's repository.* The script of the provider's pull
    request 88 (`scripts/research/hacc/argon_near_line.py`), run unchanged on 16
    cores of an AMD EPYC 7763 node (5.6 minutes a call of six rows). The closed
    against the in-box current for the weak pulse alone, over the linear
    response: $1.51\times10^{-8}$ at a gauge radius of 20 bohr,
    $3.07\times10^{-13}$ at 28 and $3.05\times10^{-13}$ at 36, against a tolerance
    of $1.6\times10^{-6}$. It passes, and these are the figures of section 7. The
    table of section 4.4 is reproduced as well: $X$ of the closed current 0.971,
    0.970 and 0.971 at the three radii at $a=0.045$ and 1.010 at a tenth of the
    intensity; $X$ of $j_3$ 107.4 and 10.74 at every radius; and $X$ of the closed
    less $X$ of the in-box current $9.8\times10^{-4}$, $1.3\times10^{-3}$ and
    $1.1\times10^{-3}$ at $a=0.045$, and $3.3\times10^{-7}$, $3.1\times10^{-7}$
    and $3.1\times10^{-7}$ at a tenth of the intensity.
  - *Check 14 for the complement.* The small basis, the 110 nm grid, no drive
    band, 2 cm from 1.5 m at `rtol=1e-3`, a budget of 40 calls, on 12 cores of two
    Intel Xeon Gold 6240. The band rule refuses this grid without a band, so the
    run switches the rule off (`TDSEConsistency(band_rule=False)`), as a
    diagnostic may. The cubic replacement was rerun beside it and repeats
    section 4.4: at a tenth of the amplitude 7 steps with none rejected and an
    exit field $8.4\times10^{-6}$ from the default-rate run; at 0.316 of the
    amplitude 10 of 38 trial steps rejected and a stop on the budget 0.8 mm short
    of the end. The complement, with the ratio measured on this basis (0.46818),
    takes 7 steps with none rejected at a tenth of the amplitude and 8 steps with
    none rejected at 0.316, its largest step 5.2 mm. Its exit field is
    $7.7\times10^{-5}$ and $9.4\times10^{-4}$ from the default-rate run. So at a
    tenth of the intensity the complement is not limited on this grid where the
    cubic replacement is. At the full amplitude both are (sections 4.4 and 4.7),
    and the complement was not rerun there. No tolerance: a diagnostic.
  - *Check 5 at the pump: not met, by 1.2% of its tolerance.* The run the
    criterion below was written for: the small basis ($l\le3$, a 40 bohr box,
    three radial nodes), a 35 fs pulse at 800 nm at the 25 fs run's peak
    intensity, 2 cm from the entrance on the 125 nm grid with the drive band, a
    90 fs window, `rtol=1e-6`, the ratio measured on this basis (0.46818), on 12
    cores of two Intel Xeon Gold 6240. The complement took 129 steps with none
    rejected in 3.4 hours. Within 0.5 eV of the pump its exit field differs from
    the Kerr-only run's by $7.112\times10^{-3}$ of the Kerr effect in that band.
    The tolerance is $7.028\times10^{-3}$: the fit's residual on this basis, with
    a controller term of $7\times10^{-13}$ (the default-rate run against its
    parent). So the difference exceeds the tolerance by $8\times10^{-5}$ of the
    Kerr effect. It is the same figure as the 25 fs run of Phase 2
    ($7.1\times10^{-3}$), so it does not depend on the pulse's duration, and it
    sits at the fit's residual and not below it. Over the whole band the two
    runs differ by 0.106 of the Kerr effect, which is the complement's larger
    third harmonic, ruled a result. Nothing was changed after the run. The
    maintainer ruled on 16 December 2026, with these figures before him: the
    check stays recorded as not met against the tolerance as written, and the
    figure is accepted as the route's stated accuracy at the pump, where the
    complement reproduces optmat's Kerr term to the residual of the fit that
    gives its ratio. Phase 4 runs the complement.
  - *Check 8 with an installed provider: passes, on a run without the time
    window's collar.* The small basis, the complement with its drive band on the
    125 nm grid, the 35 fs pulse of check 5 from the entrance, ten equal steps
    of $2^{-16}$ m (15 µm), on 12 cores of two Intel Xeon Gold 6240. `numpy_ref`
    and the native CPU build take the same ten steps and their exit fields differ
    by $3.0\times10^{-14}$ of the field's norm ($1.5\times10^{-14}$ in the
    largest bin), against the summation bound of $3.6\times10^{-14}$ (16 units
    of rounding a step). The entrance fields are equal. Beside it: the atom's
    remainder changes the exit field by $1.4\times10^{-5}$ and the propagation
    by $7.4\times10^{-3}$.

    The run has `absorber=False`, and that is a departure from a production run
    which the check as written did not foresee. solprop sizes the collar from
    the run's length, so a ten-step run has a very strong one, and in the
    in-stage scheme, which a TDSE run requires, equal steps are then unstable at
    the edge of the time window: with the collar on, the two backends' fields
    differ by $8.4\times10^{-4}$ after ten steps at 1, 4 and 15 µm alike, having
    grown eighteenfold a step from rounding. This is not the atomic route's: the
    same growth appears with no atom (plain argon, the same pulse and grid), and
    with no atom and no collar the two backends agree to $6\times10^{-16}$ after
    16 steps. It is solprop's documented limit of that scheme
    (`solprop.boundaries.stable_step`), which an adaptive run finds for itself
    and a replayed schedule is refused for. With the default step control on the
    same run, the two backends reject a step at the seventh, take different
    steps from there, and end $2.1\times10^{-9}$ apart. So parity of the atomic
    route is shown without the collar, and parity of a run with the collar is
    shown only to the controller's tolerance.
- **Not yet done:** nothing of this phase.
- **Two criteria of check 10 ruled before the Phase 4 runs** (the maintainer, 16
  December 2026; section 7 left the first to Phase 4, and the second follows
  the provider's preset).
  - *The denominator.* Check 10 calls a sensitivity acceptable when it is below
    one fifth of the difference between the argon run and the default-rate run
    on the same measure, and for the energy between 120 and 260 nm that
    difference passes through zero at 2.52 m. The denominator is now, for each
    measure, the largest difference between the argon run and the default-rate
    run over all saved planes, and the sensitivity's own largest value over the
    planes is compared with one fifth of it.
  - *The gauge radius.* Check 10 names 20 against 28 bohr, the radii of the
    preset as it then was. The preset's gauge radius is now 16 bohr, and the
    comparison is 16 against 24 bohr.
- **A criterion agreed before its run (check 5 at the pump).** The maintainer
  ruled on 12 December 2026 that the complement's larger third harmonic is a
  result, and that the part of check 5 the design intends is the agreement at
  the pump. The criterion, proposed on 15 December 2026 and accepted by the
  maintainer the same day, before the run it will score: within 0.5 eV of the
  pump's photon energy, the exit fields of the complement run and of the
  Kerr-only run at one hundredth of the pulse energy differ by no more than the
  controller's tolerance plus the residual of the fit that gives the model's
  Kerr coefficient on the run's basis, relative to the Kerr effect in that
  band. It is scored on a new run with a 35 fs pulse, because the 25 fs number
  of Phase 2 ($7.1\times10^{-3}$ against a residual of $7.0\times10^{-3}$)
  was known when the criterion was written. Run on 16 December 2026: not met,
  and accepted by the maintainer's ruling of that day (above).
- **Review:** an independent AI review on 15 December 2026 (Opus 5.5, a
  separate agent in a clean context that took no part in the work) read the
  range from the Phase 2 head to the first form of this entry, with sections
  4.4, 4.7, 5, 7 and 11, the guide and the provider's `kerr.py`. It ran no
  test, as instructed. It recomputed the unit conversion (1257.71 atomic
  units, $r=0.46818$), the wavelength limits of the band rule for both
  threshold options, and the foot of a 125 nm grid. It found nothing blocking
  and nothing wrong in how the two decisions combine, in the cache keys, in
  the call accounting, in the validation or in the identities. Its findings
  and the answers:
  1. *With a drive band the rule ignored the grid* (should fix): a band with a
     stop near the line was refused on a 400 nm grid, with a message that the
     atom was driven to 10.94 eV. Fixed: the reach is the lower of the band's
     stop and the window's foot (deviations).
  2. *A reference wavelength the provider cannot measure* cost a linear
     diagnostic and a failed call before it stopped the run (should fix).
     Fixed: refused before any call. Whether `ratio_rule=False` should admit
     such a run is left to the maintainer (deviations).
  3. *The refusal's advice* could name a ratio that no response can declare,
     and four figures could fail the check they advise. Fixed: six figures,
     and only for a measured ratio between 0 and 1.
  4. *The band rule's message* said "within 1 eV of the line" for a drive
     beyond the line. Reworded.
  5. *The guide's and the fragment's wavelength limits* held for the measured
     hole energies only. The Hartree-Fock figures are now given.
  6. *This record:* a wrong date for check 13, a count of eight failures where
     the test has seven, no host or provider revision for check 13, quotients
     that did not follow from the rounded counts, no account of how the line
     energies were measured, and the band rule's place at translation. All
     corrected above.
  7. *The call's memory is not admitted.* Stated, with the reason
     (deviations).
  8. *The fake provider builds its coefficient with the conversion under
     test*, so a wrong factor would cancel in its tests. A test now gives the
     provider's number, 588.83 atomic units, directly: 0.4685 passes and 1%
     more is refused.
  9. *Tests:* a cache-damage case named for a NaN that set a boolean is
     renamed. The refusal before any call is tested at both ends of the range
     and outside it. Not added: a whole run whose band-rule record says the
     rule is broken under `band_rule=False` (the record is tested at
     translation), and a whole run at another reference wavelength (the
     wavelength is tested through the binding).
  10. *The `ratio_rule` docstring* left out that nothing is measured after a
      linear refusal. Corrected.
  11. *The band rule's warning* points inside the translation and is given at
      every translation, a resume included. Not changed: the translation is
      reached through call chains of different depths, so no one stack level
      names the user's line, and a run that overrides the rule is meant to say
      so each time it is set up.
  The maintainer has not yet reviewed the phase.
- **Sources checked:** none in this phase.

### Phase 4 — The demonstration and its sensitivities

- **Scope:** phase 4 of §11, from 2026-12-16. Implemented by Claude Fable 5.2 for
  John Travers, who authorised the runs that day. This entry is written before
  any of its runs has produced a number: it fixes the runs and how they are
  scored. The results, the cost record and the manual section follow in this
  entry, from *The runs as made* on, written on 2026-12-26 when the last run
  had ended.
- **The segment:** the relaunch of section 3 and check 10: the 113 µJ pulse from
  the default-rate parent's plane at 1.20 m to the exit at 2.60 m, saved every
  2 cm, on the 125 nm grid with the drive band (pass 137 nm, stop 124.5 nm), six
  rows, a controller tolerance of $10^{-3}$, the provider's preset
  ($l\le30$, 80 bohr, a gauge radius of 16 bohr) and the complement with the
  declared ratio 0.4682. Every run starts from one launch field. solprop is at
  commit `40cb9529` (the branch of SEP 60's pull request, which holds this
  branch) and the provider at `302e6de` of its main branch. Each run has 16 cores
  of an AMD EPYC 7763. Measured before the runs on that hardware: a call takes
  340, 516 and 681 s with a window of 40, 60 and 80 fs, and the earlier 60 fs run
  of this segment made 524 calls, so a run is expected to take 49, 75 and 99
  hours.
- **The runs** (each differs from the baseline in what its row names; "term" is
  SEP 60's `continuation="escaped_electrons"`, which SEP 60 scores on the same
  runs):

  | Run | Window | Term | Differs from the baseline in |
  |---|---|---|---|
  | baseline | 60 fs | on | |
  | windows | 40, 60, 80 fs | off, and on at 40 and 80 fs | the window, with and without the term |
  | tolerance | 60 fs | on | the controller's tolerance, $5\times10^{-4}$ |
  | box | 60 fs | on | 120 bohr: the preset's 4 bohr elements continued |
  | infinite order | 60 fs | on | 24 in place of 16 |
  | gauge radius | 60 fs | on | 24 bohr in place of 16 |
  | cut and step | 60 fs | on | a cut of 150 hartree and a step of 0.01704 au (1.2 times the steps) |
  | thresholds | 60 fs | on | Hartree-Fock in place of the measured ones |
  | rows | 60 fs | on | eight in place of six |
  | band stop | 60 fs | on | pass 145 nm, stop 131 nm: 2.48 eV below the line in place of 1.98, the same width |

  The baseline carries the term because the maintainer wants it on by default
  where SEP 60's criteria pass; the window series is run both ways. The provider
  measured its cut and step at 200 hartree and 0.0088 au, 2.3 times the steps;
  the smaller rung is chosen for its cost. On this grid the band's stop is at
  the grid's edge and can only move down. A run on another basis (box, infinite
  order, gauge radius, cut, thresholds) declares the ratio measured on that
  basis at 800 nm, to four figures, as a user of that basis must (section 4.7);
  the measured ratios are reported. The other runs keep 0.4682.
- **Check 10, as it will be scored** (the criterion of section 7 with the
  rulings of 16 December 2026). Two measures at each saved plane: the relative
  norm of the difference of two runs' fields, and the difference of their
  energies between 120 and 260 nm. For each measure the denominator $D$ is the
  largest difference between the baseline and the default-rate relaunch over the
  planes. A run's sensitivity is its largest difference from the baseline over
  the planes, and it is acceptable when below $D/5$. A window is compared with
  the 60 fs run that has the same term setting. The tolerance run gives the
  integration noise of every comparison: a sensitivity below it is reported as
  not resolved, and counts as acceptable only if the noise is itself below
  $D/5$. The others are reported as the route's stated accuracy.
- **Check 7** (source work) is reported for the 60 fs runs with the term off and
  on, from their archives.
- **Check 9, the second case:** the same segment at a pulse energy of 155 µJ,
  from its own default-rate parent at 1.20 m, for the first 60 calls: on the
  125 nm grid with the drive band above, and on a 150 nm grid without a band.
  The rule holds if the first run rejects no step and its mean step is at least
  half of the second's (the criterion of section 7).
- **The runs as made.** All sixteen ran between 16 and 26 December 2026 and all
  fourteen runs of the segment reached the exit at 2.60 m. No run rejected a
  step. The two runs of check 9 ended at their 60 calls, as set. The baseline
  made 526 steps and 527 evaluations of the source. Runs warned as set up to:
  the baseline that 0.0095 of the escaped norm arrived through the window's
  trailing taper at one plane (limit 0.008; 0.0137 with Hartree-Fock
  thresholds, 0.0083 with the larger box), and the Hartree-Fock run that its
  linear response is 12.6% from the reference at 500 nm (warning level 10%).
- **Check 10.** $D$, the largest difference between the baseline and the
  default-rate relaunch over the 70 planes after the launch, is 0.647 in the
  field (at 2.58 m) and, in the energy between 120 and 260 nm, 2.9% of the pulse
  energy (at 2.14 m, where the band holds 4.6% of the pulse in the baseline and
  1.6% in the default-rate run); the energies below are in units of it. The limit $D/5$ is 0.129 in
  the field and 0.2 in the energy. The integration noise, from the tolerance
  run, is $1.9\times10^{-3}$ in the field and 0.0064 in the energy: below the
  limit on both measures, so a sensitivity below the noise counts as acceptable.
  Each row gives the largest difference from its reference over the planes, with
  the plane in brackets.

  | Run | Field | Of the limit | Energy, of $D$ | Of the limit | Result |
  |---|---|---|---|---|---|
  | Box, 120 bohr | $1.7\times10^{-3}$ (2.60 m) | 0.01 | 0.0040 (2.60 m) | 0.02 | acceptable; neither resolved |
  | Infinite order, 24 | $4.8\times10^{-4}$ (2.60 m) | 0.00 | 0.0014 (2.60 m) | 0.01 | acceptable; neither resolved |
  | Gauge radius, 24 bohr | $2.0\times10^{-2}$ (2.60 m) | 0.16 | 0.0013 (2.20 m) | 0.01 | acceptable; energy not resolved |
  | Cut and step | $1.0\times10^{-5}$ (2.60 m) | 0.00 | $4.5\times10^{-6}$ (2.50 m) | 0.00 | acceptable; neither resolved |
  | Rows, eight | $1.3\times10^{-3}$ (2.54 m) | 0.01 | 0.0012 (1.78 m) | 0.01 | acceptable; neither resolved |
  | Band stop, 131 nm | $9.7\times10^{-3}$ (2.60 m) | 0.07 | 0.027 (2.34 m) | 0.13 | acceptable |
  | Thresholds, Hartree-Fock | $9.2\times10^{-2}$ (2.60 m) | 0.71 | 0.27 (2.60 m) | 1.35 | field acceptable; energy not |
  | 40 fs against 60 fs, term on | $1.7\times10^{-2}$ (2.60 m) | 0.13 | 0.0004 (1.86 m) | 0.00 | acceptable; energy not resolved |
  | 80 fs against 60 fs, term on | $1.2\times10^{-2}$ (2.60 m) | 0.09 | 0.0005 (2.60 m) | 0.00 | acceptable; energy not resolved |
  | 40 fs against 60 fs, term off | 0.22 (2.60 m) | 1.68 | 0.0006 (1.86 m) | 0.00 | field not acceptable; energy not resolved |
  | 80 fs against 60 fs, term off | 0.19 (2.60 m) | 1.47 | 0.0006 (2.44 m) | 0.00 | field not acceptable; energy not resolved |

  - *With the continued source every setting but the thresholds passes*, the
    window included. The largest is the gauge radius, 0.16 of the limit in the
    field.
  - *Without the term the window fails in the field*, by 1.5 to 1.7 times the
    limit, as it did with the first form of the source (section 7). That is the
    case for the term as the default, which SEP 60 decided on these runs.
  - *The thresholds are the route's stated accuracy.* Hartree-Fock in place of
    the measured thresholds changes the exit field by 9% and the energy between
    120 and 260 nm at the exit by 14%. That is 0.27 of $D$, above the limit,
    and it is as large as the whole difference between the argon run and the
    default-rate run at the exit, which is 0.27 of $D$ there. Part I lists the
    thresholds among the provider's numerical terms; they are a choice of
    model, and a result of this route depends on them to that degree.
  - *At the exit plane alone*, as Part I first wrote the criterion, every
    result is the same: the thresholds are at 5.0 times that limit in the
    energy, the band stop at 0.42, and the windows without the term at 1.69
    and 1.48 in the field.
  - The window is compared at 40 and 80 fs alone. A window beyond 80 fs was not
    run; the provider's preset is qualified for a march of at most 90 fs.
- **The measured ratios** (section 4.7). Each run on another basis measured its
  ratio at 800 nm before its first step and declared it to four figures. The
  box, the infinite order, the gauge radius and the cut each gave 0.46818, so
  those runs declared the preset's 0.4682. With Hartree-Fock thresholds the
  measurement gave 0.43169: the check refused the preset's 0.4682 there, as it
  should, and the run declared 0.4317.
- **Check 7** (source work), on the two 60 fs runs, is in SEP 60's Phase 3 with
  its table by band. It was not formed from the runs' archives, which hold the
  band-limited drive and not the field: the source was evaluated afresh at each
  of the 71 saved planes, from that plane's stored spectrum, and the work
  summed by the trapezoid rule over the planes. Summed over the segment the
  work is $-0.4098$ of the pulse energy without the term and $-0.4116$ with it,
  negative at every plane. Against the change of the energy relative to the
  Kerr-only run the sums are low by 0.0019 and 0.0024, about 0.5% of the sum.
  - *The tolerance.* Check 7's is the energy error of the default-rate relaunch
    against its parent. At the exit that error is $8.9\times10^{-7}$ (the two
    fields differ by $6.1\times10^{-5}$ in relative norm). **The tolerance is
    not met**: the gaps are 2,100 and 2,600 times it.
  - *This evaluation could not have met it.* Its quadrature estimate
    ($6\times10^{-5}$) and the step error of the runs ($1.6\times10^{-4}$) are
    70 and 180 times the tolerance.
  - *It is not the comparison section 7 defines.* The linear loss, the collars
    and the flux out of the band were not accounted for: the Kerr-only run was
    taken to carry them, and its spectrum differs from an argon run's. An
    estimate made in the independent review of this entry, from the fibre's
    loss weighted by each stored spectrum, puts the Kerr-only run's loss above
    each argon run's own by 0.0022 and 0.0026, which would leave about 0.0003
    in both runs. The same estimate leaves 0.0013 unexplained in the Kerr-only
    run itself, so it is indicative only, and it was not repeated by the
    author. The balance is open
    ([#1072](https://github.com/LupoLab/solprop/issues/1072)).
  - The work within 1 eV of the line was not evaluated on its own: those bins
    lie below 125 nm, where each source's work sums to $+0.0009$.
- **Check 9, the second case.** At 155 µJ, over the first 59 steps from 1.20 m:
  on the 125 nm grid with the drive band no step was rejected and the mean step
  was 2.415 mm; on the 150 nm grid without a band, none rejected and 2.712 mm.
  The ratio is 0.89, above one half: the rule holds on the second case. It is
  one more pulse energy at the same pressure, over 14 cm.
- **Cost record** (the benchmarks of section 7). Each run had 16 cores of a node
  with two AMD EPYC 7763 processors that other jobs shared, so these are costs
  and not timings. A run whose cores were spread over both processors cost more
  per step: 35% between the two 60 fs runs. A step is one evaluation of the
  source; seconds per call were not recorded apart from it.

  | Run | Wall time | Steps | Wall time per step |
  |---|---|---|---|
  | 40 fs, term off / on | 52.5 h / 58.9 h | 523 | 361 s / 405 s |
  | 60 fs, term on (baseline) | 74.7 h | 526 | 511 s |
  | 60 fs, term off | 100.8 h | 526 | 690 s |
  | 60 fs, tolerance $5\times10^{-4}$ | 84.8 h | 595 | 513 s |
  | 80 fs, term off / on | 132.2 h / 113.7 h | 526 | 905 s / 778 s |
  | Box, 120 bohr | 98.7 h | 526 | 676 s |
  | Infinite order, 24 | 97.0 h | 526 | 664 s |
  | Gauge radius, 24 bohr | 78.3 h | 525 | 537 s |
  | Cut and step | 103.7 h | 526 | 709 s |
  | Thresholds, Hartree-Fock | 104.2 h | 496 | 757 s |
  | Rows, eight | 130.6 h | 525 | 895 s |
  | Band stop, 131 nm | 71.9 h | 515 | 502 s |
  | 155 µJ, each of the two | 10.5 h | 59 | 640 s, 639 s |

  The baseline made 3.8 evaluations per centimetre at 510 s each. The sixteen
  runs took 1,323 hours of wall time, 21,200 core-hours. The times with the term
  off at 60 and 80 fs are not the cost of leaving it off: those runs had the
  worse placements.
- **Deviations from the proposal.**
  - Check 10 is scored over the planes and not at the exit alone, with the
    denominator and the gauge radii of the rulings of 16 December 2026 (Phase 3).
  - The cut and step are one rung of 1.2 times the steps, not the provider's own
    rung of 2.3 times, for its cost.
  - Check 7 is taken from SEP 60's evaluation: fresh evaluations of the source
    from the stored spectra at the saved planes and a trapezoid over them, not
    the runs' archives (which the first part of this entry named) and not a
    sum over the calls. The accounting of the loss that section 7 specifies was
    not made, and the work near the line was not separated.
  - The thresholds are reported as a choice of model, where Part I lists them
    among the provider's numerical terms. Their row is scored as written.
  - The benchmarks are per step; section 7 asks for seconds per call.
  - The second case of check 9 is another pulse energy alone, over its first 60
    calls.
  - The runs were made at solprop `40cb9529` and the provider's `302e6de`. The
    provider has since changed its argon currents by about $10^{-8}$ of their
    peak (a correction of a drift of the norm without a field); nothing was run
    again on it.
- **Verification.** The scores are from a script written before any result,
  run on copies of the runs' outputs; the script and the outputs are kept with
  the campaign's records, not in this repository. The repository's tests are
  those of the earlier phases; this phase adds no code.
- **Not done:** a second pressure; a window beyond 80 fs; the cubic replacement,
  which is not run again by decision (§11); a run on a GPU; a closed balance of
  the source's work, and that work near the line (check 7).
- **Sources checked:** none in this phase.
- **Cost in lines, against section 6.** Phase 1 was 3,759 lines added and 378
  removed. Phases 2 to 4, on this branch against `main`: 2,209 added and 114
  removed under `src`, 3,936 and 124 under `tests`, 3,764 and 911 under `docs`.
  Section 6 had the two drafts of phase 1 at 3,205 added and estimated the
  band rule at 150 lines of code and 500 of tests; it did not estimate the
  measured ratio or the installed-provider tests, which are most of the rest.
  This phase adds no code.
- **Manual:** the section "Argon TDCIS" of the
  [TDSE response page](../../../guide/media/tdse.md#the-demonstration-segment) gains
  "The demonstration segment", and its notice of the route's status is brought
  up to date.
- **Open questions:** none new. Q6 (the default window) is answered by this
  phase: with the continued source the 40 and 80 fs windows are within the
  criterion of the 60 fs default, which stays. Q2 (what limits the step) stays
  answered in part, as section 12 records it.
- **Completion (2026-12-29).** The maintainer was told on 26 December that
  check 7 stands as not met and asked on 29 December for Final with it so
  recorded; this commit sets it, in pull request
  [#986](https://github.com/LupoLab/solprop/pull/986), so the SEP and its code
  reach `main` together when that pull request is merged.
  - *Backends.* The route runs on `numpy_ref` and on the native CPU build, and
    their parity is check 8 (Phase 3): to rounding on a run without the time
    window's collar, and to the controller's tolerance with it. A native GPU
    build refuses a TDSE response by name, as for helium.
  - *Checks not met as written*, each reported where it was scored and none
    changed to pass:
    - check 5, the third harmonic with the complement, against the proposal's
      criterion; the maintainer ruled the difference a result (Phase 2);
    - check 5 at the pump, by 1.2% of its tolerance, accepted by the
      maintainer's ruling of 16 December as the route's stated accuracy there
      (Phase 3);
    - check 7, the source work, by three orders of magnitude against a
      tolerance its evaluation could not have met, in a comparison that is not
      the one the check defines (this phase);
    - check 10 for the thresholds, in the energy between 120 and 260 nm,
      reported as the route's stated accuracy (this phase);
    - check 10 for the window without the continued source, which is not the
      default (this phase).

    Checks 4 and 5 were not run for the cubic replacement (Phase 2).
  - *Status of the route.* Research status. Every argon run is recorded as
    unqualified, and the manual's notice says what was and was not shown.
  - *Open points, moved to issues.* The balance of the source's work:
    [#1072](https://github.com/LupoLab/solprop/issues/1072). What this SEP left
    unrun (a second pressure or capillary, a window beyond 80 fs, the window's
    end warning, the thresholds and the third harmonic against a measurement,
    the controls of Phase 2 beyond one case, seconds per call, qualification):
    [#1084](https://github.com/LupoLab/solprop/issues/1084). The cubic
    replacement in a propagation and the installed-provider tests under the
    continued source: [#1073](https://github.com/LupoLab/solprop/issues/1073).
    The cubic replacement with the dispersive Kerr response:
    [#983](https://github.com/LupoLab/solprop/issues/983).
  - *Review.* The Phase 4 entry had one independent AI review, by the drafting
    model in a clean context, and its answers have not been read by a reviewer
    (Part III). The maintainer's review is that of pull request #986.
  - Verified for this commit: `tests/test_seps.py` and codespell on the changed
    documents on an Apple M5 Max. The documentation build and the full gate are
    the pull request's CI.
- **Handoff:** [SEP 63](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/sep-0063-multimode-tdse.md)
  and [SEP 64](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/sep-0064-external-atom.md)
  build on this route. The provider's preset identity is checked at the start
  of a run, so a change of the preset there needs the tests' copy here to follow.

## Part III — History

- 2026-12-05: Drafted, after a first implementation
  ([#969](https://github.com/LupoLab/solprop/pull/969)) and its first propagation
  runs.
- 2026-12-05: Tracking issue [#972](https://github.com/LupoLab/solprop/issues/972).
- 2026-12-06: Revised after the step trials: the cause of the short steps (a
  feedback through the field near the model's first line), the drive band as the
  recommended remedy, the 120 nm and capped 125 nm runs, and first sensitivities.
- 2026-12-06: Added the full-basis runs with a drive band at 110 and 125 nm and the
  weak-field and remainder-off controls. The draft branch of #969 gained the drive
  band of section 5 the same day, ahead of this proposal's review; there the band
  is refused with the native policy and is recorded only when set.
- 2026-12-06: Independent AI review of Part I and the response below. Part I was
  revised on every point, and the scaled launch field (check 14) and the single-atom
  measurement near the line (check 12) were run for it. They replace the earlier
  reading of the short steps (a feedback through the field near the line) with a
  measured cause, the third order of a driven line, and change two proposals: the
  recommended grid with a drive band is 125 nm or longer, and Q1 proposes a refusal
  with an override.

- 2026-12-06: Added section 4.7, checks 15 and 16 and Q11 after the review, at the
  maintainer's request: the frequency dependence of the third order, measured on the
  model against two references, and a complement policy that keeps it. Section 4.5
  and Q8 gained the measured dipole and current forms of the polarisability. None
  of this has been reviewed.
- 2026-12-07: Section 4.7 and check 16 gained the trial to 1.48 m by band and the
  step record of the 110 nm grid without a drive band, on which the step collapsed
  with the complement as well.
- 2026-12-07: The maintainer chose the complement as the recommended policy and
  chose to record its ratio, and then the drive band, at their defaults (Q11,
  section 5). Draft implementation
  [#977](https://github.com/LupoLab/solprop/pull/977); section 4.7 gained its
  first run with the installed provider.
- 2026-12-08: Recorded what the maintainer agreed on 2026-12-07 on Q1 (refuse with
  an override) and Q11 (the name; $r$ declared and measured). The draft gained
  version 6 of the descriptor schema, which the maintainer confirmed the same day
  (Q9). Section 4.7 and check 16 gained the complement run to the exit, and check 10
  the 40 fs window against 60 fs over the whole relaunch.
- 2026-12-08: Second independent AI review, of everything added since the first,
  and the response below. Part I was brought into line with the adopted policy
  (the abstract and sections 2, 5, 6 and 8 to 11), the reference column of
  section 4.7 was corrected, sections 4.4 and Q2 no longer give the replacement's
  third-order term as the whole cause of the short steps, and checks 17 and 18 were
  added.
- 2026-12-08: The maintainer agreed that the complement gets the band rule's refusal
  with an override (Q1) and that the remaining window runs keep the declared ratio
  0.4685 (section 4.7).
- 2026-12-08: Independent check of that revision by a different model, and the
  response below. Section 4.4 no longer reads the strong field's effect on the line
  as a phase, and gives its recommendation by policy; section 10 states what SEP 6's
  response gives at 170 nm; section 12 lists what the maintainer has still to
  decide.
- 2026-12-08: The maintainer read the proposal and began deciding its questions.
  Q3: provider presets by name now, at research status (Phase 2). Q4: the line
  energy from a table in solprop (Phase 3). Q11: the measured ratio is built now on
  the provider's side (its REP 6, phase 6), and a mismatch refuses, with an
  override (check 17). On the provider's side the maintainer also decided that the
  flag of the closure is renamed, which the binding follows (section 6).
- 2026-12-08: The maintainer decided Q1 (one refusal for every policy), Q5 (the
  two draft pull requests are adopted), Q7 (the drive band as drafted, no default),
  Q8 (no bounds of argon's own; section 4.5 corrected: an argon run passes the
  check), Q9 (the rule becomes `tdse-target-gas`) and Q10 (the minimum is the
  release with phase 6 of REP 6).
- 2026-12-08: The maintainer decided the last questions. Q2 is not pursued: no
  grid below 125 nm is needed. Q11: the complement's form changes so that the field
  sees optmat's whole Kerr term where the atom is not used (section 4.7, the
  drafting agent's proposal of that day, unmeasured); the dispersive cubic
  replacement is recorded as #983 and is not part of this SEP; Phase 4 runs the
  complement alone. No reviewer has read the changed form.
- 2026-12-08: The table of section 4.7 and its percentages were refitted with an
  exact derivative, after the review below led to the finding. The ratio is 0.4682.
  The 170 nm wave with the constant is 0.6% above the extrapolated fit where the
  first fit gave 1.6%; the third harmonic of 800 nm is 3.1% below where it gave
  2.9%, which now misses the criterion that check 15 had proposed after the
  measurement. No reviewer has read the refit. Numbers quoted in the review records
  from before it are the first fits'.
- 2026-12-08: Independent review of the text for those decisions (Opus 5.5, clean
  context) and the response, below. Check 17's tolerance is stated as chosen, with
  its reason; section 5 says which runs may carry the provider's qualification;
  section 4.7 gives the ratio with an analytic derivative, 0.4682.
- 2026-12-09: Final independent check (Opus 5.5, clean context) and the response,
  below. It derived the decided form of the complement for itself and recomputed
  the refit. The decided form now names the field of its subtracted term as the
  rows passed to the provider and takes the term into the gate and the edge term;
  checks 4 and 18 are restated for it; statements that the decisions had overtaken
  are brought up to date.
- 2026-12-09: Accepted. The maintainer's review of 2026-12-08 and the acceptance
  are recorded below.
- 2026-12-09: The automated comments on the pull request are answered, below.
  Checks 3 and 11 changed; neither had been run as a phase check. Merged with
  the main branch, where SEP 57 had been added to the index.
- 2026-12-09: Check 11 corrected. The text of that morning asked for a rounding
  bound on two runs "on one prescribed schedule". A TDSE run refuses a prescribed
  schedule, so no such comparison of runs can be made. An independent review of
  the implementation of the decided form (Opus 5.5, of
  [#977](https://github.com/LupoLab/solprop/pull/977)) found that the test's
  bound had been counted from six steps where the run takes 234. Check 11 now
  asks for the rounding bound on one evaluation and an accuracy envelope on
  whole runs. The maintainer accepted the correction the same day.
- 2026-12-09: Accepted with the merge of #973. Phase 1 reported in Part II, after
  the merge of #969 and #977; status In progress.
- 2026-12-09: Phase 2 implemented
  ([#986](https://github.com/LupoLab/solprop/pull/986)): the presets by name,
  the rule's new name, the renamed closure flag, the second refusal, and the
  controls with an installed provider. Checks 2, 3, 4, 6 and 7 pass; check 5
  for the complement does not meet its criterion, and a diagnosis after the run
  puts the difference at the third harmonic; checks 8 and 14 were not run. No
  independent review of the phase yet.
- 2026-12-10: independent AI review of Phase 2 (Claude Opus, a separate session
  with no part in the work). The measured numbers stand. Two findings had to be
  fixed and are: an older provider is now refused by name, and the report says
  that a term of check 5's criterion was replaced after the result. Checks 4
  and 7 passed in forms wider than the proposal's, check 2 compares currents
  and not the assembled source, and checks 4 and 5 were not run for the cubic
  replacement: each is now a recorded deviation. The tests' copy of the
  provider's presets follows their move to a largest angular momentum of 30.
- 2026-12-12: the maintainer ruled on check 5 of Phase 2. The larger third
  harmonic with the complement is a result of the model and not a failure:
  the criterion asked for agreement with optmat's Kerr term over the whole
  band, which the design does not intend. The record keeps the number against
  the criterion as written, and a form of the check for the pump's band is
  carried to Phase 3.
- 2026-12-14: the provider moved its argon presets, on its maintainer's
  decision, to a gauge radius of 16 bohr and split them by the largest angular
  momentum (30 standard, 20 fast). Both now have the cut of 125 hartree. The
  tests' copy of the presets, their identities and the guide follow. Phase 2's
  runs used custom bases and the earlier numerics, and were not made again.
- 2026-12-14: the provider's independent review of that change found the
  installed-provider test of the presets stale, and its identities and one
  record changed in answer to it. The tests' copy follows, the guide gives the
  provider's steps as steps with the change band by band on the strong 10 fs
  pulse, and the installed-provider tests pass with that provider (223 tests
  with the argon tests, Phase 2's report).
- 2026-12-15: the provider's maintainer ruled its standard argon preset
  qualified for the part of the current that the source keeps under the
  complement policy, between 0.4 and 10.9 eV and up to 2 × 10¹⁴ W/cm², and its
  fast preset not. The provider's presets gain a `qualified` field, and their
  intensity limits become 2 × 10¹⁴ and 10¹⁴ W/cm²; their identities do not
  change. The tests' copy of the limits and the guide follow. This package
  still records every argon run as unqualified: carrying the provider's status
  needs the rule for the drive band and the checks in a propagation, which are
  Phases 3 and 4. The installed-provider tests, which now compare the limits
  too, pass with a provider at that ruling (223 tests with the argon tests, on
  an Intel Xeon Gold 6240).
- 2026-12-15: the provider's maintainer had its fast argon preset removed, so
  the provider has one argon preset, with a new identity and the numerics of
  the standard one. `tdcis_preset()` loses its argument and the records their
  `variant`; the tests' copy, the guide and the changelog fragment follow.
  The installed-provider tests pass with that provider (215 tests with the
  argon tests, on an Intel Xeon Gold 6240; fewer than before because the tests
  of the second variant are gone).
- 2026-12-15: an independent AI review (a separate Claude Opus session with no
  part in the work) of the provider's ruling and removal as this package
  follows them: the sources, the tests, the guide and this record. It ran the
  argon and haCC tests and the linters and found no error in the code: nothing
  reads a variant of an argon preset, the helium records keep their fields
  and order, and Part I is unchanged. Findings, answered in the commit after
  it: the guide said "every numerical parameter refined" of a level that
  refines four; the removal's departures from sections 3 and 5 were listed as
  limitations and are now deviations, with the refusal message's limit stated;
  a provider from just before the removal is accepted under its own identity,
  which the guide and a new test now state; the fake provider's argon preset
  was made by deleting a field and is now a record of its own; the guide tied
  the domain warning to the envelope's intensity where the test is of the
  largest field; and smaller wording. It could not run the installed-provider
  tests.
- 2026-12-15: the maintainer, on reading that answer, said that no
  compatibility with an older provider is to be kept. The package had no
  code for one: it takes the installed provider's preset and records the
  identity that provider gives. The guide's sentence that such a provider is
  accepted and the test that fixed it were removed, so nothing states it as
  supported; the deviation of Phase 2 says what is left.
- 2026-12-16: the four checks that Phase 3 had left were run (Part II). Check
  12 passes from the provider's repository. Check 14 is run for the complement.
  Check 8 with an installed provider passes on a run without the time window's
  collar, which is unstable at equal steps on a run that short. The run of
  check 5 at the pump does not meet its criterion, by 1.2% of the tolerance.
- 2026-12-16: the maintainer ruled on that run of check 5: recorded as not met
  against the tolerance as written, and accepted as the route's stated accuracy
  at the pump. He also ruled two criteria of check 10 before the Phase 4 runs:
  its denominator is the largest difference over the saved planes, and its
  gauge-radius comparison is 16 against 24 bohr (Part II, Phase 3).
- 2026-12-16: the maintainer authorised the Phase 4 runs. Their list and
  scoring were recorded before any of them produced a number (Part II, Phase 4).
- 2026-12-26: the last of the Phase 4 runs ended and the phase's results, cost
  record and manual section were written (Part II). An independent AI review of
  that entry followed the same day; its findings and the answers are below
  ("AI review — 2026-12-26").
- 2026-12-29: The maintainer asked for Final with check 7 recorded as not met.
  `main` was merged into the branch of pull request #986, the open points were
  moved to issues #1072, #1084, #1073 and #983, the status was set to Final and
  this document moved to the archive (Part II, Phase 4, *Completion*).

### AI review — 2026-12-06 — Opus 5.5

A separate agent with no part in the drafting reviewed Part I at commit 212e98ad
against the draft implementation at b5c18712 and its manual section, the raw records
of the runs, and the provider's REP 6 and model chapter. Its findings, in its order:

- **R1. Sections 4.2, 4.4 and 6: "exactly in the discrete model" (blocking).** The
  provider returns the orders of the current inside the box, and $j_{\rm tot}$ is
  the closed current. They agree only while the first-order state has no weight
  beyond the closure radius. A component near the line excites the 4s and Rydberg
  states, whose tails reach beyond 16 bohr, so $R$ may carry an uncancelled term of
  third order there, which would also explain the short steps. Recommended: restate
  what the orders are, and compare the cubic part of the closed current with $j_3$
  for a field with content near the line at two gauge radii.
- **R2. Section 4.4: the mechanism is stated more strongly than its evidence
  (blocking).** The trials show that drive content above about 10 eV is needed for
  the collapse, not which term of the response causes it. The native remainder near
  the line is smaller than $R$, which the section does not quote. Recommended: quote
  the native norms, resolve check 3 on the bins near the line, run a weak-field case
  on the 110 nm grid, and present the mechanism as a hypothesis until then.
- **R3. Section 7: tolerances, missing checks and metrics (blocking under the
  criterion that each check says what sets its tolerance).** Checks 9 and 10 set no
  tolerance. The rules of section 4.4 are fitted to the data: the 1 eV margin passes
  at 1.03 eV and fails at 0.57 eV, and the band's stop was tried at three distances
  on one case. Missing: the provider's largest numerical sensitivities (infinite
  order, gauge radius), the spectral cut and step, Hartree-Fock against measured
  thresholds, a single-atom comparison of the model's ionisation with the rate
  model's, and the box beyond 120 bohr. Every metric is the norm of the whole exit
  field, which the pump dominates, where the use case is a dispersive wave in the
  vacuum ultraviolet. Check 4 tests only the assembly. Check 7 has no tolerance.
  Recommended: write the thresholds before the Phase 4 runs.
- **R4. Section 4.5: $\kappa_1$ is defined upside down (should fix).** SEP 20 and
  the code define $\kappa_1=\alpha_{\rm optmat}/\alpha_{\rm model}$. Argon would warn
  on every run; decide whether it gets its own bounds. Verified in the code.
- **R5. Sections 4.3 and 5: the window (should fix).** The source equation always
  contains the gate, yet a cubic replacement without a window is admitted and is
  then ungated with no edge term. The section should also say what SEP 26's edge
  term does to a coherence that still rings. The docstring of `TDSEAtomicWindow`
  still says that a window needs the native closure.
- **R6. The SEP against the draft code at b5c18712 (should fix).** The drive band is
  called new beyond the draft, and it is in the draft. The line counts are out of
  date (2,393 added and 292 removed in 32 files). The consistency check does not
  drive the atom inside the band: it never applies the band. The refusal of a
  `pass_wavelength` not shorter than the reference wavelength is not stated. A gauge
  radius too small for the closure is refused only after the model is prepared. The
  descriptor keeps schema version 5 with a new basis kind and an optional key.
- **R7. The SEP against the manual section of the draft (should fix).** The grid
  rule reads 137 nm in one place and 125 nm in another. The manual says the band
  drops a part of the remainder that is linear in the removed components, "the
  difference between the model's linear response near its line and optmat's", which
  contradicts section 4.4, and $j_1$ is subtracted in any case. Call time 4.5 to 4.9
  against 4.6 to 4.9 minutes; band edge 9.05 against 9.06 eV; polarisability excess
  17% against the provider's 18%.
- **R8. Sections 3, 4.4 and 10: statements stronger than their records (should
  fix).** "When the line lies among the scored bins the step collapses" is
  contradicted by the 120 nm row. "25 steps and 3 rejected" is 22 accepted and 3
  rejected. The small basis reproduces the full basis only qualitatively at 110 nm
  (12 to 30 µm against 80 µm). The native policy's 0.33 mm and "four times longer"
  rest on three steps of a run that was still growing its step. "About 3 mm" at
  137 nm against "up to 3.5 mm". The cubic response "differs likewise" has no
  number. 123,312 steps of 2.1 ms are 4.3 minutes against 4.6 to 4.9 observed.
- **R9. Sections 6 and 9: the provider version (should fix; a maintainers' decision
  presented as settled).** The required version is not named, and its features come
  from the provider's REP 6, a Draft. Phases 1 and 3 must be reconciled with what
  the draft implementation already contains.
- **R10. Section 2 (minor).** The use case cites a disagreement with a measurement
  without a reference. The manual example's calibration range, 125 nm to 1.6 µm,
  does not match a 110 nm grid with a band. Keeping the rule name `tdse-helium` for
  argon is a choice for the maintainers.

The review also lists what it checked and found sound: every number it compared with
the raw records (the step counts, times, exit-field differences, energies between
120 and 260 nm, the controls and the sensitivities), the table of scored-bin
energies, and the interface statements of section 5 against the code (the band acts
before synthesis, the Kerr term keeps the whole field, the refusals, both backends).
Its overall judgement: the measurements are reported faithfully, and Part I was not
ready for a maintainer's review before R1 to R7 were addressed.

### Response to review — 2026-12-06

Every point is answered in Part I as revised on 2026-12-06.

- **R1. Accepted.** Section 4.2 now says that $j_1$ and $j_3$ are the orders of the
  current inside the box, when they equal those of the closed current, and what the
  provider measured. Section 6 option (a) no longer says "exact". Check 12 is the
  comparison the review asks for, on a single atom at two gauge radii, and it was
  run (section 4.4): for a weak pulse at the line the closed and the
  in-box currents agree to $1.5\times10^{-8}$ of the linear response at
  $R_c=16$ bohr and to $3\times10^{-13}$ at 24 bohr, and the third order is the same
  to nine digits at both radii. So the orders near the line are the model's own, and
  the term the review suspected is absent. The check found another: the third order
  of a driven line is the first term of the expansion of a phase of about a hundred
  radians, a hundred times the model's linear response, and the replacement
  subtracts it.
- **R2. Accepted.** Section 4.4 quotes the native norms and separates what the
  trials show from what they do not. The scaled launch field of check 14 was run:
  no collapse at a tenth of the amplitude, and a step several times longer at a
  tenth of the intensity. Check 12 then measured the term on a single atom, so
  section 4.4 states the cause as measured: the third order of the driven line.
  Check 3 is now resolved on the bins near the line, with and without a band.
- **R3. Accepted, with one limit.** Check 9 names how the rules were fitted and a
  criterion for a second case. Check 10 has a threshold written before the Phase 4
  runs, a second measure (the energy between 120 and 260 nm) and the provider's
  largest numerical terms; it says that the numbers already in hand predate the
  threshold, and that against it the 40 fs window is at the limit. Check 4 says it
  tests the assembly. Check 7 has a tolerance and a near-line part. Checks 12 and 13
  are new. The limit: the box beyond 120 bohr is the provider's open issue and is
  not a check of this SEP; section 7 carries the 80 against 120 bohr comparison
  only.
- **R4. Accepted, and it uncovered a discrepancy.** Section 4.5 has the definition
  of SEP 20. The value in the runs is $\kappa_1=1.085$, which is on the other side
  of one from what an 18% excess of the static polarisability gives. Section 4.5
  says so and Q8 asks for the reconciliation and for the bounds.
- **R5. Accepted.** Section 4.3 requires a window with the cubic replacement and
  states what the edge term does to a ringing coherence. Section 5 says that the
  draft still admits the case and that Phase 2 refuses it. The docstring is
  corrected on the draft branch.
- **R6. Accepted.** Sections 3, 5, 6 and 11 describe the draft as it stands at
  b5c18712. The statement about the consistency check is corrected, the
  `pass_wavelength` rule is stated, the late refusal of the gauge radius is named
  with a plan, and the schema version is Q9.
- **R7. Accepted.** The manual section on the draft branch is corrected: one grid
  rule (a drive band, or 125 nm or longer, with 137 nm for the longest steps), the
  description of what the band drops, and 18%. The call time is 4.5 to 4.9 minutes
  in both. The band of the full-basis runs started at 9.06 eV; the manual's example
  band, 137 to 124.5 nm, is 9.05 to 9.96 eV.
- **R8. Accepted.** Each statement is reworded to its record: the rule of thumb in
  section 4.4, 22 accepted and 3 rejected steps, the qualitative agreement at
  110 nm, the native policy's three steps, up to 3.5 mm at 137 nm, no statement on
  the cubic response's size, and the 4.3 minutes of section 4.6 against the observed
  call.
- **R9. Accepted.** Section 6 names what the minimum version needs and that it is
  unreleased. Q10 puts the decision to the maintainers. Section 11 is reconciled
  with the draft.
- **R10. Accepted in part.** Section 2 says what the measurement is and that the
  proposal does not rest on it. The rule name is Q9. The manual example keeps its
  125 nm limit, which is the limit of the runs with a band and of the campaign that
  follows; the SEP does not recommend a 110 nm grid over it.

### AI review — 2026-12-08 — Fable 5.2

A separate agent in a clean context reviewed what was added between 89de177d and
03de8a6d: section 4.7, checks 15 and 16, the addition to check 10, the changes to
sections 4.5 and 5, Q1, Q8, Q9 and Q11, and the history lines of 6 to 8 December. It
read them against SEP 0, the contributor rules, ADR-051 and ADR-066, the draft code,
the campaign's records and comparison tables, and the two references. It is the same
model as the drafting agent, so the review is independent in context and not in
model. Its findings, in its order:

- **R1. Decisions dated 2026-12-08 (blocking).** The agreements on Q1 and Q11 (the
  refusal with an override, the name, the measured ratio) were given on 2026-12-07.
  The schema "decision" was an inference from a question and a general instruction
  to continue, presented as a dated decision. "Declared and measured" was the
  drafting agent's wording of the proposal.
- **R2. Part I contradicts itself (blocking).** The abstract recommends the cubic
  replacement and then the complement. Section 9 says that no identity changes
  where section 5 says that every identity changes. The band rule, the list of
  policies, the example, the scope and sections 4.5, 6, 8 and 10 are written for the
  cubic replacement alone.
- **R3. The table of section 4.7 (should fix).** The reference column was evaluated
  at the largest bin of each pulse's spectrum and not at its carrier, an error of up
  to 1.2% that the provider's REP 6 has since corrected. Extrapolation is marked
  inconsistently. The agreement at 170 nm is a crossing, and the 9% and 23% rows
  were left out of the prose. "About 2.7 times" is an extrapolation and the abstract
  does not say so. The fit residual is 0.2% to 8%. Against [9] the criterion of
  check 15 is not met at 488 nm. The columns of Table IX are not named. Section 4.5
  gives a cause for the two forms' difference that was not measured.
- **R4. No controls for the recommended policy (should fix).** Checks 3 to 5 are
  statements about the cubic replacement. The measured ratio has no check, no phase
  and no listed dependency on the provider.
- **R5. solprop's dispersive Kerr response (should fix).** "optmat's Kerr term is
  instantaneous" is wrong: optmat's argon model is dispersive, and the single
  coefficient is the TDSE route's. SEP 6's `DispersiveKerrResponse` is the obvious
  alternative and section 10 does not weigh it. optmat's own pump-probe value should
  be given.
- **R6. The 110 nm complement trial against section 4.4 (should fix).** The
  complement never subtracts the third order and its step collapsed too, so the
  replacement's term cannot be the whole cause of the short steps, and Q2 is not
  answered. The two 110 nm runs start at different planes.
- **R7. Where the complement's third order is not the model's plus a constant
  (should fix).** Across the drive band's roll-off the coefficient falls to 0.53 of
  optmat's, and just inside the pass edge it is 62% above the extrapolated fit.
  Outside the atomic window the Kerr term is 0.53 of optmat's.
- **R8. Check 10 and the exit numbers (should fix).** The energy criterion passes at
  the exit and fails at 2.52 m, where its denominator crosses zero. The by-band
  figures mix exit values with maxima over planes. The rate-model column lacks the
  single-sample caveat. The policies' difference that is not a delay is smaller than
  the window's effect. "Full basis" is used for $l\le14$.
- **R9. Provenance of the implementation run (minor).** The $3.3\times10^{-12}$
  belongs to a first, cancelled run on another commit. "The trial continues" is out
  of date. Check 16 names a comparison that the table does not hold.
- **R10. The SEP against the draft (minor).** The refusal of the complement for the
  other models is not stated. The `pass_wavelength` refusal is at translation. The
  commit and the line counts of sections 3, 6 and 11 are out of date. The guide of
  the draft still calls the origin of $r$ an open question.
- **R11. Small points (minor).** A wavelength quoted without a row; "steady between
  1.29 and 1.39" rests on 11 of 21 planes; the date of check 15; three long lines.

The review lists what it recomputed and found sound: the model's values and the
constant from the stored records, every "Model" and "Model + 668.5" cell, the
coefficients of the fit and the values of Table IX, the field differences, band
tables and energies of the propagation runs against their records, and the source
formula against the draft code. Its judgement: the measurements are reported
faithfully, and the SEP was one revision away from a maintainer's review.

### Response to review — 2026-12-08

Every point is answered in Part I as revised on 2026-12-08.

- **R1. Accepted.** The dates are corrected in section 5, Q1, Q11 and the history.
  Section 5 and Q9 now say what happened on the schema. The maintainer confirmed
  version 6 on 2026-12-08, after this review. Q11 and section 5 say that the
  measured and compared ratio is the drafting agent's proposal, to which the
  maintainer agreed.
- **R2. Accepted.** The abstract, the scope, the example and the policy list of
  section 5, the band rule, and sections 4.5, 6, 8, 10 and 11 name the complement
  as the recommended policy. Section 9 opens with the break. Whether the complement
  gets the band rule's refusal was put to the maintainer in Q1, who agreed on
  2026-12-08 that it does.
- **R3. Accepted.** Section 4.7 has the corrected column, the marks and a row at
  138 nm, separates the range of the data from the extrapolation in its prose, and
  gives every row beyond the data. The abstract says that there is no measurement
  at 170 nm. Check 15 says that the criterion was not a test, that it is met
  against [8] by a narrow margin and not against [9]. Section 4.5 says that the
  cause was not measured. The ratio is 0.4684; the runs declared 0.4685.
- **R4. Accepted.** Checks 3 to 5 state the complement's form of each, none of
  which has been run. Check 17 is the measured ratio with what will set its
  tolerance, check 18 the closed form, Phase 3 carries check 17, and section 6 and
  Q10 list the provider feature.
- **R5. Accepted.** Sections 4.3 and 4.7 say whose the single coefficient is.
  Section 10 weighs the dispersive cubic replacement and marks the reasons as the
  drafting agent's. optmat's own value at 170 nm is in section 4.7.
- **R6. Accepted.** Section 4.4 says what check 12 establishes and that the step
  limit is not explained by it. Q2 is reopened. Section 4.7 says that the two
  110 nm runs start at different planes.
- **R7. Accepted.** Both are in "What this changes" of section 4.7, with the
  138 nm number, and both are open under Q11.
- **R8. Accepted.** Check 10 gives the plane at which the energy criterion fails
  and why, labels the by-band figures, and compares the policies' difference with
  the window's. The caveat covers both columns. A denominator that does not vanish
  is left to Phase 4.
- **R9. Accepted.** Section 4.7 separates the two runs and their commits. Check 16
  names the comparisons that exist.
- **R10. Accepted.** Section 5 states both refusals as the code has them.
  Sections 3, 6 and 11 give the drafts at 8030b597 and e8f5a32f. The guide of the
  draft was corrected on its branch. The review's note that `TDSEExecution` has a
  field of a similar name is not acted on.
- **R11. Accepted.** The prose quotes only rows of the table, the planes are
  counted, the date is corrected and the lines are wrapped.

### AI review — 2026-12-08 — Opus 5.5

A separate agent in a clean context, of a different model from the drafting agent,
checked the revision above: all of Part I and the additions to Part III, against the
second review, SEP 0, the campaign's records and comparison tables, the draft code,
SEP 6 and the provider's REP 6. Its verdict: ready for the maintainer's review
towards acceptance, and not ready to be marked accepted as written. It recomputed
the reference column and every percentage of section 4.7, the propagation numbers
against the comparison tables, the line counts, and the single-atom arrays of
check 12. It checked the dates of the maintainer's decisions against the drafting
agent's record alone, and did not check the two papers, the propagation outputs
themselves or whether the tests and the documentation build pass. Its findings:

- **V1. Open questions (blocking for acceptance).** Q3, Q4, Q5, Q7, Q10, the rule
  name in Q9 and three items of Q11 are neither resolved nor deferred to a named
  phase, which SEP 0 requires. Q2 is sent to a phase that has no work for it, and
  checks 15 and 16 are in no phase. A human review is required.
- **V2. "The change is a phase" (should fix).** The records of check 12 show that
  the strong pulse removes 98% of the coherence near the line at 0.045 atomic units
  and about 73% at a tenth of the intensity; a phase would keep all of it. "The
  series stops converging" is wrong for the discrete model: a truncation after the
  third order fails.
- **V3. SEP 6 at 170 nm (should fix).** SEP 6 holds each leg at the leg bound beyond
  the band edge as well, which gives about 2200 atomic units at 170 nm, and not "no
  dispersion".
- **V4. The grid recommendation (should fix).** The reason section 4.4 gives for a
  band on a grid of 125 nm or longer holds for the cubic replacement alone. Checks 9
  and 10 do not say which policy Phase 4 runs.
- **V5. Checks 3 and 14 (should fix).** The complement's form of check 3 should
  expect to fail near the line without a band. Check 14 states no tolerance.
- **V6. A factor of two called consistent (should fix).** Check 12 predicts a factor
  of about a hundred for the near-line content where the run of section 3 shows two.
- **V7. The 138 nm value (minor).** It is compared with extrapolations that the SEP
  itself expects to be low.
- **V8. The ratio's arithmetic (minor).** 589.2/1257.7 rounds to 0.4685; the ratio
  is 589.16/1257.7. Its effect on the Kerr coefficient is 0.006%, not 0.01%.
- **V9. Overstated responses (minor).** Of the response above: R11 (four lines were
  still long), R2 (sections 4.5 and 8 describe the complement without recommending
  it, and section 4.4 was not brought into line), R5 (the error of V3) and R6 (Q2
  was reopened to a phase without work for it).
- **V10. Attribution (minor).** Q1 said "Decided" for the whole question and gave
  reasons in the maintainer's name; section 4.7 attributed the policy to the
  maintainer's request.
- **V11. `tdse-helium` (minor).** Section 9 states as fact what Q9 leaves open.
- **V12. Normalisation (minor).** The closure differences are of the peak third
  order in REP 6 and "of the peak current" here, and check 12's tolerance is on
  another scale than its measurement.
- **V13. Against REP 6 (minor).** REP 6 still said that the replacement's term
  limits the step; the 138 nm row is on another basis than the rest of the table;
  the two documents quote different terms near 9 eV.
- **V14. The complement and the window (minor).** The SEP does not say whether the
  complement requires an atomic window.

### Response to review — 2026-12-08 (the check of the revision)

- **V1. For the maintainer.** Section 12 opens with the state of every question and
  names those that wait for a decision. Proposed, not decided: Phase 4 carries a
  step record for Q2. Checks 15 and 16 are stated as run and outside the phases, and
  Q11 says which runs its window item waits for. The proposal does not decide the
  rest.
- **V2. Accepted.** The drafting agent recomputed the surviving coherence from the
  same records (1 to 2% and about a quarter). Section 4.4 says that the strong pulse
  removes the coherence, gives ionisation of the excited state as the likely and
  untested cause, and says that a truncation fails. The conclusion that $R$ is
  $-j_3$ near the line stands. The same correction is made in REP 6. The response of
  2026-12-06 above still carries the old reading.
- **V3. Accepted.** Section 10 gives the value and what it is against.
- **V4. Accepted.** Section 4.4 gives the recommendation by policy and says that no
  complement run with a band exists on a grid that holds the line. Phase 4 names
  its policies.
- **V5. Accepted.** Both checks say so.
- **V6. Accepted.** Section 4.4 calls the factor of two a sign and not a size, and
  says what was not separated.
- **V7. Accepted.** Section 4.7 compares with both extrapolations and says that
  argon's value there is not known.
- **V8. Accepted.**
- **V9. Accepted.** The four lines are wrapped. Section 4.4 is now in line with the
  recommended policy; sections 4.5 and 8 describe the complement and do not need to
  recommend it. R5 and R6 are answered by V3 and V1.
- **V10. Accepted.** Q1 says what is decided and what is proposed, and marks the
  reasons as the proposal's. The note under section 4.7 separates the maintainer's
  question from the drafting agent's proposal.
- **V11. Accepted.**
- **V12. Accepted.** Section 4.2 says "of the peak third order", and check 12 states
  its tolerance on the scale of its measurement.
- **V13. Accepted.** REP 6 was revised the same day and now says that one cause is
  measured. The note under the table names the basis of the 138 nm row. Section 4.7
  quotes REP 6's two sum terms. The coupled-cluster value at 1319 nm is from
  Table IX of [9], which the second review compared with the paper; it is not in the
  campaign's table of fitted rows.
- **V14. Accepted.** Section 5 says that the complement does not require a window
  and that no run without one exists.

One comment of the automated code review on the pull request, of 2026-12-06, had no
answer: a control that requires the source's work never to be positive can reject a
correctly assembled hybrid source (SEP 12, section 4.9). Accepted. Check 7 is now a
balance of source work against the change of pulse energy, and the sign is reported
and not required. Its other open comments were answered by earlier revisions: the
definition of $\kappa_1$, the drive band recorded when unset, and the complement's
form of check 4.

The same reviewer's check of REP 6 found two points in text that this SEP shares,
and both are corrected here: the band of "the pulse's own energies" in the table
below the line, with two cells that change in the second digit, and the difference
of the third order from the model's response as complex spectra.

### AI review — 2026-12-08 — Opus 5.5 (the decisions of 8 December)

A separate agent in a clean context, with no part in the drafting, reviewed the text
that records the maintainer's decisions on Q3, Q4 and the measured ratio, together
with phases 6 and 7 of the provider's REP 6. Its verdict for this SEP: the decisions
are recorded faithfully and agree with REP 6; nothing blocking; S2 and S3 to be
fixed before acceptance. It verified the ratio 0.46844 and the band edges by its own
arithmetic and took the measured numbers as stated.

- **S1 (minor).** Section 6 still said that the measured ratio "has no design".
- **S2 (should fix).** Check 17 called the provider's fit residual an uncertainty.
  It is a misfit; the coefficient itself is reproducible to about $10^{-5}$. The
  text should say that the tolerance is chosen, why, and that it is the residual
  the call returns.
- **S3 (should fix).** What "research" and "qualified" mean for an argon run was
  contradictory between section 5, Q3 and section 11, and the provider's phase 7
  would qualify the complement's source under a drive band alone.
- **S4 (minor).** The provider's qualification may change a preset's identity.
- **S5 (minor).** "The provider builds this now" left open whether that precedes
  the acceptance of REP 6.
- **S6 (minor).** The deferred report of the line should be named.
- **S7 (minor).** The cost of check 17 lacked the core count and the preparation.

### Response to review — 2026-12-08 (the decisions of 8 December)

- **S1. Accepted.** The sentence is removed.
- **S2. Accepted.** Check 17 says that the tolerance is chosen, that it is the
  residual returned by the call, what the residual is and why it serves. In
  answering the provider's side of the same review the drafting agent refitted the
  800 nm record and found that the fit's finite-difference derivative had raised
  the coefficient by $5\times10^{-4}$: section 4.7 gives both values of $r$.
- **S3. Accepted.** Section 5 and Q3 say which runs may carry the provider's
  qualification and that the route stays at research status.
- **S4. Accepted.** Section 5 says that a changed identity is a new preset.
- **S5. Accepted.** Phase 6 of REP 6 is built after that REP's acceptance.
- **S6. Accepted.** Section 5 and Q4 name the provider's issue.
- **S7. Accepted.**

### AI review — 2026-12-09 — Opus 5.5 (the final check)

A separate agent in a clean context, with no part in the drafting, read Part I in
full at eed994d1 with the history and the last review record, the changes since the
first decisions of 8 December, and the provider's REP 6. Verdict: not ready to be
marked Accepted until a human review is recorded (G1) and G2 to G6 are answered,
because Phase 1 implements the decided form of the complement from this text.

It derived for itself the claims of the decided form: its equality with the first
form with a gate of one and no band, apart from the collar; optmat's coefficient
beyond the band and outside the window; the linear passage across the roll-off; the
units and the signs; and that the Kerr polarisation and the atom's current share
one quadrature in the draft's code. With its own scripts on the stored records it
recomputed the refit: every cell of the table of section 4.7 and every percentage
quoted from it, the ratio 0.46818 and the numbers of checks 15 and 17. It read and
did not recompute the other measured numbers, and it did not check the reference
coefficients against their papers.

- **G1 (blocking).** No human review is recorded.
- **G2 (should fix).** $E_{\rm d}$ was glossed as the field after the drive band.
  The atom is driven by that field times the gate. With the gloss as written the
  Kerr coefficient would dip to 0.78 of optmat's in a taper of the window.
- **G3 (should fix).** No reason was given for leaving the subtracted term out of
  the edge term, and putting it in is the consistent choice.
- **G4 (should fix).** Check 18 as written would fail on the collar, and a drive
  band that passes nothing cannot be declared.
- **G5 (should fix).** Check 4 described the first form.
- **G6 (should fix).** Seven statements that the decisions now contradict, among
  them the heading that presented the first form as the policy.
- **G7 to G10, G12 (minor).** The bias is up to 1.8% in this table; the sentence on
  the declared ratio was ambiguous; check 10 named a 90 fs window where the runs
  are of 80 fs; Q11 left the constant out of the roll-off's upper end; 5.6% left
  out the third harmonic of 632.8 nm at 6.0%.
- **G11 (should fix).** The validity of the provider's qualification named a 90 fs
  window, which the windows of this SEP's runs do not match.

### Response to review — 2026-12-09 (the final check)

- **G1.** The maintainer's review and the acceptance are recorded below.
- **G2. Accepted.** $E_{\rm d}$ is the rows passed to the provider: the field
  weighted by the drive band and multiplied by the gate. Section 4.7 says so and
  gives the dip that the other reading would make.
- **G3. Accepted, with the other choice.** The subtracted term is taken from the
  atom's current where that is formed, so the gate and the edge term act on the
  difference. The model's Kerr share then cancels in the tapers and in the edge
  term as on the plateau. The maintainer decided the form on 2026-12-08 without
  this detail, which was the drafting agent's; it is put to him with the
  acceptance.
- **G4. Accepted.** Check 18 has three parts for the decided form: the closed
  form, an instantaneous atom on a field with content in a taper and across the
  roll-off, and the first form recovered where no gate, band or collar acts.
- **G5. Accepted.** Check 4 states the result for both forms.
- **G6. Accepted.** Each statement now gives the decision. The first form is
  headed as the first form and the decided form as the policy.
- **G7 to G10, G12. Accepted.**
- **G11. Accepted.** The provider's validity is a march of the atom of at most
  90 fs, and it takes a shorter atomic window as inside it by argument. Section 5
  and Q3 say so.

### Automated comments on the pull request — 2026-12-06 to 2026-12-08

The repository's automated reviewer (Codex, version not stated) left six comments
on pull request 973, on the commits of 6 to 8 December. They are not the
independent AI review that SEP 0 asks for and are answered here because two of
them change Part I. Four had been met by earlier revisions and were not answered
on the pull request until 2026-12-09.

- **C1. The consistency ratio was inverted** (6 December). Met on 2026-12-06 with
  R4 of the first review: section 4.5 defines
  $\kappa_1=\alpha_{\rm optmat}/\alpha_{\rm model}$, as SEP 20 and the code do.
- **C2. A test of no gain could reject a correct source** (6 December). Met on
  2026-12-08: check 7 is a balance of the source's work against the change of the
  pulse energy, and the sign is reported and is not a criterion.
- **C3. The drive band must be recorded when unset** (6 December). Met by the
  maintainer's decision of 2026-12-07 (section 5): `drive_band` and `cubic_ratio`
  are recorded for every TDSE response, and every identity and resume key changes.
- **C4. The remainder-off control must depend on the policy** (7 December). Met
  on 2026-12-09 with G5: check 4 gives the result for the cubic replacement and
  for both forms of the complement.
- **C5. One factor for the whole field is not the scaling of section 4.4**
  (8 December). Accepted. Under one factor the remainder begins at the fifth
  order at any field, and the measurements near the line vary the strong pulse
  alone. Check 3 now names its scales, the rule that chooses them and its floor,
  and no longer expects a failure near the line; what fails there at the working
  field is the truncation after the third order, which check 12 reports. The
  complement's form of the check is changed in the same way.
- **C6. An all-pass drive band must not be compared by bits** (8 December).
  Accepted. Check 11 takes a rounding bound on a prescribed schedule, as SEP 25
  requires of matched computations; only the band left off is exact. The draft
  tests of #969 compare by bits and are brought to the bound in Phase 1.
  Corrected later that day (see the history): the rounding bound is that of one
  evaluation, and whole runs, which are adaptive, take an accuracy envelope.

### Human review and acceptance — 2026-12-09

John Travers read the proposal at 4c889aee, with the AI reviews then recorded and their
responses, and said on 2026-12-08 that he was content for it to be accepted once its
open questions were decided. He decided them that day in exchanges with the drafting
agent, which put each with its context and a recommendation; each decision is recorded
at its question, and Q6 is carried by Phase 4. The text written after his reading (the
recorded decisions, the decided form of the complement, the refit of the table of
section 4.7, the answers to the AI reviews of 8 and 9 December and the two checks
changed for the automated comments) was put to him in summary and not for a second full
reading. Check 11 was corrected once more after his reply of 9 December (see the
history), and he accepted that correction the same day. He accepts the proposal with
the merge of pull request [#973](https://github.com/LupoLab/solprop/pull/973), as the
text stands there.

### AI review — 2026-12-26 — Fable 5.2 (the Phase 4 entry)

A separate Claude Fable 5.2 session with a clean context and no part in the work
reviewed the Phase 4 results and the manual's new section at commit 8480ea019
against the runs' outputs and records, the scoring script, the criteria of section 7
and SEP 60. It is the drafting model, so this is not a review by a different model.
It ran the scoring script again and reproduced the scores exactly, and it read the
runs' files with short scripts of its own; it built and ran nothing else. Its
verdict: the check 10 table, the ratios, check 9 and the cost record are right
against the files and every verdict in the table follows the criterion as written;
the paragraph on check 7 and the statement of the Hartree-Fock result needed
rewriting. Nothing private had leaked.

- **P4-R1. Check 7's tolerance was a bound, not the tolerance (must fix).** The entry
  compared the gap with a bound on the relaunch's energy error, $1.2\times10^{-4}$,
  and called the miss "a factor of 16 to 20". The error itself is in the stored
  files: $8.9\times10^{-7}$. Against it the gaps are 2,100 and 2,600 times the
  tolerance, and the evaluation's own errors are 70 and 180 times it.
- **P4-R2. The deviation on check 7 contradicted SEP 60 (must fix).** The work was
  not formed from the archives: it was evaluated afresh at the saved planes.
- **P4-R3. The comparison is not the one check 7 defines.** The loss was not
  accounted for; the Kerr-only run stood in for it. The reviewer's own estimate of
  the two runs' losses accounts for most of the gap and leaves about 0.0003, with
  0.0013 unexplained by the same estimate in the Kerr-only run.
- **P4-R4. The Hartree-Fock result was understated.** At the exit the change is 14%
  of the band's energy and as large as the whole difference from the default-rate
  run there; $D$ for the energy was in no unit a reader could use; the manual called
  $D$ "the whole effect of the atom".
- **P4-R5. "Every numerical parameter passes" rested on calling the thresholds a
  choice of model**, which Part I lists among the numerical terms, without a
  deviation.
- **P4-R6. "This grid cannot hold a longer window" was not supported.** The runs'
  time grid holds 100 fs; the limit is the preset's validity.
- **P4-R7. "Not done" and the deviations were incomplete:** the work near the line,
  the closed balance, seconds per call, and the scores at the exit plane alone
  (which it computed: no verdict changes).
- **P4-R8. Structure:** no history line, no "Sources checked", no totals against
  section 6, and Phase 3's heading still said "in progress".
- **Minor (P4-R9 to R18).** Seconds per step off by one in five rows; the baseline's
  call count (527 evaluations of the source; 528 was the archive's count); the
  placement penalty (35% between the 60 fs runs, not 15 to 25%, and at 40 fs the run
  with the term had the worse placement); "energy not resolved" missing from two
  rows; the manual's band-stop row omitted the pass edge; "a call" for a step; the
  segment's pressure, radius and length; the Hartree-Fock run's warning on the
  linear check; the order of two cost rows; the manual's status lines.

Checked by it and found right: every figure of the check 10 table, $D$, the noise
and the labels; that each run's configuration differs from the baseline only in
what its row names; the ratios and the refusal of 0.4682 on the Hartree-Fock basis;
check 9; the wall times, steps and totals; the figures quoted from SEP 60. Not
checked by it: the docs build, the provider's later change, SEP 60's figures against
their per-plane records, and the placements of runs without an allocation record.

### Response to review — 2026-12-26

All findings are accepted and answered in the next commit. The author recomputed
from the runs' files, before using them, the relaunch's energy error, the scores at
the exit plane, the Hartree-Fock figures at the exit, $D$ as a fraction of the pulse
energy, the seconds per step and the baseline's call counts; they agree with the
review. The estimate of the losses in P4-R3 was not repeated and is reported as the
reviewer's.

- **P4-R1, R2, R3.** The check 7 bullet is rewritten: how the work was evaluated,
  the tolerance as section 7 defines it and the miss against it, that this
  evaluation could not have met it, and that the comparison is not the one the check
  defines, with the reviewer's estimate. The deviation is corrected, and the manual
  now says that the balance was not closed and why.
- **P4-R4.** The exit figures and $D$ in units of the pulse energy are in the entry;
  the manual's sentence is replaced.
- **P4-R5.** The headline reads "every setting but the thresholds", and the
  reclassification is a listed deviation.
- **P4-R6.** The sentence is replaced by the preset's limit of 90 fs.
- **P4-R7, R8.** "Not done", the deviations, a paragraph on the exit plane alone,
  "Sources checked", the totals in lines, the history line and Phase 3's heading
  are added or corrected.
- **Minor.** All corrected as found, in the entry and the manual.

The answers have not been read by a reviewer.
