# SEP 56 — Argon TDCIS target for the TDSE response

| | |
|---|---|
| **SEP** | 56 |
| **Title** | Argon TDCIS target for the TDSE response |
| **Author** | John Travers |
| **Drafting agent** | Fable 5.2 (2026-12-05) |
| **Status** | Draft |
| **Review status** | In review |
| **Reviewers** | Opus 5.5 (AI) |
| **Type** | Feature |
| **Created** | 2026-12-05 |
| **Resolution** | — |
| **Requires** | [SEP 12](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0012-tdse-nonlinear-response.md) (the TDSE response route and its Kerr policies); [SEP 20](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0020-hacc-helium-tdse.md) (the coupled-channel provider route, the atomic window and the consistency check); [SEP 26](https://github.com/LupoLab/solprop/blob/main/docs/dev/seps/archive/sep-0026-edge-free-tdse-source.md) (the gated, edge-free source) |
| **Supersedes** | — |
| **Superseded-by** | — |
| **Implementation** | — |
| **Manual pages** | — |

## Part I — Proposal

### 1. Abstract

Add argon as a second target of the TDSE response. The atom is the provider's
singlet TDCIS model (time-dependent configuration interaction singles with 3s and 3p
holes), which runs on the coupled-channel plan that helium haCC uses. The recommended
source policy is the cubic replacement, `kerr_model="optmat_cubic"`: optmat's linear
and Kerr terms stay, and the atom supplies only what lies beyond third order, the
closed total current less its own first and third orders. The model's own cubic
response stays available as a control. The route is offered at research status. It
is judged by four things: the source in a run equals the single-atom calculation for
the same field; the controls of section 7 hold; the atom is not driven near the
model's first bound line, where the third order is not a usable part of the model's
response and the step collapses, which needs a limit on the band that drives the
atom or a rule for the short-wavelength limit of the grid; and the cost of a call
and of a metre of fibre is recorded.

Section 4.7 adds a second policy, proposed on 2026-12-06 and not yet reviewed: keep
the model's own third order, as for helium, and add the part of optmat's Kerr term
that the model lacks. It keeps the frequency dependence of the third order, which
the cubic replacement discards and which is a factor of about 2.7 at 170 nm. The
maintainer chose it on 2026-12-07 as the recommended policy of the route, with the
cubic replacement kept as a second policy (Q11).

A first implementation exists as a draft pull request written before this proposal
(section 3). This SEP is the design record it lacked. Its open questions are in
section 12.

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
  and assembling the source with the cubic replacement or the native policy;
- the atomic window with the cubic replacement;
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
- the provider's argon presets as named identities (Q3);
- a setup cache for argon, and sharing one plan between propagations (the draft
  SEP 54, tracking issue [#963](https://github.com/LupoLab/solprop/issues/963));
- device (GPU) runs of the argon model;
- changes to the step controller or the integrator (section 10).

### 3. Context

The TDSE response route is described in the manual page
[TDSE response](../../guide/media/tdse.md). SEP 12 defined the route and its Kerr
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
binding, the source and, since 6 December, the drive band of section 5 (2,393 lines
added and 292 removed in 32 files at b5c18712, tests and the manual section
included). It was written first, at the maintainer's direction, to
find out whether the route works at all. Pull request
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
measured the difference of the cubic parts: $9.2\times10^{-7}$ of the peak current
for a field below the threshold, and $1.6\times10^{-6}$, independent of the field's
strength, for a pulse whose spectrum reaches above it (at $R_c=24$ bohr).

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
series, not the closure (section 4.4).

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
  including its enhancement near the model's lines. optmat's Kerr term is
  instantaneous. The policy therefore suits fields whose content lies well below the
  first line, and even there it misses the rise of the third order with frequency
  (section 4.7).
- The fifth and higher orders, and ionisation, are the model's. Nothing rescales
  them: the scale is one.

The native policy, $J=n_0\,g\,(j_{\rm tot}-j_1)$ with no optmat cubic term, is the
source of the helium models. For argon it is a control, since the model's cubic
response is not argon's.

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
$R$ there is close to $-j_3$ plus a response that the series does not capture. The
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

**The cause is the third order of a driven line.** Check 12 measures that term on a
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
much as that response itself, at either strength. The change is a phase. The pulse
shifts the line while it lasts (its ponderomotive energy is 4 eV at this field), and
the coherence that rings afterwards carries the accumulated shift, about a hundred
radians here. The third order is the first term of the expansion of that phase. It grows
through the pulse and then stays: after the pulse it is 130 times the amplitude of
the ringing at 0.045 atomic units, and a tenth of that at a tenth of the intensity.
For a driven line the series stops converging once the accumulated phase passes
about one radian.

So when the drive has content near the line,
$R=j_{\rm tot}-j_1-j_3$ is $-j_3$ there to within a per cent: a term linear in that
content, about a hundred times the model's linear response at this field strength,
proportional to the intensity, and lasting to the end of the window. It is produced
by the replacement and is not a response of the model. It accounts for the three
observations: the step falls as the content near the line builds up, the step that
remains grows as the intensity falls, and subtracting $j_3$ doubles the content of
$R$ near the line. The native policy keeps the model's own $X$ there,
which has the size of the linear response.

The closure is not the cause. For $bN$ alone the closed and the in-box currents
agree to $1.5\times10^{-8}$ of $j_1$. At gauge radii of 20, 28 and 36 bohr ($R_c$
of 16, 24 and 32 bohr) the third order is the same to nine digits, and $X$ of the
closed current to three.

**Below the line.** The same measurement with a weak pulse of 6 fs, 0.3 eV wide and
with no content at the line, as norms of Hann-windowed spectra relative to the
linear response of the weak pulse, at 0.045 atomic units:

| Weak pulse at | Below the line by | $X$ of $j_{\rm tot}$, at the pulse's own energies | $X$ of $j_3$ there | $X$ of $j_{\rm tot}$ at 11.5 to 12.4 eV | $X$ of $j_3$ there |
|---|---|---|---|---|---|
| 7.5 eV | 4.4 eV | 0.15 | 0.11 | 0.03 | below $10^{-3}$ |
| 9.0 eV | 2.9 eV | 0.27 | 0.24 | 0.22 | 4.5 |
| 10.3 eV | 1.6 eV | 0.47 | 0.87 | 0.05 | below $10^{-4}$ |
| 11.0 eV | 0.9 eV | 0.56 | 4.1 | 0.03 | 1.3 |

At 9.0 eV the third order has the size of the model's response at the pulse's own
energies, and at a tenth of the intensity it reproduces it to 15% (0.0041 of
0.027). At 10.3 eV it is twice the model's response, and at 11.0 eV seven times.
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
  run is stable on a grid that reaches 110 nm. On such a grid the bins near the line
  still receive the third-order term of the content two pump photons below it, so
  they are not the model's. A short-wavelength limit of 125 nm or longer keeps those
  bins off the grid. The recommended configuration is a drive band on a grid of
  125 nm or longer.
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
$\kappa_1=1.085$ at 500 nm: $|\kappa_1-1|=0.085$, inside the default warning range,
so an argon run warns. That value puts the model's response, taken from its current,
8% below optmat's, where the static polarisability of section 4.1 is 18% above the
reference. The two are different forms of the same model's response. Fitted on one
weak-field calculation at 800 nm (section 4.7), the first order of the model's
dipole gives a polarisability of 13.13 atomic units and the first order of its
current gives 10.30, against about 11.2 for argon. In an exact model the current is the
time derivative of the dipole; in a model truncated at single excitations with a
non-local exchange term it is not. The source of this route is the current, so
$\kappa_1=1.085$ is the number that describes it (Q8).

With the cubic replacement the model's linear part never reaches the source, so the
check is a diagnostic of the model there and not a bound on the source. With the
native policy it bounds the source as for helium. Whether argon should have its own
warning bounds is part of Q8.

#### 4.6 Cost

The cost of a run is the number of source calls times the cost of a call. A call
costs about (steps of the atomic clock) × (cost of a provider step); with the
provider's fast numerics a 60 fs window is 123,312 steps of 2.1 ms on 16 cores of an
AMD EPYC 9B45 for six rows: 4.3 minutes. The calls of section 3 took 4.5 to
4.9 minutes; the difference was not broken down. `Multistep` makes one call per
accepted or rejected step. The number of calls is the fibre length over the mean step, which section 4.4
ties to the grid.

#### 4.7 The third order away from the pump, and a complement policy

*Added 2026-12-06 at the maintainer's request, after the review of Part III. It has
not been reviewed. The maintainer chose the policy as the route's recommended one on
2026-12-07 (Q11).*

optmat's Kerr term is instantaneous: one coefficient at every frequency. Argon's
third-order response is not. Its second hyperpolarisability $\gamma$ (convention
$d=\alpha E+\gamma E^3/6$, atomic units) rises from 1167 in the static limit to about
1250 for the optical Kerr effect at 800 nm and to about 2400 for the third harmonic
of 488 nm, in the measurements fitted by Shelton and Rice [8] and in coupled-cluster
calculations [9]. For the term through which an 800 nm pump acts on a weak wave at
170 nm, the fit of [8], extrapolated beyond its measured range, gives about 3350.
optmat's coefficient for argon is 1258 in the same units. The cubic replacement
therefore gives that term about 2.7 times too small at 170 nm, 1.4 times at 267 nm
and 1.13 times at 400 nm.

The model has a frequency-dependent third order, but its size is wrong: 589 for the
Kerr effect at 800 nm, 47% of optmat's. A model truncated at single excitations is
expected to fail in this way, and the provider's manual says so. This is why the
native policy is not usable for argon (section 4.3).

**The measurement.** On a single atom, with the plan's own first and third orders
of the current (the reduced route, which is exact in the particle angular momentum
for these orders), a strong pulse at one of ten wavelengths between 2400 and 488 nm
and a weak 6 fs wave at one of seven photon energies between 3.1 and 8.3 eV. Each
third-order term (the pump's Kerr and third-harmonic terms, and the terms linear in
the weak wave at its own frequency and at that frequency plus or minus two pump
photons) is fitted to an instantaneous cubic in its own band. The fit residual is
1% to 8% of the term below 9 eV. The model's value plus one constant, 668.5, chosen
so that the Kerr value at 800 nm equals optmat's, is then compared with the fit of
[8], $\gamma=1167\,(1+A\nu_L^2+B\nu_L^4)$ with $A=1.066\times10^{-10}$ cm²,
$B=2.033\times10^{-20}$ cm⁴ and $\nu_L^2$ the sum of the four squared wavenumbers,
and with the coupled-cluster table of [9].

| Term | Model | Model + 668.5 | Fit of [8] | CCSD [9] |
|---|---|---|---|---|
| Kerr, 2400 nm | 520 | 1189 | 1176 | |
| Kerr, 1319 nm | 539 | 1207 | 1199 | 1212 |
| Kerr, 1064 nm | 554 | 1222 | 1215 | 1230 |
| Kerr, 800 nm | 589 | 1258 | 1254 | |
| Kerr, 694.3 nm | 616 | 1285 | 1288 | 1305 |
| Kerr, 488 nm | 745 | 1414 | 1445 | 1458 |
| Third harmonic of 1064 nm | 646 | 1315 | 1328 | 1343 |
| Third harmonic of 800 nm | 773 | 1441 | 1484 | |
| Third harmonic of 694.3 nm | 882 | 1551 | 1628 | 1626 |
| Third harmonic of 488 nm | 1564 | 2233 | 2410 | 2416 |
| 800 nm pump on a 400 nm wave | 726 | 1395 | 1419 | |
| 800 nm pump on a 267 nm wave | 1027 | 1696 | 1787 | |
| 800 nm pump on a 200 nm wave | 1683 | 2352 | 2497 (extrapolated) | |
| 800 nm pump on a 169 nm wave | 2688 | 3357 | 3345 (extrapolated) | |
| 800 nm pump on a 160 nm wave | 3411 | 4079 | 3743 (extrapolated) | |
| 800 nm pump on a 150 nm wave | 4646 | 5314 | 4319 (extrapolated) | |

With the one constant the model is within 1.1% of the fit for the Kerr effect from
2400 to 633 nm, within 3% to the third harmonic of 800 nm, and 5% to 8% low where
$\gamma$ has doubled (the third harmonic of 488 nm, against both references). The
measurements behind [8] end near $\nu_L^2=3\times10^9$ cm⁻², and [9] ends at
$5\times10^9$; the rows marked extrapolated lie beyond both, and a single curve in
$\nu_L^2$ cannot hold near a resonance, which different processes reach at
different $\nu_L^2$ [8]. Terms whose output lies above 9 eV rise steeply towards the
model's line and are not in the table. The values do not change, to four figures,
between particle $l\le4$ and $l\le14$ or between the provider's two presets, and
the gauge radius leaves the third order unchanged to nine figures (check 12).
The dipole form of the same orders gives 551, 750 and 2800 where the current form
gives 589, 773 and 2688.

**The policy.** Keep the model's third order and add what it lacks:

$$
J_{\rm NL}(t)=n_0(z)\,g(t)\,\bigl[j_{\rm tot}(t)-j_1(t)\bigr],\qquad
P_{\rm NL}(t)=(1-r)\,\epsilon_0\,\chi^{(3)}_{\rm optmat}\,n_0(z)\,E^3(t)\,w(t),
\qquad r=\frac{\gamma_{\rm model}}{\gamma_{\rm optmat}},
$$

with both coefficients those of the optical Kerr effect at the reference
wavelength: $r=0.4685$ at 800 nm. The current is the native policy's, the source of
the helium models, for which $r$ is one within the accuracy of haCC and the added
term vanishes. At the reference wavelength the Kerr coefficient is optmat's by
construction. Away from it the third order has the model's frequency dependence,
which the table tests.

What this changes against the cubic replacement:

- The third order is never subtracted, so with drive content near the line the
  source is the model's response, with its line at 11.94 eV where argon's are at
  11.62 and 11.83 eV, and not the remainder of an expansion that fails there
  (section 4.4). The step does not recover, though: on a 110 nm grid without a
  drive band it collapsed as it does with the cubic replacement (the trial below).
  The drive band, or a grid that ends at 125 nm, stays a condition of this policy.
- The provider computes one order, not two.
- The model's errors beyond a constant stay in the source: up to 8% in the table,
  more towards its line, and the line's position.
- The correction is exact only at the reference wavelength. A run whose pump moves
  far from it keeps the same constant, which the Kerr rows of the table support to
  1.1% between 2400 and 633 nm.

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
it changes a dispersive wave. The trial continues beyond 1.5 m.

**The implementation in a propagation.** On 2026-12-07 the same relaunch was started
with the draft implementation ([#977](https://github.com/LupoLab/solprop/pull/977))
and the installed provider, on 32 cores of an EPYC 7763. At the first saved plane,
2 cm from the launch, its field agrees with the patched trial's to
$3.3\times10^{-12}$ in relative norm, and its steps are the trial's. A provider call
takes 114 s where the cubic replacement takes 184 s in the same configuration,
because the provider computes one order and not two.

That run reached the exit at 2.60 m on 2026-12-08 with no rejected step. Its field
agrees with the patched trial's to about $1\times10^{-10}$ in relative norm at
every plane. Energy by band at the exit, against the cubic replacement in the
same configuration and against the rate model:

| Band (nm) | Complement / cubic replacement | Rate model / complement |
|---|---|---|
| 125 to 150 | 1.03 | 0.12 |
| 150 to 180 | 0.74 | 1.02 |
| 180 to 220 | 1.32 | 0.73 |
| 220 to 260 | 0.68 | 4.5 |
| 260 to 400 | 0.87 | 2.6 |
| above 400 | 1.04 | 1.01 |

Between 120 and 260 nm as a whole the complement run holds 1.28 times the energy of
the cubic replacement at the exit, and the rate model 1.11 times. The ratio to the
cubic replacement in the 180 to 220 nm band is steady between 1.29 and 1.39 from
2.2 m to the exit. Below 180 nm and from 220 to 260 nm it swings from plane to
plane (150 to 180 nm: 5.7 at 2.08 m, 0.27 at 2.20 m, 4.8 at 2.56 m), so the exit
values of those bands are single samples of an oscillation. The exit fields of the
two policies differ by 0.45 in relative norm, most of it a delay: the moduli of
the two spectra differ by 0.072, and after the best constant phase ($-0.19$ rad)
and delay ($-296$ as) the difference is 0.094. For scale, the complement differs
from the rate model by 0.81 and the cubic replacement by 0.69. All of this is with
a 40 fs window, which check 10 finds is not converged for the exit field.

The same trial on a 110 nm grid without a drive band, from its own parent run:
five steps of 0.84 mm, then 0.2 to 0.3 mm, and after 7 mm a step of 0.05 mm, with
4 of 59 steps rejected in 9 mm. The cause was not measured for this policy. The
third order of section 4.4 is the first term of the line's response to the strong
field, and the complement keeps that response whole.

### 5. Proposed interface

The declaration is that of the draft implementation.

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
    "argon", basis, max_atomic_step, "optmat_cubic", 1.0, calibration,
    sampling, model="tdcis", atomic_window=TDSEAtomicWindow(duration=60e-15),
)
prop_capillary(radius, length, "Ar", pressure, ..., tdse=response,
               wavelength_limits=(125e-9, 4e-6))
```

- `TDCISBasis` is a frozen record beside `HaccBasis`, with its own identity kind.
  `preset` admits only `None` (Q3).
- `TDSEGasResponse` admits `model="tdcis"` with `target="argon"`. `kerr_model` is
  `"optmat_cubic"` or `"tdse_native"`; `"tdse_shadow"` is refused. `remainder_scale`
  must be 1.0. An atomic window is admitted with either policy, and the cubic
  replacement requires one (section 4.3). The draft implementation still admits a
  cubic replacement without a window; Phase 2 adds the refusal.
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
  identity changes with them; by the decision of 2026-12-08 the version changes
  too, a record without either key is refused, and a version-5 descriptor is not
  read, as ADR-051 asks of a change that moves an identity. Results files of
  earlier versions are read as before: opening one never rebuilds a descriptor.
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
  from the filtered field. It acts on the field handed to the atom and on nothing else: the Kerr
  term of the cubic replacement is formed from the whole field and the source enters
  every bin. The weak-field consistency check does not apply the band; it drives the
  atom with its own protocol field. `pass_wavelength` must be shorter than the grid's
  reference wavelength, or the declaration is refused. The name and the choice of
  wavelengths over photon energies are open (Q7).
- **The complement.** `kerr_model="optmat_complement"` with a declared
  `cubic_ratio` $r$, as drafted in
  [#977](https://github.com/LupoLab/solprop/pull/977): the source of section 4.7.
  The ratio is required for this policy, must lie strictly between 0 and 1, and is
  refused for every other policy. The provider is asked for the first order alone, so the
  velocity gauge is admitted, as for the native policy. A drive band is admitted.
  By the maintainer's decision of 2026-12-07 the ratio is recorded in every TDSE
  descriptor and run record whether set or not, as the contributor rules ask of a new
  configuration field. Every TDSE descriptor identity and resume key therefore
  changes with the version that adds it, helium's included, and the change is listed
  as a break. The drive band follows the same rule. In the draft $r$ is a declared
  number that nothing measures; by the decision of 2026-12-08 the consistency check
  is to measure it and compare it with the declared value (Q11). That is not
  implemented.
- **The band rule.** At run start solprop compares the model's first line with the
  stop of the drive band, or with the foot of the frequency window when there is no
  drive band. With the cubic replacement the behaviour is a refusal with an
  explicit override (decided on 2026-12-08), and with the native policy a warning;
  either names both energies and the limit that would satisfy the rule (Q1). The line energy comes from a table in
  solprop keyed by the thresholds option, until the provider reports it (Q4).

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
- **Options for the drive band.** (a) Weight the lab-frame spectrum before the
  nodal fields of the atom are synthesised, and synthesise the whole field as well
  for the Kerr term (recommended: one more synthesis per evaluation, which is
  negligible beside a call). (b) Filter in time on the atomic lattice: the same
  result with a kernel that must be built per grid. (c) Ask the provider to filter:
  it would hide a propagation choice inside the atom.
- **Options for the band rule.** (a) A warning from a table of line energies. (b) A
  refusal with an override, from the same table (proposed for the cubic
  replacement since check 12; Q1). (c) Removing the line from
  the source in solprop with a notch: this changes the source and is rejected
  (section 10).
- **Cost in time and memory.** Section 4.6. Peak memory of a call is 0.54 GiB with
  the provider's fast numerics; solprop adds the rows' samples.
- **Cost in lines.** The draft implementation is 2,393 lines added and 292 removed
  at b5c18712, the drive band included; more than half are tests. The band rule,
  the two refusals of section 5 and the installed-provider tests are estimated at
  150 lines of code and 500 of tests.
- **Dependencies.** None new, but the minimum provider version of the `tdse` extra
  rises to the first release that has the argon closure and the orders on a
  truncated record. Those are on the provider's main branch, unreleased, and its
  REP 6 that describes them is a Draft. Q10 asks whether the minimum should wait for
  that REP's acceptance.

### 7. Verification and validation

Each check names its quantity and what sets its tolerance.

1. **Declaration and assembly with a fake provider** (present in the draft): the
   refusals of section 5, the identity, the descriptor, and the assembled source
   against a closed form. Tolerance: rounding of the sums.
2. **Source against the single-atom calculation.** With an installed provider and a
   small basis, the rows a run requests, evaluated directly, reproduce the source of
   the run. Tolerance: rounding, since the path is the same.
3. **Order of the remainder.** For two field scales $\lambda$ and $\lambda/2$ the
   gated remainder scales as $\lambda^5$, on the whole band and, separately, on the
   bins within 1 eV of the model's first line, with and without a drive band.
   Tolerance: the seventh-order share, measured from a third scale. Without a
   drive band, on a grid that holds the line, the remainder has a share of third
   order near the line (section 4.4) and the check is expected to fail there.
4. **Remainder off.** With the source of the atom replaced by zero the run equals
   the rate-free (Kerr-only) run. This tests the assembly and the call path, not the
   atom. Tolerance: rounding. First number, on the small
   basis at 125 nm over 2 cm, with the atom called and its remainder replaced by
   zero: the exit fields differ by $8\times10^{-17}$ in relative norm, with the same
   ten steps.
5. **Weak field.** At one hundredth of the pulse energy the argon run and the
   Kerr-only run agree. Tolerance: the controller's, since the remainder falls by
   $10^{5}$ where the cubic term falls by $10^{3}$. First number, on the small
   basis at 125 nm over 2 cm: the exit fields differ by $2.5\times10^{-7}$ in
   relative norm, with seven steps in each run.
6. **Relaunch.** A default-rate relaunch reproduces its parent at the exit plane
   (measured: $4.7\times10^{-5}$ over 2 cm at `rtol=1e-3`). Tolerance: the
   controller's.
7. **No optical gain.** The work the source does on the field, per call and summed,
   is not positive, and the pulse energy does not rise. Tolerance: the energy error
   of the default-rate relaunch against its parent over the same distance (check 6).
   The work is also reported for the bins within 1 eV of the line.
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
10. **Sensitivity of a propagated result** to the atomic window (40, 60 and 90 fs),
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

    Over the whole relaunch the window matters more. On 2026-12-08, on the full
    basis at 125 nm with the drive band, the cubic replacement and $l\le14$, from
    1.2 m to the exit at 2.60 m, a 40 fs window against a 60 fs window changes the
    field by $1.4\times10^{-2}$ at 1.40 m, $9.0\times10^{-2}$ at 1.80 m, 0.19 at
    2.20 m and 0.24 at the exit. It is not a phase or a delay: the moduli of the
    two spectra differ by 0.16, and after the best constant phase and delay the
    difference is still 0.23. The run differs from the default-rate run by 0.69, so
    on the field the 40 fs window fails the criterion (one fifth is 0.14). On the
    energy it passes: between 120 and 260 nm the two windows differ by 0.2% where
    the run differs from the default-rate run by 11%; by band they agree within
    0.4% above 180 nm, 3% from 150 to 180 nm and 9.5% from 125 to 150 nm. What the
    shorter window removes was not analysed, and whether 60 fs is converged is not
    known: runs with the complement at 60 and 80 fs were started for it and are
    not finished.
11. **The drive band.** With a fake provider: a band that passes every bin of the
    grid reproduces the run without a band bit for bit; the field the atom receives
    equals the weighted spectrum's synthesis; the Kerr term is unchanged by the
    band. Tolerance: rounding.
12. **Orders near the line.** On a single atom, for a strong 800 nm pulse plus a
    weak pulse at the model's first line, at gauge radii of 20, 28 and 36 bohr: the
    closed against the in-box current for the weak pulse alone, and the part of the
    closed current, of the in-box current and of $j_3$ that is linear in the weak
    pulse and needs the strong one, at two strengths of the strong pulse. Tolerance
    for the first: the provider's measured difference above the threshold,
    $1.6\times10^{-6}$ of the peak current. Run on the basis of section 3 with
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
    factor. The step record says which limits the step. Run on the small basis at
    factors of 0.1 and 0.316 (section 4.4).

15. **The third order against references** (section 4.7). The model's third-order
    terms, with the one constant of the complement, against the fit of [8] and the
    table of [9]. Criterion proposed before a decision on Q11, and after the
    measurement: within 3% up to the third harmonic of the reference wavelength and
    within 10% for every term whose output lies below 9 eV and whose reference is
    not an extrapolation. Run on 2026-12-06; the numbers of section 4.7 meet it.
16. **The complement in a propagation.** The trial of section 4.7 to 1.5 m against
    the cubic replacement and the rate model, by band; the same on a 110 nm grid
    without a drive band, for the step record. No tolerance: these say what the
    policy changes and whether it needs a band. Run on 2026-12-07 to 1.48 m: the
    numbers of section 4.7. It needs the band or the 125 nm limit. Run through the
    point of compression to the exit with the draft implementation on 2026-12-08:
    the exit table of section 4.7.

Benchmarks to record: seconds per call and calls per centimetre, with the hardware
named by model. Tests stay on a small basis and ten steps; the full-basis numbers are
campaign records.

### 8. Documentation

The manual page [TDSE response](../../guide/media/tdse.md) carries the section
"Argon TDCIS" from the draft implementation, with a runnable example, the limits and
the grid rule with its measurements. It gains the band rule's message and the
controls. Every new public name has a docstring. No tutorial is proposed until the
route has a qualified configuration.

### 9. Compatibility and impact

- Helium haCC and single-active-electron responses, their identities and their
  archives do not change.
- The material rule keeps its identifier `tdse-helium`; its reason names the target.
- The archive gains a family for the TDCIS basis and reuses the haCC serialisers.
- The minimum provider version rises (section 6).
- No default changes. Luna.jl has no such route, so there is no difference to
  record.

### 10. Alternatives considered

- **Amending SEP 20.** It is Final, and a Final SEP is a historical record.
- **The native policy as the default.** Simpler, and its first steps at 110 nm were
  longer than the cubic replacement's (section 3; three steps, not a steady value).
  Its Kerr response is the model's, which is not argon's, so the soliton dynamics of
  the run would be those of a different gas. Section 4.7 proposes the native current
  with the missing part of the Kerr term added.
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
  piece of work and belongs to its own proposal if Q2 shows it is needed.

### 11. Phases

1. **Declaration, binding, source and drive band.** The draft implementation as it
   stands at b5c18712, brought onto the SEP's branch, and the complement policy
   drafted in [#977](https://github.com/LupoLab/solprop/pull/977). Verifies
   checks 1, 8 and 11 (fake provider).
2. **Installed-provider tests and controls.** Checks 2 to 7 and 14 on a small basis,
   the two refusals of section 5, and the minimum provider version (Q10).
3. **The band rule.** The rule with its refusal or warning (Q1), the line energy of
   Q4, check 13 on a single atom, and check 12 as a provider-side research script.
4. **Demonstration and cost record.** A full-basis segment with checks 9 and 10 and
   the benchmarks, reported with its cost. The manual section is brought up to date.

The route stays at research status at Final. Qualification is not a phase of this
SEP.

### 12. Open questions

- **Q1. Warn or refuse.** Should a run with the cubic replacement whose atom is
  driven within 1 eV of the line warn or refuse? The first draft proposed a warning.
  Check 12 has since shown that the source is then dominated near the line by a term
  that is not the model's response (section 4.4), so such a run is wrong there and
  not only slow. Proposed now: refuse, with an explicit override for studies of the
  line, and name in the message the drive band that satisfies the rule. With the
  native policy, which keeps the model's own response, warn. Decided by the
  maintainer on 2026-12-08: the refusal with an override, as proposed. It is not
  implemented (Phase 3).
- **Q2. What limits the step.** Answered for the collapse: with drive content near
  the line the cubic replacement leaves the third order of the driven line in the
  source (section 4.4). It is not the gate's truncation of the ringing, the
  integrator's order or the closure. Open: whether the step that remains with a
  drive band on a wide grid (2.2 mm at 110 nm against 3.0 mm at 125 nm on the full
  basis) is the scoring of the atom's own emission at the line. Phase 3.
- **Q3. Provider presets.** Should `TDCISBasis` accept the provider's research
  presets by name, with their identities checked, while they are single rungs on
  one field? Proposed: yes, labelled research, in a later change.
- **Q4. Where the line energy comes from.** A table in solprop, or a number the
  provider reports for the prepared model (its REP 6 asks the same question from the
  other side). Proposed: a table first.
- **Q5. The draft implementation.** It was written before this proposal and on a
  branch that does not carry the SEP's name. Proposed: adopt it as Phase 1 once the
  SEP is accepted. The maintainers decide.
- **Q6. The default window.** The measurements used 60 fs with a 5 fs taper. Is
  that the recommended window for argon, given that the line rings for as long as
  the window lasts? Phase 4, with check 10.
- **Q7. The drive band's form and default.** Wavelengths or photon energies; the
  record's name; and whether an argon response without a drive band on a grid
  below 125 nm should get one by default. Proposed: wavelengths, no default, and
  the message of Q1 names the band that would satisfy the rule. Decide before
  acceptance.
- **Q8. The linear response of the model.** The consistency check reports
  $\kappa_1=1.085$ at 500 nm, the model's current-based response 8% below optmat's,
  against a static polarisability 18% above the reference (section 4.5). Answered in
  part on 2026-12-06: the two are the current form and the dipole form of one model
  (10.30 and 13.13 atomic units at 800 nm), and the source uses the current. Still
  open: should argon have its own warning bounds? Phase 2; it does not change the
  source of either policy.
- **Q9. Schema and names.** Decided for the schema by the maintainer on 2026-12-08:
  the descriptor's version rises to 6 and no earlier descriptor is read (section 5).
  An earlier text of this question said that keeping version 5 let descriptors of
  earlier files be read; that was wrong, because opening a results file never
  rebuilds a descriptor. Still open: the material rule keeps its identifier
  `tdse-helium` for an argon run.
- **Q10. The minimum provider version.** The provider's argon closure and orders are
  unreleased and its REP 6 is a Draft. Proposed: the `tdse` extra's minimum rises
  only after REP 6 is accepted and a provider release carries it; until then the
  argon route needs a provider built from its main branch and says so.

- **Q11. The complement policy** (section 4.7). Decided in part by the maintainer on
  2026-12-07: it becomes a policy of this route and the recommended one, the drive
  band is allowed with it, the cubic replacement stays as a second policy, and its
  ratio is recorded whether set or not (section 5). The draft is
  [#977](https://github.com/LupoLab/solprop/pull/977). Decided on 2026-12-08: the
  name stays `optmat_complement`; and $r$ is both declared and measured. The
  provider is to report the model's Kerr coefficient at a wavelength (its REP 6,
  Q9), and solprop's consistency check is to form $r$ from it at the reference
  wavelength and compare it with the declared `cubic_ratio`. The tolerance of that
  comparison is not set, and none of it is implemented. Still open: what the guide
  should say of the band, with which the atom forms its third order from the
  low-passed field while the added Kerr term uses the whole field.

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

No implementation phases have started. The draft implementation of section 3
predates this proposal and is not a phase report.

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
- 2026-12-08: The maintainer's decisions on Q1 (refuse with an override), Q9 (schema
  version 6, no earlier descriptor read) and Q11 (the name; $r$ declared and
  measured). Section 4.7 and check 16 gained the complement run to the exit, and
  check 10 the 40 fs window against 60 fs over the whole relaunch.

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
